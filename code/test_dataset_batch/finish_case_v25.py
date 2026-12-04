from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
BATCH_ROOT = CODE_ROOT.parent
sys.path.insert(0, str(CODE_ROOT))

from build_file_viewer import build as build_viewer
from freeze_predictions_v2_5 import freeze
from metric_scale.common import read_json, write_json
from metric_scale.v21_cuboid_meter import _csv, run as run_meter, scale_all_edges


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _relative_metric_source(case_root: Path) -> Path:
    source = case_root / "protocols" / "vggt_relative_only"
    required = [source / "predictions.json", source / "camera_poses.json",
                source / "room_cloud_relative.npz", case_root / "instance_associations.json",
                case_root / "FINAL_PREDICTIONS_FROZEN.json", case_root / "FINAL_PREDICTIONS_FROZEN.sha256"]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"V2.1 scale-free protocol inputs missing: {missing}")
    out = case_root / "metric_source_vggt_relative"
    if out.exists():
        reused = [out / "FINAL_PREDICTIONS_FROZEN.json", out / "FINAL_PREDICTIONS_FROZEN.sha256",
                  out / "predictions.json", out / "camera_poses.json", out / "instance_associations.json",
                  out / "room_cloud_aux.npz"]
        if any(not p.is_file() for p in reused):
            raise FileExistsError(f"incomplete relative metric input snapshot already exists: {out}")
        if sha256(out / "FINAL_PREDICTIONS_FROZEN.json") != sha256(case_root / "FINAL_PREDICTIONS_FROZEN.json"):
            raise RuntimeError("existing relative metric source no longer matches the frozen case prediction")
        return out
    out.mkdir(parents=True)
    shutil.copy2(case_root / "FINAL_PREDICTIONS_FROZEN.json", out / "FINAL_PREDICTIONS_FROZEN.json")
    shutil.copy2(case_root / "FINAL_PREDICTIONS_FROZEN.sha256", out / "FINAL_PREDICTIONS_FROZEN.sha256")
    shutil.copy2(source / "predictions.json", out / "predictions.json")
    shutil.copy2(source / "camera_poses.json", out / "camera_poses.json")
    shutil.copy2(case_root / "instance_associations.json", out / "instance_associations.json")
    with np.load(source / "room_cloud_relative.npz", allow_pickle=False) as cloud:
        np.savez_compressed(out / "room_cloud_aux.npz", xyz=cloud["xyz"], rgb=cloud["rgb"],
                            voxel_point_count=cloud["voxel_point_count"])
    return out


def _write_relative_route(case_root: Path, run_root: Path, metric_source: Path,
                          case_doc: dict[str, Any]) -> dict[str, Any]:
    prediction = read_json(metric_source / "predictions.json")
    route = {"route": "no_floorplan_anchor_relative_only",
             "status": "not_metric_identifiable_no_floorplan_anchor",
             "selected_route": None, "estimated_m_per_unit": None,
             "confidence": "unreliable", "ci95": None, "supporting_anchors": [],
             "room_length_used_for_scale": False, "room_width_used": False,
             "metric_labels_enabled": False, "used_ground_truth": False,
             "reason": "This test case has no explicit complete room-length/room-width floorplan anchor; V2.5 preserves relative edges and does not apply an absolute scale.",
             "room_length_input_m": None, "room_width_input_m": None}
    scaled = scale_all_edges(prediction.get("objects", []), route)
    write_json(run_root / "scale_route.json", route)
    write_json(run_root / "predictions_metric.json", {
        "room_id": prediction.get("room_id"), "room_type": prediction.get("room_type"),
        "protocol_id": "v25_relative_only_no_floorplan_anchor",
        "units": "VGGT arbitrary units; no metric room anchor",
        "scale_status": route["status"], "scale": None, "scale_ci95": None,
        "scale_confidence": "unreliable", "metric_labels_enabled": False,
        "objects": scaled["objects"], "ground_truth_used": False})
    write_json(run_root / "object_metric_dimensions.json", scaled["metric_doc"])
    write_json(run_root / "object_axis_segments_metric.json", scaled["segment_doc"])
    room_doc = read_json(case_root / "protocols" / "vggt_relative_only" / "room_reconstruction.json")
    room_doc.update({"units": "VGGT arbitrary units", "scale_status": route["status"],
                     "metric_room_length_m": None, "metric_room_width_m": None,
                     "room_metric_identifiability": "not_identifiable_without_explicit_dimension_anchor",
                     "ground_truth_used": False})
    write_json(run_root / "room_reconstruction.json", room_doc)
    shutil.copy2(metric_source / "instance_associations.json", run_root / "instance_associations.json")
    _csv(run_root / "furniture_dimensions.csv", scaled["metric_doc"]["objects"])
    write_json(run_root / "scale_application_audit.json", {
        "formula": "no absolute scale applied; estimated_dimensions_m remains null",
        "route": route["route"], "scale_m_per_vggt_unit": None,
        "no_floorplan_or_room_dimension_anchor": True,
        "relative_edges_preserved": True, "missing_relative_edges_remain_null": True,
        "used_ground_truth": False})
    input_doc = {"schema_version": "1.0", "route": route["route"],
                 "case_id": case_doc["case_id"],
                 "files": [{"path": str(p.resolve()), "bytes": p.stat().st_size, "sha256": sha256(p)}
                           for p in (case_root / "FINAL_PREDICTIONS_FROZEN.json",
                                     case_root / "FINAL_PREDICTIONS_FROZEN.sha256",
                                     metric_source / "predictions.json",
                                     metric_source / "camera_poses.json",
                                     metric_source / "room_cloud_aux.npz",
                                     case_root / "inference_image_list.csv")],
                 "data_isolation": {"furniture_measurements_read": False,
                                    "furniture_measurement_photos_read": False,
                                    "sealed_ground_truth_read": False,
                                    "room_anchor_config_used": False,
                                    "room_length_or_width_inferred_from_area": False,
                                    "used_ground_truth": False}}
    write_json(run_root / "input_manifest.json", input_doc)
    return {"route": route, "scaled": scaled, "input_manifest": input_doc}


def _attach_metric_fields(case_root: Path, run_root: Path) -> Path:
    base = read_json(case_root / "protocols" / "vggt_relative_only" / "predictions.json")
    metric = read_json(run_root / "object_metric_dimensions.json")
    route = read_json(run_root / "scale_route.json")
    metric_by_id = {x["physical_object_id"]: x for x in metric.get("objects", [])}
    merged = copy.deepcopy(base)
    merged["protocol_id"] = "GeoFactor OfficeBlind V2.5 batch · V2.1 relative geometry with explicit plan anchor"
    merged["scale_status"] = route.get("status")
    merged["scale_m_per_vggt_unit"] = route.get("estimated_m_per_unit")
    merged["scale_confidence"] = route.get("confidence", "unreliable")
    merged["metric_labels_enabled"] = False
    merged["metric_label_rendering_enabled"] = route.get("estimated_m_per_unit") is not None
    merged["ground_truth_used"] = False
    merged["objects"] = []
    for original in base.get("objects", []):
        rec = metric_by_id.get(original.get("physical_object_id"))
        if rec is None:
            raise RuntimeError(f"metric output omitted object {original.get('physical_object_id')}")
        obj = copy.deepcopy(original)
        for key in ("relative_dimensions", "estimated_dimensions_m", "estimated_dimensions_interval95_m",
                    "uncertainty", "scale_source", "scale_status", "scale_confidence",
                    "identifiability", "supporting_anchors", "metric_label_status", "axis_segments",
                    "local_axes", "wall_plane_axis_mapping", "dimension_confidence",
                    "dimension_scope_confidence", "dimension_confidence_components"):
            if key in rec:
                obj[key] = copy.deepcopy(rec[key])
        merged["objects"].append(obj)
    path = run_root / "predictions_v2_5.json"
    write_json(path, merged)
    return path


def _write_view_inputs(case_root: Path) -> Path:
    view_root = case_root / "v25_viewer_inputs"
    if view_root.exists():
        needed = [view_root / "predictions.json", view_root / "camera_poses.json",
                  view_root / "dimension_annotations.json", view_root / "inference_image_list.csv",
                  view_root / "room_cloud_rgb.ply", view_root / "blind_input"]
        if any(not p.exists() for p in needed):
            raise FileExistsError(f"incomplete V2.5 viewer input snapshot already exists: {view_root}")
        return view_root
    view_root.mkdir()
    rel = case_root / "protocols" / "vggt_relative_only"
    shutil.copy2(rel / "predictions.json", view_root / "predictions.json")
    shutil.copy2(rel / "camera_poses.json", view_root / "camera_poses.json")
    shutil.copy2(case_root / "dimension_annotations.json", view_root / "dimension_annotations.json")
    shutil.copy2(case_root / "inference_image_list.csv", view_root / "inference_image_list.csv")
    blind_link = view_root / "blind_input"
    try:
        blind_link.symlink_to(case_root / "blind_input", target_is_directory=True)
    except OSError:
        shutil.copytree(case_root / "blind_input", blind_link)
    source_cloud = rel / "room_cloud_relative.npz"
    if not source_cloud.is_file():
        raise FileNotFoundError(source_cloud)
    with np.load(source_cloud, allow_pickle=False) as cloud:
        xyz = cloud["xyz"].astype(np.float32)
        rgb = cloud["rgb"].astype(np.uint8)
    ply = view_root / "room_cloud_rgb.ply"
    with ply.open("wb") as stream:
        stream.write(b"ply\nformat binary_little_endian 1.0\n")
        stream.write(f"element vertex {len(xyz)}\n".encode("ascii"))
        stream.write(b"property float x\nproperty float y\nproperty float z\n")
        stream.write(b"property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        rec = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                        ("r", "u1"), ("g", "u1"), ("b", "u1")])
        rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        stream.write(rec.tobytes())
    return view_root


def finish(case_root: Path, shared_root: Path, run_id: str | None = None) -> dict[str, Any]:
    case_root = case_root.resolve()
    shared_root = shared_root.resolve()
    case_doc = read_json(case_root / "case_manifest.json")
    if not (case_root / "FINAL_PREDICTIONS_FROZEN.json").is_file():
        raise FileNotFoundError("V2.1 inference must finish and freeze before metric postprocessing")
    metric_source = _relative_metric_source(case_root)
    run_id = run_id or f"v25_metric_{case_doc['case_id']}"
    run_root = case_root / "runs" / run_id
    if run_root.exists():
        raise FileExistsError(run_root)
    anchor_cfg = case_root / (case_doc.get("plan_anchor_config") or "")
    route_choice = ("both" if case_doc.get("room_length_m") is not None
                    and case_doc.get("room_width_m") is not None else "none")
    if route_choice == "both":
        wall = shared_root / "config" / "metric_scale_v25" / "room_wall_method.yaml"
        length = shared_root / "config" / "metric_scale_v25" / "room_length_method.yaml"
        result = run_meter(SimpleNamespace(project_root=case_root, v21_root=metric_source,
                                           v22_source=shared_root, anchor_config=anchor_cfg,
                                           wall_config=wall, length_config=length,
                                           run_id=run_id, route="both"))
        route = read_json(run_root / "scale_route.json")
    else:
        run_root.mkdir(parents=True)
        result = {"status": "COMPLETED_NO_PLAN_RELATIVE_ONLY", "run_id": run_id,
                  "route": "no_floorplan_anchor_relative_only", "n_objects": None,
                  "estimated_edge_count": 0, "edge_counts": {"L": 0, "W": 0, "H": 0}}
        no_plan = _write_relative_route(case_root, run_root, metric_source, case_doc)
        route = no_plan["route"]
    predictions_path = _attach_metric_fields(case_root, run_root)
    frozen = freeze(run_root)
    view_root = _write_view_inputs(case_root)
    viewer = build_viewer(run_root / "viewer_v25_metric.html",
                          run_root / "viewer_v25_metric_manifest.json",
                          predictions_override=predictions_path, project_root=view_root)
    route = read_json(run_root / "scale_route.json")
    report = {
        "case_id": case_doc["case_id"], "room_type": case_doc["room_type"],
        "floorplan_id": case_doc.get("floorplan_id"), "anchor_status": case_doc.get("anchor_status"),
        "plan_room_length_input_m": case_doc.get("room_length_m"),
        "plan_room_width_input_m": case_doc.get("room_width_m"),
        "selected_scale_m_per_vggt_unit": route.get("estimated_m_per_unit"),
        "selected_route": route.get("selected_route", route.get("route")),
        "scale_status": route.get("status"), "confidence": route.get("confidence"),
        "ci95": route.get("ci95"), "supporting_anchors": route.get("supporting_anchors", []),
        "n_objects": len(read_json(run_root / "predictions_metric.json").get("objects", [])),
        "edge_counts": read_json(run_root / "object_metric_dimensions.json").get("relative_edges_by_axis", {}),
        "freeze_manifest_sha256": sha256(run_root / "FINAL_PREDICTIONS_FROZEN.json"),
        "viewer_sha256": viewer["viewer_sha256"], "used_ground_truth": False,
        "plan_geometry_registration": "not claimed; dimension labels are scale anchors only",
        "evaluator_run": False}
    write_json(run_root / "case_result.json", report)
    lines = [
        f"# V2.5 test case: {case_doc['case_id']}", "",
        f"- Room type: `{case_doc['room_type']}`; floorplan: `{case_doc.get('floorplan_id')}`",
        f"- Anchor status: `{case_doc.get('anchor_status')}`",
        f"- Plan input: length={case_doc.get('room_length_m')} m, width={case_doc.get('room_width_m')} m",
        f"- Selected scale: `{route.get('estimated_m_per_unit')}` m/VGGT unit; status `{route.get('status')}`, confidence `{route.get('confidence')}`",
        f"- Freeze SHA-256: `{report['freeze_manifest_sha256']}`",
        f"- Viewer SHA-256: `{viewer['viewer_sha256']}`",
        "- Boxes and point-cloud geometry use the V2.1 scale-free protocol; metric values are separate estimates.",
        "- No furniture measurements or sealed Ground Truth were used.",
        "- No independent evaluator was run for this batch case.", ""]
    (run_root / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-root", type=Path, required=True)
    parser.add_argument("--shared-root", type=Path, required=True)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    print(json.dumps(finish(args.case_root, args.shared_root, args.run_id), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
