from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from metric_scale.common import environment_record, read_json, sha256_file, write_json


def _source_record(path: Path, role: str) -> dict[str, Any]:
    return {"path": str(path.resolve()), "role": role,
            "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _positive_or_none(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x > 0 else None


def _vector3(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) not in (2, 3):
        return None
    v = [float(x) for x in value]
    if len(v) == 2:
        v.append(0.0)
    norm = float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm <= 1e-9:
        return None
    return [x / norm for x in v]


def _relative_axis(obj: dict[str, Any], axis: str) -> tuple[float | None, str | None]:
    dim = (obj.get("dimensions") or {}).get(axis) or {}
    value = _positive_or_none(dim.get("observed_extent_relative"))
    if value is not None:
        return value, "dimensions.observed_extent_relative"
    value = _positive_or_none((obj.get("observed_extent") or {}).get(axis))
    if value is not None:
        return value, "observed_extent"
    return None, None


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["physical_object_id", "room_id", "room_type", "category", "name", "L", "W", "H",
              "L_relative", "W_relative", "H_relative", "L_confidence", "W_confidence", "H_confidence",
              "scale_source", "scale_confidence", "geometry_model", "surface_completeness"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in rows:
            row = {key: item.get(key) for key in ("physical_object_id", "room_id", "room_type", "category", "name",
                                                   "scale_source", "scale_confidence", "geometry_model", "surface_completeness")}
            for axis in "LWH":
                row[axis] = item["estimated_dimensions_m"].get(axis)
                row[f"{axis}_relative"] = item["relative_dimensions"].get(axis, {}).get("value")
                row[f"{axis}_confidence"] = item["relative_dimensions"].get(axis, {}).get("confidence")
            writer.writerow(row)


def _write_furniture_csv(path: Path, objects: list[dict[str, Any]]) -> None:
    fields = ["physical_object_id", "room_id", "room_type", "category", "name", "L", "W", "H",
              "L_confidence", "W_confidence", "H_confidence", "L_uncertainty", "W_uncertainty", "H_uncertainty",
              "scale_source", "scale_confidence", "surface_completeness"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in objects:
            row = {key: item.get(key) for key in ("physical_object_id", "room_id", "room_type", "category", "name",
                                                  "scale_source", "scale_confidence", "surface_completeness")}
            for axis in "LWH":
                row[axis] = item["estimated_dimensions_m"].get(axis)
                rel = item["relative_dimensions"].get(axis)
                row[f"{axis}_confidence"] = rel.get("confidence") if rel else None
                row[f"{axis}_uncertainty"] = item["uncertainty"].get(axis, {}).get("metric_geometry_sigma_m")
            writer.writerow(row)


def run(args: argparse.Namespace) -> dict[str, Any]:
    project = args.project_root.resolve()
    v21 = args.v21_root.resolve()
    route_run = args.length_run_root.resolve()
    run_root = project / "runs" / args.run_id
    if run_root.exists():
        raise FileExistsError(f"run already exists; refusing to overwrite: {run_root}")
    run_root.mkdir(parents=True, exist_ok=False)

    v21_freeze = v21 / "FINAL_PREDICTIONS_FROZEN.json"
    v21_sum_path = v21 / "FINAL_PREDICTIONS_FROZEN.sha256"
    if not v21_freeze.is_file() or not v21_sum_path.is_file():
        raise FileNotFoundError("V2.1 frozen prediction manifest/checksum missing")
    if sha256_file(v21_freeze) != v21_sum_path.read_text(encoding="ascii").split()[0]:
        raise RuntimeError("V2.1 frozen prediction checksum mismatch")

    route_path = route_run / "scale_route_A_office_v22_length_corrected.json"
    route = read_json(route_path)
    if route.get("anchor_axis") != "room_length" or route.get("width_anchor_used") is not False:
        raise ValueError("expected corrected V2.2 route with room_length anchor and width unused")
    scale = _positive_or_none(route.get("estimated_m_per_unit"))
    if scale is None:
        raise ValueError("corrected room-length route did not produce an approximate scale candidate")
    route_meta = read_json(route_run / "run.json")
    route_input_manifest = route_run / "input_manifest.json"
    registered_route = next((x for x in route_meta.get("output_files", [])
                             if x.get("relative_path", "").endswith("scale_route_A_office_v22_length_corrected.json")), None)
    if not registered_route or registered_route.get("sha256") != sha256_file(route_path):
        raise RuntimeError("room-length scale input is not covered by its V2.3 run output hashes")

    prediction = read_json(v21 / "predictions.json")
    objects = prediction.get("objects", [])
    metric_objects = []
    segments = []
    relative_counts = {axis: 0 for axis in "LWH"}
    estimated_counts = {axis: 0 for axis in "LWH"}
    for obj in objects:
        rel_values: dict[str, Any] = {}
        estimated: dict[str, float | None] = {}
        uncertainty: dict[str, Any] = {}
        intervals: dict[str, Any] = {}
        for axis in "LWH":
            rel, source_field = _relative_axis(obj, axis)
            dim = (obj.get("dimensions") or {}).get(axis) or {}
            rel_values[axis] = (None if rel is None else {"value": rel, "unit": "VGGT units",
                                                         "source_field": source_field,
                                                         "confidence": dim.get("confidence"),
                                                         "uncertainty_vggt_units": dim.get("uncertainty"),
                                                         "identifiability_v21": dim.get("identifiability")})
            if rel is None:
                estimated[axis] = None
                intervals[axis] = None
                uncertainty[axis] = {"geometry_uncertainty_vggt_units": dim.get("uncertainty"),
                                     "scale_ci95_m_per_vggt_unit": route.get("ci95"),
                                     "combined_interval_95_m": None,
                                     "scope": "unobservable relative edge; not imputed"}
                continue
            relative_counts[axis] += 1
            estimated[axis] = float(rel * scale)
            estimated_counts[axis] += 1
            geom_sigma = _positive_or_none(dim.get("uncertainty"))
            uncertainty[axis] = {"geometry_uncertainty_vggt_units": geom_sigma,
                                 "geometry_uncertainty_m_at_candidate_scale": (float(geom_sigma * scale)
                                                                               if geom_sigma is not None else None),
                                 "scale_ci95_m_per_vggt_unit": route.get("ci95"),
                                 "combined_interval_95_m": None,
                                 "scope": "scale candidate is low-confidence partial length proxy; no 95% interval available"}
            intervals[axis] = None

        axis_segments = []
        center = obj.get("center")
        local_axes = obj.get("local_axes") or {}
        if isinstance(center, list) and len(center) == 3:
            center = [float(x) for x in center]
            for axis in "LWH":
                rel_record = rel_values[axis]
                if rel_record is None:
                    continue
                axis_vector = _vector3(local_axes.get(axis))
                if axis_vector is None:
                    continue
                rel = float(rel_record["value"])
                p0 = [center[i] - 0.5 * rel * axis_vector[i] for i in range(3)]
                p1 = [center[i] + 0.5 * rel * axis_vector[i] for i in range(3)]
                line = {"physical_object_id": obj.get("physical_object_id"), "axis": axis,
                        "relative_length_vggt_units": rel,
                        "relative_endpoints_vggt_units": [p0, p1],
                        "estimated_length_m": estimated[axis],
                        "estimated_endpoints_m": [[scale * x for x in p0], [scale * x for x in p1]],
                        "scale_source": "V2.2_method_room_length_corrected_partial",
                        "scale_confidence": "low",
                        "geometry_axis_source": "V2.1 predictions.local_axes"}
                axis_segments.append(line)
                segments.append(line)
        has_any = any(v is not None for v in estimated.values())
        metric_objects.append({"physical_object_id": obj.get("physical_object_id"),
                               "room_id": obj.get("room_id"), "room_type": obj.get("room_type"),
                               "category": obj.get("category"), "name": obj.get("name"),
                               "relative_dimensions": rel_values,
                               "estimated_dimensions_m": estimated,
                               "estimated_dimensions_interval95_m": intervals,
                               "uncertainty": uncertainty,
                               "scale_source": "V2.2_method_room_length_corrected_partial",
                               "scale_m_per_vggt_unit": scale,
                               "scale_confidence": "low",
                               "status": "approximate_estimated_not_measured" if has_any else "no_relative_edge_available",
                               "identifiability": "relative_edge_scaled_with_partial_room_length_candidate" if has_any else "not_identifiable_geometry_edge_missing",
                               "supporting_anchors": route.get("supporting_anchors", []),
                               "room_length_partial": True,
                               "geometry_model": obj.get("geometry_model"),
                               "surface_completeness": obj.get("surface_completeness"),
                               "observed_views": obj.get("observed_views"),
                               "axis_segments": axis_segments,
                               "used_ground_truth": False})

    metric_doc = {"schema_version": "1.0", "method": "V2.1 relative edges multiplied by corrected V2.2 room_length scale candidate",
                  "scale_m_per_vggt_unit": scale, "scale_confidence": "low",
                  "scale_ci95": None, "scale_status": route.get("status"),
                  "metric_labels_enabled": False,
                  "relative_axis_counts": relative_counts,
                  "estimated_axis_counts": estimated_counts,
                  "n_physical_objects": len(metric_objects),
                  "objects": metric_objects, "used_ground_truth": False}
    predictions = {"room_id": prediction.get("room_id"), "room_type": prediction.get("room_type"),
                   "protocol_id": "v22_room_length_all_v21_edges",
                   "units": "metres estimated (approximate; partial room length scale)",
                   "scale_status": route.get("status"), "scale": scale,
                   "scale_ci95": None, "scale_confidence": "low",
                   "metric_labels_enabled": False,
                   "room_length_used": True, "room_width_used": False,
                   "objects": [{"physical_object_id": item["physical_object_id"],
                                "category": item["category"], "name": item["name"],
                                "L": item["estimated_dimensions_m"]["L"],
                                "W": item["estimated_dimensions_m"]["W"],
                                "H": item["estimated_dimensions_m"]["H"],
                                "L_confidence": item["relative_dimensions"]["L"].get("confidence") if item["relative_dimensions"]["L"] else None,
                                "W_confidence": item["relative_dimensions"]["W"].get("confidence") if item["relative_dimensions"]["W"] else None,
                                "H_confidence": item["relative_dimensions"]["H"].get("confidence") if item["relative_dimensions"]["H"] else None,
                                "estimated_dimensions_m": item["estimated_dimensions_m"],
                                "estimated_dimensions_interval95_m": item["estimated_dimensions_interval95_m"],
                                "scale_source": item["scale_source"], "scale_confidence": "low",
                                "ground_truth_used": False} for item in metric_objects],
                   "ground_truth_used": False}
    room_eval = {"room_id": prediction.get("room_id"), "room_type": prediction.get("room_type"),
                 "units": "VGGT arbitrary units", "scale_status": "partial_extent",
                 "room_extent_horizontal_vertical": {"X": None, "Y": None, "status": "partial_extent"},
                 "calibration_inputs_excluded": ["room_length"],
                 "room_length_width_calibration_inputs_excluded_from_accuracy": True,
                 "ground_truth_used": False}

    write_json(run_root / "scale_route_A_office_v22_length_corrected.json", route)
    write_json(run_root / "scale_application_audit.json", {
        "formula": "estimated_edge_m = v21_relative_edge_vggt_units * scale_m_per_vggt_unit",
        "scale_m_per_vggt_unit": scale,
        "scale_route_sha256": sha256_file(route_path),
        "room_length_anchor_m": route.get("room_length_anchor_m"),
        "room_length_relative_proxy_vggt_units": route.get("door_window_center_span_relative"),
        "room_width_used": False,
        "all_available_relative_edges_scaled": True,
        "confidence_or_view_threshold_added_on_edge_conversion": False,
        "v21_missing_edges_remain_null": True,
        "relative_axis_counts": relative_counts,
        "estimated_axis_counts": estimated_counts,
        "no_total_metric_interval_available": True,
        "scale_confidence": "low",
        "used_ground_truth": False})
    write_json(run_root / "object_metric_dimensions.json", metric_doc)
    write_json(run_root / "predictions_metric.json", predictions)
    write_json(run_root / "object_axis_segments_metric.json", {
        "schema_version": "1.0", "coordinate_frame": "V2.1 R01; X/Y horizontal, Z up",
        "units": "VGGT units and approximate metres", "segments": segments,
        "scaled_segment_count": len(segments), "used_ground_truth": False})
    _write_furniture_csv(run_root / "furniture_dimensions.csv", metric_objects)
    write_json(run_root / "room_reconstruction.json", room_eval)
    shutil.copy2(v21 / "instance_associations.json", run_root / "instance_associations.json")
    shutil.copy2(route_path, run_root / "scale_route_A_office_v22_length_corrected.json")

    input_paths = [
        (v21 / "FINAL_PREDICTIONS_FROZEN.json", "V2.1 frozen prediction manifest"),
        (v21 / "FINAL_PREDICTIONS_FROZEN.sha256", "V2.1 freeze checksum file"),
        (v21 / "predictions.json", "V2.1 relative object edges"),
        (v21 / "instance_associations.json", "V2.1 associations"),
        (v21 / "room_cloud_aux.npz", "V2.1 relative room point cloud"),
        (route_path, "corrected V2.2 method scale candidate; immutable input"),
        (route_input_manifest, "hash manifest for the corrected room-length scale input"),
        (route_run / "FINAL_PREDICTIONS_FROZEN.json", "corrected scale-route run freeze manifest"),
    ]
    input_manifest = {"schema_version": "1.0", "files": [_source_record(path, role) for path, role in input_paths],
                      "formula": "d_m = s_length * d_relative_v21; apply to all non-null V2.1 relative edges",
                      "data_isolation": {"office_furniture_measurements_read_in_inference": False,
                                         "office_furniture_measurement_photos_read_in_inference": False,
                                         "sealed_ground_truth_read_in_inference": False,
                                         "room_length_read_only_from_allowed_config_in_scale_route": True,
                                         "room_width_used": False,
                                         "all_relative_edges_scaled_without_extra_confidence_gate": True,
                                         "v21_unobserved_axes_fabricated": False,
                                         "gpu_used": False, "model_forward_rerun": False}}
    write_json(run_root / "input_manifest.json", input_manifest)
    report = ["# 所有 V2.1 可用物体边长的米制估计", "",
              f"以 corrected room_length 路线的低置信度 scale candidate `s={scale:.9f} m/VGGT unit` 缩放 V2.1 每个对象已有的 relative L/W/H edge：`d_m=s*d_relative`。room_width 没有参与本 run。",
              f"V2.1 有 {len(metric_objects)} 个 physical objects；relative edge 计数 L/W/H={relative_counts}，已换算计数={estimated_counts}。当前 V2.1 的 null edge（例如 wall-plane 不可观测厚度）继续为 null，不补造完整 cuboid。",
              "所有结果是 `estimated/approximate`，不是实测。Scale CI 未提供，所以 per-object CI 留空；几何标准差仅按当前 scale 候选传播，未包含 partial room-length proxy 的系统误差。",
              "对象置信度和视角数照常记录，但不再用 V2.2 的 axis confidence/view-count gate 排除已存在的 relative edge；V2.1 没有 relative edge 的轴仍不输出估计值。", "",
              f"Scale source: `V2.2_method_room_length_corrected_partial`; anchor: `room_length={route.get('room_length_anchor_m')} m`; door/window center-span proxy: `{route.get('door_window_center_span_relative')} VGGT units`; confidence low; complete long-wall pairs={route.get('complete_longitudinal_pair_count')}.", "",
              "冻结后运行独立家具 evaluator；房间长宽校准输入未用作独立准确率证据。完整 run/hash 和数据边界见 input_manifest.json / run.json。", ""]
    (run_root / "report.md").write_text("\n".join(report), encoding="utf-8")

    outputs = []
    for path in sorted(run_root.rglob("*")):
        if path.is_file() and path.name != "run.json":
            outputs.append({"relative_path": path.relative_to(project).as_posix(),
                            "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    code_files = [Path(__file__).resolve(), Path(_relative_axis.__code__.co_filename).resolve()]
    run_record = {"schema_version": "1.0", "run_id": args.run_id,
                  "status": "COMPLETED_ALL_AVAILABLE_V21_RELATIVE_EDGES_SCALED_LOW_CONFIDENCE",
                  "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "scale_m_per_vggt_unit": scale, "scale_status": route.get("status"),
                  "scale_confidence": "low", "room_length_used": True, "room_width_used": False,
                  "input_manifest_sha256": sha256_file(run_root / "input_manifest.json"),
                  "data_isolation": input_manifest["data_isolation"],
                  "code_sha256": [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in code_files],
                  "environment": environment_record(),
                  "freeze_and_evaluation": {"prediction_frozen": False, "evaluator_run": False,
                                             "evaluator_output_used_for_tuning": False},
                  "output_files": outputs, "used_ground_truth": False}
    write_json(run_root / "run.json", run_record)
    return run_record


def main() -> int:
    parser = argparse.ArgumentParser(description="Scale every available V2.1 relative cuboid edge using the corrected room-length estimate.")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--v21-root", type=Path, required=True)
    parser.add_argument("--length-run-root", type=Path, required=True)
    parser.add_argument("--run-id", default="office_235_v22_length_all_v21_edges")
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({"status": result["status"], "run_id": result["run_id"],
                      "scale_m_per_vggt_unit": result["scale_m_per_vggt_unit"],
                      "gpu_used": False}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
