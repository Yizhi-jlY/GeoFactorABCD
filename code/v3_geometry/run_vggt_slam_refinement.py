"""Run the official VGGT-SLAM 2.0 backend as an isolated V3 geometry candidate.

The frozen V3 point maps, cameras, masks, associations and predictions remain
read-only.  This adapter feeds the same 23 RGB views to VGGT-SLAM, captures its
SL(4)-optimized per-view point maps/cameras, and binds the output to the original
V3 prediction freeze.  Loop retrieval is disabled in this first experiment;
adjacent overlapping submaps still go through the official SL(4) pose graph.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from geometry_core import pad_transform, reprojection_audit, transform_rgb_to_network, transform_record


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _verify_metric_freeze(metric_root: Path) -> tuple[dict[str, Any], str]:
    freeze_path = metric_root / "V3_METRIC_PREDICTIONS_FROZEN.json"
    sidecar = metric_root / "V3_METRIC_PREDICTIONS_FROZEN.sha256"
    if not freeze_path.is_file() or not sidecar.is_file():
        raise RuntimeError("V3 predictions must be frozen before the SLAM candidate run")
    digest = _sha256(freeze_path)
    if sidecar.read_text(encoding="ascii").split()[0] != digest:
        raise RuntimeError("V3 prediction freeze sidecar mismatch")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    for row in freeze.get("files", []):
        path = metric_root / row["path"]
        if (not path.is_file() or path.stat().st_size != row.get("bytes")
                or _sha256(path) != row.get("sha256")):
            raise RuntimeError(f"frozen V3 input changed: {row.get('path')}")
    return freeze, digest


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _camera_centers(camera_doc: dict[str, Any]) -> dict[str, np.ndarray]:
    result = {}
    for row in camera_doc.get("poses", []):
        oid = str(row.get("observation_id", ""))
        c2w = row.get("camera_to_world_room")
        if oid and c2w is not None:
            c2w = np.asarray(c2w, dtype=np.float64)
            if c2w.shape == (4, 4) and np.isfinite(c2w[:3, 3]).all():
                result[oid] = c2w[:3, 3]
    return result


def _sequence_order(rows: list[dict[str, str]], camera_doc: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    """Order views by nearest V3 camera center so flow tracking sees nearby views."""
    centers = _camera_centers(camera_doc)
    if len(centers) < 3 or any(str(row["observation_id"]) not in centers for row in rows):
        return rows, "inference_image_list_order_fallback"
    by_id = {str(row["observation_id"]): row for row in rows}
    remaining = set(by_id)
    first = str(rows[0]["observation_id"])
    ordered = [first]
    remaining.remove(first)
    while remaining:
        current = centers[ordered[-1]]
        next_id = min(remaining, key=lambda oid: (float(np.linalg.norm(centers[oid] - current)), oid))
        ordered.append(next_id)
        remaining.remove(next_id)
    return [by_id[oid] for oid in ordered], "greedy_nearest_v3_camera_center_for_stream_order_only"


def prepare_inputs(project_root: Path, metric_root: Path, out: Path) -> dict[str, Any]:
    project_root = project_root.resolve()
    metric_root = metric_root.resolve()
    out = out.resolve()
    if (out / "input").exists():
        raise FileExistsError(f"refusing to overwrite VGGT-SLAM input directory: {out / 'input'}")
    out.mkdir(parents=True, exist_ok=True)
    _, prediction_freeze_sha = _verify_metric_freeze(metric_root)
    image_list_path = project_root / "inference_image_list.csv"
    camera_path = project_root / "camera_poses.json"
    room_path = project_root / "baseline_v2" / "room_frame.json"
    geometry_path = (project_root / "baseline_v2" / "inference_runs" / "run_001"
                     / "model_outputs" / "reconstruction_retry" / "geometry.npz")
    blind_root = project_root / "blind_input"
    if not all(p.is_file() for p in (image_list_path, camera_path, room_path, geometry_path)):
        missing = [str(p) for p in (image_list_path, camera_path, room_path, geometry_path) if not p.is_file()]
        raise FileNotFoundError(f"required blind V3 inputs are missing: {missing}")

    image_rows = _read_rows(image_list_path)
    camera_doc = json.loads(camera_path.read_text(encoding="utf-8"))
    pose_by_id = {str(p["observation_id"]): p for p in camera_doc.get("poses", [])}
    rows, ordering_method = _sequence_order(image_rows, camera_doc)
    geom = np.load(geometry_path, allow_pickle=False)
    geometry_ids = [str(x) for x in geom["observation_ids"].tolist()]
    geometry_index = {key: i for i, key in enumerate(geometry_ids)}
    if any(str(row["observation_id"]) not in geometry_index for row in rows):
        raise ValueError("the V3 image list and VGGT geometry view IDs differ")

    input_dir = out / "input"
    rgb_dir = input_dir / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=False)

    manifest_rows = []
    intrinsics = []
    for sequence_index, row in enumerate(rows):
        view_id = str(row["observation_id"])
        geo_i = geometry_index[view_id]
        pose = pose_by_id[view_id]
        Knet = np.asarray(pose["intrinsics_network_518"], dtype=np.float64)
        intrinsics.append(Knet)
        source = blind_root / row["normalized_path"]
        if not source.is_file():
            source = blind_root / row["original_path"]
        if not source.is_file():
            raise FileNotFoundError(f"model input image missing: {source}")
        with Image.open(source) as image:
            rgb = np.asarray(image.convert("RGB"))
        height, width = rgb.shape[:2]
        transform = pad_transform(width, height)
        rgb_net = transform_rgb_to_network(rgb, transform, fill=255)
        image_out = rgb_dir / f"{sequence_index:06d}.png"
        Image.fromarray(rgb_net, mode="RGB").save(image_out, optimize=True)

        manifest_rows.append({
            "sequence_index": sequence_index,
            "observation_id": view_id,
            "source_kind": row.get("source_kind", ""),
            "source_video": row.get("source_video", ""),
            "frame_index": row.get("frame_index", ""),
            "timestamp_ms": row.get("timestamp_ms", ""),
            "original_path": row["original_path"],
            "normalized_path": row["normalized_path"],
            "input_file": f"rgb/{image_out.name}",
            "input_sha256": _sha256(image_out),
            "original_width": width,
            "original_height": height,
            "vggt_transform": json.dumps(transform_record(transform), ensure_ascii=False),
            "base_camera_intrinsics_network_518": Knet.tolist(),
        })

    Karray = np.stack(intrinsics)
    Kmedian = np.median(Karray, axis=0)
    with (out / "input_manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)
    input_summary = {
        "schema_version": "1.0",
        "status": "VGGT_SLAM_OFFICE235_INPUTS_PREPARED",
        "prediction_freeze_sha256": prediction_freeze_sha,
        "input_view_count": len(manifest_rows),
        "source_ordering": ordering_method,
        "ground_truth_used": False,
        "metric_scale_used_by_vggt_slam": False,
        "room_anchor_used_as_vggt_slam_input": False,
        "shared_intrinsics_median_network_518": Kmedian.tolist(),
        "shared_intrinsics_spread_network_518": {
            axis: {"min": float(np.min(Karray[:, i, j])), "median": float(np.median(Karray[:, i, j])),
                   "max": float(np.max(Karray[:, i, j]))}
            for axis, (i, j) in {"fx": (0, 0), "fy": (1, 1), "cx": (0, 2), "cy": (1, 2)}.items()},
        "distortion_metadata_available": False,
        "curved_rgb_edges_are_not_geometric_constraints": True,
        "source_sha256": {"image_list": _sha256(image_list_path), "camera_poses": _sha256(camera_path),
                          "room_frame": _sha256(room_path), "geometry": _sha256(geometry_path),
                          "metric_summary": _sha256(metric_root / "v3_metric_scale_summary.json")},
        "sequence_manifest_sha256": _sha256(out / "input_manifest.csv"),
    }
    summary_path = out / "input_preparation_summary.json"
    summary_path.write_text(json.dumps(input_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return input_summary


def _null_loop_retriever_class():
    class NullLoopRetriever:
        def __init__(self, *args, **kwargs):
            pass

        def get_all_submap_embeddings(self, submap):
            import torch
            return torch.zeros((len(submap.get_all_frames()), 1), dtype=torch.float32)

        def find_loop_closures(self, *args, **kwargs):
            return []
    return NullLoopRetriever


def _export_solver_map(solver: Any, input_root: Path, manifest_path: Path, out: Path) -> dict[str, Path]:
    from vggt_slam.slam_utils import decompose_camera
    manifest_rows = _read_rows(manifest_path)
    row_by_index = {int(r["sequence_index"]): r for r in manifest_rows}
    occurrences: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for submap in solver.map.ordered_submaps_by_key():
        point_maps, frame_ids, valid_masks = submap.get_points_list_in_world_frame(solver.graph)
        projection_matrices = submap.get_all_poses_world(solver.graph, give_camera_mat=True)
        for local_index, path_str in enumerate(submap.img_names):
            match = re.search(r"(\d+)$", Path(path_str).stem)
            if not match:
                raise ValueError(f"sequence image has no integer ID: {path_str}")
            sequence_index = int(match.group(1))
            if sequence_index not in row_by_index:
                raise ValueError(f"unexpected sequence frame index {sequence_index}")
            point_map = np.asarray(point_maps[local_index], dtype=np.float32)
            confidence = np.asarray(submap.conf[local_index], dtype=np.float32)
            valid_mask = np.asarray(valid_masks[local_index], dtype=bool)
            projection = np.asarray(projection_matrices[local_index], dtype=np.float64)
            K, R_c2w, center_c2w, matrix_scale = decompose_camera(projection[:3, :])
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :3] = R_c2w
            c2w[:3, 3] = center_c2w
            E = np.linalg.inv(c2w)[:3, :]
            audit = reprojection_audit(point_map, E, K, valid_pixels=valid_mask, stride=16)
            input_row = row_by_index[sequence_index]
            rgb_path = input_root / input_row["input_file"]
            with Image.open(rgb_path) as image:
                rgb_net = np.asarray(image.convert("RGB"), dtype=np.uint8)
            occurrences[sequence_index].append({
                "point_map": point_map, "confidence": confidence, "valid_mask": valid_mask,
                "E": E, "K": K, "c2w": c2w, "matrix_scale": float(matrix_scale),
                "audit": audit,
                "mean_confidence": float(np.mean(confidence[np.isfinite(confidence)])) if np.isfinite(confidence).any() else 0.0,
                "rgb_net": rgb_net, "submap_id": int(submap.get_id())})

    indices = sorted(row_by_index)
    missing = [i for i in indices if i not in occurrences]
    if missing:
        raise RuntimeError(f"VGGT-SLAM did not emit point maps for sequence indices {missing}")
    shape = occurrences[indices[0]][0]["point_map"].shape
    N = len(indices)
    world_points = np.zeros((N, *shape), dtype=np.float32)
    conf = np.zeros((N, *shape[:2]), dtype=np.float32)
    valid_masks = np.zeros((N, *shape[:2]), dtype=bool)
    ext = np.zeros((N, 3, 4), dtype=np.float64)
    intr = np.zeros((N, 3, 3), dtype=np.float64)
    intr_original = np.zeros((N, 3, 3), dtype=np.float64)
    c2w = np.zeros((N, 4, 4), dtype=np.float64)
    transforms = np.zeros((N, 3, 3), dtype=np.float64)
    original_sizes = np.zeros((N, 2), dtype=np.int32)
    depth = np.zeros((N, *shape[:2]), dtype=np.float32)
    rgb_net = np.zeros((N, *shape[:2], 3), dtype=np.uint8)
    pose_rows = []
    duplicates = []
    for i, seq_index in enumerate(indices):
        rows = occurrences[seq_index]
        rows.sort(key=lambda r: (-r["mean_confidence"], r["audit"].get("median_px") or float("inf")))
        chosen = rows[0]
        world_points[i] = chosen["point_map"]
        conf[i] = chosen["confidence"]
        valid_masks[i] = chosen["valid_mask"]
        ext[i] = chosen["E"]
        intr[i] = chosen["K"]
        c2w[i] = chosen["c2w"]
        rgb_net[i] = chosen["rgb_net"]
        row = row_by_index[seq_index]
        transform_doc = json.loads(row["vggt_transform"])
        affine = np.asarray(transform_doc["affine_original_to_network"], dtype=np.float64)
        transforms[i] = affine
        original_sizes[i] = [int(row["original_width"]), int(row["original_height"])]
        intr_original[i] = np.linalg.inv(affine) @ chosen["K"]
        cam_points = chosen["point_map"].astype(np.float64) @ chosen["E"][:, :3].T + chosen["E"][:, 3]
        depth[i] = np.where(np.isfinite(cam_points[..., 2]) & (cam_points[..., 2] > 0),
                            cam_points[..., 2], 0).astype(np.float32)
        pose_rows.append({"observation_id": row["observation_id"], "sequence_index": seq_index,
            "ext_world_to_camera_slam": chosen["E"].tolist(), "camera_to_world_slam": chosen["c2w"].tolist(),
            "intrinsics_network_518": chosen["K"].tolist(), "intrinsics_original_px": intr_original[i].tolist(),
            "source_submap_id": chosen["submap_id"],
            "duplicate_submap_count": len(rows), "self_reprojection_audit": chosen["audit"]})
        if len(rows) > 1:
            diff = [float(np.nanmedian(np.linalg.norm(r["point_map"]-chosen["point_map"], axis=-1))) for r in rows[1:]]
            duplicates.append({"observation_id": row["observation_id"], "duplicate_count": len(rows),
                "median_point_disagreement_slam_units": diff})

    npz_path = out / "geometry_vggt_slam.npz"
    np.savez_compressed(npz_path, world_points=world_points, conf=conf, valid_masks=valid_masks,
        depth=depth, ext=ext, intr=intr, intr_original=intr_original, camera_to_world=c2w,
        transforms=transforms, original_sizes=original_sizes, rgb_net=rgb_net,
        observation_ids=np.asarray([row_by_index[i]["observation_id"] for i in indices], dtype="U128"),
        sequence_indices=np.asarray(indices, dtype=np.int32))
    pose_path = out / "camera_poses_vggt_slam.json"
    pose_path.write_text(json.dumps({"schema_version": "1.0", "status": "VGGT_SLAM_SL4_CAMERA_CANDIDATE",
        "coordinate_frame": "VGGT-SLAM global projective frame; not aligned to V3 room frame",
        "ground_truth_used": False, "poses": pose_rows, "duplicate_submap_diagnostics": duplicates},
        ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    audit_values = [p["self_reprojection_audit"] for p in pose_rows if p["self_reprojection_audit"].get("median_px") is not None]
    summary = {"status": "VGGT_SLAM_GEOMETRY_CANDIDATE_EXPORTED", "view_count": N,
        "submap_count": len(list(solver.map.ordered_submaps_by_key())), "point_map_shape": list(shape),
        "duplicate_view_count": len(duplicates),
        "self_reprojection_median_px": float(np.median([x["median_px"] for x in audit_values])) if audit_values else None,
        "self_reprojection_p95_px": float(np.median([x["p95_px"] for x in audit_values if x.get("p95_px") is not None])) if audit_values else None,
        "candidate_promoted": False, "ground_truth_used": False}
    summary_path = out / "vggt_slam_geometry_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return {"geometry": npz_path, "camera_poses": pose_path, "summary": summary_path}


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vggt-slam-root", type=Path, required=True)
    parser.add_argument("--vggt-package-root", type=Path, required=True)
    parser.add_argument("--vggt-weights", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--submap-size", type=int, default=10)
    parser.add_argument("--max-loops", type=int, default=0)
    args = parser.parse_args()
    if args.max_loops != 0:
        raise ValueError("this first candidate run disables external SALAD loop retrieval")
    result = run_candidate(args.metric_root, args.project_root, args.out,
        args.vggt_slam_root, args.vggt_package_root, args.vggt_weights,
        args.gpu, args.submap_size, args.max_loops)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def run_candidate(metric_root: Path, project_root: Path, out: Path,
                  vggt_slam_root: Path, vggt_package_root: Path, weights_path: Path,
                  gpu: int, submap_size: int, max_loops: int = 0) -> dict[str, Any]:
    metric_root = metric_root.resolve(); project_root = project_root.resolve(); out = out.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite VGGT-SLAM V3 candidate: {out}")
    base_freeze, base_freeze_sha = _verify_metric_freeze(metric_root)
    out.mkdir(parents=True, exist_ok=False)
    inputs = prepare_inputs(project_root, metric_root, out)
    input_root = out / "input"
    backend_root = out / "backend_output"
    backend_root.mkdir()
    image_dir = input_root / "rgb"
    vggt_slam_root = vggt_slam_root.resolve(); vggt_package_root = vggt_package_root.resolve()
    weights_path = weights_path.resolve()
    if not all(p.exists() for p in (vggt_slam_root / "main.py", vggt_package_root / "vggt", weights_path)):
        raise FileNotFoundError("VGGT-SLAM source, VGGT package or model weights are missing")

    sys.path[:0] = [str(vggt_slam_root), str(vggt_package_root)]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import types
    salad_pkg = types.ModuleType("salad"); salad_eval = types.ModuleType("salad.eval")
    salad_eval.load_model = lambda *args, **kwargs: None
    salad_pkg.eval = salad_eval
    sys.modules.setdefault("salad", salad_pkg); sys.modules.setdefault("salad.eval", salad_eval)

    import torch
    from safetensors.torch import load_file
    weight_state = load_file(str(weights_path), device="cpu")
    original_loader = torch.hub.load_state_dict_from_url
    torch.hub.load_state_dict_from_url = lambda url, *a, **k: weight_state if "VGGT-1B" in str(url) else original_loader(url, *a, **k)

    solver_module = importlib.import_module("vggt_slam.solver")
    solver_module.ImageRetrieval = _null_loop_retriever_class()
    solver_module.Viewer = type("HeadlessViewer", (), {"__init__": lambda self, *a, **k: None})
    captured = []
    class CapturingSolver(solver_module.Solver):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs); captured.append(self)
        def update_all_submap_vis(self): return None
        def update_latest_submap_vis(self): return None
        def set_point_cloud(self, *args, **kwargs): return None
        def set_submap_poses(self, *args, **kwargs): return None
    solver_module.Solver = CapturingSolver
    os.chdir(vggt_slam_root)
    main_module = importlib.import_module("main")
    main_module.Solver = CapturingSolver
    pose_log = backend_root / "camera_poses_vggt_slam.txt"
    sys.argv = [str(vggt_slam_root/"main.py"), "--image_folder", str(image_dir),
        "--submap_size", str(submap_size), "--overlapping_window_size", "1", "--max_loops", "0",
        "--min_disparity", "0", "--log_results", "--skip_dense_log", "--log_path", str(pose_log)]
    main_module.main()
    if not captured:
        raise RuntimeError("VGGT-SLAM finished without a captured solver instance")
    artifacts = _export_solver_map(captured[-1], input_root, out/"input_manifest.csv", backend_root)
    summary = json.loads(artifacts["summary"].read_text(encoding="utf-8"))
    summary.update({"external_backend": "MIT-SPARK/VGGT-SLAM 2.0", "paper_venue": "RSS 2026",
        "loop_closure_enabled": False,
        "loop_closure_disabled_reason": "isolated run uses adjacent overlapping submap constraints without SALAD retrieval",
        "submap_size": submap_size, "gpu_visible_index": 0,
        "prediction_freeze_sha256": base_freeze_sha, "ground_truth_used": False,
        "external_vggt_weights_sha256": _sha256(weights_path),
        "external_code_sha256": {"main.py": _sha256(vggt_slam_root/"main.py"),
            "solver.py": _sha256(vggt_slam_root/"vggt_slam"/"solver.py"),
            "graph.py": _sha256(vggt_slam_root/"vggt_slam"/"graph.py")},
        "input_preparation_sha256": _sha256(out/"input_preparation_summary.json")})
    summary_path = artifacts["summary"]
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    files = sorted([p for p in out.rglob("*") if p.is_file() and
        p.name not in {"VGGT_SLAM_GEOMETRY_FROZEN.json","VGGT_SLAM_GEOMETRY_FROZEN.sha256"}])
    freeze = {"freeze_schema": "GeoFactor V3 VGGT-SLAM 2.0 geometry candidate v1",
        "status": "FROZEN_VGGT_SLAM_GEOMETRY_CANDIDATE_NOT_PROMOTED",
        "prediction_freeze_sha256": base_freeze_sha,"ground_truth_used": False,
        "files":[{"path":p.relative_to(out).as_posix(),"bytes":p.stat().st_size,"sha256":_sha256(p)} for p in files]}
    freeze_path = out/"VGGT_SLAM_GEOMETRY_FROZEN.json"
    freeze_path.write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze_sha = _sha256(freeze_path)
    (out/"VGGT_SLAM_GEOMETRY_FROZEN.sha256").write_text(f"{freeze_sha}  {freeze_path.name}\n",encoding="ascii")
    return {"status":freeze["status"],"out":str(out),"base_prediction_freeze_sha256":base_freeze_sha,
        "geometry_freeze_sha256":freeze_sha,"view_count":summary["view_count"],"submap_count":summary["submap_count"]}


if __name__ == "__main__":
    raise SystemExit(main())
