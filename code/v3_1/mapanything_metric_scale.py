"""Image-only MapAnything metric-scale candidate for a frozen V3.1 scene.

The upstream model performs metric multi-view reconstruction from RGB only.
This adapter runs its Apache-licensed checkpoint on the exact frozen V3 view
list, compares camera-center trajectories to the V3 coordinate frame, and
applies that one sequence-level metric scale to the frozen V3 object extents.
No room measurements, furniture measurements, or evaluator files are inputs.
"""
from __future__ import annotations

import argparse
import csv
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from metric_dimensions import sync_metric_geometry


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _verify_v3_freeze(root: Path) -> tuple[dict[str, Any], str]:
    freeze_path = root / "V3_METRIC_PREDICTIONS_FROZEN.json"
    sidecar = root / "V3_METRIC_PREDICTIONS_FROZEN.sha256"
    if not freeze_path.is_file() or not sidecar.is_file():
        raise RuntimeError("MapAnything candidate requires a frozen V3.1 metric prediction")
    digest = _sha256(freeze_path)
    if sidecar.read_text(encoding="ascii").split()[0] != digest:
        raise RuntimeError("V3 metric freeze SHA-256 mismatch")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    changed = []
    for item in freeze.get("files", []):
        path = root / item["path"]
        if (not path.is_file() or path.stat().st_size != item.get("bytes")
                or _sha256(path) != item.get("sha256")):
            changed.append(item.get("path"))
    if changed:
        raise RuntimeError(f"frozen V3 inputs changed: {changed[:10]}")
    prediction = json.loads((root / "predictions_metric.json").read_text(encoding="utf-8"))
    if prediction.get("ground_truth_used") is not False:
        raise RuntimeError("V3 prediction must assert ground_truth_used=false")
    return freeze, digest


def _fit_similarity(src: np.ndarray, dst: np.ndarray, iterations: int = 8) -> dict[str, Any]:
    """Robust row-vector similarity: dst ~= scale * src @ R.T + t."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    valid = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1)
    src, dst = src[valid], dst[valid]
    if len(src) < 3:
        raise ValueError("at least three common camera centers are required")
    keep = np.ones(len(src), dtype=bool)
    R = np.eye(3)
    scale = 1.0
    t = np.zeros(3)
    for _ in range(iterations):
        x, y = src[keep], dst[keep]
        if len(x) < 3:
            break
        mx, my = x.mean(axis=0), y.mean(axis=0)
        x0, y0 = x - mx, y - my
        U, singular, Vt = np.linalg.svd(y0.T @ x0 / len(x))
        D = np.eye(3)
        D[-1, -1] = 1.0 if np.linalg.det(U @ Vt) >= 0 else -1.0
        R = U @ D @ Vt
        variance = float(np.sum(x0 * x0) / len(x))
        scale = float(np.trace(np.diag(singular) @ D) / max(variance, 1e-12))
        t = my - scale * (R @ mx)
        residual = np.linalg.norm(scale * (src @ R.T) + t - dst, axis=1)
        median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median)))
        new_keep = residual <= max(median + 3.5 * 1.4826 * mad, median + 1e-5)
        if int(new_keep.sum()) < 3 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    residual = np.linalg.norm(scale * (src @ R.T) + t - dst, axis=1)
    return {
        "scale_dst_units_per_src_unit": scale,
        "rotation_src_to_dst": R.tolist(),
        "translation_src_to_dst": t.tolist(),
        "paired_camera_count": int(len(src)),
        "inlier_camera_count": int(keep.sum()),
        "camera_center_residual_median_dst_units": float(np.median(residual)),
        "camera_center_residual_p95_dst_units": float(np.percentile(residual, 95)),
        "camera_center_residuals_dst_units": residual.tolist(),
        "inlier_mask": keep.tolist(),
    }


def _fit_scale_summary(src: np.ndarray, dst: np.ndarray) -> dict[str, Any] | None:
    if len(src) < 3:
        return None
    fit = _fit_similarity(src, dst)
    return {
        "paired_camera_count": fit["paired_camera_count"],
        "inlier_camera_count": fit["inlier_camera_count"],
        "scale_m_per_vggt_unit": fit["scale_dst_units_per_src_unit"],
        "residual_median_m": fit["camera_center_residual_median_dst_units"],
        "residual_p95_m": fit["camera_center_residual_p95_dst_units"],
    }


def _scale_from_group(v3_centers: np.ndarray, metric_centers: np.ndarray) -> dict[str, Any]:
    """Estimate one metric/VGGT factor for one aspect-consistent image group."""
    if len(v3_centers) != len(metric_centers) or len(v3_centers) < 2:
        raise ValueError("at least two paired camera centers are required for a group scale")
    if len(v3_centers) >= 3:
        fit = _fit_similarity(v3_centers, metric_centers)
        return {
            "scale_m_per_vggt_unit": float(fit["scale_dst_units_per_src_unit"]),
            "method": "robust_similarity_fit_of_corresponding_camera_centers",
            "paired_camera_count": int(fit["paired_camera_count"]),
            "inlier_camera_count": int(fit["inlier_camera_count"]),
            "residual_median_m": float(fit["camera_center_residual_median_dst_units"]),
            "residual_p95_m": float(fit["camera_center_residual_p95_dst_units"]),
            "rotation_v3_to_metric": fit["rotation_src_to_dst"],
            "translation_v3_to_metric_m": fit["translation_src_to_dst"],
            "camera_center_residuals_m": fit["camera_center_residuals_dst_units"],
            "inlier_mask": fit["inlier_mask"],
        }
    relative_baseline = float(np.linalg.norm(v3_centers[1] - v3_centers[0]))
    metric_baseline = float(np.linalg.norm(metric_centers[1] - metric_centers[0]))
    if relative_baseline <= 1e-8 or metric_baseline <= 1e-8:
        raise ValueError("two-view camera baseline is degenerate")
    return {
        "scale_m_per_vggt_unit": metric_baseline / relative_baseline,
        "method": "two_view_camera_baseline_ratio",
        "paired_camera_count": 2,
        "inlier_camera_count": 2,
        "relative_camera_baseline_vggt_units": relative_baseline,
        "metric_camera_baseline_m": metric_baseline,
        "residual_median_m": None,
        "residual_p95_m": None,
        "not_sufficient_for_global_pose_alignment": True,
    }


def _aspect_group(width: int, height: int) -> str:
    ratio = float(width) / max(int(height), 1)
    if ratio >= 1.05:
        return "landscape"
    if ratio >= 0.65:
        return "portrait_stills"
    return "portrait_video"


def _value(axis_values: dict[str, Any], axis: str) -> float | None:
    value = axis_values.get(axis)
    if isinstance(value, dict):
        candidate = value.get("value")
        value = candidate if candidate is not None else value.get("observed_extent_relative")
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and result > 0 else None


def _build_metric_predictions(base_prediction: dict[str, Any], scale: float,
                              route: dict[str, Any]) -> dict[str, Any]:
    prediction = copy.deepcopy(base_prediction)
    prediction["protocol_id"] = "GeoFactor_OfficeBlind_V3.1_MapAnything_image_only_metric_scale"
    prediction["metric_scale_m_per_vggt_unit"] = scale
    prediction["scale_m_per_vggt_unit"] = scale
    prediction["scale_source"] = "MapAnything_image_only_metric_geometry"
    prediction["scale_status"] = "approximate_estimated_metric_scale"
    prediction["metric_labels_enabled"] = True
    prediction["mapanything_scale_route"] = route
    for key in ("scale_ci95", "scale_confidence", "confidence"):
        prediction.pop(key, None)
    for obj in prediction.get("objects", []):
        sync_metric_geometry(obj, scale, "MapAnything_image_only_metric_geometry")
        relative = obj.get("relative_dimensions") or {}
        fallback = obj.get("observed_extent") or {}
        estimated = {}
        for axis in "LWH":
            extent = _value(relative, axis)
            if extent is None:
                extent = _value(fallback, axis)
            estimated[axis] = extent * scale if extent is not None else None
        obj["estimated_dimensions_m"] = estimated
        obj["estimated_dimensions_interval95_m"] = {axis: None for axis in "LWH"}
        obj["scale_source"] = "MapAnything_image_only_metric_geometry"
        obj["scale_status"] = "approximate_estimated_metric_scale"
        obj["metric_label_status"] = "approximate_estimate_not_measurement"
        obj["scale_m_per_vggt_unit"] = scale
        obj["scale_ci95"] = None
        for key in ("scale_confidence", "dimension_confidence", "dimension_scope_confidence",
                    "dimension_confidence_components", "uncertainty", "uncertainty_ci95"):
            obj.pop(key, None)
        for axis_doc in (obj.get("dimensions") or {}).values():
            if isinstance(axis_doc, dict):
                for key in ("confidence", "uncertainty", "scope_confidence", "confidence_components"):
                    axis_doc.pop(key, None)
        for axis_doc in (obj.get("relative_dimensions") or {}).values():
            if isinstance(axis_doc, dict):
                for key in ("confidence", "uncertainty", "scope_confidence", "confidence_components"):
                    axis_doc.pop(key, None)
        for segment in obj.get("axis_segments_metric", []):
            relative_length = _value({"v": segment.get("relative_length_vggt_units")}, "v")
            if relative_length is not None:
                segment["estimated_length_m"] = relative_length * scale
            points = segment.get("relative_endpoints_vggt_units")
            if isinstance(points, list):
                segment["estimated_endpoints_m"] = [[float(coord) * scale for coord in point] for point in points]
            segment["scale_source"] = "MapAnything_image_only_metric_geometry"
            segment["estimate_status"] = "approximate_estimate"
            segment.pop("scale_confidence", None)
    return prediction


def run_candidate(prediction_root: Path, project_root: Path, mapanything_repo: Path,
                  checkpoint_dir: Path, out: Path, gpu: int = 0) -> dict[str, Any]:
    prediction_root = prediction_root.resolve()
    project_root = project_root.resolve()
    mapanything_repo = mapanything_repo.resolve()
    checkpoint_dir = checkpoint_dir.resolve()
    out = out.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite MapAnything candidate: {out}")
    if not (mapanything_repo / "mapanything" / "models" / "mapanything" / "model.py").is_file():
        raise FileNotFoundError(f"MapAnything source not found at {mapanything_repo}")
    if not (checkpoint_dir / "config.json").is_file() or not (checkpoint_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"MapAnything Apache checkpoint not found at {checkpoint_dir}")

    freeze, freeze_sha = _verify_v3_freeze(prediction_root)
    base_prediction = json.loads((prediction_root / "predictions_metric.json").read_text(encoding="utf-8"))
    camera_doc_path = prediction_root / "camera_poses_vggt_slam_aligned.json"
    if not camera_doc_path.is_file():
        raise FileNotFoundError(camera_doc_path)
    v3_camera_doc = json.loads(camera_doc_path.read_text(encoding="utf-8"))
    v3_camera_rows = {str(row["observation_id"]): row for row in v3_camera_doc.get("poses", [])}

    image_list_path = project_root / "inference_image_list.csv"
    blind_root = project_root / "blind_input"
    rows = _read_rows(image_list_path)
    if len(rows) < 3:
        raise ValueError("MapAnything scale recovery requires at least three RGB views")
    view_ids = [str(row["observation_id"]) for row in rows]
    if any(view_id not in v3_camera_rows for view_id in view_ids):
        raise ValueError("V3.1 frozen camera list does not cover the input views")
    image_paths = []
    input_manifest = []
    for row in rows:
        source = blind_root / row["original_path"]
        if not source.is_file():
            source = blind_root / row["normalized_path"]
        if not source.is_file():
            raise FileNotFoundError(source)
        image_paths.append(str(source))
        input_manifest.append({"observation_id": row["observation_id"],
            "original_path": row["original_path"], "normalized_path": row["normalized_path"],
            "image_path": str(source), "image_sha256": _sha256(source)})

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, str(mapanything_repo))
    import torch
    from mapanything.models import MapAnything
    from mapanything.utils.image import load_images

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise RuntimeError("MapAnything V3.1 route requires the available CUDA GPU")
    torch.cuda.set_device(0)
    model = MapAnything.from_pretrained(str(checkpoint_dir)).to(device).eval()
    views = load_images(image_paths, resize_mode="fixed_mapping", resolution_set=518,
        norm_type="dinov2", verbose=True)
    if len(views) != len(rows):
        raise RuntimeError(f"MapAnything loaded {len(views)} of {len(rows)} requested views")
    source_kinds = [str(row.get("source_kind", "unknown")) for row in rows]
    aspect_groups = []
    for row in rows:
        width, height = int(row.get("width_px", 0) or 0), int(row.get("height_px", 0) or 0)
        aspect_groups.append(_aspect_group(width, height))
    groups: dict[str, list[int]] = {}
    for index, group_name in enumerate(aspect_groups):
        groups.setdefault(group_name, []).append(index)

    out.mkdir(parents=True, exist_ok=False)
    group_outputs: dict[str, dict[str, list[Any]]] = {}
    group_scales: dict[str, dict[str, Any]] = {}
    metric_factors = [float("nan")] * len(rows)
    for group_name, indices in sorted(groups.items()):
        group_views = load_images([image_paths[index] for index in indices],
            resize_mode="fixed_mapping", resolution_set=518, norm_type="dinov2", verbose=True)
        if len(group_views) != len(indices):
            raise RuntimeError(f"MapAnything loaded {len(group_views)} of {len(indices)} {group_name} views")
        for global_index, view in zip(indices, group_views):
            true_shape = view.get("true_shape")
            if true_shape is not None:
                input_manifest[global_index]["mapanything_true_shape_hw"] = [
                    int(value) for value in np.asarray(true_shape).reshape(-1)[:2]]
            input_manifest[global_index]["mapanything_data_norm_type"] = str(
                view.get("data_norm_type", ["unknown"])[0])
            input_manifest[global_index]["aspect_group"] = group_name
        with torch.inference_mode():
            outputs = model.infer(group_views, memory_efficient_inference=True, minibatch_size=1,
                use_amp=True, amp_dtype="bf16", apply_mask=True, mask_edges=True,
                apply_confidence_mask=False, use_multiview_confidence=False)
        if len(outputs) != len(indices):
            raise RuntimeError(f"MapAnything returned {len(outputs)} of {len(indices)} {group_name} views")

        point_maps = []
        camera_poses = []
        intrinsics = []
        masks = []
        confidences = []
        factors = []
        target_shapes = []
        for local_index, output in enumerate(outputs):
            pts = output["pts3d"][0].detach().float().cpu().numpy()
            pose = output["camera_poses"][0].detach().float().cpu().numpy()
            K = output["intrinsics"][0].detach().float().cpu().numpy()
            mask = output["mask"][0].detach().cpu().numpy()
            conf = output["conf"][0].detach().float().cpu().numpy()
            if mask.ndim == 3 and mask.shape[-1] == 1:
                mask = mask[..., 0]
            if conf.ndim == 3 and conf.shape[-1] == 1:
                conf = conf[..., 0]
            factor = output.get("metric_scaling_factor")
            factor = float(factor.detach().float().reshape(-1)[0].cpu()) if factor is not None else float("nan")
            metric_factors[indices[local_index]] = factor
            point_maps.append(pts.astype(np.float32))
            camera_poses.append(pose.astype(np.float64))
            intrinsics.append(K.astype(np.float64))
            masks.append(np.asarray(mask, dtype=bool))
            confidences.append(conf.astype(np.float32))
            factors.append(factor)
            target_shapes.append(list(pts.shape[:2]))

        map_centers = np.stack([pose[:3, 3] for pose in camera_poses])
        v3_centers = np.stack([np.asarray(v3_camera_rows[view_ids[index]]["camera_to_world_room"], dtype=float)[:3, 3]
            for index in indices])
        if len(indices) >= 3:
            alignment = _fit_similarity(v3_centers, map_centers)
            scale_candidate = float(alignment["scale_dst_units_per_src_unit"])
            scale_info = {
                "scale_m_per_vggt_unit": scale_candidate,
                "method": "robust_similarity_fit_of_corresponding_camera_centers",
                "paired_camera_count": int(alignment["paired_camera_count"]),
                "inlier_camera_count": int(alignment["inlier_camera_count"]),
                "residual_median_m": float(alignment["camera_center_residual_median_dst_units"]),
                "residual_p95_m": float(alignment["camera_center_residual_p95_dst_units"]),
                "residuals_m": alignment["camera_center_residuals_dst_units"],
                "inlier_mask": alignment["inlier_mask"],
            }
        elif len(indices) == 2:
            v3_baseline = float(np.linalg.norm(v3_centers[1] - v3_centers[0]))
            metric_baseline = float(np.linalg.norm(map_centers[1] - map_centers[0]))
            scale_candidate = metric_baseline / v3_baseline if v3_baseline > 1e-8 else float("nan")
            scale_info = {"scale_m_per_vggt_unit": scale_candidate,
                "method": "two_view_camera_baseline_ratio", "paired_camera_count": 2,
                "inlier_camera_count": 2, "relative_baseline_vggt_units": v3_baseline,
                "metric_baseline_m": metric_baseline, "residual_median_m": None,
                "residual_p95_m": None, "not_sufficient_for_global_pose_alignment": True}
        else:
            scale_info = {"scale_m_per_vggt_unit": None,
                "method": "insufficient_camera_center_pairs", "paired_camera_count": len(indices)}
        group_scales[group_name] = scale_info
        group_outputs[group_name] = {"indices": indices, "point_maps": point_maps,
            "camera_poses": camera_poses, "intrinsics": intrinsics, "masks": masks,
            "confidences": confidences, "factors": factors, "target_shapes": target_shapes}
        del outputs, group_views
        torch.cuda.empty_cache()

    valid_group_scales = [float(info["scale_m_per_vggt_unit"]) for info in group_scales.values()
        if info.get("scale_m_per_vggt_unit") is not None and math.isfinite(float(info["scale_m_per_vggt_unit"]))
        and float(info["scale_m_per_vggt_unit"]) > 0]
    if not valid_group_scales:
        raise RuntimeError("no aspect group produced a positive metric scale")
    scale_m_per_vggt_unit = float(np.exp(np.median(np.log(valid_group_scales))))
    relative_group_spread = max(valid_group_scales) / min(valid_group_scales) - 1.0 if len(valid_group_scales) > 1 else 0.0
    fusion_status = "aspect_group_point_estimates_agree" if relative_group_spread <= 0.10 else "aspect_group_point_estimates_disagree"
    finite_factors = [value for value in metric_factors if math.isfinite(value)]
    factor_median = float(np.median(finite_factors)) if finite_factors else None
    factor_spread = [float(min(finite_factors)), float(max(finite_factors))] if finite_factors else None
    scale_group_ablation = {name: {**info, "input_count": len(group_outputs[name]["indices"]),
        "source_kinds": sorted({source_kinds[index] for index in group_outputs[name]["indices"]})}
        for name, info in group_scales.items()}
    sensitivity = {"method": "equal_weight_geometric_median_over_aspect_group_point_estimates",
        "group_scale_values_m_per_vggt_unit": valid_group_scales,
        "relative_max_min_spread": relative_group_spread,
        "status": fusion_status,
        "not_a_confidence_score": True}

    residual_by_view: dict[str, tuple[bool | None, float | None]] = {}
    for group_name, info in group_scales.items():
        indices = group_outputs[group_name]["indices"]
        if "inlier_mask" in info and "residuals_m" in info:
            for local_i, global_i in enumerate(indices):
                residual_by_view[view_ids[global_i]] = (bool(info["inlier_mask"][local_i]), float(info["residuals_m"][local_i]))
        else:
            for global_i in indices:
                residual_by_view[view_ids[global_i]] = (None, None)

    route = {
        "schema_version": "1.0",
        "route": "MapAnything_image_only_metric_camera_trajectory_aspect_group_fusion",
        "status": "approximate_metric_scale_estimate" if fusion_status == "aspect_group_point_estimates_agree"
            else "aspect_group_scale_disagreement_point_median",
        "scale_m_per_vggt_unit": scale_m_per_vggt_unit,
        "units": "metres per V3.1 VGGT unit",
        "scale_output": scale_m_per_vggt_unit,
        "room_dimensions_input": None,
        "floorplan_input": None,
        "furniture_measurements_input": None,
        "sealed_ground_truth_input": None,
        "camera_center_alignment_by_aspect_group": group_scales,
        "scale_ablation_by_aspect_group": scale_group_ablation,
        "scale_sensitivity": sensitivity,
        "mapanything_metric_scaling_factor_by_view": metric_factors,
        "mapanything_metric_scaling_factor_median": factor_median,
        "mapanything_metric_scaling_factor_spread": factor_spread,
        "interpretation": "single point scale: equal-weight geometric median of image-only MapAnything camera-trajectory scale candidates from aspect-consistent view groups; estimate, not measurement",
    }
    metric_prediction = _build_metric_predictions(base_prediction, scale_m_per_vggt_unit, route)
    npz_path = out / "mapanything_metric_geometry.npz"
    npz_payload: dict[str, np.ndarray] = {}
    for group_name, group in group_outputs.items():
        key = group_name.replace("-", "_")
        indices = group["indices"]
        npz_payload[f"{key}_observation_ids"] = np.asarray([view_ids[index] for index in indices], dtype="U128")
        npz_payload[f"{key}_world_points"] = np.stack(group["point_maps"]).astype(np.float32)
        npz_payload[f"{key}_camera_to_world"] = np.stack(group["camera_poses"]).astype(np.float64)
        npz_payload[f"{key}_intrinsics"] = np.stack(group["intrinsics"]).astype(np.float64)
        npz_payload[f"{key}_valid_masks"] = np.stack(group["masks"]).astype(bool)
        npz_payload[f"{key}_conf"] = np.stack(group["confidences"]).astype(np.float32)
        npz_payload[f"{key}_metric_scaling_factor"] = np.asarray(group["factors"], dtype=np.float32)
    np.savez_compressed(npz_path, **npz_payload)
    _write_json(out / "predictions_metric.json", metric_prediction)
    _write_json(out / "scale_route_mapanything.json", route)
    axis_segments = [seg for obj in metric_prediction.get("objects", [])
        for seg in obj.get("axis_segments_metric", [])]
    _write_json(out / "object_metric_dimensions.json", {
        "schema_version": "1.0", "status": "MapAnything_image_only_metric_candidate",
        "scale_m_per_vggt_unit": scale_m_per_vggt_unit,
        "scale_source": route["route"], "ground_truth_used": False,
        "objects": metric_prediction.get("objects", [])})
    _write_json(out / "object_axis_segments_metric.json", {
        "schema_version": "1.0", "objects": axis_segments, "ground_truth_used": False})
    pose_rows = []
    for group_name, group in group_outputs.items():
        for local_index, global_index in enumerate(group["indices"]):
            pose_rows.append({"observation_id": view_ids[global_index], "aspect_group": group_name,
                "camera_to_world_mapanything_metric": group["camera_poses"][local_index].tolist(),
                "intrinsics_mapanything": group["intrinsics"][local_index].tolist(),
                "metric_scaling_factor": group["factors"][local_index]})
    camera_doc = {"schema_version": "1.0", "status": "MAPANYTHING_METRIC_CAMERA_CANDIDATE",
        "coordinate_frame": "separate MapAnything metric world frame per aspect group; group transforms are not fused",
        "ground_truth_used": False, "poses": pose_rows}
    _write_json(out / "camera_poses_mapanything_metric.json", camera_doc)
    _write_json(out / "mapanything_input_manifest.json", {
        "schema_version": "1.0", "view_count": len(input_manifest),
        "room_anchors_used": False, "floorplan_used": False,
        "office_measurements_used": False, "ground_truth_used": False,
        "views": input_manifest})
    residual_csv = out / "camera_alignment_residuals.csv"
    with residual_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["observation_id", "source_kind", "aspect_group",
            "alignment_inlier", "camera_center_residual_m", "mapanything_metric_scaling_factor"])
        writer.writeheader()
        for index, view_id in enumerate(view_ids):
            inlier, residual = residual_by_view.get(view_id, (None, None))
            writer.writerow({"observation_id": view_id, "source_kind": source_kinds[index],
                "aspect_group": aspect_groups[index],
                "alignment_inlier": inlier,
                "camera_center_residual_m": residual,
                "mapanything_metric_scaling_factor": metric_factors[index] if math.isfinite(metric_factors[index]) else None})
    all_camera_residuals = [residual for _, residual in residual_by_view.values() if residual is not None]
    all_camera_inliers = [inlier for inlier, residual in residual_by_view.values()
        if residual is not None and inlier is not None]
    group_valid_counts = {name: int(np.asarray(group["masks"], dtype=bool).sum())
        for name, group in group_outputs.items()}
    group_total_counts = {name: int(np.asarray(group["masks"], dtype=bool).size)
        for name, group in group_outputs.items()}
    pointmap_shapes_by_group = {name: list(group["point_maps"][0].shape)
        for name, group in group_outputs.items()}
    summary = {
        "schema_version": "1.0", "status": "MAPANYTHING_V3_1_IMAGE_ONLY_METRIC_CANDIDATE_COMPLETE",
        "prediction_freeze_sha256": freeze_sha,
        "ground_truth_used": False, "office_measurements_used": False,
        "room_dimensions_used": False, "floorplan_used": False,
        "input_view_count": len(view_ids),
        "aspect_group_count": len(group_outputs),
        "mapanything_pointmap_shape_by_aspect_group": pointmap_shapes_by_group,
        "mask_valid_fraction": sum(group_valid_counts.values()) / max(sum(group_total_counts.values()), 1),
        "mapanything_repository": str(mapanything_repo),
        "mapanything_repository_commit": subprocess.run(
            ["git", "-C", str(mapanything_repo), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True).stdout.strip(),
        "mapanything_model_id": "facebook/map-anything-apache",
        "mapanything_model_checkpoint_sha256": _sha256(checkpoint_dir / "model.safetensors"),
        "metric_scale_m_per_vggt_unit": scale_m_per_vggt_unit,
        "metric_scaling_factor_median": factor_median,
        "camera_alignment_inlier_count": sum(all_camera_inliers),
        "camera_alignment_pair_count": len(all_camera_residuals),
        "camera_alignment_residual_median_m": float(np.median(all_camera_residuals)) if all_camera_residuals else None,
        "camera_alignment_residual_p95_m": float(np.percentile(all_camera_residuals, 95)) if all_camera_residuals else None,
        "scale_ablation_by_aspect_group": scale_group_ablation,
        "scale_sensitivity": sensitivity,
        "input_manifest_sha256": _sha256(out / "mapanything_input_manifest.json"),
        "pointmap_sha256": _sha256(npz_path),
        "base_v3_prediction_freeze_sha256": freeze_sha,
    }
    summary_path = out / "mapanything_run_summary.json"
    _write_json(summary_path, summary)
    _write_json(out / "V3_1_MAPANYTHING_CANDIDATE_FROZEN.json", {
        "freeze_schema": "GeoFactor OfficeBlind V3.1 MapAnything image-only metric candidate v1",
        "status": "FROZEN_MAPANYTHING_METRIC_CANDIDATE",
        "base_prediction_freeze_sha256": freeze_sha,
        "ground_truth_used": False,
        "files": [{"path": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in sorted(out.iterdir()) if path.is_file()
            and path.name not in {"V3_1_MAPANYTHING_CANDIDATE_FROZEN.json", "V3_1_MAPANYTHING_CANDIDATE_FROZEN.sha256"}],
    })
    freeze_path = out / "V3_1_MAPANYTHING_CANDIDATE_FROZEN.json"
    freeze_sha_out = _sha256(freeze_path)
    (out / "V3_1_MAPANYTHING_CANDIDATE_FROZEN.sha256").write_text(
        f"{freeze_sha_out}  {freeze_path.name}\n", encoding="ascii")
    return {**summary, "output": str(out), "mapanything_freeze_sha256": freeze_sha_out}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--mapanything-repo", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    result = run_candidate(args.prediction_root, args.project_root,
        args.mapanything_repo, args.checkpoint_dir, args.out, args.gpu)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
