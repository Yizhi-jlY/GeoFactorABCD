"""Promote only V3 object geometry that improves held-fixed-camera 2D evidence.

The baseline and candidate projection reports must use the same candidate
camera poses, point-map depth, RGB images, and masks. Only object geometry may
differ. This is a conservative consistency gate, not an accuracy evaluator.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any


MATCHED = "visible_matched"
MISMATCH = "projection_mismatch"
IN_FRAME = {MATCHED, MISMATCH}
GEOMETRY_KEYS = (
    "center", "yaw_rad", "local_axes", "observed_extent", "relative_dimensions",
    "axis_segments", "axis_segments_metric", "scene_physics_pose_candidate",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_freeze(root: Path) -> tuple[dict[str, Any], str]:
    freeze_path = root / "V3_METRIC_PREDICTIONS_FROZEN.json"
    sidecar = root / "V3_METRIC_PREDICTIONS_FROZEN.sha256"
    if not freeze_path.is_file() or not sidecar.is_file():
        raise RuntimeError(f"metric prediction freeze missing under {root}")
    digest = _sha256(freeze_path)
    if sidecar.read_text(encoding="ascii").split()[0] != digest:
        raise RuntimeError(f"metric prediction freeze SHA mismatch under {root}")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    for row in freeze.get("files", []):
        path = root / Path(row["path"])
        if not path.is_file() or path.stat().st_size != row.get("bytes") or _sha256(path) != row.get("sha256"):
            raise RuntimeError(f"frozen candidate file changed: {path}")
    return freeze, digest


def _read_projection_rows(path: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "median_mask_occupancy_distance_px" not in (reader.fieldnames or []):
            raise ValueError(f"projection report lacks distortion-robust mask occupancy metrics: {path}")
        for row in reader:
            key = (row["physical_object_id"], row["axis"])
            grouped[key].append(row)
    return grouped


def _axis_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    matched = sum(row.get("status") == MATCHED for row in rows)
    mismatch = sum(row.get("status") == MISMATCH for row in rows)
    visible = matched + mismatch
    residuals: list[float] = []
    tolerances: list[float] = []
    for row in rows:
        if row.get("status") not in IN_FRAME:
            continue
        value = row.get("median_mask_occupancy_distance_px", "")
        try:
            value = float(value)
        except (ValueError, TypeError):
            continue
        if math.isfinite(value):
            residuals.append(value)
            try:
                tolerance = float(row.get("mask_occupancy_tolerance_px", ""))
            except (ValueError, TypeError):
                tolerance = float("nan")
            if math.isfinite(tolerance):
                tolerances.append(tolerance)
    residuals.sort()
    median = None
    if residuals:
        middle = len(residuals) // 2
        median = residuals[middle] if len(residuals) % 2 else (residuals[middle - 1] + residuals[middle]) / 2
    median_tolerance = float(sorted(tolerances)[len(tolerances)//2]) if tolerances else None
    match_rate = matched / visible if visible else None
    combined_loss = (median + median_tolerance * (1.0-match_rate)
        if median is not None and median_tolerance is not None and match_rate is not None else None)
    return {
        "in_frame_nonoccluded_edge_count": visible,
        "matched_edge_count": matched,
        "match_rate": match_rate,
        "median_of_edge_mask_occupancy_distances_px": median,
        "median_mask_occupancy_tolerance_px": median_tolerance,
        "combined_mask_consistency_loss_px": combined_loss,
        "residual_edge_count": len(residuals),
    }


def _global_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    visible = [row for row in rows if row.get("status") in IN_FRAME]
    matched = sum(row.get("status") == MATCHED for row in visible)
    distances: list[float] = []
    tolerances: list[float] = []
    for row in visible:
        try:
            distance = float(row.get("median_mask_occupancy_distance_px", ""))
            tolerance = float(row.get("mask_occupancy_tolerance_px", ""))
        except (TypeError, ValueError):
            continue
        if math.isfinite(distance) and math.isfinite(tolerance):
            distances.append(distance)
            tolerances.append(tolerance)
    if not visible or not distances:
        raise ValueError("projection report has no in-frame mask-occupancy evidence")
    rate = matched / len(visible)
    median_distance = float(sorted(distances)[len(distances)//2]) if len(distances) % 2 else (
        sorted(distances)[len(distances)//2 - 1] + sorted(distances)[len(distances)//2]) / 2
    median_tolerance = float(sorted(tolerances)[len(tolerances)//2])
    return {
        "in_frame_nonoccluded_edge_count": len(visible),
        "matched_edge_count": matched,
        "match_rate": rate,
        "median_per_edge_mask_occupancy_distance_px": median_distance,
        "mean_per_edge_mask_occupancy_distance_px": sum(distances) / len(distances),
        "median_mask_occupancy_tolerance_px": median_tolerance,
        "combined_mask_consistency_loss_px": median_distance + median_tolerance * (1.0-rate),
        "distance_observation_count": len(distances),
    }


def _axis_changed(base: dict[str, Any], candidate: dict[str, Any], axis: str) -> bool:
    base_dims = base.get("relative_dimensions") or {}
    candidate_dims = candidate.get("relative_dimensions") or {}
    a, b = base_dims.get(axis), candidate_dims.get(axis)
    if a is not None and b is not None and not math.isclose(float(a), float(b), rel_tol=1e-7, abs_tol=1e-8):
        return True
    for field in ("axis_segments", "axis_segments_metric"):
        aa = [x for x in base.get(field, []) if x.get("axis") == axis]
        bb = [x for x in candidate.get(field, []) if x.get("axis") == axis]
        if aa != bb:
            return True
    return False


def _geometry_changed(base: dict[str, Any], candidate: dict[str, Any]) -> bool:
    return any(base.get(key) != candidate.get(key) for key in GEOMETRY_KEYS)


def _axis_vector(obj: dict[str, Any], axis: str) -> list[float]:
    value = (obj.get("local_axes") or {}).get(axis, [0.0, 0.0, 1.0] if axis == "H" else [1.0, 0.0])
    vector = [float(x) for x in value]
    if len(vector) == 2:
        vector.append(0.0)
    norm = math.sqrt(sum(x*x for x in vector))
    return [x/norm for x in vector] if norm > 1e-10 else ([0.0,0.0,1.0] if axis == "H" else [1.0,0.0,0.0])


def _hybrid_object(base: dict[str, Any], candidate: dict[str, Any], accepted_axes: set[str],
                   metric_scale: float) -> dict[str, Any]:
    """Compose axis-wise dimensions with a coherent shared center/orientation."""
    out = copy.deepcopy(base)
    candidate_xy_pose = {"L", "W"}.issubset(accepted_axes)
    base_center = list(map(float, base.get("center") or [0.0, 0.0, 0.0]))
    candidate_center = list(map(float, candidate.get("center") or base_center))
    center = list(base_center)
    if candidate_xy_pose:
        center[0:2] = candidate_center[0:2]
    if "H" in accepted_axes:
        center[2] = candidate_center[2]
    out["center"] = center
    out["center_x"], out["center_y"], out["center_z"] = center
    if candidate_xy_pose:
        out["yaw_rad"] = candidate.get("yaw_rad", candidate.get("yaw"))
        out["yaw"] = out["yaw_rad"]

    axes = copy.deepcopy(base.get("local_axes") or {})
    if candidate_xy_pose:
        for axis in ("L", "W"):
            if axis in (candidate.get("local_axes") or {}):
                axes[axis] = copy.deepcopy(candidate["local_axes"][axis])
    # Upright-object vertical direction stays from the baseline; only the
    # vertical extent and center-z can be promoted through H evidence.
    if "H" not in axes:
        axes["H"] = [0.0, 0.0, 1.0]
    out["local_axes"] = axes

    axis_fields = (
        "observed_extent", "relative_dimensions", "dimensions", "axis_confidence",
        "dimension_confidence", "dimension_scope_confidence", "dimension_confidence_components",
        "uncertainty_ci95", "uncertainty", "extent_fusion_method", "extent_fusion_view_count",
        "extent_fusion_view_spread95", "scene_relation_completeness", "estimated_dimensions_m",
        "estimated_dimensions_interval95_m",
    )
    for field in axis_fields:
        base_values = out.get(field)
        candidate_values = candidate.get(field)
        if not isinstance(base_values, dict) or not isinstance(candidate_values, dict):
            continue
        for axis in accepted_axes:
            if axis in candidate_values:
                base_values[axis] = copy.deepcopy(candidate_values[axis])

    relative_by_axis = out.get("observed_extent") or out.get("relative_dimensions") or {}
    segment_sets = {}
    for field in ("axis_segments", "axis_segments_metric"):
        templates = {row.get("axis"): copy.deepcopy(row) for row in base.get(field, [])}
        candidate_templates = {row.get("axis"): row for row in candidate.get(field, [])}
        result = []
        for axis in "LWH":
            source_templates = candidate_templates if axis in accepted_axes else templates
            segment = copy.deepcopy(source_templates.get(axis) or templates.get(axis) or {})
            length = (relative_by_axis or {}).get(axis)
            if isinstance(length, dict):
                length = length.get("value", length.get("observed_extent_relative"))
            if length is None:
                segment["axis"] = axis
                result.append(segment)
                continue
            length = float(length)
            vector = _axis_vector(out, axis)
            start = [center[i] - 0.5*length*vector[i] for i in range(3)]
            end = [center[i] + 0.5*length*vector[i] for i in range(3)]
            segment.update({"physical_object_id": out.get("physical_object_id"), "axis": axis,
                "relative_endpoints_vggt_units": [start, end], "relative_length_vggt_units": length,
                "unit": "m" if field == "axis_segments_metric" else "VGGT units"})
            if field == "axis_segments_metric":
                segment["estimated_length_m"] = length * metric_scale
                segment["estimated_endpoints_m"] = [[v*metric_scale for v in start], [v*metric_scale for v in end]]
                segment["estimate_status"] = "approximate_estimate"
            result.append(segment)
        out[field] = result

    out["center_source"] = "axis-wise reprojection-gated hybrid center"
    out["reprojection_axis_gate"] = {
        "candidate_axes_promoted": sorted(accepted_axes),
        "horizontal_center_and_yaw_from_candidate": candidate_xy_pose,
        "vertical_center_z_from_candidate": "H" in accepted_axes,
        "metric_scale_m_per_vggt_unit": metric_scale,
        "status": "partial_axiswise_candidate" if accepted_axes else "baseline_geometry_retained",
    }
    return out


def _compare_object(
    object_id: str,
    base_obj: dict[str, Any],
    candidate_obj: dict[str, Any],
    base_rows: dict[tuple[str, str], list[dict[str, Any]]],
    candidate_rows: dict[tuple[str, str], list[dict[str, Any]]],
    min_edges: int,
    max_severe_match_drop: float,
    max_combined_loss_increase_px: float,
    min_match_gain: float,
    min_combined_loss_gain_px: float,
) -> dict[str, Any]:
    axis_audits: dict[str, Any] = {}
    regressions: list[str] = []
    improvements: list[str] = []
    untested_changed_axes: list[str] = []
    for axis in ("L", "W", "H"):
        if not _axis_changed(base_obj, candidate_obj, axis):
            continue
        key = (object_id, axis)
        bm = _axis_metrics(base_rows.get(key, []))
        cm = _axis_metrics(candidate_rows.get(key, []))
        tested = (
            min(bm["in_frame_nonoccluded_edge_count"], cm["in_frame_nonoccluded_edge_count"]) >= min_edges
            and min(bm["residual_edge_count"], cm["residual_edge_count"]) >= min_edges
            and bm["median_of_edge_mask_occupancy_distances_px"] is not None
            and cm["median_of_edge_mask_occupancy_distances_px"] is not None
        )
        record: dict[str, Any] = {"base": bm, "candidate": cm, "tested": tested}
        if not tested:
            untested_changed_axes.append(axis)
            axis_audits[axis] = record
            continue
        rate_delta = cm["match_rate"] - bm["match_rate"]
        residual_delta = cm["median_of_edge_mask_occupancy_distances_px"] - bm["median_of_edge_mask_occupancy_distances_px"]
        loss_delta = cm["combined_mask_consistency_loss_px"] - bm["combined_mask_consistency_loss_px"]
        record["match_rate_delta"] = rate_delta
        record["median_residual_delta_px"] = residual_delta
        record["combined_mask_consistency_loss_delta_px"] = loss_delta
        regressed = rate_delta < -max_severe_match_drop or loss_delta > max_combined_loss_increase_px
        improved = rate_delta >= min_match_gain or loss_delta <= -min_combined_loss_gain_px
        record["regression"] = regressed
        record["improvement"] = improved
        if regressed:
            regressions.append(axis)
        if improved:
            improvements.append(axis)
        axis_audits[axis] = record

    accepted_axes = sorted(axis for axis, audit in axis_audits.items()
        if audit.get("tested") and audit.get("improvement") and not audit.get("regression"))
    rejected_axes = sorted(set(axis_audits) - set(accepted_axes))
    if accepted_axes and rejected_axes:
        decision, reason = "partial_axiswise_promotion", "only_improved_nonregressed_axes_are_promoted"
    elif accepted_axes:
        decision, reason = "keep_candidate_axes", "all_changed_axes_improved_without_regression"
    elif untested_changed_axes:
        decision, reason = "revert_to_baseline", "changed_axes_lack_minimum_projection_evidence"
    else:
        decision, reason = "revert_to_baseline", "no_changed_axis_has_measurable_improvement"
    return {
        "physical_object_id": object_id,
        "decision": decision,
        "reason": reason,
        "improved_axes": improvements,
        "regressed_axes": regressions,
        "untested_changed_axes": untested_changed_axes,
        "promoted_axes": accepted_axes,
        "reverted_axes": rejected_axes,
        "axis_metrics": axis_audits,
    }


def gate(
    base_root: Path,
    candidate_root: Path,
    baseline_projection_csv: Path,
    candidate_projection_csv: Path,
    out: Path,
    min_edges: int = 5,
    max_severe_match_drop: float = 0.25,
    max_combined_loss_increase_px: float = 2.0,
    min_match_gain: float = 0.05,
    min_combined_loss_gain_px: float = 1.0,
    global_min_loss_gain_px: float = 1.0,
    global_max_match_drop: float = 0.05,
) -> dict[str, Any]:
    base_root, candidate_root, out = base_root.resolve(), candidate_root.resolve(), out.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite gate output: {out}")
    if min_edges < 1 or max_severe_match_drop < 0 or max_combined_loss_increase_px < 0:
        raise ValueError("invalid reprojection gate thresholds")
    base_freeze, base_freeze_sha = _verify_freeze(base_root)
    candidate_freeze, candidate_freeze_sha = _verify_freeze(candidate_root)
    if candidate_freeze.get("base_prediction_freeze_sha256") != base_freeze_sha:
        raise RuntimeError("candidate refinement does not reference the supplied frozen baseline")
    base_pred_path = base_root / "predictions_metric.json"
    candidate_pred_path = candidate_root / "predictions_metric.json"
    base_pred = json.loads(base_pred_path.read_text(encoding="utf-8"))
    candidate_pred = json.loads(candidate_pred_path.read_text(encoding="utf-8"))
    base_objects = {row["physical_object_id"]: row for row in base_pred.get("objects", [])}
    candidate_objects = {row["physical_object_id"]: row for row in candidate_pred.get("objects", [])}
    base_projection = _read_projection_rows(baseline_projection_csv)
    candidate_projection = _read_projection_rows(candidate_projection_csv)
    base_global = _global_metrics([row for group in base_projection.values() for row in group])
    candidate_global = _global_metrics([row for group in candidate_projection.values() for row in group])
    global_loss_delta = candidate_global["combined_mask_consistency_loss_px"] - base_global["combined_mask_consistency_loss_px"]
    global_match_delta = candidate_global["match_rate"] - base_global["match_rate"]
    global_candidate_pass = (
        global_loss_delta <= -global_min_loss_gain_px
        and global_match_delta >= -global_max_match_drop
    )

    object_reports: list[dict[str, Any]] = []
    reverted: list[str] = []
    kept: list[str] = []
    partial: list[str] = []
    merged_objects: dict[str, dict[str, Any]] = {}
    for object_id, candidate_obj in candidate_objects.items():
        base_obj = base_objects.get(object_id)
        if base_obj is None or not _geometry_changed(base_obj, candidate_obj):
            merged_objects[object_id] = candidate_obj
            continue
        report = _compare_object(object_id, base_obj, candidate_obj, base_projection,
            candidate_projection, min_edges, max_severe_match_drop, max_combined_loss_increase_px,
            min_match_gain, min_combined_loss_gain_px)
        report["local_axiswise_diagnostic_decision"] = report["decision"]
        if global_candidate_pass:
            report["decision"] = "kept_by_global_projection_gate"
        object_reports.append(report)
        if global_candidate_pass:
            merged_objects[object_id] = candidate_obj
            kept.append(object_id)
        else:
            accepted_axes = set(report["promoted_axes"])
            if accepted_axes:
                merged_objects[object_id] = _hybrid_object(base_obj, candidate_obj, accepted_axes,
                    float(candidate_pred.get("scale_m_per_vggt_unit") or base_pred.get("scale_m_per_vggt_unit") or 1.0))
            else:
                merged_objects[object_id] = base_obj
            if accepted_axes and not report["reverted_axes"]:
                kept.append(object_id)
            elif accepted_axes:
                partial.append(object_id)
            else:
                reverted.append(object_id)

    shutil.copytree(candidate_root, out)
    output_prediction = json.loads(candidate_pred_path.read_text(encoding="utf-8"))
    output_prediction["objects"] = [
        merged_objects[row["physical_object_id"]] for row in output_prediction.get("objects", [])
    ]
    output_prediction["reprojection_gate"] = {
        "status": "candidate_geometry_gated_by_fixed_camera_2d_evidence",
        "base_prediction_freeze_sha256": base_freeze_sha,
        "candidate_prediction_freeze_sha256": candidate_freeze_sha,
        "baseline_projection_csv_sha256": _sha256(baseline_projection_csv),
        "candidate_projection_csv_sha256": _sha256(candidate_projection_csv),
        "only_object_boxes_differ_between_projection_reports": True,
        "ground_truth_used": False,
        "promotion_mode": "whole_candidate_global_projection_gain" if global_candidate_pass else "axiswise_reprojection_gate",
        "global_projection_metrics": {"base": base_global, "candidate": candidate_global,
            "combined_loss_delta_px": global_loss_delta, "match_rate_delta": global_match_delta,
            "candidate_passed": global_candidate_pass},
        "reverted_object_ids": reverted,
        "kept_candidate_object_ids": kept,
        "partially_promoted_object_ids": partial,
    }
    (out / "predictions_metric.json").write_text(
        json.dumps(output_prediction, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    metric_doc = {
        "schema_version": "1.0",
        "status": "reprojection_gated_metric_geometry_candidate",
        "scale_m_per_vggt_unit": output_prediction.get("scale_m_per_vggt_unit"),
        "scale_ci95": output_prediction.get("scale_ci95"),
        "scale_confidence": output_prediction.get("scale_confidence"),
        "scale_source": output_prediction.get("scale_source"),
        "metric_labels_enabled": output_prediction.get("metric_labels_enabled", False),
        "ground_truth_used": False,
        "objects": output_prediction["objects"],
    }
    (out / "object_metric_dimensions.json").write_text(
        json.dumps(metric_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    axis_segments = [segment for obj in output_prediction["objects"]
        for segment in obj.get("axis_segments_metric", [])]
    (out / "object_axis_segments_metric.json").write_text(
        json.dumps({"schema_version": "1.0", "objects": axis_segments,
            "ground_truth_used": False}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "schema_version": "1.0",
        "status": "REPROJECTION_GATED_GEOMETRY_CANDIDATE",
        "ground_truth_used": False,
        "baseline_prediction_freeze_sha256": base_freeze_sha,
        "input_candidate_prediction_freeze_sha256": candidate_freeze_sha,
        "baseline_projection_csv": str(baseline_projection_csv.resolve()),
        "candidate_projection_csv": str(candidate_projection_csv.resolve()),
        "baseline_projection_csv_sha256": _sha256(baseline_projection_csv),
        "candidate_projection_csv_sha256": _sha256(candidate_projection_csv),
        "camera_and_pointmap_fixed_for_both_projection_runs": True,
        "global_projection_comparison": {"base": base_global, "candidate": candidate_global,
            "combined_loss_delta_px": global_loss_delta, "match_rate_delta": global_match_delta,
            "candidate_passed": global_candidate_pass},
        "thresholds": {
            "minimum_in_frame_nonoccluded_edges_and_mask_distance_observations_per_axis": min_edges,
            "maximum_allowed_severe_match_rate_drop": max_severe_match_drop,
            "maximum_allowed_combined_mask_consistency_loss_increase_px": max_combined_loss_increase_px,
            "minimum_match_rate_gain_for_improvement": min_match_gain,
            "minimum_combined_mask_consistency_loss_reduction_px_for_improvement": min_combined_loss_gain_px,
            "global_minimum_combined_loss_reduction_px": global_min_loss_gain_px,
            "global_maximum_match_rate_drop": global_max_match_drop,
            "combined_loss": "median per-edge mask occupancy distance + median mask tolerance * (1 - visible match rate)",
            "global_decision": "if the global combined mask-consistency loss improves by the fixed margin and match rate does not fall beyond tolerance, preserve the coherent whole-object candidate; otherwise use axiswise conservative fallback",
            "axis_level_decision": "when the global candidate fails, promote each tested axis that improves without regression; retain baseline extent for rejected or under-supported axes; take candidate xy/yaw only when both horizontal axes pass; take candidate z only when H passes",
        },
        "changed_object_count": len(object_reports),
        "kept_candidate_object_ids": kept,
        "partially_promoted_object_ids": partial,
        "reverted_object_ids": reverted,
        "object_decisions": object_reports,
    }
    report_path = out / "reprojection_geometry_gate.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    freeze_files = sorted(
        p for p in out.rglob("*") if p.is_file() and p.name not in {
            "V3_METRIC_PREDICTIONS_FROZEN.json", "V3_METRIC_PREDICTIONS_FROZEN.sha256"
        }
    )
    new_freeze = {
        "freeze_schema": "GeoFactor V3 reprojection-gated geometry candidate v1",
        "status": "frozen_reprojection_gated_candidate",
        "ground_truth_used": False,
        "base_prediction_freeze_sha256": base_freeze_sha,
        "input_candidate_prediction_freeze_sha256": candidate_freeze_sha,
        "reprojection_gate_report_sha256": _sha256(report_path),
        "files": [
            {"path": p.relative_to(out).as_posix(), "bytes": p.stat().st_size, "sha256": _sha256(p)}
            for p in freeze_files
        ],
    }
    freeze_path = out / "V3_METRIC_PREDICTIONS_FROZEN.json"
    freeze_path.write_text(json.dumps(new_freeze, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    freeze_sha = _sha256(freeze_path)
    (out / "V3_METRIC_PREDICTIONS_FROZEN.sha256").write_text(
        f"{freeze_sha}  {freeze_path.name}\n", encoding="ascii"
    )
    return {
        "status": new_freeze["status"],
        "out": str(out),
        "prediction_freeze_sha256": freeze_sha,
        "changed_object_count": len(object_reports),
        "kept_candidate_object_ids": kept,
        "reverted_object_ids": reverted,
        "report": str(report_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--baseline-projection-csv", type=Path, required=True)
    parser.add_argument("--candidate-projection-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-edges", type=int, default=5)
    parser.add_argument("--max-severe-match-drop", type=float, default=0.25)
    parser.add_argument("--max-combined-loss-increase-px", type=float, default=2.0)
    parser.add_argument("--min-match-gain", type=float, default=0.05)
    parser.add_argument("--min-combined-loss-gain-px", type=float, default=1.0)
    parser.add_argument("--global-min-loss-gain-px", type=float, default=1.0)
    parser.add_argument("--global-max-match-drop", type=float, default=0.05)
    args = parser.parse_args()
    result = gate(args.base_root, args.candidate_root, args.baseline_projection_csv,
        args.candidate_projection_csv, args.out, args.min_edges, args.max_severe_match_drop,
        args.max_combined_loss_increase_px, args.min_match_gain, args.min_combined_loss_gain_px,
        args.global_min_loss_gain_px, args.global_max_match_drop)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
