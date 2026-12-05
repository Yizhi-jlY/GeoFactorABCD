"""Build a post-freeze, one-row-per-prediction V3.2 dimensional error review.

This module never changes predictions. A confirmed, post-freeze one-to-one
identity map may resolve older measurement rows whose match_status was left
ambiguous before visual review. Missing or ambiguous ground truth is reported
as unavailable, never imputed as zero or guessed from priors.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from metric_dimensions import canonical_relative_dimensions


AXES = ("L", "W", "H")
METRE_UNITS = {"m", "meter", "metre", "meters", "metres"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _as_bool(value: Any) -> bool:
    return str(value or "").strip().lower() in {"true", "1", "yes", "y"}


def _float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _verify_prediction_freeze(root: Path) -> tuple[dict[str, Any], str]:
    freeze_specs = (
        ("V3_METRIC_PREDICTIONS_FROZEN.json", "V3_METRIC_PREDICTIONS_FROZEN.sha256", "files"),
        ("V3_2_IMAGE_ONLY_METRIC_CANDIDATE_FROZEN.json", "V3_2_IMAGE_ONLY_METRIC_CANDIDATE_FROZEN.sha256", "files"),
        ("V3_1_IMAGE_ONLY_METRIC_CANDIDATE_FROZEN.json", "V3_1_IMAGE_ONLY_METRIC_CANDIDATE_FROZEN.sha256", "files"),
        ("V3_2_QWEN_PRIOR_METRIC_CANDIDATE_FROZEN.json", "V3_2_QWEN_PRIOR_METRIC_CANDIDATE_FROZEN.sha256", "files"),
        ("V3_1_QWEN_PRIOR_METRIC_CANDIDATE_FROZEN.json", "V3_1_QWEN_PRIOR_METRIC_CANDIDATE_FROZEN.sha256", "files"),
        ("V3_2_MAPANYTHING_CANDIDATE_FROZEN.json", "V3_2_MAPANYTHING_CANDIDATE_FROZEN.sha256", "files"),
        ("V3_1_MAPANYTHING_CANDIDATE_FROZEN.json", "V3_1_MAPANYTHING_CANDIDATE_FROZEN.sha256", "files"),
        ("FINAL_PREDICTIONS_FROZEN.json", "FINAL_PREDICTIONS_FROZEN.sha256", "prediction_files"),
    )
    for freeze_name, sidecar_name, list_key in freeze_specs:
        freeze_path = root / freeze_name
        sidecar_path = root / sidecar_name
        if not freeze_path.is_file() or not sidecar_path.is_file():
            continue
        freeze_sha = _sha256(freeze_path)
        if sidecar_path.read_text(encoding="ascii").split()[0] != freeze_sha:
            raise RuntimeError(f"prediction freeze SHA-256 sidecar mismatch: {freeze_name}")
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        changed = []
        for item in freeze.get(list_key, []):
            relative = item.get("path", item.get("relative_path", ""))
            source = root / relative
            if (not source.is_file() or source.stat().st_size != item.get("bytes")
                    or _sha256(source) != item.get("sha256")):
                changed.append(relative)
        if changed:
            raise RuntimeError(f"frozen prediction files changed: {changed[:10]}")
        return freeze, freeze_sha
    raise RuntimeError("V3.2 review requires a frozen V3 metric, image-only, Qwen-prior, MapAnything, or prediction package")


def _ground_truth_index(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        object_id = str(row.get("physical_object_id", "")).strip()
        # Room anchors calibrate this prediction and are not independent
        # furniture-size evidence.
        if not object_id or object_id == "R01":
            continue
        grouped[object_id].append(row)
    return grouped


def _confirmed_map_by_prediction(map_rows: list[dict[str, str]]) -> tuple[dict[str, str], dict[str, list[str]], dict[str, dict[str, str]]]:
    by_prediction: dict[str, list[str]] = defaultdict(list)
    map_by_gt: dict[str, dict[str, str]] = {}
    for row in map_rows:
        gt_id = str(row.get("ground_truth_physical_object_id", "")).strip()
        pred_id = str(row.get("predicted_physical_object_id", "")).strip()
        if gt_id:
            map_by_gt[gt_id] = row
        if (gt_id and pred_id and str(row.get("match_status", "")).strip().lower() == "confirmed"
                and not _as_bool(row.get("ambiguity"))):
            by_prediction[pred_id].append(gt_id)
    unique = {pred_id: gt_ids[0] for pred_id, gt_ids in by_prediction.items() if len(set(gt_ids)) == 1}
    return unique, dict(by_prediction), map_by_gt


def _ground_truth_candidates(prediction: dict[str, Any], gt_by_id: dict[str, list[dict[str, str]]]) -> list[str]:
    """Suggest GT IDs for manual review using names/categories only; never score them."""
    category = str(prediction.get("category", "")).strip().lower()
    aliases = {
        "cabinet": ("cabinet", "bookcase"),
        "desk": ("desk",),
        "table": ("desk", "table"),
        "window": ("window",),
        "monitor": ("monitor",),
        "sofa": ("sofa",),
        "whiteboard": ("whiteboard",),
        "printer": ("printer",),
        "humidifier": ("humidifier", "purifier"),
    }
    tokens = aliases.get(category, ())
    candidates = []
    for gt_id, rows in gt_by_id.items():
        text = (gt_id + " " + " ".join(str(row.get("object_name", "")) for row in rows)).lower()
        if any(token in text for token in tokens):
            candidates.append(gt_id)
    return sorted(candidates)


def _select_measurements(
    gt_rows: list[dict[str, str]],
    mapping_row: dict[str, str],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Collect canonical measurements, honoring reviewed post-freeze identity."""
    reviewed_map = _as_bool(mapping_row.get("reviewed_after_prediction_freeze"))
    map_confirmed = (str(mapping_row.get("match_status", "")).strip().lower() == "confirmed"
                     and not _as_bool(mapping_row.get("ambiguity")))
    selected: dict[str, dict[str, Any]] = {}
    excluded: list[dict[str, Any]] = []
    noncanonical: list[str] = []
    candidates: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in gt_rows:
        axis = str(row.get("measurement_axis", "")).strip().upper()
        if axis not in AXES:
            if _as_bool(row.get("complete_measurement")) and not _as_bool(row.get("ambiguity")):
                noncanonical.append(axis)
            excluded.append({"measurement_axis": axis, "reason": "axis_not_comparable_to_LWH"})
            continue
        if _as_bool(row.get("ambiguity")):
            excluded.append({"measurement_axis": axis, "reason": "measurement_marked_ambiguous"})
            continue
        if not _as_bool(row.get("complete_measurement")):
            excluded.append({"measurement_axis": axis, "reason": "measurement_incomplete_or_unmeasured"})
            continue
        if str(row.get("unit", "m")).strip().lower() not in METRE_UNITS:
            excluded.append({"measurement_axis": axis, "reason": "measurement_unit_not_metres"})
            continue
        value = _float(row.get("actual_value"))
        if value is None or abs(value) < 1e-12:
            excluded.append({"measurement_axis": axis, "reason": "measurement_value_missing_or_zero"})
            continue
        row_status = str(row.get("match_status", "")).strip().lower()
        if row_status != "confirmed" and not (map_confirmed and reviewed_map):
            excluded.append({"measurement_axis": axis, "reason": "measurement_identity_not_confirmed_by_reviewed_map"})
            continue
        candidates[axis].append(row)

    for axis, axis_rows in candidates.items():
        values = [_float(row.get("actual_value")) for row in axis_rows]
        values = [value for value in values if value is not None]
        if not values:
            continue
        if max(values) - min(values) > 1e-9:
            excluded.append({"measurement_axis": axis, "reason": "conflicting_complete_values"})
            continue
        row = axis_rows[0]
        selected[axis] = {
            "actual_value_m": values[0],
            "object_name": row.get("object_name"),
            "original_file": row.get("original_file"),
            "measurement_evidence": row.get("measurement_evidence"),
            "mapping_status": "confirmed_postfreeze_visual_review" if reviewed_map else "confirmed",
            "source_row_count": len(axis_rows),
        }
    return selected, excluded, sorted(set(noncanonical))


def _score_object(
    prediction: dict[str, Any],
    gt_rows: list[dict[str, str]],
    mapping_row: dict[str, str] | None,
    gt_id: str | None,
    mapping_status: str,
    metric_scale: float | None,
) -> dict[str, Any]:
    pred_dims = prediction.get("estimated_dimensions_m") or {}
    selected, excluded, noncanonical = _select_measurements(gt_rows, mapping_row or {})
    axis_results: dict[str, dict[str, Any]] = {}
    for axis in AXES:
        pred_value = _float(pred_dims.get(axis))
        gt = selected.get(axis)
        if gt is None:
            axis_results[axis] = {
                "prediction_m": pred_value,
                "ground_truth_m": None,
                "absolute_error_cm": None,
                "MAPE_percent": None,
                "status": "no_complete_unambiguous_mapped_measurement",
            }
            continue
        if pred_value is None:
            axis_results[axis] = {
                "prediction_m": None,
                "ground_truth_m": gt["actual_value_m"],
                "absolute_error_cm": None,
                "MAPE_percent": None,
                "status": "prediction_dimension_missing",
                "measurement_source": gt,
            }
            continue
        actual = float(gt["actual_value_m"])
        axis_results[axis] = {
            "prediction_m": pred_value,
            "ground_truth_m": actual,
            "absolute_error_cm": abs(pred_value - actual) * 100.0,
            "MAPE_percent": abs(pred_value - actual) / abs(actual) * 100.0,
            "status": "scored",
            "measurement_source": gt,
        }

    # The report never silently swaps axes. If both horizontal axes have
    # confirmed dimensions, choose the lower total-error orientation and record it.
    axis_mapping = {"L": "L", "W": "W", "H": "H"}
    if all(axis_results[axis].get("status") == "scored" for axis in ("L", "W")):
        direct = (abs(axis_results["L"]["prediction_m"] - axis_results["L"]["ground_truth_m"])
                  + abs(axis_results["W"]["prediction_m"] - axis_results["W"]["ground_truth_m"]))
        swapped = (abs(axis_results["W"]["prediction_m"] - axis_results["L"]["ground_truth_m"])
                   + abs(axis_results["L"]["prediction_m"] - axis_results["W"]["ground_truth_m"]))
        if swapped < direct:
            axis_mapping = {"L": "W", "W": "L", "H": "H"}
            for gt_axis, pred_axis in (("L", "W"), ("W", "L")):
                gt = selected[gt_axis]
                pred_value = _float(pred_dims.get(pred_axis))
                actual = float(gt["actual_value_m"])
                axis_results[gt_axis] = {
                    "prediction_m": pred_value,
                    "ground_truth_m": actual,
                    "absolute_error_cm": abs(float(pred_value) - actual) * 100.0,
                    "MAPE_percent": abs(float(pred_value) - actual) / abs(actual) * 100.0,
                    "status": "scored",
                    "measurement_source": gt,
                    "axis_mapping": {gt_axis: pred_axis},
                }

    valid_mape = [float(row["MAPE_percent"]) for row in axis_results.values()
        if row.get("status") == "scored" and row.get("MAPE_percent") is not None]
    valid_errors_m = [float(row["absolute_error_cm"]) / 100.0 for row in axis_results.values()
        if row.get("status") == "scored" and row.get("absolute_error_cm") is not None]
    if valid_mape:
        status = "scored"
        object_mape = sum(valid_mape) / len(valid_mape)
    elif mapping_status == "ambiguous":
        status = "identity_mapping_ambiguous"
        object_mape = None
    elif mapping_status == "unmapped":
        status = "ground_truth_measurement_not_recorded"
        object_mape = None
    elif noncanonical:
        status = "mapped_but_ground_truth_axes_not_comparable"
        object_mape = None
    else:
        status = "mapped_but_no_scorable_measurement"
        object_mape = None

    return {
        "physical_object_id": prediction.get("physical_object_id"),
        "object_name": prediction.get("name"),
        "category": prediction.get("category"),
        "ground_truth_physical_object_id": gt_id,
        "identity_mapping_status": mapping_status,
        "review_status": status,
        "relative_dimensions_vggt_units": prediction.get("relative_dimensions"),
        "estimated_dimensions_m": {axis: _float(pred_dims.get(axis)) for axis in AXES},
        "axis_mapping": axis_mapping,
        "axis_errors": axis_results,
        "MAPE_percent": object_mape,
        "scored_axis_count": len(valid_mape),
        "MAE_m": sum(valid_errors_m) / len(valid_errors_m) if valid_errors_m else None,
        "RMSE_m": math.sqrt(sum(value * value for value in valid_errors_m) / len(valid_errors_m)) if valid_errors_m else None,
        "noncanonical_ground_truth_axes": noncanonical,
        "excluded_measurements": excluded,
        "metric_scale_m_per_vggt_unit": metric_scale,
    }


def review_all_objects(prediction_root: Path, ground_truth_root: Path, out: Path,
                       postfreeze_identity_map: Path | None = None) -> dict[str, Any]:
    prediction_root = prediction_root.resolve()
    ground_truth_root = ground_truth_root.resolve()
    out = out.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite V3.2 review output: {out}")
    freeze, freeze_sha = _verify_prediction_freeze(prediction_root)
    if ground_truth_root.is_relative_to(prediction_root):
        raise RuntimeError("measurement source must remain outside the prediction package")
    prediction_path = prediction_root / "predictions_metric.json"
    if not prediction_path.is_file():
        raise FileNotFoundError(prediction_path)
    prediction_doc = json.loads(prediction_path.read_text(encoding="utf-8"))
    if prediction_doc.get("ground_truth_used") is not False:
        raise RuntimeError("frozen prediction must assert ground_truth_used=false")
    development_tuned = bool(freeze.get("office235_development_labels_used_for_scale_tuning")
        or prediction_doc.get("office235_development_labels_used_for_scale_tuning"))
    predictions = prediction_doc.get("objects", [])
    prediction_ids = [str(row.get("physical_object_id", "")).strip() for row in predictions]
    if not predictions or any(not value for value in prediction_ids) or len(prediction_ids) != len(set(prediction_ids)):
        raise RuntimeError("prediction list must contain unique, non-empty physical_object_id values")

    map_path = ground_truth_root / "ground_truth_object_map.csv"
    measurements_path = ground_truth_root / "ground_truth_measurements.csv"
    if not map_path.is_file() or not measurements_path.is_file():
        raise FileNotFoundError("ground-truth mapping or measurements table is missing")
    map_rows = _read_csv(map_path)
    gt_rows = _read_csv(measurements_path)
    gt_by_id = _ground_truth_index(gt_rows)
    map_by_gt = {str(row.get("ground_truth_physical_object_id", "")).strip(): row
        for row in map_rows if str(row.get("ground_truth_physical_object_id", "")).strip()}
    override_hash = None
    if postfreeze_identity_map is not None:
        postfreeze_identity_map = postfreeze_identity_map.resolve()
        if not postfreeze_identity_map.is_file():
            raise FileNotFoundError(postfreeze_identity_map)
        override_hash = _sha256(postfreeze_identity_map)
        for row in _read_csv(postfreeze_identity_map):
            gt_id = str(row.get("ground_truth_physical_object_id", "")).strip()
            pred_id = str(row.get("predicted_physical_object_id", "")).strip()
            evidence = str(row.get("mapping_evidence", "")).strip()
            if (not gt_id or not pred_id or not evidence
                    or str(row.get("match_status", "")).strip().lower() != "confirmed"
                    or _as_bool(row.get("ambiguity"))
                    or not _as_bool(row.get("reviewed_after_prediction_freeze"))):
                raise ValueError("post-freeze identity overrides must be explicit, reviewed, confirmed, and unambiguous")
            if gt_id not in gt_by_id:
                raise ValueError(f"post-freeze map references an unknown furniture GT id: {gt_id}")
            if pred_id not in prediction_ids:
                raise ValueError(f"post-freeze map references an unknown prediction id: {pred_id}")
            map_by_gt[gt_id] = row
    effective_map_rows = list(map_by_gt.values())
    unique_map, gt_ids_by_prediction, map_by_gt = _confirmed_map_by_prediction(effective_map_rows)

    object_rows: list[dict[str, Any]] = []
    metric_scale = _float(prediction_doc.get("scale_m_per_vggt_unit"))
    for prediction in predictions:
        pred_id = str(prediction["physical_object_id"])
        candidates = sorted(set(gt_ids_by_prediction.get(pred_id, [])))
        if len(candidates) == 1:
            gt_id = candidates[0]
            map_row = map_by_gt.get(gt_id)
            mapping_status = "confirmed_postfreeze" if _as_bool((map_row or {}).get("reviewed_after_prediction_freeze")) else "confirmed"
        elif len(candidates) > 1:
            gt_id = None
            map_row = None
            mapping_status = "ambiguous_multiple_ground_truth_objects"
        else:
            # A GT map entry with a blank prediction ID is deliberately not
            # guessed from category or dimensions.
            gt_id = None
            map_row = None
            mapping_status = "unmapped"
            category_candidates = _ground_truth_candidates(prediction, gt_by_id)
            if category_candidates:
                mapping_status = "unresolved_ground_truth_candidates"
        relative_dimensions, relative_sources = canonical_relative_dimensions(prediction)
        scoring_prediction = {**prediction, "relative_dimensions": relative_dimensions}
        if metric_scale is not None and metric_scale > 0:
            original_dimensions = prediction.get("estimated_dimensions_m") or {}
            scoring_prediction["estimated_dimensions_m"] = {
                axis: relative_dimensions[axis] * metric_scale if relative_dimensions[axis] is not None
                else _float(original_dimensions.get(axis)) for axis in AXES}
        object_rows.append(_score_object(scoring_prediction, gt_by_id.get(gt_id, []) if gt_id else [],
            map_row, gt_id, "ambiguous" if mapping_status == "ambiguous_multiple_ground_truth_objects" else
            "ambiguous" if mapping_status == "unresolved_ground_truth_candidates" else
            "unmapped" if mapping_status == "unmapped" else mapping_status,
            metric_scale))
        object_rows[-1]["identity_mapping_status"] = mapping_status
        object_rows[-1]["relative_dimension_source_by_axis"] = relative_sources
        object_rows[-1]["ground_truth_candidate_ids"] = (category_candidates if mapping_status == "unresolved_ground_truth_candidates"
            else candidates if mapping_status == "ambiguous_multiple_ground_truth_objects" else [])

    # Preserve ground-truth-only objects and unresolved mappings in a second
    # table so the review accounts for both prediction and measured inventories.
    predicted_gt_ids = {row["ground_truth_physical_object_id"] for row in object_rows
        if row.get("ground_truth_physical_object_id")}
    ground_truth_rows = []
    for gt_id, rows in sorted(gt_by_id.items()):
        if gt_id in {"R01", "GT_floor_tile_reference"}:
            continue
        map_row = map_by_gt.get(gt_id, {})
        pred_id = str(map_row.get("predicted_physical_object_id", "")).strip() or None
        status = str(map_row.get("match_status", "unmapped")).strip().lower()
        if _as_bool(map_row.get("ambiguity")) or status == "ambiguous":
            review_status = "identity_mapping_ambiguous"
        elif status == "confirmed" and pred_id in prediction_ids:
            review_status = "mapped_to_prediction"
        else:
            review_status = "no_unique_prediction_mapping"
        ground_truth_rows.append({
            "ground_truth_physical_object_id": gt_id,
            "object_name": rows[0].get("object_name"),
            "predicted_physical_object_id": pred_id,
            "review_status": review_status,
            "has_confirmed_prediction_mapping": bool(gt_id in predicted_gt_ids),
            "measurement_axes": sorted({str(row.get("measurement_axis", "")).upper() for row in rows}),
            "complete_unambiguous_LWH_axes": sorted({
                str(row.get("measurement_axis", "")).upper() for row in rows
                if str(row.get("measurement_axis", "")).upper() in AXES
                and _as_bool(row.get("complete_measurement")) and not _as_bool(row.get("ambiguity"))
                and str(row.get("unit", "m")).strip().lower() in METRE_UNITS
                and _float(row.get("actual_value")) is not None
            }),
        })

    scored_objects = [row for row in object_rows if row["MAPE_percent"] is not None]
    scored_axes = [axis_row for row in object_rows for axis_row in row["axis_errors"].values()
        if axis_row.get("status") == "scored" and axis_row.get("MAPE_percent") is not None]
    axis_mape = {
        axis: {
            "n": sum(1 for row in object_rows if row["axis_errors"][axis].get("status") == "scored"),
            "MAPE_percent": (sum(row["axis_errors"][axis]["MAPE_percent"] for row in object_rows
                if row["axis_errors"][axis].get("status") == "scored") /
                max(1, sum(1 for row in object_rows if row["axis_errors"][axis].get("status") == "scored")))
                if any(row["axis_errors"][axis].get("status") == "scored" for row in object_rows) else None,
        } for axis in AXES
    }
    all_axis_errors = [float(axis_row["absolute_error_cm"]) / 100.0 for axis_row in scored_axes
        if axis_row.get("absolute_error_cm") is not None]
    # The object MAPE macro average prevents objects with more measured axes
    # from silently dominating the per-object review.
    summary = {
        "schema_version": "1.0",
        "protocol": "GeoFactor_OfficeBlind_V3.2_all_object_error_review",
        "status": "complete_all_prediction_rows_with_explicit_metric_coverage",
        "prediction_freeze_sha256": freeze_sha,
        "prediction_file_sha256": _sha256(prediction_path),
        "ground_truth_used_for_inference": False,
        "prediction_files_modified": False,
        "data_split": "Office235_development" if development_tuned else "Office235_development_postfreeze_review",
        "office235_development_labels_used_for_scale_tuning": development_tuned,
        # A post-freeze review is not automatically an independent test. This
        # office has explicitly been assigned to the development split.
        "independent_test_result": False,
        "predicted_object_count": len(object_rows),
        "objects_with_MAPE": len(scored_objects),
        "objects_without_computable_MAPE": len(object_rows) - len(scored_objects),
        "measurement_ground_truth_object_count": len(ground_truth_rows),
        "axis_error_count": len(scored_axes),
        "all_prediction_objects_have_MAPE": len(scored_objects) == len(object_rows),
        "object_macro_MAPE_percent": (sum(row["MAPE_percent"] for row in scored_objects) / len(scored_objects)
            if scored_objects else None),
        "axis_macro_MAPE_percent": (sum(row["MAPE_percent"] for row in scored_axes) / len(scored_axes)
            if scored_axes else None),
        "MAE_m": sum(all_axis_errors) / len(all_axis_errors) if all_axis_errors else None,
        "RMSE_m": math.sqrt(sum(value*value for value in all_axis_errors) / len(all_axis_errors)) if all_axis_errors else None,
        "MAPE_by_axis": axis_mape,
        "room_dimensions_excluded_from_independent_error": True,
        "relative_geometry_source_policy": "use dimensions.observed_extent_relative for reprojection_refined axes; stale relative_dimensions values are not scored",
        "missing_ground_truth_is_null_not_imputed": True,
        "identity_map_override_policy": "only an explicit confirmed one-to-one mapping reviewed after prediction freeze may resolve a row-level pre-review ambiguous match_status; measurement ambiguity/incompleteness still excludes the row",
        "ground_truth_source_sha256": {
            "measurements": _sha256(measurements_path),
            "object_map": _sha256(map_path),
            "postfreeze_identity_map": override_hash,
        },
        "objects": object_rows,
        "ground_truth_objects": ground_truth_rows,
        "freeze_schema": freeze.get("freeze_schema"),
    }

    out.mkdir(parents=True, exist_ok=False)
    (out / "all_object_error_review.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fields = [
        "physical_object_id", "object_name", "category", "ground_truth_physical_object_id",
        "identity_mapping_status", "review_status", "relative_L_vggt_units", "relative_W_vggt_units",
        "relative_H_vggt_units", "relative_dimension_source_by_axis",
        "predicted_L_m", "ground_truth_L_m", "L_error_cm", "L_MAPE_percent",
        "predicted_W_m", "ground_truth_W_m", "W_error_cm", "W_MAPE_percent",
        "predicted_H_m", "ground_truth_H_m", "H_error_cm", "H_MAPE_percent",
        "object_MAPE_percent", "scored_axis_count", "MAE_m", "RMSE_m", "noncanonical_ground_truth_axes",
        "ground_truth_candidate_ids",
    ]
    with (out / "all_object_error_review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in object_rows:
            flat = {"physical_object_id": row["physical_object_id"], "object_name": row["object_name"],
                "category": row["category"], "ground_truth_physical_object_id": row["ground_truth_physical_object_id"],
                "identity_mapping_status": row["identity_mapping_status"], "review_status": row["review_status"],
                "object_MAPE_percent": row["MAPE_percent"], "scored_axis_count": row["scored_axis_count"],
                "relative_dimension_source_by_axis": json.dumps(row["relative_dimension_source_by_axis"], ensure_ascii=False),
                "MAE_m": row["MAE_m"], "RMSE_m": row["RMSE_m"],
                "noncanonical_ground_truth_axes": ";".join(row["noncanonical_ground_truth_axes"]),
                "ground_truth_candidate_ids": ";".join(row["ground_truth_candidate_ids"])}
            for axis in AXES:
                flat[f"relative_{axis}_vggt_units"] = row["relative_dimensions_vggt_units"].get(axis)
            for axis in AXES:
                detail = row["axis_errors"][axis]
                flat[f"predicted_{axis}_m"] = detail.get("prediction_m")
                flat[f"ground_truth_{axis}_m"] = detail.get("ground_truth_m")
                flat[f"{axis}_error_cm"] = detail.get("absolute_error_cm")
                flat[f"{axis}_MAPE_percent"] = detail.get("MAPE_percent")
            writer.writerow(flat)
    with (out / "ground_truth_coverage.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["ground_truth_physical_object_id", "object_name", "predicted_physical_object_id",
            "review_status", "has_confirmed_prediction_mapping", "measurement_axes", "complete_unambiguous_LWH_axes"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in ground_truth_rows:
            writer.writerow({**row,
                "measurement_axes": ";".join(row["measurement_axes"]),
                "complete_unambiguous_LWH_axes": ";".join(row["complete_unambiguous_LWH_axes"])})
    report = [
        "# GeoFactor OfficeBlind V3.2 — 全物品误差审阅",
        "",
        f"- Prediction freeze SHA-256: `{freeze_sha}`",
        f"- 预测对象: {len(object_rows)}；有可计算 MAPE: {len(scored_objects)}；真实值/映射不足: {len(object_rows)-len(scored_objects)}。",
        f"- 对象宏平均 MAPE: {summary['object_macro_MAPE_percent']:.2f}%" if summary["object_macro_MAPE_percent"] is not None else "- 对象宏平均 MAPE: 无可比较对象。",
        f"- 可比较尺寸轴: {len(scored_axes)}；轴宏平均 MAPE: {summary['axis_macro_MAPE_percent']:.2f}%" if summary["axis_macro_MAPE_percent"] is not None else "- 可比较尺寸轴: 0。",
        "- 未测量、身份映射不唯一、测量轴不对应或存在冲突的对象均保留在 CSV 中，误差字段为空；不会按先验补出真实值。",
        "- 房间长宽是校准输入，已从独立误差中排除。",
        "- Office235 实测值用于本候选调参时，本报告明确标为开发分数，不视为独立测试结果。" if development_tuned else "- Office235 本次实测值只用于冻结后的误差审阅。",
        "",
        "完整逐对象轴误差见 `all_object_error_review.csv`；真实值映射覆盖见 `ground_truth_coverage.csv`。",
        "本审阅只读冻结预测，不修改预测文件。",
    ]
    (out / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    if postfreeze_identity_map is not None:
        shutil.copy2(postfreeze_identity_map, out / "postfreeze_identity_review.csv")
    review_files = sorted(path for path in out.rglob("*") if path.is_file()
        and path.name not in {"V3_2_ALL_OBJECT_REVIEW_FROZEN.json", "V3_2_ALL_OBJECT_REVIEW_FROZEN.sha256"})
    review_freeze = {
        "freeze_schema": "GeoFactor OfficeBlind V3.2 all-object error review v1",
        "status": "frozen_postprediction_all_object_review",
        "prediction_freeze_sha256": freeze_sha,
        "ground_truth_used_for_inference": False,
        "prediction_files_modified": False,
        "ground_truth_source_sha256": summary["ground_truth_source_sha256"],
        "files": [{"path": path.relative_to(out).as_posix(), "bytes": path.stat().st_size,
            "sha256": _sha256(path)} for path in review_files],
    }
    review_freeze_path = out / "V3_2_ALL_OBJECT_REVIEW_FROZEN.json"
    review_freeze_path.write_text(json.dumps(review_freeze, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    review_freeze_sha = _sha256(review_freeze_path)
    (out / "V3_2_ALL_OBJECT_REVIEW_FROZEN.sha256").write_text(
        f"{review_freeze_sha}  {review_freeze_path.name}\n", encoding="ascii")
    return {**{key: value for key, value in summary.items() if key not in {"objects", "ground_truth_objects"}},
        "review_freeze_sha256": review_freeze_sha}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path, required=True,
        help="V3 metric candidate or prediction package; must pass its SHA-256 freeze check")
    parser.add_argument("--ground-truth-root", type=Path, required=True,
        help="sealed post-freeze measurement and reviewed identity-map root")
    parser.add_argument("--postfreeze-identity-map", type=Path, default=None,
        help="optional separate human-reviewed identity overrides created after prediction freeze")
    parser.add_argument("--out", type=Path, required=True,
        help="new output directory for the V3.2 all-object review")
    args = parser.parse_args()
    print(json.dumps(review_all_objects(args.prediction_root, args.ground_truth_root, args.out,
        args.postfreeze_identity_map),
        ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
