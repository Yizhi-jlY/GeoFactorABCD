"""Fit and ablate one shared metric scale using authorized Office235 dev labels.

This creates a separate development-fit candidate from frozen relative geometry.
The result is an in-sample development score, not an independent test result.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from mapanything_metric_scale import _build_metric_predictions


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _positive(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _extent(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("value", value.get("observed_extent_relative"))
    return _positive(value)


def _verify_v3_freeze(root: Path) -> tuple[dict[str, Any], str]:
    freeze_path = root / "V3_METRIC_PREDICTIONS_FROZEN.json"
    sidecar = root / "V3_METRIC_PREDICTIONS_FROZEN.sha256"
    if not freeze_path.is_file() or not sidecar.is_file():
        raise RuntimeError(f"missing V3 metric freeze under {root}")
    freeze_sha = _sha256(freeze_path)
    if sidecar.read_text(encoding="ascii").split()[0] != freeze_sha:
        raise RuntimeError("V3 metric freeze SHA-256 mismatch")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    for item in freeze.get("files", []):
        path = root / item["path"]
        if (not path.is_file() or path.stat().st_size != item.get("bytes")
                or _sha256(path) != item.get("sha256")):
            raise RuntimeError(f"frozen V3 file changed: {item.get('path')}")
    return freeze, freeze_sha


def _verify_review(root: Path) -> tuple[dict[str, Any], str]:
    freeze_path = root / "V3_2_ALL_OBJECT_REVIEW_FROZEN.json"
    sidecar = root / "V3_2_ALL_OBJECT_REVIEW_FROZEN.sha256"
    if not freeze_path.is_file() or not sidecar.is_file():
        freeze_path = root / "V3_1_ALL_OBJECT_REVIEW_FROZEN.json"
        sidecar = root / "V3_1_ALL_OBJECT_REVIEW_FROZEN.sha256"
    if not freeze_path.is_file() or not sidecar.is_file():
        raise RuntimeError("Office235 development labels must come from a frozen all-object review")
    digest = _sha256(freeze_path)
    if sidecar.read_text(encoding="ascii").split()[0] != digest:
        raise RuntimeError("V3.2 review freeze SHA-256 mismatch")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    for item in freeze.get("files", []):
        path = root / item["path"]
        if (not path.is_file() or path.stat().st_size != item.get("bytes")
                or _sha256(path) != item.get("sha256")):
            raise RuntimeError(f"frozen V3.2 review file changed: {item.get('path')}")
    return freeze, digest


def _development_items(review: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for obj in review.get("objects", []):
        if obj.get("MAPE_percent") is None:
            continue
        relative = obj.get("relative_dimensions_vggt_units") or {}
        mapping = obj.get("axis_mapping") or {axis: axis for axis in "LWH"}
        axes = []
        for gt_axis in "LWH":
            detail = (obj.get("axis_errors") or {}).get(gt_axis) or {}
            if detail.get("status") != "scored":
                continue
            pred_axis = str(mapping.get(gt_axis, gt_axis))
            rel = _extent(relative.get(pred_axis))
            gt = _positive(detail.get("ground_truth_m"))
            if rel is not None and gt is not None:
                axes.append({"ground_truth_axis": gt_axis, "prediction_axis": pred_axis,
                    "relative_extent_vggt_units": rel, "ground_truth_m": gt})
        if axes:
            items.append({"physical_object_id": obj["physical_object_id"], "axes": axes})
    if len(items) < 2:
        raise ValueError("scale fit requires at least two uniquely mapped, measured objects")
    return items


def _item_mapes(items: list[dict[str, Any]], scale: float) -> tuple[float | None, float | None, list[dict[str, Any]]]:
    rows = []
    axis_mapes = []
    object_mapes = []
    for item in items:
        axis_rows = []
        for axis in item["axes"]:
            pred = scale * axis["relative_extent_vggt_units"]
            gt = axis["ground_truth_m"]
            mape = abs(pred - gt) / abs(gt) * 100.0
            axis_rows.append({**axis, "prediction_m": pred,
                "absolute_error_cm": abs(pred - gt) * 100.0, "MAPE_percent": mape})
            axis_mapes.append(mape)
        object_mape = sum(row["MAPE_percent"] for row in axis_rows) / len(axis_rows)
        object_mapes.append(object_mape)
        rows.append({"physical_object_id": item["physical_object_id"],
            "MAPE_percent": object_mape, "scored_axis_count": len(axis_rows), "axes": axis_rows})
    return (sum(object_mapes) / len(object_mapes),
        sum(axis_mapes) / len(axis_mapes), rows)


def _fit_macro_mape(items: list[dict[str, Any]]) -> float:
    ratios = [axis["ground_truth_m"] / axis["relative_extent_vggt_units"]
        for item in items for axis in item["axes"]]
    lower = max(0.05, min(ratios) * 0.5)
    upper = max(ratios) * 1.5
    # Golden-section search over one positive, global scale. The objective is
    # the equal-weight macro mean of per-object MAPE on the dev set.
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    left, right = lower, upper
    x1 = right - (right - left) / phi
    x2 = left + (right - left) / phi
    f1 = _item_mapes(items, x1)[0]
    f2 = _item_mapes(items, x2)[0]
    for _ in range(180):
        if f1 <= f2:
            right, x2, f2 = x2, x1, f1
            x1 = right - (right - left) / phi
            f1 = _item_mapes(items, x1)[0]
        else:
            left, x1, f1 = x1, x2, f2
            x2 = left + (right - left) / phi
            f2 = _item_mapes(items, x2)[0]
    return (left + right) / 2.0


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_development_scale_ablation(prediction_root: Path, mapanything_root: Path,
                                   development_review_root: Path, out: Path) -> dict[str, Any]:
    prediction_root, mapanything_root = prediction_root.resolve(), mapanything_root.resolve()
    development_review_root, out = development_review_root.resolve(), out.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite Office235 development scale ablation: {out}")
    base_freeze, base_sha = _verify_v3_freeze(prediction_root)
    mapany_freeze_path = mapanything_root / "V3_2_MAPANYTHING_CANDIDATE_FROZEN.json"
    mapany_sidecar = mapanything_root / "V3_2_MAPANYTHING_CANDIDATE_FROZEN.sha256"
    if not mapany_freeze_path.is_file() or not mapany_sidecar.is_file():
        mapany_freeze_path = mapanything_root / "V3_1_MAPANYTHING_CANDIDATE_FROZEN.json"
        mapany_sidecar = mapanything_root / "V3_1_MAPANYTHING_CANDIDATE_FROZEN.sha256"
    if not mapany_freeze_path.is_file() or not mapany_sidecar.is_file():
        raise RuntimeError("MapAnything candidate is not frozen")
    mapany_sha = _sha256(mapany_freeze_path)
    if mapany_sidecar.read_text(encoding="ascii").split()[0] != mapany_sha:
        raise RuntimeError("MapAnything candidate freeze SHA-256 mismatch")
    mapany_freeze = json.loads(mapany_freeze_path.read_text(encoding="utf-8"))
    if mapany_freeze.get("base_prediction_freeze_sha256") != base_sha:
        raise RuntimeError("MapAnything candidate is from a different V3 prediction freeze")
    for item in mapany_freeze.get("files", []):
        path = mapanything_root / item["path"]
        if not path.is_file() or path.stat().st_size != item.get("bytes") or _sha256(path) != item.get("sha256"):
            raise RuntimeError(f"frozen MapAnything output changed: {item.get('path')}")

    review_freeze, review_sha = _verify_review(development_review_root)
    review_doc_path = development_review_root / "all_object_error_review.json"
    review = json.loads(review_doc_path.read_text(encoding="utf-8"))
    if review.get("prediction_freeze_sha256") != mapany_sha:
        raise RuntimeError("development review does not match the MapAnything metric candidate freeze")
    if review_freeze.get("ground_truth_source_sha256", {}).get("measurements") is None:
        raise RuntimeError("development review lacks a measurement-source hash")

    items = _development_items(review)
    fitted_scale = _fit_macro_mape(items)
    base_prediction = json.loads((prediction_root / "predictions_metric.json").read_text(encoding="utf-8"))
    mapany_route = json.loads((mapanything_root / "scale_route_mapanything.json").read_text(encoding="utf-8"))
    current_scale = float(base_prediction["scale_m_per_vggt_unit"])
    mapany_scale = float(mapany_route["scale_m_per_vggt_unit"])

    # Leave one physical object out to estimate how sensitive the fitted point
    # scale is to each measured item. The held-out object is not used in its fit.
    loo_rows = []
    for heldout in items:
        training = [item for item in items if item["physical_object_id"] != heldout["physical_object_id"]]
        if len(training) < 2:
            continue
        train_scale = _fit_macro_mape(training)
        heldout_mape = _item_mapes([heldout], train_scale)[0]
        loo_rows.append({"heldout_physical_object_id": heldout["physical_object_id"],
            "fit_scale_m_per_vggt_unit": train_scale,
            "heldout_object_MAPE_percent": heldout_mape})
    loo_mape = (sum(row["heldout_object_MAPE_percent"] for row in loo_rows) / len(loo_rows)
        if loo_rows else None)

    route_scores = []
    for name, scale in (("V3_2_fused_room_and_size_prior", current_scale),
                        ("MapAnything_aspect_group_median", mapany_scale),
                        ("Office235_development_fit", fitted_scale)):
        object_macro, axis_macro, detail = _item_mapes(items, scale)
        route_scores.append({"route": name, "scale_m_per_vggt_unit": scale,
            "object_macro_MAPE_percent": object_macro, "axis_macro_MAPE_percent": axis_macro,
            "per_object": detail})
    dev_doc = {
        "schema_version": "1.0",
        "protocol": "GeoFactor_OfficeBlind_V3.2_office235_development_scale_ablation",
        "status": "development_scale_fitted_and_crossvalidated",
        "data_split": "Office235_development_only; user-authorized",
        "independent_test_set_used": False,
        "prediction_files_modified": False,
        "base_prediction_freeze_sha256": base_sha,
        "mapanything_candidate_freeze_sha256": mapany_sha,
        "development_review_freeze_sha256": review_sha,
        "scored_development_object_count": len(items),
        "scored_development_axis_count": sum(len(item["axes"]) for item in items),
        "objective": "minimize equal-weight macro MAPE across mapped development objects using one shared isotropic scale",
        "development_fitted_scale_m_per_vggt_unit": fitted_scale,
        "development_fit_object_macro_MAPE_percent": _item_mapes(items, fitted_scale)[0],
        "development_fit_axis_macro_MAPE_percent": _item_mapes(items, fitted_scale)[1],
        "leave_one_object_out_mean_MAPE_percent": loo_mape,
        "leave_one_object_out": loo_rows,
        "route_ablation": route_scores,
        "known_limits": [
            "This is an Office235 development fit and must not be reported as an independent test score.",
            "A single global scale cannot correct object-specific missing extent or axis errors.",
            "Only complete, uniquely mapped, canonical L/W/H measurements contribute to the fitted scale.",
        ],
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_json(out / "office235_development_scale_ablation.json", dev_doc)
    with (out / "scale_route_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["route", "scale_m_per_vggt_unit",
            "object_macro_MAPE_percent", "axis_macro_MAPE_percent"])
        writer.writeheader()
        for row in route_scores:
            writer.writerow({key: row[key] for key in writer.fieldnames})

    candidate_root = out / "fitted_candidate"
    candidate_root.mkdir()
    from mapanything_metric_scale import _build_metric_predictions
    fit_route = {
        "route": "Office235_development_fit_single_global_scale",
        "status": "approximate_development_calibrated_estimate",
        "scale_m_per_vggt_unit": fitted_scale,
        "units": "metres per V3.2 VGGT unit",
        "development_split": "Office235",
        "office235_development_labels_used_for_scale_tuning": True,
        "independent_test_set_used": False,
        "objective": "object_macro_MAPE",
        "development_fit_object_macro_MAPE_percent": dev_doc["development_fit_object_macro_MAPE_percent"],
        "leave_one_object_out_mean_MAPE_percent": loo_mape,
        "ground_truth_used_for_inference": False,
    }
    candidate_prediction = _build_metric_predictions(base_prediction, fitted_scale, fit_route)
    candidate_prediction["protocol_id"] = "GeoFactor_OfficeBlind_V3.2_Office235_development_scale_fit"
    candidate_prediction["scale_source"] = "Office235_development_fit"
    candidate_prediction["office235_development_labels_used_for_scale_tuning"] = True
    candidate_prediction["independent_test_set_used"] = False
    candidate_prediction["ground_truth_used"] = False
    for obj in candidate_prediction.get("objects", []):
        obj["scale_source"] = "Office235_development_fit"
        for segment in obj.get("axis_segments_metric", []):
            segment["scale_source"] = "Office235_development_fit"
    prediction_path = candidate_root / "predictions_metric.json"
    _write_json(prediction_path, candidate_prediction)
    _write_json(candidate_root / "scale_route.json", fit_route)
    _write_json(candidate_root / "object_metric_dimensions.json", {
        "schema_version": "1.0", "status": "development_fitted_scale_candidate",
        "scale_m_per_vggt_unit": fitted_scale, "objects": candidate_prediction.get("objects", []),
        "ground_truth_used_for_inference": False, "office235_development_labels_used_for_scale_tuning": True})
    segments = [segment for obj in candidate_prediction.get("objects", [])
        for segment in obj.get("axis_segments_metric", [])]
    _write_json(candidate_root / "object_axis_segments_metric.json", {
        "schema_version": "1.0", "objects": segments, "ground_truth_used_for_inference": False,
        "office235_development_labels_used_for_scale_tuning": True})
    files = sorted(path for path in candidate_root.iterdir() if path.is_file())
    candidate_freeze = {
        "freeze_schema": "GeoFactor OfficeBlind V3.2 Office235 development scale candidate v1",
        "status": "FROZEN_DEVELOPMENT_FIT_CANDIDATE_NOT_INDEPENDENT_TEST",
        "base_prediction_freeze_sha256": base_sha,
        "input_mapanything_candidate_freeze_sha256": mapany_sha,
        "development_review_freeze_sha256": review_sha,
        "office235_development_labels_used_for_scale_tuning": True,
        "ground_truth_used_for_inference": False,
        "independent_test_set_used": False,
        "files": [{"path": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)} for path in files],
    }
    candidate_freeze_path = candidate_root / "V3_METRIC_PREDICTIONS_FROZEN.json"
    _write_json(candidate_freeze_path, candidate_freeze)
    candidate_freeze_sha = _sha256(candidate_freeze_path)
    (candidate_root / "V3_METRIC_PREDICTIONS_FROZEN.sha256").write_text(
        f"{candidate_freeze_sha}  {candidate_freeze_path.name}\n", encoding="ascii")
    dev_doc["development_candidate_prediction_freeze_sha256"] = candidate_freeze_sha
    dev_doc["development_candidate_path"] = str(candidate_root)
    _write_json(out / "office235_development_scale_ablation.json", dev_doc)
    return {
        "status": dev_doc["status"],
        "out": str(out),
        "development_fitted_scale_m_per_vggt_unit": fitted_scale,
        "development_fit_object_macro_MAPE_percent": dev_doc["development_fit_object_macro_MAPE_percent"],
        "leave_one_object_out_mean_MAPE_percent": loo_mape,
        "development_candidate_freeze_sha256": candidate_freeze_sha,
        "independent_test_set_used": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--mapanything-root", type=Path, required=True)
    parser.add_argument("--development-review-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run_development_scale_ablation(args.prediction_root, args.mapanything_root,
        args.development_review_root, args.out)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
