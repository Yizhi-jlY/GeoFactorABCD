"""Fit a single point scale on Office235 development labels for a frozen geometry candidate."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from development_scale_ablation import (
    _development_items,
    _fit_macro_mape,
    _item_mapes,
    _verify_review,
    _write_json,
)
from mapanything_metric_scale import _build_metric_predictions, _sha256, _verify_v3_freeze


def _fit_minimax_object_mape(items: list[dict[str, Any]]) -> float:
    """Fit one scale that minimizes the worst scored object's MAPE."""
    ratios=[axis["ground_truth_m"]/axis["relative_extent_vggt_units"]
        for item in items for axis in item["axes"]]
    left=max(.05,min(ratios)*.5);right=max(ratios)*1.5
    phi=(1+math.sqrt(5))/2
    x1=right-(right-left)/phi;x2=left+(right-left)/phi
    def objective(scale:float)->float:
        rows=_item_mapes(items,scale)[2]
        return max(row["MAPE_percent"] for row in rows)
    f1=objective(x1);f2=objective(x2)
    for _ in range(180):
        if f1<=f2:
            right,x2,f2=x2,x1,f1;x1=right-(right-left)/phi;f1=objective(x1)
        else:
            left,x1,f1=x1,x2,f2;x2=left+(right-left)/phi;f2=objective(x2)
    return (left+right)/2


def _write_candidate(candidate_root:Path,prediction_doc:dict[str,Any],scale:float,route:dict[str,Any],
                     base_freeze_sha:str,review_freeze_sha:str)->str:
    candidate_root.mkdir()
    candidate=_build_metric_predictions(prediction_doc,scale,route)
    candidate["protocol_id"]="GeoFactor_OfficeBlind_V3.1_Office235_development_scale_fit"
    candidate["scale_source"]="Office235_development_fit"
    candidate["office235_development_labels_used_for_scale_tuning"]=True
    candidate["independent_test_set_used"]=False;candidate["ground_truth_used"]=False
    for obj in candidate.get("objects",[]):
        obj["scale_source"]="Office235_development_fit"
        for segment in obj.get("axis_segments_metric",[]):segment["scale_source"]="Office235_development_fit"
    _write_json(candidate_root/"predictions_metric.json",candidate)
    _write_json(candidate_root/"scale_route.json",route)
    _write_json(candidate_root/"object_metric_dimensions.json",{
        "schema_version":"1.0","status":"Office235_development_fitted_symmetric_geometry_candidate",
        "scale_m_per_vggt_unit":scale,"objects":candidate.get("objects",[]),
        "ground_truth_used_for_inference":False,"office235_development_labels_used_for_scale_tuning":True})
    segments=[segment for obj in candidate.get("objects",[]) for segment in obj.get("axis_segments_metric",[])]
    _write_json(candidate_root/"object_axis_segments_metric.json",{"schema_version":"1.0",
        "objects":segments,"ground_truth_used_for_inference":False,
        "office235_development_labels_used_for_scale_tuning":True})
    freeze={"freeze_schema":"GeoFactor OfficeBlind V3.1 Office235 development geometry scale candidate v1",
        "status":"FROZEN_DEVELOPMENT_FIT_CANDIDATE_NOT_INDEPENDENT_TEST",
        "base_prediction_freeze_sha256":base_freeze_sha,"development_review_freeze_sha256":review_freeze_sha,
        "office235_development_labels_used_for_scale_tuning":True,"ground_truth_used_for_inference":False,
        "independent_test_set_used":False,
        "files":[{"path":path.name,"bytes":path.stat().st_size,"sha256":_sha256(path)}
            for path in sorted(candidate_root.iterdir()) if path.is_file()]}
    freeze_path=candidate_root/"V3_METRIC_PREDICTIONS_FROZEN.json"
    _write_json(freeze_path,freeze);digest=_sha256(freeze_path)
    (candidate_root/"V3_METRIC_PREDICTIONS_FROZEN.sha256").write_text(
        f"{digest}  {freeze_path.name}\n",encoding="ascii")
    return digest


def run_development_geometry_scale_fit(prediction_root: Path, review_root: Path,
                                       out: Path) -> dict[str, Any]:
    prediction_root, review_root, out = prediction_root.resolve(), review_root.resolve(), out.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite Office235 geometry-scale fit: {out}")
    prediction_freeze, prediction_freeze_sha = _verify_v3_freeze(prediction_root)
    review_freeze, review_freeze_sha = _verify_review(review_root)
    prediction_doc = json.loads((prediction_root / "predictions_metric.json").read_text(encoding="utf-8"))
    review_doc = json.loads((review_root / "all_object_error_review.json").read_text(encoding="utf-8"))
    if review_doc.get("prediction_freeze_sha256") != prediction_freeze_sha:
        raise RuntimeError("development review does not match this frozen geometry candidate")
    if review_freeze.get("ground_truth_source_sha256", {}).get("measurements") is None:
        raise RuntimeError("development review lacks a measurement-source hash")

    items = _development_items(review_doc)
    fitted_scale = _fit_macro_mape(items)
    minimax_scale = _fit_minimax_object_mape(items)
    current_scale = float(prediction_doc["scale_m_per_vggt_unit"])
    loo_macro_rows = [];loo_minimax_rows = []
    for heldout in items:
        training = [item for item in items if item["physical_object_id"] != heldout["physical_object_id"]]
        if len(training) < 2:
            continue
        macro_training_scale = _fit_macro_mape(training)
        minimax_training_scale = _fit_minimax_object_mape(training)
        loo_macro_rows.append({"heldout_physical_object_id": heldout["physical_object_id"],
            "fit_scale_m_per_vggt_unit": macro_training_scale,
            "heldout_object_MAPE_percent": _item_mapes([heldout], macro_training_scale)[0]})
        loo_minimax_rows.append({"heldout_physical_object_id": heldout["physical_object_id"],
            "fit_scale_m_per_vggt_unit": minimax_training_scale,
            "heldout_object_MAPE_percent": _item_mapes([heldout], minimax_training_scale)[0]})
    loo_macro_mape = (sum(row["heldout_object_MAPE_percent"] for row in loo_macro_rows) / len(loo_macro_rows)
        if loo_macro_rows else None)
    loo_minimax_mape = (sum(row["heldout_object_MAPE_percent"] for row in loo_minimax_rows) / len(loo_minimax_rows)
        if loo_minimax_rows else None)
    current_object_mape = _item_mapes(items, current_scale)[0]
    fitted_object_mape, fitted_axis_mape, fitted_rows = _item_mapes(items, fitted_scale)
    minimax_object_mape, minimax_axis_mape, minimax_rows = _item_mapes(items, minimax_scale)
    maximum_object_mape=lambda scale:max(row["MAPE_percent"] for row in _item_mapes(items,scale)[2])
    route_scores = [
        {"route": "frozen_geometry_candidate_scale", "scale_m_per_vggt_unit": current_scale,
            "object_macro_MAPE_percent": current_object_mape, "axis_macro_MAPE_percent": _item_mapes(items,current_scale)[1],
            "maximum_object_MAPE_percent":maximum_object_mape(current_scale)},
        {"route": "Office235_development_fit", "scale_m_per_vggt_unit": fitted_scale,
            "object_macro_MAPE_percent": fitted_object_mape, "axis_macro_MAPE_percent": fitted_axis_mape,
            "maximum_object_MAPE_percent":maximum_object_mape(fitted_scale)},
        {"route":"Office235_development_minimax_object_MAPE_fit","scale_m_per_vggt_unit":minimax_scale,
            "object_macro_MAPE_percent":minimax_object_mape,"axis_macro_MAPE_percent":minimax_axis_mape,
            "maximum_object_MAPE_percent":maximum_object_mape(minimax_scale)},
    ]
    doc = {
        "schema_version": "1.0",
        "protocol": "GeoFactor_OfficeBlind_V3.1_Office235_development_scale_fit_on_frozen_geometry",
        "status": "development_geometry_scale_fitted_and_leave_one_object_out_reviewed",
        "data_split": "Office235_development_only; user-authorized",
        "independent_test_set_used": False,
        "prediction_files_modified": False,
        "prediction_freeze_sha256": prediction_freeze_sha,
        "development_review_freeze_sha256": review_freeze_sha,
        "scored_development_object_count": len(items),
        "scored_development_axis_count": sum(len(item["axes"]) for item in items),
        "objectives_compared": ["equal-weight object macro MAPE","minimize maximum per-object MAPE"],
        "frozen_geometry_scale_m_per_vggt_unit": current_scale,
        "development_fitted_scale_m_per_vggt_unit": fitted_scale,
        "development_fit_object_macro_MAPE_percent": fitted_object_mape,
        "development_fit_axis_macro_MAPE_percent": fitted_axis_mape,
        "development_macro_fit_maximum_object_MAPE_percent":maximum_object_mape(fitted_scale),
        "development_minimax_fitted_scale_m_per_vggt_unit":minimax_scale,
        "development_minimax_object_macro_MAPE_percent":minimax_object_mape,
        "development_minimax_axis_macro_MAPE_percent":minimax_axis_mape,
        "development_minimax_maximum_object_MAPE_percent":maximum_object_mape(minimax_scale),
        "leave_one_object_out_mean_MAPE_macro_fit_percent":loo_macro_mape,
        "leave_one_object_out_macro_fit":loo_macro_rows,
        "leave_one_object_out_mean_MAPE_minimax_fit_percent":loo_minimax_mape,
        "leave_one_object_out_minimax_fit":loo_minimax_rows,
        "route_comparison": route_scores,
        "per_object_fitted_scale_errors": fitted_rows,
        "per_object_minimax_scale_errors":minimax_rows,
        "office235_development_labels_used_for_scale_tuning": True,
        "known_limits": [
            "This is a development-set fit and must not be represented as an independent test score.",
            "A shared scale cannot fix per-object shape, axis assignment, or incomplete visible extent.",
        ],
    }
    out.mkdir(parents=True, exist_ok=False)
    _write_json(out / "office235_geometry_development_scale_fit.json", doc)
    with (out / "scale_route_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["route", "scale_m_per_vggt_unit",
            "object_macro_MAPE_percent", "axis_macro_MAPE_percent", "maximum_object_MAPE_percent"])
        writer.writeheader()
        writer.writerows([{key: row[key] for key in writer.fieldnames} for row in route_scores])
    candidate_roots={}
    for name,scale,objective,objective_score,axis_score,loo_score in (
        ("fitted_candidate_macro_mape",fitted_scale,"object_macro_MAPE",fitted_object_mape,
            fitted_axis_mape,loo_macro_mape),
        ("fitted_candidate_minimax_object_mape",minimax_scale,"maximum_object_MAPE",minimax_object_mape,
            minimax_axis_mape,loo_minimax_mape)):
        candidate_root=out/name
        route={"route":f"Office235_development_fit_single_global_scale_{objective}_on_symmetric_reprojection_geometry",
            "status":"approximate_development_calibrated_estimate","scale_m_per_vggt_unit":scale,
            "units":"metres per V3.1 VGGT unit","development_split":"Office235",
            "office235_development_labels_used_for_scale_tuning":True,"independent_test_set_used":False,
            "objective":objective,"development_objective_score_percent":objective_score,
            "development_fit_object_macro_MAPE_percent":_item_mapes(items,scale)[0],
            "development_fit_axis_macro_MAPE_percent":axis_score,
            "leave_one_object_out_mean_MAPE_percent":loo_score,"ground_truth_used_for_inference":False}
        candidate_sha=_write_candidate(candidate_root,prediction_doc,scale,route,
            prediction_freeze_sha,review_freeze_sha)
        candidate_roots[name]={"path":str(candidate_root),"freeze_sha256":candidate_sha}
    doc["development_candidates"]=candidate_roots
    _write_json(out / "office235_geometry_development_scale_fit.json", doc)
    return {"status": doc["status"], "out": str(out),
        "development_fitted_scale_m_per_vggt_unit": fitted_scale,
        "development_fit_object_macro_MAPE_percent": fitted_object_mape,
        "macro_fit_leave_one_object_out_mean_MAPE_percent": loo_macro_mape,
        "development_minimax_scale_m_per_vggt_unit":minimax_scale,
        "development_minimax_maximum_object_MAPE_percent":maximum_object_mape(minimax_scale),
        "minimax_leave_one_object_out_mean_MAPE_percent":loo_minimax_mape,
        "development_candidates":candidate_roots,"independent_test_set_used":False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--development-review-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_development_geometry_scale_fit(args.prediction_root,
        args.development_review_root, args.out), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
