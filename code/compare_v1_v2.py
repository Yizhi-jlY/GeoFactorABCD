"""Structural V1/V2 comparison with optional independent evaluation metrics."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _csv_rows(path:Path)->list[dict]:
    if not path.is_file():return []
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def compare(v1_root:Path,v2_root:Path,out:Path)->dict:
    v1=_csv_rows(v1_root/"furniture_dimensions.csv")
    v2=_csv_rows(v2_root/"furniture_dimensions.csv")
    v1_obs={r.get("observed_views") for r in v1}
    v1_center=sum(1 for r in v1 if any(str(r.get(k) or "").strip() for k in ("center_x","center_y","center_z")))
    v2_pred=json.loads((v2_root/"predictions.json").read_text(encoding="utf-8")) if (v2_root/"predictions.json").is_file() else None
    v2_ass=json.loads((v2_root/"instance_associations.json").read_text(encoding="utf-8")) if (v2_root/"instance_associations.json").is_file() else None
    freeze_path=v2_root/"FINAL_PREDICTIONS_FROZEN.json"
    frozen=json.loads(freeze_path.read_text(encoding="utf-8")) if freeze_path.is_file() else None
    eval_path=v2_root/"evaluation_report"/"evaluation_report.json"
    evaluation=json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.is_file() else None
    result={"comparison_type":"structural pipeline comparison; accuracy only from separate evaluator",
            "V1":{"prediction_rows":len(v1),"unique_room_ids":sorted({r.get("room_id") for r in v1 if r.get("room_id")}),
                  "observed_views_values":sorted(x for x in v1_obs if x),
                  "rows_with_nonempty_center":v1_center,
                  "v1_file_manifest":"REVIEW/v1_output_manifest.csv"},
            "V2":{"prediction_rows":len(v2),
                  "physical_objects":(v2_ass or {}).get("n_physical_objects"),
                  "observation_count":(v2_ass or {}).get("n_observations"),
                  "association_edges_accepted":(v2_ass or {}).get("n_accepted_association_edges"),
                  "camera_count":len((json.loads((v2_root/"camera_poses.json").read_text(encoding="utf-8")).get("poses",[])
                                       if (v2_root/"camera_poses.json").is_file() else [])),
                  "metric_scale_status":(json.loads((v2_root/"scale_estimate.json").read_text(encoding="utf-8")).get("status")
                                         if (v2_root/"scale_estimate.json").is_file() else "NOT_RUN"),
                  "prediction_frozen":frozen is not None,
                  "evaluation_status":"available" if evaluation else "NOT_RUN"},
            "evaluation_metrics":(None if evaluation is None else {
                 "room_dimensions":evaluation.get("room_dimensions"),
                 "furniture_dimensions":evaluation.get("furniture_dimensions",{}).get("metrics_by_ground_truth_axis"),
                 "cross_view_association":evaluation.get("cross_view_association")}),
            "ground_truth_used_for_inference":False}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result


def main()->int:
    ap=argparse.ArgumentParser();ap.add_argument("--v1",type=Path,required=True)
    ap.add_argument("--v2",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();r=compare(a.v1,a.v2,a.out)
    print(json.dumps({"v1_rows":r["V1"]["prediction_rows"],"v2_rows":r["V2"]["prediction_rows"],
                      "evaluation":r["V2"]["evaluation_status"]},ensure_ascii=False))
    return 0

if __name__=="__main__":raise SystemExit(main())
