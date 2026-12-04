"""Independent post-freeze evaluator. It reads sealed GT and writes only evaluation outputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import defaultdict
from itertools import combinations
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def verify_frozen(root:Path)->dict:
    freeze_path=root/"FINAL_PREDICTIONS_FROZEN.json"
    if not freeze_path.is_file():raise RuntimeError("cannot evaluate before FINAL_PREDICTIONS_FROZEN.json exists")
    frozen=json.loads(freeze_path.read_text(encoding="utf-8"))
    changed=[]
    for item in frozen.get("prediction_files",[]):
        p=root/item["relative_path"]
        if not p.is_file() or p.stat().st_size!=item["bytes"] or sha256(p)!=item["sha256"]:
            changed.append(item["relative_path"])
    if changed:raise RuntimeError(f"frozen prediction hashes changed: {changed[:12]}")
    return frozen


def _as_bool(v:Any)->bool:
    return str(v).strip().lower() in {"true","1","yes","y"}


def _float(v:Any)->float|None:
    try:
        if v is None or str(v).strip()=="":return None
        x=float(v);return x if math.isfinite(x) else None
    except (ValueError,TypeError):return None


def _metrics(pairs:list[dict])->dict:
    if not pairs:return {"n":0,"MAE":None,"MAPE_percent":None,"RMSE":None}
    err=[abs(float(x["prediction_m"])-float(x["ground_truth_m"])) for x in pairs]
    rel=[e/abs(float(x["ground_truth_m"])) for e,x in zip(err,pairs) if abs(float(x["ground_truth_m"]))>1e-9]
    return {"n":len(err),"MAE":sum(err)/len(err),
            "MAPE_percent":(100*sum(rel)/len(rel) if rel else None),
            "RMSE":math.sqrt(sum(e*e for e in err)/len(err))}


def _axis_eval(pred_rows:dict[str,dict], gt_rows:list[dict], object_map:dict[str,dict]|None=None)->dict:
    object_map=object_map or {}
    mapped_gt_by_prediction=defaultdict(set)
    for gt_id,mapping_row in object_map.items():
        pred_id=(mapping_row.get("predicted_physical_object_id") or "").strip()
        if pred_id and mapping_row.get("match_status","confirmed").strip().lower()=="confirmed" and not _as_bool(mapping_row.get("ambiguity")):
            mapped_gt_by_prediction[pred_id].add(gt_id)
    non_unique_prediction_ids={pred_id for pred_id,gt_ids in mapped_gt_by_prediction.items() if len(gt_ids)>1}
    eligible=[]; skipped=[]
    by_object={}
    for r in gt_rows:
        pid=r.get("physical_object_id","").strip()
        if not pid or pid=="R01":continue
        by_object.setdefault(pid,[]).append(r)
    for pid,rows in by_object.items():
        mapping=object_map.get(pid)
        if mapping is not None and (mapping.get("match_status","confirmed").strip().lower()!="confirmed"
                                    or _as_bool(mapping.get("ambiguity"))):
            skipped.append({"physical_object_id":pid,"reason":"identity_mapping_ambiguous_or_unconfirmed",
                            "mapping_evidence":mapping.get("mapping_evidence")})
            continue
        prediction_pid=(mapping or {}).get("predicted_physical_object_id") or pid
        if prediction_pid in non_unique_prediction_ids:
            skipped.append({"physical_object_id":pid,"prediction_physical_object_id":prediction_pid,
                            "reason":"non_unique_gt_to_prediction_mapping"})
            continue
        pred=pred_rows.get(prediction_pid)
        if pred is None:
            skipped.append({"physical_object_id":pid,"prediction_physical_object_id":prediction_pid,
                            "reason":"no_exact_physical_object_id_match"});continue
        use=[r for r in rows if r.get("match_status","confirmed").strip().lower()=="confirmed"
             and _as_bool(r.get("complete_measurement")) and not _as_bool(r.get("ambiguity"))]
        for row in rows:
            if row in use:continue
            axis=row.get("measurement_axis","" ).strip()
            reason=("gt_measurement_axis_ambiguous" if _as_bool(row.get("ambiguity"))
                    else "gt_measurement_not_complete" if not _as_bool(row.get("complete_measurement"))
                    else "gt_measurement_not_confirmed")
            skipped.append({"physical_object_id":pid,"prediction_physical_object_id":prediction_pid,
                "measurement_axis":axis,"reason":reason,"original_file":row.get("original_file"),
                "measurement_evidence":row.get("measurement_evidence")})
        if not use:
            skipped.append({"physical_object_id":pid,"prediction_physical_object_id":prediction_pid,
                            "reason":"no_confirmed_complete_unambiguous_gt"});continue
        axes={r.get("measurement_axis","").strip().upper():r for r in use}
        for row in use:
            axis=row.get("measurement_axis","").strip().upper()
            if axis not in {"L","W","H"}:
                skipped.append({"physical_object_id":pid,"prediction_physical_object_id":prediction_pid,
                    "measurement_axis":axis,"reason":"gt_measurement_axis_not_mapped_to_prediction_LWH",
                    "original_file":row.get("original_file"),"measurement_evidence":row.get("measurement_evidence")})
        pred_dims={a:_float(pred.get(a)) for a in ("L","W","H")}
        # Horizontal L/W may swap as a pair; H is always the vertical axis.
        has_pair=all(a in axes and _float(axes[a].get("actual_value")) is not None for a in ("L","W"))
        if has_pair and pred_dims["L"] is not None and pred_dims["W"] is not None:
            direct=abs(pred_dims["L"]-float(axes["L"]["actual_value"]))+abs(pred_dims["W"]-float(axes["W"]["actual_value"]))
            swap=abs(pred_dims["W"]-float(axes["L"]["actual_value"]))+abs(pred_dims["L"]-float(axes["W"]["actual_value"]))
            mapping={"L":"W","W":"L"} if swap<direct else {"L":"L","W":"W"}
        else:
            mapping={"L":"L","W":"W"}
        object_used=0
        for axis in ("L","W","H"):
            row=axes.get(axis)
            if row is None:continue
            gt=_float(row.get("actual_value"))
            pred_axis=mapping.get(axis,axis) if axis in {"L","W"} else "H"
            pv=pred_dims.get(pred_axis)
            if gt is None or pv is None:
                skipped.append({"physical_object_id":pid,"prediction_physical_object_id":prediction_pid,
                                "measurement_axis":axis,
                                "prediction_axis":pred_axis,"reason":"missing_prediction_or_gt_not_zero_filled"})
                continue
            if str(row.get("unit","m")).strip().lower() not in {"m","meter","metre","meters","metres"}:
                skipped.append({"physical_object_id":pid,"prediction_physical_object_id":prediction_pid,
                                "measurement_axis":axis,"reason":"unsupported_gt_unit"});continue
            item={"physical_object_id":pid,"object_name":row.get("object_name"),
                  "prediction_physical_object_id":prediction_pid,
                  "measurement_axis":axis,"prediction_axis":pred_axis,
                  "prediction_m":pv,"ground_truth_m":gt,
                  "absolute_error_cm":abs(pv-gt)*100,
                  "relative_error_percent":abs(pv-gt)/abs(gt)*100 if abs(gt)>1e-9 else None,
                  "confidence":pred.get(f"{pred_axis}_confidence"),
                  "scale_source":pred.get("scale_source"),
                  "original_file":row.get("original_file"),
                  "measurement_evidence":row.get("measurement_evidence"),
                  "complete_measurement":row.get("complete_measurement"),"ambiguity":row.get("ambiguity"),
                  "axis_mapping":mapping if axis in {"L","W"} else {"H":"H"}}
            eligible.append(item);object_used+=1
        if object_used==0:
            skipped.append({"physical_object_id":pid,"prediction_physical_object_id":prediction_pid,
                            "reason":"no_same_object_same_axis_comparison"})
    by_axis={a:_metrics([x for x in eligible if x["measurement_axis"]==a]) for a in ("L","W","H")}
    return {"matched_axis_rows":eligible,"skipped":skipped,
            "metrics_by_ground_truth_axis":by_axis,"metrics_all_axes":_metrics(eligible)}


def _room_eval(room_pred:dict,gt_rows:list[dict])->dict:
    gt={r.get("measurement_axis","").strip().lower():r for r in gt_rows
        if r.get("physical_object_id","").strip()=="R01" and
        r.get("match_status","confirmed").strip().lower()=="confirmed" and
        _as_bool(r.get("complete_measurement")) and not _as_bool(r.get("ambiguity"))}
    room=room_pred.get("room_extent_horizontal_vertical",{})
    if not str(room_pred.get("units","")).lower().startswith("metres"):
        return {"status":"not_evaluable","reason":"predicted room extent has no accepted metric scale",
                "prediction_units":room_pred.get("units")}
    X,Y=room.get("X"),room.get("Y")
    width=_float(gt.get("room_width",{}).get("actual_value"))
    length=_float(gt.get("room_length",{}).get("actual_value"))
    if X is None or Y is None or width is None or length is None:
        return {"status":"not_evaluable","reason":"room extent or confirmed room width/length GT unavailable"}
    if any(str(gt[axis].get("unit","m")).strip().lower() not in {"m","meter","metre","meters","metres"}
           for axis in ("room_width","room_length")):
        return {"status":"not_evaluable","reason":"room Ground Truth axes are not both in metres"}
    direct=abs(float(X)-width)+abs(float(Y)-length)
    swap=abs(float(Y)-width)+abs(float(X)-length)
    mapping={"X":"room_width","Y":"room_length"} if direct<=swap else {"X":"room_length","Y":"room_width"}
    pairs=[]
    for pred_axis,gt_axis in mapping.items():
        gtrow=gt[gt_axis];pv=float(room[pred_axis]);gv=float(gtrow["actual_value"])
        pairs.append({"prediction_axis":pred_axis,"measurement_axis":gt_axis,
                      "prediction_m":pv,"ground_truth_m":gv,
                      "absolute_error_cm":abs(pv-gv)*100,
                      "relative_error_percent":abs(pv-gv)/abs(gv)*100 if abs(gv)>1e-9 else None,
                      "original_file":gtrow.get("original_file"),
                      "measurement_evidence":gtrow.get("measurement_evidence")})
    return {"status":"evaluated","axis_mapping":mapping,"pairs":pairs,"metrics":_metrics(pairs),
            "prediction_extent_status":room.get("status"),"prediction_units":room.get("units")}


def _association_eval(prediction_rows:list[dict], gt_rows:list[dict])->dict:
    """Pairwise identity evaluation using independently labelled GT IDs."""
    pred_by_obs={};duplicate_prediction_obs=set()
    for row in prediction_rows:
        obs=row.get("observation_id")
        if not obs:continue
        if obs in pred_by_obs:duplicate_prediction_obs.add(obs)
        pred_by_obs[obs]=row.get("physical_object_id")
    gt_by_obs={};ambiguous=[];conflicting=set()
    for row in gt_rows:
        if row.get("match_status","confirmed").strip().lower()!="confirmed" or _as_bool(row.get("ambiguity")):
            ambiguous.append({"observation_id":row.get("observation_id"),"reason":"unconfirmed_or_ambiguous_gt_label"});continue
        obs=(row.get("observation_id") or "").strip();gt_id=(row.get("physical_object_id") or "").strip()
        if not obs or not gt_id:
            ambiguous.append({"observation_id":obs or None,"reason":"missing_observation_or_gt_physical_id"});continue
        if obs in gt_by_obs and gt_by_obs[obs]!=gt_id:
            conflicting.add(obs);gt_by_obs.pop(obs,None);continue
        if obs not in conflicting:gt_by_obs[obs]=gt_id
    eligible=[];missing=[]
    for obs,gt_id in gt_by_obs.items():
        pred_id=pred_by_obs.get(obs)
        if not pred_id or obs in duplicate_prediction_obs:
            missing.append({"observation_id":obs,"ground_truth_physical_object_id":gt_id,
                            "reason":"missing_or_duplicate_prediction_observation"});continue
        eligible.append({"observation_id":obs,"ground_truth_physical_object_id":gt_id,
                         "predicted_physical_object_id":pred_id})
    tp=fp=fn=tn=0
    for a,b in combinations(eligible,2):
        gt_same=a["ground_truth_physical_object_id"]==b["ground_truth_physical_object_id"]
        pred_same=a["predicted_physical_object_id"]==b["predicted_physical_object_id"]
        if gt_same and pred_same:tp+=1
        elif not gt_same and pred_same:fp+=1
        elif gt_same and not pred_same:fn+=1
        else:tn+=1
    n_pairs=tp+fp+fn+tn
    precision=tp/(tp+fp) if tp+fp else None;recall=tp/(tp+fn) if tp+fn else None
    f1=2*precision*recall/(precision+recall) if precision is not None and recall is not None and precision+recall else None
    gt_to_pred=defaultdict(set);pred_to_gt=defaultdict(set)
    for row in eligible:
        gt_to_pred[row["ground_truth_physical_object_id"]].add(row["predicted_physical_object_id"])
        pred_to_gt[row["predicted_physical_object_id"]].add(row["ground_truth_physical_object_id"])
    return {"status":"evaluated" if n_pairs else "not_evaluable",
        "metric":"pairwise observation identity; GT IDs define same/different pairs",
        "scope":"confirmed independently labelled observations only",
        "n_annotated_observations":len(eligible),"n_ground_truth_objects":len(gt_to_pred),
        "n_prediction_objects_in_scope":len(pred_to_gt),"n_pairs":n_pairs,
        "TP":tp,"FP":fp,"FN":fn,"TN":tn,"precision":precision,"recall":recall,"F1":f1,
        "pairwise_accuracy":(tp+tn)/n_pairs if n_pairs else None,
        "fully_consolidated_gt_objects":sum(1 for ids in gt_to_pred.values() if len(ids)==1),
        "split_gt_objects":{pid:sorted(ids) for pid,ids in gt_to_pred.items() if len(ids)>1},
        "overmerged_prediction_objects":{pid:sorted(ids) for pid,ids in pred_to_gt.items() if len(ids)>1},
        "coverage_fraction_of_prediction_observations":len(eligible)/max(1,len(pred_by_obs)),
        "skipped_ambiguous_gt_rows":ambiguous,"skipped_missing_prediction_rows":missing,
        "conflicting_gt_observation_ids":sorted(conflicting),
        "duplicate_prediction_observation_ids":sorted(duplicate_prediction_obs),"annotated_rows":eligible}


def evaluate(prediction_root:Path,sealed_root:Path,out_dir:Path)->dict:
    frozen=verify_frozen(prediction_root)
    if sealed_root.resolve().is_relative_to(prediction_root.resolve()):
        raise RuntimeError("sealed Ground Truth must be outside the prediction/inference workspace")
    gt_path=sealed_root/"ground_truth_measurements.csv"
    if not gt_path.is_file():raise FileNotFoundError(f"sealed evaluator table missing: {gt_path}")
    gt_rows=list(csv.DictReader(gt_path.open(encoding="utf-8-sig",newline="")))
    if not gt_rows:raise RuntimeError("ground_truth_measurements.csv is empty")
    pred_rows={r["physical_object_id"]:r for r in csv.DictReader(
        (prediction_root/"furniture_dimensions.csv").open(encoding="utf-8-sig",newline=""))}
    room_pred=json.loads((prediction_root/"room_reconstruction.json").read_text(encoding="utf-8"))
    object_map_path=sealed_root/"ground_truth_object_map.csv"
    object_map={}
    if object_map_path.is_file():
        for row in csv.DictReader(object_map_path.open(encoding="utf-8-sig",newline="")):
            object_map[row["ground_truth_physical_object_id"]]=row
    mapped_gt_by_prediction=defaultdict(set)
    for gt_id,row in object_map.items():
        pred_id=(row.get("predicted_physical_object_id") or "").strip()
        if pred_id and row.get("match_status","confirmed").strip().lower()=="confirmed" and not _as_bool(row.get("ambiguity")):
            mapped_gt_by_prediction[pred_id].add(gt_id)
    non_unique_prediction_ids={pid for pid,gt_ids in mapped_gt_by_prediction.items() if len(gt_ids)>1}
    furniture=_axis_eval(pred_rows,gt_rows,object_map)
    room=_room_eval(room_pred,gt_rows)
    assoc_path=sealed_root/"ground_truth_associations.csv"
    association={"status":"not_available","reason":"no independent observation-to-physical-object GT mapping supplied"}
    if assoc_path.is_file():
        gt_assoc_rows=list(csv.DictReader(assoc_path.open(encoding="utf-8-sig",newline="")))
        pred=json.loads((prediction_root/"instance_associations.json").read_text(encoding="utf-8"))
        association=_association_eval(pred.get("observation_associations",[]),gt_assoc_rows)
    out_dir.mkdir(parents=True,exist_ok=True)
    shutil.copy2(gt_path,out_dir/"ground_truth_measurements.csv")
    if object_map_path.is_file():shutil.copy2(object_map_path,out_dir/"ground_truth_object_map.csv")
    if assoc_path.is_file():shutil.copy2(assoc_path,out_dir/"ground_truth_associations.csv")
    frozen_after=verify_frozen(prediction_root)
    if frozen_after["prediction_files"]!=frozen["prediction_files"]:
        raise RuntimeError("prediction manifest changed during evaluation")
    report={"evaluated_at_utc":datetime.now(timezone.utc).isoformat(),
            "prediction_freeze_sha256":sha256(prediction_root/"FINAL_PREDICTIONS_FROZEN.json"),
            "ground_truth_source":str(gt_path),"ground_truth_rows":len(gt_rows),
            "ground_truth_used_for_inference":False,"prediction_files_modified":False,
            "room_dimensions":room,"furniture_dimensions":furniture,
            "identity_mapping_audit":{"ground_truth_objects_mapped":len(object_map),
                "confirmed_unique_mappings":sum(1 for gt_id,row in object_map.items()
                    if row.get("match_status","confirmed").strip().lower()=="confirmed"
                    and not _as_bool(row.get("ambiguity"))
                    and row.get("predicted_physical_object_id")
                    and row.get("predicted_physical_object_id") not in non_unique_prediction_ids),
                "ambiguous_or_unmatched_mappings":sum(1 for row in object_map.values()
                    if row.get("match_status","confirmed").strip().lower()!="confirmed" or _as_bool(row.get("ambiguity"))
                    or not row.get("predicted_physical_object_id")),
                "prediction_ids_with_multiple_confirmed_ground_truth_objects":sorted(non_unique_prediction_ids)},
            "cross_view_association":association,
            "center_position_error":{"status":"not_evaluable",
                                     "reason":"the supplied sealed measurement schema contains no surveyed 3D object centers"},
            "yaw_error":{"status":"not_evaluable",
                         "reason":"the supplied sealed measurement schema contains no surveyed object orientations"},
            "missing_or_ambiguous_values_excluded":True,
            "metrics":"MAE/MAPE/RMSE on confirmed same-object, same-axis, complete, unambiguous measurements only"}
    (out_dir/"evaluation_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    # Flat, audit-friendly row table; GT evidence/source remains attached.
    fields=sorted({k for r in furniture["matched_axis_rows"] for k in r})
    with (out_dir/"furniture_dimensions_evaluated.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(furniture["matched_axis_rows"])
    return report


def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("--predictions",type=Path,required=True)
    ap.add_argument("--sealed-root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();report=evaluate(a.predictions,a.sealed_root,a.out)
    print(json.dumps({"ground_truth_rows":report["ground_truth_rows"],
                      "matched_dimensions":len(report["furniture_dimensions"]["matched_axis_rows"]),
                      "room_status":report["room_dimensions"]["status"]}))
    return 0

if __name__=="__main__":raise SystemExit(main())
