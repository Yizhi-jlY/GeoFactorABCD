"""Freeze a blind V3 prediction package for the independent post-freeze evaluator."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def _sha256(path:Path)->str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):digest.update(block)
    return digest.hexdigest()


def _verify_v3_freeze(metric_root:Path)->tuple[dict[str,Any],str]:
    freeze_path=metric_root/"V3_METRIC_PREDICTIONS_FROZEN.json"
    sidecar=metric_root/"V3_METRIC_PREDICTIONS_FROZEN.sha256"
    if not freeze_path.is_file() or not sidecar.is_file():
        raise RuntimeError("V3 metric candidate is not frozen")
    digest=_sha256(freeze_path)
    expected=sidecar.read_text(encoding="ascii").split()[0]
    if digest!=expected:raise RuntimeError("V3 metric freeze SHA-256 does not match its sidecar")
    freeze=json.loads(freeze_path.read_text(encoding="utf-8"))
    for row in freeze.get("files",[]):
        relative=Path(row["path"])
        path=metric_root/relative if not relative.is_absolute() else relative
        if not path.is_file() or path.stat().st_size!=row.get("bytes") or _sha256(path)!=row.get("sha256"):
            raise RuntimeError(f"V3 metric frozen output changed: {row.get('path')}")
    return freeze,digest


def prepare_v3_evaluator_input(metric_root:Path,base_run:Path,out:Path)->dict[str,Any]:
    metric_root=metric_root.resolve();base_run=base_run.resolve();out=out.resolve()
    if out.exists():raise FileExistsError(f"refusing to overwrite V3 evaluator package: {out}")
    metric_freeze,metric_freeze_sha=_verify_v3_freeze(metric_root)
    base_freeze_path=base_run/"FINAL_PREDICTIONS_FROZEN.json"
    base_sidecar=base_run/"FINAL_PREDICTIONS_FROZEN.sha256"
    if not base_freeze_path.is_file() or not base_sidecar.is_file():
        raise RuntimeError("V2.5 base prediction must be frozen before evaluation packaging")
    base_freeze_sha=_sha256(base_freeze_path)
    if base_freeze_sha!=base_sidecar.read_text(encoding="ascii").split()[0]:
        raise RuntimeError("V2.5 base freeze SHA-256 does not match its sidecar")
    candidate=metric_root/"predictions_metric.json"
    prediction=json.loads(candidate.read_text(encoding="utf-8"))
    if prediction.get("ground_truth_used") is not False:
        raise RuntimeError("V3 prediction does not assert ground_truth_used=false")
    objects=prediction.get("objects",[])
    ids=[str(x.get("physical_object_id","")) for x in objects]
    if not objects or any(not x for x in ids) or len(ids)!=len(set(ids)):
        raise RuntimeError("V3 prediction must contain unique physical object IDs")
    out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(candidate,out/"predictions_metric.json")
    shutil.copy2(metric_root/"object_metric_dimensions.json",out/"object_metric_dimensions.json")
    shutil.copy2(metric_root/"object_axis_segments_metric.json",out/"object_axis_segments_metric.json")
    association=metric_root.parent/"object_recall_candidate"/"instance_associations.json"
    association_source=(association if association.is_file() else base_run/"instance_associations.json")
    shutil.copy2(association_source,out/"instance_associations.json")
    # The room dimensions calibrate the candidate, so the evaluator package
    # deliberately carries no metric room extent as an independent target.
    room={"units":"relative VGGT units","room_extent_horizontal_vertical":{},
        "room_anchor_inputs_used_for_calibration":True,
        "room_anchor_accuracy_evaluation":"excluded to avoid evaluating calibration inputs against themselves",
        "ground_truth_used":False}
    (out/"room_reconstruction.json").write_text(json.dumps(room,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    fields=["physical_object_id","room_id","room_type","category","name","L","W","H",
        "L_confidence","W_confidence","H_confidence","scale_source","scale_confidence","scale_status",
        "observed_extent_L","observed_extent_W","observed_extent_H","center_x","center_y","center_z",
        "yaw_rad","observation_ids"]
    with (out/"furniture_dimensions.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for obj in objects:
            dims=obj.get("estimated_dimensions_m") or {};axis=obj.get("dimensions") or {}
            extent=obj.get("observed_extent") or {};center=obj.get("center") or [None,None,None]
            writer.writerow({"physical_object_id":obj.get("physical_object_id"),"room_id":obj.get("room_id"),
                "room_type":obj.get("room_type"),"category":obj.get("category"),"name":obj.get("name"),
                "L":dims.get("L"),"W":dims.get("W"),"H":dims.get("H"),
                "L_confidence":(axis.get("L") or {}).get("confidence"),
                "W_confidence":(axis.get("W") or {}).get("confidence"),
                "H_confidence":(axis.get("H") or {}).get("confidence"),
                "scale_source":obj.get("scale_source",prediction.get("scale_source")),
                "scale_confidence":obj.get("scale_confidence",prediction.get("scale_confidence")),
                "scale_status":obj.get("scale_status",prediction.get("scale_status")),
                "observed_extent_L":extent.get("L"),"observed_extent_W":extent.get("W"),
                "observed_extent_H":extent.get("H"),
                "center_x":center[0] if len(center)>0 else None,
                "center_y":center[1] if len(center)>1 else None,
                "center_z":center[2] if len(center)>2 else None,"yaw_rad":obj.get("yaw_rad"),
                "observation_ids":json.dumps(obj.get("observation_ids",[]),ensure_ascii=False)})
    source_files=[out/name for name in ("predictions_metric.json","object_metric_dimensions.json",
        "object_axis_segments_metric.json","instance_associations.json","room_reconstruction.json",
        "furniture_dimensions.csv")]
    provenance={"schema_version":"1.0","candidate_kind":"GeoFactor OfficeBlind V3 metric prediction",
        "v3_metric_freeze_path":str(metric_root/"V3_METRIC_PREDICTIONS_FROZEN.json"),
        "v3_metric_freeze_sha256":metric_freeze_sha,
        "v2_5_base_prediction_freeze_sha256":base_freeze_sha,
        "room_metric_extent_excluded_as_calibration_input":True,
        "ground_truth_used_for_inference":False,"sealed_evaluator_read_before_freeze":False,
        "unique_predicted_object_count":len(objects)}
    provenance_path=out/"v3_evaluation_provenance.json"
    provenance_path.write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    source_files.append(provenance_path)
    frozen={"freeze_schema":"GeoFactor OfficeBlind V3 independent evaluator input v1",
        "prediction_files":[{"relative_path":path.name,"bytes":path.stat().st_size,"sha256":_sha256(path)}
            for path in source_files],
        "v3_metric_freeze_sha256":metric_freeze_sha,"v2_5_base_prediction_freeze_sha256":base_freeze_sha,
        "ground_truth_used_for_inference":False,"room_metric_extent_is_independent_target":False}
    freeze_path=out/"FINAL_PREDICTIONS_FROZEN.json"
    freeze_path.write_text(json.dumps(frozen,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    digest=_sha256(freeze_path)
    (out/"FINAL_PREDICTIONS_FROZEN.sha256").write_text(
        f"{digest}  {freeze_path.name}\n",encoding="ascii")
    return {"status":"V3_EVALUATOR_INPUT_FROZEN","output":str(out),"freeze_sha256":digest,
        "v3_metric_freeze_sha256":metric_freeze_sha,"base_v2_5_freeze_sha256":base_freeze_sha,
        "object_count":len(objects),"room_anchor_used_for_calibration":True,
        "room_extent_as_independent_evaluator_target":False,"sealed_evaluator_opened":False}


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric-root",type=Path,required=True)
    parser.add_argument("--base-run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(prepare_v3_evaluator_input(args.metric_root,args.base_run,args.out),
        ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
