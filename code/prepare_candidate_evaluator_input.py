"""Package a frozen V2.5 candidate for the independent evaluator.

This helper reads prediction-side files only. It never opens the sealed
evaluator directory; the caller runs evaluator.py only after the new freeze.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

from freeze_predictions_v2_5 import freeze


def _sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def prepare(candidate_prediction:Path,candidate_freeze:Path,base_run:Path,out:Path)->dict:
    if out.exists():raise FileExistsError(f"refusing to overwrite evaluator-input freeze: {out}")
    base_run=base_run.resolve();candidate_prediction=candidate_prediction.resolve();candidate_freeze=candidate_freeze.resolve()
    base_manifest=json.loads((base_run/"FINAL_PREDICTIONS_FROZEN.json").read_text(encoding="utf-8"))
    base_hash=_sha256(base_run/"FINAL_PREDICTIONS_FROZEN.json")
    expected=(base_run/"FINAL_PREDICTIONS_FROZEN.sha256").read_text(encoding="ascii").split()[0]
    if base_hash!=expected:raise RuntimeError("base V2.5 freeze checksum mismatch")
    candidate_manifest=json.loads(candidate_freeze.read_text(encoding="utf-8"))
    if candidate_manifest.get("base_prediction_freeze_sha256")!=base_hash:
        raise RuntimeError("candidate freeze does not belong to this V2.5 base")
    cand_files={Path(x.get("path","")).name:x.get("sha256") for x in candidate_manifest.get("files",[])}
    if cand_files.get(candidate_prediction.name)!=_sha256(candidate_prediction):
        raise RuntimeError("candidate prediction checksum does not match its separate freeze")
    prediction=json.loads(candidate_prediction.read_text(encoding="utf-8"))
    if prediction.get("ground_truth_used") is not False:
        raise RuntimeError("candidate prediction does not assert ground_truth_used=false")
    objects=prediction.get("objects",[])
    ids=[o.get("physical_object_id") for o in objects]
    if len(ids)!=len(set(ids)):raise RuntimeError("candidate contains duplicate physical object IDs")
    out.mkdir(parents=True,exist_ok=False)
    for name in ("predictions_v2_5.json","predictions_metric.json","object_metric_dimensions.json"):
        (out/name).write_text(json.dumps(prediction,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    axes=[]
    for obj in objects:axes.extend(obj.get("axis_segments",[]))
    (out/"object_axis_segments_metric.json").write_text(json.dumps({"objects":axes,"ground_truth_used":False},
        ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    fields=["physical_object_id","room_id","room_type","category","name","L","W","H",
        "L_confidence","W_confidence","H_confidence","scale_source","scale_confidence",
        "scale_status","observed_extent_L","observed_extent_W","observed_extent_H",
        "center_x","center_y","center_z","yaw_rad","observation_ids"]
    with (out/"furniture_dimensions.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for obj in objects:
            m=obj.get("estimated_dimensions_m") or {};ext=obj.get("observed_extent") or {}
            center=obj.get("center") or [None,None,None];dims=obj.get("dimensions") or {}
            writer.writerow({"physical_object_id":obj.get("physical_object_id"),"room_id":obj.get("room_id"),
                "room_type":obj.get("room_type"),"category":obj.get("category"),"name":obj.get("name"),
                "L":m.get("L"),"W":m.get("W"),"H":m.get("H"),
                "L_confidence":(dims.get("L") or {}).get("confidence"),
                "W_confidence":(dims.get("W") or {}).get("confidence"),
                "H_confidence":(dims.get("H") or {}).get("confidence"),
                "scale_source":obj.get("scale_source"),"scale_confidence":obj.get("scale_confidence"),
                "scale_status":obj.get("scale_status"),"observed_extent_L":ext.get("L"),
                "observed_extent_W":ext.get("W"),"observed_extent_H":ext.get("H"),
                "center_x":center[0],"center_y":center[1],"center_z":center[2],"yaw_rad":obj.get("yaw_rad"),
                "observation_ids":json.dumps(obj.get("observation_ids",[]),ensure_ascii=False)})
    for name in ("room_reconstruction.json","instance_associations.json","scale_route.json"):
        shutil.copy2(base_run/name,out/name)
    metadata={"candidate_freeze_path":str(candidate_freeze),"candidate_freeze_sha256":_sha256(candidate_freeze),
        "base_prediction_freeze_sha256":base_hash,"candidate_prediction_sha256":_sha256(candidate_prediction),
        "candidate_object_count":len(objects),"ground_truth_used_for_inference":False,
        "sealed_evaluator_opened":False,"evaluator_must_run_only_after_this_freeze":True}
    (out/"candidate_evaluation_provenance.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    frozen=freeze(out)
    return {"status":"CANDIDATE_EVALUATOR_INPUT_FROZEN","candidate_freeze_sha256":_sha256(out/"FINAL_PREDICTIONS_FROZEN.json"),
            "source_candidate_freeze_sha256":_sha256(candidate_freeze),"object_count":frozen["unique_physical_object_count"],
            "output":str(out)}


def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("--candidate-prediction",type=Path,required=True)
    ap.add_argument("--candidate-freeze",type=Path,required=True)
    ap.add_argument("--base-run",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    print(json.dumps(prepare(args.candidate_prediction,args.candidate_freeze,args.base_run,args.out),
        ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
