"""Validate optional Qwen scene-reasoning output and make guarded candidates.

The LLM can propose relations and small pose corrections, but it cannot edit a
frozen V2.5 prediction. This module validates object/evidence references and
writes a separate candidate copy in VGGT coordinates.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any


ALLOWED_RELATIONS={"occluded_by","supported_by","rests_on","adjacent_to",
                   "parallel_to","perpendicular_to","in_front_of","behind",
                   "above","below","inside","contains","touching"}


def _sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def validate_response(request:dict[str,Any],response:dict[str,Any])->dict[str,Any]:
    objects={x.get("physical_object_id"):x for x in request.get("objects",[])}
    relation_ids={x.get("relation_id") for x in request.get("observed_relations",[]) if x.get("relation_id")}
    valid_relations=[];errors=[]
    for i,row in enumerate(response.get("relations",[])):
        subject=row.get("subject_object_id");other=row.get("object_id")
        conf=row.get("confidence")
        obs=row.get("evidence_observation_ids",[])
        if subject not in objects:errors.append(f"relations[{i}]: unknown subject object");continue
        if other not in objects and other!="room_floor":errors.append(f"relations[{i}]: unknown related object");continue
        if row.get("relation") not in ALLOWED_RELATIONS:errors.append(f"relations[{i}]: unsupported relation type");continue
        if not isinstance(conf,(int,float)) or not math.isfinite(float(conf)) or not 0<=float(conf)<=1:
            errors.append(f"relations[{i}]: confidence must be between 0 and 1");continue
        allowed_obs=set(objects[subject].get("source_observation_ids",[]))
        if other in objects:allowed_obs|=set(objects[other].get("source_observation_ids",[]))
        if not isinstance(obs,list) or not obs or not set(obs)<=allowed_obs:
            errors.append(f"relations[{i}]: evidence must cite existing observations of the referenced objects");continue
        valid_relations.append(copy.deepcopy(row))
    valid_corrections=[]
    for i,row in enumerate(response.get("correction_candidates",[])):
        oid=row.get("physical_object_id");conf=row.get("confidence")
        if oid not in objects:errors.append(f"correction_candidates[{i}]: unknown object");continue
        delta=row.get("delta_center_vggt_units");yaw=row.get("delta_yaw_rad")
        if not isinstance(delta,list) or len(delta)!=3 or not all(isinstance(v,(int,float)) and math.isfinite(float(v)) for v in delta):
            errors.append(f"correction_candidates[{i}]: position delta must contain three finite VGGT-unit values");continue
        if not isinstance(yaw,(int,float)) or not math.isfinite(float(yaw)):
            errors.append(f"correction_candidates[{i}]: yaw delta must be finite radians");continue
        if not isinstance(conf,(int,float)) or not math.isfinite(float(conf)) or not 0<=float(conf)<=1:
            errors.append(f"correction_candidates[{i}]: confidence must be between 0 and 1");continue
        obs=row.get("evidence_observation_ids",[])
        if not isinstance(obs,list) or not obs or not set(obs)<=set(objects[oid].get("source_observation_ids",[])):
            errors.append(f"correction_candidates[{i}]: evidence must cite existing observations of the corrected object");continue
        cited=row.get("constraint_ids",[])
        if not isinstance(cited,list) or not cited or not set(cited)<=relation_ids:
            errors.append(f"correction_candidates[{i}]: must cite existing scene relation IDs");continue
        valid_corrections.append(copy.deepcopy(row))
    return {"valid":not errors,"errors":errors,"relations":valid_relations,
            "correction_candidates":valid_corrections,
            "note":"validated proposals remain candidates and do not alter base predictions"}


def _clamp_vector(values:list[float],limit:float)->list[float]:
    norm=math.sqrt(sum(float(x)**2 for x in values))
    if limit<=0 or norm<=limit:return [float(x) for x in values]
    return [float(x)*limit/norm for x in values]


def make_candidate(request:dict[str,Any],base_prediction:dict[str,Any],
                   validated:dict[str,Any],max_translation_vggt_units:float,
                   max_yaw_deg:float)->dict[str,Any]:
    if not validated.get("valid"):
        raise ValueError("reasoner response failed validation: "+"; ".join(validated.get("errors",[])))
    if max_translation_vggt_units<=0 or max_yaw_deg<=0:
        raise ValueError("correction limits must be positive and explicitly configured")
    result=copy.deepcopy(base_prediction)
    object_map={x.get("physical_object_id"):x for x in result.get("objects",[])}
    proposals_by_id={}
    for proposal in validated.get("correction_candidates",[]):
        proposals_by_id.setdefault(proposal["physical_object_id"],[]).append(proposal)
    summaries=[]
    for oid,proposals in proposals_by_id.items():
        obj=object_map.get(oid)
        if not obj:continue
        # Combine multiple proposals with confidence-weighted component medians.
        weights=[max(float(p.get("confidence",0.0)),1e-6) for p in proposals]
        deltas=[]
        for axis in range(3):
            values=sorted((float(p["delta_center_vggt_units"][axis]),w) for p,w in zip(proposals,weights))
            midpoint=sum(w for _,w in values)/2;acc=0.0;chosen=values[-1][0]
            for value,w in values:
                acc+=w
                if acc>=midpoint:chosen=value;break
            deltas.append(chosen)
        delta=_clamp_vector(deltas,max_translation_vggt_units)
        # Circular confidence-weighted mean for yaw, then apply the configured cap.
        sin_sum=sum(w*math.sin(float(p["delta_yaw_rad"])) for p,w in zip(proposals,weights))
        cos_sum=sum(w*math.cos(float(p["delta_yaw_rad"])) for p,w in zip(proposals,weights))
        yaw_delta=math.atan2(sin_sum,cos_sum)
        max_yaw=math.radians(max_yaw_deg)
        yaw_delta=max(-max_yaw,min(max_yaw,yaw_delta))
        center=obj.get("center")
        if not isinstance(center,list) or len(center)!=3:continue
        base_center=[float(x) for x in center]
        base_yaw=float(obj.get("yaw_rad",obj.get("yaw",0.0)) or 0.0)
        obj["scene_relation_pose_candidate"]={"base_center_vggt_units":base_center,
            "candidate_center_vggt_units":[base_center[k]+delta[k] for k in range(3)],
            "applied_delta_center_vggt_units":delta,"base_yaw_rad":base_yaw,
            "candidate_yaw_rad":base_yaw+yaw_delta,"applied_delta_yaw_rad":yaw_delta,
            "evidence_observation_ids":sorted({x for p in proposals for x in p["evidence_observation_ids"]}),
            "constraint_ids":sorted({x for p in proposals for x in p["constraint_ids"]}),
            "proposal_count":len(proposals),"status":"bounded_unpromoted_candidate"}
        summaries.append({"physical_object_id":oid,"translation_delta_norm_vggt_units":math.sqrt(sum(x*x for x in delta)),
                          "yaw_delta_deg":math.degrees(yaw_delta),"proposal_count":len(proposals)})
    result["scene_relation_reasoner_status"]="bounded candidate; not promoted to V2.5 base"
    result["scene_relation_pose_candidate_summary"]=summaries
    return result


def main()->int:
    ap=argparse.ArgumentParser(description="Validate Qwen relation proposals and emit a bounded, separate pose candidate")
    ap.add_argument("--request",type=Path,required=True)
    ap.add_argument("--response",type=Path,required=True)
    ap.add_argument("--base-prediction",type=Path,required=True)
    ap.add_argument("--base-freeze",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--max-translation-vggt-units",type=float,required=True)
    ap.add_argument("--max-yaw-deg",type=float,required=True)
    args=ap.parse_args()
    validation_path=args.out.with_suffix(args.out.suffix+".validation.json")
    freeze_path=args.out.with_suffix(args.out.suffix+".freeze.json")
    freeze_sha_path=args.out.with_suffix(args.out.suffix+".freeze.sha256")
    for path in (args.out,validation_path,freeze_path,freeze_sha_path):
        if path.exists():raise FileExistsError(f"refusing to overwrite {path}")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    request=json.loads(args.request.read_text(encoding="utf-8"));response=json.loads(args.response.read_text(encoding="utf-8"))
    base=json.loads(args.base_prediction.read_text(encoding="utf-8"))
    base_freeze_sha=_sha256(args.base_freeze)
    if request.get("base_prediction_freeze_sha256")!=base_freeze_sha:
        raise RuntimeError("Qwen request does not match the supplied frozen base prediction")
    freeze_doc=json.loads(args.base_freeze.read_text(encoding="utf-8"))
    frozen_predictions={Path(x.get("relative_path",x.get("path",""))).name:x.get("sha256")
                        for x in freeze_doc.get("prediction_files",freeze_doc.get("files",[]))}
    if frozen_predictions.get(args.base_prediction.name)!=_sha256(args.base_prediction):
        raise RuntimeError("base prediction checksum does not match its freeze manifest")
    validation=validate_response(request,response)
    if not validation["valid"]:
        validation_path.write_text(json.dumps(validation,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        raise SystemExit("Qwen response rejected; see validation report")
    candidate=make_candidate(request,base,validation,args.max_translation_vggt_units,args.max_yaw_deg)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(candidate,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    validation_path.write_text(json.dumps(validation,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    manifest={"freeze_schema":"GeoFactor OfficeBlind V2.5 scene-reasoner pose candidate v1",
        "base_prediction_freeze_sha256":base_freeze_sha,
        "source_input_sha256":{"reasoner_request":_sha256(args.request),"reasoner_response":_sha256(args.response),
                                "base_prediction":_sha256(args.base_prediction),"base_freeze":base_freeze_sha},
        "source_code_sha256":_sha256(Path(__file__).resolve()),
        "limits":{"max_translation_vggt_units":args.max_translation_vggt_units,"max_yaw_deg":args.max_yaw_deg},
        "ground_truth_used":False,"candidate_promoted_to_base":False,
        "files":[{"path":path.name,"sha256":_sha256(path),"bytes":path.stat().st_size}
                 for path in (args.out,validation_path)]}
    freeze_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze_sha_path.write_text(f"{_sha256(freeze_path)}  {freeze_path.name}\n",encoding="ascii")
    print(json.dumps({"status":"BOUNDED_UNPROMOTED_CANDIDATE","output":str(args.out),
                      "freeze":str(freeze_path),"freeze_sha256":_sha256(freeze_path),
                      "adjusted_object_count":len(candidate.get("scene_relation_pose_candidate_summary",[]))},ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
