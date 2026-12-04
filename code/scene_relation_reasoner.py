"""Validate qualitative Qwen relation and visibility proposals.

Qwen does not set metric dimensions, world coordinates, or yaw values. Validated
relations are consumed by scene_physics_optimizer.py, which computes numeric
candidate changes from the frozen V2.5 geometry and physical constraints.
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
    valid_relations=[];errors=[]
    if response.get("correction_candidates"):
        errors.append("Qwen may propose qualitative relations only; numeric geometry is computed by the physics optimizer")
    for i,row in enumerate(response.get("relations",[])):
        subject=row.get("subject_object_id");other=row.get("object_id")
        conf=row.get("confidence");obs=row.get("evidence_observation_ids",[])
        if subject not in objects:errors.append(f"relations[{i}]: unknown subject object");continue
        if other not in objects and other!="room_floor":errors.append(f"relations[{i}]: unknown related object");continue
        if row.get("relation") not in ALLOWED_RELATIONS:errors.append(f"relations[{i}]: unsupported relation type");continue
        if not isinstance(conf,(int,float)) or not math.isfinite(float(conf)) or not 0<=float(conf)<=1:
            errors.append(f"relations[{i}]: confidence must be between 0 and 1");continue
        allowed_obs=set(objects[subject].get("source_observation_ids",[]))
        if other in objects:allowed_obs|=set(objects[other].get("source_observation_ids",[]))
        if not isinstance(obs,list) or not obs or not set(obs)<=allowed_obs:
            errors.append(f"relations[{i}]: evidence must cite observations of the referenced objects");continue
        valid_relations.append(copy.deepcopy(row))
    visibility=[]
    for i,row in enumerate(response.get("object_visibility",[])):
        oid=row.get("physical_object_id")
        if oid not in objects:errors.append(f"object_visibility[{i}]: unknown object");continue
        if row.get("state") not in {"full","partial","occluded","unknown"}:
            errors.append(f"object_visibility[{i}]: unsupported visibility state");continue
        if row.get("observation_id") not in set(objects[oid].get("source_observation_ids",[])):
            errors.append(f"object_visibility[{i}]: observation is not associated with the object");continue
        visibility.append(copy.deepcopy(row))
    missed=[]
    for i,row in enumerate(response.get("missed_instance_candidates",[])):
        box=row.get("bbox_px");category=row.get("category")
        if not isinstance(category,str) or not category:errors.append(f"missed_instance_candidates[{i}]: category missing");continue
        if not isinstance(box,list) or len(box)!=4 or not all(isinstance(x,(int,float)) and math.isfinite(float(x)) for x in box):
            errors.append(f"missed_instance_candidates[{i}]: invalid 2D box");continue
        if box[2]<=box[0] or box[3]<=box[1]:errors.append(f"missed_instance_candidates[{i}]: empty 2D box");continue
        known_views={obs.split("|inst:",1)[0] for obj in objects.values() for obs in obj.get("source_observation_ids",[])}
        if row.get("view_id") not in known_views:
            errors.append(f"missed_instance_candidates[{i}]: unknown source view");continue
        missed.append(copy.deepcopy(row))
    return {"valid":not errors,"errors":errors,"relations":valid_relations,
            "object_visibility":visibility,"missed_instance_candidates":missed,
            "note":"all Qwen outputs remain semantic candidates; physical geometry is computed separately"}


def main()->int:
    ap=argparse.ArgumentParser(description="Validate Qwen relations before physical geometry optimization")
    ap.add_argument("--request",type=Path,required=True)
    ap.add_argument("--response",type=Path,required=True)
    ap.add_argument("--base-freeze",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    freeze_path=args.out.with_suffix(args.out.suffix+".freeze.json")
    freeze_sha_path=args.out.with_suffix(args.out.suffix+".freeze.sha256")
    if any(p.exists() for p in (args.out,freeze_path,freeze_sha_path)):
        raise FileExistsError(f"refusing to overwrite validation bundle at {args.out}")
    request=json.loads(args.request.read_text(encoding="utf-8"));response=json.loads(args.response.read_text(encoding="utf-8"))
    base_freeze_sha=_sha256(args.base_freeze)
    if request.get("base_prediction_freeze_sha256")!=base_freeze_sha:
        raise RuntimeError("Qwen request does not match the supplied frozen V2.5 prediction")
    validation=validate_response(request,response)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(validation,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    manifest={"freeze_schema":"GeoFactor OfficeBlind V2.5 Qwen relation validation v1",
        "base_prediction_freeze_sha256":base_freeze_sha,
        "source_input_sha256":{"request":_sha256(args.request),"response":_sha256(args.response),
                                "base_freeze":base_freeze_sha},
        "source_code_sha256":_sha256(Path(__file__).resolve()),
        "ground_truth_used":False,"numeric_pose_or_dimension_values_from_qwen":False,
        "valid":validation["valid"],"relation_count":len(validation["relations"]),
        "files":[{"path":args.out.name,"sha256":_sha256(args.out),"bytes":args.out.stat().st_size}]}
    freeze_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze_sha_path.write_text(f"{_sha256(freeze_path)}  {freeze_path.name}\n",encoding="ascii")
    print(json.dumps({"status":"QWEN_RELATIONS_VALID" if validation["valid"] else "QWEN_RELATIONS_REJECTED",
        "valid_relation_count":len(validation["relations"]),"errors":validation["errors"],
        "freeze_sha256":_sha256(freeze_path)},ensure_ascii=False,indent=2))
    return 0 if validation["valid"] else 2


if __name__=="__main__":raise SystemExit(main())
