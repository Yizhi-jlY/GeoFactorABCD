"""Build a Qwen scale-evidence request from frozen relative cuboids and priors."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

CODE_ROOT=Path(__file__).resolve().parents[1]
import sys
if str(CODE_ROOT) not in sys.path:sys.path.insert(0,str(CODE_ROOT))
from metric_scale.v21_cuboid_meter import _relative_edge


def _sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def _read(path:Path)->dict[str,Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_request(predictions:dict[str,Any],priors:dict[str,Any]|None,
                  room_config:dict[str,Any]|None,floorplan_image:Path|None)->dict[str,Any]:
    if priors is not None:
        if priors.get("split") not in {None,"train"}:
            raise ValueError("V3 scale request accepts public training-split priors only")
        forbidden_flags=("office_measurements_used","ground_truth_used","sealed_evaluator_loaded",
            "office_furniture_measurements_loaded","furniture_measurement_photos_loaded")
        if any(priors.get(key) is True for key in forbidden_flags):
            raise ValueError("office/sealed measurements are forbidden in furniture priors")
        prior_source=json.dumps(priors,ensure_ascii=False).lower()
        if any(token in prior_source for token in ("sealed_ground_truth/","sealed_evaluator/","软尺测量表","家具真实测量")):
            raise ValueError("sealed/office measurement marker found in furniture priors")
    prior_map=(priors or {}).get("priors",priors or {})
    usable_prior_map={}
    for category,value in prior_map.items():
        if not isinstance(value,dict):continue
        try:count=int(value.get("sample_count",value.get("sample_count_physical_objects",0)) or 0)
        except (TypeError,ValueError):continue
        if count>=2:usable_prior_map[str(category)]=value
    objects=[];seen=set()
    for obj in predictions.get("objects",[]):
        oid=str(obj.get("physical_object_id",obj.get("id","")))
        if not oid or oid in seen:continue
        seen.add(oid)
        extents={axis:_relative_edge(obj,axis)[0] for axis in "LWH"}
        if all(value is None for value in extents.values()):continue
        visible_fraction=obj.get("qwen_full_visibility_fraction")
        truncated=obj.get("truncated_observation_fraction")
        try:
            if visible_fraction is not None and float(visible_fraction)>=0.75:state="full"
            elif (visible_fraction is not None and float(visible_fraction)>0) or (truncated is not None and float(truncated)<0.75):state="partial"
            else:state="unknown"
        except (TypeError,ValueError):state="unknown"
        category=str(obj.get("category","other"))
        objects.append({"physical_object_id":oid,"category":category,
            "visibility_state":state,"relative_dimensions_vggt_units":extents,
            "prior_distribution":prior_map.get(category),
            "observed_views":obj.get("observed_views"),
            "source_surface_completeness":obj.get("surface_completeness")})

    anchors=[];axes={"long_axis":"x","short_axis":"y"}
    if room_config:
        config_dims=room_config.get("room_anchors",{}).get("dimensions",{})
        for key,axis in (("room_length","long_axis"),("room_width","short_axis")):
            row=config_dims.get(key,{})
            try:value=float(row.get("value_m"))
            except (TypeError,ValueError):continue
            if value<=0:continue
            anchors.append({"anchor_id":key,"dimension_value_m":value,"unit":"m",
                "room_axis":axis,"source":"user_config","confidence":1.0,
                "measurement_uncertainty_m":row.get("measurement_uncertainty_m")})

    return {"schema_version":"1.2","room_anchor_candidates":anchors,
        "room_geometry_axes":axes,"objects":objects,
        "public_prior_categories":usable_prior_map,
        "floorplan_image_path":str(floorplan_image.resolve()) if floorplan_image else None,
        "minimum_anchor_confidence":0.75,
        "data_provenance":{"furniture_priors_split":(priors or {}).get("split","train"),
            "office_furniture_measurements_loaded":False,"sealed_evaluator_loaded":False},
        "constraints":{"one_physical_object_id_counts_once":True,
            "partial_visibility_lower_weight":True,"horizontal_LW_exchangeable_height_fixed":True,
            "qwen_must_not_output_numeric_vggt_scale":True}}


def main()->int:
    ap=argparse.ArgumentParser(description="Build Qwen scale-evidence input from relative cuboids/public priors")
    ap.add_argument("--predictions",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--furniture-priors",type=Path,default=None)
    ap.add_argument("--room-anchor-config",type=Path,default=None)
    ap.add_argument("--floorplan-image",type=Path,default=None)
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(f"refusing to overwrite scale evidence request: {args.out}")
    predictions=_read(args.predictions)
    priors=_read(args.furniture_priors) if args.furniture_priors else None
    config=None
    if args.room_anchor_config:
        import yaml
        config=yaml.safe_load(args.room_anchor_config.read_text(encoding="utf-8")) or {}
    if args.floorplan_image and not args.floorplan_image.is_file():raise FileNotFoundError(args.floorplan_image)
    result=build_request(predictions,priors,config,args.floorplan_image)
    result["input_sha256"]={"predictions":_sha256(args.predictions),
        "furniture_priors":_sha256(args.furniture_priors) if args.furniture_priors else None,
        "room_anchor_config":_sha256(args.room_anchor_config) if args.room_anchor_config else None,
        "floorplan_image":_sha256(args.floorplan_image) if args.floorplan_image else None}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"request":str(args.out),"object_count":len(result["objects"]),
        "room_anchor_candidate_count":len(result["room_anchor_candidates"]),
        "floorplan_image_attached":bool(args.floorplan_image),"ground_truth_used":False},ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
