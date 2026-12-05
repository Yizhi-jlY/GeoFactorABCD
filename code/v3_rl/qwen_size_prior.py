"""Validate Qwen-elicited ordinary furniture size ranges as weak metric priors."""
from __future__ import annotations

import math
from typing import Any

FURNITURE_SIZE_PRIOR_CATEGORIES=frozenset({
    "bed","mattress","bedside_table","wardrobe","desk","table","dining_chair","chair",
    "sofa","stool","cabinet","bookcase","whiteboard","tv","monitor","printer","humidifier",
    "plant","lamp","fan","refrigerator","kitchen_cabinet","countertop","sink","stove","oven",
    "microwave","washing_machine","vanity"})


def _range(value:Any)->tuple[float,float]|None:
    if not isinstance(value,(list,tuple)) or len(value)!=2:return None
    try:lo,hi=float(value[0]),float(value[1])
    except (TypeError,ValueError):return None
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.03<=lo<=hi<=30.0):return None
    return lo,hi


def validate_and_convert_qwen_priors(response:dict[str,Any],minimum_confidence:float=0.35)->dict[str,Any]:
    rows=response.get("furniture_size_priors",[])
    if isinstance(rows,dict):rows=list(rows.values())
    if not isinstance(rows,list):rows=[]
    converted={};rejected=[]
    for index,row in enumerate(rows):
        if not isinstance(row,dict):
            rejected.append({"index":index,"reason":"prior is not a JSON object"});continue
        key=str(row.get("prior_key",row.get("subtype",""))).strip().lower().replace(" ","_")
        if not key:
            rejected.append({"index":index,"reason":"prior_key/subtype is missing"});continue
        try:confidence=float(row.get("confidence",row.get("qwen_confidence",0.0)))
        except (TypeError,ValueError):confidence=0.0
        if not math.isfinite(confidence) or not minimum_confidence<=confidence<=1.0:
            rejected.append({"prior_key":key,"reason":"confidence below threshold or invalid"});continue
        typical=row.get("typical_range_m",{});plausible=row.get("plausible_range_m",{})
        ranges={};valid=True
        for axis in "LWH":
            t=_range(typical.get(axis) if isinstance(typical,dict) else None)
            p=_range(plausible.get(axis) if isinstance(plausible,dict) else None)
            if t is None or p is None or p[0]>t[0] or p[1]<t[1]:
                valid=False;break
            ranges[axis]=(t,p)
        if not valid:
            rejected.append({"prior_key":key,"reason":"L/W/H ranges missing, invalid, or not nested"});continue
        if sum(ranges["W"][0])/2>sum(ranges["L"][0])/2:
            ranges["L"],ranges["W"]=ranges["W"],ranges["L"]
        params={}
        for axis,(typical_range,plausible_range) in ranges.items():
            mu=(math.log(typical_range[0])+math.log(typical_range[1]))/2
            sigma=max((math.log(plausible_range[1])-math.log(plausible_range[0]))/3.29,0.08)
            params[f"{axis}_log_mu"]=mu;params[f"{axis}_log_sigma"]=sigma
        converted[key]={"category":str(row.get("category","other")),"subtype":str(row.get("subtype",key)),
            "prior_key":key,**params,"qwen_confidence":confidence,"sample_count_physical_objects":1,
            "empirical_sample_count":None,"source":"Qwen3-VL general-knowledge size-range elicitation",
            "prior_status":"approximate_non_empirical_language_model_prior",
            "typical_range_m":{axis:list(pair[0]) for axis,pair in ranges.items()},
            "plausible_range_m":{axis:list(pair[1]) for axis,pair in ranges.items()},
            "uncertainty_conversion":"log-sigma from supplied plausible interval; approximate, not empirically calibrated",
            "rationale":str(row.get("rationale",""))[:500]}
    object_map=response.get("object_subtype_by_id",{})
    if not isinstance(object_map,dict):object_map={}
    normalized_map={}
    for oid,value in object_map.items():
        key=str(value).strip().lower().replace(" ","_")
        if key in converted:
            normalized_map[str(oid)]=key;continue
        matches=[prior_key for prior_key,row in converted.items()
            if str(row.get("subtype","")).strip().lower().replace(" ","_")==key
            or str(row.get("category","")).strip().lower().replace(" ","_")==key]
        if len(matches)==1:normalized_map[str(oid)]=matches[0]
    object_map=normalized_map
    return {"schema_version":"1.0","source":"Qwen3-VL pretrained general knowledge; not measured samples",
        "prior_semantics":"approximate_typical_and_plausible_ranges",
        "qwen_furniture_size_priors":converted,"object_subtype_by_id":object_map,
        "rejected_prior_rows":rejected,"ground_truth_used":False,"office_furniture_measurements_used":False}
