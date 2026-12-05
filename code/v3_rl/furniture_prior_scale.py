"""Robust, approximate VGGT-to-metre scale from public furniture-size priors.

The module consumes relative 3D extents and Qwen-reviewed visibility/category
metadata. Qwen never supplies numeric dimensions. Each physical object is used
once, L/W are exchangeable, H is vertical, and uncertainty is bootstrap-resampled
at the physical-object level.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar


def _dims(value:Any)->dict[str,float]|None:
    if isinstance(value,dict):
        keys=("L","W","H")
        if all(value.get(k) is not None for k in keys):return {k:float(value[k]) for k in keys}
    if isinstance(value,(list,tuple)) and len(value)>=3:
        return {k:float(value[i]) for i,k in enumerate(("L","W","H"))}
    return None


def _visibility_weight(row:dict)->float:
    state=str(row.get("visibility_state",row.get("visible","unknown"))).lower()
    return {"full":1.0,"visible":1.0,"partial":0.35,"occluded":0.0,"unknown":0.0}.get(state,0.0)


def _evidence_weight(row:dict,prior:dict|None=None)->float:
    raw=row.get("prior_weight",(prior or {}).get("qwen_confidence",1.0))
    try:prior_weight=max(0.05,min(1.0,float(raw)))
    except (TypeError,ValueError):prior_weight=0.25
    return _visibility_weight(row)*prior_weight


def _huber(x:float,delta:float=1.5)->float:
    a=abs(float(x))
    return 0.5*a*a if a<=delta else delta*(a-0.5*delta)


def _prior(category:str,priors:dict)->dict|None:
    p=priors.get(category)
    if not p:return None
    required=("L_log_mu","W_log_mu","H_log_mu","L_log_sigma","W_log_sigma","H_log_sigma")
    if not all(p.get(k) is not None for k in required):return None
    if int(p.get("sample_count_physical_objects",p.get("sample_count",0)))<1:return None
    return p


def _object_cost(log_scale:float,row:dict,prior:dict)->tuple[float,str]:
    ext=_dims(row.get("observed_extent_vggt_units",row.get("relative_dimensions_vggt_units")))
    if not ext or any(not math.isfinite(x) or x<=0 for x in ext.values()):return math.inf,"none"
    measurement_sigma=row.get("sigma_log") or {"L":0.12,"W":0.12,"H":0.12}
    def cost(swap:bool)->float:
        observed={"L":ext["W"] if swap else ext["L"],"W":ext["L"] if swap else ext["W"],"H":ext["H"]}
        total=0.0;weight_sum=0.0
        for axis in ("L","W","H"):
            sig_p=float(prior[f"{axis}_log_sigma"]);sig_m=float(measurement_sigma.get(axis,.12)) if isinstance(measurement_sigma,dict) else float(measurement_sigma)
            sigma=max(math.sqrt(sig_p*sig_p+sig_m*sig_m),.05)
            residual=(log_scale+math.log(observed[axis])-float(prior[f"{axis}_log_mu"]))/sigma
            axis_weight=float((row.get("axis_weights") or {}).get(axis,1.0))
            total+=axis_weight*_huber(residual);weight_sum+=axis_weight
        return total/max(weight_sum,1e-9)
    direct=cost(False);swapped=cost(True)
    return (direct,"direct") if direct<=swapped else (swapped,"LW_swapped")


def _fit_scale(rows:list[dict],priors:dict)->tuple[float|None,dict[str,str],float|None]:
    valid=[]
    for row in rows:
        if _visibility_weight(row)<=0:continue
        p=_prior(str(row.get("category","other")),priors)
        if p is not None and _dims(row.get("observed_extent_vggt_units",row.get("relative_dimensions_vggt_units"))):
            valid.append((row,p))
    if not valid:return None,{},None
    def objective(log_s:float)->float:
        return sum(_evidence_weight(r,p)*_object_cost(log_s,r,p)[0] for r,p in valid)/max(sum(_evidence_weight(r,p) for r,p in valid),1e-9)
    opt=minimize_scalar(objective,bounds=(-5.0,5.0),method="bounded",options={"xatol":1e-7})
    if not opt.success or not math.isfinite(float(opt.x)):return None,{},None
    swap={str(r["physical_object_id"]):_object_cost(float(opt.x),r,p)[1] for r,p in valid}
    return math.exp(float(opt.x)),swap,float(opt.fun)


def estimate_scale(objects:list[dict],priors:dict,bootstrap_samples:int=1000,seed:int=42,
                   min_objects:int=3,min_categories:int=2,max_relative_ci_width:float=.60)->dict:
    # Enforce the evidence grain: a repeated physical ID contributes once.
    unique={}
    duplicate_ids=[]
    for row in objects:
        oid=str(row.get("physical_object_id",row.get("id","")))
        if not oid:continue
        if oid in unique:
            duplicate_ids.append(oid)
            continue
        item=dict(row);item["physical_object_id"]=oid;unique[oid]=item
    rows=list(unique.values())
    scale,swaps,obj_cost=_fit_scale(rows,priors)
    if scale is None:
        return {"status":"relative_only_not_identifiable","estimated_m_per_vggt_unit":None,
            "scale_ci95":None,"object_count":len(rows),"used_object_ids":[],"category_contributions":[],
            "reason":"no visible physical objects have a matching public size prior","ground_truth_used":False}
    rng=np.random.default_rng(seed);samples=[]
    if len(rows)>=2:
        for _ in range(int(bootstrap_samples)):
            ix=rng.integers(0,len(rows),len(rows));boot=[rows[int(i)] for i in ix]
            s,_,_=_fit_scale(boot,priors)
            if s is not None and math.isfinite(s):samples.append(s)
    ci=[float(x) for x in np.percentile(samples,[2.5,97.5])] if len(samples)>=20 else None
    used=[r for r in rows if _evidence_weight(r,_prior(str(r.get("category","other")),priors))>0
          and _prior(str(r.get("category","other")),priors)]
    categories=sorted({str(r.get("category","other")) for r in used})
    rel_width=(ci[1]-ci[0])/max(scale,1e-9) if ci else None
    confident=len(used)>=min_objects and len(categories)>=min_categories and rel_width is not None and rel_width<=max_relative_ci_width
    contributions=[]
    for category in categories:
        group=[r for r in used if str(r.get("category","other"))==category];p=_prior(category,priors)
        cost=sum(_evidence_weight(r,p)*_object_cost(math.log(scale),r,p)[0] for r in group)
        contributions.append({"category":category,"object_count":len(group),"weighted_object_cost":float(cost),
            "scale_contribution_fraction":float(cost/max(obj_cost*len(used),1e-9)),
            "supporting_object_ids":[r["physical_object_id"] for r in group],
            "prior_sample_count":p.get("empirical_sample_count",p.get("sample_count_physical_objects",p.get("sample_count",0))),
            "prior_source":p.get("source"),"prior_confidence":p.get("qwen_confidence")})
    estimated_dimensions={}
    for r in used:
        ext=_dims(r.get("observed_extent_vggt_units",r.get("relative_dimensions_vggt_units")))
        swap=swaps.get(r["physical_object_id"])
        if swap=="LW_swapped":ext["L"],ext["W"]=ext["W"],ext["L"]
        estimated_dimensions[r["physical_object_id"]]={k:float(v*scale) for k,v in ext.items()}
    sources={str(_prior(str(r.get("category","other")),priors).get("source","")) for r in used}
    qwen_knowledge_prior=bool(sources) and all("Qwen3-VL general-knowledge" in source for source in sources)
    return {"status":"qwen_knowledge_prior_estimate" if qwen_knowledge_prior else
            "prior_supported_estimate" if confident else "approximate_prior_estimate_low_confidence",
        "estimated_m_per_vggt_unit":float(scale),"scale_ci95":ci,"bootstrap_samples_used":len(samples),
        "object_count":len(rows),"used_object_count":len(used),"category_count":len(categories),
        "used_object_ids":[r["physical_object_id"] for r in used],"horizontal_axis_assignment":swaps,
        "category_contributions":contributions,"estimated_dimensions_m":estimated_dimensions,
        "identifiability":"prior_supported_not_uniquely_anchor_identified",
        "scale_source":"qwen_knowledge_size_ranges" if qwen_knowledge_prior else "public_furniture_size_priors",
        "duplicate_physical_ids_ignored":sorted(set(duplicate_ids)),
        "prior_basis":"Qwen general-knowledge elicitation; interval uncertainty is approximate, not empirical" if qwen_knowledge_prior else "public training-set furniture priors",
        "uncertainty_calibration":"object bootstrap conditional on the supplied priors; not calibrated coverage",
        "objective":"robust_Huber_log_scale_with_category_log_priors_and_LW_swap",
        "ground_truth_used":False}


def main()->int:
    ap=argparse.ArgumentParser(description="Estimate approximate VGGT-to-metre scale from public train furniture priors")
    ap.add_argument("--objects",type=Path,required=True)
    ap.add_argument("--priors",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--bootstrap",type=int,default=1000)
    ap.add_argument("--seed",type=int,default=42)
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(f"refusing to overwrite {args.out}")
    obj=json.loads(args.objects.read_text(encoding="utf-8"));pri=json.loads(args.priors.read_text(encoding="utf-8"))
    doc=estimate_scale(obj.get("objects",obj),pri.get("priors",pri),args.bootstrap,args.seed)
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":doc["status"],"scale_m_per_vggt_unit":doc["estimated_m_per_vggt_unit"],
        "ci95":doc["scale_ci95"],"n_objects":doc.get("used_object_count",0),"n_categories":doc.get("category_count",0)},ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
