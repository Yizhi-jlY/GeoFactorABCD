"""Estimate one V3.1 metric scale from Qwen-elicited category size priors."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from mapanything_metric_scale import _build_metric_predictions, _sha256, _verify_v3_freeze
from metric_dimensions import canonical_relative_dimensions
from scipy.optimize import minimize_scalar


def _huber(value:float,delta:float=1.5)->float:
    a=abs(float(value))
    return .5*a*a if a<=delta else delta*(a-.5*delta)


def _axis_candidates(row:dict[str,Any],prior:dict[str,Any],log_scale:float,
                     sigma_log_measurement:float=.12)->list[float]:
    ext=row["extents"];by_axis=[]
    def axis_cost(observed:float,axis:str)->float:
        sigma=math.sqrt(float(prior[f"{axis}_log_sigma"])**2+sigma_log_measurement**2)
        residual=(log_scale+math.log(observed)-float(prior[f"{axis}_log_mu"]))/max(sigma,.05)
        return _huber(residual)
    horizontal=[axis for axis in ("L","W") if ext.get(axis) is not None]
    for axis in horizontal:
        value=float(ext[axis])
        if len(horizontal)==2:
            assigned="W" if axis=="L" else "L" if row.get("swap_lw") else axis
            by_axis.append(axis_cost(value,assigned))
        else:
            by_axis.append(min(axis_cost(value,"L"),axis_cost(value,"W")))
    if ext.get("H") is not None:by_axis.append(axis_cost(float(ext["H"]),"H"))
    return by_axis


def _object_cost(log_scale:float,row:dict[str,Any],prior:dict[str,Any])->tuple[float,str]:
    ext=row["extents"]
    if ext.get("L") is not None and ext.get("W") is not None:
        direct=sum(_huber((log_scale+math.log(float(ext[a]))-float(prior[f"{a}_log_mu"])) /
            math.sqrt(float(prior[f"{a}_log_sigma"])**2+.12**2)) for a in ("L","W") if ext.get(a) is not None)
        swapped=sum(_huber((log_scale+math.log(float(ext["W" if a=="L" else "L"]))-float(prior[f"{a}_log_mu"])) /
            math.sqrt(float(prior[f"{a}_log_sigma"])**2+.12**2)) for a in ("L","W"))
        horizontal=min(direct,swapped);swap="direct" if direct<=swapped else "LW_swapped"
    else:
        horizontal=0.0;swap="one_horizontal_axis_unassigned"
        available=[a for a in ("L","W") if ext.get(a) is not None]
        if available:
            value=float(ext[available[0]])
            horizontal=min(_huber((log_scale+math.log(value)-float(prior[f"{axis}_log_mu"])) /
                math.sqrt(float(prior[f"{axis}_log_sigma"])**2+.12**2)) for axis in ("L","W"))
    costs=[horizontal] if any(ext.get(a) is not None for a in ("L","W")) else []
    if ext.get("H") is not None:
        sigma=math.sqrt(float(prior["H_log_sigma"])**2+.12**2)
        costs.append(_huber((log_scale+math.log(float(ext["H"]))-float(prior["H_log_mu"]))/max(sigma,.05)))
    return (sum(costs)/max(len(costs),1),swap)


def _visibility_weight(obj:dict[str,Any])->float:
    audit=obj.get("qwen_visual_visibility_audit") or {}
    try:full=float(obj.get("qwen_full_visibility_fraction",audit.get("state_counts",{}).get("full",0)))
    except (TypeError,ValueError):full=0.0
    if full>1:full=full/max(sum((audit.get("state_counts") or {}).values()),1)
    if full>=.7:return 1.0
    if full>0:return .35
    return .0


def _make_evidence(prediction:dict[str,Any],priors:dict[str,Any])->list[dict[str,Any]]:
    rows=[];seen=set()
    for obj in prediction.get("objects",[]):
        oid=str(obj.get("physical_object_id",""))
        if not oid or oid in seen:continue
        seen.add(oid)
        category=str(obj.get("category","other")).lower()
        prior=priors.get(category)
        if not prior:continue
        dims,_=canonical_relative_dimensions(obj)
        ext={axis:dims.get(axis) for axis in "LWH"}
        if not any(value is not None for value in ext.values()):continue
        weight=_visibility_weight(obj)
        if weight<=0:continue
        rows.append({"physical_object_id":oid,"category":category,"name":obj.get("name"),
            "extents":ext,"weight":weight,"prior":prior})
    return rows


def _fit_scale(rows:list[dict[str,Any]])->tuple[float,dict[str,str],float]:
    if len(rows)<2:raise ValueError("Qwen prior scale route requires at least two unique visible objects")
    ratios=[float(prior[axis+"_log_mu"])-math.log(float(ext))
        for row in rows for axis,ext in row["extents"].items() if ext is not None
        for prior in [row["prior"]]]
    left=max(-5.0,min(ratios)-1.0);right=min(5.0,max(ratios)+1.0);phi=(1+math.sqrt(5))/2
    def objective(x:float)->float:
        weights=[row["weight"] for row in rows]
        costs=[_object_cost(x,row,row["prior"])[0] for row in rows]
        return sum(w*c for w,c in zip(weights,costs))/max(sum(weights),1e-9)
    x1=right-(right-left)/phi;x2=left+(right-left)/phi;f1=objective(x1);f2=objective(x2)
    for _ in range(180):
        if f1<=f2:right,x2,f2=x2,x1,f1;x1=right-(right-left)/phi;f1=objective(x1)
        else:left,x1,f1=x1,x2,f2;x2=left+(right-left)/phi;f2=objective(x2)
    log_scale=(left+right)/2
    swaps={row["physical_object_id"]:_object_cost(log_scale,row,row["prior"])[1] for row in rows}
    return math.exp(log_scale),swaps,objective(log_scale)


def run_qwen_prior_metric_scale(geometry_root:Path,prior_root:Path,out:Path,
                                scale_correction:float=1.0,
                                scale_correction_source:str|None=None,
                                scale_correction_sha256:str|None=None)->dict[str,Any]:
    geometry_root,prior_root,out=geometry_root.resolve(),prior_root.resolve(),out.resolve()
    if out.exists():raise FileExistsError(f"refusing to overwrite Qwen-prior metric candidate: {out}")
    geometry_freeze,geometry_sha=_verify_v3_freeze(geometry_root)
    prior_path=prior_root/"qwen_general_furniture_size_priors.json"
    prior_doc=json.loads(prior_path.read_text(encoding="utf-8"))
    prior_freeze=prior_root/"QWEN_FURNITURE_PRIORS_FROZEN.json"
    prior_side=prior_root/"QWEN_FURNITURE_PRIORS_FROZEN.sha256"
    if not prior_freeze.is_file() or not prior_side.is_file() or _sha256(prior_freeze)!=prior_side.read_text(encoding="ascii").split()[0]:
        raise RuntimeError("Qwen prior library is not frozen")
    prior_manifest=json.loads(prior_freeze.read_text(encoding="utf-8"))
    for row in prior_manifest.get("files",[]):
        file=prior_root/row["path"]
        if not file.is_file() or _sha256(file)!=row.get("sha256"):
            raise RuntimeError(f"frozen Qwen prior changed: {row.get('path')}")
    if prior_doc.get("ground_truth_used") is not False or prior_doc.get("office_measurements_used"):
        raise RuntimeError("Qwen priors must be elicited without office measurements")
    prediction=json.loads((geometry_root/"predictions_metric.json").read_text(encoding="utf-8"))
    priors=prior_doc.get("priors",{})
    evidence=_make_evidence(prediction,priors)
    if len(evidence)<2:raise RuntimeError("not enough unique visible objects match Qwen size priors")
    raw_prior_scale,swaps,cost=_fit_scale(evidence)
    if not math.isfinite(scale_correction) or scale_correction<=0:raise ValueError("scale correction must be positive")
    scale=raw_prior_scale*scale_correction
    category_costs={}
    for category in sorted({row["category"] for row in evidence}):
        group=[row for row in evidence if row["category"]==category]
        category_costs[category]={"object_count":len(group),"physical_object_ids":[x["physical_object_id"] for x in group],
            "weighted_object_cost":float(sum(x["weight"]*_object_cost(math.log(scale),x,x["prior"])[0] for x in group))}
    route={"route":"Qwen_general_knowledge_category_size_priors_robust_log_scale",
        "status":"approximate_qwen_prior_metric_scale_estimate","scale_m_per_vggt_unit":scale,
        "uncorrected_qwen_prior_scale_m_per_vggt_unit":raw_prior_scale,
        "development_scale_correction_factor":scale_correction,
        "development_scale_correction_source":scale_correction_source,
        "development_scale_calibration_sha256":scale_correction_sha256,
        "office235_development_labels_used_for_scale_tuning":bool(scale_correction_source),
        "units":"metres per V3.1 VGGT unit","room_dimensions_input":None,"floorplan_input":None,
        "office_measurements_input":None,"sealed_ground_truth_input":None,"ground_truth_used":False,
        "qwen_prior_freeze_sha256":_sha256(prior_freeze),"geometry_freeze_sha256":geometry_sha,
        "unique_physical_object_count":len(evidence),"category_count":len(category_costs),
        "LW_axis_assignment":swaps,"category_contributions":category_costs,
        "robust_object_macro_cost":cost,"objective":"Huber loss on log-scale residuals with Qwen category priors; one physical object once",
        "output_is_point_estimate":True,"confidence_score_output":False}
    candidate=_build_metric_predictions(prediction,scale,route)
    candidate["protocol_id"]="GeoFactor_OfficeBlind_V3.1_Qwen_prior_scale"
    candidate["scale_source"]="Qwen_general_knowledge_size_priors"
    candidate["qwen_prior_freeze_sha256"]=_sha256(prior_freeze)
    candidate["ground_truth_used"]=False
    candidate["office235_development_labels_used_for_scale_tuning"]=bool(scale_correction_source)
    for obj in candidate.get("objects",[]):obj["scale_source"]="Qwen_general_knowledge_size_priors"
    out.mkdir(parents=True,exist_ok=False)
    (out/"predictions_metric.json").write_text(json.dumps(candidate,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"scale_route.json").write_text(json.dumps(route,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    with (out/"qwen_prior_scale_evidence.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        fields=["physical_object_id","category","visibility_weight","relative_L","relative_W","relative_H","axis_assignment"]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in evidence:
            writer.writerow({"physical_object_id":row["physical_object_id"],"category":row["category"],
                "visibility_weight":row["weight"],"relative_L":row["extents"].get("L"),
                "relative_W":row["extents"].get("W"),"relative_H":row["extents"].get("H"),
                "axis_assignment":swaps[row["physical_object_id"]]})
    files=sorted(path for path in out.iterdir() if path.is_file())
    freeze={"freeze_schema":"GeoFactor V3.1 Qwen-prior image-only scale candidate v1",
        "status":"FROZEN_QWEN_PRIOR_METRIC_CANDIDATE","geometry_freeze_sha256":geometry_sha,
        "qwen_prior_freeze_sha256":_sha256(prior_freeze),"ground_truth_used":False,
        "room_dimensions_used":False,"floorplan_used":False,
        "files":[{"path":p.name,"bytes":p.stat().st_size,"sha256":_sha256(p)} for p in files]}
    freeze_path=out/"V3_1_QWEN_PRIOR_METRIC_CANDIDATE_FROZEN.json"
    freeze_path.write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    digest=_sha256(freeze_path)
    (out/"V3_1_QWEN_PRIOR_METRIC_CANDIDATE_FROZEN.sha256").write_text(f"{digest}  {freeze_path.name}\n",encoding="ascii")
    return {"status":freeze["status"],"out":str(out),"scale_m_per_vggt_unit":scale,
        "prior_object_count":len(evidence),"category_count":len(category_costs),
        "candidate_freeze_sha256":digest,"ground_truth_used":False}


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-root",type=Path,required=True)
    parser.add_argument("--prior-root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--scale-correction",type=float,default=1.0)
    parser.add_argument("--scale-correction-source",default=None)
    parser.add_argument("--scale-calibration",type=Path,default=None,
        help="optional frozen Office235 development scale correction for the Qwen-prior route")
    args=parser.parse_args()
    correction=args.scale_correction;correction_source=args.scale_correction_source;correction_sha=None
    if args.scale_calibration is not None:
        calibration_path=args.scale_calibration.resolve()
        calibration_root=calibration_path.parent
        freeze_path=calibration_root/"QWEN_PRIOR_SCALE_CALIBRATION_FROZEN.json"
        side=calibration_root/"QWEN_PRIOR_SCALE_CALIBRATION_FROZEN.sha256"
        if not freeze_path.is_file() or not side.is_file() or _sha256(freeze_path)!=side.read_text(encoding="ascii").split()[0]:
            raise RuntimeError("Qwen prior scale calibration freeze is invalid")
        cal=json.loads(calibration_path.read_text(encoding="utf-8"))
        if cal.get("independent_test_used") is not False or cal.get("calibration_split")!="Office235_development":
            raise RuntimeError("Qwen prior scale calibration must be explicitly marked as Office235 development")
        geometry_freeze,_=_verify_v3_freeze(args.geometry_root.resolve())
        geometry_sha=_sha256(args.geometry_root.resolve()/"V3_METRIC_PREDICTIONS_FROZEN.json")
        if cal.get("geometry_freeze_sha256")!=geometry_sha:
            raise RuntimeError("Qwen prior calibration belongs to a different geometry freeze")
        prior_freeze=args.prior_root.resolve()/"QWEN_FURNITURE_PRIORS_FROZEN.json"
        if cal.get("qwen_prior_library_freeze_sha256")!=_sha256(prior_freeze):
            raise RuntimeError("Qwen prior calibration belongs to a different prior library freeze")
        correction=float(cal["scale_correction_factor"])
        correction_source=str(cal.get("objective"))
        correction_sha=_sha256(calibration_path)
    print(json.dumps(run_qwen_prior_metric_scale(args.geometry_root,args.prior_root,args.out,
        correction,correction_source,correction_sha),ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
