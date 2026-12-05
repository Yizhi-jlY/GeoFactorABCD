"""Choose a V3.2 metric route from optional floorplan, Qwen priors and image-only geometry."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from mapanything_metric_scale import _build_metric_predictions, _sha256, _verify_v3_freeze


def _verify_source(root:Path,freeze_name:str,side_name:str)->tuple[dict[str,Any],str]:
    path=root/freeze_name;side=root/side_name
    if not path.is_file() or not side.is_file():raise RuntimeError(f"missing route freeze: {root}")
    digest=_sha256(path)
    if side.read_text(encoding="ascii").split()[0]!=digest:raise RuntimeError(f"route freeze SHA mismatch: {path}")
    freeze=json.loads(path.read_text(encoding="utf-8"))
    for row in freeze.get("files",[]):
        file=root/row["path"]
        if not file.is_file() or file.stat().st_size!=row.get("bytes") or _sha256(file)!=row.get("sha256"):
            raise RuntimeError(f"frozen route file changed: {row.get('path')}")
    return freeze,digest


def _verify_first_source(root:Path,specs:tuple[tuple[str,str],...])->tuple[dict[str,Any],str]:
    for freeze_name,side_name in specs:
        if (root/freeze_name).is_file() and (root/side_name).is_file():
            return _verify_source(root,freeze_name,side_name)
    expected = ", ".join(freeze_name for freeze_name,_ in specs)
    raise RuntimeError(f"missing compatible route freeze in {root}; expected one of: {expected}")


def _positive_scale(doc:dict[str,Any])->float|None:
    value=doc.get("scale_m_per_vggt_unit",doc.get("estimated_m_per_vggt_unit"))
    try:value=float(value)
    except (TypeError,ValueError):return None
    return value if math.isfinite(value) and value>0 else None


def choose_metric_route(floorplan:dict[str,Any]|None,qwen_prior:dict[str,Any]|None,
                        image_only:dict[str,Any]|None,disagreement_limit:float=.10)->dict[str,Any]:
    candidates={}
    if floorplan and floorplan.get("accepted_for_metric_fusion"):
        scale=_positive_scale(floorplan)
        if scale:candidates["floorplan"]={"scale_m_per_vggt_unit":scale,"status":floorplan.get("status")}
    if qwen_prior:
        scale=_positive_scale(qwen_prior)
        if scale:candidates["qwen_prior"]={"scale_m_per_vggt_unit":scale,"status":qwen_prior.get("status"),
            "office235_development_labels_used_for_scale_tuning":bool(qwen_prior.get("office235_development_labels_used_for_scale_tuning"))}
    if image_only:
        scale=_positive_scale(image_only)
        if scale:candidates["image_only"]={"scale_m_per_vggt_unit":scale,"status":image_only.get("status")}
    if "floorplan" in candidates:selected="floorplan"
    elif "qwen_prior" in candidates:selected="qwen_prior"
    elif "image_only" in candidates:selected="image_only"
    else:
        return {"status":"no_accepted_metric_scale_route","selected_route":None,
            "scale_m_per_vggt_unit":None,"route_candidates":candidates}
    scales=[row["scale_m_per_vggt_unit"] for row in candidates.values()]
    spread=max(scales)/min(scales)-1 if len(scales)>1 else 0.0
    conflict=spread>disagreement_limit
    status=(f"{selected}_selected_with_cross_route_disagreement" if conflict
        else f"{selected}_selected")
    return {"status":status,"selected_route":selected,
        "scale_m_per_vggt_unit":candidates[selected]["scale_m_per_vggt_unit"],
        "route_candidates":candidates,"cross_route_relative_max_min_spread":spread,
        "cross_route_disagreement":conflict,"disagreement_limit":disagreement_limit,
        "fusion":"none; explicit floorplan anchor has priority, otherwise calibrated Qwen prior, otherwise image-only camera trajectory",
        "scale_is_single_global_vggt_to_metre_value":True}


def run_workflow(geometry_root:Path,out:Path,floorplan_route_path:Path|None=None,
                 qwen_prior_root:Path|None=None,image_only_root:Path|None=None,
                 disagreement_limit:float=.10)->dict[str,Any]:
    geometry_root,out=geometry_root.resolve(),out.resolve()
    if out.exists():raise FileExistsError(f"refusing to overwrite V3.2 metric workflow output: {out}")
    geometry_freeze,geometry_sha=_verify_v3_freeze(geometry_root)
    floorplan_doc=None;floorplan_freeze_sha=None
    if floorplan_route_path is not None:
        floorplan_route_path=floorplan_route_path.resolve()
        floorplan_doc=json.loads(floorplan_route_path.read_text(encoding="utf-8"))
        fp_root=floorplan_route_path.parent
        fp_freeze_path=fp_root/"FLOORPLAN_SCALE_ROUTE_FROZEN.json"
        fp_side=fp_root/"FLOORPLAN_SCALE_ROUTE_FROZEN.sha256"
        if fp_freeze_path.is_file() and fp_side.is_file():
            floorplan_freeze_sha=_sha256(fp_freeze_path)
            if fp_side.read_text(encoding="ascii").split()[0]!=floorplan_freeze_sha:
                raise RuntimeError("floorplan route freeze SHA mismatch")
    qwen_doc=None;qwen_freeze_sha=None
    if qwen_prior_root is not None:
        qwen_prior_root=qwen_prior_root.resolve()
        names = (("V3_2_QWEN_PRIOR_METRIC_CANDIDATE_FROZEN.json", "V3_2_QWEN_PRIOR_METRIC_CANDIDATE_FROZEN.sha256"),
            ("V3_1_QWEN_PRIOR_METRIC_CANDIDATE_FROZEN.json", "V3_1_QWEN_PRIOR_METRIC_CANDIDATE_FROZEN.sha256"))
        _,qwen_freeze_sha=_verify_first_source(qwen_prior_root,names)
        qwen_doc=json.loads((qwen_prior_root/"scale_route.json").read_text(encoding="utf-8"))
    image_doc=None;image_freeze_sha=None
    if image_only_root is not None:
        image_only_root=image_only_root.resolve()
        names = (("V3_2_IMAGE_ONLY_METRIC_CANDIDATE_FROZEN.json", "V3_2_IMAGE_ONLY_METRIC_CANDIDATE_FROZEN.sha256"),
            ("V3_1_IMAGE_ONLY_METRIC_CANDIDATE_FROZEN.json", "V3_1_IMAGE_ONLY_METRIC_CANDIDATE_FROZEN.sha256"))
        _,image_freeze_sha=_verify_first_source(image_only_root,names)
        image_doc=json.loads((image_only_root/"scale_route.json").read_text(encoding="utf-8"))
    decision=choose_metric_route(floorplan_doc,qwen_doc,image_doc,disagreement_limit)
    route={"schema_version":"1.0","protocol":"GeoFactor_OfficeBlind_V3.2_automatic_metric_scale_workflow",
        **decision,"geometry_prediction_freeze_sha256":geometry_sha,
        "floorplan_route_freeze_sha256":floorplan_freeze_sha,"qwen_prior_candidate_freeze_sha256":qwen_freeze_sha,
        "image_only_candidate_freeze_sha256":image_freeze_sha,
        "ground_truth_used":False,"room_dimensions_input":"Qwen-read explicit floorplan anchors"
            if decision.get("selected_route")=="floorplan" else None,
        "independent_test_set_used":False}
    candidate_freeze_sha=None
    out.mkdir(parents=True,exist_ok=False)
    (out/"scale_route.json").write_text(json.dumps(route,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if decision.get("selected_route"):
        geometry=json.loads((geometry_root/"predictions_metric.json").read_text(encoding="utf-8"))
        source_doc={"route":decision["selected_route"],"scale_m_per_vggt_unit":decision["scale_m_per_vggt_unit"]}
        candidate=_build_metric_predictions(geometry,decision["scale_m_per_vggt_unit"],source_doc)
        candidate["protocol_id"]="GeoFactor_OfficeBlind_V3.2_automatic_metric_scale_workflow"
        candidate["scale_source"]=decision["selected_route"]
        candidate["ground_truth_used"]=False
        if decision["selected_route"]=="qwen_prior":
            candidate["office235_development_labels_used_for_scale_tuning"]=bool(
                (qwen_doc or {}).get("office235_development_labels_used_for_scale_tuning"))
        (out/"predictions_metric.json").write_text(json.dumps(candidate,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        (out/"object_metric_dimensions.json").write_text(json.dumps({
            "schema_version":"1.0","status":"automatic_metric_scale_workflow_candidate",
            "scale_m_per_vggt_unit":decision["scale_m_per_vggt_unit"],
            "objects":candidate.get("objects",[]),"ground_truth_used":False},
            ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        axis_segments=[segment for obj in candidate.get("objects",[]) for segment in obj.get("axis_segments_metric",[])]
        (out/"object_axis_segments_metric.json").write_text(json.dumps({"schema_version":"1.0",
            "objects":axis_segments,"ground_truth_used":False},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        files=[p for p in out.iterdir() if p.is_file()]
        freeze={"freeze_schema":"GeoFactor V3.2 automatic metric route candidate v1",
            "status":"FROZEN_AUTOMATIC_METRIC_ROUTE_CANDIDATE","geometry_prediction_freeze_sha256":geometry_sha,
            "selected_route":decision["selected_route"],"ground_truth_used":False,
            "office235_development_labels_used_for_scale_tuning":candidate.get("office235_development_labels_used_for_scale_tuning",False),
            "files":[{"path":p.name,"bytes":p.stat().st_size,"sha256":_sha256(p)} for p in files]}
        freeze_path=out/"V3_METRIC_PREDICTIONS_FROZEN.json"
        freeze_path.write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        digest=_sha256(freeze_path)
        (out/"V3_METRIC_PREDICTIONS_FROZEN.sha256").write_text(f"{digest}  {freeze_path.name}\n",encoding="ascii")
        candidate_freeze_sha=digest
    return {**route,"candidate_prediction_freeze_sha256":candidate_freeze_sha}


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--floorplan-route",type=Path,default=None)
    parser.add_argument("--qwen-prior-root",type=Path,default=None)
    parser.add_argument("--image-only-root",type=Path,default=None)
    parser.add_argument("--disagreement-limit",type=float,default=.10)
    args=parser.parse_args()
    print(json.dumps(run_workflow(args.geometry_root,args.out,args.floorplan_route,
        args.qwen_prior_root,args.image_only_root,args.disagreement_limit),ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
