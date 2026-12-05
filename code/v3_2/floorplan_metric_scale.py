"""Qwen-read explicit floorplan dimensions and solve a V3.2 room-scale anchor."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

CODE_ROOT=Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:sys.path.insert(0,str(CODE_ROOT))
from v3_rl.floorplan_evidence import normalize_room_anchor_candidates


def _sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


FLOORPLAN_PROMPT="""Inspect the complete floorplan image. Read only dimension values explicitly printed on dimension lines. Return JSON only:
{"room_anchor_candidates":[{"anchor_id":"A","label_text":"4.80 m","value":4.8,"unit":"m","room_axis":"long_axis|short_axis|unknown","confidence":0.98,"dimension_line_evidence":"...","dimension_line_px":{"start":[100,300],"end":[900,300]}}],"area_only_value_m2":null,"axis_mapping":{"A":"long_axis"},"room_geometry_proposals":{"outer_wall_segments_px":[{"start":[100,100],"end":[900,100],"confidence":0.8}],"inner_wall_segments_px":[],"door_openings_px":[],"window_segments_px":[],"room_corners_px":[]},"unreadable_labels":[]}
Coordinates for plan geometry proposals must be normalized to 0..1000 relative to the full image. Rules: do not infer room length or width from area, furniture, drawing proportions, or common room sizes. If a numeric label is absent or unreadable, omit it. Do not invent units. Match a value to long_axis or short_axis only when the dimension line and wall direction support the match; otherwise use unknown. Include one candidate per explicit linear dimension label. Do not output VGGT scale, furniture sizes, confidence intervals, or 3D coordinates."""


def extract_floorplan_anchor_candidates(image_path:Path,model:Any,minimum_confidence:float=.75)->dict[str,Any]:
    image_path=image_path.resolve()
    if not image_path.is_file():raise FileNotFoundError(image_path)
    raw=model.ask_json(FLOORPLAN_PROMPT,images=[image_path])
    if not isinstance(raw,dict):raw={}
    candidates=normalize_room_anchor_candidates(raw.get("room_anchor_candidates",[]),
        raw.get("axis_mapping"),minimum_confidence,default_source="Qwen3-VL floorplan vision")
    return {"schema_version":"1.0","status":"qwen_floorplan_dimension_candidates_read",
        "source_image":str(image_path),"room_anchor_candidates":candidates,
        "qwen_room_geometry_proposals":raw.get("room_geometry_proposals",{}),
        "dimension_line_proposals":[{k:v for k,v in row.items() if k in {"anchor_id","label_text","dimension_line_px","dimension_line_evidence"}}
            for row in raw.get("room_anchor_candidates",[]) if isinstance(row,dict)],
        "area_only_value_m2":raw.get("area_only_value_m2"),
        "area_alone_used_as_scale":False,"unreadable_labels":raw.get("unreadable_labels",[]),
        "raw_qwen_response":raw,"ground_truth_used":False,"office_measurements_used":False}


def _room_spans(room_geometry:dict[str,Any])->tuple[dict[str,float]|None,str]:
    if str(room_geometry.get("completeness_status","")).lower() not in {"complete","complete_wall_to_wall"}:
        return None,"room_extent_not_complete_wall_to_wall"
    spans=room_geometry.get("horizontal_spans_vggt_units") or {}
    out={}
    for axis in ("X","Y"):
        row=spans.get(axis)
        if not isinstance(row,dict):return None,f"missing_room_span_{axis}"
        status=str(row.get("status","")).lower()
        if status not in {"complete_wall_to_wall","complete"}:
            return None,f"room_span_{axis}_not_complete"
        try:value=float(row.get("value_vggt_units"))
        except (TypeError,ValueError):return None,f"room_span_{axis}_missing_value"
        if not math.isfinite(value) or value<=0:return None,f"room_span_{axis}_invalid"
        out[axis]=value
    return out,"complete"


def _huber(value:float,delta:float=.08)->float:
    a=abs(float(value))
    return .5*a*a if a<=delta else delta*(a-.5*delta)


def solve_floorplan_metric_scale(anchor_doc:dict[str,Any],room_geometry:dict[str,Any],
                                 conflict_log_residual_limit:float=.12)->dict[str,Any]:
    anchors=anchor_doc.get("room_anchor_candidates",[])
    spans,span_status=_room_spans(room_geometry)
    if spans is None:
        return {"route":"Qwen_floorplan_explicit_dimension_anchor","status":"not_identifiable",
            "reason":span_status,"scale_m_per_vggt_unit":None,"accepted_for_metric_fusion":False,
            "explicit_anchor_count":len(anchors),"ground_truth_used":False}
    if not anchors:
        area=anchor_doc.get("area_only_value_m2")
        return {"route":"Qwen_floorplan_explicit_dimension_anchor",
            "status":"area_only_not_identifiable" if area else "no_explicit_linear_dimension",
            "reason":"area alone does not uniquely determine room length and width",
            "area_only_value_m2":area,"scale_m_per_vggt_unit":None,
            "accepted_for_metric_fusion":False,"ground_truth_used":False}

    # Try both X/Y-to-long/short assignments. Only explicit labeled lengths
    # participate; geometry must already assert complete wall-to-wall spans.
    if len(anchors)==1:
        long_room_axis=max(spans,key=spans.get);short_room_axis=min(spans,key=spans.get)
        long_plan_axis=anchors[0].get("room_axis")
        if long_plan_axis not in {"long_axis","short_axis"}:
            return {"route":"Qwen_floorplan_explicit_dimension_anchor","status":"not_identifiable",
                "reason":"single floorplan dimension has no supported long/short axis label",
                "scale_m_per_vggt_unit":None,"accepted_for_metric_fusion":False,
                "room_spans_vggt_units":spans,"ground_truth_used":False}
        mapped_room_axis=long_room_axis if long_plan_axis=="long_axis" else short_room_axis
        mapping={axis:None for axis in ("X","Y")}
        mapping[mapped_room_axis]=long_plan_axis
        mapping[short_room_axis if mapped_room_axis==long_room_axis else long_room_axis]=(
            "short_axis" if long_plan_axis=="long_axis" else "long_axis")
        mappings=[mapping]
    else:
        mappings=[{"X":"long_axis","Y":"short_axis"},{"X":"short_axis","Y":"long_axis"}]
    fits=[]
    for mapping in mappings:
        rows=[]
        for anchor in anchors:
            plan_axis=anchor.get("room_axis")
            room_axis=next((axis for axis,label in mapping.items() if label==plan_axis),None)
            if room_axis is None:continue
            try:value=float(anchor["dimension_value_m"]);extent=float(spans[room_axis])
            except (KeyError,TypeError,ValueError):continue
            if value<=0 or extent<=0:continue
            rows.append({"anchor_id":anchor.get("anchor_id"),"plan_axis":plan_axis,
                "room_axis":room_axis,"dimension_value_m":value,
                "observed_extent_vggt_units":extent,
                "target_scale_m_per_vggt_unit":value/extent,
                "measurement_uncertainty_m":anchor.get("measurement_uncertainty_m"),
                "label_text":anchor.get("label_text")})
        if not rows:continue
        log_targets=[math.log(row["target_scale_m_per_vggt_unit"]) for row in rows]
        alpha=float(np.median(log_targets))
        for _ in range(40):
            residuals=[alpha-target for target in log_targets]
            denom=sum(1/max(abs(r),.08) for r in residuals)
            nxt=sum(target/max(abs(alpha-target),.08) for target in log_targets)/max(denom,1e-9)
            if abs(nxt-alpha)<1e-10:break
            alpha=nxt
        loss=sum(_huber(alpha-target) for target in log_targets)
        rows=[{**row,"log_scale_residual":alpha-math.log(row["target_scale_m_per_vggt_unit"]),
            "fitted_span_m":math.exp(alpha)*row["observed_extent_vggt_units"]} for row in rows]
        fits.append({"axis_mapping":mapping,"scale_m_per_vggt_unit":math.exp(alpha),
            "robust_log_loss":loss,"residuals":rows,
            "max_abs_log_residual":max(abs(row["log_scale_residual"]) for row in rows)})
    if not fits:
        return {"route":"Qwen_floorplan_explicit_dimension_anchor","status":"not_identifiable",
            "reason":"explicit dimensions did not map to a complete registered room axis",
            "scale_m_per_vggt_unit":None,"accepted_for_metric_fusion":False,
            "room_spans_vggt_units":spans,"ground_truth_used":False}
    best=min(fits,key=lambda row:row["robust_log_loss"])
    conflict=len(best["residuals"])>1 and best["max_abs_log_residual"]>conflict_log_residual_limit
    return {"route":"Qwen_floorplan_explicit_dimension_anchor",
        "status":"anchor_conflict" if conflict else "approximate_floorplan_metric_scale_estimate",
        "scale_m_per_vggt_unit":None if conflict else best["scale_m_per_vggt_unit"],
        "diagnostic_scale_m_per_vggt_unit":best["scale_m_per_vggt_unit"],
        "accepted_for_metric_fusion":not conflict,"axis_mapping":best["axis_mapping"],
        "candidate_axis_mappings":fits,"room_spans_vggt_units":spans,
        "room_geometry_completeness":"complete_wall_to_wall",
        "explicit_anchor_count":len(best["residuals"]),"room_dimensions_are_calibration_inputs":True,
        "room_dimensions_excluded_from_independent_accuracy_evaluation":True,
        "area_alone_used_as_scale":False,"ground_truth_used":False,
        "interpretation":"explicit Qwen-read plan dimensions scaled by complete V3 room spans; conflicting anchors do not produce an accepted point"}


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--floorplan-image",type=Path,required=True)
    parser.add_argument("--room-geometry",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--model",type=Path,default=Path.home()/"local/geofactor/models/Qwen3-VL-4B-Instruct-ebb281ec70b05090aa6165b016eac8ec08e71b17")
    parser.add_argument("--log",type=Path,required=True)
    parser.add_argument("--provider-root",type=Path,default=Path.home()/"Desktop/GeoFactorABCD")
    args=parser.parse_args()
    if args.out.exists():raise FileExistsError(f"refusing to overwrite floorplan route output: {args.out}")
    sys.path.insert(0,str(args.provider_root.resolve()))
    from geofactor.providers.qwen import QwenVL
    model=QwenVL(str(args.model),max_new_tokens=1200,local_files_only=True,
        max_pixels=768*28*28,log_path=args.log)
    anchor_doc=extract_floorplan_anchor_candidates(args.floorplan_image,model)
    room_doc=json.loads(args.room_geometry.read_text(encoding="utf-8"))
    scale_doc=solve_floorplan_metric_scale(anchor_doc,room_doc)
    from PIL import Image
    with Image.open(args.floorplan_image) as image:image_width,image_height=image.size
    geometry_doc={"schema_version":"1.0","status":"qwen_floorplan_wall_and_opening_proposals",
        "source_image":str(args.floorplan_image.resolve()),"image_width_px":image_width,
        "image_height_px":image_height,"room_geometry_proposals":anchor_doc.get("qwen_room_geometry_proposals",{}),
        "dimension_line_proposals":anchor_doc.get("dimension_line_proposals",[]),
        "ocr_dimension_tokens":[row.get("label_text") for row in anchor_doc.get("room_anchor_candidates",[])],
        "geometry_registration_status":"proposals only; metric anchoring uses explicitly labeled dimensions and V3 room spans",
        "area_only_is_sufficient_for_unique_metric_scale":False,"ground_truth_used":False}
    registration_doc={"schema_version":"1.0","status":scale_doc.get("status"),
        "room_axis_mapping":scale_doc.get("axis_mapping"),
        "room_spans_vggt_units":scale_doc.get("room_spans_vggt_units"),
        "registration_transform_2d_to_v3":None,
        "registration_limit":"north/origin and full 2D-to-3D rigid transform are not identifiable from dimension labels alone",
        "ground_truth_used":False}
    args.out.mkdir(parents=True,exist_ok=False)
    for name,value in (("floorplan_geometry.json",geometry_doc),
        ("floorplan_dimension_anchors.json",anchor_doc),
        ("floorplan_registration.json",registration_doc),
        ("scale_route_floorplan.json",scale_doc)):
        (args.out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    files=sorted(path for path in args.out.iterdir() if path.is_file())
    freeze={"freeze_schema":"GeoFactor V3.2 Qwen floorplan metric anchor route v1",
        "status":"FROZEN_QWEN_FLOORPLAN_SCALE_ROUTE","ground_truth_used":False,
        "files":[{"path":path.name,"bytes":path.stat().st_size,"sha256":_sha256(path)} for path in files]}
    freeze_path=args.out/"FLOORPLAN_SCALE_ROUTE_FROZEN.json"
    freeze_path.write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (args.out/"FLOORPLAN_SCALE_ROUTE_FROZEN.sha256").write_text(
        f"{_sha256(freeze_path)}  {freeze_path.name}\n",encoding="ascii")
    print(json.dumps(scale_doc,ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
