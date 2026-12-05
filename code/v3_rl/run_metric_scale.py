"""Route V3 room anchors or Qwen-selected public furniture priors to metres.

Qwen supplies evidence selection only. Numeric scale and every metric edge are
computed by deterministic geometry/statistics code, and remain approximate.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from metric_scale.v21_cuboid_meter import _relative_edge, run as run_room_anchor_route, scale_all_edges
from v3_rl.furniture_prior_scale import estimate_scale
from v3_rl.metric_fusion import fuse_scale_evidence
from v3_rl.qwen_size_prior import (FURNITURE_SIZE_PRIOR_CATEGORIES,
    validate_and_convert_qwen_priors)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _enable_metric_dimension_labels(html:str)->str:
    toggle='<input id="show3dDimensions" type="checkbox">'
    if toggle not in html:
        raise RuntimeError("3D viewer is missing the estimated-metric dimension-label control")
    return html.replace(toggle,'<input id="show3dDimensions" type="checkbox" checked>',1)


def _build_v3_viewer(predictions_path:Path,source_root:Path,out:Path,route:dict)->tuple[Path,Path]:
    """Create a viewer sandbox without an evaluator directory or GT artifacts."""
    source_root=source_root.resolve();workspace=out/"viewer_source"
    workspace.mkdir(parents=True,exist_ok=False)
    for name in ("room_cloud_rgb.ply","dimension_annotations.json","inference_image_list.csv","camera_poses.json"):
        src=source_root/name
        if not src.is_file():raise FileNotFoundError(f"V3 viewer source missing allowed blind artifact: {src}")
        target=workspace/name
        try:target.symlink_to(src)
        except OSError:shutil.copy2(src,target)
    blind_src=source_root/"blind_input"
    if not blind_src.is_dir():raise FileNotFoundError(f"V3 viewer blind input images missing: {blind_src}")
    blind_dst=workspace/"blind_input"
    try:blind_dst.symlink_to(blind_src,target_is_directory=True)
    except OSError:shutil.copytree(blind_src,blind_dst)
    (workspace/"code").mkdir()
    shutil.copy2(CODE_ROOT/"standalone_viewer_runtime.js",workspace/"code"/"standalone_viewer_runtime.js")
    builder_path=CODE_ROOT/"build_file_viewer.py"
    spec=importlib.util.spec_from_file_location("v3_build_file_viewer",builder_path)
    if spec is None or spec.loader is None:raise RuntimeError("cannot load the local 3D viewer builder")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    viewer=out/"viewer_v3_metric.html";viewer_manifest=out/"viewer_v3_metric_manifest.json"
    module.build(viewer,viewer_manifest,predictions_override=predictions_path,project_root=workspace)
    confidence=route.get("confidence","unreliable");scale=route.get("estimated_m_per_unit")
    scale_text=(f"{float(scale):.5f} m/VGGT unit" if scale is not None else "relative-only / scale conflict")
    anchor_inputs=route.get("room_anchor_inputs",{})
    length_row=anchor_inputs.get("room_length",{}) if isinstance(anchor_inputs,dict) else {}
    width_row=anchor_inputs.get("room_width",{}) if isinstance(anchor_inputs,dict) else {}
    length_m=length_row.get("value_m") if isinstance(length_row,dict) else None
    width_m=width_row.get("value_m") if isinstance(width_row,dict) else None
    anchor_text=(f"Room calibration inputs: length {float(length_m):.3f} m, width {float(width_m):.3f} m."
        if length_m is not None and width_m is not None else
        f"Room calibration input: {('length' if length_m is not None else 'width')} "
        f"{float(length_m if length_m is not None else width_m):.3f} m."
        if length_m is not None or width_m is not None else "No room dimension anchor was supplied.")
    banner=("<aside style=\"position:sticky;top:58px;z-index:20;margin:10px;padding:12px 16px;"
        "border:1px solid #4b8292;border-radius:10px;background:#122530;color:#d8f2f5;font:600 14px/1.5 system-ui\">"
        f"GeoFactor V3 candidate: {scale_text}; confidence={confidence}. {anchor_text} Furniture dimensions are estimates from "
        "Qwen size-range priors and/or room anchors, not measurements. Viewer source was frozen V2.5 geometry.</aside>")
    html=_enable_metric_dimension_labels(viewer.read_text(encoding="utf-8"))
    html=html.replace("<body>","<body>"+banner,1)
    viewer.write_text(html,encoding="utf-8")
    manifest=json.loads(viewer_manifest.read_text(encoding="utf-8"))
    manifest["viewer_sha256"]=_sha256(viewer)
    manifest["v3_scale_source"]=route.get("scale_source")
    manifest["ground_truth_used"]=False
    for item in manifest.get("files",[]):
        if Path(item.get("path","")).name==viewer.name:
            item["sha256"]=_sha256(viewer);item["bytes"]=viewer.stat().st_size
    viewer_manifest.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return viewer,viewer_manifest


def _positive(value: Any) -> float | None:
    try:result=float(value)
    except (TypeError,ValueError):return None
    return result if result>0 else None


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _room_config_with_qwen_anchors(template: dict[str, Any], qwen: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fill missing length/width only from explicit plan labels Qwen read."""
    config=json.loads(json.dumps(template))
    dims=config.setdefault("room_anchors",{}).setdefault("dimensions",{})
    accepted=[];comparisons=[]
    for row in qwen.get("room_anchor_candidates",[]):
        axis=row.get("room_axis")
        key="room_length" if axis=="long_axis" else "room_width" if axis=="short_axis" else None
        if key is None:continue
        target=dims.setdefault(key,{})
        try:value=float(row.get("dimension_value_m"))
        except (TypeError,ValueError):continue
        if value<=0:continue
        current=target.get("value_m")
        if current is not None:
            try:
                delta=abs(float(current)-value)/max(float(current),1e-9)
            except (TypeError,ValueError):delta=None
            comparisons.append({"dimension_key":key,"configured_value_m":current,
                "floorplan_value_m":value,"relative_difference":delta,
                "agreement":delta is not None and delta<=0.05})
            continue
        target.update({"value_m":value,"axis":"x" if key=="room_length" else "y",
            "source":"Qwen3-VL extraction of an explicit floorplan dimension label",
            "measurement_uncertainty_m":row.get("measurement_uncertainty_m"),
            "user_confirmed":False,"documentation_verified":False,
            "use_for_scale_calibration":True,"use_as_independent_test_target":False,
            "qwen_anchor_id":row.get("anchor_id"),"qwen_anchor_confidence":row.get("confidence")})
        accepted.append({"dimension_key":key,"anchor":row})
    return config,{"accepted_floorplan_anchors":accepted,"configured_vs_plan_crosscheck":comparisons}


def _run_room_route(args: argparse.Namespace, out: Path, config_path: Path | None,
                    anchor_config: dict[str, Any], supplied: dict[str, Any]) -> tuple[dict[str, Any] | None, Path | None]:
    if args.room_scale_route is not None:
        route_doc=_read(args.room_scale_route)
        input_values={"room_length":route_doc.get("room_length_input_m"),
                      "room_width":route_doc.get("room_width_input_m")}
        audit={}
        for key,row in supplied.items():
            route_value=input_values.get(key)
            try:delta=abs(float(route_value)-float(row["value_m"]))/max(float(row["value_m"]),1e-9)
            except (TypeError,ValueError):delta=None
            audit[key]={"requested_value_m":row["value_m"],"route_value_m":route_value,
                        "relative_difference":delta,"matches":delta is not None and delta<=0.05}
        if not supplied or all(x["matches"] for x in audit.values()):
            route_doc["anchor_input_crosscheck"]=audit
            return route_doc,args.room_scale_route.resolve()
        if args.v21_root is None:
            raise ValueError("precomputed room scale route does not match the supplied room dimensions; rerun the solver")
    if not supplied:
        return None,None
    if args.v21_root is None:
        raise ValueError("room dimensions are present but no --v21-root or precomputed --room-scale-route was supplied")
    route_name=("both" if set(supplied)=={"room_length","room_width"}
                else "room_length" if "room_length" in supplied else "room_width")
    generated_config=out/"metric_anchor_config_v3_generated.yaml"
    import yaml
    _write(generated_config,anchor_config)
    repo_config=CODE_ROOT.parent/"config"/"metric_scale_v25"
    wall_path=args.room_wall_config or repo_config/"room_wall_method.yaml"
    length_path=args.room_length_config or repo_config/"room_length_method.yaml"
    if not wall_path.is_file() or not length_path.is_file():
        raise FileNotFoundError("V3 room solver configuration files are missing")
    route_project=out/"room_anchor_solver_project"
    run_id="v3_room_anchor_route"
    route_args=argparse.Namespace(v21_root=args.v21_root.resolve(),anchor_config=generated_config,
        wall_config=wall_path.resolve(),length_config=length_path.resolve(),project_root=route_project,
        v22_source=(args.v22_source or CODE_ROOT/"metric_scale").resolve(),run_id=run_id,route=route_name)
    run_room_anchor_route(route_args)
    route_path=route_project/"runs"/run_id/"scale_route.json"
    return _read(route_path),route_path


def _prior_evidence(objects: list[dict[str, Any]], response: dict[str, Any]) -> list[dict[str, Any]]:
    raw_selected=response.get("supporting_object_ids",[])
    if not isinstance(raw_selected,list):raw_selected=[]
    selected = list(dict.fromkeys(str(x) for x in raw_selected))
    by_id = {str(x.get("physical_object_id", x.get("id", ""))): x for x in objects}
    category_by_id = response.get("category_by_object", {})
    if not isinstance(category_by_id,dict):category_by_id={}
    visibility_by_id=response.get("object_visibility_by_id",{})
    if not isinstance(visibility_by_id,dict):visibility_by_id={}
    evidence = []
    for object_id in selected:
        obj = by_id.get(object_id)
        if obj is None:
            raise ValueError(f"Qwen selected an unknown physical_object_id: {object_id}")
        extents = {axis: _relative_edge(obj, axis)[0] for axis in "LWH"}
        if any(value is None for value in extents.values()):
            continue
        axis_weights = {}
        for axis in "LWH":
            dim = (obj.get("dimensions") or {}).get(axis) or {}
            score = dim.get("confidence")
            try:
                axis_weights[axis] = max(0.05, min(1.0, float(score))) if score is not None else 0.5
            except (TypeError, ValueError):
                axis_weights[axis] = 0.5
        category = category_by_id.get(object_id, obj.get("category", "other"))
        visibility=visibility_by_id.get(object_id,obj.get("visibility_state",obj.get("visible","unknown")))
        visibility_aliases={"visible":"full","unoccluded":"full","partially_visible":"partial",
            "partially_occluded":"partial","hidden":"occluded"}
        visibility=visibility_aliases.get(str(visibility).lower(),str(visibility).lower())
        evidence.append({
            "physical_object_id": object_id,
            "category": str(category),
            "observed_extent_vggt_units": extents,
            "visibility_state": visibility,
            "axis_weights": axis_weights,
            "sigma_log": {axis: 0.12 for axis in "LWH"},
            "qwen_selection_rationale": response.get("rationale"),
        })
    return evidence


def run(args: argparse.Namespace) -> dict[str, Any]:
    out=args.out.resolve()
    if out.exists():raise FileExistsError(f"refusing to overwrite V3 metric output: {out}")
    prediction=_read(args.predictions)
    objects=prediction.get("objects",[])
    if not isinstance(objects,list):raise ValueError("predictions must contain an objects list")
    qwen=_read(args.qwen_scale_evidence) if args.qwen_scale_evidence is not None else {}
    if qwen.get("ground_truth_used") is True:raise ValueError("Qwen scale evidence declares ground-truth use")
    out.mkdir(parents=True,exist_ok=False)

    template_path=(args.room_anchor_config or (CODE_ROOT.parent/"config"/"metric_scale_v25"/"metric_anchor_config.yaml")).resolve()
    anchor_config=_load_yaml(template_path) if template_path.is_file() else {}
    anchor_audit={"accepted_floorplan_anchors":[],"configured_vs_plan_crosscheck":[]}
    if qwen.get("room_anchor_candidates"):
        anchor_config,anchor_audit=_room_config_with_qwen_anchors(anchor_config,qwen)
    anchor_values=anchor_config.get("room_anchors",{}).get("dimensions",{})
    supplied={}
    for key in ("room_length","room_width"):
        row=anchor_values.get(key,{})
        value=_positive(row.get("value_m")) if isinstance(row,dict) else None
        if value is not None:supplied[key]=row
    room_route,room_route_path=_run_room_route(args,out,template_path,anchor_config,supplied)

    anchor_config_plan_conflicts=[x for x in anchor_audit.get("configured_vs_plan_crosscheck",[])
                                  if x.get("agreement") is False]
    room_candidate=None
    if room_route is not None:
        room_scale=_positive(room_route.get("estimated_m_per_unit",room_route.get("scale_m_per_vggt_unit")))
        if room_scale is not None and not anchor_config_plan_conflicts:
            confidence_values=[float(x.get("anchor",{}).get("confidence",1.0))
                for x in anchor_audit.get("accepted_floorplan_anchors",[])]
            room_candidate={"scale_m_per_vggt_unit":room_scale,
                "scale_ci95":room_route.get("ci95",room_route.get("scale_ci95")),
                "confidence":room_route.get("confidence","low"),"status":room_route.get("status"),
                "surface_completeness":room_route.get("surface_completeness"),
                "qwen_anchor_confidence":min(confidence_values) if confidence_values else None,
                "supporting_anchors":room_route.get("supporting_anchors",[]),
                "route_file":str(room_route_path) if room_route_path else None,
                "anchor_inputs":supplied}

    raw_qwen_priors=qwen.get("qwen_furniture_size_priors")
    if isinstance(raw_qwen_priors,dict):
        original_support_ids=qwen.get("supporting_object_ids",[])
        if not isinstance(original_support_ids,list):original_support_ids=[]
        qwen["qwen_furniture_size_priors"]={key:value for key,value in raw_qwen_priors.items()
            if isinstance(value,dict) and value.get("category") in FURNITURE_SIZE_PRIOR_CATEGORIES}
        eligible_keys=set(qwen["qwen_furniture_size_priors"])
        raw_object_map=qwen.get("object_subtype_by_id")
        if not isinstance(raw_object_map,dict) or not raw_object_map:
            raw_object_map=qwen.get("category_by_object",{})
        if not isinstance(raw_object_map,dict):raw_object_map={}
        qwen["object_subtype_by_id"]={str(oid):str(key) for oid,key in raw_object_map.items()
            if str(key) in eligible_keys}
        raw_support_ids=qwen.get("supporting_object_ids",[])
        if not isinstance(raw_support_ids,list):raw_support_ids=[]
        qwen["supporting_object_ids"]=[str(oid) for oid in raw_support_ids
            if str(oid) in qwen["object_subtype_by_id"]]
        qwen["non_furniture_supporting_object_ids_dropped"]=sorted(
            set(map(str,original_support_ids))-set(qwen["supporting_object_ids"]))
        has_room_anchors=bool(qwen.get("room_anchor_candidates"))
        if has_room_anchors and qwen["supporting_object_ids"]:
            qwen["scale_source"]="room_anchor_and_furniture_prior"
        elif qwen["supporting_object_ids"]:
            qwen["scale_source"]="furniture_prior"
        elif has_room_anchors:
            qwen["scale_source"]="room_anchor"
        else:qwen["scale_source"]="relative_only"

    furniture_result=None;furniture_candidate=None
    priors_doc=None
    if qwen.get("qwen_furniture_size_priors"):
        validated_qwen_priors=validate_and_convert_qwen_priors({
            "furniture_size_priors":list(qwen["qwen_furniture_size_priors"].values())
                if isinstance(qwen["qwen_furniture_size_priors"],dict) else qwen["qwen_furniture_size_priors"],
            "object_subtype_by_id":qwen.get("object_subtype_by_id") or qwen.get("category_by_object",{})},
            minimum_confidence=args.minimum_qwen_prior_confidence)
        qwen["qwen_prior_validation"]={"accepted_prior_keys":sorted(validated_qwen_priors["qwen_furniture_size_priors"]),
            "rejected_prior_rows":validated_qwen_priors["rejected_prior_rows"]}
        qwen["category_by_object"]=validated_qwen_priors["object_subtype_by_id"]
        priors_doc={"split":"qwen_elicited","priors":validated_qwen_priors["qwen_furniture_size_priors"],
            "office_measurements_used":False,"source_sha256":qwen.get("furniture_prior_library_sha256"),
            "source":"Qwen3-VL range elicitation"}
    elif args.furniture_priors is not None:
        priors_doc=_read(args.furniture_priors)
    elif qwen.get("public_prior_categories") and qwen.get("furniture_prior_source_split"):
        priors_doc={"split":qwen.get("furniture_prior_source_split"),
            "priors":qwen.get("public_prior_categories"),"office_measurements_used":False,
            "source_sha256":qwen.get("furniture_prior_library_sha256")}
    if priors_doc is not None:
        if priors_doc.get("split") not in {None,"train","qwen_elicited"}:
            raise ValueError("furniture prior must be Qwen-elicited or from a public training split")
        forbidden_flags=("office_measurements_used","ground_truth_used","sealed_evaluator_loaded",
            "office_furniture_measurements_loaded","furniture_measurement_photos_loaded")
        if any(priors_doc.get(key) is True for key in forbidden_flags):
            raise ValueError("office furniture measurements are forbidden in the prior library")
        source_text=json.dumps(priors_doc,ensure_ascii=False).lower()
        if any(token in source_text for token in ("sealed_ground_truth/","sealed_evaluator/","office furniture tape")):
            raise ValueError("sealed or office-measurement source marker found in the prior library")
        prior_map=priors_doc.get("priors",priors_doc)
        valid_categories=set(prior_map)
        qwen["category_by_object"]={str(k):str(v) for k,v in qwen.get("category_by_object",{}).items()
            if str(v) in valid_categories}
        evidence=_prior_evidence(objects,qwen) if qwen.get("supporting_object_ids") else []
        furniture_result=estimate_scale(evidence,prior_map,bootstrap_samples=args.bootstrap,
            seed=args.seed,min_objects=args.min_objects,min_categories=args.min_categories)
        furniture_scale=_positive(furniture_result.get("estimated_m_per_vggt_unit"))
        if furniture_scale is not None:
            furniture_candidate={"scale_m_per_vggt_unit":furniture_scale,
                "scale_ci95":furniture_result.get("scale_ci95"),
                "confidence":"medium" if furniture_result.get("status")=="prior_supported_estimate" else "low",
                "status":furniture_result.get("status"),"identifiability":furniture_result.get("identifiability"),
                "scale_source":furniture_result.get("scale_source"),
                "supporting_anchors":furniture_result.get("category_contributions",[]),
                "selected_object_ids":qwen.get("supporting_object_ids",[]),
                "prior_library_sha256":priors_doc.get("source_sha256"),
                "rationale":qwen.get("rationale")}

    fusion=fuse_scale_evidence(room_candidate,furniture_candidate,
        conflict_floor_relative=args.conflict_floor_relative)
    scale=_positive(fusion.get("scale_m_per_vggt_unit"))
    if room_candidate and furniture_candidate:route_family="room_anchor+furniture_prior"
    elif room_candidate:route_family="room_anchor"
    elif furniture_candidate:route_family="furniture_prior"
    else:route_family="relative_only"
    route={"route":route_family,"status":fusion.get("status"),"estimated_m_per_unit":scale,
        "ci95":fusion.get("scale_ci95"),"confidence":fusion.get("confidence","unreliable"),
        "scale_source":route_family,"identifiability":fusion.get("identifiability"),
        "supporting_anchors":{"room":room_candidate.get("supporting_anchors",[]) if room_candidate else [],
                              "furniture":furniture_candidate.get("supporting_anchors",[]) if furniture_candidate else []},
        "room_anchor_candidate":room_candidate,"furniture_prior_candidate":furniture_candidate,
        "fusion_diagnostics":fusion,"qwen_scale_evidence":qwen,
        "room_anchor_inputs":supplied,"floorplan_anchor_audit":anchor_audit,
        "room_config_plan_conflicts":anchor_config_plan_conflicts,
        "room_route_diagnostic":room_route if room_candidate is None or anchor_config_plan_conflicts else None,
        "room_scale_route_file":str(room_route_path) if room_route_path else None,
        "metric_labels_enabled":False,"used_ground_truth":False,"office_measurements_used":False}
    scaled=scale_all_edges(objects,route)
    status=(fusion.get("status") if scale is None else "approximate_metric_estimate")
    metric_prediction={"room_id":prediction.get("room_id"),"room_type":prediction.get("room_type"),
        "protocol_id":"GeoFactor_OfficeBlind_V3_metric_scale",
        "units":"centers/boxes remain VGGT arbitrary units; estimated L/W/H are metres (approximate, not measured)",
        "room_anchor_inputs":supplied,
        "scale_m_per_vggt_unit":scale,
        "scale_ci95":fusion.get("scale_ci95"),"scale_status":status,
        "scale_confidence":fusion.get("confidence"),"scale_source":route_family,
        "metric_labels_enabled":False,"objects":scaled["objects"],"ground_truth_used":False}
    summary={"schema_version":"1.1","status":status,"route_family":route_family,
        "scale_m_per_vggt_unit":scale,"scale_ci95":fusion.get("scale_ci95"),
        "scale_confidence":fusion.get("confidence"),"identifiability":fusion.get("identifiability"),
        "room_dimensions_m":{key:row.get("value_m") for key,row in supplied.items()},
        "room_anchor_candidate":room_candidate,"furniture_prior_candidate":furniture_candidate,
        "fusion_diagnostics":fusion,"qwen_room_anchor_candidates":qwen.get("room_anchor_candidates",[]),
        "qwen_selected_object_ids":qwen.get("supporting_object_ids",[]),
        "relative_edges_by_axis":scaled["metric_doc"].get("relative_edges_by_axis"),
        "estimated_edges_by_axis":scaled["edge_counts"],"object_count":len(objects),
        "ground_truth_used":False,"metric_labels_enabled":False,
        "note":"Qwen interprets explicit plan text and selects object evidence; room geometry and public priors provide numeric scale candidates; unreliable disagreement yields conflict/abstention."}

    _write(out/"scale_route.json",route)
    _write(out/"predictions_metric.json",metric_prediction)
    _write(out/"object_metric_dimensions.json",scaled["metric_doc"])
    _write(out/"object_axis_segments_metric.json",scaled["segment_doc"])
    _write(out/"scale_fusion_diagnostics.json",fusion)
    _write(out/"room_anchor_candidate.json",room_candidate)
    _write(out/"furniture_prior_candidate.json",furniture_candidate or {"status":"not_identifiable"})
    _write(out/"v3_metric_scale_summary.json",summary)
    viewer_path=viewer_manifest_path=None
    viewer_project_root=getattr(args,"viewer_project_root",None)
    if viewer_project_root is not None:
        viewer_path,viewer_manifest_path=_build_v3_viewer(out/"predictions_metric.json",
            viewer_project_root,out,route)
        summary["viewer_file"]=str(viewer_path)
        summary["viewer_manifest"]=str(viewer_manifest_path)
        _write(out/"v3_metric_scale_summary.json",summary)
    output_files=[out/name for name in ("scale_route.json","predictions_metric.json",
        "object_metric_dimensions.json","object_axis_segments_metric.json","scale_fusion_diagnostics.json",
        "room_anchor_candidate.json","furniture_prior_candidate.json","v3_metric_scale_summary.json")]
    if viewer_path is not None:output_files.append(viewer_path)
    if viewer_manifest_path is not None:output_files.append(viewer_manifest_path)
    generated_config=out/"metric_anchor_config_v3_generated.yaml"
    if generated_config.is_file():output_files.append(generated_config)
    # External room routes are inputs, already captured in input_sha256. Do not
    # list them as generated outputs under the same basename as our route.json.
    if room_route_path is not None and room_route_path.is_file() and out in room_route_path.parents:
        output_files.append(room_route_path)
    inputs={"predictions":_sha256(args.predictions)}
    for key,path in (("room_anchor_config_template",template_path if template_path.is_file() else None),
        ("room_scale_route",args.room_scale_route),("qwen_scale_evidence",args.qwen_scale_evidence),
        ("furniture_priors",args.furniture_priors),
        ("v21_geometry_freeze",(args.v21_root/"FINAL_PREDICTIONS_FROZEN.json") if args.v21_root else None)):
        inputs[key]=_sha256(path) if path is not None and path.is_file() else None
    manifest={"freeze_schema":"GeoFactor OfficeBlind V3 fused metric scale candidate v1",
        "route_family":route_family,"input_sha256":inputs,
        "source_code_sha256":{"run_metric_scale.py":_sha256(Path(__file__).resolve()),
            "metric_fusion.py":_sha256(Path(__file__).with_name("metric_fusion.py"))},
        "ground_truth_used":False,"office_measurements_used":False,
        "files":[{"path":str(path.relative_to(out)) if out in path.parents else path.name,
                  "sha256":_sha256(path),"bytes":path.stat().st_size} for path in output_files]}
    freeze_path=out/"V3_METRIC_PREDICTIONS_FROZEN.json"
    _write(freeze_path,manifest)
    (out/"V3_METRIC_PREDICTIONS_FROZEN.sha256").write_text(
        f"{_sha256(freeze_path)}  {freeze_path.name}\n",encoding="ascii")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Estimate and fuse V3 room-anchor and public furniture-prior scale evidence")
    parser.add_argument("--predictions", type=Path, required=True, help="frozen relative-size predictions JSON")
    parser.add_argument("--out", type=Path, required=True, help="new isolated V3 output directory")
    parser.add_argument("--room-anchor-config", type=Path, default=None)
    parser.add_argument("--room-scale-route", type=Path, default=None, help="output of the existing room_length/room_width/both solver")
    parser.add_argument("--v21-root",type=Path,default=None,help="frozen V2.1/V2.5 geometry root for a fresh room-anchor solve")
    parser.add_argument("--room-wall-config",type=Path,default=None)
    parser.add_argument("--room-length-config",type=Path,default=None)
    parser.add_argument("--v22-source",type=Path,default=None)
    parser.add_argument("--qwen-scale-evidence", type=Path, default=None, help="scale_source and supporting_object_ids; no numeric scale")
    parser.add_argument("--furniture-priors", type=Path, default=None, help="public train-only category size distributions")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-objects", type=int, default=3)
    parser.add_argument("--min-categories", type=int, default=2)
    parser.add_argument("--minimum-qwen-prior-confidence",type=float,default=.35)
    parser.add_argument("--viewer-project-root",type=Path,default=None,
                        help="frozen blind V2.5 project with colored PLY and RGB; viewer runs without evaluator data")
    parser.add_argument("--conflict-floor-relative",type=float,default=0.20,
                        help="minimum relative route disagreement before scale fusion abstains")
    args = parser.parse_args()
    result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
