"""Cross-object spatial relations and support-aware dimension candidates.

Relations are inference-side geometry evidence: projected box overlap plus
camera-depth order proposes occlusion, while user-supplied qualitative support
anchors may produce a separate dimension-completion candidate. Candidate values
never overwrite the frozen V2.5 measurements.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def _sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def _bbox_stats(a:Any,b:Any)->dict|None:
    if not isinstance(a,list) or not isinstance(b,list) or len(a)!=4 or len(b)!=4:return None
    ax0,ay0,ax1,ay1=map(float,a);bx0,by0,bx1,by1=map(float,b)
    aw=max(0.0,ax1-ax0);ah=max(0.0,ay1-ay0);bw=max(0.0,bx1-bx0);bh=max(0.0,by1-by0)
    if min(aw,ah,bw,bh)<=0:return None
    iw=max(0.0,min(ax1,bx1)-max(ax0,bx0));ih=max(0.0,min(ay1,by1)-max(ay0,by0))
    area=iw*ih
    if area<=0:return None
    return {"intersection_area_px":area,"iou":area/(aw*ah+bw*bh-area),
            "fraction_a":area/(aw*ah),"fraction_b":area/(bw*bh)}


def detect_occlusion_candidates(associations:dict)->dict:
    """Find multi-view bbox/depth occlusion even when the two SAM masks do not touch."""
    observations=associations.get("observation_associations",associations.get("observations",[]))
    by_view=defaultdict(list)
    for row in observations:
        if row.get("physical_object_id") and row.get("bbox_px"):
            by_view[row.get("view_id")].append(row)
    evidence=defaultdict(list)
    mask_edges={(x.get("front_observation_id"),x.get("behind_observation_id")):x
                for x in associations.get("occlusion_graph",[])}
    for view,rows in by_view.items():
        for i,a in enumerate(rows):
            for b in rows[i+1:]:
                aid,bid=a["physical_object_id"],b["physical_object_id"]
                if aid==bid:continue
                box=_bbox_stats(a["bbox_px"],b["bbox_px"])
                if not box:continue
                da=a.get("median_depth_camera_vggt_units",a.get("median_depth_camera"))
                db=b.get("median_depth_camera_vggt_units",b.get("median_depth_camera"))
                if da is None or db is None:continue
                da=float(da);db=float(db);separation=abs(da-db)
                min_separation=max(0.02*min(da,db),1e-4)
                if separation<=min_separation:continue
                front,behind=(a,b) if da<db else (b,a)
                pair=mask_edges.get((front["observation_id"],behind["observation_id"]))
                behind_is_a=behind is a
                evidence[(front["physical_object_id"],behind["physical_object_id"])].append({
                    "view_id":view,"front_observation_id":front["observation_id"],
                    "behind_observation_id":behind["observation_id"],
                    "front_category":front.get("category"),"behind_category":behind.get("category"),
                    "bbox_overlap_iou":box["iou"],
                    "bbox_overlap_fraction_of_behind":box["fraction_a"] if behind_is_a else box["fraction_b"],
                    "camera_depth_front_vggt":min(da,db),"camera_depth_behind_vggt":max(da,db),
                    "camera_depth_separation_vggt":separation,
                    "qwen_visibility_front":front.get("visible"),"qwen_visibility_behind":behind.get("visible"),
                    "bbox_touches_frame_front":front.get("truncated"),
                    "bbox_touches_frame_behind":behind.get("truncated"),
                    "sam_mask_boundary_contact":pair is not None,
                    "sam_mask_boundary_contact_ratio":pair.get("mask_boundary_contact_ratio") if pair else None})
    relations=[]
    for (front,behind),views in sorted(evidence.items()):
        view_ids=sorted({x["view_id"] for x in views})
        relations.append({"relation_id":f"REL_OCC_{len(relations)+1:04d}","relation":"occluded_by_candidate","front_object_id":front,
                         "behind_object_id":behind,"supporting_view_count":len(view_ids),
                         "supporting_views":view_ids,
                         "depth_order_consistency":1.0,
                         "mean_bbox_overlap_fraction_of_behind":sum(x["bbox_overlap_fraction_of_behind"] for x in views)/len(views),
                         "mask_contact_view_count":sum(x["sam_mask_boundary_contact"] for x in views),
                         "evidence":"2D Qwen bbox overlap plus consistent camera-depth order; mask-boundary contact is recorded separately",
                         "status":"multi_view_candidate" if len(view_ids)>=2 else "single_view_candidate",
                         "per_view_evidence":views})
    # Carry forward the project's existing 3D contact/support candidates. They
    # are evidence records, not accepted facts, and remain tagged as candidates.
    for index,row in enumerate(associations.get("spatial_relations",[]),start=1):
        relations.append({"relation_id":row.get("relation_id",f"REL_SPATIAL_{index:04d}"),
            "relation":row.get("relation"),"subject_object_id":row.get("object_a"),
            "object_id":row.get("object_b"),"status":"existing_geometry_candidate" if "candidate" in str(row.get("relation")) else "existing_geometry_diagnostic",
            "surface_nn_distance_vggt_units":row.get("surface_nn_distance"),
            "top_extent_delta_vggt_units":row.get("top_extent_delta"),
            "threshold_vggt_units":row.get("threshold"),"evidence":row.get("evidence"),
            "source":"V2.5 association spatial_relations","ground_truth_used":False})
    objects=associations.get("objects",[])
    # Geometry-only pair cues provide a common substrate for contact, stacking,
    # adjacency and alignment reasoning across every object pair. Thresholds
    # come from the objects' reported extent uncertainty; these are candidates.
    for i,a in enumerate(objects):
        ca=a.get("center");ea=a.get("observed_extent") or {};ya=float(a.get("yaw_rad",a.get("yaw",0.0)) or 0.0)
        if not isinstance(ca,list) or len(ca)!=3 or not all(ea.get(k) is not None for k in ("L","W","H")):continue
        da=a.get("dimensions") or {};sig_a=[]
        for axis in ("L","W","H"):
            sig_a.append(float((da.get(axis) or {}).get("uncertainty",0.0) or 0.0))
        ax=0.5*(abs(math.cos(ya))*float(ea["L"])+abs(math.sin(ya))*float(ea["W"]))
        ay=0.5*(abs(math.sin(ya))*float(ea["L"])+abs(math.cos(ya))*float(ea["W"]))
        ah=0.5*float(ea["H"])
        for b in objects[i+1:]:
            cb=b.get("center");eb=b.get("observed_extent") or {};yb=float(b.get("yaw_rad",b.get("yaw",0.0)) or 0.0)
            if not isinstance(cb,list) or len(cb)!=3 or not all(eb.get(k) is not None for k in ("L","W","H")):continue
            if a.get("physical_object_id")==b.get("physical_object_id"):continue
            db=b.get("dimensions") or {};sig_b=[float((db.get(k) or {}).get("uncertainty",0.0) or 0.0) for k in ("L","W","H")]
            bx=0.5*(abs(math.cos(yb))*float(eb["L"])+abs(math.sin(yb))*float(eb["W"]))
            by=0.5*(abs(math.sin(yb))*float(eb["L"])+abs(math.cos(yb))*float(eb["W"]))
            bh=0.5*float(eb["H"])
            gaps=[max(0.0,abs(float(ca[k])-float(cb[k]))-(half_a+half_b)) for k,(half_a,half_b) in enumerate(((ax,bx),(ay,by),(ah,bh)))]
            tolerance=[3.0*((sig_a[k]**2+sig_b[k]**2)**0.5) for k in range(3)]
            oid_a=a.get("physical_object_id");oid_b=b.get("physical_object_id")
            shared_obs=sorted(set(a.get("observation_ids",[]))|set(b.get("observation_ids",[])))
            def add_geom(relation:str,subject:str,obj:str,axis:str,gap:float,tol:float)->None:
                relations.append({"relation_id":f"REL_GEOM_{len(relations)+1:04d}","relation":relation,
                    "subject_object_id":subject,"object_id":obj,"status":"uncertainty_bounded_candidate",
                    "axis":axis,"observed_surface_gap_vggt_units":gap,
                    "combined_3sigma_tolerance_vggt_units":tol,
                    "evidence_observation_ids":shared_obs,
                    "evidence":"overlap/separation of observed OBB bounds; tolerance from reported extent uncertainty",
                    "scope_warning":"observed-surface boxes may be incomplete; candidate relation only",
                    "ground_truth_used":False})
            xy_overlap=(gaps[0]==0.0 and gaps[1]==0.0)
            if xy_overlap:
                if gaps[2]<=tolerance[2]:
                    if float(ca[2])>float(cb[2]):add_geom("rests_on_candidate",oid_a,oid_b,"H",gaps[2],tolerance[2])
                    elif float(cb[2])>float(ca[2]):add_geom("rests_on_candidate",oid_b,oid_a,"H",gaps[2],tolerance[2])
                elif float(ca[2])>float(cb[2]):add_geom("above_candidate",oid_a,oid_b,"H",gaps[2],tolerance[2])
                else:add_geom("above_candidate",oid_b,oid_a,"H",gaps[2],tolerance[2])
            if sum(gaps)<=sum(tolerance) and sum(gaps)>0:
                add_geom("contact_or_adjacent_candidate",oid_a,oid_b,"LWH",sum(gaps),sum(tolerance))
    return {"schema_version":"1.1","relations":relations,
            "relation_families":["multi_view_occlusion","support_and_stacking","contact_and_adjacency","relative_vertical_order"],
            "ground_truth_used":False}


def _candidate_for_support(object_id:str,anchor:dict,objects:dict[str,dict],
                           relations:dict,room_frame:dict,scale_route:dict)->dict|None:
    obj=objects.get(object_id)
    if not obj:return None
    support_surface=anchor.get("support_surface")
    if anchor.get("support_relation_confirmed") is not True:return None
    if support_surface=="room_floor":
        if room_frame.get("status")!="candidate_floor_aligned":return None
        support_z=float(room_frame.get("floor_z_vggt_units",room_frame.get("floor_z",0.0)))
        support_label="room_floor"
    elif support_surface=="object_top":
        support_object=objects.get(anchor.get("support_object_id"))
        support_center=support_object.get("center") if support_object else None
        support_height=(support_object.get("observed_extent") or {}).get("H") if support_object else None
        if not isinstance(support_center,list) or len(support_center)!=3 or support_height is None:return None
        support_z=float(support_center[2])+0.5*float(support_height)
        support_label=f"top_of:{anchor.get('support_object_id')}"
    else:return None
    center=obj.get("center")
    extent=(obj.get("observed_extent") or {}).get("H")
    if not isinstance(center,list) or len(center)!=3 or extent is None:return None
    floor_z=support_z
    bottom=float(center[2])-0.5*float(extent)
    top=float(center[2])+0.5*float(extent)
    height=max(0.0,top-floor_z)
    hidden=max(0.0,bottom-floor_z)
    candidate_center_z=0.5*(top+floor_z)
    scale=scale_route.get("estimated_m_per_unit")
    scale=float(scale) if scale is not None and float(scale)>0 else None
    required_occluder=anchor.get("occluder_object_id")
    relations_for_object=[r for r in relations.get("relations",[])
                          if r.get("behind_object_id")==object_id and r.get("status")=="multi_view_candidate"
                          and (required_occluder is None or r.get("front_object_id")==required_occluder)]
    if required_occluder is not None and not relations_for_object:return None
    occluders=[]
    additive_decompositions=[]
    for rel in relations_for_object:
        occluder=objects.get(rel["front_object_id"])
        occ_extent=(occluder.get("observed_extent") or {}).get("H") if occluder else None
        occ_center=occluder.get("center") if occluder else None
        occ_bottom=(float(occ_center[2])-0.5*float(occ_extent)) if occ_center and occ_extent is not None else None
        occ_top=(float(occ_center[2])+0.5*float(occ_extent)) if occ_center and occ_extent is not None else None
        decomposition=None
        if occ_bottom is not None and occ_top is not None and bottom<=occ_top<=top:
            # The sofa's full height can overlap the cabinet span already
            # present in the point cloud. Add only a non-overlapping segment.
            visible_above_occluder=max(0.0,top-occ_top)
            occluder_base_to_floor=occ_bottom-floor_z
            decomposed_height=visible_above_occluder+float(occ_extent)+occluder_base_to_floor
            decomposition={"visible_subject_segment_above_occluder_top_vggt_units":visible_above_occluder,
                           "occluder_observed_height_vggt_units":float(occ_extent),
                           "occluder_base_to_floor_offset_vggt_units":occluder_base_to_floor,
                           "sum_vggt_units":decomposed_height,
                           "residual_vs_floor_to_cabinet_top_vggt_units":decomposed_height-height,
                           "interpretation":"visible upper segment + occluder height + measured occluder-base/support-plane offset",
                           "valid_vertical_order":True}
            additive_decompositions.append(decomposition)
        occluders.append({"physical_object_id":rel["front_object_id"],
                          "relation_supporting_views":rel["supporting_views"],
                          "relation_view_count":rel["supporting_view_count"],
                          "observed_height_vggt_units":occ_extent,
                          "bottom_z_vggt_units":occ_bottom,
                          "top_z_vggt_units":occ_top,
                          "occluder_top_covers_visible_object_bottom":bool(occ_top is not None and occ_top>=bottom),
                          "additive_decomposition":decomposition})
    current=(obj.get("estimated_dimensions_m") or {}).get("H")
    naive_full_occluder_addition=(float(extent)+float(occluders[0]["observed_height_vggt_units"])
                                  if occluders and occluders[0]["observed_height_vggt_units"] is not None else None)
    return {"physical_object_id":object_id,"axis":"H",
            "status":"support_aware_dimension_completion_candidate_not_promoted",
            "support_surface":support_label,"support_relation_source":anchor.get("source"),
            "support_relation_note":anchor.get("note"),
            "support_z_vggt_units":floor_z,
            "observed_h_span_vggt_units":float(extent),
            "observed_bottom_z_vggt_units":bottom,"observed_top_z_vggt_units":top,
            "candidate_center_z_vggt_units":candidate_center_z,
            "center_z_delta_vggt_units":candidate_center_z-float(center[2]),
            "hidden_lower_extent_candidate_vggt_units":hidden,
            "support_to_top_height_candidate_vggt_units":height,
            "current_observed_extent_H_m":current,
            "support_to_top_height_candidate_m":height*scale if scale else None,
            "added_hidden_lower_extent_candidate_m":hidden*scale if scale else None,
            "naive_add_full_occluder_height_vggt_units":naive_full_occluder_addition,
            "naive_add_full_occluder_height_m":naive_full_occluder_addition*scale if scale and naive_full_occluder_addition is not None else None,
            "relation_additive_decompositions":additive_decompositions,
            "occluders":occluders,
            "relation_evidence_count":sum(x["relation_view_count"] for x in occluders),
            "scale_confidence":scale_route.get("confidence","low"),
            "floor_frame_status":room_frame.get("status") if support_surface=="room_floor" else None,
            "floor_plane_inlier_fraction":room_frame.get("inlier_fraction") if support_surface=="room_floor" else None,
            "floor_plane_residual_p95_vggt_units":room_frame.get("plane_residual_p95_vggt_units",room_frame.get("plane_residual_p95")) if support_surface=="room_floor" else None,
            "formula":"candidate H = observed top z - confirmed support-plane z; with an occluder, decompose as visible object above occluder top + occluder height + measured occluder-base/support-plane offset",
            "sofa_height_is_not_added_wholesale":True,
            "reason":"the occluder's height may overlap the already observed object span. Add only the missing interval and preserve the measured occluder-base/support-plane offset.",
            "used_ground_truth":False}


def assess_dimension_completeness(prediction:dict,relation_doc:dict,candidates:list[dict])->dict:
    """Let relation evidence gate completeness claims for every object/axis."""
    candidate_ids={x.get("physical_object_id") for x in candidates
                   if x.get("support_to_top_height_candidate_m") is not None}
    relations=relation_doc.get("relations",[]);objects=[]
    for obj in prediction.get("objects",[]):
        oid=obj.get("physical_object_id")
        occlusions=[r for r in relations if r.get("behind_object_id")==oid
                    and r.get("status")=="multi_view_candidate"]
        support=[r for r in relations if r.get("subject_object_id")==oid
                 and ("support" in str(r.get("relation")) or "rests_on" in str(r.get("relation")))]
        contact=[r for r in relations if oid in (r.get("subject_object_id"),r.get("object_id"))
                 and any(tag in str(r.get("relation")) for tag in ("contact","adjacent","rests_on"))]
        axis_records={}
        for axis in ("L","W","H"):
            evidence=occlusions+support+contact
            if axis=="H" and oid in candidate_ids:
                status="support_completion_candidate_available_not_promoted"
            elif occlusions:
                status="possible_partial_extent_due_to_occlusion"
            elif support or contact:
                status="support_contact_or_stacking_candidate_needs_validation"
            else:
                status="no_relation_based_completeness_claim"
            axis_records[axis]={"status":status,
                "completeness_claim":"not_established_by_relations_alone",
                "support_completion_candidate_available":axis=="H" and oid in candidate_ids,
                "occlusion_evidence_count":len(occlusions),
                "support_or_stacking_evidence_count":len(support),
                "contact_or_adjacency_evidence_count":len(contact),
                "supporting_relation_ids":sorted({r.get("relation_id") for r in evidence if r.get("relation_id")}),
                "base_scope_confidence":(obj.get("dimension_scope_confidence") or {}).get(axis)
                    if isinstance(obj.get("dimension_scope_confidence"),dict) else None,
                "warning":"relationship cues flag completeness risks; they do not prove that all object surfaces were reconstructed"}
        objects.append({"physical_object_id":oid,"dimensions":axis_records})
    return {"schema_version":"1.0","objects":objects,"ground_truth_used":False}


def generate(run_root:Path,relation_config_path:Path,project_root:Path,
             output_dir:Path|None=None)->dict:
    run_root=run_root.resolve();project_root=project_root.resolve()
    output_dir=(output_dir or run_root/"interaction_analysis").resolve()
    if output_dir.exists():raise FileExistsError(f"refusing to overwrite interaction output: {output_dir}")
    base_freeze=run_root/"FINAL_PREDICTIONS_FROZEN.json"
    base_sha_file=run_root/"FINAL_PREDICTIONS_FROZEN.sha256"
    if not base_freeze.is_file() or not base_sha_file.is_file():
        raise RuntimeError("interaction analysis requires a frozen base V2.5 prediction")
    base_sha=base_sha_file.read_text(encoding="ascii").split()[0]
    if _sha256(base_freeze)!=base_sha:raise RuntimeError("base V2.5 prediction freeze checksum does not verify")
    freeze_doc=json.loads(base_freeze.read_text(encoding="utf-8"))
    predictions_path=run_root/"predictions_v2_5.json"
    associations_path=run_root/"instance_associations.json"
    if not predictions_path.is_file() or not associations_path.is_file():
        raise FileNotFoundError("frozen V2.5 predictions/associations are required")
    frozen_inputs={Path(x.get("relative_path",x.get("path",""))).name:x.get("sha256")
                   for x in freeze_doc.get("prediction_files",freeze_doc.get("files",[]))}
    for source_path in (predictions_path,associations_path):
        expected=frozen_inputs.get(source_path.name)
        if not expected:raise RuntimeError(f"base freeze does not record required input {source_path.name}")
        if _sha256(source_path)!=expected:raise RuntimeError(f"frozen input checksum does not verify: {source_path.name}")
    config=json.loads(relation_config_path.read_text(encoding="utf-8")) if relation_config_path.is_file() else {}
    prediction=json.loads(predictions_path.read_text(encoding="utf-8"));associations=json.loads(associations_path.read_text(encoding="utf-8"))
    room_frame_path=run_root/"room_frame.json"
    if not room_frame_path.is_file():room_frame_path=project_root/"room_frame.json"
    if not room_frame_path.is_file():room_frame_path=project_root/"geometry_room_frame.json"
    room_frame=json.loads(room_frame_path.read_text(encoding="utf-8"))
    scale_route=json.loads((run_root/"scale_route.json").read_text(encoding="utf-8"))
    source_paths={"predictions_v2_5.json":predictions_path,"instance_associations.json":associations_path,
                  "scale_route.json":run_root/"scale_route.json","room_frame.json":room_frame_path}
    if relation_config_path.is_file():source_paths["relation_config"]=relation_config_path
    source_hashes={name:_sha256(path) for name,path in source_paths.items()}
    relation_doc=detect_occlusion_candidates(associations)
    object_map={o["physical_object_id"]:o for o in prediction.get("objects",[])}
    support_anchors=config.get("support_relations",config.get("floor_support_relations",[]))
    for i,anchor in enumerate(support_anchors,start=1):
        relation_doc["relations"].append({"relation_id":f"REL_USER_SUPPORT_{i:03d}",
            "relation":"supported_by_user_confirmed","subject_object_id":anchor.get("physical_object_id"),
            "object_id":anchor.get("support_object_id") if anchor.get("support_surface")=="object_top" else "room_floor",
            "status":"user_confirmed_qualitative","source":anchor.get("source"),"note":anchor.get("note"),
            "ground_truth_used":False})
    candidates=[]
    for anchor in support_anchors:
        candidate=_candidate_for_support(anchor.get("physical_object_id"),anchor,object_map,
                                         relation_doc,room_frame,scale_route)
        if candidate:candidates.append(candidate)
    candidate_by_id={x["physical_object_id"]:x for x in candidates}
    completeness=assess_dimension_completeness(prediction,relation_doc,candidates)
    completeness_by_id={x["physical_object_id"]:x["dimensions"] for x in completeness["objects"]}
    interaction_prediction=copy.deepcopy(prediction)
    for obj in interaction_prediction.get("objects",[]):
        obj["scene_relation_completeness"]=completeness_by_id.get(obj.get("physical_object_id"),{})
        cand=candidate_by_id.get(obj.get("physical_object_id"))
        if cand:
            obj["interaction_base_geometry"]={"center_vggt_units":copy.deepcopy(obj.get("center")),
                "observed_extent_vggt_units":copy.deepcopy(obj.get("observed_extent")),
                "estimated_dimensions_m":copy.deepcopy(obj.get("estimated_dimensions_m",{}))}
            obj["interaction_base_estimated_dimensions_m"]=copy.deepcopy(obj.get("estimated_dimensions_m",{}))
            candidate_height=cand.get("support_to_top_height_candidate_m")
            candidate_extent=float(cand["support_to_top_height_candidate_vggt_units"])
            candidate_center=list(obj["center"])
            candidate_center[2]=float(cand["candidate_center_z_vggt_units"])
            obj["center"]=candidate_center
            obj["center_x"],obj["center_y"],obj["center_z"]=candidate_center
            obj.setdefault("observed_extent",{})["H"]=candidate_extent
            obj.setdefault("dimensions",{}).setdefault("H",{})["observed_extent_relative"]=candidate_extent
            if isinstance(obj.get("relative_dimensions"),dict) and isinstance(obj["relative_dimensions"].get("H"),dict):
                obj["relative_dimensions"]["H"]["value"]=candidate_extent
                obj["relative_dimensions"]["H"]["unit"]="VGGT units"
            for segment in obj.get("axis_segments",[]):
                if segment.get("axis")=="H":
                    a,b=segment.get("relative_endpoints_vggt_units",[None,None])
                    if isinstance(a,list) and isinstance(b,list) and len(a)==3 and len(b)==3:
                        a=list(a);b=list(b);a[2]=float(cand["support_z_vggt_units"]);b[2]=float(cand["observed_top_z_vggt_units"])
                        segment["relative_endpoints_vggt_units"]=[a,b]
                        segment["relative_length_vggt_units"]=candidate_extent
                        if candidate_height is not None:segment["estimated_length_m"]=candidate_height
            obj["interaction_adjusted_dimensions_m_candidate"]={"H":candidate_height}
            obj["interaction_adjusted_center_vggt_units_candidate"]=candidate_center
            # Only the separate candidate Viewer uses this replacement. The
            # original run directory and its frozen prediction are untouched.
            if candidate_height is not None:
                obj.setdefault("estimated_dimensions_m",{})["H"]=candidate_height
            obj["interaction_adjustment_status"]=cand["status"]
            obj["interaction_adjustment_source"]=cand["support_relation_source"]
    interaction_prediction["metric_label_status"]="interaction-reasoning candidate only; base V2.5 freeze unchanged"
    output_dir.mkdir(parents=True,exist_ok=False)
    relation_doc.update({"source_prediction_freeze_sha256":base_sha,
                         "relation_config_sha256":_sha256(relation_config_path) if relation_config_path.is_file() else None})
    (output_dir/"scene_relations.json").write_text(json.dumps(relation_doc,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (output_dir/"interaction_dimension_candidates.json").write_text(json.dumps({"schema_version":"1.0","candidates":candidates,
        "ground_truth_used":False,"base_prediction_freeze_sha256":base_sha},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (output_dir/"dimension_completeness.json").write_text(json.dumps(completeness,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    valid_observation_ids={x.get("observation_id") for x in associations.get("observation_associations",[])}
    reasoner_objects=[]
    for obj in prediction.get("objects",[]):
        reasoner_objects.append({"physical_object_id":obj.get("physical_object_id"),"category":obj.get("category"),
            "center_vggt_units":obj.get("center"),"yaw_rad":obj.get("yaw_rad",obj.get("yaw")),
            "observed_extent_vggt_units":obj.get("observed_extent"),
            "estimated_dimensions_m":obj.get("estimated_dimensions_m"),
            "source_observation_ids":[x for x in obj.get("observation_ids",[]) if x in valid_observation_ids]})
    reasoner_request={"schema_version":"1.0","status":"ready_for_optional_qwen_review_not_called",
        "task":"Review scene relations and return evidence-backed candidate relation/position/yaw corrections.",
        "units":{"positions":"VGGT units","yaw":"radians","metric_dimensions":"approximate metres; current scale confidence is low"},
        "base_prediction_freeze_sha256":base_sha,"objects":reasoner_objects,
        "observed_relations":relation_doc.get("relations",[]),"dimension_completion_candidates":candidates,
        "dimension_completeness":completeness,
        "response_contract":{"relations":[{"subject_object_id":"existing object ID","relation":"occluded_by|supported_by|rests_on|touching|adjacent_to|parallel_to|perpendicular_to|in_front_of|behind|above|below|inside|contains","object_id":"existing object ID or room_floor","confidence":"0..1","evidence_observation_ids":["IDs from objects[].source_observation_ids"],"rationale":"short visual cue"}],
            "object_visibility":[{"physical_object_id":"existing object ID","state":"full|partial|occluded|unknown","hidden_part":"top|bottom|left|right|back|none|unknown"}],
            "missed_instance_candidates":[{"category":"allowed category","bbox_2d":[0,0,0,0],"confidence":"0..1","visual_description":"short text"}]},
        "guardrails":["Never modify the frozen base predictions.","Qwen may report semantic relations, visibility and missed 2D detection candidates; it must not output metric dimensions or 3D pose numbers.","Do not invent object IDs, observations, room dimensions, or furniture dimensions.","Only the physical geometry optimizer may compute numeric position, orientation and box corrections; every proposal remains a separate candidate."],
        "ground_truth_used":False}
    (output_dir/"scene_relation_reasoner_request.json").write_text(json.dumps(reasoner_request,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    candidate_prediction_path=output_dir/"predictions_v2_5_interaction_candidate.json"
    candidate_prediction_path.write_text(json.dumps(interaction_prediction,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    from build_file_viewer import build as build_viewer
    viewer_path=output_dir/"viewer_v25_interaction_candidate.html"
    viewer_manifest_path=output_dir/"viewer_v25_interaction_candidate_manifest.json"
    viewer_manifest=build_viewer(viewer_path,viewer_manifest_path,candidate_prediction_path,project_root)
    banner='<aside style="position:sticky;top:64px;z-index:20;margin:10px;padding:12px 16px;border:1px solid #d29b39;border-radius:10px;background:#332710;color:#ffe2a0;font:600 14px/1.5 system-ui">物体关系与交互候选视图：3D 框显示已通过关系证据门控的候选尺寸及中心位置；二维照片投影仍对应 V2.5 基线。其他对象保留基线。候选未写回冻结预测，米制尺度置信度仍按原结果显示。</aside>'
    viewer_html=viewer_path.read_text(encoding="utf-8").replace("<body>","<body>"+banner,1)
    viewer_path.write_text(viewer_html,encoding="utf-8")
    viewer_manifest["viewer_sha256"]=_sha256(viewer_path)
    viewer_manifest_path.write_text(json.dumps(viewer_manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze_files=[output_dir/name for name in ("scene_relations.json","interaction_dimension_candidates.json","dimension_completeness.json","scene_relation_reasoner_request.json",
                   "predictions_v2_5_interaction_candidate.json","viewer_v25_interaction_candidate.html",
                   "viewer_v25_interaction_candidate_manifest.json")]
    source_code_paths={"scene_relations.py":Path(__file__).resolve(),
                       "scene_relation_reasoner.py":Path(__file__).resolve().with_name("scene_relation_reasoner.py"),
                       "scene_physics_optimizer.py":Path(__file__).resolve().with_name("scene_physics_optimizer.py"),
                       "scene_relation_qwen_worker.py":Path(__file__).resolve().parent/"model_workers"/"scene_relation_qwen_worker.py"}
    manifest={"freeze_schema":"GeoFactor OfficeBlind V2.5 interaction candidate freeze v1",
        "frozen_at_utc":"2026-12-04","base_prediction_freeze_sha256":base_sha,
        "relation_config_sha256":_sha256(relation_config_path) if relation_config_path.is_file() else None,
        "source_input_sha256":source_hashes,
        "source_code_sha256":{name:_sha256(path) for name,path in source_code_paths.items() if path.is_file()},
        "ground_truth_used":False,"candidate_dimensions_promoted_to_base_predictions":False,
        "files":[{"path":p.name,"bytes":p.stat().st_size,"sha256":_sha256(p)} for p in freeze_files],
        "relation_count":len(relation_doc.get("relations",[])),"dimension_candidate_count":len(candidates),
        "viewer_sha256":viewer_manifest.get("viewer_sha256")}
    freeze_path=output_dir/"INTERACTION_CANDIDATES_FROZEN.json"
    freeze_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (output_dir/"INTERACTION_CANDIDATES_FROZEN.sha256").write_text(
        f"{_sha256(freeze_path)}  INTERACTION_CANDIDATES_FROZEN.json\n",encoding="ascii")
    if _sha256(base_freeze)!=base_sha:raise RuntimeError("base V2.5 freeze changed during interaction analysis")
    if any(_sha256(path)!=source_hashes[name] for name,path in source_paths.items()):
        raise RuntimeError("an interaction-analysis source input changed during processing")
    return {"status":"FROZEN_INTERACTION_CANDIDATES","relation_count":len(relation_doc.get("relations",[])),
            "dimension_candidate_count":len(candidates),"candidate_viewer":str(viewer_path),
            "candidate_freeze_sha256":_sha256(freeze_path)}


def main()->int:
    ap=argparse.ArgumentParser(description="Audit cross-object occlusion/support relations and emit separate dimension candidates")
    ap.add_argument("--run-root",type=Path,required=True)
    ap.add_argument("--project-root",type=Path,required=True)
    ap.add_argument("--relation-config",type=Path,required=True)
    ap.add_argument("--out",type=Path,default=None)
    args=ap.parse_args()
    print(json.dumps(generate(args.run_root,args.relation_config,args.project_root,args.out),ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
