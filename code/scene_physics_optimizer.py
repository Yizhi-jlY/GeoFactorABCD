"""Robust pose/box optimization from validated scene relations.

Qwen supplies qualitative constraints; this module computes candidate geometry
from the frozen V2.5 scene, observed dimensions and explicit physical factors.
It never changes the base prediction and never treats model confidence as a
metric measurement.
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

import numpy as np
from scipy.optimize import least_squares


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _wrap_pi(value: float) -> float:
    return (float(value) + math.pi / 2) % math.pi - math.pi / 2


def _extents(obj: dict) -> np.ndarray:
    ext = obj.get("observed_extent") or {}
    return np.asarray([ext.get(k) for k in ("L", "W", "H")], dtype=float)


def _sat_signed_gap(a: dict, b: dict, pose_a: np.ndarray, pose_b: np.ndarray) -> float:
    """Signed separating-axis distance for two z-up yaw-only cuboids."""
    ea, eb = _extents(a), _extents(b)
    ya, yb = float(pose_a[3]), float(pose_b[3])
    axes = [np.array([math.cos(ya), math.sin(ya), 0.0]),
            np.array([-math.sin(ya), math.cos(ya), 0.0]),
            np.array([math.cos(yb), math.sin(yb), 0.0]),
            np.array([-math.sin(yb), math.cos(yb), 0.0]),
            np.array([0.0, 0.0, 1.0])]
    d = pose_b[:3] - pose_a[:3]
    gaps = []
    for axis in axes:
        ra = 0.5 * (abs(float(axis @ axes[0])) * ea[0] + abs(float(axis @ axes[1])) * ea[1]
                    + abs(axis[2]) * ea[2])
        rb = 0.5 * (abs(float(axis @ axes[2])) * eb[0] + abs(float(axis @ axes[3])) * eb[1]
                    + abs(axis[2]) * eb[2])
        gaps.append(abs(float(d @ axis)) - ra - rb)
    return max(gaps)


def _relation_residual(rel: dict, poses: dict[str, np.ndarray], objects: dict[str, dict],
                       room_frame: dict, cfg: dict,
                       camera_poses: dict[str,dict] | None=None) -> float | None:
    subject = rel.get("subject_object_id")
    target = rel.get("object_id")
    if subject not in poses:
        return None
    a = poses[subject]
    ea = _extents(objects[subject])
    kind = rel.get("relation")
    if kind == "supported_by":
        if target == "room_floor":
            support_z = float(room_frame.get("floor_z_vggt_units",room_frame.get("floor_z",0.0)))
        elif target in poses:
            eb = _extents(objects[target]); b = poses[target]
            support_z = b[2] + 0.5 * eb[2]
        else:
            return None
        return (a[2] - 0.5 * ea[2] - support_z) / float(cfg["sigma_support_vggt_units"])
    if kind == "rests_on":
        if target not in poses:
            return None
        eb = _extents(objects[target]); b = poses[target]
        return (a[2] - 0.5*ea[2] - b[2] - 0.5*eb[2]) / float(cfg["sigma_support_vggt_units"])
    if kind in {"parallel_to", "perpendicular_to"}:
        if target not in poses:
            return None
        wanted = 0.0 if kind == "parallel_to" else math.pi/2
        return _wrap_pi(a[3] - poses[target][3] - wanted) / math.radians(float(cfg["sigma_yaw_relation_deg"]))
    if kind in {"touching", "adjacent_to"}:
        if target not in poses:
            return None
        gap = _sat_signed_gap(objects[subject], objects[target], a, poses[target])
        sigma = float(cfg["sigma_contact_vggt_units"])
        if kind == "adjacent_to":
            too_far=max(0.0,gap-float(cfg["adjacent_max_gap_vggt_units"]))
            penetrating=max(0.0,-gap)
            return math.hypot(too_far,penetrating) / sigma
        return gap / sigma
    if kind in {"above", "below"}:
        if target not in poses:
            return None
        eb = _extents(objects[target]); b = poses[target]
        gap = a[2]-0.5*ea[2]-(b[2]+0.5*eb[2])
        if kind == "above":
            return min(gap,0.0) / float(cfg["sigma_support_vggt_units"])
        return max(gap,0.0) / float(cfg["sigma_support_vggt_units"])
    if kind in {"occluded_by","in_front_of","behind"}:
        pose=(camera_poses or {}).get(rel.get("view_id"))
        if pose is None or target not in poses:return None
        ext=np.asarray(pose.get("ext_world_to_camera_room"),dtype=float)
        if ext.shape!=(3,4):return None
        depth_a=float((ext[:,:3]@a[:3]+ext[:,3])[2])
        depth_b=float((ext[:,:3]@poses[target][:3]+ext[:,3])[2])
        # For occluded_by/behind, subject is the farther object; in_front_of
        # reverses the order. This is camera-space depth, not room-axis left/right.
        delta=(depth_a-depth_b) if kind in {"occluded_by","behind"} else (depth_b-depth_a)
        return max(float(cfg["min_camera_depth_order_vggt_units"])-delta,0.0)/float(cfg["sigma_camera_depth_vggt_units"])
    return None


def _source_group(row: dict) -> str:
    return str(row.get("source_group") or row.get("view_id") or "unknown")


def _relations_for_solve(request: dict, scene_relations: dict, qwen_response: dict | None,
                         config: dict) -> tuple[list[dict], list[dict], list[str]]:
    user_relations=[]
    for i, anchor in enumerate(config.get("support_relations",config.get("floor_support_relations",[])),1):
        if anchor.get("support_relation_confirmed") is not True:
            continue
        target=anchor.get("support_object_id") if anchor.get("support_surface")=="object_top" else "room_floor"
        relation="rests_on" if target!="room_floor" else "supported_by"
        user_relations.append({"relation_id":f"USER_PHYSICS_{i:03d}",
            "subject_object_id":anchor["physical_object_id"],"relation":relation,"object_id":target,
            "confidence":1.0,"status":"user_confirmed_qualitative","source":"user_config",
            "evidence_observation_ids":[]})
    qwen_relations=[];groups=[]
    if qwen_response:
        from scene_relation_reasoner import validate_response
        valid=validate_response(request,qwen_response)
        if not valid.get("valid"):
            raise ValueError("Qwen relation response invalid: "+"; ".join(valid.get("errors",[])))
        raw_qwen=qwen_response.get("relations",[])
        by_id={o.get("physical_object_id"):o for o in request.get("objects",[])}
        for rel in raw_qwen:
            count=int(rel.get("supporting_view_count",1))
            source_count=int(rel.get("supporting_source_group_count",count))
            confidence=float(rel.get("confidence",0.0))
            if confidence<float(config["min_qwen_relation_confidence"]):continue
            if count<int(config["min_qwen_relation_views"]):continue
            if source_count<int(config["min_qwen_relation_source_groups"]):continue
            qwen_relations.append({**rel,"status":"qwen_multiview_candidate"})
        per_view={x.get("view_id"):x for x in qwen_response.get("per_view",[])}
        for rel in qwen_relations:
            for view_id in rel.get("supporting_views",[]):
                view=per_view.get(view_id)
                if view and view.get("status") in {"done","recovered_from_generation_log"}:
                    groups.append(_source_group(view))
    # Geometry-generated candidates alone do not create solver constraints.
    return user_relations+qwen_relations,qwen_relations,sorted(set(groups))


def _complete_supported_heights(objects: dict[str,dict],relations: list[dict],room_frame: dict,
                                scale_route: dict,cfg: dict)->list[dict]:
    """Complete H to an explicit support plane while preserving the observed top."""
    scale=scale_route.get("estimated_m_per_unit")
    scale=float(scale) if scale is not None and float(scale)>0 else None
    audit=[]
    for rel in relations:
        if rel.get("relation") not in {"supported_by","rests_on"}:continue
        oid=rel.get("subject_object_id");target=rel.get("object_id")
        if oid not in objects:continue
        obj=objects[oid];center=obj.get("center");ext=obj.get("observed_extent") or {}
        if not isinstance(center,list) or len(center)!=3 or ext.get("H") is None:continue
        if target=="room_floor":
            support_z=float(room_frame.get("floor_z_vggt_units",room_frame.get("floor_z",0.0)))
        elif target in objects:
            support_obj=objects[target];sc=support_obj.get("center");se=(support_obj.get("observed_extent") or {}).get("H")
            if not isinstance(sc,list) or len(sc)!=3 or se is None:continue
            support_z=float(sc[2])+0.5*float(se)
        else:continue
        old_h=float(ext["H"]);top=float(center[2])+0.5*old_h
        candidate_h=top-support_z
        if candidate_h<=old_h+float(cfg["support_completion_min_gap_vggt_units"]):
            audit.append({"physical_object_id":oid,"relation_id":rel.get("relation_id"),
                          "status":"no_missing_support_height_detected","old_H_vggt_units":old_h})
            continue
        obj.setdefault("scene_physics_base_geometry",{"center_vggt_units":copy.deepcopy(center),
            "observed_extent_vggt_units":copy.deepcopy(ext),
            "estimated_dimensions_m":copy.deepcopy(obj.get("estimated_dimensions_m",{}))})
        new_center=list(center);new_center[2]=0.5*(top+support_z)
        obj["center"]=new_center;obj["center_x"],obj["center_y"],obj["center_z"]=new_center
        obj.setdefault("observed_extent",{})["H"]=candidate_h
        obj.setdefault("dimensions",{}).setdefault("H",{})["observed_extent_relative"]=candidate_h
        if isinstance(obj.get("relative_dimensions"),dict) and isinstance(obj["relative_dimensions"].get("H"),dict):
            obj["relative_dimensions"]["H"]["value"]=candidate_h
            obj["relative_dimensions"]["H"]["unit"]="VGGT units"
        obj.setdefault("estimated_dimensions_m",{})["H"]=candidate_h*scale if scale else None
        for segment in obj.get("axis_segments",[]):
            if segment.get("axis")!="H":continue
            ends=segment.get("relative_endpoints_vggt_units")
            if isinstance(ends,list) and len(ends)==2 and all(isinstance(x,list) and len(x)==3 for x in ends):
                lo=list(ends[0]);hi=list(ends[1]);lo[2]=support_z;hi[2]=top
                segment["relative_endpoints_vggt_units"]=[lo,hi]
                segment["relative_length_vggt_units"]=candidate_h
                if scale:segment["estimated_length_m"]=candidate_h*scale
        audit.append({"physical_object_id":oid,"relation_id":rel.get("relation_id"),
            "support_object_id":target,"support_z_vggt_units":support_z,
            "preserved_observed_top_z_vggt_units":top,"old_H_vggt_units":old_h,
            "candidate_H_vggt_units":candidate_h,"candidate_H_m":candidate_h*scale if scale else None,
            "center_z_delta_vggt_units":new_center[2]-float(center[2]),
            "status":"support_aware_height_candidate_not_promoted"})
    return audit


def optimize(base_prediction: dict, request: dict, scene_relations: dict,
             room_frame: dict, scale_route: dict, config: dict,
             qwen_response: dict | None = None,
             camera_poses: dict[str,dict] | None=None) -> tuple[dict,dict]:
    objects={o["physical_object_id"]:copy.deepcopy(o) for o in base_prediction.get("objects",[])}
    relations,qwen_accepted,source_groups=_relations_for_solve(request,scene_relations,qwen_response,config)
    support_completion_audit=_complete_supported_heights(objects,relations,room_frame,scale_route,config)
    relation_ids={r.get("relation_id") for r in relations}
    relevant=[r for r in relations if r.get("relation") in {"supported_by","rests_on","parallel_to",
        "perpendicular_to","touching","adjacent_to","above","below","occluded_by","in_front_of","behind"}]
    participating=set()
    for r in relevant:
        if r.get("subject_object_id") in objects:participating.add(r["subject_object_id"])
        if r.get("object_id") in objects:participating.add(r["object_id"])
    id_list=sorted(participating)
    base_poses={oid:np.r_[np.asarray(objects[oid]["center"],float),float(objects[oid].get("yaw_rad",objects[oid].get("yaw",0.0)) or 0.0)]
                for oid in id_list}
    if not id_list or not relevant:
        return copy.deepcopy(base_prediction),{"status":"no_valid_physics_constraints","accepted_relations":[],"rejected_relations":relations}
    x0=np.concatenate([base_poses[oid] for oid in id_list])
    index={oid:4*i for i,oid in enumerate(id_list)}
    max_delta=float(config["max_translation_vggt_units"])
    max_yaw=math.radians(float(config["max_yaw_deg"]))
    lo=x0.copy();hi=x0.copy()
    for oid,j in index.items():
        lo[j:j+3]-=max_delta;hi[j:j+3]+=max_delta
        lo[j+3]-=max_yaw;hi[j+3]+=max_yaw
    prior_center_sigma=float(config["pose_prior_sigma_vggt_units"])
    prior_yaw_sigma=math.radians(float(config["pose_prior_sigma_yaw_deg"]))

    # Build source-disjoint relation sets for fit/guard. Frames from one source
    # video stay in the same group to avoid adjacent video frames leaking across.
    guard_group=source_groups[-1] if len(source_groups)>=2 else None
    fit_relations=[];guard_relations=[]
    if qwen_response and qwen_response.get("per_view"):
        per_view={x.get("view_id"):x for x in qwen_response["per_view"]}
        camera_relative={"occluded_by","in_front_of","behind"}
        for rel in qwen_accepted:
            evidence_views=[(v,per_view.get(v)) for v in rel.get("supporting_views",[])]
            fit_views=[(v,row) for v,row in evidence_views if row and _source_group(row)!=guard_group]
            guard_views=[(v,row) for v,row in evidence_views if row and guard_group and _source_group(row)==guard_group]
            if rel.get("relation") in camera_relative:
                fit_relations.extend({**rel,"view_id":v,"source_group":_source_group(row)} for v,row in fit_views)
                guard_relations.extend({**rel,"view_id":v,"source_group":_source_group(row)} for v,row in guard_views)
            else:
                if fit_views:fit_relations.append({**rel,"source_group":"fit_views"})
                if guard_views:guard_relations.append({**rel,"source_group":guard_group})
    if not fit_relations:
        fit_relations=list(relations)
    if not guard_relations:
        guard_group=None

    def poses_from(x:np.ndarray)->dict[str,np.ndarray]:
        out={oid:p.copy() for oid,p in base_poses.items()}
        for oid,j in index.items():out[oid]=x[j:j+4]
        return out

    def residual_vector(x:np.ndarray, active_relations:list[dict])->np.ndarray:
        poses=poses_from(x);res=[]
        for oid,j in index.items():
            res.extend((x[j:j+3]-base_poses[oid][:3])/prior_center_sigma)
            res.append(_wrap_pi(x[j+3]-base_poses[oid][3])/prior_yaw_sigma)
        for rel in active_relations:
            value=_relation_residual(rel,poses,objects,room_frame,config,camera_poses)
            if value is not None and math.isfinite(float(value)):res.append(float(value))
        return np.asarray(res,dtype=float)

    before_fit=float(np.mean(residual_vector(x0,fit_relations)**2))
    fit_result=least_squares(lambda x:residual_vector(x,fit_relations),x0,bounds=(lo,hi),
        loss="huber",f_scale=float(config["huber_scale"]),max_nfev=int(config["max_nfev"]))
    candidate_x=fit_result.x
    after_fit=float(np.mean(residual_vector(candidate_x,fit_relations)**2))
    before_guard=(float(np.mean(residual_vector(x0,guard_relations)**2)) if guard_relations else None)
    after_guard=(float(np.mean(residual_vector(candidate_x,guard_relations)**2)) if guard_relations else None)
    fit_improved=after_fit<before_fit-float(config["acceptance_epsilon"])
    guard_improved=(guard_relations and after_guard<before_guard-float(config["acceptance_epsilon"]))
    if before_fit<=float(config["acceptance_epsilon"]) and not guard_relations:
        status="candidate_already_satisfies_physics_constraints_not_promoted"
    elif fit_improved and guard_improved:
        status="candidate_fit_and_guard_improved_not_promoted"
    elif fit_improved and not guard_relations:
        status="candidate_guard_unavailable_not_promoted"
    else:
        status="candidate_did_not_pass_relation_guard"
    out=copy.deepcopy(base_prediction)
    out_map={x["physical_object_id"]:x for x in out.get("objects",[])}
    visibility_by_id=defaultdict(list)
    missed_instance_candidates=[]
    if qwen_response:
        for view in qwen_response.get("per_view",[]):
            for item in view.get("object_visibility",[]):
                if item.get("physical_object_id") in out_map:
                    visibility_by_id[item["physical_object_id"]].append(item)
            missed_instance_candidates.extend(view.get("missed_instance_candidates",[]))
    for oid,obj in objects.items():
        if oid in out_map:
            out_map[oid].update(copy.deepcopy(obj))
    for oid,items in visibility_by_id.items():
        target=out_map[oid]
        hidden_counts=defaultdict(int)
        for item in items:
            part=item.get("hidden_part","unknown")
            if item.get("state") in {"partial","occluded"} and part not in {"none","unknown"}:
                hidden_counts[part]+=1
        target["qwen_visual_visibility_audit"]={"observation_count":len(items),
            "state_counts":{state:sum(x.get("state")==state for x in items) for state in ("full","partial","occluded","unknown")},
            "hidden_part_counts":dict(hidden_counts),"source":"per-view Qwen relation review",
            "confidence_is_not_calibrated_probability":True}
        completeness=target.get("scene_relation_completeness")
        if isinstance(completeness,dict):
            if hidden_counts.get("top",0) or hidden_counts.get("bottom",0):
                h=completeness.setdefault("H",{})
                h["status"]="qwen_reports_vertical_occlusion_review_support_factors"
                h["qwen_hidden_top_views"]=hidden_counts.get("top",0)
                h["qwen_hidden_bottom_views"]=hidden_counts.get("bottom",0)
            if any(hidden_counts.get(k,0) for k in ("left","right","back")):
                for axis in ("L","W"):
                    axis_info=completeness.setdefault(axis,{})
                    axis_info["qwen_lateral_occlusion_review_required"]=True
    changes=[]
    for oid,j in index.items():
        obj=out_map[oid];old=base_poses[oid];new=candidate_x[j:j+4]
        delta=np.asarray(new[:3])-old[:3];dyaw=_wrap_pi(new[3]-old[3])
        obj["scene_physics_base_pose"]={"center_vggt_units":old[:3].tolist(),"yaw_rad":float(old[3])}
        obj["center"]=new[:3].tolist();obj["center_x"],obj["center_y"],obj["center_z"]=new[:3].tolist()
        obj["yaw_rad"]=float(new[3]);obj["yaw"]=float(new[3])
        obj["local_axes"]={"L":[float(math.cos(new[3])),float(math.sin(new[3]))],
                           "W":[float(-math.sin(new[3])),float(math.cos(new[3]))],"H":[0.0,0.0,1.0]}
        obj["scene_physics_pose_candidate"]={"center_vggt_units":new[:3].tolist(),"yaw_rad":float(new[3]),
            "delta_center_vggt_units":delta.tolist(),"delta_yaw_deg":math.degrees(dyaw),
            "status":"bounded_unpromoted_candidate"}
        changes.append({"physical_object_id":oid,"delta_center_vggt_units":delta.tolist(),
                        "translation_delta_norm_vggt_units":float(np.linalg.norm(delta)),
                        "delta_yaw_deg":math.degrees(dyaw)})
    out["scene_physics_optimizer_status"]=status
    diagnostics={"status":status,"solver":"scipy.optimize.least_squares; Huber loss",
        "objective_before_fit":before_fit,"objective_after_fit":after_fit,
        "objective_before_guard":before_guard,"objective_after_guard":after_guard,
        "fit_improved":fit_improved,"guard_improved":bool(guard_improved) if guard_relations else None,
        "guard_source_group":guard_group,"fit_relation_count":len(fit_relations),
        "guard_relation_count":len(guard_relations),"accepted_relation_count":len(relevant),
        "candidate_pose_changes":changes,"support_completion_audit":support_completion_audit,
        "qwen_visibility_object_count":len(visibility_by_id),
        "missed_instance_candidates_review_only":missed_instance_candidates,
        "max_translation_vggt_units":max_delta,
        "max_yaw_deg":float(config["max_yaw_deg"]),"scale_confidence":scale_route.get("confidence","low"),
        "relation_records":relations,"ground_truth_used":False,
        "candidate_promoted_to_base":False,
        "note":"Qwen supplies qualitative relations only; numeric pose changes are solved from V2.5 geometry and the configured physical constraints."}
    out["scene_physics_diagnostics"]=diagnostics
    return out,diagnostics


def main() -> int:
    ap=argparse.ArgumentParser(description="Physics-constrained V2.5 scene candidate optimizer")
    ap.add_argument("--request",type=Path,required=True)
    ap.add_argument("--base-prediction",type=Path,required=True,help="support-aware candidate prediction from scene_relations.py")
    ap.add_argument("--base-freeze",type=Path,required=True)
    ap.add_argument("--relation-candidate-freeze",type=Path,required=True)
    ap.add_argument("--scene-relations",type=Path,required=True)
    ap.add_argument("--qwen-response",type=Path,default=None)
    ap.add_argument("--qwen-freeze",type=Path,default=None)
    ap.add_argument("--relation-config",type=Path,required=True)
    ap.add_argument("--room-frame",type=Path,required=True)
    ap.add_argument("--camera-poses",type=Path,required=True)
    ap.add_argument("--scale-route",type=Path,required=True)
    ap.add_argument("--physics-config",type=Path,required=True)
    ap.add_argument("--project-root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(f"refusing to overwrite {args.out}")
    request=json.loads(args.request.read_text(encoding="utf-8"))
    base=json.loads(args.base_prediction.read_text(encoding="utf-8"))
    relations=json.loads(args.scene_relations.read_text(encoding="utf-8"))
    room=json.loads(args.room_frame.read_text(encoding="utf-8"))
    camera_doc=json.loads(args.camera_poses.read_text(encoding="utf-8"))
    camera_poses={x.get("observation_id"):x for x in camera_doc.get("poses",[]) if x.get("observation_id")}
    route=json.loads(args.scale_route.read_text(encoding="utf-8"))
    config=json.loads(args.relation_config.read_text(encoding="utf-8"))
    physics_cfg=json.loads(args.physics_config.read_text(encoding="utf-8"))
    physics_cfg["support_relations"]=config.get("support_relations",config.get("floor_support_relations",[]))
    qwen=json.loads(args.qwen_response.read_text(encoding="utf-8")) if args.qwen_response else None
    base_freeze_sha=_sha256(args.base_freeze)
    if request.get("base_prediction_freeze_sha256")!=base_freeze_sha:
        raise RuntimeError("reasoner request does not match frozen base predictions")
    relation_freeze=json.loads(args.relation_candidate_freeze.read_text(encoding="utf-8"))
    if relation_freeze.get("base_prediction_freeze_sha256")!=base_freeze_sha:
        raise RuntimeError("relation candidate freeze belongs to a different V2.5 base")
    candidate_hashes={Path(x.get("path","")).name:x.get("sha256") for x in relation_freeze.get("files",[])}
    if candidate_hashes.get(args.base_prediction.name)!=_sha256(args.base_prediction):
        raise RuntimeError("support-aware candidate checksum does not match its separate freeze")
    if qwen is not None:
        if args.qwen_freeze is None or not args.qwen_freeze.is_file():
            raise RuntimeError("a separately frozen Qwen response is required")
        qwen_manifest=json.loads(args.qwen_freeze.read_text(encoding="utf-8"))
        qwen_files={Path(x.get("path","")).name:x.get("sha256") for x in qwen_manifest.get("files",[])}
        if qwen_manifest.get("base_prediction_freeze_sha256")!=base_freeze_sha:
            raise RuntimeError("Qwen response belongs to a different base prediction freeze")
        if qwen_files.get(args.qwen_response.name)!=_sha256(args.qwen_response):
            raise RuntimeError("Qwen response checksum does not match its freeze manifest")
    candidate,diag=optimize(base,request,relations,room,route,physics_cfg,qwen,camera_poses)
    out_dir=args.out
    out_dir.mkdir(parents=True,exist_ok=False)
    prediction_path=out_dir/"predictions_v2_5_physics_candidate.json"
    diagnostic_path=out_dir/"scene_physics_diagnostics.json"
    prediction_path.write_text(json.dumps(candidate,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    diagnostic_path.write_text(json.dumps(diag,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    from build_file_viewer import build as build_viewer
    viewer_path=out_dir/"viewer_v25_physics_candidate.html"
    viewer_manifest_path=out_dir/"viewer_v25_physics_candidate_manifest.json"
    viewer_manifest=build_viewer(viewer_path,viewer_manifest_path,prediction_path,args.project_root)
    banner='<aside style="position:sticky;top:64px;z-index:20;margin:10px;padding:12px 16px;border:1px solid #d29b39;border-radius:10px;background:#332710;color:#ffe2a0;font:600 14px/1.5 system-ui">物理约束候选视图：3D 框/中心/朝向来自独立物理求解候选；二维照片投影仍对应 V2.5 基线。米制数值是 approximate estimate，冻结基线未修改。</aside>'
    viewer_path.write_text(viewer_path.read_text(encoding="utf-8").replace("<body>","<body>"+banner,1),encoding="utf-8")
    viewer_manifest["viewer_sha256"]=_sha256(viewer_path)
    viewer_manifest_path.write_text(json.dumps(viewer_manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    files=[prediction_path,diagnostic_path,viewer_path,viewer_manifest_path]
    manifest={"freeze_schema":"GeoFactor OfficeBlind V2.5 scene physics candidate v1",
        "base_prediction_freeze_sha256":base_freeze_sha,"ground_truth_used":False,
        "candidate_promoted_to_base":False,
        "input_sha256":{"request":_sha256(args.request),"base_candidate":_sha256(args.base_prediction),
            "relation_candidate_freeze":_sha256(args.relation_candidate_freeze),
            "scene_relations":_sha256(args.scene_relations),"relation_config":_sha256(args.relation_config),
            "room_frame":_sha256(args.room_frame),"camera_poses":_sha256(args.camera_poses),"scale_route":_sha256(args.scale_route),
            "physics_config":_sha256(args.physics_config),"qwen_response":_sha256(args.qwen_response) if args.qwen_response else None,
            "qwen_freeze":_sha256(args.qwen_freeze) if args.qwen_freeze else None},
        "source_code_sha256":{"scene_physics_optimizer.py":_sha256(Path(__file__).resolve()),
            "scene_relation_reasoner.py":_sha256(Path(__file__).with_name("scene_relation_reasoner.py"))},
        "files":[{"path":x.name,"sha256":_sha256(x),"bytes":x.stat().st_size} for x in files],
        "status":diag["status"]}
    manifest_path=out_dir/"SCENE_PHYSICS_CANDIDATE_FROZEN.json"
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out_dir/"SCENE_PHYSICS_CANDIDATE_FROZEN.sha256").write_text(
        f"{_sha256(manifest_path)}  {manifest_path.name}\n",encoding="ascii")
    print(json.dumps({"status":diag["status"],"candidate":str(prediction_path),
                      "viewer":str(viewer_path),"freeze_sha256":_sha256(manifest_path)},ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
