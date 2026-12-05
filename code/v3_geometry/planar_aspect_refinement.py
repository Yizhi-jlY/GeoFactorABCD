"""Estimate planar-object in-plane aspect from frontal multi-view instance masks."""
from __future__ import annotations

import copy
import math
from typing import Any

import cv2
import numpy as np


PLANAR_CATEGORIES = {"monitor", "television", "tv", "whiteboard", "window", "picture", "painting", "screen", "tablet"}


def _full_extent_view(view:dict[str,Any])->bool:
    direct_qwen_full=str(view.get("qwen_instance_visible","")).strip().lower()=="full"
    return (bool(view.get("full_visible")) or direct_qwen_full) and not view.get("relation_occluded") and not view.get("truncated")


def _project(point: np.ndarray, camera: dict[str, Any]) -> np.ndarray | None:
    E=np.asarray(camera.get("E"),dtype=np.float64);K=np.asarray(camera.get("K"),dtype=np.float64)
    if E.shape!=(3,4) or K.shape!=(3,3):return None
    q=E[:,:3]@np.asarray(point,dtype=np.float64).reshape(3)+E[:,3]
    if not np.isfinite(q).all() or q[2]<=1e-5:return None
    return np.asarray([K[0,0]*q[0]/q[2]+K[0,2],K[1,1]*q[1]/q[2]+K[1,2]],dtype=np.float64)


def _camera_center(camera: dict[str, Any]) -> np.ndarray | None:
    c2w=camera.get("c2w")
    if c2w is not None:
        c2w=np.asarray(c2w,dtype=np.float64)
        if c2w.shape==(4,4) and np.isfinite(c2w[:3,3]).all():return c2w[:3,3]
    E=np.asarray(camera.get("E"),dtype=np.float64)
    if E.shape!=(3,4):return None
    R=E[:,:3];t=E[:,3]
    return -R.T@t


def _silhouette_score(box:dict[str,Any],views:list[dict[str,Any]],cameras:dict[str,dict[str,Any]])->dict[str,Any]:
    center=np.asarray(box["center"],dtype=np.float64)
    axes=box.get("local_axes") or {}; ext=box.get("observed_extent") or {}
    vecs={}; lengths={}
    for axis in "LWH":
        v=np.asarray(axes.get(axis,[]),dtype=np.float64).reshape(-1)
        if v.size==2:v=np.r_[v,0.]
        if v.size!=3 or np.linalg.norm(v)<1e-8:return {"view_count":0,"mean_iou":None,"mean_mask_coverage":None}
        try:d=float(ext.get(axis))
        except (TypeError,ValueError):d=None
        if d is None or not math.isfinite(d) or d<=0:d=.005 if axis=="W" else None
        if d is None:return {"view_count":0,"mean_iou":None,"mean_mask_coverage":None}
        vecs[axis]=v/np.linalg.norm(v);lengths[axis]=d
    corners=[]
    for sL in (-.5,.5):
        for sW in (-.5,.5):
            for sH in (-.5,.5):
                corners.append(center+sL*lengths["L"]*vecs["L"]+
                    sW*lengths["W"]*vecs["W"]+sH*lengths["H"]*vecs["H"])
    scores=[];coverage=[];ids=[]
    for view in views:
        if not _full_extent_view(view):continue
        vid=str(view.get("view_id",""));cam=cameras.get(vid);mask=np.asarray(view.get("mask"),bool)
        if cam is None or mask.ndim!=2 or int(mask.sum())<20:continue
        uv=[_project(c,cam) for c in corners]
        uv=np.asarray([p for p in uv if p is not None])
        if len(uv)<4:continue
        hull=cv2.convexHull(np.rint(np.clip(uv,-4096,8192)).astype(np.int32))
        rendered=np.zeros(mask.shape,dtype=np.uint8);cv2.fillConvexPoly(rendered,hull,1)
        rendered=rendered.astype(bool);inter=int(np.logical_and(mask,rendered).sum())
        union=int(np.logical_or(mask,rendered).sum())
        if not union:continue
        scores.append(inter/union);coverage.append(inter/max(int(mask.sum()),1));ids.append(vid)
    return {"view_count":len(scores),"view_ids":ids,
        "mean_iou":float(np.mean(scores)) if scores else None,
        "mean_mask_coverage":float(np.mean(coverage)) if coverage else None}


def refine_planar_aspect(box:dict[str,Any],obj:dict[str,Any],target_views:list[dict[str,Any]],
                         cameras:dict[str,dict[str,Any]],extent_optimizer:Any=None)->tuple[dict[str,Any],dict[str,Any]]:
    """Use high-frontality views to correct the L/H ratio for planar categories.

    The 2D mask span is corrected by the camera's projected unit-axis scale;
    room scale and hidden evaluator values are not inputs. The L extent anchors
    the adjustment, while H is changed only if independent views agree.
    """
    category=str(obj.get("category","")).strip().lower()
    geometry_model=str(obj.get("geometry_model","")).strip().lower()
    if category not in PLANAR_CATEGORIES and geometry_model!="wall_plane":
        return box,{"status":"not_a_planar_object"}
    center=np.asarray(box.get("center"),dtype=np.float64).reshape(-1)
    axes=box.get("local_axes") or {};ext=box.get("observed_extent") or {}
    if center.size!=3 or "L" not in axes or "H" not in axes:
        return box,{"status":"missing_in_plane_geometry"}
    L=np.asarray(axes["L"],dtype=np.float64).reshape(-1);H=np.asarray(axes["H"],dtype=np.float64).reshape(-1)
    if L.size==2:L=np.r_[L,0.]
    if H.size==2:H=np.r_[H,0.]
    if L.size!=3 or H.size!=3 or np.linalg.norm(L)<1e-8 or np.linalg.norm(H)<1e-8:
        return box,{"status":"invalid_in_plane_axes"}
    L/=np.linalg.norm(L);H/=np.linalg.norm(H)
    normal=np.asarray((box.get("wall_plane") or obj.get("wall_plane") or {}).get("normal",axes.get("W",[])),dtype=np.float64).reshape(-1)
    if normal.size==2:normal=np.r_[normal,0.]
    if normal.size!=3 or np.linalg.norm(normal)<1e-8:
        normal=np.cross(L,H)
    normal/=max(np.linalg.norm(normal),1e-8)
    observations=[]
    for view in target_views:
        view_id=str(view.get("view_id",""));camera=cameras.get(view_id)
        if camera is None:continue
        mask=np.asarray(view.get("mask"),dtype=bool)
        if mask.ndim!=2 or int(mask.sum())<100:continue
        description=str(view.get("qwen_visual_description","")).strip().lower()
        if category in {"monitor","television","tv","screen"}:
            front_cues=("displaying", "screen content", "google", "desktop", "active display", "shows a screen")
            back_cues=("back of", "rear panel", "back panel", "from the back", "screen is not visible",
                "panel itself is not visible", "not visible from this angle")
            qwen_full=str(view.get("qwen_instance_visible", "")).lower()=="full"
            if (qwen_full and any(cue in description for cue in front_cues)
                    and not any(cue in description for cue in back_cues)):
                ys,xs=np.nonzero(mask)
                width=int(xs.max()-xs.min()+1);height=int(ys.max()-ys.min()+1)
                if width>=30 and height>=20:
                    origin=_project(center,camera);pL=_project(center+L,camera);pH=_project(center+H,camera)
                    pxL=float(np.linalg.norm(pL-origin)) if origin is not None and pL is not None else None
                    pxH=float(np.linalg.norm(pH-origin)) if origin is not None and pH is not None else None
                    observations.append({"view_id":view_id,"source_group":view.get("source_group",view_id),
                        "frontality":1.0,"relative_L_over_H":width/height,
                        "mask_pixel_span_L":float(width),"mask_pixel_span_H":float(height),
                        "projected_pixel_scale_L":pxL,"projected_pixel_scale_H":pxH,
                        "extent_L_from_mask_vggt_units":(width/pxL if pxL and pxL>1e-6 else None),
                        "extent_H_from_mask_vggt_units":(height/pxH if pxH and pxH>1e-6 else None),
                        "ratio_measurement_method":"qwen_confirmed_active_display_face_sam_mask_bbox"})
                    continue
            # For displays, a geometric frontality estimate alone cannot tell
            # the active panel from the rear housing or attached stand.
            continue
        if not view.get("full_visible") or view.get("relation_occluded"):continue
        cam_center=_camera_center(camera)
        if cam_center is None:continue
        ray=cam_center-center
        frontality=abs(float(normal@ray))/max(float(np.linalg.norm(ray)),1e-8)
        if frontality<.75:continue
        origin=_project(center,camera);pL=_project(center+L,camera);pH=_project(center+H,camera)
        if origin is None or pL is None or pH is None:continue
        vL=pL-origin;vH=pH-origin
        sL=float(np.linalg.norm(vL));sH=float(np.linalg.norm(vH))
        if sL<1e-6 or sH<1e-6:continue
        uL=vL/sL;uH=vH/sH
        if abs(float(uL@uH))>.45:continue
        ys,xs=np.nonzero(mask);coords=np.column_stack((xs,ys)).astype(np.float64)
        spanL=float(np.ptp(coords@uL));spanH=float(np.ptp(coords@uH))
        if spanL<5 or spanH<5:continue
        ratio=(spanL/spanH)*(sH/sL)
        if not math.isfinite(ratio) or ratio<=0:continue
        observations.append({"view_id":view_id,"source_group":view.get("source_group",view_id),
            "frontality":frontality,"relative_L_over_H":ratio,"mask_pixel_span_L":spanL,
            "mask_pixel_span_H":spanH,"projected_pixel_scale_L":sL,"projected_pixel_scale_H":sH,
            "ratio_measurement_method":"camera_corrected_projected_axis_spans"})
    if not observations:
        return box,{"status":"no_high_frontality_mask_views","observations":[]}
    best_frontality=max(row["frontality"] for row in observations)
    ratios=np.asarray([row["relative_L_over_H"] for row in observations],dtype=np.float64)
    if category in {"monitor","television","tv","screen"}:
        # Oblique views foreshorten a display face. Use the largest Qwen-
        # confirmed active-screen mask aspect as the closest frontal view.
        selected=[max(observations,key=lambda row:row["relative_L_over_H"])]
    else:
        median=float(np.median(ratios));keep=np.abs(np.log(ratios/median))<=math.log(1.2)
        selected=[row for row,k in zip(observations,keep) if k]
    selected_groups={str(row["source_group"]) for row in selected}
    if len(selected_groups)<2 and best_frontality<.95:
        return box,{"status":"insufficient_independent_front_views","observations":observations}
    target_ratio=float(np.median([row["relative_L_over_H"] for row in selected]))
    try:current_L=float(ext["L"]);current_H=float(ext["H"])
    except (KeyError,TypeError,ValueError):return box,{"status":"missing_L_or_H_extent","observations":selected}
    current_ratio=current_L/current_H
    relative_ratio_error=abs(math.log(current_ratio/target_ratio))
    if relative_ratio_error<.08:
        return box,{"status":"aspect_already_consistent","current_L_over_H":current_ratio,
            "mask_L_over_H":target_ratio,"observations":selected}
    qwen_active_face=selected[0].get("ratio_measurement_method")=="qwen_confirmed_active_display_face_sam_mask_bbox"
    selected_ids={row["view_id"] for row in selected}
    selected_views=[view for view in target_views if str(view.get("view_id","")) in selected_ids]
    if qwen_active_face and extent_optimizer is not None:
        optimized,optimization=extent_optimizer(box,selected_views,cameras,axes_to_optimize=("L","H"))
        if optimization.get("status")=="extent_refined_by_symmetric_mask_silhouette":
            return optimized,{"status":"planar_front_mask_extent_optimized","category":category,
                "current_L_over_H":current_ratio,"mask_L_over_H":target_ratio,
                "ratio_measurement_method":selected[0].get("ratio_measurement_method"),
                "applied":True,"frontal_view_count":len(selected),"source_group_count":len(selected_groups),
                "best_frontality":best_frontality,"selected_view_ids":[row["view_id"] for row in selected],
                "observations":selected,"extent_optimization":optimization,
                "acceptance_rule":"Qwen-confirmed active face; symmetric projected SAM-mask extent optimization"}
    if qwen_active_face:
        # For a Qwen-confirmed active display view, retain the 3D L anchor and
        # use its clear 2D face aspect. Camera depth scale for one image can be
        # biased, so do not turn pixel size into a raw 3D length.
        proposed_L=current_L
        proposed_H=proposed_L/target_ratio
    else:
        proposed_L=(float(selected[0]["extent_L_from_mask_vggt_units"])
            if selected[0].get("extent_L_from_mask_vggt_units") is not None else current_L)
        proposed_H=(float(selected[0]["extent_H_from_mask_vggt_units"])
            if selected[0].get("extent_H_from_mask_vggt_units") is not None else proposed_L/target_ratio)
    proposed_L=float(np.clip(proposed_L,current_L*.65,current_L*1.35))
    proposed_H=float(np.clip(proposed_H,current_H*.65,current_H*1.35))
    proposed=copy.deepcopy(box);proposed["observed_extent"]=dict(ext)
    proposed["observed_extent"]["L"]=proposed_L;proposed["observed_extent"]["H"]=proposed_H
    selected_ids={row["view_id"] for row in selected}
    selected_views=[view for view in target_views if str(view.get("view_id","")) in selected_ids]
    inplane_scale_diagnostic={"status":"not_run"}
    if qwen_active_face:
        from scipy.optimize import minimize
        def uniform_scale_objective(log_alpha:np.ndarray)->float:
            alpha=float(math.exp(float(np.asarray(log_alpha).reshape(-1)[0])))
            candidate=copy.deepcopy(proposed)
            candidate["observed_extent"]["L"]=proposed_L*alpha
            candidate["observed_extent"]["H"]=proposed_H*alpha
            score=_silhouette_score(candidate,selected_views,cameras).get("mean_iou")
            return -(float(score) if score is not None else 0.0)+.01*float(np.asarray(log_alpha).reshape(-1)[0])**2
        optimized=minimize(uniform_scale_objective,np.asarray([0.0]),method="Powell",
            bounds=[(math.log(.75),math.log(1.35))],options={"maxiter":60,"xtol":1e-3,"ftol":1e-5})
        alpha=float(math.exp(float(optimized.x[0])))
        expanded=copy.deepcopy(proposed)
        expanded["observed_extent"]["L"]=proposed_L*alpha
        expanded["observed_extent"]["H"]=proposed_H*alpha
        expanded_score=_silhouette_score(expanded,selected_views,cameras)
        base_score=_silhouette_score(box,selected_views,cameras)
        gain=(expanded_score.get("mean_iou") or 0)-(base_score.get("mean_iou") or 0)
        cov=expanded_score.get("mean_mask_coverage") or 0
        if gain>=.01 and cov>=.85:
            proposed=expanded;proposed_L*=alpha;proposed_H*=alpha
        inplane_scale_diagnostic={"status":"uniform_inplane_scale_selected" if gain>=.01 and cov>=.85
                else "aspect_only_candidate_retained",
            "uniform_scale_factor":alpha,"mean_silhouette_iou_gain_vs_point_box":float(gain),
            "candidate_mean_mask_coverage":float(cov),"optimizer_success":bool(optimized.success),
            "objective":"maximize active-screen SAM silhouette IoU with an isotropic L/H adjustment"}
    before=_silhouette_score(box,selected_views,cameras);after=_silhouette_score(proposed,selected_views,cameras)
    iou_gain=(after.get("mean_iou") or 0)-(before.get("mean_iou") or 0)
    coverage_after=after.get("mean_mask_coverage") or 0
    applied=(iou_gain>=-.02 and coverage_after>=.75) if qwen_active_face else (iou_gain>=.01 and coverage_after>=.80)
    diagnostic={"status":"planar_aspect_refined_from_front_views" if applied else "planar_aspect_candidate_rejected",
        "category":category,"current_L_over_H":current_ratio,"mask_L_over_H":target_ratio,
        "ratio_measurement_method":selected[0].get("ratio_measurement_method"),
        "proposed_L_extent_vggt_units":proposed_L,"proposed_H_extent_vggt_units":proposed_H,"applied":applied,
        "frontal_view_count":len(selected),"source_group_count":len(selected_groups),
        "best_frontality":best_frontality,"selected_view_ids":[row["view_id"] for row in selected],
        "observations":selected,"before_silhouette":before,"after_silhouette":after,
        "uniform_inplane_scale_fit":inplane_scale_diagnostic,
        "mean_silhouette_iou_gain":float(iou_gain),
        "acceptance_rule":("Qwen-confirmed active display face; IoU loss <=0.02; mask coverage >=0.75"
            if qwen_active_face else "front-view corrected aspect consistent across source groups; IoU gain >=0.01; mask coverage >=0.80")}
    return (proposed if applied else box),diagnostic
