"""Relation-aware point filtering and box refit from the frozen VGGT-SLAM map.

Per-view SAM masks provide object pixels. The SLAM point maps/cameras provide
3D locations. A point is removed only when it repeatedly projects outside the
same physical object's mask in independent, fully visible source groups and
is not explained by depth occlusion. Qwen visibility, occlusion and support
relations are qualitative constraints; they are never treated as dimensions.
"""
from __future__ import annotations

import argparse
import csv
import copy
import hashlib
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from geometry_core import pad_transform, robust_obb, transform_mask_to_network, wall_plane_lwh_mapping
from planar_aspect_refinement import refine_planar_aspect


def _sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def _read_rows(path: Path) -> list[dict[str,str]]:
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def _verify_freeze(root: Path, stem: str) -> tuple[dict[str,Any],str]:
    path=root/f"{stem}.json"; side=root/f"{stem}.sha256"
    if not path.is_file() or not side.is_file():
        raise RuntimeError(f"required freeze is missing: {path}")
    digest=_sha256(path)
    if side.read_text(encoding="ascii").split()[0]!=digest:
        raise RuntimeError(f"freeze sidecar mismatch: {path}")
    doc=json.loads(path.read_text(encoding="utf-8"))
    for row in doc.get("files",[]):
        artifact=root/row["path"]
        if not artifact.is_file() or artifact.stat().st_size!=row.get("bytes") or _sha256(artifact)!=row.get("sha256"):
            raise RuntimeError(f"frozen input changed: {row.get('path')}")
    return doc,digest


def _sample_indices(n:int,max_n:int)->np.ndarray:
    if n<=max_n:return np.arange(n,dtype=np.int64)
    return np.linspace(0,n-1,max_n).astype(np.int64)


def _full_extent_view(view:dict[str,Any])->bool:
    direct_qwen_full=str(view.get("qwen_instance_visible","")).strip().lower()=="full"
    return (bool(view.get("full_visible")) or direct_qwen_full) and not view.get("relation_occluded") and not view.get("truncated")


def _silhouette_evidence_view(view:dict[str,Any])->bool:
    """Partial/cropped masks constrain visible 2D silhouette; occluded masks do not."""
    if view.get("relation_occluded"):return False
    if view.get("full_visible"):return True
    states={str(view.get("visibility","")).strip().lower(),str(view.get("qwen_instance_visible","")).strip().lower()}
    return bool(states & {"full","partial"})


def _fit_similarity(src: np.ndarray,dst: np.ndarray,iterations:int=4)->dict[str,Any]:
    """Robust row-vector Sim(3): dst ~= src @ R.T * scale + t."""
    src=np.asarray(src,dtype=np.float64); dst=np.asarray(dst,dtype=np.float64)
    valid=np.isfinite(src).all(axis=1)&np.isfinite(dst).all(axis=1)
    src,dst=src[valid],dst[valid]
    if len(src)<3:raise ValueError("at least three common camera centers are required for map alignment")
    keep=np.ones(len(src),dtype=bool); R=np.eye(3); scale=1.0; t=np.zeros(3)
    for _ in range(iterations):
        x,y=src[keep],dst[keep]
        if len(x)<3:break
        mx,my=x.mean(axis=0),y.mean(axis=0); x0=x-mx; y0=y-my
        U,S,Vt=np.linalg.svd(y0.T@x0/len(x)); D=np.eye(3)
        D[-1,-1]=1.0 if np.linalg.det(U@Vt)>=0 else -1.0
        R=U@D@Vt
        variance=float(np.sum(x0*x0)/len(x))
        scale=float(np.trace(np.diag(S)@D)/max(variance,1e-12))
        t=my-scale*(R@mx)
        residual=np.linalg.norm(scale*(src@R.T)+t-dst,axis=1)
        med=float(np.median(residual)); mad=float(np.median(np.abs(residual-med)))
        new_keep=residual<=max(med+3.5*1.4826*mad,med+1e-5)
        if int(new_keep.sum())<3 or np.array_equal(new_keep,keep):break
        keep=new_keep
    residual=np.linalg.norm(scale*(src@R.T)+t-dst,axis=1)
    return {"scale_candidate_to_v3_vggt_units":scale,"rotation_candidate_to_v3_room":R,
        "translation_candidate_to_v3_room":t,"inlier_mask":keep,"paired_camera_count":len(src),
        "inlier_camera_count":int(keep.sum()),"center_residual_median_vggt_units":float(np.median(residual)),
        "center_residual_p95_vggt_units":float(np.percentile(residual,95)),"center_residuals_vggt_units":residual}


def _truthy(value:Any)->bool:
    if isinstance(value,bool):return value
    if isinstance(value,(int,float)):return bool(value)
    return str(value).strip().lower() in {"1","true","yes","y"}


def _vis_state(value:Any)->str:
    v=str(value or "unknown").strip().lower()
    return {"visible":"full","unoccluded":"full","partially_visible":"partial",
        "partially_occluded":"partial","hidden":"occluded"}.get(v,v)


def _camera_contexts_from_slam(slam_root:Path,base_camera_doc:dict[str,Any])->tuple[dict,dict,dict]:
    geom=np.load(slam_root/"backend_output"/"geometry_vggt_slam.npz",allow_pickle=False)
    doc=json.loads((slam_root/"backend_output"/"camera_poses_vggt_slam.json").read_text(encoding="utf-8"))
    candidate_rows={str(x["observation_id"]):x for x in doc.get("poses",[])}
    base_rows={str(x["observation_id"]):x for x in base_camera_doc.get("poses",[])}
    ids=[str(x) for x in geom["observation_ids"].tolist()]
    cidx={x:i for i,x in enumerate(ids)}
    common=sorted(set(ids)&set(candidate_rows)&set(base_rows))
    ccent=np.stack([np.asarray(candidate_rows[x]["camera_to_world_slam"],float)[:3,3] for x in common])
    bcent=np.stack([np.asarray(base_rows[x]["camera_to_world_room"],float)[:3,3] for x in common])
    sim=_fit_similarity(ccent,bcent)
    R=np.asarray(sim["rotation_candidate_to_v3_room"],float); t=np.asarray(sim["translation_candidate_to_v3_room"],float)
    scale=float(sim["scale_candidate_to_v3_vggt_units"])
    candidate_points=geom["world_points"].astype(np.float32)
    candidate_points=np.einsum("nhwc,dc->nhwd",candidate_points,R.astype(np.float32))*scale+t.astype(np.float32)
    candidate_conf=geom["conf"].astype(np.float32)
    candidate_valid=geom["valid_masks"].astype(bool)
    candidate_cameras={}
    for view_id,row in candidate_rows.items():
        T=np.asarray(row["camera_to_world_slam"],float)
        Tnew=np.eye(4); Tnew[:3,:3]=R@T[:3,:3]; Tnew[:3,3]=scale*(R@T[:3,3])+t
        candidate_cameras[view_id]={"E":np.linalg.inv(Tnew)[:3,:],
            "K":np.asarray(row["intrinsics_network_518"],float),"c2w":Tnew}
    base_cameras={}
    for view_id,row in base_rows.items():
        base_cameras[view_id]={"E":np.asarray(row["ext_world_to_camera_room"],float),
            "K":np.asarray(row["intrinsics_network_518"],float)}
    return {"geometry":geom,"ids":ids,"index":cidx,"points_room":candidate_points,
        "conf":candidate_conf,"valid":candidate_valid,"cameras":candidate_cameras,"alignment":sim},base_cameras,candidate_rows


def _depth_buffers(points:np.ndarray,confidence:np.ndarray,valid_masks:np.ndarray,
                   camera_by_view:dict[str,dict[str,Any]],ids:list[str])->dict[str,np.ndarray]:
    output={}
    for i,view_id in enumerate(ids):
        camera=camera_by_view.get(view_id)
        if camera is None:continue
        E=camera["E"]
        z=(points[i].astype(np.float64)@E[:,:3].T+E[:,3])[...,2]
        conf=confidence[i]
        finite=np.isfinite(z)&(z>0)&np.isfinite(conf)&valid_masks[i]
        if finite.any():
            threshold=float(np.quantile(conf[finite],.35))
            finite&=conf>=threshold
        z[~finite]=np.nan
        output[view_id]=z.astype(np.float32)
    return output


def _classify(points:np.ndarray,target:dict[str,Any],camera:dict[str,Any],zbuffer:np.ndarray)->tuple[np.ndarray,np.ndarray,np.ndarray]:
    p=np.asarray(points,dtype=np.float64).reshape(-1,3); E=camera["E"]; K=camera["K"]
    cam=p@E[:,:3].T+E[:,3]; z=cam[:,2]
    good=np.isfinite(cam).all(axis=1)&(z>1e-6)
    uv=np.full((len(p),2),np.nan,dtype=np.float64)
    uv[good,0]=K[0,0]*cam[good,0]/z[good]+K[0,2]
    uv[good,1]=K[1,1]*cam[good,1]/z[good]+K[1,2]
    h,w=target["mask"].shape
    ix=np.rint(np.nan_to_num(uv[:,0],nan=-1)).astype(np.int64)
    iy=np.rint(np.nan_to_num(uv[:,1],nan=-1)).astype(np.int64)
    inside=good&(ix>=0)&(ix<w)&(iy>=0)&(iy<h)
    pos=np.zeros(len(p),bool); neg=np.zeros(len(p),bool); dist=np.zeros(len(p),np.float32)
    if not inside.any():return pos,neg,dist
    ids=np.where(inside)[0]; x=ix[ids]; y=iy[ids]
    zb=zbuffer[y,x]; zfinite=np.isfinite(zb)&(zb>1e-6)
    zvalid=zbuffer[np.isfinite(zbuffer)&(zbuffer>1e-6)]
    ztol=max(float(np.percentile(zvalid,95))*.012,.015) if len(zvalid) else .015
    occluded=zfinite&(z[ids]>zb+ztol)
    r=np.sqrt(((uv[ids,0]-K[0,2])/max(K[0,0],1e-6))**2+
              ((uv[ids,1]-K[1,2])/max(K[1,1],1e-6))**2)
    margin=1.5+2.0*np.clip(r/1.2,0,1)**2
    mask=target["mask"][y,x]
    di=target["inside_distance"][y,x]; do=target["outside_distance"][y,x]
    p_local=mask&(di>=margin)&~occluded
    n_local=(~mask)&(do>=margin)&zfinite&~occluded&bool(target["full_visible"] and not target["relation_occluded"])
    pos[ids]=p_local; neg[ids]=n_local; dist[ids]=np.where(n_local,do,0).astype(np.float32)
    return pos,neg,dist


def _group_state(points:np.ndarray,views:list[dict[str,Any]],cameras:dict[str,dict[str,Any]],
                 depth:dict[str,np.ndarray])->np.ndarray:
    pos_any=np.zeros(len(points),bool); neg_count=np.zeros(len(points),np.int16)
    for v in views:
        p,n,_=_classify(points,v,cameras[v["view_id"]],depth[v["view_id"]])
        pos_any|=p; neg_count+=n.astype(np.int16)
    # A source group can supply multiple target frames; require two independent
    # within-group failures for a negative vote when it has multiple frames.
    min_neg=2 if len(views)>1 else 1
    state=np.zeros(len(points),np.int8); state[pos_any]=1
    state[(~pos_any)&(neg_count>=min_neg)]=-1
    return state


def _filter_record(record:dict[str,Any],group_views:dict[str,list[dict[str,Any]]],
                   cameras:dict[str,dict[str,Any]],depth:dict[str,np.ndarray],
                   heldout_group:str|None=None)->tuple[np.ndarray,dict[str,int]]:
    n=len(record["points"]); pos=np.zeros(n,np.int16); neg=np.zeros(n,np.int16)
    for group,views in group_views.items():
        if group==record["source_group"] or group==heldout_group:continue
        state=_group_state(record["points"],views,cameras,depth)
        pos+=(state==1).astype(np.int16); neg+=(state==-1).astype(np.int16)
    keep=(neg<2)|(pos>0)
    return keep,{"median_positive_group_votes":int(np.median(pos)) if n else 0,
        "median_negative_group_votes":int(np.median(neg)) if n else 0,
        "rejected_points":int((~keep).sum()),"input_points":n}


def _score_source_records(records:list[dict[str,Any]],target_views:list[dict[str,Any]],
                           cameras:dict[str,dict[str,Any]],depth:dict[str,np.ndarray],
                           keep_by_obs:dict[str,np.ndarray]|None=None)->dict[str,Any]:
    pos_n=neg_n=unknown_n=0; outside=[]
    for record in records:
        keep=keep_by_obs.get(record["observation_id"]) if keep_by_obs is not None else None
        points=record["points"] if keep is None else record["points"][keep]
        for target in target_views:
            if record["source_group"]==target["source_group"]:continue
            p,n,d=_classify(points,target,cameras[target["view_id"]],depth[target["view_id"]])
            pos_n+=int(p.sum());neg_n+=int(n.sum());unknown_n+=int((~p&~n).sum())
            if n.any():outside.extend(d[n].tolist())
    denom=pos_n+neg_n
    return {"positive_projection_count":pos_n,"outside_mask_projection_count":neg_n,
        "unknown_occluded_or_boundary_projection_count":unknown_n,
        "outside_mask_rate":float(neg_n/denom) if denom else None,
        "mask_match_rate":float(pos_n/denom) if denom else None,
        "median_outside_distance_px":float(np.median(outside)) if outside else None,
        "p95_outside_distance_px":float(np.percentile(outside,95)) if outside else None,
        "scored_projection_count":denom}


def _leave_one_group_out(base_records:list[dict[str,Any]],candidate_records:list[dict[str,Any]],
                         group_views:dict[str,list[dict[str,Any]]],
                         base_cameras:dict[str,dict[str,Any]],candidate_cameras:dict[str,dict[str,Any]],
                         base_depth:dict[str,np.ndarray],candidate_depth:dict[str,np.ndarray])->dict[str,Any]:
    base_rows=[];candidate_rows=[]
    for heldout,targets in sorted(group_views.items()):
        base_train=[x for x in base_records if x["source_group"]!=heldout]
        cand_train=[x for x in candidate_records if x["source_group"]!=heldout]
        if not base_train or not cand_train:continue
        # Candidate points are filtered using training-view masks only. The held-out
        # group's SAM masks are not used to decide which source points to retain.
        keep={}
        for record in cand_train:
            keep[record["observation_id"]]=_filter_record(record,group_views,candidate_cameras,
                candidate_depth,heldout_group=heldout)[0]
        bscore=_score_source_records(base_train,targets,base_cameras,base_depth)
        cscore=_score_source_records(cand_train,targets,candidate_cameras,candidate_depth,keep)
        if bscore["scored_projection_count"]>=20 and cscore["scored_projection_count"]>=20:
            base_rows.append({"heldout_source_group":heldout,**bscore})
            candidate_rows.append({"heldout_source_group":heldout,**cscore})
    def aggregate(rows:list[dict[str,Any]])->dict[str,Any]:
        rates=[r["outside_mask_rate"] for r in rows if r["outside_mask_rate"] is not None]
        med=[r["median_outside_distance_px"] for r in rows if r["median_outside_distance_px"] is not None]
        p95=[r["p95_outside_distance_px"] for r in rows if r["p95_outside_distance_px"] is not None]
        return {"heldout_group_count":len(rows),
            "mean_outside_mask_rate":float(np.mean(rates)) if rates else None,
            "mean_mask_match_rate":float(np.mean([r["mask_match_rate"] for r in rows if r["mask_match_rate"] is not None])) if rows else None,
            "mean_group_median_outside_distance_px":float(np.mean(med)) if med else None,
            "median_group_p95_outside_distance_px":float(np.median(p95)) if p95 else None,
            "groups":rows}
    return {"baseline":aggregate(base_rows),"candidate_filtered":aggregate(candidate_rows)}


def _box_silhouette_metrics(box:dict[str,Any]|None,target_views:list[dict[str,Any]],
                            cameras:dict[str,dict[str,Any]])->dict[str,Any]:
    """Measure symmetric 2D mask coverage of a projected 3D box on full views."""
    if not box or not isinstance(box.get("center"),list):
        return {"view_count":0,"median_silhouette_iou":None,"median_mask_coverage":None}
    center=np.asarray(box["center"],dtype=np.float64).reshape(-1)
    axes=box.get("local_axes") or {}; extents=box.get("observed_extent") or {}
    if center.size!=3 or not np.isfinite(center).all():
        return {"view_count":0,"median_silhouette_iou":None,"median_mask_coverage":None}
    vectors={}; lengths={}
    for axis in "LWH":
        vector=np.asarray(axes.get(axis,[]),dtype=np.float64).reshape(-1)
        if vector.size==2:vector=np.r_[vector,0.0]
        if vector.size!=3 or not np.isfinite(vector).all() or np.linalg.norm(vector)<1e-8:
            if axis=="W" and "L" in vectors and "H" in vectors:
                vector=np.cross(vectors["L"],vectors["H"])
            else:
                return {"view_count":0,"median_silhouette_iou":None,"median_mask_coverage":None}
        vector=vector/max(float(np.linalg.norm(vector)),1e-8)
        extent=extents.get(axis)
        try: extent=float(extent)
        except (TypeError,ValueError): extent=None
        # Wall-plane candidates have no observable depth. A 5 mm slab gives
        # their 2D projection a stable polygon without claiming thickness.
        if extent is None or not math.isfinite(extent) or extent<=0:
            if axis=="W":extent=.005
            else:return {"view_count":0,"median_silhouette_iou":None,"median_mask_coverage":None}
        vectors[axis]=vector;lengths[axis]=extent
    signs=np.asarray([[-1 if bits&(1<<axis_index)==0 else 1 for axis_index in range(3)]
        for bits in range(8)],dtype=np.float64)
    corners=center[None,:]+sum((signs[:,i,None]*.5*lengths[axis]*vectors[axis][None,:]
        for i,axis in enumerate("LWH")),start=np.zeros((8,3),dtype=np.float64))
    ious=[];coverages=[];view_ids=[]
    for target in target_views:
        if not _silhouette_evidence_view(target):
            continue
        view_id=str(target.get("view_id","")); camera=cameras.get(view_id)
        mask=np.asarray(target.get("mask"),dtype=bool)
        if camera is None or mask.ndim!=2 or int(mask.sum())<16:
            continue
        E=np.asarray(camera.get("E"),dtype=np.float64);K=np.asarray(camera.get("K"),dtype=np.float64)
        if E.shape!=(3,4) or K.shape!=(3,3):
            continue
        cam=corners@E[:,:3].T+E[:,3]
        in_front=np.isfinite(cam).all(axis=1)&(cam[:,2]>.02)
        if int(in_front.sum())<4:
            continue
        cam=cam[in_front]; z=cam[:,2]
        uv=np.column_stack((K[0,0]*cam[:,0]/z+K[0,2],K[1,1]*cam[:,1]/z+K[1,2]))
        h,w=mask.shape
        hull=cv2.convexHull(np.rint(np.clip(uv,-4*max(h,w),5*max(h,w))).astype(np.int32))
        projected=np.zeros((h,w),dtype=np.uint8)
        cv2.fillConvexPoly(projected,hull,1)
        projected=projected.astype(bool)
        inter=int(np.logical_and(projected,mask).sum())
        union=int(np.logical_or(projected,mask).sum())
        if inter==0 or union==0:
            continue
        ious.append(inter/union);coverages.append(inter/max(int(mask.sum()),1));view_ids.append(view_id)
    return {"view_count":len(ious),"view_ids":view_ids,
        "median_silhouette_iou":float(np.median(ious)) if ious else None,
        "mean_silhouette_iou":float(np.mean(ious)) if ious else None,
        "median_mask_coverage":float(np.median(coverages)) if coverages else None,
        "mean_mask_coverage":float(np.mean(coverages)) if coverages else None}


def _optimize_box_extents_to_masks(box:dict[str,Any],target_views:list[dict[str,Any]],
                                   cameras:dict[str,dict[str,Any]],
                                   axes_to_optimize:tuple[str,...]|None=None)->tuple[dict[str,Any],dict[str,Any]]:
    """Refine 3D extents against both sides of full-view 2D mask silhouettes."""
    initial=_box_silhouette_metrics(box,target_views,cameras)
    if initial.get("view_count",0)<2 or initial.get("mean_silhouette_iou") is None:
        return box,{"status":"insufficient_full_visible_views","initial":initial,"candidate":initial}
    extents=box.get("observed_extent") or {}
    axes=[];x0=[]
    for axis in "LWH":
        if axes_to_optimize is not None and axis not in axes_to_optimize:continue
        try:value=float(extents.get(axis))
        except (TypeError,ValueError):continue
        if not math.isfinite(value) or value<=0:continue
        # Retain axes that have measurable impact on the silhouette across the
        # available views. This avoids tuning depth from a single frontal view.
        low=copy.deepcopy(box);high=copy.deepcopy(box)
        low["observed_extent"]=dict(extents);high["observed_extent"]=dict(extents)
        low["observed_extent"][axis]=value*.9;high["observed_extent"][axis]=value*1.1
        low_score=_box_silhouette_metrics(low,target_views,cameras).get("mean_silhouette_iou")
        high_score=_box_silhouette_metrics(high,target_views,cameras).get("mean_silhouette_iou")
        if low_score is not None and high_score is not None and max(abs(low_score-initial["mean_silhouette_iou"]),
                abs(high_score-initial["mean_silhouette_iou"]))>=.002:
            axes.append(axis);x0.append(math.log(value))
    if not axes:
        return box,{"status":"no_silhouette_identifiable_axis","initial":initial,"candidate":initial}
    from scipy.optimize import minimize
    x0=np.asarray(x0,dtype=np.float64)
    bounds=[(value+math.log(.5),value+math.log(1.5)) for value in x0]
    def objective(log_extents:np.ndarray)->float:
        candidate=copy.deepcopy(box);candidate_extents=dict(extents)
        for axis,value in zip(axes,log_extents):candidate_extents[axis]=float(math.exp(value))
        candidate["observed_extent"]=candidate_extents
        metrics=_box_silhouette_metrics(candidate,target_views,cameras)
        score=metrics.get("mean_silhouette_iou")
        if score is None:return 1.0
        regularizer=float(np.mean((log_extents-x0)**2))
        return -float(score)+.01*regularizer
    # Polygon rasterization makes the IoU objective piecewise constant at
    # subpixel scale; Powell handles that better than a gradient method.
    result=minimize(objective,x0,method="Powell",bounds=bounds,
        options={"maxiter":80,"xtol":1e-3,"ftol":1e-5})
    candidate=copy.deepcopy(box);candidate_extents=dict(extents)
    for axis,value in zip(axes,result.x):candidate_extents[axis]=float(math.exp(value))
    candidate["observed_extent"]=candidate_extents
    final=_box_silhouette_metrics(candidate,target_views,cameras)
    iou_gain=(final.get("mean_silhouette_iou") or 0)-(initial.get("mean_silhouette_iou") or 0)
    coverage_change=(final.get("mean_mask_coverage") or 0)-(initial.get("mean_mask_coverage") or 0)
    final_coverage=final.get("mean_mask_coverage") or 0.0
    accepted=iou_gain>=.005 and coverage_change>=-.02 and final_coverage>=.85
    diagnostic={"status":"extent_refined_by_symmetric_mask_silhouette" if accepted else "point_cloud_extent_retained",
        "axes_optimized":axes,"optimizer_success":bool(result.success),"objective":float(result.fun),
        "initial_extent_vggt_units":dict(extents),"optimized_extent_vggt_units":candidate_extents,
        "mean_silhouette_iou_gain":float(iou_gain),"mean_mask_coverage_change":float(coverage_change),
        "initial":initial,"candidate":final,
        "acceptance_rule":"mean IoU gain >=0.005; mean mask coverage regression <=0.02; candidate mean mask coverage >=0.85"}
    return (candidate if accepted else box),diagnostic


def _symmetric_silhouette_gate(base:dict[str,Any],candidate:dict[str,Any],target_views:list[dict[str,Any]],
                               cameras:dict[str,dict[str,Any]],tolerance:float=.02,
                               min_view_count:int=2,coverage_tolerance:float|None=None,
                               minimum_mask_coverage:float=0.0)->dict[str,Any]:
    base_metrics=_box_silhouette_metrics(base,target_views,cameras)
    candidate_metrics=_box_silhouette_metrics(candidate,target_views,cameras)
    n=min(base_metrics["view_count"],candidate_metrics["view_count"])
    if n<min_view_count:
        return {"status":"insufficient_full_visible_views","passed":False,
            "baseline":base_metrics,"candidate":candidate_metrics,"tolerance":tolerance,
            "minimum_view_count":min_view_count}
    iou_delta=candidate_metrics["median_silhouette_iou"]-base_metrics["median_silhouette_iou"]
    coverage_delta=candidate_metrics["median_mask_coverage"]-base_metrics["median_mask_coverage"]
    coverage_tolerance=tolerance if coverage_tolerance is None else coverage_tolerance
    passed=(iou_delta>=-tolerance and coverage_delta>=-coverage_tolerance
        and candidate_metrics["median_mask_coverage"]>=minimum_mask_coverage)
    return {"status":"passed" if passed else "candidate_underfits_or_misaligns_2d_mask",
        "passed":passed,"baseline":base_metrics,"candidate":candidate_metrics,
        "median_iou_delta":float(iou_delta),"median_mask_coverage_delta":float(coverage_delta),
        "tolerance":tolerance,"coverage_tolerance":coverage_tolerance,
        "minimum_mask_coverage":minimum_mask_coverage,
        "objective":"symmetric_projected_box_vs_full_visible_SAM_mask_IoU_and_recall"}


def _leave_one_group_out_mask_extent_refine(base_box:dict[str,Any],group_views:dict[str,list[dict[str,Any]]],
                                            cameras:dict[str,dict[str,Any]],
                                            axes_to_optimize:tuple[str,...]|None=None)->tuple[dict[str,Any],dict[str,Any]]:
    """Fit extents on other source groups and require held-out mask improvement."""
    groups={group:[view for view in views if _silhouette_evidence_view(view)]
        for group,views in group_views.items()}
    groups={group:views for group,views in groups.items() if views}
    if len(groups)<3:
        return base_box,{"status":"insufficient_independent_mask_groups","group_count":len(groups),"passed":False}
    rows=[]
    for heldout,views in sorted(groups.items()):
        training=[view for group,subviews in groups.items() if group!=heldout for view in subviews]
        fitted,fit_diag=_optimize_box_extents_to_masks(base_box,training,cameras,axes_to_optimize)
        base_metrics=_box_silhouette_metrics(base_box,views,cameras)
        fitted_metrics=_box_silhouette_metrics(fitted,views,cameras)
        if base_metrics.get("mean_silhouette_iou") is None or fitted_metrics.get("mean_silhouette_iou") is None:
            continue
        rows.append({"heldout_source_group":heldout,
            "baseline_mean_iou":base_metrics["mean_silhouette_iou"],
            "candidate_mean_iou":fitted_metrics["mean_silhouette_iou"],
            "baseline_mask_coverage":base_metrics["mean_mask_coverage"],
            "candidate_mask_coverage":fitted_metrics["mean_mask_coverage"],
            "candidate_extent_vggt_units":fitted.get("observed_extent"),
            "fit_status":fit_diag.get("status")})
    if len(rows)<3:
        return base_box,{"status":"insufficient_heldout_mask_evidence","heldout":rows,"passed":False}
    mean_iou_gain=float(np.mean([r["candidate_mean_iou"]-r["baseline_mean_iou"] for r in rows]))
    mean_coverage_change=float(np.mean([r["candidate_mask_coverage"]-r["baseline_mask_coverage"] for r in rows]))
    all_views=[view for views in groups.values() for view in views]
    final_candidate,final_fit=_optimize_box_extents_to_masks(base_box,all_views,cameras,axes_to_optimize)
    baseline_all=_box_silhouette_metrics(base_box,all_views,cameras)
    candidate_all=_box_silhouette_metrics(final_candidate,all_views,cameras)
    final_iou_gain=(candidate_all.get("mean_silhouette_iou") or 0)-(baseline_all.get("mean_silhouette_iou") or 0)
    final_coverage_change=(candidate_all.get("mean_mask_coverage") or 0)-(baseline_all.get("mean_mask_coverage") or 0)
    extent_ratios=[]
    old=base_box.get("observed_extent") or {};new=final_candidate.get("observed_extent") or {}
    for axis in axes_to_optimize or tuple("LWH"):
        if new.get(axis) is not None and old.get(axis) not in (None,0):
            extent_ratios.append(float(new[axis])/float(old[axis]))
    plausible=all(.7<=ratio<=1.5 for ratio in extent_ratios)
    passed=(mean_iou_gain>=.01 and mean_coverage_change>=-.02 and final_iou_gain>=.005
        and final_coverage_change>=-.02 and plausible)
    return (final_candidate if passed else base_box),{
        "status":"mask_extent_refined_with_leave_one_group_out" if passed else "baseline_extent_retained_after_mask_loso",
        "passed":passed,"heldout_group_count":len(rows),"heldout":rows,
        "mean_heldout_iou_gain":mean_iou_gain,"mean_heldout_mask_coverage_change":mean_coverage_change,
        "all_view_iou_gain":float(final_iou_gain),"all_view_mask_coverage_change":float(final_coverage_change),
        "extent_ratios_from_baseline":extent_ratios,"optimized_axes":list(axes_to_optimize or tuple("LWH")),
        "final_extent_optimization":final_fit,"baseline_all_views":baseline_all,"candidate_all_views":candidate_all,
        "acceptance_rule":"mean held-out IoU gain >=0.01; coverage regressions <=0.02; all-view IoU gain >=0.005; relative extent change in [0.7,1.5]"}


def _rows_for_group_metrics(object_id:str,loo:dict[str,Any])->list[dict[str,Any]]:
    base={r["heldout_source_group"]:r for r in loo["baseline"]["groups"]}
    candidate={r["heldout_source_group"]:r for r in loo["candidate_filtered"]["groups"]}
    return [{"physical_object_id":object_id,"heldout_source_group":group,
        "baseline_outside_mask_rate":base.get(group,{}).get("outside_mask_rate"),
        "candidate_outside_mask_rate":candidate.get(group,{}).get("outside_mask_rate"),
        "baseline_mask_match_rate":base.get(group,{}).get("mask_match_rate"),
        "candidate_mask_match_rate":candidate.get(group,{}).get("mask_match_rate"),
        "baseline_median_outside_distance_px":base.get(group,{}).get("median_outside_distance_px"),
        "candidate_median_outside_distance_px":candidate.get(group,{}).get("median_outside_distance_px"),
        "baseline_scored_projection_count":base.get(group,{}).get("scored_projection_count",0),
        "candidate_scored_projection_count":candidate.get(group,{}).get("scored_projection_count",0)}
        for group in sorted(set(base)|set(candidate))]


def _fit_wall_plane(points:np.ndarray,seed:int=42)->dict[str,Any]|None:
    from associate_instances import _plane_model
    plane=_plane_model(points,seed=seed,iterations=350)
    if plane.get("status")!="fitted_observed_plane":return None
    mapped=wall_plane_lwh_mapping(plane)
    ext=mapped.get("relative_extents",{})
    if ext.get("L") is None or ext.get("H") is None:return None
    return {"center":plane["center"],"geometry_model":"wall_plane","local_axes":mapped.get("axes",{}),
        "observed_extent":{"L":float(ext["L"]),"W":None,"H":float(ext["H"])},
        "wall_plane":plane,"plane_axis_mapping":mapped,
        "plane_residual_median_vggt_units":float(plane.get("residual_median",0)),
        "plane_residual_p95_vggt_units":float(plane.get("residual_p95",0)),
        "plane_inlier_fraction":float(plane.get("inlier_fraction",0))}


def _update_plane_prediction(obj:dict[str,Any],box:dict[str,Any],scale:float,scale_ci:list[float],
                             diagnostic:dict[str,Any])->None:
    obj["scene_reprojection_base_geometry"]={k:copy.deepcopy(obj.get(k)) for k in
        ("center","yaw_rad","local_axes","observed_extent","estimated_dimensions_m")}
    obj["center"]=box["center"];obj["center_x"],obj["center_y"],obj["center_z"]=box["center"]
    obj["local_axes"]=box["local_axes"];obj["wall_plane"]={"status":"fitted_observed_plane",**box["wall_plane"]}
    obj["observed_extent"]=box["observed_extent"];obj["geometry_model"]="wall_plane"
    axis_l=np.asarray(box["local_axes"].get("L",[1,0,0]),dtype=float)
    obj["yaw_rad"]=float(math.atan2(axis_l[1],axis_l[0]));obj["yaw"]=obj["yaw_rad"]
    obj.setdefault("estimated_dimensions_m",{})["L"]=box["observed_extent"]["L"]*scale
    obj["estimated_dimensions_m"]["H"]=box["observed_extent"]["H"]*scale
    obj.setdefault("estimated_dimensions_interval95_m",{})["L"]=[box["observed_extent"]["L"]*scale_ci[0],box["observed_extent"]["L"]*scale_ci[1]]
    obj["estimated_dimensions_interval95_m"]["H"]=[box["observed_extent"]["H"]*scale_ci[0],box["observed_extent"]["H"]*scale_ci[1]]
    for axis in ("L","H"):
        obj.setdefault("dimensions",{}).setdefault(axis,{}).update({"value":None,
            "observed_extent_relative":float(box["observed_extent"][axis]),"unit":"VGGT units",
            "identifiability":"observed_wall_plane_span_hidden_thickness_not_inferred","reprojection_refined":True})
    obj.setdefault("dimensions",{}).setdefault("W",{}).update({"value":None,"unit":"VGGT units",
        "observed_extent_relative":None,"identifiability":"wall_plane_thickness_unobservable",
        "reprojection_refined":True})
    relative=obj.get("relative_dimensions")
    relative=dict(relative) if isinstance(relative,dict) else {}
    for axis in ("L","W","H"):
        value=box["observed_extent"].get(axis)
        previous=relative.get(axis)
        if isinstance(previous,dict):
            previous=dict(previous);previous.update({"value":value,"observed_extent_relative":value,"unit":"VGGT units"})
            relative[axis]=previous
        else:relative[axis]=float(value) if value is not None else None
    obj["relative_dimensions"]=relative
    obj.setdefault("estimated_dimensions_m",{})["W"]=None
    obj["axis_segments"]=[];obj["axis_segments_metric"]=[]
    c=np.asarray(box["center"],dtype=float)
    for axis in ("L","H"):
        v=np.asarray(box["local_axes"][axis],dtype=float);d=float(box["observed_extent"][axis])
        lo=(c-.5*d*v).tolist();hi=(c+.5*d*v).tolist()
        obj["axis_segments"].append({"axis":axis,"relative_endpoints_vggt_units":[lo,hi],"relative_length_vggt_units":d})
        obj["axis_segments_metric"].append({"axis":axis,"relative_endpoints_vggt_units":[lo,hi],
            "relative_length_vggt_units":d,"estimated_length_m":d*scale,"unit":"m","estimate_status":"approximate_estimate"})
    obj["reprojection_refinement"]=diagnostic


def _qwen_support_evidence(qwen:dict[str,Any],qwen_views:dict[str,dict[str,Any]])->dict[tuple[str,str],dict[str,Any]]:
    evidence=defaultdict(lambda:{"views":set(),"groups":set(),"confidences":[],"relations":set()})
    raw=[]
    for row in qwen.get("relations",[]):raw.append(row)
    for view_id,view in qwen_views.items():
        for row in view.get("relations",[]):raw.append({**row,"view_id":view_id})
    for row in raw:
        if row.get("relation") not in {"supported_by","rests_on"}:continue
        subject=str(row.get("subject_object_id") or "");target=str(row.get("object_id") or "")
        if not subject or not target:continue
        views=row.get("supporting_views") or ([row.get("view_id")] if row.get("view_id") else [])
        item=evidence[(subject,target)]
        confidence=float(row.get("confidence_mean",row.get("confidence",0.0)) or 0.0)
        item["confidences"].append(confidence);item["relations"].add(str(row.get("relation")))
        for view_id in views:
            if not view_id:continue
            view_id=str(view_id);item["views"].add(view_id)
            group=str(qwen_views.get(view_id,{}).get("source_group") or view_id)
            item["groups"].add(group)
    return {key:{"view_count":len(value["views"]),"source_group_count":len(value["groups"]),
        "mean_confidence":float(np.mean(value["confidences"])) if value["confidences"] else 0.0,
        "views":sorted(value["views"]),"source_groups":sorted(value["groups"]),
        "relations":sorted(value["relations"])} for key,value in evidence.items()}


def _apply_relation_yaw_priors(boxes:dict[str,dict[str,Any]],points_by_object:dict[str,np.ndarray],
                               qwen:dict[str,Any],qwen_views:dict[str,dict[str,Any]])->list[dict[str,Any]]:
    diagnostics=[]
    for rel in qwen.get("relations",[]):
        kind=rel.get("relation")
        if kind not in {"parallel_to","perpendicular_to"}:continue
        a=str(rel.get("subject_object_id") or "");b=str(rel.get("object_id") or "")
        if a not in boxes or b not in boxes or a not in points_by_object:continue
        groups=rel.get("supporting_source_group_count",0)
        if int(groups or 0)<2 or float(rel.get("confidence_mean",rel.get("confidence",0)) or 0)<.80:continue
        ba,bb=boxes[a],boxes[b]
        ra=float(ba.get("pca_eigenvalue_ratio_LW") or 0.0)
        rb=float(bb.get("pca_eigenvalue_ratio_LW") or 0.0)
        if ra>=1.12 or rb<1.12:continue
        yaw_b=float(bb["yaw_rad"]); wanted=0.0 if kind=="parallel_to" else math.pi/2
        yaw=yaw_b+wanted
        axis_l=np.asarray([math.cos(yaw),math.sin(yaw)],float)
        axis_w=np.asarray([-axis_l[1],axis_l[0]],float)
        if float(axis_l@np.asarray((ba.get("local_axes") or {}).get("L",[1,0]),float)[:2])<0:axis_l=-axis_l;axis_w=-axis_w
        points=points_by_object[a]
        ql=np.percentile(points[:,:2]@axis_l,[2,98]);qw=np.percentile(points[:,:2]@axis_w,[2,98]);qh=np.percentile(points[:,2],[2,98])
        center_xy=axis_l*np.mean(ql)+axis_w*np.mean(qw)
        ba.update({"center":[float(center_xy[0]),float(center_xy[1]),float(np.mean(qh))],
            "yaw_rad":float(math.atan2(axis_l[1],axis_l[0])),
            "local_axes":{"L":axis_l.tolist(),"W":axis_w.tolist(),"H":[0,0,1]},
            "observed_extent":{"L":float(ql[1]-ql[0]),"W":float(qw[1]-qw[0]),"H":float(qh[1]-qh[0])},
            "orientation_prior_used":rel.get("relation_id")})
        diagnostics.append({"relation_id":rel.get("relation_id"),"subject_object_id":a,"object_id":b,
            "relation":kind,"status":"applied_to_ambiguous_subject_axis",
            "supporting_source_group_count":int(groups),"confidence":float(rel.get("confidence_mean",rel.get("confidence",0)) or 0)})
    return diagnostics


def _apply_support_priors(boxes:dict[str,dict[str,Any]],base_objects:dict[str,dict[str,Any]],
                          evidence:dict[tuple[str,str],dict[str,Any]],room:dict[str,Any],
                          scale:float)->list[dict[str,Any]]:
    audits=[]
    floor=float(room.get("floor_z_vggt_units",room.get("floor_z",0.0)))
    for (subject,target),info in evidence.items():
        if subject not in boxes:continue
        if boxes[subject].get("geometry_model")=="wall_plane":continue
        if info["source_group_count"]<2 or info["mean_confidence"]<.75:continue
        box=boxes[subject]; extent=box["observed_extent"]; center=np.asarray(box["center"],float)
        if target=="room_floor":support_z=floor
        elif target in boxes:support_z=float(boxes[target]["center"][2])+float(boxes[target]["observed_extent"]["H"])/2
        elif target in base_objects:
            base=base_objects[target];bc=base.get("center");bh=(base.get("observed_extent") or {}).get("H")
            if not isinstance(bc,list) or bh is None:continue
            support_z=float(bc[2])+float(bh)/2
        else:continue
        old_h=float(extent["H"]);bottom=center[2]-old_h/2;top=center[2]+old_h/2
        gap=bottom-support_z
        result={"subject_object_id":subject,"support_object_id":target,"support_z_vggt_units":support_z,
            "observed_bottom_z_vggt_units":float(bottom),"observed_top_z_vggt_units":float(top),
            "support_gap_vggt_units":float(gap),"source_group_count":info["source_group_count"],
            "mean_confidence":info["mean_confidence"],"status":"no_completion_needed"}
        if gap>.02:
            new_h=top-support_z
            if old_h<new_h<=2.5*old_h:
                center[2]=(top+support_z)/2;extent["H"]=float(new_h);box["center"]=center.tolist();box["observed_extent"]=extent
                box["support_completion"]={"support_object_id":target,"support_z_vggt_units":support_z,
                    "preserved_observed_top_z_vggt_units":float(top),"old_h_vggt_units":old_h,
                    "completed_h_vggt_units":float(new_h),"source_group_count":info["source_group_count"]}
                result.update({"status":"completed_hidden_bottom_from_multiview_support","completed_h_vggt_units":float(new_h),
                    "candidate_h_m":float(new_h*scale)})
        elif gap<-.02 and abs(gap)<.10:
            center[2]=support_z+old_h/2;box["center"]=center.tolist()
            result.update({"status":"snapped_small_support_gap","center_z_delta_vggt_units":float(center[2]-(bottom+old_h/2))})
        audits.append(result)
    return audits


def _source_points(obj_id:str,obs_rows:list[dict[str,Any]],view_masks:dict[tuple[str,str],dict[str,Any]],
                   points:np.ndarray,conf:np.ndarray,valid:np.ndarray,index:dict[str,int],
                   max_points:int)->list[dict[str,Any]]:
    rows=[]
    for obs in obs_rows:
        oid=str(obs["observation_id"]); view_id=str(obs["view_id"]); key=(obj_id,view_id)
        if key not in view_masks or view_id not in index:continue
        i=index[view_id]; mask=view_masks[key]["mask"]
        c=conf[i]; good=np.isfinite(c)&np.isfinite(points[i]).all(axis=2)&valid[i]&mask
        if not good.any():continue
        threshold=float(np.quantile(c[good],.35)); yy,xx=np.nonzero(good&(c>=threshold))
        picks=_sample_indices(len(xx),max_points)
        if not len(picks):continue
        rows.append({"observation_id":oid,"view_id":view_id,"source_group":view_masks[key]["source_group"],
            "points":points[i,yy[picks],xx[picks]].astype(np.float32),"mask_score":view_masks[key]["mask_score"]})
    return rows


def _align_axis_from_base(points:np.ndarray,base_obj:dict[str,Any])->dict[str,Any]|None:
    fit=robust_obb(points)
    if fit.get("center") is None:return None
    axes=fit["local_axes_room"]
    axis_a=np.asarray(axes["L"],dtype=np.float64)[:2]
    axis_b=np.asarray(axes["W"],dtype=np.float64)[:2]
    base_axes=base_obj.get("local_axes") or {}
    ref=np.asarray(base_axes.get("L",[1,0]),dtype=np.float64).reshape(-1)[:2]
    if np.linalg.norm(ref)>1e-8:ref/=np.linalg.norm(ref)
    else:ref=np.asarray([1.,0.])
    ratio=float(fit.get("pca_eigenvalue_ratio_LW") or 0.0)
    if ratio<1.12:
        axis_l=ref.copy();assignment="base_axis_prior"
    else:
        choose_b=abs(float(axis_b@ref))>abs(float(axis_a@ref))
        axis_l=axis_b.copy() if choose_b else axis_a.copy()
        assignment="W" if choose_b else "L"
    if float(axis_l@ref)<0:axis_l=-axis_l
    axis_w=np.asarray([-axis_l[1],axis_l[0]],dtype=np.float64)
    proj_l=points[:,:2]@axis_l;proj_w=points[:,:2]@axis_w;z=points[:,2]
    ql=np.percentile(proj_l,[2,98]);qw=np.percentile(proj_w,[2,98]);qh=np.percentile(z,[2,98])
    center_xy=axis_l*np.mean(ql)+axis_w*np.mean(qw)
    return {"center":[float(center_xy[0]),float(center_xy[1]),float(np.mean(qh))],
        "yaw_rad":float(math.atan2(axis_l[1],axis_l[0])),
        "local_axes":{"L":axis_l.tolist(),"W":axis_w.tolist(),"H":[0.,0.,1.]},
        "observed_extent":{"L":float(ql[1]-ql[0]),"W":float(qw[1]-qw[0]),"H":float(qh[1]-qh[0])},
        "pca_eigenvalue_ratio_LW":ratio,
        "orientation_identifiable_from_points":ratio>=1.12,
        "L_axis_selected_from_pca":assignment}


def _source_group_extent_ci(records:list[dict[str,Any]],box:dict[str,Any],seed:int=42)->dict[str,Any]:
    axes={}
    for k,v in box["local_axes"].items():
        axis=np.asarray(v,dtype=np.float64).reshape(-1)
        axes[k]=np.r_[axis,0.0] if axis.size==2 else axis
    by_group=defaultdict(list)
    for row in records:by_group[row["source_group"]].append(row["points"])
    per_group={a:[] for a in "LWH"}
    for group,chunks in by_group.items():
        p=np.concatenate(chunks);p=p[np.isfinite(p).all(axis=1)]
        if len(p)<30:continue
        for a in "LWH":
            q=np.percentile(p@axes[a],[2,98]);per_group[a].append(float(q[1]-q[0]))
    ci={}
    rng=np.random.default_rng(seed)
    for a,values in per_group.items():
        if len(values)>=3:
            draws=rng.choice(np.asarray(values),size=(1000,len(values)),replace=True)
            ci[a]=[float(x) for x in np.percentile(np.median(draws,axis=1),[2.5,97.5])]
        else:ci[a]=None
    return {"per_source_group_extent_vggt_units":per_group,"extent_ci95_vggt_units":ci}


def _update_prediction(obj:dict[str,Any],box:dict[str,Any],scale:float,scale_ci:list[float],
                       points:np.ndarray,source_records:list[dict[str,Any]],diagnostic:dict[str,Any])->None:
    obj["scene_reprojection_base_geometry"]={k:copy.deepcopy(obj.get(k)) for k in
        ("center","yaw_rad","local_axes","observed_extent","estimated_dimensions_m")}
    obj["center"]=box["center"];obj["center_x"],obj["center_y"],obj["center_z"]=box["center"]
    obj["yaw_rad"]=box["yaw_rad"];obj["yaw"]=box["yaw_rad"]
    obj["local_axes"]=box["local_axes"];obj["observed_extent"]=box["observed_extent"]
    extent_ci=_source_group_extent_ci(source_records,box)
    obj["uncertainty_method"]="bootstrap median of independent source-group masked point extents; 2-98% observed surface spans"
    obj["uncertainty_ci95"]=extent_ci["extent_ci95_vggt_units"]
    obj["estimated_dimensions_m"]={a:float(box["observed_extent"][a]*scale) for a in "LWH"}
    intervals={}
    for a in "LWH":
        ci=extent_ci["extent_ci95_vggt_units"].get(a)
        lo=float(ci[0])*float(scale_ci[0]) if ci else float(box["observed_extent"][a])*float(scale_ci[0])
        hi=float(ci[1])*float(scale_ci[1]) if ci else float(box["observed_extent"][a])*float(scale_ci[1])
        intervals[a]=[min(lo,hi),max(lo,hi)]
        info=obj.setdefault("dimensions",{}).setdefault(a,{})
        info.update({"value":None,"observed_extent_relative":float(box["observed_extent"][a]),
            "unit":"VGGT units","identifiability":"absolute_scale_not_identifiable",
            "reprojection_refined":True})
    obj["estimated_dimensions_interval95_m"]=intervals
    planar=diagnostic.get("planar_aspect_refinement") or {}
    if planar.get("applied"):
        category=str(obj.get("category","")).lower()
        obj["dimension_scope"]=("display_panel_excluding_stand" if category in {"monitor","television","tv","screen"}
            else "visible_planar_object_frame")
        obj["dimension_scope_evidence"]="multi-view frontal SAM-mask aspect with camera projection correction"
    for a in "LWH":
        rel=obj.setdefault("relative_dimensions",{}).get(a)
        value=float(box["observed_extent"][a]) if box["observed_extent"].get(a) is not None else None
        if isinstance(rel,dict):
            rel.update({"value":value,"observed_extent_relative":value,"unit":"VGGT units"})
        else:
            obj["relative_dimensions"][a]=value
    obj["axis_segments"]=[];obj["axis_segments_metric"]=[]
    c=np.asarray(box["center"],dtype=np.float64)
    for a in "LWH":
        v=np.asarray(box["local_axes"][a],dtype=np.float64).reshape(-1)
        if v.size==2:v=np.r_[v,0.0]
        d=float(box["observed_extent"][a])
        lo=(c-.5*d*v).tolist();hi=(c+.5*d*v).tolist()
        obj["axis_segments"].append({"axis":a,"relative_endpoints_vggt_units":[lo,hi],
            "relative_length_vggt_units":d,"unit":"VGGT units"})
        obj["axis_segments_metric"].append({"axis":a,"relative_endpoints_vggt_units":[lo,hi],
            "relative_length_vggt_units":d,"estimated_length_m":d*scale,"unit":"m",
            "estimate_status":"approximate_estimate"})
    obj["reprojection_refinement"]=diagnostic


def run(base_metric_root:Path,slam_root:Path,project_root:Path,association_path:Path,
        qwen_relations_path:Path,out:Path,max_points_per_view:int=512)->dict[str,Any]:
    base_metric_root=base_metric_root.resolve();slam_root=slam_root.resolve();project_root=project_root.resolve()
    association_path=association_path.resolve();qwen_relations_path=qwen_relations_path.resolve();out=out.resolve()
    if out.exists():raise FileExistsError(f"refusing to overwrite refined geometry candidate: {out}")
    _,base_freeze_sha=_verify_freeze(base_metric_root,"V3_METRIC_PREDICTIONS_FROZEN")
    slam_freeze,slam_freeze_sha=_verify_freeze(slam_root,"VGGT_SLAM_GEOMETRY_FROZEN")
    if slam_freeze.get("prediction_freeze_sha256")!=base_freeze_sha:
        raise RuntimeError("VGGT-SLAM map belongs to a different V3 prediction freeze")
    prediction=json.loads((base_metric_root/"predictions_metric.json").read_text(encoding="utf-8"))
    objects={x["physical_object_id"]:copy.deepcopy(x) for x in prediction.get("objects",[])}
    scale_doc=json.loads((base_metric_root/"v3_metric_scale_summary.json").read_text(encoding="utf-8"))
    scale=float(scale_doc["scale_m_per_vggt_unit"]);scale_ci=scale_doc.get("scale_ci95") or [scale*.8,scale*1.2]
    image_rows={r["observation_id"]:r for r in _read_rows(project_root/"inference_image_list.csv")}
    qwen=json.loads(qwen_relations_path.read_text(encoding="utf-8"))
    qwen_views={str(v["view_id"]):v for v in qwen.get("per_view",[])}
    qwen_visibility={};qwen_occluded=set()
    for view_id,view in qwen_views.items():
        for item in view.get("object_visibility",[]):qwen_visibility[(view_id,str(item.get("physical_object_id")))]=_vis_state(item.get("state"))
        for rel in view.get("relations",[]):
            if rel.get("relation") in {"occluded_by","behind"} and rel.get("subject_object_id"):
                qwen_occluded.add((view_id,str(rel["subject_object_id"])))
    assoc=json.loads(association_path.read_text(encoding="utf-8"))
    obs_rows=assoc.get("observation_associations",[])
    occluded_by_view=defaultdict(set)
    obs_by_id={str(x.get("observation_id")):x for x in obs_rows}
    for edge in assoc.get("occlusion_graph",[]):
        behind=obs_by_id.get(str(edge.get("behind_observation_id")))
        if behind:occluded_by_view[str(edge.get("view_id"))].add(str(behind.get("physical_object_id")))

    base_camera_doc=json.loads((project_root/"camera_poses.json").read_text(encoding="utf-8"))
    base_cam_rows={str(x["observation_id"]):x for x in base_camera_doc.get("poses",[])}
    slam_geometry=np.load(slam_root/"backend_output"/"geometry_vggt_slam.npz",allow_pickle=False)
    slam_ids=[str(x) for x in slam_geometry["observation_ids"].tolist()];slam_index={x:i for i,x in enumerate(slam_ids)}
    slam_camera_doc=json.loads((slam_root/"backend_output"/"camera_poses_vggt_slam.json").read_text(encoding="utf-8"))
    sim_data,base_cameras,slam_rows=_camera_contexts_from_slam(slam_root,base_camera_doc)
    candidate_points=sim_data["points_room"];candidate_conf=sim_data["conf"];candidate_valid=sim_data["valid"]
    candidate_cameras=sim_data["cameras"];candidate_depth=_depth_buffers(candidate_points,candidate_conf,candidate_valid,candidate_cameras,slam_ids)

    base_geometry=np.load(project_root/"baseline_v2"/"inference_runs"/"run_001"/"model_outputs"/"reconstruction_retry"/"geometry.npz",allow_pickle=False)
    base_ids=[str(x) for x in base_geometry["observation_ids"].tolist()];base_index={x:i for i,x in enumerate(base_ids)}
    room=json.loads((project_root/"baseline_v2"/"room_frame.json").read_text(encoding="utf-8"))
    origin=np.asarray(room.get("origin_world_vggt",[0,0,0]),float);Rwr=np.asarray(room.get("R_world_to_room",np.eye(3)),float)
    base_points=(base_geometry["world_points"].astype(np.float32)-origin.astype(np.float32))@Rwr.astype(np.float32)
    base_conf=base_geometry["conf"].astype(np.float32)
    base_valid=np.isfinite(base_points).all(axis=3)&np.isfinite(base_conf)
    base_depth=_depth_buffers(base_points,base_conf,base_valid,base_cameras,base_ids)

    mask_root=project_root/"baseline_v2"/"inference_runs"/"run_001"/"model_outputs"/"sam3"/"masks"
    qwen_detection_root=project_root/"baseline_v2"/"inference_runs"/"run_001"/"model_outputs"/"qwen"
    cache={};qwen_detection_cache={};view_masks={};assoc_by_obj=defaultdict(list)
    from geometry_core import transform_mask_to_network
    for row in obs_rows:
        oid=str(row.get("physical_object_id"));view_id=str(row.get("view_id"))
        if oid not in objects or view_id not in image_rows or view_id not in slam_index or view_id not in base_index:continue
        image=image_rows[view_id];stem=Path(image["normalized_path"]).stem
        if stem not in cache:
            p=mask_root/f"{stem}.npz"
            if not p.is_file():cache[stem]=None
            else:
                with np.load(p,allow_pickle=False) as a:cache[stem]=a["masks"].astype(bool)
        masks=cache[stem];local=int(row.get("local_observation_index",0))
        if masks is None or local>=len(masks):continue
        mask=transform_mask_to_network(masks[local],pad_transform(int(image["width_px"]),int(image["height_px"])))
        if stem not in qwen_detection_cache:
            qpath=qwen_detection_root/f"{stem}.json"
            qwen_detection_cache[stem]=(json.loads(qpath.read_text(encoding="utf-8"))
                if qpath.is_file() else None)
        qwen_doc=qwen_detection_cache[stem]
        qwen_instance=(qwen_doc.get("furniture",[])[local] if qwen_doc is not None
            and local<len(qwen_doc.get("furniture",[])) else {})
        inside=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,3)
        outside=cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,3)
        qstate=qwen_visibility.get((view_id,oid),_vis_state(row.get("visible")))
        full=(qstate=="full" and _vis_state(row.get("visible"))=="full" and not _truthy(row.get("truncated")))
        vrow={"object_id":oid,"view_id":view_id,"source_group":str(qwen_views.get(view_id,{}).get("source_group") or image.get("source_video") or view_id),
            "mask":mask,"inside_distance":inside,"outside_distance":outside,"full_visible":full,
            "relation_occluded":(view_id,oid) in qwen_occluded or oid in occluded_by_view[view_id],
            "mask_score":float(row.get("mask_score") or .5),"truncated":_truthy(row.get("truncated")),"visibility":qstate,
            "qwen_instance_visible":str(qwen_instance.get("visible","unknown")).lower(),
            "qwen_visual_description":str(qwen_instance.get("visual_description", "")),
            "qwen_bbox_px":qwen_instance.get("bbox_px")}
        view_masks[(oid,view_id)]=vrow;assoc_by_obj[oid].append(row)

    base_point_sources=defaultdict(list);candidate_point_sources=defaultdict(list)
    for oid,rows in assoc_by_obj.items():
        for row in rows:
            view_id=str(row["view_id"]);key=(oid,view_id);v=view_masks[key]
            mask=v["mask"]
            for source_name,points,confidence,valid,index,store in (
                ("base",base_points,base_conf,base_valid,base_index,base_point_sources),
                ("candidate",candidate_points,candidate_conf,candidate_valid,slam_index,candidate_point_sources)):
                i=index[view_id];c=confidence[i]
                good=valid[i]&np.isfinite(points[i]).all(axis=2)&np.isfinite(c)&mask
                if not good.any():continue
                threshold=float(np.quantile(c[good],.35)); yy,xx=np.nonzero(good&(c>=threshold))
                pick=_sample_indices(len(xx),max_points_per_view)
                if not len(pick):continue
                store[oid].append({"observation_id":str(row["observation_id"]),"view_id":view_id,
                    "source_group":v["source_group"],"points":points[i,yy[pick],xx[pick]].astype(np.float32),
                    "mask_score":v["mask_score"]})

    obj_diagnostics=[]; point_metric_rows=[]; candidate_boxes={}; candidate_points_by_obj={}
    source_group_views_by_obj=defaultdict(lambda:defaultdict(list))
    for (oid,view_id),ctx in view_masks.items():
        source_group_views_by_obj[oid][ctx["source_group"]].append(ctx)
    for oid,obj in objects.items():
        base_records=base_point_sources.get(oid,[]); candidate_records=candidate_point_sources.get(oid,[])
        group_views=source_group_views_by_obj.get(oid,{})
        base_count=sum(len(x["points"]) for x in base_records)
        candidate_count=sum(len(x["points"]) for x in candidate_records)
        loo=_leave_one_group_out(base_records,candidate_records,group_views,base_cameras,candidate_cameras,
            base_depth,candidate_depth) if len(group_views)>=2 else {
                "baseline":{"heldout_group_count":0,"mean_outside_mask_rate":None,
                    "mean_group_median_outside_distance_px":None,"groups":[]},
                "candidate_filtered":{"heldout_group_count":0,"mean_outside_mask_rate":None,
                    "mean_group_median_outside_distance_px":None,"groups":[]}}
        point_metric_rows.extend(_rows_for_group_metrics(oid,loo))
        b_rate=loo["baseline"].get("mean_outside_mask_rate")
        c_rate=loo["candidate_filtered"].get("mean_outside_mask_rate")
        b_dist=loo["baseline"].get("mean_group_median_outside_distance_px")
        c_dist=loo["candidate_filtered"].get("mean_group_median_outside_distance_px")
        loo_groups=min(loo["baseline"].get("heldout_group_count",0),loo["candidate_filtered"].get("heldout_group_count",0))
        improved=False
        if loo_groups>=2 and b_rate is not None and c_rate is not None:
            rate_gain=float(b_rate-c_rate)
            distance_gain=(None if b_dist is None else float(b_dist-(c_dist if c_dist is not None else 0.0)))
            improved=((rate_gain>=.01 and (b_dist is None or c_dist is None or c_dist<=b_dist+.25)) or
                (distance_gain is not None and distance_gain>=.5 and c_rate<=b_rate+.01))
        keep_masks={}; filter_audits=[]; filtered_records=[]
        for rec in candidate_records:
            keep,audit=_filter_record(rec,group_views,candidate_cameras,candidate_depth)
            keep_masks[rec["observation_id"]]=keep;filter_audits.append(audit)
            filtered_records.append({**rec,"points":rec["points"][keep]})
        filtered_points=[r["points"] for r in filtered_records if len(r["points"])]
        points=np.concatenate(filtered_points,axis=0) if filtered_points else np.empty((0,3),np.float32)
        geometry_model=str(obj.get("geometry_model") or "observed_surface_obb")
        box=None; silhouette_gate={"status":"not_run","passed":False}
        silhouette_optimization={"status":"not_run"};planar_aspect_diagnostic={"status":"not_run"}
        mask_loso_diagnostic={"status":"not_attempted","passed":False}
        if improved and len(points)>=30 and len(group_views)>=3:
            if geometry_model=="wall_plane":box=_fit_wall_plane(points)
            else:box=_align_axis_from_base(points,obj)
            if box is not None:
                old_center=obj.get("center");old_ext=obj.get("observed_extent") or {}
                new_ext=box.get("observed_extent") or {}
                ratios=[float(new_ext[a])/float(old_ext[a]) for a in "LWH"
                    if new_ext.get(a) is not None and old_ext.get(a) not in (None,0)]
                center_delta=(float(np.linalg.norm(np.asarray(box["center"],float)-np.asarray(old_center,float)))
                    if isinstance(old_center,list) and len(old_center)==3 else 0.0)
                plausible=(all(.35<=r<=2.5 for r in ratios) and center_delta<=max(.5,.75*float(np.linalg.norm(
                    [float(old_ext.get(a) or 0) for a in "LWH"]))))
                if plausible:
                    silhouette_views=[view for rows in group_views.values() for view in rows]
                    box,silhouette_optimization=_optimize_box_extents_to_masks(box,silhouette_views,candidate_cameras)
                    box,planar_aspect_diagnostic=refine_planar_aspect(box,obj,silhouette_views,
                        candidate_cameras,_optimize_box_extents_to_masks)
                    planar_view_ids=set(planar_aspect_diagnostic.get("selected_view_ids",[]))
                    gate_views=([view for view in silhouette_views if view.get("view_id") in planar_view_ids]
                        if planar_aspect_diagnostic.get("applied") and planar_view_ids else silhouette_views)
                    min_silhouette_views=(1 if planar_aspect_diagnostic.get("applied")
                        and planar_aspect_diagnostic.get("best_frontality",0)>=.95 else 2)
                    silhouette_tolerance=(.06 if planar_aspect_diagnostic.get("ratio_measurement_method")
                        =="qwen_confirmed_active_display_face_sam_mask_bbox" else .02)
                    coverage_tolerance=(.18 if planar_aspect_diagnostic.get("ratio_measurement_method")
                        =="qwen_confirmed_active_display_face_sam_mask_bbox" else silhouette_tolerance)
                    minimum_coverage=(.75 if planar_aspect_diagnostic.get("ratio_measurement_method")
                        =="qwen_confirmed_active_display_face_sam_mask_bbox" else 0.0)
                    base_box={"center":obj.get("center"),"local_axes":obj.get("local_axes"),
                        "observed_extent":obj.get("observed_extent")}
                    silhouette_gate=_symmetric_silhouette_gate(base_box,box,
                        gate_views,candidate_cameras,tolerance=silhouette_tolerance,
                        min_view_count=min_silhouette_views,coverage_tolerance=coverage_tolerance,
                        minimum_mask_coverage=minimum_coverage)
                    if silhouette_gate.get("passed"):
                        candidate_boxes[oid]=box;candidate_points_by_obj[oid]=points
                    else:
                        box=None;improved=False
                else:
                    box=None;improved=False
        if box is None and len(points)>=30 and len(group_views)>=3:
            base_box={"center":obj.get("center"),"local_axes":obj.get("local_axes"),
                "observed_extent":obj.get("observed_extent")}
            if obj.get("wall_plane") is not None:base_box["wall_plane"]=obj.get("wall_plane")
            axes_to_optimize=("L","H") if geometry_model=="wall_plane" else ("L","W","H")
            fallback_box,mask_loso_diagnostic=_leave_one_group_out_mask_extent_refine(
                base_box,group_views,candidate_cameras,axes_to_optimize)
            if mask_loso_diagnostic.get("passed"):
                box=fallback_box;candidate_boxes[oid]=box;candidate_points_by_obj[oid]=points;improved=True
                full_views=[view for rows in group_views.values() for view in rows
                    if _silhouette_evidence_view(view)]
                silhouette_gate=_symmetric_silhouette_gate(base_box,box,full_views,candidate_cameras)
                if not silhouette_gate.get("passed"):
                    box=None;candidate_boxes.pop(oid,None);candidate_points_by_obj.pop(oid,None);improved=False
        removed=sum(a["rejected_points"] for a in filter_audits)
        status="reprojection_consensus_candidate" if oid in candidate_boxes else (
            "baseline_retained_insufficient_multiview_evidence" if loo_groups<2 or len(group_views)<3 else
            "baseline_retained_insufficient_full_view_silhouette_evidence" if silhouette_gate.get("status")=="insufficient_full_visible_views" else
            "baseline_retained_symmetric_silhouette_gate" if silhouette_gate.get("status")=="candidate_underfits_or_misaligns_2d_mask" else
            "baseline_retained_projection_not_improved" if not improved else
            "baseline_retained_geometry_gate")
        obj_diagnostics.append({"physical_object_id":oid,"category":obj.get("category"),
            "geometry_model":geometry_model,"view_count":len({r["view_id"] for r in candidate_records}),
            "source_group_count":len({r["source_group"] for r in candidate_records}),
            "base_mask_supported_point_count":base_count,"slam_mask_supported_point_count":candidate_count,
            "slam_points_rejected_by_multi_view_votes":removed,"filtered_slam_point_count":int(len(points)),
            "heldout_source_group_count":loo_groups,"baseline_heldout_outside_mask_rate":b_rate,
            "candidate_heldout_outside_mask_rate":c_rate,"baseline_median_outside_distance_px":b_dist,
            "candidate_median_outside_distance_px":c_dist,"projection_improved":improved,
            "candidate_center_vggt_room":box.get("center") if box else None,
            "candidate_extent_vggt_room":box.get("observed_extent") if box else None,
            "symmetric_silhouette_optimization":silhouette_optimization,
            "planar_aspect_refinement":planar_aspect_diagnostic,
            "leave_one_group_out_mask_extent_refinement":mask_loso_diagnostic,
            "symmetric_silhouette_gate":silhouette_gate,
            "status":status})

    # Apply qualitative relationships only when Qwen supports them from two or
    # more independent capture groups. Occlusion already participated in point
    # voting; these factors resolve ambiguous yaw or hidden support-side height.
    orientation_audits=_apply_relation_yaw_priors(candidate_boxes,candidate_points_by_obj,qwen,qwen_views)
    support_evidence=_qwen_support_evidence(qwen,qwen_views)
    support_audits=_apply_support_priors(candidate_boxes,objects,support_evidence,room,scale)
    diag_by_id={r["physical_object_id"]:r for r in obj_diagnostics}
    for oid in list(candidate_boxes):
        box=candidate_boxes[oid];obj=objects[oid];diag=diag_by_id[oid]
        views=[view for rows in source_group_views_by_obj.get(oid,{}).values() for view in rows]
        planar=diag.get("planar_aspect_refinement") or {}
        planar_view_ids=set(planar.get("selected_view_ids",[]))
        if planar.get("applied") and planar_view_ids:
            views=[view for view in views if view.get("view_id") in planar_view_ids]
        final_tolerance=(.06 if planar.get("ratio_measurement_method")
            =="qwen_confirmed_active_display_face_sam_mask_bbox" else .02)
        final_coverage_tolerance=(.18 if planar.get("ratio_measurement_method")
            =="qwen_confirmed_active_display_face_sam_mask_bbox" else final_tolerance)
        final_minimum_coverage=(.75 if planar.get("ratio_measurement_method")
            =="qwen_confirmed_active_display_face_sam_mask_bbox" else 0.0)
        final_gate=_symmetric_silhouette_gate({"center":obj.get("center"),
            "local_axes":obj.get("local_axes"),"observed_extent":obj.get("observed_extent")},
            box,views,candidate_cameras,tolerance=final_tolerance,
            coverage_tolerance=final_coverage_tolerance,minimum_mask_coverage=final_minimum_coverage,
            min_view_count=(1 if planar.get("applied")
                and planar.get("best_frontality",0)>=.95 else 2))
        diag["symmetric_silhouette_gate_after_relations"] = final_gate
        if not final_gate.get("passed"):
            del candidate_boxes[oid]
            candidate_points_by_obj.pop(oid,None)
            diag["status"]="baseline_retained_post_relation_symmetric_silhouette_gate"
    for oid,box in candidate_boxes.items():
        obj=objects[oid];diag=diag_by_id[oid]
        diag["status"]="reprojection_consensus_promoted_to_candidate"
        diag["support_completion"]=box.get("support_completion")
        diag["orientation_prior_used"]=box.get("orientation_prior_used")
        if box.get("wall_plane") is not None:
            _update_plane_prediction(obj,box,scale,scale_ci,{**diag,"source":"VGGT-SLAM+SAM/Qwen cross-view consensus"})
        else:
            _update_prediction(obj,box,scale,scale_ci,candidate_points_by_obj[oid],
                [r for r in candidate_point_sources[oid] if len(r["points"])],
                {**diag,"source":"VGGT-SLAM+SAM/Qwen cross-view consensus",
                 "point_reprojection_metric":"leave-one-source-group-out SAM mask outside rate",
                 "interaction_evidence_used":{"occlusion":True,"support":bool(box.get("support_completion")),
                     "parallel_perpendicular":bool(box.get("orientation_prior_used"))}})

    # Per-relation geometric checks are diagnostic gates, not forced corrections.
    relation_checks=[]
    for rel in qwen.get("relations",[]):
        a=str(rel.get("subject_object_id") or "");b=str(rel.get("object_id") or "")
        if a not in candidate_boxes or b not in candidate_boxes:continue
        kind=rel.get("relation")
        if kind not in {"parallel_to","perpendicular_to","above","below","touching","adjacent_to","behind","in_front_of","occluded_by"}:continue
        ca=candidate_boxes[a]["center"];cb=candidate_boxes[b]["center"]
        ea=candidate_boxes[a]["observed_extent"];eb=candidate_boxes[b]["observed_extent"]
        row={"relation_id":rel.get("relation_id"),"subject_object_id":a,"object_id":b,
            "relation":kind,"confidence":rel.get("confidence_mean",rel.get("confidence")),
            "supporting_view_count":rel.get("supporting_view_count"),
            "supporting_source_group_count":rel.get("supporting_source_group_count")}
        if kind in {"parallel_to","perpendicular_to"}:
            ya=float(candidate_boxes[a].get("yaw_rad") or 0);yb=float(candidate_boxes[b].get("yaw_rad") or 0)
            delta=abs((ya-yb+math.pi/2)%math.pi-math.pi/2)
            wanted=0.0 if kind=="parallel_to" else math.pi/2
            row["yaw_relation_residual_deg"]=float(abs(delta-wanted)*180/math.pi)
            row["status"]="satisfied" if row["yaw_relation_residual_deg"]<15 else "conflict_or_ambiguous"
        elif kind in {"above","below"}:
            za=float(ca[2]);zb=float(cb[2]);row["center_height_delta_vggt_units"]=za-zb
            row["status"]="candidate_geometry_recorded"
        else:row["status"]="visibility_or_contact_recorded_no_pose_forcing"
        relation_checks.append(row)

    out.mkdir(parents=True,exist_ok=False)
    out_prediction=out/"predictions_metric.json"
    prediction["objects"]=[objects[x["physical_object_id"]] for x in prediction.get("objects",[])]
    prediction["geometry_backend_candidate"]="VGGT-SLAM 2.0 + multi-view SAM/Qwen point consensus"
    prediction["ground_truth_used"]=False
    prediction["base_prediction_freeze_sha256"]=base_freeze_sha
    prediction["slam_geometry_freeze_sha256"]=slam_freeze_sha
    out_prediction.write_text(json.dumps(prediction,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for name in ("scale_route.json","scale_fusion_diagnostics.json","v3_metric_scale_summary.json"):
        shutil.copy2(base_metric_root/name,out/name)
    # Keep the SLAM map and its aligned cameras beside the new boxes so the
    # frozen projection evaluator can use the same geometry/camera pair.
    candidate_transforms=np.asarray(slam_geometry["transforms"],dtype=np.float64)
    candidate_sizes=np.asarray(slam_geometry["original_sizes"],dtype=np.int32)
    aligned_E=np.stack([candidate_cameras[x]["E"] for x in slam_ids])
    aligned_K=np.stack([candidate_cameras[x]["K"] for x in slam_ids])
    aligned_c2w=np.stack([candidate_cameras[x]["c2w"] for x in slam_ids])
    aligned_K_original=np.stack([np.linalg.inv(candidate_transforms[i])@aligned_K[i] for i in range(len(slam_ids))])
    aligned_depth=np.stack([candidate_depth[x] for x in slam_ids]).astype(np.float32)
    aligned_geometry_path=out/"geometry_vggt_slam_aligned.npz"
    np.savez_compressed(aligned_geometry_path,world_points=candidate_points.astype(np.float32),
        conf=candidate_conf.astype(np.float32),valid_masks=candidate_valid,depth=aligned_depth,
        ext=aligned_E,intr=aligned_K,intr_original=aligned_K_original,
        transforms=candidate_transforms,original_sizes=candidate_sizes,camera_to_world=aligned_c2w,
        rgb_net=slam_geometry["rgb_net"],observation_ids=np.asarray(slam_ids,dtype="U128"))
    aligned_pose_rows=[]
    for view_id in slam_ids:
        source=slam_rows[view_id];camera=candidate_cameras[view_id];image=image_rows[view_id]
        aligned_pose_rows.append({"observation_id":view_id,"image":image["normalized_path"],
            "source_kind":image.get("source_kind"),"ext_world_to_camera_room":camera["E"].tolist(),
            "camera_to_world_room":camera["c2w"].tolist(),"intrinsics_original_px":aligned_K_original[slam_index[view_id]].tolist(),
            "intrinsics_network_518":camera["K"].tolist(),"candidate_backend":"VGGT-SLAM 2.0"})
    aligned_camera_path=out/"camera_poses_vggt_slam_aligned.json"
    aligned_camera_path.write_text(json.dumps({"coordinate_frame":"V3 room frame via robust camera-center Sim(3) alignment",
        "scale_status":"relative map aligned to frozen V3 camera gauge; metric scale inherited separately",
        "ground_truth_used":False,"poses":aligned_pose_rows},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    aligned_room_path=out/"room_frame_vggt_slam_aligned.json"
    aligned_room_path.write_text(json.dumps({"origin_world_vggt":[0.0,0.0,0.0],
        "R_world_to_room":np.eye(3).tolist(),"coordinate_convention":"X/Y horizontal, Z up; already aligned to V3 room frame",
        "ground_truth_used":False},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    summary={"status":"V3_SLAM_OBJECT_REPROJECTION_CANDIDATE_COMPLETE",
        "base_prediction_freeze_sha256":base_freeze_sha,"slam_geometry_freeze_sha256":slam_freeze_sha,
        "ground_truth_used":False,"metric_scale_m_per_vggt_unit_unchanged":scale,
        "map_alignment":{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in sim_data["alignment"].items()},
        "object_count":len(objects),"candidate_objects_promoted":len(candidate_boxes),
        "objects_with_heldout_projection_metrics":sum(r["heldout_source_group_count"]>=2 for r in obj_diagnostics),
        "baseline_mean_object_heldout_outside_mask_rate":float(np.mean([r["baseline_heldout_outside_mask_rate"] for r in obj_diagnostics
            if r["baseline_heldout_outside_mask_rate"] is not None])) if any(r["baseline_heldout_outside_mask_rate"] is not None for r in obj_diagnostics) else None,
        "candidate_mean_object_heldout_outside_mask_rate":float(np.mean([r["candidate_heldout_outside_mask_rate"] for r in obj_diagnostics
            if r["candidate_heldout_outside_mask_rate"] is not None])) if any(r["candidate_heldout_outside_mask_rate"] is not None for r in obj_diagnostics) else None,
        "relation_occluded_view_object_count":len(qwen_occluded)+sum(len(v) for v in occluded_by_view.values()),
        "support_relations_examined":len(support_evidence),"support_completions_applied":sum(x["status"]=="completed_hidden_bottom_from_multiview_support" for x in support_audits),
        "orientation_priors_applied":len(orientation_audits),"curved_image_edges_forced_to_straight_3d":False,
        "distortion_metadata_available":False,"promotion_rule":"only use a new OBB if leave-one-source-group-out cross-view SAM mask error improves and geometry plausibility gates pass"}
    summary_path=out/"refinement_summary.json"
    summary_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    alignment_path=out/"sim3_alignment.json"
    alignment_path.write_text(json.dumps({k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in sim_data["alignment"].items()},
        ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    with (out/"object_refinement_diagnostics.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        fields=list(obj_diagnostics[0].keys()) if obj_diagnostics else ["empty"]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(obj_diagnostics)
    with (out/"point_reprojection_by_group.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        fields=list(point_metric_rows[0].keys()) if point_metric_rows else ["empty"]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(point_metric_rows)
    support_evidence_json={f"{subject}|{target}":value for (subject,target),value in support_evidence.items()}
    (out/"relation_constraints_used.json").write_text(json.dumps({"support_evidence":support_evidence_json,
        "support_audits":support_audits,"orientation_priors":orientation_audits,
        "relation_geometry_checks":relation_checks,"ground_truth_used":False},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze_files=sorted(p for p in out.rglob("*") if p.is_file() and p.name not in
        {"V3_METRIC_PREDICTIONS_FROZEN.json","V3_METRIC_PREDICTIONS_FROZEN.sha256"})
    freeze={"freeze_schema":"GeoFactor V3 point reprojection refinement candidate v1",
        "status":"FROZEN_V3_SLAM_POINT_REFINEMENT_CANDIDATE_NOT_PROMOTED",
        "base_prediction_freeze_sha256":base_freeze_sha,"slam_geometry_freeze_sha256":slam_freeze_sha,
        "ground_truth_used":False,"candidate_promoted_to_production":False,
        "files":[{"path":p.relative_to(out).as_posix(),"bytes":p.stat().st_size,"sha256":_sha256(p)} for p in freeze_files]}
    freeze_path=out/"V3_METRIC_PREDICTIONS_FROZEN.json"
    freeze_path.write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze_sha=_sha256(freeze_path)
    (out/"V3_METRIC_PREDICTIONS_FROZEN.sha256").write_text(f"{freeze_sha}  {freeze_path.name}\n",encoding="ascii")
    return {"status":freeze["status"],"out":str(out),"prediction_freeze_sha256":freeze_sha,
        "candidate_objects_promoted":len(candidate_boxes),"summary_file":str(summary_path)}


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-metric-root",type=Path,required=True)
    parser.add_argument("--slam-root",type=Path,required=True)
    parser.add_argument("--project-root",type=Path,required=True)
    parser.add_argument("--association-path",type=Path,required=True)
    parser.add_argument("--qwen-relations",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--max-points-per-view",type=int,default=512)
    args=parser.parse_args()
    result=run(args.base_metric_root,args.slam_root,args.project_root,args.association_path,
        args.qwen_relations,args.out,args.max_points_per_view)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
