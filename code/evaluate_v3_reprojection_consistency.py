"""Project frozen V3 3D cuboid edges onto Office RGB images and measure image-space consistency."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import re
import shutil
import sys
from collections import Counter,defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image,ImageDraw,ImageFont

CODE_ROOT=Path(__file__).resolve().parent
if str(CODE_ROOT) not in sys.path:sys.path.insert(0,str(CODE_ROOT))

AXIS_RGB={"L":(235,45,45),"W":(30,200,70),"H":(40,105,245)}
MATCH_RGB=(40,230,100);MISMATCH_RGB=(255,55,210);OCCLUDED_RGB=(185,185,185)


def _sha256(path:Path)->str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):digest.update(block)
    return digest.hexdigest()


def _verify_metric_freeze(metric_root:Path)->tuple[dict[str,Any],str]:
    freeze_path=metric_root/"V3_METRIC_PREDICTIONS_FROZEN.json"
    sidecar=metric_root/"V3_METRIC_PREDICTIONS_FROZEN.sha256"
    if not freeze_path.is_file() or not sidecar.is_file():
        raise RuntimeError("V3 metric predictions must be frozen before reprojection analysis")
    digest=_sha256(freeze_path)
    if sidecar.read_text(encoding="ascii").split()[0]!=digest:
        raise RuntimeError("V3 metric freeze SHA-256 mismatch")
    freeze=json.loads(freeze_path.read_text(encoding="utf-8"))
    for row in freeze.get("files",[]):
        path=metric_root/Path(row["path"])
        if not path.is_file() or path.stat().st_size!=row.get("bytes") or _sha256(path)!=row.get("sha256"):
            raise RuntimeError(f"V3 frozen prediction changed: {row.get('path')}")
    return freeze,digest


def _build_room_projection_geometry(geometry_path:Path,room_frame_path:Path,camera_poses_path:Path,
                                    out_path:Path,confidence_quantile:float=.35)->dict[str,Any]:
    geom=np.load(geometry_path,allow_pickle=False)
    room=json.loads(room_frame_path.read_text(encoding="utf-8"))
    camera_doc=json.loads(camera_poses_path.read_text(encoding="utf-8"))
    pose_by_id={str(row["observation_id"]):row for row in camera_doc.get("poses",[])}
    ids=[str(x) for x in geom["observation_ids"].tolist()]
    if not ids or any(key not in pose_by_id for key in ids):
        missing=[key for key in ids if key not in pose_by_id]
        raise ValueError(f"camera poses missing VGGT views: {missing[:8]}")
    world=geom["world_points"].astype(np.float64)
    conf=geom["conf"].astype(np.float32)
    n,h,w,_=world.shape
    transforms=np.asarray(geom["transforms"],dtype=np.float64)
    origin=np.asarray(room.get("origin_world_vggt",[0,0,0]),dtype=np.float64)
    Rwr=np.asarray(room.get("R_world_to_room",np.eye(3)),dtype=np.float64)
    ext=[];intr=[];depth=np.full((n,h,w),np.nan,dtype=np.float32)
    conf_quantiles=[]
    for index,view_id in enumerate(ids):
        pose=pose_by_id[view_id]
        E=np.asarray(pose["ext_world_to_camera_room"],dtype=np.float64)
        K=np.asarray(pose["intrinsics_original_px"],dtype=np.float64)
        ext.append(E);intr.append(K)
        pts=world[index].reshape(-1,3)
        confidence=conf[index].reshape(-1)
        valid=np.isfinite(pts).all(axis=1)&np.isfinite(confidence)
        if not valid.any():continue
        threshold=float(np.quantile(confidence[valid],confidence_quantile))
        conf_quantiles.append(threshold)
        valid&=confidence>=threshold
        room_points=(pts[valid]-origin)@Rwr
        cam=room_points@E[:,:3].T+E[:,3]
        z=cam[:,2]
        positive=np.isfinite(cam).all(axis=1)&(z>1e-5)
        if not positive.any():continue
        cam=cam[positive];z=z[positive]
        uv=np.empty((len(z),2),dtype=np.float64)
        uv[:,0]=K[0,0]*cam[:,0]/z+K[0,2]
        uv[:,1]=K[1,1]*cam[:,1]/z+K[1,2]
        affine=transforms[index]
        net=uv@affine[:2,:2].T+affine[:2,2]
        ix=np.rint(net[:,0]).astype(np.int64);iy=np.rint(net[:,1]).astype(np.int64)
        inside=np.isfinite(net).all(axis=1)&(ix>=0)&(ix<w)&(iy>=0)&(iy<h)
        if not inside.any():continue
        flat=np.full(h*w,np.inf,dtype=np.float32)
        np.minimum.at(flat,iy[inside]*w+ix[inside],z[inside].astype(np.float32))
        frame=flat.reshape(h,w);frame[~np.isfinite(frame)]=np.nan
        depth[index]=frame
    out_path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out_path,observation_ids=np.asarray(ids,dtype="U"),
        ext=np.asarray(ext,dtype=np.float64),intr_original=np.asarray(intr,dtype=np.float64),
        depth=depth,transforms=transforms)
    return {"view_count":n,"network_depth_shape":[h,w],
        "depth_valid_pixel_fraction":float(np.isfinite(depth).mean()),
        "confidence_filter_quantile":confidence_quantile,"confidence_threshold_median":
            float(np.median(conf_quantiles)) if conf_quantiles else None,
        "source_geometry_sha256":_sha256(geometry_path),
        "source_room_frame_sha256":_sha256(room_frame_path),
        "source_camera_poses_sha256":_sha256(camera_poses_path),
        "derived_geometry_sha256":_sha256(out_path)}


def _load_mask(mask_root:Path,view_row:dict,observation:dict,image_shape:tuple[int,int])->np.ndarray|None:
    stem=Path(view_row["normalized_path"]).stem
    path=mask_root/"masks"/f"{stem}.npz"
    if not path.is_file() or path.stat().st_size==0:return None
    with np.load(path,allow_pickle=False) as data:
        masks=data["masks"]
        index=int(observation["local_observation_index"])
        if index<0 or index>=len(masks):return None
        mask=np.asarray(masks[index],dtype=bool)
    if mask.shape!=image_shape:return None
    return mask


def _projected_length(points:list[list[float]],width:int,height:int)->float|None:
    p=np.asarray(points,dtype=np.float64)
    valid=np.isfinite(p).all(axis=1)&(p[:,0]>=0)&(p[:,0]<width)&(p[:,1]>=0)&(p[:,1]<height)
    q=p[valid]
    if len(q)<2:return None
    return float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum())


def _edge_pixel_metrics(points:list[list[float]],edge_distance:np.ndarray,mask_distance:np.ndarray|None,
                        mask_occupancy_distance:np.ndarray|None,width:int,height:int)->dict[str,Any]:
    poly=np.asarray(points,dtype=np.float64)
    valid=np.isfinite(poly).all(axis=1)&(poly[:,0]>=0)&(poly[:,0]<width)&(poly[:,1]>=0)&(poly[:,1]<height)
    p=poly[valid]
    if not len(p):
        return {"sample_count":0,"rgb_edge_hit_rate":None,"mask_boundary_hit_rate":None,
            "nearest_evidence_hit_rate":None,"median_rgb_edge_distance_px":None,
            "median_mask_boundary_distance_px":None,"median_nearest_evidence_distance_px":None,
            "p95_nearest_evidence_distance_px":None,"median_mask_occupancy_distance_px":None,
            "p95_mask_occupancy_distance_px":None,"projected_length_px":None}
    x=np.rint(p[:,0]).astype(int);y=np.rint(p[:,1]).astype(int)
    rounded_inside=(x>=0)&(x<width)&(y>=0)&(y<height)
    p=p[rounded_inside];x=x[rounded_inside];y=y[rounded_inside]
    if not len(p):
        return {"sample_count":0,"rgb_edge_hit_rate":None,"mask_boundary_hit_rate":None,
            "nearest_evidence_hit_rate":None,"median_rgb_edge_distance_px":None,
            "median_mask_boundary_distance_px":None,"median_nearest_evidence_distance_px":None,
            "p95_nearest_evidence_distance_px":None,"median_mask_occupancy_distance_px":None,
            "p95_mask_occupancy_distance_px":None,"projected_length_px":None}
    edge_d=edge_distance[y,x].astype(np.float64)
    mask_d=mask_distance[y,x].astype(np.float64) if mask_distance is not None else np.full(len(p),np.nan)
    occupancy_d=(mask_occupancy_distance[y,x].astype(np.float64)
        if mask_occupancy_distance is not None else np.full(len(p),np.nan))
    nearest=np.minimum(edge_d,mask_d) if mask_distance is not None else edge_d
    image_diag=math.hypot(width,height);tol=max(4.0,image_diag*.0025)
    mask_tol=max(3.0,image_diag*.001)
    return {"sample_count":int(len(p)),
        "rgb_edge_hit_rate":float((edge_d<=tol).mean()),
        "mask_boundary_hit_rate":float((mask_d<=tol).mean()) if mask_distance is not None else None,
        "nearest_evidence_hit_rate":float((nearest<=tol).mean()),
        "median_rgb_edge_distance_px":float(np.median(edge_d)),
        "median_mask_boundary_distance_px":float(np.median(mask_d)) if mask_distance is not None else None,
        "median_nearest_evidence_distance_px":float(np.median(nearest)),
        "p95_nearest_evidence_distance_px":float(np.percentile(nearest,95)),
        "mask_occupancy_hit_rate":float((occupancy_d<=mask_tol).mean()) if mask_occupancy_distance is not None else None,
        "median_mask_occupancy_distance_px":float(np.median(occupancy_d)) if mask_occupancy_distance is not None else None,
        "p95_mask_occupancy_distance_px":float(np.percentile(occupancy_d,95)) if mask_occupancy_distance is not None else None,
        "mask_occupancy_tolerance_px":mask_tol,
        "projected_length_px":_projected_length(points,width,height),"edge_tolerance_px":tol}


def _draw_dashed(draw:ImageDraw.ImageDraw,points:list[tuple[float,float]],color,width:int=2,
                 dash:float=14,gap:float=9)->None:
    for p0,p1 in zip(points,points[1:]):
        dx=p1[0]-p0[0];dy=p1[1]-p0[1];length=math.hypot(dx,dy)
        if length<1:continue
        ux,uy=dx/length,dy/length;pos=0.
        while pos<length:
            end=min(length,pos+dash)
            draw.line((p0[0]+ux*pos,p0[1]+uy*pos,p0[0]+ux*end,p0[1]+uy*end),fill=color,width=width)
            pos=end+gap


def _render_all_edges(project_root:Path,blind_root:Path,image_rows:dict[str,dict],annotations:dict[str,Any],
                      out_dir:Path,scale:dict)->int:
    out_dir.mkdir(parents=True,exist_ok=False)
    try:font=ImageFont.truetype("DejaVuSans.ttf",18)
    except OSError:font=ImageFont.load_default()
    by_view=defaultdict(list)
    for row in annotations.get("views",[]):
        by_view[str(row.get("view_id"))].append(row)
    label=f"3D→2D projection; {scale.get('estimated_m_per_unit')} m/VGGT unit ({scale.get('confidence')}); lines projected in relative coordinates"
    count=0
    for view_id,object_rows in by_view.items():
        manifest=image_rows.get(view_id)
        if not manifest:continue
        source=blind_root/manifest["original_path"]
        if not source.is_file():source=blind_root/manifest["normalized_path"]
        if not source.is_file():continue
        with Image.open(source) as image:canvas=image.convert("RGB").copy()
        draw=ImageDraw.Draw(canvas);w,h=canvas.size
        draw.rectangle((8,8,min(w-8,1050),42),fill=(0,0,0))
        draw.text((16,14),label,fill=(255,235,160),font=font)
        for object_row in object_rows:
            edges=object_row.get("edges",[])
            best_by_axis={}
            for edge in edges:
                axis=edge.get("axis")
                score=float(edge.get("edge_match_score") or 0)
                if axis not in best_by_axis or score>float(best_by_axis[axis].get("edge_match_score") or 0):
                    best_by_axis[axis]=edge
            for edge in edges:
                pts=[]
                for point in edge.get("polyline_px",[]):
                    try:x,y=float(point[0]),float(point[1])
                    except (TypeError,ValueError,IndexError):continue
                    if math.isfinite(x) and math.isfinite(y):pts.append((x,y))
                if len(pts)<2:continue
                axis=edge.get("axis");status=edge.get("status")
                if status=="visible_matched":color=AXIS_RGB.get(axis,MATCH_RGB)
                elif status=="occluded":color=OCCLUDED_RGB
                else:color=MISMATCH_RGB
                if status=="visible_matched":draw.line(pts,fill=color,width=3,joint="curve")
                else:_draw_dashed(draw,pts,color,width=3)
                for x,y in (pts[0],pts[-1]):
                    r=4;draw.ellipse((x-r,y-r,x+r,y+r),fill=color)
                if best_by_axis.get(axis) is edge:
                    score=float(edge.get("edge_match_score") or 0)
                    value=edge.get("label_value");unit=edge.get("unit","relative")
                    label_text=f"{object_row.get('physical_object_id')} {axis} {value if value is not None else '—'} {unit} match={score:.2f}"
                    mid=pts[len(pts)//2];box=draw.textbbox(mid,label_text,font=font)
                    draw.rectangle(box,fill=(0,0,0));draw.text(mid,label_text,fill=color,font=font)
        rel=Path(manifest["normalized_path"])
        safe=re.sub(r"[^A-Za-z0-9_.-]+","_",rel.stem)
        target=out_dir/f"{view_id.split(':',1)[0]}_{safe}_projected.jpg"
        canvas.save(target,quality=88,optimize=True);count+=1
    return count


def evaluate(metric_root:Path,project_root:Path,run_root:Path,out:Path,
             depth_confidence_quantile:float=.35,geometry_override:Path|None=None,
             camera_poses_override:Path|None=None,room_frame_override:Path|None=None)->dict[str,Any]:
    metric_root=metric_root.resolve();project_root=project_root.resolve()
    run_root=run_root.resolve();out=out.resolve()
    if out.exists():raise FileExistsError(f"refusing to overwrite reprojection analysis: {out}")
    freeze,freeze_sha=_verify_metric_freeze(metric_root)
    prediction_path=metric_root/"predictions_metric.json"
    prediction=json.loads(prediction_path.read_text(encoding="utf-8"))
    if prediction.get("ground_truth_used") is not False:
        raise RuntimeError("V3 prediction does not assert ground_truth_used=false")
    input_list=project_root/"inference_image_list.csv"
    blind_root=project_root/"blind_input"
    with input_list.open(encoding="utf-8-sig",newline="") as stream:
        image_rows={r["observation_id"]:r for r in csv.DictReader(stream)}
    associations_path=run_root/"instance_associations.json"
    cameras_path=Path(camera_poses_override).resolve() if camera_poses_override else project_root/"camera_poses.json"
    if not cameras_path.is_file():cameras_path=run_root/"camera_poses.json"
    room_frame_path=Path(room_frame_override).resolve() if room_frame_override else project_root/"baseline_v2"/"room_frame.json"
    if not room_frame_path.is_file():room_frame_path=project_root/"room_frame.json"
    geometry_path=Path(geometry_override).resolve() if geometry_override else project_root/"baseline_v2"/"inference_runs"/"run_001"/"model_outputs"/"reconstruction_retry"/"geometry.npz"
    if not all(p.is_file() for p in (input_list,associations_path,cameras_path,room_frame_path,geometry_path)):
        missing=[str(p) for p in (input_list,associations_path,cameras_path,room_frame_path,geometry_path) if not p.is_file()]
        raise FileNotFoundError(f"projection inputs are missing: {missing}")
    out.mkdir(parents=True,exist_ok=False)
    room_geometry_path=out/"geometry_room_frame_reprojection.npz"
    geometry_manifest=_build_room_projection_geometry(geometry_path,room_frame_path,cameras_path,
        room_geometry_path,confidence_quantile=depth_confidence_quantile)
    annotate_path=out/"dimension_annotations_v3_reprojection.json"
    overlay_output=out/"annotator_matched_edge_overlays"
    sam_root=project_root/"baseline_v2"/"inference_runs"/"run_001"/"model_outputs"/"sam3"
    annotate_module=CODE_ROOT/"annotate_projected_dimensions.py"
    spec=importlib.util.spec_from_file_location("v3_project_dimension_segments",annotate_module)
    if spec is None or spec.loader is None:raise RuntimeError("could not load the existing V3 cuboid projector")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    scale_path=metric_root/"scale_route.json"
    dimension_annotations=module.annotate(prediction_path,room_geometry_path,input_list,blind_root,
        sam_root,scale_path,overlay_output,annotate_path)
    ann_views=dimension_annotations.get("views",[])
    association=json.loads(associations_path.read_text(encoding="utf-8"))
    obs_by_obj_view={}
    for row in association.get("observation_associations",[]):
        obs_by_obj_view[(str(row.get("physical_object_id")),str(row.get("view_id")))]=row

    cv2=__import__("cv2")
    edge_cache={};mask_cache={}
    edge_rows=[];per_view=defaultdict(list);per_object_axis=defaultdict(list)
    for view in ann_views:
        view_id=str(view.get("view_id",""));image_row=image_rows.get(view_id)
        if image_row is None:continue
        image_path=blind_root/image_row["original_path"]
        if not image_path.is_file():image_path=blind_root/image_row["normalized_path"]
        if not image_path.is_file():continue
        if view_id not in edge_cache:
            with Image.open(image_path) as image:rgb=np.asarray(image.convert("RGB"))
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            canny=cv2.Canny(gray,60,160)
            edge_cache[view_id]={"path":image_path,"shape":gray.shape,
                "distance":cv2.distanceTransform((canny==0).astype(np.uint8),cv2.DIST_L2,3)}
        meta=edge_cache[view_id];height,width=meta["shape"]
        observation=obs_by_obj_view.get((str(view.get("physical_object_id")),view_id))
        mask=None
        if observation is not None:
            key=(view_id,str(view.get("physical_object_id")))
            if key not in mask_cache:
                mask_cache[key]=_load_mask(sam_root,image_row,observation,(height,width))
            mask=mask_cache[key]
        mask_distance=None;mask_occupancy_distance=None
        if mask is not None:
            boundary=mask ^ cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
            mask_distance=cv2.distanceTransform((~boundary).astype(np.uint8),cv2.DIST_L2,3)
            mask_occupancy_distance=cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,3)
        for edge in view.get("edges",[]):
            raw_points=edge.get("polyline_px",[])
            px_metrics=_edge_pixel_metrics(raw_points,meta["distance"],mask_distance,
                mask_occupancy_distance,width,height)
            value=edge.get("label_value")
            axis=edge.get("axis")
            rel_length=(float(value) if value is not None and edge.get("unit")!="m" else None)
            record={"physical_object_id":view.get("physical_object_id"),"view_id":view_id,
                "axis":axis,"edge_index":edge.get("edge_index"),"status":edge.get("status"),
                "axis_confidence":edge.get("axis_confidence"),"confidence_level":edge.get("confidence_level"),
                "edge_match_score_annotator":edge.get("edge_match_score"),
                "occluded_ratio":edge.get("occluded_ratio"),"inside_ratio":edge.get("inside_ratio"),
                "relative_length_vggt_units":rel_length,
                "metric_length_m":float(value) if value is not None and edge.get("unit")=="m" else None,
                "observation_id":observation.get("observation_id") if observation else None,
                "mask_available":mask is not None,**px_metrics}
            edge_rows.append(record);per_view[view_id].append(record);per_object_axis[(str(view.get("physical_object_id")),str(axis))].append(record)

    per_view_rows=[]
    for view_id,rows in sorted(per_view.items()):
        scores=[float(r["edge_match_score_annotator"]) for r in rows if r.get("edge_match_score_annotator") is not None]
        dist=[float(r["median_nearest_evidence_distance_px"]) for r in rows if r.get("median_nearest_evidence_distance_px") is not None]
        per_view_rows.append({"view_id":view_id,"edge_count":len(rows),
            "visible_matched_count":sum(r.get("status")=="visible_matched" for r in rows),
            "projection_mismatch_count":sum(r.get("status")=="projection_mismatch" for r in rows),
            "occluded_count":sum(r.get("status")=="occluded" for r in rows),
            "mean_edge_match_score":float(np.mean(scores)) if scores else None,
            "median_nearest_evidence_distance_px":float(np.median(dist)) if dist else None,
            "p95_nearest_evidence_distance_px":float(np.percentile(dist,95)) if dist else None})
    per_object_rows=[]
    for (object_id,axis),rows in sorted(per_object_axis.items()):
        scores=[float(r["edge_match_score_annotator"]) for r in rows if r.get("edge_match_score_annotator") is not None]
        dist=[float(r["median_nearest_evidence_distance_px"]) for r in rows if r.get("median_nearest_evidence_distance_px") is not None]
        lengths=[float(r["projected_length_px"]) for r in rows if r.get("projected_length_px") is not None]
        rel=[float(r["relative_length_vggt_units"]) for r in rows if r.get("relative_length_vggt_units") is not None]
        per_object_rows.append({"physical_object_id":object_id,"axis":axis,"edge_count":len(rows),
            "view_count":len({r["view_id"] for r in rows}),
            "visible_matched_fraction":sum(r.get("status")=="visible_matched" for r in rows)/max(len(rows),1),
            "occluded_fraction":sum(r.get("status")=="occluded" for r in rows)/max(len(rows),1),
            "projection_mismatch_fraction":sum(r.get("status")=="projection_mismatch" for r in rows)/max(len(rows),1),
            "mean_edge_match_score":float(np.mean(scores)) if scores else None,
            "median_nearest_evidence_distance_px":float(np.median(dist)) if dist else None,
            "p95_nearest_evidence_distance_px":float(np.percentile(dist,95)) if dist else None,
            "median_projected_length_px":float(np.median(lengths)) if lengths else None,
            "relative_length_vggt_units":float(np.median(rel)) if rel else None,
            "median_projected_px_per_vggt_unit":
                float(np.median(lengths)/max(np.median(rel),1e-9)) if lengths and rel else None})
    output_files=[]
    for filename,rows in (("projection_by_edge.csv",edge_rows),
                          ("projection_by_view.csv",per_view_rows),
                          ("projection_by_object_axis.csv",per_object_rows)):
        path=out/filename
        fields=list(rows[0].keys()) if rows else ["empty"]
        with path.open("w",newline="",encoding="utf-8-sig") as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        output_files.append(path)
    annotations_copy=out/"dimension_annotations_v3_reprojection.json"
    output_files.append(annotations_copy)
    scale=json.loads(scale_path.read_text(encoding="utf-8"))
    overlay_count=_render_all_edges(project_root,blind_root,image_rows,dimension_annotations,
        out/"projection_overlays",scale)
    status_counts=Counter(row.get("status","unknown") for row in edge_rows)
    scores=[float(row["edge_match_score_annotator"]) for row in edge_rows
        if row.get("edge_match_score_annotator") is not None]
    distances=[float(row["median_nearest_evidence_distance_px"]) for row in edge_rows
        if row.get("median_nearest_evidence_distance_px") is not None]
    route=json.loads(scale_path.read_text(encoding="utf-8"))
    scale_fusion_path=metric_root/"scale_fusion_diagnostics.json"
    fusion=json.loads(scale_fusion_path.read_text(encoding="utf-8")) if scale_fusion_path.is_file() else {}
    summary={"schema_version":"1.0","status":"V3_3D_TO_2D_REPROJECTION_DIAGNOSTIC_COMPLETE",
        "prediction_freeze_sha256":freeze_sha,"prediction_file_sha256":_sha256(prediction_path),
        "ground_truth_used":False,"input_view_count":len(image_rows),
        "projected_object_view_count":len(ann_views),"projected_edge_observation_count":len(edge_rows),
        "overlay_image_count":overlay_count,"edge_status_counts":dict(status_counts),
        "mean_edge_match_score":float(np.mean(scores)) if scores else None,
        "median_nearest_evidence_distance_px":float(np.median(distances)) if distances else None,
        "p95_nearest_evidence_distance_px":float(np.percentile(distances,95)) if distances else None,
        "metric_scale_m_per_vggt_unit":route.get("estimated_m_per_unit",route.get("scale_m_per_vggt_unit")),
        "metric_scale_ci95":route.get("ci95"),"metric_scale_confidence":route.get("confidence"),
        "room_anchor_candidate":fusion.get("candidates",[{}])[0] if fusion.get("candidates") else None,
        "scale_fusion_diagnostics":fusion,
        "pixel_projection_scale_invariant":True,
        "interpretation":{"high_pixel_residual":"camera pose, 3D center/axis/extent, 2D mask, image geometry, or object identity may be wrong",
            "low_pixel_residual_with_large_metric_size_error":"absolute metre scale or incomplete full-object extent is more likely",
            "limitation":"visible_matched status is based on projected samples occupying the matching SAM instance mask (with a small dilation) and camera-space depth censoring; RGB/Canny alignment is diagnostic only because radial lens distortion metadata is unavailable. Mask consistency does not prove full-object 3D correctness. Uniformly changing metres-per-VGGT-unit alone cannot change a pinhole projection when points and camera poses share the same scale."},
        "geometry_derivation":geometry_manifest,
        "inputs_sha256":{"predictions":_sha256(prediction_path),"metric_freeze":freeze_sha,
            "camera_poses":_sha256(cameras_path),"image_list":_sha256(input_list),
            "associations":_sha256(associations_path),"geometry":_sha256(geometry_path),
            "room_frame":_sha256(room_frame_path)}}
    summary_path=out/"projection_consistency_summary.json"
    summary_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    output_files.append(summary_path)
    output_files.extend(path for path in out.rglob("*") if path.is_file()
        and path.name not in {"PROJECTION_DIAGNOSTICS_FROZEN.json","PROJECTION_DIAGNOSTICS_FROZEN.sha256"})
    output_files=sorted(set(output_files))
    manifest={"freeze_schema":"GeoFactor V3 projection consistency diagnostic v1",
        "prediction_freeze_sha256":freeze_sha,"ground_truth_used":False,
        "files":[{"path":path.relative_to(out).as_posix(),"bytes":path.stat().st_size,"sha256":_sha256(path)}
            for path in output_files]}
    freeze_path=out/"PROJECTION_DIAGNOSTICS_FROZEN.json"
    freeze_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze_sha=_sha256(freeze_path)
    (out/"PROJECTION_DIAGNOSTICS_FROZEN.sha256").write_text(
        f"{freeze_sha}  {freeze_path.name}\n",encoding="ascii")
    return summary


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric-root",type=Path,required=True)
    parser.add_argument("--project-root",type=Path,required=True)
    parser.add_argument("--v25-run-root",type=Path,required=True)
    parser.add_argument("--geometry-override",type=Path,default=None,
        help="Alternative frozen point-map archive aligned to the candidate camera frame")
    parser.add_argument("--camera-poses-override",type=Path,default=None,
        help="Alternative camera intrinsics/extrinsics for the candidate geometry")
    parser.add_argument("--room-frame-override",type=Path,default=None,
        help="Room frame for geometry_override; use identity when geometry is already in the room frame")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=evaluate(args.metric_root,args.project_root,args.v25_run_root,args.out,
        geometry_override=args.geometry_override,camera_poses_override=args.camera_poses_override,
        room_frame_override=args.room_frame_override)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
