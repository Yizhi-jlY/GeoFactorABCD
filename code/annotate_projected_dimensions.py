"""Project observed-surface OBB edges to original RGB views with visibility gates."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geometry_core import original_to_network_xy

COLORS = {"L": (235, 45, 45), "W": (30, 200, 70), "H": (40, 105, 245)}
EDGES = {"L": [(0,1),(2,3),(4,5),(6,7)],
         "W": [(0,2),(1,3),(4,6),(5,7)],
         "H": [(0,4),(1,5),(2,6),(3,7)]}


def _corners(obj: dict, scale_reliable: bool) -> tuple[np.ndarray, dict[str, float], dict[str, str]]:
    center = obj.get("center")
    if center is None:
        return np.empty((0, 3)), {}, {}
    dims, labels = {}, {}
    for axis in ("L", "W", "H"):
        info = (obj.get("dimensions") or {}).get(axis, {})
        if scale_reliable:
            value = info.get("value")
            if value is not None:
                dims[axis] = float(value); labels[axis] = "m"
            else:
                # Use visible extent only for projection; it is not an accepted physical size.
                raw = (obj.get("observed_extent") or {}).get(axis)
                if raw is not None:
                    dims[axis] = float(raw); labels[axis] = "m_unverified_extent"
        else:
            value = info.get("observed_extent_relative")
            if value is None:
                value = (obj.get("observed_extent") or {}).get(axis)
            if value is not None:
                dims[axis] = float(value); labels[axis] = "relative"
    if any(axis not in dims for axis in ("L", "W", "H")):
        return np.empty((0, 3)), dims, labels
    axes = obj.get("local_axes") or {}
    ax = {}
    for k in ("L", "W", "H"):
        vector = np.asarray(axes.get(k, [0, 0, 0]), dtype=float).reshape(-1)
        # Furniture horizontal axes are stored as XY vectors; embed them in the
        # audited XYZ room frame before constructing the projected 3D OBB.
        if vector.size == 2 and k in {"L", "W"}:
            vector = np.r_[vector, 0.0]
        if vector.size != 3:
            return np.empty((0, 3)), dims, labels
        ax[k] = vector
    if any(np.linalg.norm(v) < 1e-8 for v in ax.values()):
        return np.empty((0, 3)), dims, labels
    ax = {k: v / np.linalg.norm(v) for k, v in ax.items()}
    c = np.asarray(center, dtype=float)
    corners=[]
    for z in (-0.5, 0.5):
        for y in (-0.5, 0.5):
            for x in (-0.5, 0.5):
                corners.append(c + x*dims["L"]*ax["L"] + y*dims["W"]*ax["W"] + z*dims["H"]*ax["H"])
    return np.asarray(corners), dims, labels


def _plane_corners(obj: dict) -> tuple[np.ndarray, dict[str, float]]:
    plane = obj.get("wall_plane") or {}
    if plane.get("status") != "fitted_observed_plane":
        return np.empty((0,3)), {}
    c = np.asarray(plane["center"], dtype=float)
    u = np.asarray(plane["basis_u"], dtype=float); v = np.asarray(plane["basis_v"], dtype=float)
    e = plane.get("plane_extents", [None, None])
    if e[0] is None or e[1] is None:
        return np.empty((0,3)), {}
    corners = [c + su*e[0]*0.5*u + sv*e[1]*0.5*v for sv in (-1,1) for su in (-1,1)]
    return np.asarray(corners), {"L": float(e[0]), "W": float(e[1])}


def _plane_edge_axes(obj: dict, scale_reliable: bool) -> tuple[dict, dict]:
    plane=obj.get("wall_plane") or {}
    u=np.asarray(plane.get("basis_u",[1,0,0]),dtype=float)
    v=np.asarray(plane.get("basis_v",[0,1,0]),dtype=float)
    ext=plane.get("plane_extents",[None,None])
    if ext[0] is None or ext[1] is None:
        return {},{}
    # Plane extents map to horizontal span (L) and vertical span (H); no W is inferred.
    u_is_vertical=abs(float(u[2])) >= abs(float(v[2]))
    if u_is_vertical:
        mapping={"H":([ (0,1),(2,3) ],float(ext[0])),
                 "L":([ (0,2),(1,3) ],float(ext[1]))}
    else:
        mapping={"L":([ (0,1),(2,3) ],float(ext[0])),
                 "H":([ (0,2),(1,3) ],float(ext[1]))}
    axis_edges={k:v[0] for k,v in mapping.items()}
    axis_values={k:v[1] for k,v in mapping.items()}
    return axis_edges,axis_values


def _project(points: np.ndarray, ext: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cam = points @ ext[:, :3].T + ext[:, 3]
    z = cam[:, 2]
    uv = np.full((len(points), 2), np.nan)
    good = np.isfinite(cam).all(axis=1) & (z > 1e-6)
    uv[good, 0] = K[0,0] * cam[good,0] / z[good] + K[0,2]
    uv[good, 1] = K[1,1] * cam[good,1] / z[good] + K[1,2]
    return uv, z


def _edge_status(a: np.ndarray, b: np.ndarray, ext: np.ndarray, K: np.ndarray,
                 transform: dict, depth_camera: np.ndarray, edge_distance: np.ndarray,
                 mask_boundary_distance: np.ndarray, image_size: tuple[int,int],
                 scale_reliable: bool) -> dict:
    t = np.linspace(0, 1, 32)
    p = a[None,:] * (1-t[:,None]) + b[None,:] * t[:,None]
    uv, z = _project(p, ext, K)
    w, h = image_size
    inside = np.isfinite(uv).all(axis=1) & (uv[:,0] >= 0) & (uv[:,0] < w) & (uv[:,1] >= 0) & (uv[:,1] < h)
    inside_ratio = float(inside.mean())
    if inside_ratio < 0.65:
        return {"status":"out_of_frame", "projected_samples":int(inside.sum()),
                "inside_ratio":inside_ratio, "edge_match_score":0.0, "occluded_ratio":None,
                "polyline_px":uv.tolist()}
    uv_in, z_in = uv[inside], z[inside]
    net_xy = original_to_network_xy(uv_in, type("T", (), {"affine_original_to_network":np.asarray(transform)})())
    ix=np.rint(net_xy[:,0]).astype(int); iy=np.rint(net_xy[:,1]).astype(int)
    valid_net=(ix>=0)&(iy>=0)&(ix<depth_camera.shape[1])&(iy<depth_camera.shape[0])
    occluded=[]; matches=[]
    diag=float(np.hypot(w,h)); edge_tol=max(4.0, diag*0.0025)
    finite_depth=depth_camera[np.isfinite(depth_camera)]
    depth_tol=max(float(np.percentile(finite_depth,95))*0.012, 0.015) if len(finite_depth) else 0.015
    for j,(x,y,zz) in enumerate(zip(ix,iy,z_in)):
        if not valid_net[j]:
            occluded.append(False); matches.append(False); continue
        zbuf=depth_camera[y,x]
        occluded.append(bool(np.isfinite(zbuf) and zz > zbuf + depth_tol))
        u,v=uv_in[j]
        px,py=int(round(u)),int(round(v))
        if 0 <= py < edge_distance.shape[0] and 0 <= px < edge_distance.shape[1]:
            edge_ok=edge_distance[py,px] <= edge_tol
            mask_ok=mask_boundary_distance[py,px] <= edge_tol
            matches.append(bool(edge_ok or mask_ok))
        else:
            matches.append(False)
    occ=float(np.mean(occluded)) if occluded else 0.0
    match=float(np.mean(matches)) if matches else 0.0
    if occ > 0.50:
        status="occluded"
    elif match < 0.25:
        status="projection_mismatch"
    else:
        status="visible_matched"
    return {"status":status, "projected_samples":int(inside.sum()), "inside_ratio":inside_ratio,
            "edge_match_score":match, "occluded_ratio":occ, "polyline_px":uv.tolist(),
            "depth_occlusion_test":"VGGT camera-space point-map z buffer",
            "edge_match_test":"Canny edge distance OR SAM mask boundary distance"}


def _draw_dashed(draw: ImageDraw.ImageDraw, pts: list[tuple[float,float]], color, width=4, dash=10, gap=7):
    for p0,p1 in zip(pts,pts[1:]):
        delta=np.asarray(p1)-np.asarray(p0); length=float(np.linalg.norm(delta))
        if length < 1: continue
        u=delta/length; pos=0.0
        while pos < length:
            end=min(length,pos+dash)
            a=np.asarray(p0)+u*pos; b=np.asarray(p0)+u*end
            draw.line([tuple(a),tuple(b)], fill=color, width=width)
            pos=end+gap


def annotate(predictions: Path, geometry_room_path: Path, image_list: Path,
             blind_root: Path, sam_root: Path, scale_path: Path,
             out_dir: Path, annotations_path: Path) -> dict:
    geom=np.load(geometry_room_path, allow_pickle=False)
    ids=[str(x) for x in geom["observation_ids"].tolist()]
    ext=geom["ext"].astype(float); K=geom["intr_original"].astype(float)
    depth=geom["depth"].astype(float)
    if depth.ndim==1 or depth.size==0:
        depth=np.zeros((len(ids),518,518),dtype=float)
    scale=json.loads(scale_path.read_text(encoding="utf-8"))
    scale_reliable=bool(scale.get("metric_labels_enabled"))
    depth_factor=float(scale.get("scale") or 1.0) if scale_reliable else 1.0
    depth*=depth_factor
    rows={r["observation_id"]:r for r in csv.DictReader(image_list.open(encoding="utf-8-sig",newline=""))}
    by_id={k:i for i,k in enumerate(ids)}
    objects=json.loads(predictions.read_text(encoding="utf-8"))["objects"]
    edges_json=[]; out_dir.mkdir(parents=True,exist_ok=True)
    try: font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 26)
    except Exception: font=ImageFont.load_default()
    for view in ids:
        row=rows[view]; i=by_id[view]
        source_rel=row["original_path"]
        source=blind_root/source_rel
        if not source.is_file(): source=blind_root/row["normalized_path"]
        with Image.open(source) as im:
            canvas=im.convert("RGB").copy()
        W,H=canvas.size
        gray=cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2GRAY)
        canny=cv2.Canny(gray,60,160)
        edge_distance=cv2.distanceTransform((canny==0).astype(np.uint8),cv2.DIST_L2,3)
        view_stem=Path(row["normalized_path"]).stem
        mask_path=sam_root/"masks"/f"{view_stem}.npz"
        masks=(np.load(mask_path,allow_pickle=False)["masks"] if mask_path.is_file() and mask_path.stat().st_size>0
               else np.zeros((0,H,W),bool))
        transform_matrix=geom["transforms"][i]
        mask_by_local={}
        for obj in json.loads((sam_root.parent/"qwen"/f"{view_stem}.json").read_text(encoding="utf-8")).get("furniture",[]):
            idx=int(obj.get("local_observation_index",0))
            if idx<len(masks): mask_by_local[idx]=np.asarray(masks[idx],bool)
        draw=ImageDraw.Draw(canvas)
        for obj in objects:
            view_members=[x for x in obj.get("observation_ids",[]) if x.startswith(view+"|inst:")]
            if not view_members: continue
            local_idx=int(view_members[0].split("|inst:")[-1])
            mask=mask_by_local.get(local_idx,np.zeros((H,W),bool))
            if mask.shape!=(H,W): continue
            boundary=mask ^ cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
            mask_boundary_distance=cv2.distanceTransform((~boundary).astype(np.uint8),cv2.DIST_L2,3)
            if obj.get("geometry_model")=="wall_plane":
                corners,dims=_plane_corners(obj)
                edge_axes,plane_values=_plane_edge_axes(obj,scale_reliable)
            else:
                corners,dims,labels=_corners(obj,scale_reliable)
                edge_axes=EDGES
                plane_values={}
            if len(corners)==0:
                edges_json.append({"physical_object_id":obj["physical_object_id"],"view_id":view,
                                   "status":"geometry_unavailable","edges":[]}); continue
            edge_records=[]
            for axis,pairs in edge_axes.items():
                axis_info=(obj.get("dimensions") or {}).get(axis,{})
                if obj.get("geometry_model")=="wall_plane":
                    dim_value=plane_values.get(axis)
                else:
                    dim_value=axis_info.get("value") if scale_reliable else (axis_info.get("observed_extent_relative") or (obj.get("observed_extent") or {}).get(axis))
                unit="m" if scale_reliable else "relative"
                axis_conf=float(axis_info.get("confidence") or (obj.get("axis_confidence") or {}).get(axis) or 0)
                conf_label="high" if axis_conf>=0.8 else ("medium" if axis_conf>=0.55 else "low")
                for edge_idx,(a,b) in enumerate(pairs):
                    rec=_edge_status(corners[a],corners[b],ext[i],K[i],transform_matrix,depth[i],
                                     edge_distance,mask_boundary_distance,(W,H),scale_reliable)
                    rec.update({"axis":axis,"edge_index":edge_idx,"label_value":dim_value,
                                "unit":unit,"axis_confidence":axis_conf,"confidence_level":conf_label})
                    if rec["status"] in {"visible_matched"} and dim_value is not None and axis_conf>=0.55:
                        poly=np.asarray(rec["polyline_px"],dtype=float)
                        good=np.isfinite(poly).all(axis=1)&(poly[:,0]>=0)&(poly[:,0]<W)&(poly[:,1]>=0)&(poly[:,1]<H)
                        pts=[tuple(x) for x in poly[good]]
                        if len(pts)>=2:
                            color=COLORS[axis]
                            if rec.get("occluded_ratio",0)>0.1:
                                _draw_dashed(draw,pts,color)
                            else:
                                draw.line(pts,fill=color,width=4,joint="curve")
                            mid=pts[len(pts)//2]
                            if unit=="m": label=f"{obj['name']} {obj['physical_object_id']} | {axis} {dim_value:.2f} m | {conf_label}"
                            else: label=f"{obj['name']} {obj['physical_object_id']} | {axis} {dim_value:.2f} rel | {conf_label}"
                            box=draw.textbbox(mid,label,font=font)
                            draw.rectangle(box,fill=(15,20,26))
                            draw.text(mid,label,fill=color,font=font)
                            rec["rendered_label"]=label
                    edge_records.append(rec)
            edges_json.append({"physical_object_id":obj["physical_object_id"],"view_id":view,
                               "name":obj["name"],"edges":edge_records})
        kind="static" if row["source_kind"]=="static_photo" else "video"
        dst=out_dir/kind/f"{Path(source_rel).stem}_dimensions.png"
        dst.parent.mkdir(parents=True,exist_ok=True)
        canvas.save(dst)
    payload={"protocol":"project OBB/plane geometry through audited camera intrinsics/extrinsics; visibility gated by point-depth and RGB edge/mask match",
             "scale_reliable":scale_reliable,"red":"L","green":"W","blue":"H",
             "ground_truth_used":False,"views":edges_json}
    annotations_path.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    return payload


def main() -> int:
    ap=argparse.ArgumentParser()
    ap.add_argument("--predictions",type=Path,required=True)
    ap.add_argument("--geometry-room",type=Path,required=True)
    ap.add_argument("--image-list",type=Path,required=True)
    ap.add_argument("--blind-root",type=Path,required=True)
    ap.add_argument("--sam3",type=Path,required=True)
    ap.add_argument("--scale",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--annotations",type=Path,required=True)
    args=ap.parse_args()
    result=annotate(args.predictions,args.geometry_room,args.image_list,args.blind_root,
                    args.sam3,args.scale,args.out,args.annotations)
    n=sum(1 for v in result["views"] for e in v.get("edges",[]) if e.get("rendered_label"))
    print(f"views={len(result['views'])} rendered_edge_labels={n}")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
