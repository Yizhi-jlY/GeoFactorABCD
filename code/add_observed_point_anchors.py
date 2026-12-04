"""Add a point-only anchor when a mask has too few points for an OBB.

The marker is the median of the real mask-supported points in the shared room
frame. It has no inferred L/W/H and does not fabricate an object surface.
"""
from __future__ import annotations
import csv,hashlib,json,shutil
from pathlib import Path
import numpy as np
from geometry_core import pad_transform,transform_mask_to_network,transform_points_world_to_room

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"baseline_v2"

def sha(p:Path)->str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()

def main()->int:
    pred_path=ROOT/"predictions.json"; assoc_path=ROOT/"instance_associations.json"
    backup=ROOT/"inference_runs"/"run_001"/"attempt_04"
    backup.mkdir(parents=True,exist_ok=True)
    for src in (pred_path,assoc_path):
        dst=backup/(src.stem+"_before_observed_anchor"+src.suffix)
        if dst.exists():raise FileExistsError(dst)
        shutil.copy2(src,dst)
    pred=json.loads(pred_path.read_text(encoding="utf-8"));assoc=json.loads(assoc_path.read_text(encoding="utf-8"))
    image_rows={r["observation_id"]:r for r in csv.DictReader((ROOT/"inference_image_list.csv").open(encoding="utf-8-sig",newline=""))}
    obs={r["observation_id"]:r for r in assoc["observation_associations"]}
    z=np.load(BASE/"inference_runs"/"run_001"/"model_outputs"/"reconstruction_retry"/"geometry.npz",allow_pickle=False)
    ids=[str(x) for x in z["observation_ids"].tolist()];view_idx={x:i for i,x in enumerate(ids)}
    frame=json.loads((BASE/"room_frame.json").read_text(encoding="utf-8"));origin=np.asarray(frame.get("origin_world_vggt",[0,0,0]),float)
    Rwr=np.asarray(frame.get("R_world_to_room",np.eye(3)),float)
    scale=json.loads((BASE/"scale_estimate.json").read_text(encoding="utf-8"));factor=float(scale.get("scale") or 1) if scale.get("metric_labels_enabled") else 1.0
    masks_root=BASE/"inference_runs"/"run_001"/"model_outputs"/"sam3"/"masks"
    masks_cache={};changed=[]
    for obj in pred.get("objects",[]):
        if obj.get("geometry_model")!="geometry_unavailable":continue
        points=[]
        for obs_id in obj.get("observation_ids",[]):
            a=obs.get(obs_id)
            if not a:continue
            view=a["view_id"];i=view_idx.get(view)
            if i is None:continue
            row=image_rows[view];stem=Path(row["normalized_path"]).stem
            if stem not in masks_cache:
                masks_cache[stem]=np.load(masks_root/f"{stem}.npz",allow_pickle=False)["masks"]
            local=int(a["local_observation_index"]);masks=masks_cache[stem]
            if local>=len(masks):continue
            w,h=map(int,z["original_sizes"][i]);tr=pad_transform(w,h)
            mask=transform_mask_to_network(masks[local],tr)
            world=z["world_points"][i].astype(np.float32);conf=z["conf"][i].astype(np.float32)
            finite=np.isfinite(conf)
            if not finite.any():continue
            good=mask & np.isfinite(world).all(axis=2) & finite & (conf>=np.quantile(conf[finite],.45))
            y,x=np.nonzero(good)
            if len(x):
                take=np.linspace(0,len(x)-1,min(1000,len(x))).astype(np.int64)
                pts=transform_points_world_to_room(world[y[take],x[take]],origin,Rwr)*factor
                points.append(pts[np.isfinite(pts).all(axis=1)])
        pts=np.concatenate(points) if points else np.empty((0,3),float)
        if len(pts)<3:
            obj["anchor_status"]="no_supported_points";continue
        center=np.median(pts,axis=0).tolist()
        obj.update({"geometry_model":"observed_point_anchor","center":center,
                    "center_x":center[0],"center_y":center[1],"center_z":center[2],
                    "center_source":"median of mask-supported observed surface points; point anchor only",
                    "yaw_rad":None,"yaw":None,"local_axes":{},
                    "observed_surface_points":int(len(pts)),"observed_anchor_point_count":int(len(pts)),
                    "observed_extent":{"L":None,"W":None,"H":None},
                    "dimensions":{k:{"value":None,"unit":"VGGT units","confidence":0.0,"uncertainty":None,
                                     "identifiability":"sparse_observed_point_anchor; no size inferred"} for k in ("L","W","H")},
                    "surface_completeness":"sparse mask-supported observed points only; no box or surface",
                    "ground_truth_used":False})
        changed.append({"physical_object_id":obj["physical_object_id"],"observation_ids":obj.get("observation_ids"),
                        "anchor_center_room_vggt_units":center,"n_mask_supported_points":int(len(pts))})
    byid={o["physical_object_id"]:o for o in pred["objects"]}
    for obj in assoc.get("objects",[]):
        if obj.get("physical_object_id") in byid:
            source=byid[obj["physical_object_id"]]
            if source.get("geometry_model")=="observed_point_anchor":
                obj.update({k:source.get(k) for k in ("geometry_model","center","center_source","observed_surface_points","surface_completeness","dimensions","observed_extent")})
    pred_path.write_text(json.dumps(pred,ensure_ascii=False,indent=2),encoding="utf-8")
    assoc_path.write_text(json.dumps(assoc,ensure_ascii=False,indent=2),encoding="utf-8")
    audit={"ground_truth_used":False,"observed_point_anchors":changed,
           "predictions_sha256_after":sha(pred_path),"associations_sha256_after":sha(assoc_path),
           "prediction_backup_files":[str((backup/(pred_path.stem+"_before_observed_anchor"+pred_path.suffix)).relative_to(ROOT)),
                                      str((backup/(assoc_path.stem+"_before_observed_anchor"+assoc_path.suffix)).relative_to(ROOT))]}
    out=ROOT/"REVIEW"/"observed_point_anchor_audit.json"
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"status":"DONE","anchors":len(changed),"ids":[x["physical_object_id"] for x in changed]},ensure_ascii=False))
    return 0

if __name__=="__main__":raise SystemExit(main())
