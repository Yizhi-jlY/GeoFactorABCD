"""Save separate blind metric-model-prior and scale-free prediction protocols."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from copy import deepcopy
from pathlib import Path

from export_furniture_dimensions import export as export_csv


def _to_relative(pred:dict, room:dict, cameras:dict, factor:float)->None:
    for obj in pred.get("objects",[]):
        if obj.get("center") is not None: obj["center"]=[float(x)*factor for x in obj["center"]]
        if obj.get("observed_extent"):
            obj["observed_extent"]={k:(None if v is None else float(v)*factor)
                                     for k,v in obj["observed_extent"].items()}
        if obj.get("uncertainty_ci95"):
            obj["uncertainty_ci95"]={k:(None if v is None else [float(x)*factor for x in v])
                                      for k,v in obj["uncertainty_ci95"].items()}
        for axis,dim in (obj.get("dimensions") or {}).items():
            if dim.get("value") is not None: dim["value"]*=factor
            if dim.get("uncertainty") is not None: dim["uncertainty"]*=factor
            if dim.get("observed_extent_relative") is not None: dim["observed_extent_relative"]*=factor
            if dim.get("observed_extent_m") is not None:
                dim["observed_extent_relative"]=dim.pop("observed_extent_m")*factor
            dim["unit"]="VGGT units"
        plane=obj.get("wall_plane")
        if plane:
            if plane.get("center") is not None: plane["center"]=[float(x)*factor for x in plane["center"]]
            if plane.get("plane_extents") is not None: plane["plane_extents"]=[float(x)*factor for x in plane["plane_extents"]]
            for key in ("residual_median","residual_p95","threshold"):
                if plane.get(key) is not None: plane[key]*=factor
        obj["scale_source"]="VGGT arbitrary scale; scale-free protocol"
    if room.get("voxel_size") is not None: room["voxel_size"]*=factor
    for pose in cameras.get("poses",[]):
        ext=pose.get("ext_world_to_camera_room")
        if ext is not None:
            for i in range(min(3,len(ext))): ext[i][3]*=factor
        T=pose.get("camera_to_world_room")
        if T is not None:
            for i in range(3): T[i][3]*=factor
        c=pose.get("camera_center_room")
        if c is not None: pose["camera_center_room"]=[float(x)*factor for x in c]
        pose["units"]="VGGT arbitrary units"


def export_protocols(predictions:Path,room:Path,cameras:Path,scale_path:Path,
                     room_cloud_aux:Path,out:Path)->dict:
    pred=json.loads(predictions.read_text(encoding="utf-8"))
    room_rec=json.loads(room.read_text(encoding="utf-8"))
    poses=json.loads(cameras.read_text(encoding="utf-8"))
    scale=json.loads(scale_path.read_text(encoding="utf-8"))
    metric_enabled=bool(scale.get("metric_labels_enabled"))
    fit_scale=float(scale.get("scale") or 1.0)
    protocols=out/"protocols"; metric_dir=protocols/"blind_unidepth_joint"; relative_dir=protocols/"vggt_relative_only"
    for d in (metric_dir,relative_dir): d.mkdir(parents=True,exist_ok=True)
    (metric_dir/"predictions.json").write_text(json.dumps(pred,ensure_ascii=False,indent=2),encoding="utf-8")
    (metric_dir/"room_reconstruction.json").write_text(json.dumps(room_rec,ensure_ascii=False,indent=2),encoding="utf-8")
    (metric_dir/"camera_poses.json").write_text(json.dumps(poses,ensure_ascii=False,indent=2),encoding="utf-8")
    shutil.copy2(scale_path,metric_dir/"scale_estimate.json")
    metric_csv=metric_dir/"furniture_dimensions.csv";export_csv(metric_dir/"predictions.json",metric_csv)
    rel_pred=deepcopy(pred);rel_room=deepcopy(room_rec);rel_poses=deepcopy(poses)
    # Primary predictions were scaled only when the global UniDepth/VGGT consistency
    # gate passed. Undo that scalar for the explicitly scale-free comparison protocol.
    inverse=1.0/fit_scale if metric_enabled and fit_scale>0 else 1.0
    if inverse!=1.0:
        _to_relative(rel_pred,rel_room,rel_poses,inverse)
    rel_pred["scale_status"]="VGGT arbitrary units; scale-free protocol"
    rel_pred["units"]="VGGT units"
    rel_pred["protocol_id"]="vggt_relative_only"
    rel_room["scale_status"]="scale_free_vggt"
    rel_room["units"]="VGGT arbitrary units"
    rel_room["protocol_id"]="vggt_relative_only"
    rel_poses["scale_status"]="scale_free_vggt"
    rel_poses["units"]="VGGT arbitrary units"
    (relative_dir/"predictions.json").write_text(json.dumps(rel_pred,ensure_ascii=False,indent=2),encoding="utf-8")
    (relative_dir/"room_reconstruction.json").write_text(json.dumps(rel_room,ensure_ascii=False,indent=2),encoding="utf-8")
    (relative_dir/"camera_poses.json").write_text(json.dumps(rel_poses,ensure_ascii=False,indent=2),encoding="utf-8")
    rel_scale={"protocol_id":"vggt_relative_only","scale_applied":False,"units":"VGGT arbitrary units",
               "metric_model_fit_recorded_for_reference":scale,"ground_truth_used":False}
    (relative_dir/"scale_estimate.json").write_text(json.dumps(rel_scale,ensure_ascii=False,indent=2),encoding="utf-8")
    relative_csv=relative_dir/"furniture_dimensions.csv";export_csv(relative_dir/"predictions.json",relative_csv)
    if room_cloud_aux.is_file():
        import numpy as np
        with np.load(room_cloud_aux,allow_pickle=False) as cloud:
            xyz=cloud["xyz"].astype("float32")*inverse
            rgb=cloud["rgb"].copy(); count=cloud["voxel_point_count"].copy()
        np.savez_compressed(relative_dir/"room_cloud_relative.npz",xyz=xyz,rgb=rgb,
                            voxel_point_count=count)
    index={"protocols":[{"id":"blind_unidepth_joint","directory":"blind_unidepth_joint",
                         "scale_method":"robust joint per-view balanced log-depth fit",
                         "metric_scale_enabled":metric_enabled,"scale_source":scale.get("scale_source"),
                         "uses_case_ground_truth":False},
                        {"id":"vggt_relative_only","directory":"vggt_relative_only",
                         "scale_method":"VGGT similarity gauge retained; no metric claim",
                         "uses_case_ground_truth":False}],
           "shared_geometry_source":"same blind RGB observations and chunk-aligned VGGT point maps",
           "no_protocol_uses_room_or_furniture_measurement_anchors":True}
    (protocols/"protocol_index.json").write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding="utf-8")
    return index


def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("--predictions",type=Path,required=True)
    ap.add_argument("--room",type=Path,required=True)
    ap.add_argument("--cameras",type=Path,required=True)
    ap.add_argument("--scale",type=Path,required=True)
    ap.add_argument("--room-cloud",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    result=export_protocols(a.predictions,a.room,a.cameras,a.scale,a.room_cloud,a.out)
    print(json.dumps(result,ensure_ascii=False))
    return 0

if __name__=="__main__":raise SystemExit(main())
