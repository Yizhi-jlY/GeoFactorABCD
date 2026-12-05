"""Package a self-contained 3D development viewer from frozen V3.1 artifacts."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def _write_colored_ply(geometry_path:Path,out:Path,points_per_view:int=3000,seed:int=42)->dict[str,Any]:
    rng=np.random.default_rng(seed)
    chunks=[]
    with np.load(geometry_path,allow_pickle=False) as data:
        pts=data["world_points"].astype(np.float32)
        rgb=data["rgb_net"].astype(np.uint8)
        valid=data["valid_masks"].astype(bool)
        conf=data["conf"].astype(np.float32)
        view_ids=[str(x) for x in data["observation_ids"].tolist()]
    for i,view_id in enumerate(view_ids):
        good=valid[i]&np.isfinite(pts[i]).all(axis=2)&np.isfinite(conf[i])
        if good.any():good&=conf[i]>=float(np.quantile(conf[i][good],.25))
        indices=np.flatnonzero(good.reshape(-1))
        if not len(indices):continue
        take=indices if len(indices)<=points_per_view else rng.choice(indices,points_per_view,replace=False)
        point=pts[i].reshape(-1,3)[take];color=rgb[i].reshape(-1,3)[take]
        keep=np.isfinite(point).all(axis=1)
        if keep.any():chunks.append((point[keep],color[keep]))
    if not chunks:raise RuntimeError("aligned V3 geometry contains no valid RGB points")
    points=np.concatenate([x[0] for x in chunks]);colors=np.concatenate([x[1] for x in chunks])
    vertex=np.empty(len(points),dtype=[("x","<f4"),("y","<f4"),("z","<f4"),
        ("red","u1"),("green","u1"),("blue","u1")])
    for index,name in enumerate(("x","y","z")):vertex[name]=points[:,index]
    for index,name in enumerate(("red","green","blue")):vertex[name]=colors[:,index]
    header=("ply\nformat binary_little_endian 1.0\n"+f"element vertex {len(vertex)}\n"+
        "property float x\nproperty float y\nproperty float z\n"+
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode("ascii")
    out.write_bytes(header+vertex.tobytes())
    return {"vertex_count":int(len(vertex)),"source_view_count":len(chunks),"stride":15,
        "source_geometry_sha256":_sha256(geometry_path),"ply_sha256":_sha256(out)}


def package_viewer(geometry_root:Path,prediction_root:Path,project_root:Path,code_root:Path,
                   out:Path,viewer_builder:Path,point_limit:int=3000,
                   projection_root:Path|None=None)->dict[str,Any]:
    geometry_root=geometry_root.resolve();prediction_root=prediction_root.resolve()
    project_root=project_root.resolve();code_root=code_root.resolve();out=out.resolve()
    if out.exists():raise FileExistsError(f"refusing to overwrite V3.1 viewer delivery: {out}")
    prediction_freeze=prediction_root/"V3_METRIC_PREDICTIONS_FROZEN.json"
    side=prediction_root/"V3_METRIC_PREDICTIONS_FROZEN.sha256"
    if not prediction_freeze.is_file() or not side.is_file() or _sha256(prediction_freeze)!=side.read_text(encoding="ascii").split()[0]:
        raise RuntimeError("final V3.1 development prediction freeze is invalid")
    geometry_freeze=geometry_root/"V3_METRIC_PREDICTIONS_FROZEN.json"
    geometry_side=geometry_root/"V3_METRIC_PREDICTIONS_FROZEN.sha256"
    if not geometry_freeze.is_file() or not geometry_side.is_file() or _sha256(geometry_freeze)!=geometry_side.read_text(encoding="ascii").split()[0]:
        raise RuntimeError("source V3.1 geometry freeze is invalid")
    out.mkdir(parents=True,exist_ok=False);workspace=out/"viewer_source";workspace.mkdir()
    for name in ("inference_image_list.csv",):
        shutil.copy2(project_root/name,workspace/name)
    blind_src=project_root/"blind_input"
    if not blind_src.is_dir():raise FileNotFoundError(blind_src)
    try:(workspace/"blind_input").symlink_to(blind_src,target_is_directory=True)
    except OSError:shutil.copytree(blind_src,workspace/"blind_input")
    shutil.copy2(geometry_root/"camera_poses_vggt_slam_aligned.json",workspace/"camera_poses.json")
    annotation_root=projection_root.resolve() if projection_root is not None else geometry_root
    annotations=annotation_root/"dimension_annotations_v3_reprojection.json"
    if not annotations.is_file():raise FileNotFoundError(annotations)
    shutil.copy2(annotations,workspace/"dimension_annotations.json")
    (workspace/"code").mkdir()
    shutil.copy2(code_root/"standalone_viewer_runtime.js",workspace/"code"/"standalone_viewer_runtime.js")
    ply_info=_write_colored_ply(geometry_root/"geometry_vggt_slam_aligned.npz",workspace/"room_cloud_rgb.ply",point_limit)
    shutil.copy2(prediction_root/"predictions_metric.json",out/"predictions_metric.json")
    spec=importlib.util.spec_from_file_location("geofactor_v3_1_viewer_builder",viewer_builder.resolve())
    if spec is None or spec.loader is None:raise RuntimeError("cannot load standalone V3 viewer builder")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    viewer=out/"viewer_v31_metric.html";viewer_manifest=out/"viewer_v31_metric_manifest.json"
    module.build(viewer,viewer_manifest,predictions_override=out/"predictions_metric.json",project_root=workspace)
    html=viewer.read_text(encoding="utf-8").replace("GeoFactor Office V2.5 · Navigable Local Viewer",
        "GeoFactor OfficeBlind V3.1 · Development Viewer")
    html=html.replace("id=\"show3dDimensions\" type=\"checkbox\"", "id=\"show3dDimensions\" type=\"checkbox\" checked",1)
    prediction_doc=json.loads((prediction_root/"predictions_metric.json").read_text(encoding="utf-8"))
    scale=float(prediction_doc.get("scale_m_per_vggt_unit"))
    banner=(f"Office235 开发集候选：{scale:.5f} m/VGGT unit；Qwen3-VL 类别先验经开发集全局比例校准。"
        "此 Viewer 显示估计米制尺寸，不是独立测试结果。")
    html=html.replace("本文件内嵌冻结预测、RGB 点云、23 张照片/视频关键帧与三维投影线；只显示实际观察点，不合成不可见表面。",banner)
    viewer.write_text(html,encoding="utf-8")
    manifest=json.loads(viewer_manifest.read_text(encoding="utf-8"))
    manifest.update({"viewer_sha256":_sha256(viewer),"viewer_bytes":viewer.stat().st_size,
        "prediction_freeze_sha256":_sha256(prediction_freeze),"geometry_freeze_sha256":_sha256(geometry_freeze),
        "ground_truth_used":False,"office235_development_labels_used_for_scale_tuning":True,
        "point_cloud":ply_info})
    viewer_manifest.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return {"status":"BUILT_SELF_CONTAINED_V31_DEVELOPMENT_VIEWER","viewer":str(viewer),
        "viewer_sha256":_sha256(viewer),"viewer_bytes":viewer.stat().st_size,
        "embedded_view_count":manifest.get("embedded_view_count"),"point_cloud":ply_info,
        "prediction_freeze_sha256":_sha256(prediction_freeze),"ground_truth_used":False}


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-root",type=Path,required=True)
    parser.add_argument("--prediction-root",type=Path,required=True)
    parser.add_argument("--project-root",type=Path,required=True)
    parser.add_argument("--code-root",type=Path,required=True)
    parser.add_argument("--viewer-builder",type=Path,required=True)
    parser.add_argument("--projection-root",type=Path,default=None)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--points-per-view",type=int,default=3000)
    args=parser.parse_args()
    print(json.dumps(package_viewer(args.geometry_root,args.prediction_root,args.project_root,args.code_root,
        args.out,args.viewer_builder,args.points_per_view,args.projection_root),ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
