"""Reconstruct Qwen missed-instance proposals as isolated 3D object candidates.

The script copies Qwen/SAM inputs to a new directory, runs SAM3 only for views
with new boxes, reuses cached VGGT per-pixel geometry, re-associates instances,
and appends only objects that have no observation overlap with the frozen base.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def _iou(a:list[float],b:list[float])->float:
    x0=max(a[0],b[0]);y0=max(a[1],b[1]);x1=min(a[2],b[2]);y1=min(a[3],b[3])
    inter=max(0.0,x1-x0)*max(0.0,y1-y0)
    area_a=max(0.0,a[2]-a[0])*max(0.0,a[3]-a[1]);area_b=max(0.0,b[2]-b[0])*max(0.0,b[3]-b[1])
    return inter/max(area_a+area_b-inter,1e-9)


def _copy_base_qwen(base_qwen:Path,out_qwen:Path,proposal_doc:dict,image_rows:dict,
                    min_confidence:float)->tuple[set[str],list[dict]]:
    out_qwen.mkdir(parents=True,exist_ok=False)
    for path in base_qwen.glob("*.json"):
        shutil.copy2(path,out_qwen/path.name)
    affected=set();accepted=[]
    by_stem={Path(row["normalized_path"]).stem:row for row in image_rows.values()}
    for index,proposal in enumerate(proposal_doc.get("missed_instance_candidates",[]),1):
        try:confidence=float(proposal.get("confidence",0.0));box=[float(x) for x in proposal["bbox_px"]]
        except (TypeError,ValueError,KeyError):continue
        if confidence<min_confidence or len(box)!=4:continue
        view=proposal.get("view_id")
        image_row=image_rows.get(view)
        if not image_row:continue
        stem=Path(image_row["normalized_path"]).stem
        path=out_qwen/f"{stem}.json"
        if not path.is_file():continue
        record=json.loads(path.read_text(encoding="utf-8"))
        furniture=record.get("furniture",[])
        if any(_iou(box,[float(v) for v in row.get("bbox_px",[])])>=0.5
               for row in furniture if isinstance(row.get("bbox_px"),list) and len(row["bbox_px"])==4):
            continue
        candidate_id=f"MISS_{index:04d}"
        local_index=len(furniture)
        furniture.append({"name":f"{proposal.get('category','object')} · Qwen recall candidate {candidate_id}",
            "category":proposal["category"],"bbox_px":box,"visible":proposal.get("visibility","partial"),
            "visual_description":proposal.get("visual_description",""),"fixed_structure":False,
            "scene_relation_candidate_id":candidate_id,"scene_relation_proposal_confidence":confidence})
        record["furniture"]=furniture
        record["scene_relation_recall_candidates_added"]=True
        path.write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        affected.add(stem)
        accepted.append({"proposal_id":candidate_id,"view_id":view,"category":proposal["category"],
                         "local_observation_index":local_index,"bbox_px":box,"confidence":confidence,
                         "qwen_input":path.name})
    return affected,accepted


def _copy_unaffected_sam(base_sam:Path,out_sam:Path,affected:set[str])->None:
    out_sam.mkdir(parents=True,exist_ok=False)
    for source in base_sam.rglob("*"):
        if not source.is_file():continue
        stem=source.stem
        # mask files end in .npz and share the corresponding image stem.
        if stem in affected:continue
        rel=source.relative_to(base_sam);target=out_sam/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)


def _gpu_reservation(min_free_mib:int,wait_seconds:int)->tuple[object,dict]:
    import fcntl
    lock_path=Path("/tmp/roomintel_gpu.lock")
    deadline=time.time()+max(0,wait_seconds)
    while True:
        lock=lock_path.open("a+")
        try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close();cards=[]
        else:
            try:
                p=subprocess.run(["nvidia-smi","--query-gpu=index,memory.free,memory.total",
                    "--format=csv,noheader,nounits"],check=True,capture_output=True,text=True,timeout=20)
                cards=[]
                for line in p.stdout.splitlines():
                    cols=[x.strip() for x in line.split(",")]
                    if len(cols)==3 and int(cols[1])>=min_free_mib:
                        cards.append({"index":int(cols[0]),"free_mib":int(cols[1]),"total_mib":int(cols[2])})
                if cards:return lock,max(cards,key=lambda x:x["free_mib"])
            except Exception:
                fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close();raise
            fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()
        if time.time()>=deadline:raise RuntimeError(f"no shared GPU with {min_free_mib} MiB free")
        time.sleep(min(60,max(1,deadline-time.time())))


def _metric_object(obj:dict,new_id:str,scale:float|None,scale_status:str,scale_confidence:str)->dict:
    ext=obj.get("observed_extent") or {};obs={a:float(ext[a]) for a in ("L","W","H") if ext.get(a) is not None}
    estimates={a:(obs[a]*scale if scale is not None and a in obs else None) for a in ("L","W","H")}
    dims={}
    for axis in ("L","W","H"):
        value=obs.get(axis)
        dims[axis]={"value":None,"observed_extent_relative":value,"unit":"VGGT units",
                    "confidence":None,"uncertainty":None,"identifiability":"relative_extent_only"}
    return {"physical_object_id":new_id,"room_id":obj.get("room_id","R01"),
        "room_type":obj.get("room_type","office"),"name":obj.get("name",obj.get("category","object")),
        "category":obj.get("category","other"),"observation_ids":list(obj.get("observation_ids",[])),
        "observed_views":int(obj.get("observed_views",0)),"views":list(obj.get("views",[])),
        "supporting_images":list(obj.get("supporting_images",[])),"center":obj.get("center"),
        "center_x":obj.get("center_x"),"center_y":obj.get("center_y"),"center_z":obj.get("center_z"),
        "yaw_rad":obj.get("yaw_rad",obj.get("yaw")),"yaw":obj.get("yaw_rad",obj.get("yaw")),
        "local_axes":obj.get("local_axes"),"geometry_model":obj.get("geometry_model","observed_surface_obb"),
        "fixed_structure":bool(obj.get("fixed_structure",False)),"wall_plane":obj.get("wall_plane"),
        "dimensions":dims,"observed_extent":obs,
        "estimated_dimensions_m":estimates,"scale_source":"existing room anchor route; not refit from furniture",
        "scale_confidence":scale_confidence,"scale_status":scale_status,
        "identifiability":"relative_edges_scaled_with_room_anchor; approximate estimate",
        "metric_label_status":"approximate_estimated_not_measured",
        "surface_completeness":"candidate from Qwen missed-box proposal + SAM3 mask + cached VGGT points",
        "identity_confidence_level":"medium" if obj.get("observed_views",0)>=2 else "low_single_view_candidate",
        "source_candidate_physical_object_id":obj.get("physical_object_id"),
        "source_method":"qwen_recall_sam3_cached_vggt_reassociation_candidate",
        "ground_truth_used":False}


def main()->int:
    ap=argparse.ArgumentParser(description="Turn Qwen missed 2D instances into isolated SAM3/VGGT 3D object candidates")
    ap.add_argument("--qwen-response",type=Path,required=True)
    ap.add_argument("--qwen-freeze",type=Path,required=True)
    ap.add_argument("--base-qwen",type=Path,required=True)
    ap.add_argument("--base-sam3",type=Path,required=True)
    ap.add_argument("--geometry",type=Path,required=True)
    ap.add_argument("--room-frame",type=Path,required=True)
    ap.add_argument("--scale-estimate",type=Path,required=True)
    ap.add_argument("--camera-poses",type=Path,required=True)
    ap.add_argument("--image-list",type=Path,required=True)
    ap.add_argument("--blind-root",type=Path,required=True)
    ap.add_argument("--base-prediction",type=Path,required=True)
    ap.add_argument("--base-associations",type=Path,required=True)
    ap.add_argument("--base-freeze",type=Path,required=True)
    ap.add_argument("--scale-route",type=Path,required=True)
    ap.add_argument("--feature-tracks",type=Path,default=None)
    ap.add_argument("--sam-python",type=Path,default=None)
    ap.add_argument("--association-python",type=Path,default=None)
    ap.add_argument("--min-confidence",type=float,default=0.75)
    ap.add_argument("--min-free-mib",type=int,default=12288)
    ap.add_argument("--wait-for-gpu-seconds",type=int,default=0)
    ap.add_argument("--project-root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError(f"refusing to overwrite {args.out}")
    base_freeze_sha=_sha256(args.base_freeze)
    base_freeze_doc=json.loads(args.base_freeze.read_text(encoding="utf-8"))
    if base_freeze_doc.get("ground_truth_used_for_inference",False):
        raise RuntimeError("base V2.5 freeze marks Ground Truth as used during inference")
    base_pred_files={Path(x.get("relative_path",x.get("path",""))).name:x.get("sha256")
        for x in base_freeze_doc.get("prediction_files",base_freeze_doc.get("files",[]))}
    if base_pred_files.get(args.base_prediction.name)!=_sha256(args.base_prediction):
        raise RuntimeError("base prediction checksum does not match its freeze manifest")
    qwen_doc=json.loads(args.qwen_response.read_text(encoding="utf-8"))
    qwen_freeze=json.loads(args.qwen_freeze.read_text(encoding="utf-8"))
    qwen_files={Path(x.get("path","")).name:x.get("sha256") for x in qwen_freeze.get("files",[])}
    if qwen_doc.get("base_prediction_freeze_sha256")!=base_freeze_sha or qwen_freeze.get("base_prediction_freeze_sha256")!=base_freeze_sha:
        raise RuntimeError("Qwen recall review belongs to a different frozen base")
    if qwen_files.get(args.qwen_response.name)!=_sha256(args.qwen_response):
        raise RuntimeError("Qwen response checksum does not match its freeze")
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    image_rows={r["observation_id"]:r for r in csv.DictReader(args.image_list.open(encoding="utf-8-sig",newline=""))}
    qwen_dir=out/"qwen_candidate";sam_dir=out/"sam3_candidate"
    affected,proposals=_copy_base_qwen(args.base_qwen,qwen_dir,qwen_doc,image_rows,args.min_confidence)
    if not proposals:
        raise RuntimeError("no missed 2D candidates passed the explicit confidence/duplicate filter")
    _copy_unaffected_sam(args.base_sam3,sam_dir,affected)
    sam_python=str(args.sam_python) if args.sam_python else sys.executable
    sam_command=[sam_python,str(Path(__file__).resolve().with_name("sam3_worker.py")),
        "--images",str(args.blind_root),"--qwen",str(qwen_dir),"--out",str(sam_dir)]
    lock,gpu=_gpu_reservation(args.min_free_mib,args.wait_for_gpu_seconds)
    env=os.environ.copy();env["CUDA_VISIBLE_DEVICES"]=str(gpu["index"])
    try:
        sam_log=out/"sam3_worker.log"
        with sam_log.open("w",encoding="utf-8") as stream:
            sam_result=subprocess.run(sam_command,env=env,stdout=stream,stderr=subprocess.STDOUT,text=True)
    finally:
        import fcntl
        fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()
    if sam_result.returncode:
        raise RuntimeError(f"SAM3 recall candidate stage failed; see {sam_log}")
    tracks=args.feature_tracks
    if tracks is None:
        tracks=out/"empty_feature_tracks.csv"
        tracks.write_text("source_observation_id,target_observation_id,source_x_px,source_y_px,target_x_px,target_y_px,descriptor_distance,track_status\n",encoding="utf-8")
    assoc_python=str(args.association_python) if args.association_python else sys.executable
    associations_dir=out/"association_candidate"
    command=[assoc_python,str(Path(__file__).resolve().with_name("associate_instances.py")),
        "--geometry",str(args.geometry),"--room-frame",str(args.room_frame),"--scale",str(args.scale_estimate),
        "--camera-poses",str(args.camera_poses),"--image-list",str(args.image_list),
        "--qwen",str(qwen_dir),"--sam3",str(sam_dir),"--feature-tracks",str(tracks),"--out",str(associations_dir)]
    result=subprocess.run(command,capture_output=True,text=True)
    if result.returncode:raise RuntimeError(f"candidate instance association failed: {result.stderr[-2000:]}")
    candidate_assoc=json.loads((associations_dir/"instance_associations.json").read_text(encoding="utf-8"))
    base_assoc=json.loads(args.base_associations.read_text(encoding="utf-8"))
    base_ids={o.get("physical_object_id"):set(o.get("observation_ids",[])) for o in base_assoc.get("objects",[])}
    used_obs=set().union(*base_ids.values()) if base_ids else set()
    proposal_slots={(x["view_id"],int(x["local_observation_index"])) for x in proposals}
    candidate_associations=[r for r in candidate_assoc.get("observation_associations",[])
        if (r.get("view_id"),int(r.get("local_observation_index",-1))) in proposal_slots]
    candidate_physical_ids={r.get("physical_object_id") for r in candidate_associations}
    candidate_evidence_by_physical={}
    for row in candidate_associations:
        candidate_evidence_by_physical.setdefault(row.get("physical_object_id"),[]).append(row.get("observation_id"))
    route=json.loads(args.scale_route.read_text(encoding="utf-8"));scale=route.get("estimated_m_per_unit")
    scale=float(scale) if scale is not None and float(scale)>0 else None
    base_prediction=json.loads(args.base_prediction.read_text(encoding="utf-8"))
    merged=json.loads(json.dumps(base_prediction))
    new_objects=[]
    for candidate in candidate_assoc.get("objects",[]):
        obs=set(candidate.get("observation_ids",[]))
        if not obs or obs&used_obs or candidate.get("physical_object_id") not in candidate_physical_ids:continue
        new_id=f"{candidate.get('room_id','R01')}_qwen_recall_{len(new_objects)+1:03d}"
        new_object=_metric_object(candidate,new_id,scale,route.get("status","not_metric_identifiable"),route.get("confidence","low"))
        new_object["qwen_missed_proposal_observation_ids"]=sorted(set(candidate_evidence_by_physical.get(candidate.get("physical_object_id"),[])))
        new_objects.append(new_object)
    merged.setdefault("objects",[]).extend(new_objects)
    merged["scene_object_recall_status"]="candidate additions; base V2.5 objects unchanged"
    merged["scene_object_recall_candidate_count"]=len(new_objects)
    pred_path=out/"predictions_v2_5_object_recall_candidate.json"
    pred_path.write_text(json.dumps(merged,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    new_path=out/"new_objects.json"
    new_path.write_text(json.dumps({"objects":new_objects,"ground_truth_used":False,
        "qwen_2d_proposals":proposals,"source_candidate_associations":str(associations_dir/"instance_associations.json")},
        ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    from build_file_viewer import build as build_viewer
    viewer=out/"viewer_v25_object_recall_candidate.html";viewer_manifest_path=out/"viewer_v25_object_recall_candidate_manifest.json"
    viewer_manifest=build_viewer(viewer,viewer_manifest_path,pred_path,args.project_root)
    banner='<aside style="position:sticky;top:64px;z-index:20;margin:10px;padding:12px 16px;border:1px solid #d29b39;border-radius:10px;background:#332710;color:#ffe2a0;font:600 14px/1.5 system-ui">物体召回候选视图：新增框来自 Qwen 2D 提案，经 SAM3 掩膜和缓存 VGGT 点云重新关联；新对象为 estimated 候选，不修改 V2.5 基线。照片投影线仍使用基线标注。</aside>'
    viewer.write_text(viewer.read_text(encoding="utf-8").replace("<body>","<body>"+banner,1),encoding="utf-8")
    viewer_manifest_doc=json.loads(viewer_manifest_path.read_text(encoding="utf-8"));viewer_manifest_doc["viewer_sha256"]=_sha256(viewer)
    viewer_manifest_path.write_text(json.dumps(viewer_manifest_doc,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze_files=[pred_path,new_path,viewer,viewer_manifest_path,associations_dir/"instance_associations.json"]
    freeze_files.extend(sorted(p for d in (qwen_dir,sam_dir) for p in d.rglob("*") if p.is_file()))
    source_code_paths={"promote_missed_instance_candidates.py":Path(__file__).resolve(),
        "scene_relation_qwen_worker.py":Path(__file__).resolve().with_name("model_workers")/"scene_relation_qwen_worker.py",
        "sam3_worker.py":Path(__file__).resolve().with_name("model_workers")/"sam3_worker.py",
        "associate_instances.py":Path(__file__).resolve().with_name("associate_instances.py"),
        "build_file_viewer.py":Path(__file__).resolve().with_name("build_file_viewer.py")}
    manifest={"freeze_schema":"GeoFactor OfficeBlind V2.5 object recall candidate v1",
        "base_prediction_freeze_sha256":base_freeze_sha,"candidate_object_count":len(new_objects),
        "qwen_2d_proposal_count":len(proposals),"ground_truth_used":False,
        "candidate_promoted_to_base":False,
        "source_input_sha256":{"qwen_response":_sha256(args.qwen_response),"qwen_freeze":_sha256(args.qwen_freeze),
            "base_prediction":_sha256(args.base_prediction),"base_freeze":base_freeze_sha,
            "base_associations":_sha256(args.base_associations),"cached_vggt_geometry":_sha256(args.geometry),
            "room_frame":_sha256(args.room_frame),"camera_poses":_sha256(args.camera_poses),
            "scale_route":_sha256(args.scale_route),"image_list":_sha256(args.image_list)},
        "source_code_sha256":{name:_sha256(path) for name,path in source_code_paths.items() if path.is_file()},
        "files":[{"path":p.relative_to(out).as_posix(),"sha256":_sha256(p),"bytes":p.stat().st_size} for p in freeze_files],
        "viewer_sha256":_sha256(viewer),"sam3_gpu_index":gpu["index"],"sam3_gpu_free_mib_at_start":gpu["free_mib"]}
    freeze_path=out/"OBJECT_RECALL_CANDIDATES_FROZEN.json"
    freeze_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"OBJECT_RECALL_CANDIDATES_FROZEN.sha256").write_text(f"{_sha256(freeze_path)}  {freeze_path.name}\n",encoding="ascii")
    print(json.dumps({"status":"OBJECT_RECALL_CANDIDATE_FROZEN","candidate_object_count":len(new_objects),
        "viewer":str(viewer),"freeze_sha256":_sha256(freeze_path)},ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
