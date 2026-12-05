"""Classify only missing unique V3 object IDs from frozen blind RGB observations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT=Path.home()/"Desktop/GeoFactorABCD"
sys.path.insert(0,str(PROJECT))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model_workers.scene_relation_qwen_worker import (  # noqa: E402
    CLASSIFY_PROMPT,OBJECT_CATEGORIES,_ask_base_json,_overlay,_reserve_gpu,
)
from geofactor.providers.qwen import QwenVL  # noqa: E402


def _sha256(path:Path)->str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):digest.update(block)
    return digest.hexdigest()


def _verify_freeze(path:Path)->str:
    freeze=path.with_suffix(path.suffix+".freeze.json")
    sidecar=path.with_suffix(path.suffix+".freeze.sha256")
    if not freeze.is_file() or not sidecar.is_file():
        raise RuntimeError(f"Qwen scene output is not frozen: {path}")
    digest=_sha256(freeze)
    if sidecar.read_text(encoding="ascii").split()[0]!=digest:
        raise RuntimeError("Qwen scene freeze checksum mismatch")
    manifest=json.loads(freeze.read_text(encoding="utf-8"))
    for item in manifest.get("files",[]):
        source=path.parent/Path(item["path"]).name
        if not source.is_file() or source.stat().st_size!=item.get("bytes") or _sha256(source)!=item.get("sha256"):
            raise RuntimeError(f"Qwen frozen output changed: {source}")
    return digest


def _normalize_rows(raw:Any)->list[dict]:
    if isinstance(raw,dict):
        return [{"physical_object_id":key,**value} if isinstance(value,dict)
            else {"physical_object_id":key,"category":value} for key,value in raw.items()]
    return [row for row in raw if isinstance(row,dict)] if isinstance(raw,list) else []


def recover(qwen_scene_path:Path,associations_path:Path,image_list_path:Path,blind_root:Path,
            out:Path,model_path:Path,*,min_free_mib:int=24576,wait_seconds:int=0)->dict[str,Any]:
    qwen_scene_path=qwen_scene_path.resolve();associations_path=associations_path.resolve()
    image_list_path=image_list_path.resolve();blind_root=blind_root.resolve();out=out.resolve()
    if out.exists() or out.with_suffix(out.suffix+".freeze.json").exists():
        raise FileExistsError(f"refusing to overwrite Qwen classification recovery: {out}")
    qwen_freeze_sha=_verify_freeze(qwen_scene_path)
    qwen=json.loads(qwen_scene_path.read_text(encoding="utf-8"))
    if qwen.get("ground_truth_used") is True:raise ValueError("Qwen scene output declares ground-truth use")
    associations=json.loads(associations_path.read_text(encoding="utf-8"))
    image_rows={row["observation_id"]:row for row in csv.DictReader(
        image_list_path.open(encoding="utf-8-sig",newline="")) if row.get("observation_id")}
    observations=associations.get("observation_associations",[])
    rows_by_object=defaultdict(list)
    for row in observations:
        oid=str(row.get("physical_object_id",""))
        if oid and row.get("view_id") in image_rows and row.get("bbox_px"):
            rows_by_object[oid].append(row)
    classified=_normalize_rows(qwen.get("object_classifications",{}))
    existing_ids={str(row.get("physical_object_id")) for row in classified if row.get("physical_object_id")}
    missing=sorted(set(rows_by_object)-existing_ids)
    if not missing:
        result={"schema_version":"1.0","status":"NO_MISSING_OBJECT_CLASSIFICATIONS",
            "classification_rows":[],"missing_ids":[],"ground_truth_used":False,
            "source_qwen_freeze_sha256":qwen_freeze_sha}
    else:
        visibility_priority={"full":3,"visible":3,"partial":2,"occluded":1,"unknown":0}
        visibility_by_obs={}
        for view in qwen.get("per_view",[]):
            for item in view.get("object_visibility",[]):
                if isinstance(item,dict):
                    visibility_by_obs[str(item.get("observation_id",""))]=str(item.get("state","unknown")).lower()
        lock,card=_reserve_gpu(min_free_mib,wait_seconds)
        rows_out=[];failures=[]
        try:
            import torch
            if not torch.cuda.is_available():raise RuntimeError("reserved CUDA device is unavailable")
            free_bytes,_=torch.cuda.mem_get_info()
            if free_bytes<min_free_mib*1024*1024:raise RuntimeError("GPU fell below admission threshold")
            model=QwenVL(str(model_path),local_files_only=True,max_new_tokens=420,max_pixels=768*28*28)
            for oid in missing:
                candidates=rows_by_object[oid]
                chosen=max(candidates,key=lambda row:(
                    visibility_priority.get(visibility_by_obs.get(str(row.get("observation_id","")),
                        str(row.get("visible","unknown")).lower()),0),
                    max(0.0,(float(row["bbox_px"][2])-float(row["bbox_px"][0]))*
                        (float(row["bbox_px"][3])-float(row["bbox_px"][1]))),
                    str(row.get("view_id",""))))
                image_row=image_rows[chosen["view_id"]]
                image_path=blind_root/image_row["normalized_path"]
                if not image_path.is_file():
                    failures.append({"physical_object_id":oid,"status":"missing_image",
                        "observation_id":chosen.get("observation_id")});continue
                visible=str(chosen.get("visible","unknown"))
                context={"view_id":chosen["view_id"],"objects":[{
                    "physical_object_id":oid,"category":chosen.get("category","other"),
                    "bbox_px":chosen["bbox_px"],"existing_visibility_label":visible,
                    "observation_id":chosen.get("observation_id")}]}
                prompt=CLASSIFY_PROMPT+"\nVIEW CONTEXT:\n"+json.dumps(context,ensure_ascii=False)
                try:
                    response=_ask_base_json(model,prompt,images=[_overlay(image_path,[{
                        "physical_object_id":oid,"category":chosen.get("category","other"),
                        "bbox_px":chosen["bbox_px"]}])])
                    rows=_normalize_rows(response.get("object_classifications",[]))
                    match=next((row for row in rows if str(row.get("physical_object_id"))==oid),None)
                    if match is None or match.get("category") not in OBJECT_CATEGORIES:
                        failures.append({"physical_object_id":oid,"status":"no_valid_classification",
                            "observation_id":chosen.get("observation_id")});continue
                    try:confidence=float(match.get("confidence"))
                    except (TypeError,ValueError):confidence=0.0
                    if not 0<=confidence<=1:confidence=0.0
                    rows_out.append({"physical_object_id":oid,"category":match["category"],
                        "subtype":str(match.get("subtype") or match["category"])[:100],
                        "confidence":confidence,"rationale":str(match.get("rationale",""))[:240],
                        "view_id":chosen["view_id"],"observation_id":chosen.get("observation_id"),
                        "input_sha256":_sha256(image_path),
                        "source":"base Qwen3-VL single-object classification recovery"})
                except Exception as exc:
                    failures.append({"physical_object_id":oid,"status":"qwen_call_failed",
                        "error":f"{type(exc).__name__}: {str(exc)[:240]}"})
                print(f"classified {oid}: {len(rows_out)}/{len(missing)} recovered",flush=True)
        finally:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()
        result={"schema_version":"1.0","status":"ALL_MISSING_CLASSIFICATIONS_RECOVERED"
                if len(rows_out)==len(missing) else "PARTIAL_CLASSIFICATION_RECOVERY",
            "classification_rows":rows_out,"missing_ids":missing,"failures":failures,
            "existing_unique_classification_ids":len(existing_ids),
            "ground_truth_used":False,"source_qwen_freeze_sha256":qwen_freeze_sha}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze={"freeze_schema":"Qwen missing-object classification recovery v1",
        "files":[{"path":out.name,"bytes":out.stat().st_size,"sha256":_sha256(out)}],
        "input_sha256":{"qwen_scene_freeze":qwen_freeze_sha,
            "associations":_sha256(associations_path),"image_list":_sha256(image_list_path)},
        "ground_truth_used":False}
    freeze_path=out.with_suffix(out.suffix+".freeze.json")
    freeze_path.write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze_sha=_sha256(freeze_path)
    out.with_suffix(out.suffix+".freeze.sha256").write_text(
        f"{freeze_sha}  {freeze_path.name}\n",encoding="ascii")
    result["output_sha256"]=_sha256(out);result["freeze_sha256"]=freeze_sha
    return result


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-scene",type=Path,required=True)
    parser.add_argument("--associations",type=Path,required=True)
    parser.add_argument("--image-list",type=Path,required=True)
    parser.add_argument("--blind-root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--min-free-mib",type=int,default=24576)
    parser.add_argument("--wait-seconds",type=int,default=0)
    args=parser.parse_args()
    print(json.dumps(recover(args.qwen_scene,args.associations,args.image_list,args.blind_root,
        args.out,args.model,min_free_mib=args.min_free_mib,wait_seconds=args.wait_seconds),
        ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
