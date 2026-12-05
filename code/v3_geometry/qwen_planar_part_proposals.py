"""Propose image-space masks for planar object parts, without dimension labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

from PIL import Image


DEFAULT_MODEL = Path.home() / "local/geofactor/models/Qwen3-VL-4B-Instruct-ebb281ec70b05090aa6165b016eac8ec08e71b17"
PROMPT = """Inspect this crop of one computer monitor. Return ONLY JSON:
{"part":"display_panel","bbox_2d":[x0,y0,x1,y1],"visible":"full|partial|occluded|uncertain","evidence":"brief visual cue"}
Draw the tight box around only the active display panel including its outer bezel/frame. Exclude the neck, stand, base, cables, keyboard, and desk. The crop may contain clutter or partial occlusion. If the panel boundary cannot be distinguished, use visible=uncertain and bbox_2d=null. Coordinates must be normalized to 0..1000 relative to this crop. Do not give dimensions, distances, or 3D coordinates."""


def _sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def _load_qwen(log_path: Path, model_path: Path, model_factory: Any):
    attempts=[dict(max_new_tokens=256,local_files_only=True,enable_thinking=False,
        max_pixels=768*28*28,log_path=log_path),
        dict(max_new_tokens=256,local_files_only=True,max_pixels=768*28*28,log_path=log_path),
        dict(max_new_tokens=256,local_files_only=True,log_path=log_path)]
    last=None
    for kwargs in attempts:
        try:return model_factory(str(model_path),**kwargs)
        except TypeError as exc:last=exc
    raise last


def _parse_instance_id(value: str) -> tuple[str,int]:
    left,marker,instance=value.rpartition("|inst:")
    if not marker:raise ValueError(f"observation id has no local instance index: {value}")
    return left,int(instance)


def _crop_box(box:list[float], width:int,height:int,pad_fraction:float=.18)->tuple[list[int],tuple[int,int,int,int]]:
    x0,y0,x1,y1=[float(x) for x in box]
    pad=max(12.0,max(x1-x0,y1-y0)*pad_fraction)
    crop=(max(0,int(math.floor(x0-pad))),max(0,int(math.floor(y0-pad))),
        min(width,int(math.ceil(x1+pad))),min(height,int(math.ceil(y1+pad))))
    return [int(round(x0)),int(round(y0)),int(round(x1)),int(round(y1))],crop


def _normalized_box(result:Any,crop_size:tuple[int,int],crop_xyxy:tuple[int,int,int,int],
                    parent_box:list[int])->tuple[list[float]|None,str]:
    if not isinstance(result,dict):return None,"invalid_json_object"
    if str(result.get("visible","uncertain")).strip().lower() not in {"full","partial"}:
        return None,"panel_not_confidently_visible"
    box=result.get("bbox_2d")
    if not isinstance(box,(list,tuple)) or len(box)!=4:return None,"panel_box_missing"
    try:values=[float(x) for x in box]
    except (TypeError,ValueError):return None,"panel_box_not_numeric"
    if max(values)<=1.5:values=[1000*x for x in values]
    x0,y0,x1,y1=values
    if min(values)<-50 or max(values)>1050:return None,"panel_box_outside_normalized_range"
    x0,x1=sorted((max(0,min(1000,x0)),max(0,min(1000,x1))))
    y0,y1=sorted((max(0,min(1000,y0)),max(0,min(1000,y1))))
    cw,ch=crop_size;cx0,cy0,cx1,cy1=crop_xyxy
    px=[cx0+x0*cw/1000,cy0+y0*ch/1000,cx0+x1*cw/1000,cy0+y1*ch/1000]
    # The part proposal must stay within the original full-monitor detection.
    px=[max(px[0],parent_box[0]),max(px[1],parent_box[1]),
        min(px[2],parent_box[2]),min(px[3],parent_box[3])]
    if px[2]-px[0]<8 or px[3]-px[1]<8:return None,"panel_box_too_small_after_parent_clip"
    parent_area=max((parent_box[2]-parent_box[0])*(parent_box[3]-parent_box[1]),1)
    ratio=(px[2]-px[0])*(px[3]-px[1])/parent_area
    if ratio<.18 or ratio>1.02:return None,"panel_area_ratio_outside_valid_range"
    return [round(x,2) for x in px],"proposal_accepted"


def run(prediction_root:Path,project_root:Path,qwen_root:Path,out:Path,model_path:Path,log_path:Path,
        object_id:str="R01_monitor_01",model_factory:Any=None)->dict[str,Any]:
    prediction_root=prediction_root.resolve();project_root=project_root.resolve();qwen_root=qwen_root.resolve()
    out=out.resolve();model_path=model_path.resolve()
    if out.exists():raise FileExistsError(f"refusing to overwrite Qwen part proposals: {out}")
    prediction=json.loads((prediction_root/"predictions_metric.json").read_text(encoding="utf-8"))
    obj=next((x for x in prediction.get("objects",[]) if x.get("physical_object_id")==object_id),None)
    if obj is None:raise KeyError(f"object not found: {object_id}")
    image_rows={r["observation_id"]:r for r in csv.DictReader((project_root/"inference_image_list.csv").open(encoding="utf-8-sig",newline=""))}
    blind_root=project_root/"blind_input"
    out.mkdir(parents=True,exist_ok=False);crop_root=out/"crops";crop_root.mkdir()
    if model_factory is None:
        from geofactor.providers.qwen import QwenVL as model_factory
    model=_load_qwen(log_path,model_path,model_factory)
    proposals=[]
    for index,token in enumerate(obj.get("observation_ids",[])):
        try:view_id,local_index=_parse_instance_id(str(token))
        except ValueError:continue
        image_row=image_rows.get(view_id)
        if image_row is None:continue
        image_path=blind_root/image_row["original_path"]
        if not image_path.is_file():image_path=blind_root/image_row["normalized_path"]
        qwen_path=qwen_root/Path(image_row["normalized_path"]).with_suffix(".json").name
        if not image_path.is_file() or not qwen_path.is_file():continue
        qdoc=json.loads(qwen_path.read_text(encoding="utf-8"))
        furniture=qdoc.get("furniture",[])
        if local_index>=len(furniture):continue
        det=furniture[local_index]
        if str(det.get("category","")).lower()!="monitor":
            proposals.append({"physical_object_id":object_id,"view_id":view_id,"status":"base_instance_category_mismatch"})
            continue
        with Image.open(image_path) as image:
            image=image.convert("RGB");width,height=image.size
            parent_box,crop_xyxy=_crop_box(det["bbox_px"],width,height)
            crop=image.crop(crop_xyxy)
            crop_path=crop_root/f"{index:02d}_{crop_xyxy[0]}_{crop_xyxy[1]}_{image_path.stem}.jpg"
            crop.save(crop_path,quality=95)
        try:
            result=model.ask_json(PROMPT,images=[crop_path])
            part_box,status=_normalized_box(result,crop.size,crop_xyxy,parent_box)
        except Exception as exc:
            result={"error":str(exc)[:400]};part_box=None;status="qwen_inference_failed"
        proposals.append({"physical_object_id":object_id,"view_id":view_id,
            "observation_id":token,"source_kind":image_row.get("source_kind"),
            "image_path":image_row["original_path"],"image_sha256":_sha256(image_path),
            "base_instance_category":det.get("category"),"base_instance_bbox_px":parent_box,
            "crop_path":crop_path.relative_to(out).as_posix(),"crop_xyxy_px":list(crop_xyxy),
            "part":"display_panel","part_bbox_px":part_box,"visible":result.get("visible") if isinstance(result,dict) else None,
            "evidence":str(result.get("evidence",""))[:240] if isinstance(result,dict) else "",
            "raw_qwen_result":result,"status":status})
    manifest={"schema_version":"1.0","protocol":"Qwen3_VL_multiview_planar_part_bbox_proposals",
        "status":"complete","physical_object_id":object_id,"part_scope":"display_panel_excluding_stand",
        "model_id":"Qwen3-VL-4B-Instruct","model_path":str(model_path),
        "base_prediction_freeze_sha256":_sha256(prediction_root/"V3_METRIC_PREDICTIONS_FROZEN.json"),
        "ground_truth_used":False,"office_measurements_used":False,"independent_test_inputs_used":False,
        "proposals":proposals}
    (out/"qwen_planar_part_proposals.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze={"freeze_schema":"GeoFactor V3.1 Qwen planar-part proposals v1",
        "status":"FROZEN_IMAGE_ONLY_PART_PROPOSALS","ground_truth_used":False,
        "files":[{"path":p.relative_to(out).as_posix(),"bytes":p.stat().st_size,"sha256":_sha256(p)}
            for p in sorted(out.rglob("*")) if p.is_file()]}
    (out/"QWEN_PLANAR_PART_PROPOSALS_FROZEN.json").write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    fp=out/"QWEN_PLANAR_PART_PROPOSALS_FROZEN.json"
    (out/"QWEN_PLANAR_PART_PROPOSALS_FROZEN.sha256").write_text(f"{_sha256(fp)}  {fp.name}\n",encoding="ascii")
    return {"status":manifest["status"],"out":str(out),"proposal_count":len(proposals),
        "accepted_count":sum(row.get("status")=="proposal_accepted" for row in proposals),
        "input_view_count":len(obj.get("observation_ids",[]))}


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root",type=Path,required=True)
    parser.add_argument("--project-root",type=Path,required=True)
    parser.add_argument("--qwen-root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    parser.add_argument("--log",type=Path,required=True)
    parser.add_argument("--object-id",default="R01_monitor_01")
    parser.add_argument("--provider-root",type=Path,default=Path.home()/"Desktop/GeoFactorABCD")
    args=parser.parse_args()
    sys.path.insert(0,str(args.provider_root))
    print(json.dumps(run(args.prediction_root,args.project_root,args.qwen_root,args.out,
        args.model,args.log,args.object_id),ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
