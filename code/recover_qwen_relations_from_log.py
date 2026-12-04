"""Recover structured relation outputs from a completed Qwen generation log.

This is for cases where every model call was logged but post-inference
aggregation failed. It does not call a model and never reads evaluator data.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

RELATIONS={"occluded_by","supported_by","rests_on","touching","adjacent_to",
           "parallel_to","perpendicular_to","in_front_of","behind","above","below","inside","contains"}
CATEGORIES={"bed","mattress","bedside_table","wardrobe","desk","table","dining_chair","chair","sofa","stool",
            "cabinet","bookcase","whiteboard","window","door","tv","monitor","printer","humidifier","plant",
            "lamp","fan","refrigerator","kitchen_cabinet","countertop","sink","stove","oven","microwave",
            "washing_machine","toilet","bathtub","shower","vanity","mirror","other"}


def _sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def _json_after(text:str,marker:str|None=None):
    text=text.strip()
    if marker and marker in text:text=text.rsplit(marker,1)[1].strip()
    start=text.find("{")
    if start<0:raise ValueError("no JSON object")
    return json.JSONDecoder().raw_decode(text[start:])[0]


def recover(args:argparse.Namespace)->dict:
    for p in (args.out,args.out.with_suffix(args.out.suffix+".freeze.json"),
              args.out.with_suffix(args.out.suffix+".freeze.sha256")):
        if p.exists():raise FileExistsError(f"refusing to overwrite {p}")
    request=json.loads(args.request.read_text(encoding="utf-8"))
    associations=json.loads(args.associations.read_text(encoding="utf-8"))
    image_rows={r["observation_id"]:r for r in csv.DictReader(args.image_list.open(encoding="utf-8-sig",newline=""))}
    by_view=defaultdict(list)
    for row in associations.get("observation_associations",[]):
        if row.get("view_id") and row.get("physical_object_id") and row.get("bbox_px"):
            by_view[row["view_id"]].append(row)
    log_records=[];invalid_rows=0
    for line in args.log.read_text(encoding="utf-8").splitlines():
        if not line.strip():continue
        try:record=json.loads(line)
        except json.JSONDecodeError:invalid_rows+=1;continue
        prompt=record.get("prompt","")
        try:context=_json_after(prompt,"VIEW CONTEXT:\n")
        except ValueError:invalid_rows+=1;continue
        view_id=context.get("view_id")
        if view_id not in by_view:invalid_rows+=1;continue
        log_records.append({"view_id":view_id,"record":record,"context":context})
    latest={}
    for row in log_records:
        latest[row["view_id"]]=row
    per_view=[];failures=[];view_hashes={}
    for view_id,entry in sorted(latest.items()):
        rec=entry["record"];image_row=image_rows.get(view_id)
        if not image_row:
            failures.append({"view_id":view_id,"error":"view missing from image list"});continue
        image_path=args.blind_root/image_row["normalized_path"]
        rows=by_view[view_id];known={r["physical_object_id"] for r in rows}
        obs_by_obj={r["physical_object_id"]:r["observation_id"] for r in rows}
        try:
            response=_json_after(rec.get("response",""))
        except ValueError as exc:
            failures.append({"view_id":view_id,"error":str(exc),"json_valid":rec.get("json_valid")});continue
        relations=[]
        for raw in response.get("relations",[]):
            if not isinstance(raw,dict):continue
            subject=raw.get("subject_object_id");target=raw.get("object_id");kind=raw.get("relation")
            try:confidence=float(raw.get("confidence"))
            except (TypeError,ValueError):continue
            if subject not in known or (target not in known and target!="room_floor") or kind not in RELATIONS:continue
            if target==subject or not 0<=confidence<=1:continue
            evidence=[obs_by_obj[subject]]
            if target in obs_by_obj:evidence.append(obs_by_obj[target])
            relations.append({"relation_id":f"QWEN_{view_id}_{subject}_{kind}_{target}",
                "subject_object_id":subject,"relation":kind,"object_id":target,
                "confidence":confidence,"confidence_mean":confidence,"view_id":view_id,
                "source_group":image_row.get("source_video") or view_id,
                "evidence_observation_ids":evidence,
                "rationale":str(raw.get("rationale",""))[:240],
                "source":"recovered_local_qwen_vl_generation_log"})
        visibility=[]
        for raw in response.get("object_visibility",[]):
            if not isinstance(raw,dict):continue
            oid=raw.get("physical_object_id")
            if oid not in known or raw.get("state") not in {"full","partial","occluded","unknown"}:continue
            visibility.append({"physical_object_id":oid,"state":raw["state"],
                "hidden_part":raw.get("hidden_part","unknown"),"observation_id":obs_by_obj[oid],"view_id":view_id})
        from PIL import Image
        with Image.open(image_path) as img:image_w,image_h=img.size
        missed=[]
        for raw in response.get("missed_instance_candidates",[]):
            if not isinstance(raw,dict):continue
            box=raw.get("bbox_2d");cat=raw.get("category")
            try:confidence=float(raw.get("confidence"));coords=[float(x) for x in box]
            except (TypeError,ValueError):continue
            if cat not in CATEGORIES or len(coords)!=4 or not 0<=confidence<=1:continue
            x0,y0,x1,y1=coords
            if x0<0 or y0<0 or x1>image_w or y1>image_h or x1<=x0 or y1<=y0:continue
            if raw.get("visibility") not in {"full","partial"}:continue
            area=(x1-x0)*(y1-y0);duplicate=False
            for known_row in rows:
                kx0,ky0,kx1,ky1=map(float,known_row["bbox_px"])
                inter=max(0.0,min(x1,kx1)-max(x0,kx0))*max(0.0,min(y1,ky1)-max(y0,ky0))
                ka=max(0.0,kx1-kx0)*max(0.0,ky1-ky0);union=area+ka-inter
                if union>0 and inter/union>=0.5:duplicate=True;break
            if duplicate:continue
            missed.append({"category":cat,"bbox_px":[round(x,2) for x in coords],
                "confidence":confidence,"visual_description":str(raw.get("visual_description",""))[:240],
                "visibility":raw["visibility"],"view_id":view_id,
                "status":"unassociated_detection_proposal_review_only"})
        if image_path.is_file():view_hashes[view_id]=_sha256(image_path)
        per_view.append({"view_id":view_id,"source_group":image_row.get("source_video") or view_id,
            "source_kind":image_row.get("source_kind"),"relations":relations,
            "object_visibility":visibility,"missed_instance_candidates":missed,
            "input_sha256":view_hashes.get(view_id),"status":"done",
            "recovered_from_generation_log":True})
    grouped=defaultdict(list)
    for view in per_view:
        for rel in view["relations"]:
            grouped[(rel["subject_object_id"],rel["relation"],rel["object_id"])].append(rel)
    relations=[]
    for (subject,kind,target),evidence in sorted(grouped.items()):
        views=sorted({x["view_id"] for x in evidence});groups=sorted({x["source_group"] for x in evidence})
        relations.append({"relation_id":f"QWEN_RECOVERED_{len(relations)+1:04d}",
            "subject_object_id":subject,"relation":kind,"object_id":target,
            "confidence":sum(x["confidence"] for x in evidence)/len(evidence),
            "confidence_mean":sum(x["confidence"] for x in evidence)/len(evidence),
            "supporting_view_count":len(views),"supporting_source_group_count":len(groups),
            "supporting_views":views,"supporting_source_groups":groups,
            "evidence_observation_ids":sorted({o for x in evidence for o in x["evidence_observation_ids"]}),
            "status":"multi_view_candidate" if len(views)>=2 else "single_view_candidate",
            "source":"recovered per-view Qwen generation log"})
    result={"schema_version":"1.0","status":"RECOVERED_FROM_QWEN_GENERATION_LOGS",
        "model_id":next((x["record"].get("model") for x in log_records if x["record"].get("model")),None),
        "model_revision":next((x["record"].get("revision") for x in log_records if x["record"].get("revision")),None),
        "base_prediction_freeze_sha256":request.get("base_prediction_freeze_sha256"),
        "relations":relations,"per_view":per_view,
        "missed_instance_candidates":[m for v in per_view for m in v["missed_instance_candidates"]],
        "failures":failures,"n_log_records":len(log_records),"n_views_recovered":len(per_view),
        "n_relations":len(relations),"n_missed_instance_candidates":sum(len(v["missed_instance_candidates"]) for v in per_view),
        "invalid_log_rows":invalid_rows,"ground_truth_used":False,
        "recovery_note":"No model was re-run; outputs were parsed from the already completed local Qwen generation log."}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    manifest={"freeze_schema":"GeoFactor OfficeBlind V2.5 recovered Qwen relation response v1",
        "base_prediction_freeze_sha256":request.get("base_prediction_freeze_sha256"),
        "source_input_sha256":{"qwen_generation_log":_sha256(args.log),"request":_sha256(args.request),
                                "associations":_sha256(args.associations),"image_list":_sha256(args.image_list)},
        "source_image_sha256":view_hashes,"source_code_sha256":_sha256(Path(__file__).resolve()),
        "ground_truth_used":False,
        "files":[{"path":args.out.name,"sha256":_sha256(args.out),"bytes":args.out.stat().st_size}]}
    freeze_path=args.out.with_suffix(args.out.suffix+".freeze.json")
    freeze_sha_path=args.out.with_suffix(args.out.suffix+".freeze.sha256")
    freeze_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze_sha_path.write_text(f"{_sha256(freeze_path)}  {freeze_path.name}\n",encoding="ascii")
    print(json.dumps({"status":result["status"],"n_views_recovered":len(per_view),
        "n_relations":len(relations),"n_missed_instance_candidates":result["n_missed_instance_candidates"],
        "n_failures":len(failures),"freeze_sha256":_sha256(freeze_path)},ensure_ascii=False,indent=2))
    return result


def main()->int:
    ap=argparse.ArgumentParser(description="Recover structured Qwen outputs from logged per-view generations")
    ap.add_argument("--log",type=Path,required=True);ap.add_argument("--request",type=Path,required=True)
    ap.add_argument("--associations",type=Path,required=True);ap.add_argument("--image-list",type=Path,required=True)
    ap.add_argument("--blind-root",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    recover(ap.parse_args());return 0


if __name__=="__main__":raise SystemExit(main())
