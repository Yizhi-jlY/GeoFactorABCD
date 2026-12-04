"""Local Qwen-VL scene-relation reviewer for frozen V2.5 candidates.

Qwen emits only qualitative relations and visibility evidence. It may not emit
metric dimensions or 3D coordinates; numeric updates belong to the geometry
optimizer. Raw photos remain local to the user's server.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT = Path.home() / "Desktop/GeoFactorABCD"
MODEL = Path.home() / "local/geofactor/models/Qwen3-VL-4B-Instruct-ebb281ec70b05090aa6165b016eac8ec08e71b17"
sys.path.insert(0, str(PROJECT))
from geofactor.providers.qwen import QwenVL  # noqa: E402

RELATIONS = {"occluded_by", "supported_by", "rests_on", "touching", "adjacent_to",
             "parallel_to", "perpendicular_to", "in_front_of", "behind",
             "above", "below", "inside", "contains"}
OBJECT_CATEGORIES = {"bed", "mattress", "bedside_table", "wardrobe", "desk", "table",
    "dining_chair", "chair", "sofa", "stool", "cabinet", "bookcase", "whiteboard",
    "window", "door", "tv", "monitor", "printer", "humidifier", "plant", "lamp",
    "fan", "refrigerator", "kitchen_cabinet", "countertop", "sink", "stove", "oven",
    "microwave", "washing_machine", "toilet", "bathtub", "shower", "vanity", "mirror", "other"}
PROMPT = """Review the annotated photograph of one room view. IDs label the boxes already
detected by the V2.5 system. Report only relations that are directly supported by
this image. The same room's physical objects have stable IDs across views.

Return JSON only:
{"relations":[{"subject_object_id":"ID","relation":"one allowed relation",
"object_id":"another ID or room_floor","confidence":0.0,
"rationale":"short visual cue"}],
"object_visibility":[{"physical_object_id":"ID","state":"full|partial|occluded|unknown",
"hidden_part":"top|bottom|left|right|back|none|unknown"}],
"missed_instance_candidates":[{"category":"allowed category","bbox_2d":[x0,y0,x1,y1],
"confidence":0.0,"visual_description":"visible appearance","visibility":"full|partial"}]}

Allowed relations: """ + ", ".join(sorted(RELATIONS)) + """.
Rules:
- Use only the supplied IDs; never create a new object ID.
- A front/back or occlusion claim must be visually clear in this image.
- supported_by room_floor means the object's bottom visibly reaches the floor.
- rests_on means the object's bottom visibly contacts the named object's top.
- Distinguish touching from merely close/adjacent.
- Mark an occluded part only when the image shows the occluder covering it.
- Do not guess hidden surfaces, dimensions, distances, 3D positions, or angles.
- Do not output any numeric measurement or coordinate.
- Omit uncertain relations and use visibility state unknown instead of guessing.
- Also list clearly visible, distinct objects that have no matching labeled box.
  Use original image pixel coordinates, keep the box inside the image, and never
  duplicate a labeled object. These are unassociated detection proposals only.
"""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _overlay(image_path: Path, rows: list[dict]):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(12, image.width // 90))
    except OSError:
        font = ImageFont.load_default()
    palette = [(255, 72, 72), (60, 230, 120), (80, 170, 255), (255, 205, 65),
               (215, 110, 255), (60, 230, 220)]
    for index, row in enumerate(rows):
        x0, y0, x1, y1 = [int(round(v)) for v in row["bbox_px"]]
        color = palette[index % len(palette)]
        label = f"{row['physical_object_id']} [{row.get('category','unknown')}]"
        draw.rectangle((x0, y0, x1, y1), outline=color, width=max(2, image.width // 700))
        box = draw.textbbox((x0, y0), label, font=font)
        draw.rectangle(box, fill=(0, 0, 0))
        draw.text((x0, y0), label, fill=color, font=font)
    return image


def _validate_row(row: dict, known_ids: set[str], view_id: str,
                  observation_by_object: dict[str, str]) -> dict | None:
    subject = row.get("subject_object_id")
    target = row.get("object_id")
    relation = row.get("relation")
    if subject not in known_ids or (target not in known_ids and target != "room_floor"):
        return None
    if relation not in RELATIONS or (target == subject):
        return None
    try:
        confidence = float(row.get("confidence"))
    except (TypeError, ValueError):
        return None
    if not 0.0 <= confidence <= 1.0:
        return None
    evidence = [observation_by_object[subject]]
    if target in observation_by_object:
        evidence.append(observation_by_object[target])
    return {"relation_id": f"QWEN_{view_id}_{subject}_{relation}_{target}",
            "subject_object_id": subject, "relation": relation, "object_id": target,
            "confidence": confidence, "view_id": view_id,
            "evidence_observation_ids": evidence,
            "rationale": str(row.get("rationale", ""))[:240],
            "source": "local_qwen_vl_visual_relation_review"}


def _reserve_gpu(min_free_mib: int,wait_seconds:int=0):
    """Use the shared RoomIntel lock, then recheck free VRAM before loading Qwen."""
    import fcntl
    deadline=time.time()+max(0,int(wait_seconds))
    while True:
        lock=Path("/tmp/roomintel_gpu.lock").open("a+")
        try:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close();selected=None;reason="shared GPU lock is busy"
        else:
            try:
                result=subprocess.run(["nvidia-smi","--query-gpu=index,memory.free,memory.total",
                    "--format=csv,noheader,nounits"],check=True,capture_output=True,text=True,timeout=20)
                cards=[]
                for line in result.stdout.splitlines():
                    cols=[x.strip() for x in line.split(",")]
                    if len(cols)==3:
                        row={"index":int(cols[0]),"free_mib":int(cols[1]),"total_mib":int(cols[2])}
                        if row["free_mib"]>=min_free_mib:cards.append(row)
                if cards:
                    selected=max(cards,key=lambda x:x["free_mib"])
                    os.environ["CUDA_VISIBLE_DEVICES"]=str(selected["index"])
                    return lock,selected
                selected=None;reason=f"no GPU has {min_free_mib} MiB free"
            except Exception:
                fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close();raise
            fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()
        if time.time()>=deadline:
            raise RuntimeError(f"{reason}; no model was loaded")
        print(f"Waiting for Qwen admission: {reason}; retry in 60 seconds",flush=True)
        time.sleep(min(60,max(1,deadline-time.time())))


def _review_views(model, active_views, rows_by_view, image_rows, blind_root):
    from PIL import Image
    per_view=[];failures=[]
    for i,view_id in enumerate(active_views,1):
        rows=rows_by_view[view_id];image_row=image_rows[view_id]
        image_path=blind_root/image_row["normalized_path"]
        if not image_path.is_file():
            failures.append({"view_id":view_id,"error":"blind image missing"})
            continue
        known={x["physical_object_id"] for x in rows}
        obs_by_obj={x["physical_object_id"]:x["observation_id"] for x in rows}
        prompt_context={"view_id":view_id,"objects":[{"physical_object_id":x["physical_object_id"],
            "category":x.get("category"),"bbox_px":x.get("bbox_px"),
            "existing_visibility_label":x.get("visible"),"observation_id":x["observation_id"]} for x in rows]}
        try:
            image=_overlay(image_path,rows)
            response=model.ask_json(PROMPT+"\nVIEW CONTEXT:\n"+json.dumps(prompt_context,ensure_ascii=False),images=[image])
            rels=[_validate_row(r,known,view_id,obs_by_obj) for r in response.get("relations",[])]
            rels=[r for r in rels if r is not None]
            source_group=image_row.get("source_video") or view_id
            for relation in rels:
                relation["confidence_mean"]=relation["confidence"]
                relation["source_group"]=source_group
            vis=[]
            for item in response.get("object_visibility",[]):
                oid=item.get("physical_object_id")
                if oid not in known or item.get("state") not in {"full","partial","occluded","unknown"}:continue
                vis.append({"physical_object_id":oid,"state":item["state"],
                    "hidden_part":item.get("hidden_part","unknown"),
                    "observation_id":obs_by_obj[oid],"view_id":view_id})
            with Image.open(image_path) as source_image:image_w,image_h=source_image.size
            missed=[]
            for item in response.get("missed_instance_candidates",[]):
                cat=item.get("category");box=item.get("bbox_2d")
                try:conf=float(item.get("confidence"));coords=[float(v) for v in box]
                except (TypeError,ValueError):continue
                if cat not in OBJECT_CATEGORIES or len(coords)!=4 or not 0<=conf<=1:continue
                if item.get("visibility") not in {"full","partial"}:continue
                x0,y0,x1,y1=coords
                if x1<=x0 or y1<=y0 or x0<0 or y0<0 or x1>image_w or y1>image_h:continue
                if x1-x0<5 or y1-y0<5:continue
                area=max(0.0,x1-x0)*max(0.0,y1-y0);duplicate=False
                for known_row in rows:
                    kx0,ky0,kx1,ky1=map(float,known_row["bbox_px"])
                    inter=max(0.0,min(x1,kx1)-max(x0,kx0))*max(0.0,min(y1,ky1)-max(y0,ky0))
                    karea=max(0.0,kx1-kx0)*max(0.0,ky1-ky0);union=area+karea-inter
                    if union>0 and inter/union>=0.5:duplicate=True;break
                if duplicate:continue
                missed.append({"category":cat,"bbox_px":[round(v,2) for v in coords],
                    "confidence":conf,"visual_description":str(item.get("visual_description",""))[:240],
                    "visibility":item.get("visibility"),"view_id":view_id,
                    "status":"unassociated_detection_proposal_review_only"})
            per_view.append({"view_id":view_id,"source_group":source_group,
                "source_kind":image_row.get("source_kind"),"relations":rels,"object_visibility":vis,
                "missed_instance_candidates":missed,"input_sha256":_sha256(image_path),"status":"done"})
        except Exception as exc:
            failures.append({"view_id":view_id,"error":f"{type(exc).__name__}: {str(exc)[:300]}"})
            per_view.append({"view_id":view_id,"source_group":image_row.get("source_video") or view_id,
                "relations":[],"object_visibility":[],"missed_instance_candidates":[],"status":"failed"})
        print(f"[{i}/{len(active_views)}] {view_id}: {len(per_view[-1].get('relations',[]))} relations",flush=True)
    return per_view,failures


def run(args: argparse.Namespace) -> dict:
    freeze_path=args.out.with_suffix(args.out.suffix+".freeze.json")
    freeze_sha_path=args.out.with_suffix(args.out.suffix+".freeze.sha256")
    if any(p.exists() for p in (args.out,freeze_path,freeze_sha_path,args.log)):
        raise FileExistsError(f"refusing to overwrite Qwen output bundle at {args.out}")
    args.log.parent.mkdir(parents=True,exist_ok=True)
    for path in args.blind_root.rglob("*"):
        if "sealed" in path.name.lower() or "ground_truth" in path.name.lower():
            raise RuntimeError("sealed-GT marker found in blind input root")
    rows_by_view: dict[str, list[dict]] = defaultdict(list)
    observation_associations = json.loads(args.associations.read_text(encoding="utf-8")).get("observation_associations", [])
    for row in observation_associations:
        if row.get("view_id") and row.get("physical_object_id") and row.get("bbox_px"):
            rows_by_view[row["view_id"]].append(row)
    image_rows = {r["observation_id"]: r for r in csv.DictReader(
        args.image_list.open(encoding="utf-8-sig", newline=""))}
    active_views = [v for v in sorted(rows_by_view) if v in image_rows]
    if args.limit:
        active_views = active_views[:args.limit]
    if not active_views:
        raise RuntimeError("no V2.5 object observations have corresponding input images")
    revision_file=args.model/"VERIFIED_REVISION"
    verified_revision=(args.revision or revision_file.read_text(encoding="utf-8").strip()
                       if revision_file.is_file() else args.revision)

    gpu_lock,gpu_card=_reserve_gpu(args.min_free_mib,args.wait_for_gpu_seconds)
    try:
        import torch
        if not torch.cuda.is_available():raise RuntimeError("reserved GPU is not visible to CUDA")
        free_mib,total_mib=torch.cuda.mem_get_info()
        if free_mib<args.min_free_mib*1024*1024:
            raise RuntimeError(f"GPU free memory changed below admission threshold ({free_mib//1048576} MiB)")
        model=QwenVL(str(args.model),revision=args.revision,local_files_only=True,
                     max_new_tokens=900,max_pixels=768*28*28,log_path=args.log)
        per_view,failures=_review_views(model,active_views,rows_by_view,image_rows,args.blind_root)
    finally:
        import fcntl
        fcntl.flock(gpu_lock.fileno(),fcntl.LOCK_UN)
        gpu_lock.close()

    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for view in per_view:
        for relation in view.get("relations", []):
            grouped[(relation["subject_object_id"], relation["relation"], relation["object_id"])].append(relation)
    aggregated = []
    for (subject, relation, target), evidence in sorted(grouped.items()):
        view_ids = sorted({x["view_id"] for x in evidence})
        source_groups = sorted({x["source_group"] for x in evidence})
        aggregated.append({"relation_id": f"QWEN_AGG_{len(aggregated)+1:04d}",
            "subject_object_id": subject, "relation": relation, "object_id": target,
            "confidence": sum(x["confidence"] for x in evidence) / len(evidence),
            "confidence_mean": sum(x["confidence"] for x in evidence) / len(evidence),
            "supporting_view_count": len(view_ids), "supporting_source_group_count": len(source_groups),
            "supporting_views": view_ids, "supporting_source_groups": source_groups,
            "evidence_observation_ids": sorted({o for x in evidence for o in x["evidence_observation_ids"]}),
            "status": "multi_view_candidate" if len(view_ids) >= 2 else "single_view_candidate",
            "source": "aggregated local Qwen-VL per-view relations"})
    request=json.loads(args.request.read_text(encoding="utf-8"))
    result = {"schema_version": "1.0", "status": "QWEN_RELATION_REVIEW_COMPLETE",
        "model_id": str(args.model), "model_revision": verified_revision,
        "revision_argument_used": args.revision,
        "base_prediction_freeze_sha256": request.get("base_prediction_freeze_sha256"),
        "source_associations_sha256": _sha256(args.associations),
        "source_image_list_sha256": _sha256(args.image_list),
        "gpu_admission": {"free_mib_at_start": free_mib // 1048576,
                           "total_mib": total_mib // 1048576, "required_free_mib": args.min_free_mib,
                           "physical_gpu_index":gpu_card["index"],"shared_gpu_lock":"/tmp/roomintel_gpu.lock"},
        "per_view": per_view, "relations": aggregated,
        "missed_instance_candidates":[m for v in per_view for m in v.get("missed_instance_candidates",[])],
        "failures": failures,
        "n_views": len(active_views), "n_relations": len(aggregated),
        "ground_truth_used": False, "metric_dimensions_requested": False,
        "position_or_angle_values_requested": False}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest={"freeze_schema":"GeoFactor OfficeBlind V2.5 Qwen scene relation output v1",
        "base_prediction_freeze_sha256":request.get("base_prediction_freeze_sha256"),
        "model_id":str(args.model),"model_revision":verified_revision,
        "source_input_sha256":{"request":_sha256(args.request),"associations":_sha256(args.associations),
                                "image_list":_sha256(args.image_list),
                                "qwen_log":_sha256(args.log) if args.log.is_file() else None},
        "source_code_sha256":_sha256(Path(__file__).resolve()),
        "gpu_admission":result["gpu_admission"],"ground_truth_used":False,
        "files":[{"path":args.out.name,"sha256":_sha256(args.out),"bytes":args.out.stat().st_size}]}
    freeze_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze_sha_path.write_text(f"{_sha256(freeze_path)}  {freeze_path.name}\n",encoding="ascii")
    result["freeze_manifest"]=str(freeze_path)
    result["freeze_sha256"]=_sha256(freeze_path)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Local Qwen-VL visual review of scene object relations")
    ap.add_argument("--request", type=Path, required=True)
    ap.add_argument("--associations", type=Path, required=True)
    ap.add_argument("--image-list", type=Path, required=True)
    ap.add_argument("--blind-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--min-free-mib", type=int, default=24576)
    ap.add_argument("--wait-for-gpu-seconds", type=int, default=0,
                    help="wait under the shared non-preemptive GPU policy until the required VRAM is free")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    result = run(args)
    print(json.dumps({"status": result["status"], "n_views": result["n_views"],
                      "n_relations": result["n_relations"], "n_failures": len(result["failures"]),
                      "output": str(args.out),"freeze_sha256":result["freeze_sha256"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
