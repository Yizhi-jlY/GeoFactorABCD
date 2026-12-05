"""Local Qwen-VL reviewer for frozen V2.5/V3 scene candidates.

Qwen emits relations, visibility evidence, and optional scale-evidence choices.
It may not emit numeric scale, metric dimensions, or 3D coordinates; numeric
updates belong to deterministic geometry/statistics solvers. Raw photos remain
local to the user's server.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from contextlib import nullcontext
from collections import defaultdict
from pathlib import Path

PROJECT = Path.home() / "Desktop/GeoFactorABCD"
MODEL = Path.home() / "local/geofactor/models/Qwen3-VL-4B-Instruct-ebb281ec70b05090aa6165b016eac8ec08e71b17"
sys.path.insert(0, str(PROJECT))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from geofactor.providers.qwen import QwenVL  # noqa: E402
from v3_rl.floorplan_evidence import normalize_room_anchor_candidates  # noqa: E402
from v3_rl.qwen_size_prior import (FURNITURE_SIZE_PRIOR_CATEGORIES,
    validate_and_convert_qwen_priors)  # noqa: E402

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
CLASSIFY_PROMPT="""Inspect this room photograph with the V2.5 object boxes and IDs.
For every listed ID, return exactly one object_classifications row and one
object_visibility row. Identify the visually supported furniture category and
most specific subtype; if uncertain, keep the provided detected category and
lower confidence. Visibility must be full, partial, occluded, or unknown.
Do not infer dimensions or scale. Use only IDs from context. Return JSON only:
{"object_classifications":[{"physical_object_id":"ID","category":"allowed category",
"subtype":"short visual subtype","confidence":0.0,"rationale":"visible cue"}],
"object_visibility":[{"physical_object_id":"ID","state":"full|partial|occluded|unknown",
"hidden_part":"top|bottom|left|right|back|none|unknown"}]}
Allowed categories: """+", ".join(sorted(OBJECT_CATEGORIES))+""".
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


def _visibility_items(raw: object) -> list[dict]:
    if isinstance(raw,dict):
        items=[]
        for oid,value in raw.items():
            if isinstance(value,dict):items.append({"physical_object_id":oid,**value})
            else:items.append({"physical_object_id":oid,"state":value})
        raw=items
    if not isinstance(raw,list):return []
    aliases={"visible":"full","unoccluded":"full","partially_visible":"partial",
             "partially_occluded":"partial","hidden":"occluded"}
    result=[]
    for item in raw:
        if not isinstance(item,dict):continue
        row=dict(item);row["state"]=aliases.get(str(row.get("state","unknown")).lower(),
            str(row.get("state","unknown")).lower());result.append(row)
    return result


def _ask_base_json(model,prompt:str,images=None)->dict:
    """Use the base checkpoint for tasks the relation/selection LoRA did not train."""
    wrapped=getattr(model,"model",None)
    disable=getattr(wrapped,"disable_adapter",None)
    context=disable() if callable(disable) else nullcontext()
    with context:
        return model.ask_json(prompt,images=images) if images is not None else model.ask_json(prompt)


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
    """Lock one GPU with enough free VRAM; GPU utilization does not gate admission."""
    import fcntl
    deadline=time.time()+max(0,int(wait_seconds))
    while True:
        result=subprocess.run(["nvidia-smi","--query-gpu=index,memory.free,memory.total",
            "--format=csv,noheader,nounits"],check=True,capture_output=True,text=True,timeout=20)
        cards=[]
        for line in result.stdout.splitlines():
            cols=[x.strip() for x in line.split(",")]
            if len(cols)==3:
                row={"index":int(cols[0]),"free_mib":int(cols[1]),"total_mib":int(cols[2])}
                if row["free_mib"]>=min_free_mib:cards.append(row)
        selected=None;busy=[]
        for row in sorted(cards,key=lambda x:x["free_mib"],reverse=True):
            lock=Path(f"/tmp/geofactor_v3_gpu_{row['index']}.lock").open("a+")
            try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close();busy.append(row["index"]);continue
            try:
                verify=subprocess.run(["nvidia-smi","--query-gpu=index,memory.free,memory.total",
                    "--format=csv,noheader,nounits"],check=True,capture_output=True,text=True,timeout=20)
                current={int(x.strip().split(",")[0]):[int(v.strip()) for v in x.strip().split(",")[1:]]
                    for x in verify.stdout.splitlines() if len(x.strip().split(","))==3}
                free,total=current.get(row["index"],[0,row["total_mib"]])
                if free>=min_free_mib:
                    row.update({"free_mib":free,"total_mib":total})
                    os.environ["CUDA_VISIBLE_DEVICES"]=str(row["index"])
                    selected=(lock,row);break
            except Exception:
                fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close();raise
            fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()
        if selected is not None:return selected
        reason=(f"no unlocked GPU has {min_free_mib} MiB free; qualifying cards are locked: {busy}"
            if cards else f"no GPU has {min_free_mib} MiB free")
        if time.time()>=deadline:
            raise RuntimeError(f"{reason}; no model was loaded")
        print(f"Waiting for a Qwen GPU with enough free VRAM (utilization is ignored): {reason}; retry in 30 seconds",flush=True)
        time.sleep(min(30,max(1,deadline-time.time())))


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
            if not isinstance(response,dict):response={}
            raw_relations=response.get("relations",[])
            if isinstance(raw_relations,dict):raw_relations=list(raw_relations.values())
            if not isinstance(raw_relations,list):raw_relations=[]
            rels=[_validate_row(r,known,view_id,obs_by_obj) for r in raw_relations if isinstance(r,dict)]
            rels=[r for r in rels if r is not None]
            class_response={}
            try:
                class_response=_ask_base_json(model,CLASSIFY_PROMPT+"\nVIEW CONTEXT:\n"+
                    json.dumps(prompt_context,ensure_ascii=False),images=[image])
            except Exception as exc:
                failures.append({"view_id":view_id,"stage":"object_classification",
                    "error":f"{type(exc).__name__}: {str(exc)[:240]}"})
            if not isinstance(class_response,dict):class_response={}
            classifications=[]
            raw_classifications=class_response.get("object_classifications",[])
            if isinstance(raw_classifications,dict):
                raw_classifications=[{"physical_object_id":oid,**value} if isinstance(value,dict)
                    else {"physical_object_id":oid,"category":value} for oid,value in raw_classifications.items()]
            if not isinstance(raw_classifications,list):raw_classifications=[]
            for item in raw_classifications:
                if not isinstance(item,dict):continue
                oid=item.get("physical_object_id");category=item.get("category");subtype=item.get("subtype")
                try:confidence=float(item.get("confidence"))
                except (TypeError,ValueError):continue
                if oid not in known or category not in OBJECT_CATEGORIES or not 0<=confidence<=1:continue
                classifications.append({"physical_object_id":oid,"category":category,
                    "subtype":str(subtype or category)[:100],"confidence":confidence,
                    "rationale":str(item.get("rationale",""))[:240],
                    "view_id":view_id,"observation_id":obs_by_obj[oid]})
            missing_class_ids=known-{x["physical_object_id"] for x in classifications}
            if missing_class_ids:
                retry_context={"view_id":view_id,"objects":[x for x in prompt_context["objects"]
                    if x["physical_object_id"] in missing_class_ids]}
                retry_prompt=("Classify each listed object from this photo. Return exactly one JSON row per ID in "
                    "object_classifications with physical_object_id, category, subtype and confidence. Use the "
                    "provided detected category with lower confidence if uncertain. Do not output dimensions, scale "
                    "or coordinates. Allowed categories: "+", ".join(sorted(OBJECT_CATEGORIES))+
                    ".\n"+json.dumps(retry_context,ensure_ascii=False))
                try:
                    retry_response=_ask_base_json(model,retry_prompt,images=[image])
                    retry_rows=retry_response.get("object_classifications",[]) if isinstance(retry_response,dict) else []
                    if isinstance(retry_rows,dict):
                        retry_rows=[{"physical_object_id":oid,**value} if isinstance(value,dict)
                            else {"physical_object_id":oid,"category":value} for oid,value in retry_rows.items()]
                    if not isinstance(retry_rows,list):retry_rows=[]
                    already={x["physical_object_id"] for x in classifications}
                    for item in retry_rows:
                        if not isinstance(item,dict):continue
                        oid=item.get("physical_object_id");category=item.get("category");subtype=item.get("subtype")
                        try:confidence=float(item.get("confidence"))
                        except (TypeError,ValueError):continue
                        if oid not in missing_class_ids or oid in already or category not in OBJECT_CATEGORIES or not 0<=confidence<=1:continue
                        classifications.append({"physical_object_id":oid,"category":category,
                            "subtype":str(subtype or category)[:100],"confidence":confidence,
                            "rationale":str(item.get("rationale",""))[:240],
                            "view_id":view_id,"observation_id":obs_by_obj[oid]})
                except Exception as exc:
                    failures.append({"view_id":view_id,"stage":"object_classification_retry",
                        "missing_ids":sorted(missing_class_ids),
                        "error":f"{type(exc).__name__}: {str(exc)[:240]}"})
            if len(classifications)<len(known):
                failures.append({"view_id":view_id,"stage":"object_classification_coverage",
                    "missing_ids":sorted(known-{x["physical_object_id"] for x in classifications})})
            source_group=image_row.get("source_video") or view_id
            for relation in rels:
                relation["confidence_mean"]=relation["confidence"]
                relation["source_group"]=source_group
            vis=[]
            vis_by_object={}
            combined_visibility=(_visibility_items(response.get("object_visibility",[]))+
                _visibility_items(class_response.get("object_visibility",[])))
            for item in combined_visibility:
                oid=item.get("physical_object_id")
                if oid not in known or item.get("state") not in {"full","partial","occluded","unknown"}:continue
                candidate={"physical_object_id":oid,"state":item["state"],
                    "hidden_part":item.get("hidden_part","unknown"),
                    "observation_id":obs_by_obj[oid],"view_id":view_id}
                old=vis_by_object.get(oid)
                priority={"full":3,"partial":2,"occluded":1,"unknown":0}
                if old is None or priority[candidate["state"]]>priority[old["state"]]:
                    vis_by_object[oid]=candidate
            vis=list(vis_by_object.values())
            with Image.open(image_path) as source_image:image_w,image_h=source_image.size
            missed=[]
            missed_rows=response.get("missed_instance_candidates",[])
            if isinstance(missed_rows,dict):missed_rows=list(missed_rows.values())
            if not isinstance(missed_rows,list):missed_rows=[]
            for item in missed_rows:
                if not isinstance(item,dict):continue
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
                "source_kind":image_row.get("source_kind"),"relations":rels,"object_classifications":classifications,
                "object_visibility":vis,
                "missed_instance_candidates":missed,"input_sha256":_sha256(image_path),"status":"done"})
        except Exception as exc:
            failures.append({"view_id":view_id,"error":f"{type(exc).__name__}: {str(exc)[:300]}"})
            per_view.append({"view_id":view_id,"source_group":image_row.get("source_video") or view_id,
                "relations":[],"object_classifications":[],"object_visibility":[],
                "missed_instance_candidates":[],"status":"failed"})
        print(f"[{i}/{len(active_views)}] {view_id}: {len(per_view[-1].get('relations',[]))} relations",flush=True)
    return per_view,failures


def _review_metric_scale(model, request: dict, visibility_by_object: dict[str,str] | None=None,
                         classification_by_object: dict[str,dict] | None=None) -> dict:
    """Read plan evidence and choose furniture supports; never emit the VGGT scale."""
    blocked_keys={"sealed_ground_truth_loaded","sealed_evaluator_loaded",
        "office_furniture_measurements_loaded","office_furniture_measurements_used",
        "furniture_tape_measurements_loaded","furniture_measurement_photos_loaded"}
    if any(request.get(key) is True for key in blocked_keys):
        raise ValueError("metric scale evidence request declares forbidden office/sealed measurements")
    source_text=json.dumps(request,ensure_ascii=False).lower()
    if any(token in source_text for token in ("sealed_ground_truth/","sealed_evaluator/","软尺测量表","家具真实测量")):
        raise ValueError("forbidden sealed furniture-measurement marker found in scale evidence request")

    plan_path=None;plan_image=None;plan_sha=None
    raw_plan_path=request.get("floorplan_image_path")
    if raw_plan_path:
        plan_path=Path(str(raw_plan_path)).expanduser().resolve()
        if any(part.lower() in {"sealed","ground_truth","evaluator"} for part in plan_path.parts):
            raise ValueError("floorplan image path contains a sealed-evaluator marker")
        if not plan_path.is_file():raise FileNotFoundError(f"floorplan image missing: {plan_path}")
        from PIL import Image
        with Image.open(plan_path) as source:plan_image=source.convert("RGB")
        plan_sha=_sha256(plan_path)

    input_anchors=request.get("room_anchor_candidates",[])
    if not isinstance(input_anchors,list):input_anchors=[]
    anchor_response={}
    extracted=[]
    if plan_image is not None or input_anchors:
        context={"pre_extracted_dimension_candidates":input_anchors,
            "room_geometry_axes":request.get("room_geometry_axes",{}),
            "relative_room_extents_vggt_units":request.get("relative_room_extents_vggt_units",{}),
            "coordinate_frame":request.get("coordinate_frame"),
            "instructions":["read only explicit linear room dimensions printed on the plan",
                "do not infer dimensions from room area, furniture or image appearance",
                "dimension values must include an explicit unit or match a supplied candidate",
                "map a dimension line to long_axis or short_axis only when line evidence supports it",
                "do not calculate metres-per-VGGT-unit or furniture dimensions"]}
        prompt=("Inspect the ENTIRE supplied floor plan image and report ALL explicit linear room dimension labels "
            "you can read, not only the first one. A horizontal dimension line usually maps to long_axis and a "
            "perpendicular line to short_axis, but use the drawing evidence. For supplied candidate IDs, preserve "
            "their exact values and return supported ID-to-axis mappings. For dimensions read from the image, "
            "include one array item per label with anchor_id, label_text, numeric value, unit, room_axis, confidence, "
            "and dimension_line_evidence. If two labels are visible, return both. Exact JSON schema example: "
            "{\"room_anchor_candidates\":[{\"anchor_id\":\"A\",\"label_text\":\"4.80 m\",\"value\":4.8,"
            "\"unit\":\"m\",\"room_axis\":\"long_axis\",\"confidence\":0.98,"
            "\"dimension_line_evidence\":\"line along long walls\"}],\"axis_mapping\":{},\"rationale\":\"...\"}. "
            "Do not infer from area. Do not calculate or output any VGGT scale or furniture dimensions.\n"+
            json.dumps(context,ensure_ascii=False))
        # Anchor/axis association is one of the GRPO tasks, so a promoted
        # task-specific adapter is active here. General size-range elicitation
        # and visual subtype classification remain on the base checkpoint.
        anchor_response=(model.ask_json(prompt,images=[plan_image]) if plan_image is not None
                         else model.ask_json(prompt))
        if not isinstance(anchor_response,dict):anchor_response={}
        returned=anchor_response.get("room_anchor_candidates",anchor_response.get("anchors",[]))
        if not isinstance(returned,list):
            returned=[returned] if isinstance(returned,dict) else []
        if not returned and anchor_response.get("anchor_id"):
            returned=[anchor_response]
        if input_anchors:
            input_by_id={str(x.get("anchor_id")):x for x in input_anchors if isinstance(x,dict) and x.get("anchor_id")}
            selected_ids={str(x) for x in anchor_response.get("supporting_anchor_ids",[]) if str(x) in input_by_id}
            map_obj=anchor_response.get("axis_mapping",{})
            if isinstance(map_obj,dict):
                selected_ids.update(str(k) for k,v in map_obj.items() if str(k) in input_by_id and v in {"long_axis","short_axis"})
            if not plan_image:
                returned=[{**input_by_id[x],"room_axis":map_obj.get(x,input_by_id[x].get("room_axis",input_by_id[x].get("axis")))}
                          for x in sorted(selected_ids)]
            else:
                returned.extend(input_by_id[x] for x in sorted(selected_ids)
                                if not any(str(y.get("anchor_id"))==x for y in returned if isinstance(y,dict)))
        extracted=normalize_room_anchor_candidates(returned,anchor_response.get("axis_mapping"),
            float(request.get("minimum_anchor_confidence",0.75)),
            "qwen_floorplan_vision" if plan_image else "pre_extracted_anchor")
        if not extracted and input_anchors and not plan_image:
            # Explicit user-provided candidates do not need a Qwen OCR confidence score.
            extracted=normalize_room_anchor_candidates(input_anchors,
                {str(x.get("anchor_id")):x.get("room_axis",x.get("axis")) for x in input_anchors if isinstance(x,dict)},
                0.0,"user_config")

    object_rows=request.get("objects",[])
    if not isinstance(object_rows,list):object_rows=[]
    visibility_by_object=visibility_by_object or {}
    classification_by_object=classification_by_object or {}
    for row in object_rows:
        if isinstance(row,dict):
            oid=str(row.get("physical_object_id",""))
            if oid in visibility_by_object:
                row["visibility_state"]=visibility_by_object[oid]
            else:
                existing=str(row.get("visibility_state",row.get("visible","unknown"))).lower()
                row["visibility_state"]={"visible":"full","unoccluded":"full",
                    "partially_visible":"partial","partially_occluded":"partial",
                    "hidden":"occluded"}.get(existing,existing)
            classification=classification_by_object.get(oid)
            if classification:
                row["category"]=classification.get("category",row.get("category","other"))
                row["qwen_subtype"]=classification.get("subtype",row.get("category","other"))
                row["qwen_classification_confidence"]=classification.get("confidence")
    id_to_obj={str(x.get("physical_object_id")):x for x in object_rows
               if isinstance(x,dict) and x.get("physical_object_id")}
    public_prior_categories=request.get("public_prior_categories",{})
    if not isinstance(public_prior_categories,dict):public_prior_categories={}
    support_ids=[];category_by_object={};prior_rationale="";qwen_prior_doc={};qwen_prior_failures=[]
    if id_to_obj:
        size_groups={}
        for oid,row in sorted(id_to_obj.items()):
            cls=classification_by_object.get(oid,{})
            category=str(cls.get("category",row.get("category","other")))
            if category not in FURNITURE_SIZE_PRIOR_CATEGORIES:continue
            subtype=str(cls.get("subtype",row.get("qwen_subtype",category)))
            key=re.sub(r"[^a-z0-9]+","_",subtype.strip().lower()).strip("_") or "other"
            size_groups.setdefault(key,{"prior_key":key,"category":category,"subtype":subtype,
                "object_ids":[]})["object_ids"].append(oid)
        forbidden={"scale_m_per_vggt_unit","estimated_m_per_vggt_unit","estimated_dimensions_m",
                   "metric_dimensions","room_scale_m_per_unit"}
        minimum_prior_confidence=float(request.get("minimum_prior_confidence",0.35))
        qwen_priors={};object_prior_keys={}
        # Short, bounded requests prevent the all-category response from being
        # truncated at the model token limit and dropping every prior.
        original_max_tokens=getattr(model,"max_new_tokens",None)
        if original_max_tokens is not None:model.max_new_tokens=min(int(original_max_tokens),650)
        try:
            for key,group in sorted(size_groups.items()):
                size_context={"prior_key":key,"category":group["category"],
                    "visually_supported_subtype":group["subtype"],
                    "rules":["Use general learned knowledge only; never use VGGT extents.",
                        "Give typical and wider plausible L/W/H ranges in metres, not one object's measurement.",
                        "L is the longer horizontal side, W the shorter horizontal side, and H is vertical.",
                        "Typical ranges must be contained within plausible ranges.",
                        "These are approximate Qwen knowledge priors, not empirical statistics or measurements.",
                        "If too uncertain, return an empty furniture_size_priors array."]}
                size_prompt=("For this single furniture subtype, estimate ordinary real-world size ranges from general "
                    "learned knowledge. Return JSON only: {\"furniture_size_priors\":[{\"prior_key\":\"provided key\","
                    "\"category\":\"provided category\",\"subtype\":\"short subtype\",\"confidence\":0.0,"
                    "\"typical_range_m\":{\"L\":[0.0,0.0],\"W\":[0.0,0.0],\"H\":[0.0,0.0]},"
                    "\"plausible_range_m\":{\"L\":[0.0,0.0],\"W\":[0.0,0.0],\"H\":[0.0,0.0]},"
                    "\"rationale\":\"brief basis\"}]}. Do not output scale, VGGT-unit conversion, "
                    "object-specific dimensions, or coordinates.\n"+json.dumps(size_context,ensure_ascii=False))
                try:
                    size_response=_ask_base_json(model,size_prompt)
                    if not isinstance(size_response,dict):size_response={}
                    if forbidden.intersection(size_response):
                        raise ValueError("Qwen prior response included a forbidden scale or object-size field")
                    raw_rows=size_response.get("furniture_size_priors",[])
                    if isinstance(raw_rows,dict):raw_rows=list(raw_rows.values())
                    if not isinstance(raw_rows,list):raw_rows=[]
                    normalized_rows=[]
                    for raw_prior in raw_rows:
                        if not isinstance(raw_prior,dict):continue
                        row_prior=dict(raw_prior)
                        row_prior["prior_key"]=key
                        row_prior["category"]=group["category"]
                        row_prior["subtype"]=group["subtype"]
                        normalized_rows.append(row_prior)
                    converted=validate_and_convert_qwen_priors(
                        {"furniture_size_priors":normalized_rows},minimum_confidence=minimum_prior_confidence)
                    accepted=converted["qwen_furniture_size_priors"]
                    if key not in accepted:
                        qwen_prior_failures.append({"prior_key":key,"subtype":group["subtype"],
                            "status":"no_valid_prior","rejections":converted["rejected_prior_rows"]})
                        continue
                    qwen_priors[key]=accepted[key]
                    for oid in group["object_ids"]:object_prior_keys[oid]=key
                except Exception as exc:
                    qwen_prior_failures.append({"prior_key":key,"subtype":group["subtype"],
                        "status":"generation_or_validation_failed",
                        "error":f"{type(exc).__name__}: {str(exc)[:240]}"})
        finally:
            if original_max_tokens is not None:model.max_new_tokens=original_max_tokens
        qwen_prior_doc={"qwen_furniture_size_priors":qwen_priors,
            "object_subtype_by_id":object_prior_keys,"rejected_prior_rows":qwen_prior_failures}
        if not qwen_priors:
            # An explicitly supplied public-train prior library remains an optional fallback.
            object_prior_keys={}
        def resolve_prior_key(oid,row):
            key=object_prior_keys.get(oid)
            if key in qwen_priors:return key,qwen_priors[key]
            category=str(row.get("category","other"))
            if category not in FURNITURE_SIZE_PRIOR_CATEGORIES:return category,None
            direct=row.get("prior_distribution") or public_prior_categories.get(category)
            if isinstance(direct,dict):return category,direct
            return category,None
        selection_objects=[]
        prior_by_id={}
        for oid,row in sorted(id_to_obj.items()):
            key,prior=resolve_prior_key(oid,row)
            prior_by_id[oid]=(key,prior)
            selection_objects.append({"physical_object_id":oid,"category":row.get("category"),
                "qwen_subtype":row.get("qwen_subtype"),"qwen_prior_key":key,
                "visibility_state":row.get("visibility_state","unknown"),
                "relative_dimensions_vggt_units":row.get("relative_dimensions_vggt_units"),
                "qwen_size_prior":prior})
        selection_context={"room_anchor_available":bool(extracted),"objects":selection_objects,
            "rules":["Each physical_object_id contributes once.","Prefer full visibility.",
                "Partial objects are lower weight and usable only when enough axes remain observable.",
                "Never select occluded or unknown objects.",
                "If at least one listed object is full-visible, has a valid Qwen prior, and has positive L/W/H extents, include at least one such ID; a single clear full object may support a low-confidence approximate scale.",
                "Do not abstain only because other candidates are partial; choose relative_only when no full-visible candidate meets the evidence conditions.",
                "Use a Qwen-emitted typical/plausible size prior for each selected subtype.",
                "Do not use VGGT relative extents to choose the prior range.",
                "Horizontal L/W may swap; H stays vertical.",
                "One distinct object can support a low-confidence approximate scale if its prior and geometry are clear; propagate uncertainty.",
                "Choose relative_only when subtype/range is unclear or the visible extents are insufficient.",
                "Do not output a new range here, a numeric scale, or a single furniture measurement."]}
        selection_prompt=("Select which unique physical object IDs provide useful evidence for estimating an "
            "approximate shared metre-per-VGGT-unit scale from the provided Qwen size-range priors. Return JSON "
            "only: {\"scale_source\":\"furniture_prior\" or \"relative_only\","
            "\"supporting_object_ids\":[...],\"category_by_object\":{\"ID\":\"prior_key\"},\"rationale\":\"...\"}.\n"+
            json.dumps(selection_context,ensure_ascii=False))
        try:
            furniture_response=model.ask_json(selection_prompt)
        except Exception as exc:
            qwen_prior_failures.append({"stage":"support_selection",
                "status":"generation_failed","error":f"{type(exc).__name__}: {str(exc)[:240]}"})
            furniture_response={}
        if not isinstance(furniture_response,dict):furniture_response={}
        if forbidden.intersection(furniture_response):
            qwen_prior_failures.append({"stage":"support_selection",
                "status":"rejected_forbidden_numeric_output"})
            furniture_response={}
        raw_ids=furniture_response.get("supporting_object_ids",[])
        if not isinstance(raw_ids,list):raw_ids=[]
        proposed_categories=furniture_response.get("category_by_object",{})
        if not isinstance(proposed_categories,dict):proposed_categories={}
        selected=[]
        for oid in dict.fromkeys(str(x) for x in raw_ids if str(x) in id_to_obj):
            row=id_to_obj[oid]
            if str(row.get("category","other")) not in FURNITURE_SIZE_PRIOR_CATEGORIES:continue
            proposed_key=str(proposed_categories.get(oid,prior_by_id[oid][0]))
            prior=qwen_priors.get(proposed_key) or prior_by_id[oid][1]
            empirical=public_prior_categories.get(proposed_key) or row.get("prior_distribution")
            prior_ok=(isinstance(prior,dict) and float(prior.get("qwen_confidence",0.0))>=.35)
            if not prior_ok and isinstance(empirical,dict):
                try:prior_ok=int(empirical.get("sample_count",empirical.get("sample_count_physical_objects",0)))>=2
                except (TypeError,ValueError):prior_ok=False
            if row.get("visibility_state") in {"full","partial"} and prior_ok:
                selected.append(oid);category_by_object[oid]=proposed_key
        if furniture_response.get("scale_source")=="furniture_prior":support_ids=selected
        category_by_object={k:v for k,v in category_by_object.items() if k in support_ids}
        prior_rationale=str(furniture_response.get("rationale",""))[:500]
    if anchor_response:
        forbidden={"scale_m_per_vggt_unit","estimated_m_per_vggt_unit","estimated_dimensions_m",
                   "metric_dimensions","room_scale_m_per_unit"}
        if forbidden.intersection(anchor_response):
            raise ValueError("Qwen floorplan response attempted a forbidden numeric geometry field")

    if extracted and support_ids:scale_source="room_anchor_and_furniture_prior"
    elif extracted:scale_source="room_anchor"
    elif support_ids:scale_source="furniture_prior"
    else:scale_source="relative_only"
    provenance=request.get("data_provenance",{})
    input_hashes=request.get("input_sha256",{})
    return {"schema_version":"1.0","scale_source":scale_source,
        "room_anchor_candidates":extracted,"supporting_anchor_ids":[x["anchor_id"] for x in extracted],
        "axis_mapping":{x["anchor_id"]:x["room_axis"] for x in extracted},
        "supporting_object_ids":support_ids,"category_by_object":category_by_object,
        "object_visibility_by_id":{oid:str(row.get("visibility_state","unknown"))
            for oid,row in id_to_obj.items()},
        "qwen_furniture_size_priors":qwen_prior_doc.get("qwen_furniture_size_priors",{}),
        "object_subtype_by_id":qwen_prior_doc.get("object_subtype_by_id",{}),
        "qwen_prior_rejections":qwen_prior_doc.get("rejected_prior_rows",[]),
        "qwen_prior_generation_failures":qwen_prior_failures,
        "public_prior_categories":public_prior_categories,
        "furniture_prior_source_split":provenance.get("furniture_priors_split"),
        "furniture_prior_library_sha256":input_hashes.get("furniture_priors"),
        "rationale":{"room_anchor":str(anchor_response.get("rationale",""))[:500] if anchor_response else "",
                     "furniture_prior":prior_rationale},
        "floorplan_image_path":str(plan_path) if plan_path else None,
        "floorplan_image_sha256":plan_sha,"model_evidence_only":True,
        "ground_truth_used":False,"numeric_scale_computed_by":"deterministic room/geometry/prior solver"}


def run(args: argparse.Namespace) -> dict:
    freeze_path=args.out.with_suffix(args.out.suffix+".freeze.json")
    freeze_sha_path=args.out.with_suffix(args.out.suffix+".freeze.sha256")
    if any(p.exists() for p in (args.out,freeze_path,freeze_sha_path,args.log)):
        raise FileExistsError(f"refusing to overwrite Qwen output bundle at {args.out}")
    scale_freeze=(args.scale_evidence_out.with_suffix(args.scale_evidence_out.suffix+".freeze.json")
                  if args.scale_evidence_out else None)
    scale_sha=(args.scale_evidence_out.with_suffix(args.scale_evidence_out.suffix+".freeze.sha256")
               if args.scale_evidence_out else None)
    if args.scale_evidence_request is not None and args.scale_evidence_out is None:
        raise ValueError("--scale-evidence-request requires --scale-evidence-out")
    if args.scale_evidence_out is not None and any(x.exists() for x in
            (args.scale_evidence_out,scale_freeze,scale_sha)):
        raise FileExistsError(f"refusing to overwrite Qwen scale evidence bundle at {args.scale_evidence_out}")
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
        if args.adapter is not None:
            from peft import PeftModel
            model.model=PeftModel.from_pretrained(model.model,str(args.adapter),is_trainable=False).eval()
        per_view,failures=_review_views(model,active_views,rows_by_view,image_rows,args.blind_root)
        visibility_states={}
        for view in per_view:
            for item in view.get("object_visibility",[]):
                visibility_states.setdefault(item["physical_object_id"],[]).append(item.get("state","unknown"))
        visibility_priority={"full":3,"partial":2,"occluded":1,"unknown":0}
        qwen_visibility={oid:max(states,key=lambda x:visibility_priority.get(x,0))
                         for oid,states in visibility_states.items() if states}
        classification_votes=defaultdict(list)
        for view in per_view:
            for item in view.get("object_classifications",[]):
                classification_votes[item["physical_object_id"]].append(item)
        qwen_classification={}
        for oid,votes in classification_votes.items():
            scores=defaultdict(float);rows_by_label=defaultdict(list)
            for item in votes:
                label=(item["category"],item["subtype"])
                scores[label]+=float(item.get("confidence",0.0));rows_by_label[label].append(item)
            if not scores:continue
            label=max(scores,key=scores.get);chosen=rows_by_label[label]
            qwen_classification[oid]={"category":label[0],"subtype":label[1],
                "confidence":sum(float(x.get("confidence",0.0)) for x in chosen)/len(chosen),
                "supporting_views":sorted({x.get("view_id") for x in chosen}),
                "source":"per-view local Qwen-VL visual classification"}
        scale_evidence=(_review_metric_scale(model,json.loads(args.scale_evidence_request.read_text(encoding="utf-8")),
                                              qwen_visibility,qwen_classification)
                        if args.scale_evidence_request is not None else None)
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
        "adapter_path":str(args.adapter) if args.adapter else None,
        "revision_argument_used": args.revision,
        "base_prediction_freeze_sha256": request.get("base_prediction_freeze_sha256"),
        "source_associations_sha256": _sha256(args.associations),
        "source_image_list_sha256": _sha256(args.image_list),
        "gpu_admission": {"free_mib_at_start": free_mib // 1048576,
                           "total_mib": total_mib // 1048576, "required_free_mib": args.min_free_mib,
                           "physical_gpu_index":gpu_card["index"],"shared_gpu_lock":"/tmp/roomintel_gpu.lock"},
        "per_view": per_view, "relations": aggregated,
        "object_classifications":qwen_classification,
        "missed_instance_candidates":[m for v in per_view for m in v.get("missed_instance_candidates",[])],
        "failures": failures,
        "n_views": len(active_views), "n_relations": len(aggregated),
        "ground_truth_used": False, "metric_dimensions_requested": False,
        "scale_evidence_requested": scale_evidence is not None,
        "numeric_scale_computed_by": "deterministic geometry/statistics solver",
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
    if scale_evidence is not None:
        args.scale_evidence_out.parent.mkdir(parents=True,exist_ok=True)
        args.scale_evidence_out.write_text(json.dumps(scale_evidence,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        scale_manifest={"freeze_schema":"GeoFactor OfficeBlind V3 Qwen scale evidence v1",
            "model_id":str(args.model),"model_revision":verified_revision,
            "adapter_path":str(args.adapter) if args.adapter else None,
            "source_input_sha256":{"request":_sha256(args.scale_evidence_request),
                "base_prediction_freeze_sha256":request.get("base_prediction_freeze_sha256"),
                "floorplan_image_sha256":scale_evidence.get("floorplan_image_sha256")},
            "source_code_sha256":_sha256(Path(__file__).resolve()),"ground_truth_used":False,
            "numeric_scale_computed_by":"deterministic geometry/statistics solver",
            "files":[{"path":args.scale_evidence_out.name,"sha256":_sha256(args.scale_evidence_out),
                      "bytes":args.scale_evidence_out.stat().st_size}]}
        scale_freeze.write_text(json.dumps(scale_manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        scale_sha.write_text(f"{_sha256(scale_freeze)}  {scale_freeze.name}\n",encoding="ascii")
        result["scale_evidence_out"]=str(args.scale_evidence_out)
        result["scale_evidence_freeze_sha256"]=_sha256(scale_freeze)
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
    ap.add_argument("--adapter",type=Path,default=None,help="optional frozen V3 LoRA adapter; base model remains immutable")
    ap.add_argument("--scale-evidence-request",type=Path,default=None,
                    help="optional room-anchor or furniture-prior evidence-selection request JSON")
    ap.add_argument("--scale-evidence-out",type=Path,default=None,
                    help="new separate path for Qwen's non-numeric scale evidence selection")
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
