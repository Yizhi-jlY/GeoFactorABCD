"""Build train-only Qwen3-VL relation/visibility SFT and GRPO rows from ARKit10.

The inputs are public ARKitScenes training scenes only. 3D boxes are used to
project candidate boxes and derive training labels, so the task is explicitly
relation reasoning given candidate boxes (oracle localization), not an
end-to-end object detector benchmark.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path, PureWindowsPath

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation


RELATION_TYPES={"occluded_by","in_front_of","behind","supported_by","rests_on",
                "touching","adjacent_to","parallel_to","perpendicular_to","above","below"}


def _sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def _corners(obj:dict)->np.ndarray:
    size=np.asarray(obj["size_m"],float);center=np.asarray(obj["center_m"],float);yaw=float(obj.get("yaw_rad",0.0))
    c,s=math.cos(yaw),math.sin(yaw);rot=np.asarray([[c,-s,0],[s,c,0],[0,0,1]],float)
    unit=np.asarray([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)],float)
    return (unit*size)@rot.T+center


def _project(points:np.ndarray,view:dict)->tuple[np.ndarray,np.ndarray]:
    pose=np.asarray(view["pose"],float);K=np.asarray(view["K"],float)
    r=Rotation.from_rotvec(pose[3:6]).as_matrix()
    pc=(points-pose[:3])@r.T;z=pc[:,2]
    uv=pc[:,:2]/np.maximum(z[:,None],1e-6)
    return uv*K[:2]+K[2:],z


def _projected_objects(scene:dict,view:dict,image_size:tuple[int,int])->list[dict]:
    width,height=image_size;gt={x["id"]:x for x in scene.get("gt",[])};out=[]
    for obj in scene.get("objects",[]):
        g=gt.get(obj["id"])
        if not g:continue
        uv,z=_project(_corners(g),view)
        if not np.isfinite(uv).all() or np.any(z<=0):continue
        raw=[float(uv[:,0].min()),float(uv[:,1].min()),float(uv[:,0].max()),float(uv[:,1].max())]
        x0,y0,x1,y1=raw
        clipped=[max(0.,x0),max(0.,y0),min(float(width-1),x1),min(float(height-1),y1)]
        if clipped[2]-clipped[0]<8 or clipped[3]-clipped[1]<8:continue
        out.append({"id":obj["id"],"category":g.get("category",obj.get("category","other")),
                    "bbox_px":[round(x,2) for x in clipped],"depth_median":float(np.median(z)),
                    "raw_bbox_px":raw,"gt":g,"crop_partial":raw[0]<0 or raw[1]<0 or raw[2]>=width or raw[3]>=height})
    return out


def _bbox_intersection(a:list[float],b:list[float])->tuple[float,float]:
    ix=max(0.,min(a[2],b[2])-max(a[0],b[0]));iy=max(0.,min(a[3],b[3])-max(a[1],b[1]))
    inter=ix*iy;aa=max(0.,a[2]-a[0])*max(0.,a[3]-a[1]);bb=max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
    return inter,inter/max(min(aa,bb),1e-9)


def _yaw_gap(a:float,b:float,target:float=0.0)->float:
    x=(a-b-target+math.pi/2)%math.pi-math.pi/2
    return abs(x)


def _sat_gap(a:dict,b:dict)->tuple[float,float]:
    ea=np.asarray(a["gt"]["size_m"],float);eb=np.asarray(b["gt"]["size_m"],float)
    ya=float(a["gt"].get("yaw_rad",0));yb=float(b["gt"].get("yaw_rad",0))
    axes=[np.asarray([math.cos(ya),math.sin(ya),0]),np.asarray([-math.sin(ya),math.cos(ya),0]),
          np.asarray([math.cos(yb),math.sin(yb),0]),np.asarray([-math.sin(yb),math.cos(yb),0]),np.asarray([0,0,1.])]
    ca=np.asarray(a["gt"]["center_m"],float);cb=np.asarray(b["gt"]["center_m"],float);d=cb-ca;gaps=[]
    for ax in axes:
        ra=.5*(abs(float(ax@axes[0]))*ea[0]+abs(float(ax@axes[1]))*ea[1]+abs(ax[2])*ea[2])
        rb=.5*(abs(float(ax@axes[2]))*eb[0]+abs(float(ax@axes[3]))*eb[1]+abs(ax[2])*eb[2])
        gaps.append(abs(float(d@ax))-ra-rb)
    vertical=abs(float(ca[2]-cb[2]))-.5*(ea[2]+eb[2])
    return max(gaps),vertical


def _relations(objects:list[dict],floor_z:float|None)->list[dict]:
    rel=[]
    for a in objects:
        ga=a["gt"];ca=np.asarray(ga["center_m"],float);ea=np.asarray(ga["size_m"],float);ya=float(ga.get("yaw_rad",0))
        if floor_z is not None and abs((ca[2]-ea[2]/2)-floor_z)<=.05:
            rel.append({"subject_object_id":a["id"],"relation":"supported_by","object_id":"room_floor"})
        for b in objects:
            if a["id"]==b["id"]:continue
            gb=b["gt"];cb=np.asarray(gb["center_m"],float);eb=np.asarray(gb["size_m"],float);yb=float(gb.get("yaw_rad",0))
            gap,zgap=_sat_gap(a,b)
            box_iou,overlap_fraction=_bbox_intersection(a["bbox_px"],b["bbox_px"])
            if overlap_fraction>.10 and abs(a["depth_median"]-b["depth_median"])>.03:
                front,behind=(a,b) if a["depth_median"]<b["depth_median"] else (b,a)
                rel.append({"subject_object_id":behind["id"],"relation":"occluded_by","object_id":front["id"]})
            if _yaw_gap(ya,yb)<math.radians(12):
                rel.append({"subject_object_id":a["id"],"relation":"parallel_to","object_id":b["id"]})
            elif abs(_yaw_gap(ya,yb,math.pi/2))<math.radians(12):
                rel.append({"subject_object_id":a["id"],"relation":"perpendicular_to","object_id":b["id"]})
            bottom_a=ca[2]-ea[2]/2;top_a=ca[2]+ea[2]/2
            bottom_b=cb[2]-eb[2]/2;top_b=cb[2]+eb[2]/2
            if bottom_a>=top_b+.08:rel.append({"subject_object_id":a["id"],"relation":"above","object_id":b["id"]})
            elif bottom_b>=top_a+.08:rel.append({"subject_object_id":a["id"],"relation":"below","object_id":b["id"]})
            if abs(bottom_a-top_b)<=.04 and gap<=.02:
                rel.append({"subject_object_id":a["id"],"relation":"rests_on","object_id":b["id"]})
            elif abs(bottom_b-top_a)<=.04 and gap<=.02:
                rel.append({"subject_object_id":b["id"],"relation":"rests_on","object_id":a["id"]})
            elif -.02<=gap<=.02 and abs(zgap)<.08:
                rel.append({"subject_object_id":a["id"],"relation":"touching","object_id":b["id"]})
            elif 0<gap<=.18 and abs(zgap)<.25:
                rel.append({"subject_object_id":a["id"],"relation":"adjacent_to","object_id":b["id"]})
    # Deduplicate directed triples and remove self-relations.
    unique={(x["subject_object_id"],x["relation"],x["object_id"]):x for x in rel
            if x["subject_object_id"]!=x["object_id"]}
    return list(unique.values())


def _visibility(objects:list[dict])->list[dict]:
    result=[]
    for obj in objects:
        overlapped=False
        for other in objects:
            if other["id"]==obj["id"] or other["depth_median"]>=obj["depth_median"]:continue
            _,fraction=_bbox_intersection(obj["bbox_px"],other["bbox_px"])
            if fraction>.10:overlapped=True;break
        state="partial" if obj["crop_partial"] else "occluded" if overlapped else "full"
        result.append({"physical_object_id":obj["id"],"state":state,
                       "hidden_part":"unknown" if state!="full" else "none"})
    return result


def _prior_library(scenes:dict[str,dict],exclude_scene_id:str|None=None)->dict:
    samples=defaultdict(list)
    for sid,scene in scenes.items():
        if sid==exclude_scene_id:continue
        for obj in scene.get("gt",[]):
            size=np.asarray(obj.get("size_m",[]),float)
            if size.shape!=(3,) or np.any(size<=0):continue
            # Priors are unordered for the horizontal axes; height remains vertical.
            l,w=sorted([float(size[0]),float(size[1])])
            samples[obj.get("category","other")].append([l,w,float(size[2])])
    out={}
    for category,values in samples.items():
        arr=np.log(np.maximum(np.asarray(values,float),1e-6));n=len(values)
        sig=np.std(arr,axis=0,ddof=1) if n>1 else np.asarray([.7,.7,.7])
        out[category]={"sample_count":n,"L_log_mu":float(arr[:,0].mean()),"W_log_mu":float(arr[:,1].mean()),
            "H_log_mu":float(arr[:,2].mean()),"L_log_sigma":float(max(sig[0],.05)),
            "W_log_sigma":float(max(sig[1],.05)),"H_log_sigma":float(max(sig[2],.05)),
            "horizontal_axes_unordered":True,"source_split":"public_train_only"}
    return out


def _draw_overlay(raw:Image.Image,objects:list[dict],path:Path)->None:
    image=raw.copy();draw=ImageDraw.Draw(image)
    try:font=ImageFont.truetype("DejaVuSans.ttf",14)
    except OSError:font=ImageFont.load_default()
    colors=[(255,60,60),(60,230,120),(80,170,255),(255,205,65),(220,100,255),(50,220,220)]
    for i,obj in enumerate(objects):
        b=obj["bbox_px"];color=colors[i%len(colors)]
        draw.rectangle(b,outline=color,width=2)
        draw.rectangle(draw.textbbox((b[0],b[1]),obj["id"],font=font),fill=(0,0,0))
        draw.text((b[0],b[1]),obj["id"],fill=color,font=font)
    image.save(path)


def _draw_synthetic_floorplan(path:Path,length_m:float,width_m:float,mode:str="both")->None:
    """Tiny synthetic OCR/axis-contract image; not a real plan or accuracy data."""
    image=Image.new("RGB",(512,384),"white");draw=ImageDraw.Draw(image)
    try:font=ImageFont.truetype("DejaVuSans.ttf",22)
    except OSError:font=ImageFont.load_default()
    left,top,right,bottom=115,100,397,300
    draw.rectangle((left,top,right,bottom),outline=(20,20,20),width=4)
    if mode in {"length_only","both"}:
        draw.line((left,top-32,right,top-32),fill=(30,100,210),width=3)
        draw.polygon([(left,top-32),(left+12,top-40),(left+12,top-24)],fill=(30,100,210))
        draw.polygon([(right,top-32),(right-12,top-40),(right-12,top-24)],fill=(30,100,210))
        draw.text((210,50),f"{'A' if mode=='length_only' else 'A'}  {length_m:.2f} m",fill=(20,60,150),font=font)
    if mode in {"width_only","both"}:
        draw.line((right+35,top,right+35,bottom),fill=(190,60,50),width=3)
        draw.polygon([(right+35,top),(right+27,top+12),(right+43,top+12)],fill=(190,60,50))
        draw.polygon([(right+35,bottom),(right+27,bottom-12),(right+43,bottom-12)],fill=(190,60,50))
        label="A" if mode=="width_only" else "B"
        draw.text((405,178),f"{label} {width_m:.2f} m",fill=(140,40,40),font=font)
    draw.text((82,330),f"Synthetic train-only floorplan anchor: {mode}",fill=(80,80,80),font=font)
    image.save(path)


def build(args:argparse.Namespace)->dict:
    dataset=args.dataset.resolve();image_root=args.image_root.resolve();out=args.out.resolve()
    if out.exists():raise FileExistsError(f"refusing to overwrite {out}")
    manifest=json.loads((dataset/"manifest.json").read_text(encoding="utf-8"))
    train_entries=manifest.get("splits",{}).get("train",[])
    if not train_entries:raise ValueError("public dataset train split is empty")
    scene_cache={};scene_hashes=[]
    for entry in train_entries:
        scene_id=str(entry.get("seed"));scene_path=dataset/"train"/f"train-{scene_id}"/"scene.json"
        scene=json.loads(scene_path.read_text(encoding="utf-8"))
        if scene.get("split")!="train":raise ValueError(f"non-train scene in train manifest: {scene_id}")
        scene_cache[scene_id]=scene;scene_hashes.append({"scene_id":scene_id,"sha256":_sha256(scene_path)})
    rows=[];image_hashes=[];out.mkdir(parents=True,exist_ok=False)
    (out/"images").mkdir()
    count_drop=0;relation_row_count=0;scale_row_count=0
    scale_rows=[];anchor_rows=0
    for scene_index,entry in enumerate(train_entries):
        scene_id=str(entry.get("seed"));scene=scene_cache[scene_id]
        scene_floor_values=[float(g["center_m"][2])-float(g["size_m"][2])/2 for g in scene.get("gt",[])
                            if g.get("center_m") and g.get("size_m")]
        floor_z=min(scene_floor_values) if scene_floor_values else None
        scene_priors=_prior_library(scene_cache,exclude_scene_id=scene_id)
        scale_seed=int(scene.get("seed",entry.get("seed",0)))
        rng_scale=random.Random(f"v3-scale:{scale_seed}")
        synthetic_scale=rng_scale.uniform(.65,1.5)
        best_scale_example=None
        for view in scene.get("views",[]):
            if view.get("role")!="candidate":continue
            name=PureWindowsPath(view["image"]).name
            source=image_root/scene_id/name
            if not source.is_file():raise FileNotFoundError(f"public train RGB missing: {source}")
            with Image.open(source) as im:raw=im.convert("RGB")
            items=_projected_objects(scene,view,raw.size)
            if not items:continue
            rng=random.Random(f"v3:{scene_id}:{view['id']}")
            dropped=[]
            if len(items)>=4 and rng.random()<.35:
                dropped=[rng.choice(items)]
            visible=[x for x in items if x not in dropped]
            image_name=f"{scene_id}_{view['id']}.png";overlay_path=out/"images"/image_name
            _draw_overlay(raw,visible,overlay_path)
            image_hashes.append({"path":str(source),"sha256":_sha256(source),"overlay":image_name})
            relations=[r for r in _relations(items,floor_z)
                       if r["subject_object_id"] in {x["id"] for x in visible}
                       and (r["object_id"]=="room_floor" or r["object_id"] in {x["id"] for x in visible})]
            visibility=_visibility(visible)
            missed=[{"category":x["category"],"bbox_px":x["bbox_px"],"confidence":1.0,
                     "visual_description":"public-train projected GT object; synthetic box dropout"} for x in dropped]
            context={"view_id":view["id"],"objects":[{"physical_object_id":x["id"],"category":x["category"],
                "bbox_px":x["bbox_px"]} for x in visible],"room_anchor_available":False,
                "scale_mode":"furniture_prior"}
            prompt=("Review this indoor image with the overlaid object IDs. Return a JSON object with exactly these "
                "top-level keys: relations (array of {subject_object_id, relation, object_id}), object_visibility "
                "(array of {physical_object_id, state, hidden_part}), and missed_instance_candidates (array of "
                "{category, bbox_px:[x0,y0,x1,y1], confidence, visual_description}). Use only listed IDs for "
                "relations and visibility. Allowed visibility states: full, partial, occluded, unknown. Report only "
                "relations supported by visible image evidence. For missed objects, give a tight box in original "
                "pixel coordinates; if no distinct unboxed object is clearly visible, return an empty array. Do not "
                "output metric sizes, numeric scale, or 3D coordinates.\n"+json.dumps(context,ensure_ascii=False))
            target={"relations":relations,"object_visibility":visibility,"missed_instance_candidates":missed}
            rows.append({"images":[f"images/{image_name}"],"split":"train","task_type":"scene_relation",
                "scene_id":scene_id,
                "view_id":view["id"],"prompt":prompt,"target":target,
                "reward_context":{"scene_id":scene_id,"view_id":view["id"],
                    "known_object_ids":[x["id"] for x in visible],"target_relation_triples":[
                        [x["subject_object_id"],x["relation"],x["object_id"]] for x in relations],
                    "target_visibility":visibility,"target_missed_instance_candidates":missed,
                    "label_provenance":"public train GT projected to RGB; oracle boxes; synthetic detection dropout"}})
            relation_row_count+=1
            count_drop+=len(dropped)
            if best_scale_example is None or len(items)>best_scale_example["visible_object_count"]:
                scale_image_name=f"{scene_id}_{view['id']}_scale.png"
                scale_image_path=out/"images"/scale_image_name
                _draw_overlay(raw,items,scale_image_path)
                visibility_by_id={x["physical_object_id"]:x for x in _visibility(items)}
                scale_objects=[];support_ids=[]
                for item in items:
                    category=item["category"];prior=scene_priors.get(category)
                    gt_size=np.asarray(item["gt"]["size_m"],float)
                    obs_size=gt_size/synthetic_scale*np.exp(np.asarray([rng_scale.gauss(0,.04) for _ in range(3)]))
                    state=visibility_by_id.get(item["id"],{}).get("state","unknown")
                    scale_objects.append({"physical_object_id":item["id"],"category":category,
                        "observed_extent_vggt_units":[round(float(x),4) for x in obs_size],
                        "visibility_state":state,"prior_distribution":prior})
                    if prior and prior.get("sample_count",0)>=2 and state in {"full","partial"}:
                        support_ids.append(item["id"])
                scale_source="furniture_prior" if len(support_ids)>=2 else "relative_only"
                if scale_source=="relative_only":support_ids=[]
                scale_context={"room_anchor_available":False,"scale_mode":"furniture_prior_or_abstain",
                    "objects":scale_objects,"rules":["Use only listed public-train prior distributions.",
                    "Select physical IDs once; partial visibility receives lower solver weight; do not invent dimensions or output a numeric scale.",
                    "If evidence is insufficient, choose relative_only."]}
                scale_prompt=("Estimate whether the listed furniture priors can identify an approximate global "
                    "metres-per-VGGT-unit scale for this room. Select distinct object IDs with a prior sample_count "
                    ">= 2. Prefer full visibility; a partial object is eligible only if enough axes remain visible and "
                    "will receive lower solver weight. Never select occluded or unknown objects. Consider L/W swap "
                    "but keep H vertical. Do not output any numeric "
                    "dimension or scale. Choose exactly one scale_source value: the string furniture_prior or the "
                    "string relative_only. supporting_object_ids must contain only listed IDs. Return JSON only, for "
                    "example {\"scale_source\":\"relative_only\",\"supporting_object_ids\":[],\"rationale\":\"insufficient evidence\"}.\n"+
                    json.dumps(scale_context,ensure_ascii=False))
                scale_target={"scale_source":scale_source,"supporting_object_ids":sorted(support_ids),
                    "rationale":"training target derived from public train category priors and visibility; no office measurements"}
                best_scale_example={"visible_object_count":len(items),"image":f"images/{scale_image_name}",
                    "view_id":view["id"],"prompt":scale_prompt,"target":scale_target,
                "reward_context":{"scene_id":scene_id,"known_object_ids":[x["id"] for x in items],
                    "synthetic_true_scale_m_per_vggt_unit":synthetic_scale,
                        "objects":scale_objects,"prior_library_source":"leave-one-scene-out public train objects",
                        "target_supporting_object_ids":sorted(support_ids),
                        "label_provenance":"public train GT sizes rescaled by deterministic synthetic scale for scale-selection reward"}}
        if best_scale_example is not None:
            rows.append({"images":[best_scale_example["image"]],"split":"train","scene_id":scene_id,
                "view_id":best_scale_example["view_id"],"task_type":"furniture_prior_scale_selection",
                "prompt":best_scale_example["prompt"],"target":best_scale_example["target"],
                "reward_context":best_scale_example["reward_context"]})
            scale_row_count+=1
        # Anchor-input task: a synthetic diagram teaches dimension-line/axis
        # association only. It is a contract augmentation, never an office plan.
        rng_anchor=random.Random(f"v3-anchor:{scene_id}")
        room_length=rng_anchor.uniform(3.2,6.5);room_width=rng_anchor.uniform(2.4,4.8)
        anchor_scale=rng_anchor.uniform(.65,1.5)
        anchor_mode=("length_only","width_only","both")[scene_index%3]
        anchor_image_name=f"{scene_id}_synthetic_anchor_{anchor_mode}.png"
        _draw_synthetic_floorplan(out/"images"/anchor_image_name,room_length,room_width,anchor_mode)
        relative_room_length=room_length/anchor_scale;relative_room_width=room_width/anchor_scale
        if anchor_mode=="length_only":
            anchor_candidates=[{"anchor_id":"dim_A","dimension_value_m":round(room_length,3),"unit":"m"}]
            axis_mapping={"dim_A":"long_axis"}
        elif anchor_mode=="width_only":
            anchor_candidates=[{"anchor_id":"dim_A","dimension_value_m":round(room_width,3),"unit":"m"}]
            axis_mapping={"dim_A":"short_axis"}
        else:
            anchor_candidates=[{"anchor_id":"dim_A","dimension_value_m":round(room_length,3),"unit":"m"},
                {"anchor_id":"dim_B","dimension_value_m":round(room_width,3),"unit":"m"}]
            axis_mapping={"dim_A":"long_axis","dim_B":"short_axis"}
        anchor_context={"anchor_candidates":anchor_candidates,
            "relative_room_extent_vggt_units":{"long_axis":round(relative_room_length,4),
                "short_axis":round(relative_room_width,4)},"anchor_mode":anchor_mode,
            "task":"associate each supplied explicit dimension with its room geometry axis"}
        anchor_prompt=("Read the explicit dimensions in this synthetic floorplan and match each dimension ID "
            "to the supplied room geometry axis. Include every supplied anchor ID in supporting_anchor_ids and "
            "map each ID to exactly long_axis or short_axis. Do not calculate or output a numeric scale. Return "
            "JSON only, for example {\"scale_source\":\"room_anchor\",\"supporting_anchor_ids\":[\"dim_A\"],"
            "\"axis_mapping\":{\"dim_A\":\"long_axis\"}}.\n"+
            json.dumps(anchor_context,ensure_ascii=False))
        anchor_target={"scale_source":"room_anchor","supporting_anchor_ids":[x["anchor_id"] for x in anchor_candidates],
            "axis_mapping":axis_mapping}
        rows.append({"images":[f"images/{anchor_image_name}"],"split":"train","scene_id":scene_id,
            "view_id":f"synthetic_anchor_{scene_id}","task_type":"room_anchor_axis_association",
            "prompt":anchor_prompt,"target":anchor_target,
            "reward_context":{"scene_id":scene_id,"synthetic_true_scale_m_per_vggt_unit":anchor_scale,
                "room_length_m":room_length,"room_width_m":room_width,"anchor_mode":anchor_mode,
                "anchor_candidates":anchor_candidates,
                "relative_room_extent_vggt_units":{"long_axis":relative_room_length,
                    "short_axis":relative_room_width},
                "relative_room_length_vggt_units":relative_room_length,
                "relative_room_width_vggt_units":relative_room_width,
                "label_provenance":"programmatic synthetic floorplan/scale contract; no office data"}})
        anchor_rows+=1
    if not rows:raise RuntimeError("no train-view rows were built")
    train_path=out/"train.jsonl"
    train_path.write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in rows)+"\n",encoding="utf-8")
    priors=defaultdict(list)
    for entry in train_entries:
        scene_id=str(entry.get("seed"));scene=json.loads((dataset/"train"/f"train-{scene_id}"/"scene.json").read_text(encoding="utf-8"))
        for obj in scene.get("gt",[]):
            dims=sorted([float(obj["size_m"][0]),float(obj["size_m"][1])])+[float(obj["size_m"][2])]
            priors[obj.get("category","other")].append(dims)
    prior_doc={}
    for category,values in sorted(priors.items()):
        arr=np.asarray(values,float);log=np.log(np.maximum(arr,1e-6))
        prior_doc[category]={"category":category,"subtype":category,"L_W_unordered":True,
            "L_log_mu":float(log[:,1].mean()),"L_log_sigma":float(max(log[:,1].std(ddof=1) if len(values)>1 else .7,.05)),
            "W_log_mu":float(log[:,0].mean()),"W_log_sigma":float(max(log[:,0].std(ddof=1) if len(values)>1 else .7,.05)),
            "H_log_mu":float(log[:,2].mean()),"H_log_sigma":float(max(log[:,2].std(ddof=1) if len(values)>1 else .7,.05)),
            "sample_count_physical_objects":len(values),"source":"public ARKitScenes train split only",
            "applicability":"approximate category prior; apply only with visibility/axis evidence"}
    prior_path=out/"furniture_size_priors_train.json"
    prior_path.write_text(json.dumps({"schema_version":"1.0","split":"train","priors":prior_doc,
        "ground_truth_used_for_training_labels_only":True,"office_measurements_used":False},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    manifest_out={"schema_version":"1.0","status":"PUBLIC_TRAIN_RELATION_DATA_READY",
        "source_dataset":"arkit10_qwen","source_split":"train_only","train_scene_count":len(scene_cache),
        "train_sample_count":len(rows),"relation_view_row_count":relation_row_count,
        "furniture_prior_scale_sample_count":scale_row_count,"room_anchor_synthetic_sample_count":anchor_rows,
        "synthetic_detection_dropout_count":count_drop,
        "scene_sha256":scene_hashes,"input_rgb_sha256":image_hashes,
        "train_jsonl_sha256":_sha256(train_path),"prior_library_sha256":_sha256(prior_path),
        "box_provenance":"projected from public train 3D annotations; oracle localization for relation reasoning",
        "synthetic_anchor_provenance":"artificial rectangle/dimensions for format/axis-association smoke only; not used for real-scene accuracy claims",
        "val_test_scenes_loaded":False,"office235_photos_loaded":False,
        "office_furniture_measurements_loaded":False,"sealed_evaluator_loaded":False}
    (out/"TRAIN_DATA_MANIFEST.json").write_text(json.dumps(manifest_out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest_out


def main()->int:
    ap=argparse.ArgumentParser(description="Build V3 train-only Qwen3-VL relation samples from public ARKit train scenes")
    ap.add_argument("--dataset",type=Path,required=True)
    ap.add_argument("--image-root",type=Path,required=True,help="contains <scene_seed>/<lowres_wide_filename>")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args();result=build(args)
    print(json.dumps({"status":result["status"],"scenes":result["train_scene_count"],
        "rows":result["train_sample_count"],"relation_rows":result["relation_view_row_count"],
        "scale_rows":result["furniture_prior_scale_sample_count"],"anchor_contract_rows":result["room_anchor_synthetic_sample_count"],
        "synthetic_drops":result["synthetic_detection_dropout_count"],
        "priors":result["prior_library_sha256"]},ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
