"""P0 LoRA + group-relative policy-gradient smoke for Qwen3-VL.

The trainer consumes train-only JSONL from build_public_relation_sft.py. It
never loads val/test splits and never reads Office 235 or sealed evaluator data.
The first run should use 1-2 steps to validate multimodal log-probability masks,
LoRA gradients, reward diversity and peak VRAM before any longer training.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np


def _sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def _reserve_gpu(min_free_mib:int,wait_hours:float):
    deadline=time.time()+max(0.0,wait_hours)*3600
    while True:
        proc=subprocess.run(["nvidia-smi","--query-gpu=index,memory.free,memory.total",
            "--format=csv,noheader,nounits"],check=True,capture_output=True,text=True,timeout=20)
        cards=[]
        for line in proc.stdout.splitlines():
            cols=[x.strip() for x in line.split(",")]
            if len(cols)==3:
                card={"index":int(cols[0]),"free_mib":int(cols[1]),"total_mib":int(cols[2])}
                if card["free_mib"]>=min_free_mib:cards.append(card)
        selected=None;busy=[]
        for card in sorted(cards,key=lambda x:x["free_mib"],reverse=True):
            lock=Path(f"/tmp/geofactor_v3_gpu_{card['index']}.lock").open("a+")
            try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close();busy.append(card["index"]);continue
            try:
                verify=subprocess.run(["nvidia-smi","--query-gpu=index,memory.free,memory.total",
                    "--format=csv,noheader,nounits"],check=True,capture_output=True,text=True,timeout=20)
                current={int(x.strip().split(",")[0]):[int(v.strip()) for v in x.strip().split(",")[1:]]
                    for x in verify.stdout.splitlines() if len(x.strip().split(","))==3}
                free,total=current.get(card["index"],[0,card["total_mib"]])
                if free>=min_free_mib:
                    card.update({"free_mib":free,"total_mib":total})
                    os.environ["CUDA_VISIBLE_DEVICES"]=str(card["index"])
                    selected=(lock,card);break
            except Exception:
                fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close();raise
            fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()
        if selected is not None:return selected
        reason=(f"no unlocked GPU has {min_free_mib} MiB free; qualifying cards are locked: {busy}"
            if cards else f"no GPU has {min_free_mib} MiB free")
        if time.time()>=deadline:raise RuntimeError(f"GPU admission timeout: {reason}; no model loaded")
        print(f"Waiting for a V3 training GPU with enough free VRAM (utilization is ignored): {reason}; retry in 30s",flush=True)
        time.sleep(min(60,max(1,deadline-time.time())))


def _extract_json(text:str)->dict|None:
    s=text.strip()
    if s.startswith("```"):
        s=s.split("\n",1)[-1].removesuffix("```").strip()
    start=s.find("{")
    if start<0:return None
    try:return json.JSONDecoder().raw_decode(s[start:])[0]
    except json.JSONDecodeError:return None


def _f1(pred:set,target:set)->float:
    if not pred and not target:return 1.0
    if not pred or not target:return 0.0
    p=len(pred&target)/len(pred);r=len(pred&target)/len(target)
    return 2*p*r/max(p+r,1e-9)


def _iou(a:list[float],b:list[float])->float:
    x0=max(a[0],b[0]);y0=max(a[1],b[1]);x1=min(a[2],b[2]);y1=min(a[3],b[3])
    inter=max(0.,x1-x0)*max(0.,y1-y0)
    aa=max(0.,a[2]-a[0])*max(0.,a[3]-a[1]);bb=max(0.,b[2]-b[0])*max(0.,b[3]-b[1])
    return inter/max(aa+bb-inter,1e-9)


def _weighted_median(items:list[tuple[float,float]])->float|None:
    items=sorted((float(v),max(float(w),1e-9)) for v,w in items if math.isfinite(float(v)) and math.isfinite(float(w)))
    if not items:return None
    half=sum(w for _,w in items)*.5;acc=0.
    for value,weight in items:
        acc+=weight
        if acc>=half:return value
    return items[-1][0]


def _prior_scale_from_selection(response:dict,row:dict)->float|None:
    context=row.get("reward_context",{});objects={x.get("physical_object_id"):x for x in context.get("objects",[])}
    selected=set(response.get("supporting_object_ids",[]));logs=[]
    for oid in selected:
        obj=objects.get(oid)
        if not obj:continue
        prior=obj.get("prior_distribution")
        ext=obj.get("observed_extent_vggt_units")
        if not prior or not isinstance(ext,list) or len(ext)!=3 or any(float(x)<=0 for x in ext):continue
        if int(prior.get("sample_count",0))<2:continue
        mu=np.asarray([prior.get("L_log_mu"),prior.get("W_log_mu"),prior.get("H_log_mu")],float)
        sig=np.asarray([prior.get("L_log_sigma"),prior.get("W_log_sigma"),prior.get("H_log_sigma")],float)
        x=np.log(np.asarray(ext,float));modes=[]
        for swap in (False,True):
            xo=x.copy()
            if swap:xo[0],xo[1]=x[1],x[0]
            candidates=mu-xo;weights=1/np.maximum(sig*sig+.04*.04,1e-4)
            center=_weighted_median(list(zip(candidates,weights)))
            cost=sum(float(w)*min((float(v)-center)**2/2,1.5*abs(float(v)-center)-1.125)
                     if abs(float(v)-center)>1.5 else float(w)*(float(v)-center)**2/2
                     for v,w in zip(candidates,weights))
            modes.append((cost,candidates,weights))
        _,cand,weights=min(modes,key=lambda z:z[0])
        logs.extend((float(v),float(w)) for v,w in zip(cand,weights))
    value=_weighted_median(logs)
    return math.exp(value) if value is not None else None


def reward_for(text:str,row:dict)->tuple[float,dict]:
    response=_extract_json(text)
    if not isinstance(response,dict):return -1.0,{"json_valid":False}
    forbidden={"estimated_dimensions_m","scale_m_per_vggt_unit","center_vggt_units","yaw_rad","delta_center_vggt_units"}
    hallucinated=any(k in response for k in forbidden)
    task=row.get("task_type","scene_relation");target=row.get("target",{});ctx=row.get("reward_context",{})
    if task=="room_anchor_axis_association":
        target_ids=set(target.get("supporting_anchor_ids",[]))
        axes=response.get("axis_mapping",{})
        if not isinstance(axes,dict):axes={}
        candidates={str(x.get("anchor_id")) for x in ctx.get("anchor_candidates",[]) if x.get("anchor_id")}
        raw_ids=response.get("supporting_anchor_ids",[])
        if not isinstance(raw_ids,list):raw_ids=[]
        pred_ids={str(x) for x in raw_ids if str(x) in candidates}
        # A valid explicit axis assignment is itself a support selection when
        # a compact VLM omits the redundant supporting-anchor ID list.
        pred_ids.update(str(k) for k,v in axes.items() if str(k) in candidates and v in {"long_axis","short_axis"})
        anchor_f1=_f1(pred_ids,target_ids)
        target_axes=target.get("axis_mapping",{})
        axis_acc=(sum(axes.get(k)==v for k,v in target_axes.items())/len(target_axes)) if target_axes else 0.0
        anchor_values={str(x["anchor_id"]):float(x["dimension_value_m"])
            for x in ctx.get("anchor_candidates",[]) if x.get("unit")=="m"}
        relative=ctx.get("relative_room_extent_vggt_units",{})
        scale_candidates=[]
        for anchor_id in pred_ids & set(anchor_values):
            axis=axes.get(anchor_id)
            extent=relative.get(axis)
            if axis in {"long_axis","short_axis"} and extent and float(extent)>0:
                scale_candidates.append(anchor_values[anchor_id]/float(extent))
        scale_hat=(math.exp(sum(math.log(x) for x in scale_candidates)/len(scale_candidates))
            if scale_candidates else None)
        scale_true=ctx.get("synthetic_true_scale_m_per_vggt_unit")
        scale_score=math.exp(-min(abs(math.log(scale_hat/float(scale_true))),3.0)) if scale_hat and scale_true else 0.0
        source_correct=float(response.get("scale_source")=="room_anchor")
        score=.1+.2*source_correct+.25*anchor_f1+.2*axis_acc+.25*scale_score
        if hallucinated:score-=.75
        return max(-1.,min(1.,score)),{"json_valid":True,"source_correct":source_correct,
            "anchor_f1":anchor_f1,"axis_accuracy":axis_acc,"scale_hat":scale_hat,
            "scale_target":scale_true,"scale_score":scale_score,"hallucinated_numeric_geometry":hallucinated}
    if task=="furniture_prior_scale_selection":
        truth=set(target.get("supporting_object_ids",[]))
        raw_pred=response.get("supporting_object_ids",[])
        if not isinstance(raw_pred,list):raw_pred=[]
        known_ids=set(ctx.get("known_object_ids",[]))
        pred={str(x) for x in raw_pred if str(x) in known_ids}
        selection_f1=_f1(pred,truth)
        source=response.get("scale_source")
        if source not in {"furniture_prior","relative_only"}:
            source="furniture_prior" if pred else "relative_only"
        source_correct=float(source==target.get("scale_source"))
        response=dict(response);response["scale_source"]=source;response["supporting_object_ids"]=sorted(pred)
        scale_hat=_prior_scale_from_selection(response,row)
        scale_true=ctx.get("synthetic_true_scale_m_per_vggt_unit")
        scale_score=0.0
        if scale_hat and scale_true:
            scale_score=math.exp(-min(abs(math.log(scale_hat/float(scale_true))),3.0))
        if target.get("scale_source")=="relative_only":
            score=.5*source_correct+.5*selection_f1
        else:
            score=.15+.25*source_correct+.25*selection_f1+.35*scale_score
        if hallucinated:score-=.75
        return max(-1.,min(1.,score)),{"json_valid":True,"source_correct":source_correct,
            "selection_f1":selection_f1,"scale_hat":scale_hat,"scale_target":scale_true,
            "scale_score":scale_score,"target_scale_source":target.get("scale_source"),
            "hallucinated_numeric_geometry":hallucinated}
    known=set(ctx.get("known_object_ids",[]))
    target_rel={(x.get("subject_object_id"),x.get("relation"),x.get("object_id")) for x in target.get("relations",[])}
    pred_rel=set();bad_ids=0
    for x in response.get("relations",[]):
        if not isinstance(x,dict):continue
        triple=(x.get("subject_object_id"),x.get("relation"),x.get("object_id"))
        if triple[0] not in known or (triple[2] not in known and triple[2]!="room_floor"):
            bad_ids+=1;continue
        pred_rel.add(triple)
    rel_f1=_f1(pred_rel,target_rel)
    target_vis={x.get("physical_object_id"):x.get("state") for x in target.get("object_visibility",[])}
    raw_vis=response.get("object_visibility",[])
    if isinstance(raw_vis,dict):
        raw_vis=[{"physical_object_id":key,"state":value} for key,value in raw_vis.items()]
    if not isinstance(raw_vis,list):raw_vis=[]
    state_map={"visible":"full","unoccluded":"full","partially_visible":"partial",
               "partially_occluded":"partial","hidden":"occluded"}
    pred_vis={x.get("physical_object_id"):state_map.get(str(x.get("state","unknown")).lower(),
                str(x.get("state","unknown")).lower())
              for x in raw_vis if isinstance(x,dict)}
    vis_acc=(sum(pred_vis.get(k)==v for k,v in target_vis.items())/len(target_vis)) if target_vis else 1.0
    gold=target.get("missed_instance_candidates",[]);guess=response.get("missed_instance_candidates",[])
    tp=0;used=set()
    for g in gold:
        best=None;best_iou=0.
        for i,p in enumerate(guess):
            if i in used or not isinstance(p,dict) or p.get("category")!=g.get("category"):continue
            box=p.get("bbox_px")
            if isinstance(box,list) and len(box)==4:
                score=_iou(box,g.get("bbox_px",[]))
                if score>best_iou:best_iou=score;best=i
        if best is not None and best_iou>=.5:tp+=1;used.add(best)
    miss_f1=(1.0 if not gold and not guess else (2*tp/max(len(gold)+len(guess),1)))
    score=.15+.55*rel_f1+.20*vis_acc+.10*miss_f1-.35*bad_ids
    if hallucinated:score-=.75
    return max(-1.,min(1.,score)),{"json_valid":True,"relation_f1":rel_f1,"visibility_accuracy":vis_acc,
        "missed_instance_f1":miss_f1,"bad_id_count":bad_ids,"hallucinated_numeric_geometry":hallucinated}


def _saturated_success(task:str,details:list[dict])->bool:
    """A zero-variance group passes only when every completion is already correct."""
    if not details:return False
    if task=="scene_relation":
        return all(d.get("relation_f1")==1.0 and d.get("visibility_accuracy")==1.0
            and d.get("missed_instance_f1")==1.0 and d.get("bad_id_count")==0
            and not d.get("hallucinated_numeric_geometry") for d in details)
    if task=="room_anchor_axis_association":
        return all(d.get("source_correct")==1.0 and d.get("anchor_f1")==1.0
            and d.get("axis_accuracy")==1.0 and float(d.get("scale_score",0))>=.98
            and not d.get("hallucinated_numeric_geometry") for d in details)
    if task=="furniture_prior_scale_selection":
        return all(d.get("source_correct")==1.0 and d.get("selection_f1")==1.0
            and (d.get("target_scale_source")=="relative_only" or d.get("scale_target") is None
                 or d.get("scale_score",0)>=.98)
            and not d.get("hallucinated_numeric_geometry") for d in details)
    return False


def _apply_template(processor,messages,add_generation_prompt:bool):
    kwargs={"tokenize":True,"return_dict":True,"return_tensors":"pt"}
    try:return processor.apply_chat_template(messages,add_generation_prompt=add_generation_prompt,
        enable_thinking=False,**kwargs)
    except TypeError:return processor.apply_chat_template(messages,add_generation_prompt=add_generation_prompt,**kwargs)


def _effective_prompt_text(row:dict)->str:
    prompt=str(row.get("prompt",""))
    if row.get("task_type")=="furniture_prior_scale_selection":
        prompt+=("\nDecision rule: if at least one listed object is full-visible, has a valid prior with "
            "sample_count >= 2, and has positive L/W/H relative extents, select at least one such object ID "
            "and choose furniture_prior. One full object can support a low-confidence approximate scale; "
            "do not abstain only because other candidates are partial. Partial objects may be added with lower "
            "weight when enough axes remain visible. Choose relative_only when no full-visible candidate meets "
            "these conditions.")
    return prompt


def _messages_for(row:dict,image_root:Path):
    from PIL import Image
    content=[];opened=[]
    for image in row.get("images",[]):
        path=image_root/image
        im=Image.open(path).convert("RGB");opened.append(im);content.append({"type":"image","image":im})
    content.append({"type":"text","text":_effective_prompt_text(row)})
    return [{"role":"user","content":content}],opened


def _move(batch,device):
    return {k:(v.to(device) if hasattr(v,"to") else v) for k,v in batch.items()}


def _seq_logp(model,full_inputs,prompt_len,grad:bool,torch):
    context=torch.enable_grad() if grad else torch.no_grad()
    with context:
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            out=model(**full_inputs,use_cache=False)
        logits=out.logits[:,:-1,:].float()
        labels=full_inputs["input_ids"][:,1:]
        logp=torch.nn.functional.log_softmax(logits,dim=-1).gather(-1,labels.unsqueeze(-1)).squeeze(-1)
        mask=torch.zeros_like(logp);mask[:,max(0,int(prompt_len)-1):]=1
        denom=mask.sum().clamp_min(1.0)
        return (logp*mask).sum()/denom


def _parse_messages(processor,row,image_root,text,torch):
    messages,opened=_messages_for(row,image_root)
    full=messages+[{"role":"assistant","content":[{"type":"text","text":text}]}]
    prompt_batch=_apply_template(processor,messages,True)
    full_batch=_apply_template(processor,full,False)
    prompt_len=prompt_batch["input_ids"].shape[1]
    if not torch.equal(prompt_batch["input_ids"],full_batch["input_ids"][:,:prompt_len]):
        for im in opened:im.close()
        raise ValueError("Qwen3-VL chat template prefix mismatch; P0 contract failed")
    for im in opened:im.close()
    return prompt_len,full_batch


def _generate(model,processor,row,image_root,args,torch):
    messages,opened=_messages_for(row,image_root)
    prompt=_apply_template(processor,messages,True)
    prompt_len=prompt["input_ids"].shape[1]
    prompt=_move(prompt,model.device)
    try:
        with torch.no_grad(),torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            seq=model.generate(**prompt,do_sample=True,temperature=args.temperature,top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,use_cache=True)
        completion=seq[0,prompt_len:]
        text=processor.decode(completion,skip_special_tokens=True)
    finally:
        for im in opened:im.close()
    prompt_len,full=_parse_messages(processor,row,image_root,text,torch)
    full=_move(full,model.device)
    with torch.no_grad():old_logp=_seq_logp(model,full,prompt_len,False,torch).detach()
    with torch.no_grad():
        with model.disable_adapter():ref_logp=_seq_logp(model,full,prompt_len,False,torch).detach()
    return text,full,prompt_len,old_logp,ref_logp


def _target_modules(model,torch):
    suffixes={"q_proj","k_proj","v_proj","o_proj"}
    targets=[name for name,module in model.named_modules() if isinstance(module,torch.nn.Linear)
        and name.rsplit(".",1)[-1] in suffixes
        and not any(tag in name.lower() for tag in ("visual","vision_tower","vision_model"))]
    if not targets:raise RuntimeError("no language-backbone attention projections found for LoRA")
    return targets


def train(args)->dict:
    train_path=args.train_jsonl.resolve();image_root=args.image_root.resolve();out=args.out.resolve()
    if out.exists():raise FileExistsError(f"refusing to overwrite V3 training output {out}")
    dataset_manifest=train_path.parent/"TRAIN_DATA_MANIFEST.json"
    if not dataset_manifest.is_file():raise FileNotFoundError("train-only provenance manifest is required")
    data_manifest=json.loads(dataset_manifest.read_text(encoding="utf-8"))
    if data_manifest.get("source_dataset")!="arkit10_qwen" or data_manifest.get("source_split")!="train_only":
        raise ValueError("V3 P0 accepts only the declared public ARKit train-split dataset")
    if data_manifest.get("val_test_scenes_loaded") or data_manifest.get("office235_photos_loaded") or data_manifest.get("sealed_evaluator_loaded"):
        raise ValueError("val/test, Office 235 or sealed evaluator data found in the train-data manifest")
    rows=[json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any(r.get("split")!="train" for r in rows):raise ValueError("V3 RL accepts train-only rows")
    allowed_scene_ids={str(x.get("scene_id")) for x in data_manifest.get("scene_sha256",[])}
    if any(str(r.get("scene_id")) not in allowed_scene_ids for r in rows):
        raise ValueError("train JSONL contains a scene ID absent from its train-only manifest")
    if any(r.get("scene_id") in set(args.forbidden_scene_ids) for r in rows):
        raise ValueError("val/test scene ID present in training rows")
    random.seed(args.seed);rng=random.Random(args.seed)
    lock,gpu=_reserve_gpu(args.min_free_mib,args.wait_hours)
    try:
        import torch
        from transformers import AutoProcessor,AutoModelForImageTextToText
        from peft import LoraConfig,get_peft_model
        if not torch.cuda.is_available():raise RuntimeError("reserved CUDA device is not visible")
        free_bytes,total_bytes=torch.cuda.mem_get_info()
        if free_bytes<args.min_free_mib*1024*1024:raise RuntimeError("free VRAM fell below P0 gate after lock")
        torch.manual_seed(args.seed);torch.cuda.reset_peak_memory_stats()
        model_path=str(args.model)
        revision_file=Path(args.model)/"VERIFIED_REVISION"
        revision_record=args.revision or (revision_file.read_text(encoding="utf-8").strip() if revision_file.is_file() else None)
        load_revision=args.revision if args.revision else None
        processor=AutoProcessor.from_pretrained(model_path,revision=load_revision,local_files_only=True,
            max_pixels=args.max_pixels)
        base=AutoModelForImageTextToText.from_pretrained(model_path,revision=load_revision,local_files_only=True,
            torch_dtype=torch.bfloat16,device_map="auto")
        target_modules=_target_modules(base,torch)
        base_count=sum(p.numel() for p in base.parameters())
        lora=LoraConfig(r=args.lora_rank,lora_alpha=2*args.lora_rank,lora_dropout=0.0,
            target_modules=target_modules,task_type="CAUSAL_LM")
        model=get_peft_model(base,lora)
        trainable=[p for p in model.parameters() if p.requires_grad]
        trainable_count=sum(p.numel() for p in trainable)
        if not trainable_count or trainable_count>=base_count:raise RuntimeError("LoRA trainable parameter gate failed")
        if hasattr(model,"gradient_checkpointing_enable"):model.gradient_checkpointing_enable()
        if hasattr(model,"enable_input_require_grads"):model.enable_input_require_grads()
        model.config.use_cache=False
        optimizer=torch.optim.AdamW(trainable,lr=args.learning_rate)
        out.mkdir(parents=True,exist_ok=False)
        rollout_path=out/"rollouts.jsonl";train_log=out/"train_steps.jsonl"
        start=time.time();records=[]
        task_order=["scene_relation","furniture_prior_scale_selection","room_anchor_axis_association"]
        buckets={k:[r for r in rows if r.get("task_type","scene_relation")==k] for k in task_order}
        available=[k for k in task_order if buckets[k]]
        with rollout_path.open("w",encoding="utf-8") as roll,train_log.open("w",encoding="utf-8") as log:
            for step in range(args.steps):
                task=available[step%len(available)]
                if task=="scene_relation" and args.relation_sampling=="most_informative":
                    # Make P0 exercise an informative public-train example
                    # instead of a view whose target is an empty graph.
                    row=max(buckets[task],key=lambda r:
                        4*len(r.get("target",{}).get("relations",[]))
                        +2*len(r.get("target",{}).get("missed_instance_candidates",[]))
                        +len({x.get("state") for x in r.get("target",{}).get("object_visibility",[])}))
                else:
                    row=rng.choice(buckets[task])
                model.eval();samples=[]
                base_temperature=float(args.temperature);base_top_p=float(args.top_p)
                exploration_attempts=0;temperature_used=base_temperature;top_p_used=base_top_p
                for attempt in range(max(0,int(args.zero_variance_retries))+1):
                    exploration_attempts=attempt+1
                    temperature_used=min(float(args.exploration_temperature_max),
                        base_temperature+float(args.exploration_temperature_step)*attempt)
                    top_p_used=min(1.0,base_top_p+.03*attempt)
                    args.temperature=temperature_used;args.top_p=top_p_used
                    samples=[]
                    for _ in range(args.num_generations):
                        text,full,prompt_len,old_logp,ref_logp=_generate(model,processor,row,image_root,args,torch)
                        score,details=reward_for(text,row)
                        samples.append({"text":text,"full":full,"prompt_len":prompt_len,
                            "old_logp":old_logp,"ref_logp":ref_logp,"reward":score,"reward_details":details})
                    rewards=np.asarray([s["reward"] for s in samples],dtype=np.float32)
                    std=float(rewards.std());mean=float(rewards.mean())
                    saturated=_saturated_success(task,[s["reward_details"] for s in samples])
                    if std>1e-8 or saturated:break
                args.temperature=base_temperature;args.top_p=base_top_p
                advantages=(rewards-mean)/(std+1e-6) if std>1e-8 else np.zeros_like(rewards)
                optimizer.zero_grad(set_to_none=True);losses=[]
                if std<=1e-8:
                    reward_details=[s["reward_details"] for s in samples]
                    saturated=_saturated_success(task,reward_details)
                    rec={"step":step,"task_type":row.get("task_type"),"scene_id":row.get("scene_id"),
                        "reward_mean":mean,"reward_std":std,"loss_mean":0.0,"gradient_norm":0.0,
                        "peak_vram_gib":round(torch.cuda.max_memory_allocated()/2**30,3),
                        "elapsed_s":round(time.time()-start,2),"num_generations":args.num_generations,
                        "exploration_attempts":exploration_attempts,"temperature_used":temperature_used,
                        "top_p_used":top_p_used,
                        "update_applied":False,"saturated_correct_no_update":saturated,
                        "reward_details":reward_details,
                        "reason":"reward saturated correctly" if saturated else "group rewards had zero variance"}
                    log.write(json.dumps(rec,ensure_ascii=False)+"\n");log.flush();records.append(rec)
                    roll.write(json.dumps({"step":step,"scene_id":row.get("scene_id"),"task_type":row.get("task_type"),
                        "rewards":[s["reward"] for s in samples],"reward_details":[s["reward_details"] for s in samples],
                        "completions":[s["text"] for s in samples],"exploration_attempts":exploration_attempts,
                        "temperature_used":temperature_used,"top_p_used":top_p_used},ensure_ascii=False)+"\n");roll.flush()
                    print(rec,flush=True);continue
                for sample,adv in zip(samples,advantages):
                    curr=_seq_logp(model,sample["full"],sample["prompt_len"],True,torch)
                    ratio=torch.exp(torch.clamp(curr-sample["old_logp"],-20,20))
                    clipped=torch.clamp(ratio,1-args.clip_epsilon,1+args.clip_epsilon)
                    adv_t=torch.tensor(float(adv),device=curr.device,dtype=curr.dtype)
                    pg=-torch.minimum(ratio*adv_t,clipped*adv_t)
                    log_ratio_ref=sample["ref_logp"]-curr
                    kl=torch.exp(torch.clamp(log_ratio_ref,-20,20))-log_ratio_ref-1
                    loss=(pg+args.beta*kl)/args.num_generations
                    if not torch.isfinite(loss):raise RuntimeError("non-finite GRPO loss")
                    loss.backward();losses.append(float(loss.detach()))
                torch.nn.utils.clip_grad_norm_(trainable,args.max_grad_norm)
                grad_norm=float(torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in trainable if p.grad is not None])))
                if not math.isfinite(grad_norm) or grad_norm<=0:raise RuntimeError("LoRA gradient is zero or non-finite")
                optimizer.step();optimizer.zero_grad(set_to_none=True)
                rec={"step":step,"task_type":row.get("task_type"),"scene_id":row.get("scene_id"),
                    "reward_mean":mean,"reward_std":std,"loss_mean":sum(losses)/len(losses),
                    "gradient_norm":grad_norm,"peak_vram_gib":round(torch.cuda.max_memory_allocated()/2**30,3),
                    "elapsed_s":round(time.time()-start,2),"num_generations":args.num_generations,
                    "exploration_attempts":exploration_attempts,"temperature_used":temperature_used,
                    "top_p_used":top_p_used,
                    "update_applied":True,"saturated_correct_no_update":False}
                log.write(json.dumps(rec,ensure_ascii=False)+"\n");log.flush();records.append(rec)
                roll.write(json.dumps({"step":step,"scene_id":row.get("scene_id"),"task_type":row.get("task_type"),
                    "rewards":[s["reward"] for s in samples],"reward_details":[s["reward_details"] for s in samples],
                    "completions":[s["text"] for s in samples],"exploration_attempts":exploration_attempts,
                    "temperature_used":temperature_used,"top_p_used":top_p_used},ensure_ascii=False)+"\n");roll.flush()
                print(rec,flush=True)
        model.save_pretrained(out/"adapter");processor.save_pretrained(out/"processor")
        successful_steps=sum(bool(r.get("update_applied")) for r in records)
        all_steps_passed=(successful_steps>0 and len(records)==args.steps and all(
            (bool(r.get("update_applied")) and float(r.get("gradient_norm",0))>0)
            or bool(r.get("saturated_correct_no_update")) for r in records))
        manifest={"status":"V3_GRPO_P0_COMPLETE" if all_steps_passed else "V3_GRPO_P0_INCOMPLETE_REWARD_OR_GRADIENT_GATE",
            "experiment_type":"public_train_only_grpo_candidate",
            "base_model":model_path,"model_revision":revision_record,
            "model_revision_file_sha256":_sha256(revision_file) if revision_file.is_file() else None,
            "dataset_jsonl_sha256":_sha256(train_path),
            "dataset_manifest_sha256":_sha256(dataset_manifest) if dataset_manifest.is_file() else None,
            "train_scene_ids":sorted({r.get("scene_id") for r in rows}),"train_row_count":len(rows),
            "training_steps":args.steps,"num_generations":args.num_generations,
            "relation_sampling":args.relation_sampling,"zero_variance_retries":args.zero_variance_retries,
            "exploration_temperature_step":args.exploration_temperature_step,
            "exploration_temperature_max":args.exploration_temperature_max,
            "lora_rank":args.lora_rank,"lora_target_modules":target_modules,
            "trainable_parameters":trainable_count,"base_parameters":base_count,
            "gpu":{"index":gpu["index"],"free_mib_at_start":gpu["free_mib"],"total_mib":gpu["total_mib"]},
            "successful_gradient_steps":successful_steps,
            "zero_variance_steps":sum(float(r.get("reward_std",0))<=1e-8 for r in records),
            "saturated_correct_steps":sum(bool(r.get("saturated_correct_no_update")) for r in records),
            "gradient_path_verified":successful_steps>0,
            "all_steps_passed_reward_and_gradient_gate":all_steps_passed,
            "records":records,"ground_truth_used_from_public_train_only":True,
            "office235_or_sealed_evaluator_used":False,"accuracy_claim":False,
            "promotion_requires":"pass every reward/gradient gate and improve a separate scene-disjoint public-train holdout",
            "note":"This is an isolated LoRA GRPO candidate trained only on public train scenes. Its training reward is not an accuracy claim; use the separately held-out public scenes to decide whether it can be promoted."}
        (out/"V3_P0_MANIFEST.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        (out/"V3_GRPO_TRAINING_MANIFEST.json").write_text(
            json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        return manifest
    finally:
        fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()


def main()->int:
    ap=argparse.ArgumentParser(description="Qwen3-VL LoRA GRPO candidate training on public train-only scenes")
    ap.add_argument("--train-jsonl",type=Path,required=True);ap.add_argument("--image-root",type=Path,required=True)
    ap.add_argument("--model",type=Path,required=True);ap.add_argument("--revision",default=None)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--steps",type=int,default=3)
    ap.add_argument("--relation-sampling",choices=("most_informative","random"),default="most_informative")
    ap.add_argument("--num-generations",type=int,default=4);ap.add_argument("--lora-rank",type=int,default=8)
    ap.add_argument("--learning-rate",type=float,default=1e-5);ap.add_argument("--beta",type=float,default=.01)
    ap.add_argument("--clip-epsilon",type=float,default=.2);ap.add_argument("--max-grad-norm",type=float,default=1.0)
    ap.add_argument("--max-new-tokens",type=int,default=192);ap.add_argument("--max-pixels",type=int,default=256*192)
    ap.add_argument("--temperature",type=float,default=.7);ap.add_argument("--top-p",type=float,default=.9)
    ap.add_argument("--zero-variance-retries",type=int,default=2)
    ap.add_argument("--exploration-temperature-step",type=float,default=.35)
    ap.add_argument("--exploration-temperature-max",type=float,default=2.0)
    ap.add_argument("--min-free-mib",type=int,default=32768);ap.add_argument("--wait-hours",type=float,default=12)
    ap.add_argument("--seed",type=int,default=42);ap.add_argument("--forbidden-scene-ids",nargs="*",default=[])
    args=ap.parse_args();manifest=train(args)
    print(json.dumps({"status":manifest["status"],"out":str(args.out),
        "steps":manifest["training_steps"],"peak_vram_gib":max(r["peak_vram_gib"] for r in manifest["records"]),
        "gradient_path_verified":manifest["gradient_path_verified"],
        "all_task_groups_passed":manifest["all_steps_passed_reward_and_gradient_gate"]},ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
