"""Compare a Qwen3-VL LoRA adapter with base on scene-held-out public-train rows."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

CODE_ROOT=Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0,str(CODE_ROOT))

from v3_rl.train_v3_relation_grpo import (
    _apply_template, _messages_for, _move, _reserve_gpu, reward_for,
)


def _sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_sha256(root:Path)->str:
    digest=hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(_sha256(path)))
    return digest.hexdigest()


def _generate(model,processor,row:dict,image_root:Path,max_new_tokens:int,torch,
              use_adapter:bool)->str:
    messages,opened=_messages_for(row,image_root)
    prompt=_apply_template(processor,messages,True)
    prompt_len=prompt["input_ids"].shape[1]
    prompt=_move(prompt,model.device)
    adapter_context=contextlib.nullcontext() if use_adapter else model.disable_adapter()
    try:
        with adapter_context,torch.no_grad(),torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            sequence=model.generate(**prompt,do_sample=False,max_new_tokens=max_new_tokens,use_cache=True)
        return processor.decode(sequence[0,prompt_len:],skip_special_tokens=True)
    finally:
        for image in opened:image.close()


def _metric_rows(rows:list[dict],key:str)->dict[str,Any]:
    values=[float(row[key]) for row in rows if row.get(key) is not None]
    return {"mean":sum(values)/len(values) if values else None,"count":len(values)}


def evaluate(base_model:Path,adapter:Path,data_dir:Path,out:Path,*,max_new_tokens:int=256,
             min_free_mib:int=16384,wait_hours:float=0.0)->dict[str,Any]:
    base_model=base_model.resolve();adapter=adapter.resolve();data_dir=data_dir.resolve();out=out.resolve()
    if out.exists():raise FileExistsError(f"refusing to overwrite public holdout evaluation: {out}")
    manifest=json.loads((data_dir/"SPLIT_MANIFEST.json").read_text(encoding="utf-8"))
    if manifest.get("validation_data_is_public_training_split") is not True:
        raise ValueError("validation partition is not declared as public-training holdout")
    if manifest.get("office235_or_sealed_data_used") is not False:
        raise ValueError("public holdout manifest declares Office 235 or sealed data")
    train_ids=set(manifest.get("train_scene_ids",[]));val_ids=set(manifest.get("validation_scene_ids",[]))
    if not train_ids or not val_ids or train_ids.intersection(val_ids):
        raise ValueError("train and validation scene IDs must be nonempty and disjoint")
    # JSONL paths are relative to the split bundle root (they include images/).
    val_path=data_dir/"validation.jsonl";image_root=data_dir
    rows=[json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any(str(row.get("scene_id")) not in val_ids for row in rows):
        raise ValueError("validation JSONL is empty or has a scene outside the declared holdout")
    if any(not (image_root/image).is_file() for row in rows for image in row.get("images",[])):
        raise FileNotFoundError("a public holdout image is missing")
    lock,gpu=_reserve_gpu(min_free_mib,wait_hours)
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText,AutoProcessor
        if not torch.cuda.is_available():raise RuntimeError("reserved CUDA device is unavailable")
        free_bytes,_=torch.cuda.mem_get_info()
        if free_bytes<min_free_mib*1024*1024:raise RuntimeError("GPU fell below admission threshold")
        processor=AutoProcessor.from_pretrained(str(base_model),local_files_only=True,max_pixels=256*192)
        base=AutoModelForImageTextToText.from_pretrained(str(base_model),local_files_only=True,
            torch_dtype=torch.bfloat16,device_map="auto")
        model=PeftModel.from_pretrained(base,str(adapter),is_trainable=False).eval()
        result_rows=[]
        for index,row in enumerate(rows,1):
            started=time.time()
            base_text=_generate(model,processor,row,image_root,max_new_tokens,torch,False)
            adapter_text=_generate(model,processor,row,image_root,max_new_tokens,torch,True)
            base_score,base_details=reward_for(base_text,row)
            adapter_score,adapter_details=reward_for(adapter_text,row)
            result_rows.append({"row_index":index,"scene_id":str(row["scene_id"]),
                "task_type":row.get("task_type","scene_relation"),
                "base":{"reward":base_score,"details":base_details,"completion":base_text},
                "adapter":{"reward":adapter_score,"details":adapter_details,"completion":adapter_text},
                "elapsed_seconds":round(time.time()-started,2)})
        base_rewards=[{"task_type":x["task_type"],"reward":x["base"]["reward"],
                       "json_valid":x["base"]["details"].get("json_valid",False)} for x in result_rows]
        adapter_rewards=[{"task_type":x["task_type"],"reward":x["adapter"]["reward"],
                          "json_valid":x["adapter"]["details"].get("json_valid",False)} for x in result_rows]
        base_mean=_metric_rows(base_rewards,"reward")["mean"]
        adapter_mean=_metric_rows(adapter_rewards,"reward")["mean"]
        tasks=sorted({x["task_type"] for x in result_rows})
        task_comparison={}
        for task in tasks:
            b=[x for x in base_rewards if x["task_type"]==task]
            a=[x for x in adapter_rewards if x["task_type"]==task]
            bm=_metric_rows(b,"reward")["mean"];am=_metric_rows(a,"reward")["mean"]
            task_comparison[task]={"base_mean_reward":bm,"adapter_mean_reward":am,
                "delta":(am-bm) if bm is not None and am is not None else None,
                "row_count":len(b)}
        base_json=sum(bool(x["json_valid"]) for x in base_rewards)
        adapter_json=sum(bool(x["json_valid"]) for x in adapter_rewards)
        no_large_task_regression=all(
            row["delta"] is not None and row["delta"]>=-0.05 for row in task_comparison.values())
        promote=(adapter_mean is not None and base_mean is not None and adapter_mean>base_mean+0.005
            and adapter_json>=base_json and no_large_task_regression)
        report={"schema_version":"1.0","status":"ADAPTER_PUBLIC_HOLDOUT_IMPROVED" if promote
                else "ADAPTER_NOT_PROMOTED_PUBLIC_HOLDOUT_GATE",
            "decision":"promote_for_office_inference" if promote else "keep_base_qwen_for_office_inference",
            "base_model":str(base_model),"adapter_dir":str(adapter),
            "adapter_tree_sha256":_tree_sha256(adapter),"base_model_revision":
                (base_model/"VERIFIED_REVISION").read_text(encoding="utf-8").strip()
                if (base_model/"VERIFIED_REVISION").is_file() else None,
            "public_holdout_manifest_sha256":_sha256(data_dir/"SPLIT_MANIFEST.json"),
            "validation_jsonl_sha256":_sha256(val_path),"train_scene_ids":sorted(train_ids),
            "validation_scene_ids":sorted(val_ids),"validation_row_count":len(rows),
            "gpu":{"index":gpu["index"],"free_mib_at_start":gpu["free_mib"]},
            "base_mean_reward":base_mean,"adapter_mean_reward":adapter_mean,
            "mean_reward_delta":adapter_mean-base_mean if base_mean is not None else None,
            "base_valid_json_count":base_json,"adapter_valid_json_count":adapter_json,
            "task_comparison":task_comparison,"promotion_gate":{
                "strict_total_reward_improvement":True,"minimum_mean_delta":0.005,
                "no_task_regression_worse_than":-0.05,"json_validity_not_lower":True,
                "hidden_or_office_ground_truth_used":False},
            "results":result_rows,"office235_or_sealed_data_used":False,
            "note":"This is a small public-train scene holdout and a promotion guard, not a claim of office accuracy."}
    finally:
        import fcntl
        fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()
    out.mkdir(parents=True,exist_ok=False)
    report_path=out/"PUBLIC_HOLDOUT_EVALUATION.json"
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    report["result_sha256"]=_sha256(report_path)
    (out/"PUBLIC_HOLDOUT_EVALUATION.sha256").write_text(
        f"{report['result_sha256']}  {report_path.name}\n",encoding="ascii")
    return report


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model",type=Path,required=True)
    parser.add_argument("--adapter",type=Path,required=True)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--max-new-tokens",type=int,default=256)
    parser.add_argument("--min-free-mib",type=int,default=16384)
    parser.add_argument("--wait-hours",type=float,default=0)
    args=parser.parse_args()
    print(json.dumps(evaluate(args.base_model,args.adapter,args.data_dir,args.out,
        max_new_tokens=args.max_new_tokens,min_free_mib=args.min_free_mib,
        wait_hours=args.wait_hours),ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
