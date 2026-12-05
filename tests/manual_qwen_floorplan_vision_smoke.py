"""Manual GPU smoke for direct Qwen3-VL reading of a synthetic floor plan.

This is intentionally excluded from unittest discovery; it loads the local
model and uses the shared GPU admission lock.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import sys
from pathlib import Path

from PIL import Image,ImageDraw,ImageFont
import hashlib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"code"))
sys.path.insert(0,str(Path.home()/"Desktop"/"GeoFactorABCD"))
from geofactor.providers.qwen import QwenVL
from model_workers.scene_relation_qwen_worker import _reserve_gpu,_review_metric_scale


def _make_plan(path:Path)->None:
    image=Image.new("RGB",(960,720),"white");draw=ImageDraw.Draw(image)
    try:font=ImageFont.truetype("DejaVuSans.ttf",34)
    except OSError:font=ImageFont.load_default()
    left,top,right,bottom=220,180,740,500
    draw.rectangle((left,top,right,bottom),outline=(10,10,10),width=8)
    blue=(20,80,220);red=(200,40,40)
    draw.line((left,top-85,right,top-85),fill=blue,width=5)
    draw.polygon([(left,top-85),(left+20,top-100),(left+20,top-70)],fill=blue)
    draw.polygon([(right,top-85),(right-20,top-100),(right-20,top-70)],fill=blue)
    draw.text((385,55),"A: 4.80 m",fill=blue,font=font)
    draw.line((right+80,top,right+80,bottom),fill=red,width=5)
    draw.polygon([(right+80,top),(right+65,top+20),(right+95,top+20)],fill=red)
    draw.polygon([(right+80,bottom),(right+65,bottom-20),(right+95,bottom-20)],fill=red)
    draw.text((770,315),"B: 3.00 m",fill=red,font=font)
    image.save(path)


def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--revision",required=True)
    ap.add_argument("--out-dir",type=Path,required=True)
    ap.add_argument("--min-free-mib",type=int,default=32768)
    args=ap.parse_args();out=args.out_dir.resolve()
    if out.exists():raise FileExistsError(f"refusing to overwrite {out}")
    out.mkdir(parents=True,exist_ok=False)
    plan=out/"synthetic_room_plan.png";_make_plan(plan)
    lock,card=_reserve_gpu(args.min_free_mib,0)
    try:
        model=QwenVL(str(args.model),revision=args.revision,local_files_only=True,
            max_new_tokens=300,max_pixels=960*720,log_path=out/"qwen_generation.jsonl")
        result=_review_metric_scale(model,{"floorplan_image_path":str(plan),
            "minimum_anchor_confidence":0.75,"room_geometry_axes":{"long_axis":"x","short_axis":"y"}})
        candidates=result["room_anchor_candidates"]
        size_result=_review_metric_scale(model,{"minimum_prior_confidence":0.35,
            "objects":[
                {"physical_object_id":"synthetic_desk","category":"desk",
                    "qwen_subtype":"ordinary office writing desk","visibility_state":"full",
                    "relative_dimensions_vggt_units":{"L":3.7,"W":1.4,"H":1.1}},
                {"physical_object_id":"synthetic_chair","category":"chair",
                    "qwen_subtype":"office task chair","visibility_state":"full",
                    "relative_dimensions_vggt_units":{"L":1.5,"W":1.4,"H":2.0}},
                {"physical_object_id":"synthetic_cabinet","category":"cabinet",
                    "qwen_subtype":"freestanding storage cabinet","visibility_state":"full",
                    "relative_dimensions_vggt_units":{"L":2.1,"W":0.9,"H":2.4}}]})
        qwen_priors=size_result.get("qwen_furniture_size_priors",{})
        selected_prior_ids=size_result.get("supporting_object_ids",[])
        result={**result,"status":"PASS" if len(candidates)==2 and bool(qwen_priors) and bool(selected_prior_ids) else "FAIL",
            "model_id":str(args.model),"revision":args.revision,
            "gpu_index":card["index"],"free_mib_at_start":card["free_mib"],
            "synthetic_plan_sha256":hashlib.sha256(plan.read_bytes()).hexdigest(),
            "normalized_room_anchor_candidates":candidates,
            "qwen_furniture_size_priors":qwen_priors,
            "qwen_prior_selected_object_ids":selected_prior_ids,
            "prior_basis":"Qwen general knowledge, not measured samples",
            "expectation":{"long_axis_m":4.8,"short_axis_m":3.0},
            "numeric_scale_generated_by_qwen":False,"office_or_sealed_data_used":False}
        (out/"floorplan_vision_smoke.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        print(json.dumps({"status":result["status"],"candidate_count":len(candidates),
            "candidates":candidates,"out":str(out)},ensure_ascii=False,indent=2))
        return 0 if result["status"]=="PASS" else 2
    finally:
        fcntl.flock(lock.fileno(),fcntl.LOCK_UN);lock.close()


if __name__=="__main__":raise SystemExit(main())
