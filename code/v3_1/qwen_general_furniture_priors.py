"""Elicit category-level furniture size priors from the local Qwen3-VL model."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

DEFAULT_MODEL=Path.home()/"local/geofactor/models/Qwen3-VL-4B-Instruct-ebb281ec70b05090aa6165b016eac8ec08e71b17"
CATEGORIES={
    "cabinet":"a tall freestanding office storage cabinet or bookcase; L is front width, W is depth, H is floor-to-top height",
    "desk":"a large office work desk or meeting desk; L is the long tabletop edge, W is the short tabletop edge, H is floor-to-top height",
    "humidifier":"a compact tabletop office humidifier; L/W are footprint axes, H is base-to-top height",
    "monitor":"a desktop computer monitor display panel only, excluding stand and base; L is panel width, W is panel thickness, H is outer bezel height",
    "sofa":"a two-seat office sofa; L is seat-row width, W is front-to-back depth, H is floor-to-top height",
    "whiteboard":"a wall-mounted office whiteboard including its outer frame; L is horizontal frame length, W is board thickness, H is vertical frame height",
}


def _sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def run(out:Path,model_path:Path,log_path:Path,provider_root:Path)->dict[str,Any]:
    out=out.resolve();model_path=model_path.resolve();log_path=log_path.resolve()
    if out.exists():raise FileExistsError(f"refusing to overwrite Qwen furniture priors: {out}")
    out.mkdir(parents=True,exist_ok=False)
    log_path.parent.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(provider_root.resolve()))
    from geofactor.providers.qwen import QwenVL
    model=QwenVL(str(model_path),max_new_tokens=256,local_files_only=True,
        max_pixels=768*28*28,log_path=log_path)
    priors={};raw={}
    for category,subtype in CATEGORIES.items():
        prompt=("Give a broad GENERAL-WORLD size prior for a common manufactured item, not a particular photographed item. "
            "Use external dimensions in metres with axes defined by the item description. "
            "Return JSON only: {\"median_dimensions_m\":{\"L\":number,\"W\":number,\"H\":number},"
            "\"log_sigma\":{\"L\":number,\"W\":number,\"H\":number},"
            "\"scope_note\":string}. log_sigma is a broad multiplicative population spread estimate, not a confidence score; "
            "use a value between 0.15 and 0.55 for each axis. Do not claim an empirical sample count or cite measurements. "
            f"Category={category}; definition={subtype}.")
        result=model.ask_json(prompt)
        dims=result.get("median_dimensions_m") or {};sigmas=result.get("log_sigma") or {}
        parsed={}
        for axis in "LWH":
            try:mean=float(dims[axis]);sigma=float(sigmas[axis])
            except (KeyError,TypeError,ValueError):raise ValueError(f"Qwen prior missing numeric {axis} for {category}: {result}")
            if not math.isfinite(mean) or mean<=0 or not math.isfinite(sigma) or not .1<=sigma<=.8:
                raise ValueError(f"Qwen prior out of range for {category}/{axis}: mean={mean}, sigma={sigma}")
            parsed[f"{axis}_log_mu"]=math.log(mean)
            parsed[f"{axis}_log_sigma"]=sigma
        parsed.update({"qwen_elicitation_count":1,
            "source":"Qwen3-VL-4B-Instruct general-knowledge elicitation; not empirical",
            "subtype_definition":subtype,"dimension_scope_note":str(result.get("scope_note",""))[:400],
            "prior_is_empirical":False})
        priors[category]=parsed;raw[category]=result
    doc={"schema_version":"1.0","protocol":"GeoFactor_V3.1_Qwen_general_knowledge_furniture_size_priors",
        "status":"qwen_category_level_point_priors_generated","model_id":"Qwen3-VL-4B-Instruct",
        "model_path":str(model_path),"ground_truth_used":False,"office_measurements_used":False,
        "sealed_ground_truth_used":False,"priors":priors,"raw_qwen_responses":raw}
    output=out/"qwen_general_furniture_size_priors.json"
    output.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    manifest={"freeze_schema":"GeoFactor V3.1 Qwen general furniture prior library v1",
        "status":"FROZEN_QWEN_PRIOR_LIBRARY","ground_truth_used":False,
        "files":[{"path":output.name,"bytes":output.stat().st_size,"sha256":_sha256(output)}]}
    freeze=out/"QWEN_FURNITURE_PRIORS_FROZEN.json"
    freeze.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"QWEN_FURNITURE_PRIORS_FROZEN.sha256").write_text(f"{_sha256(freeze)}  {freeze.name}\n",encoding="ascii")
    return {"status":doc["status"],"out":str(out),"category_count":len(priors),
        "priors_sha256":_sha256(output),"ground_truth_used":False}


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    parser.add_argument("--log",type=Path,required=True)
    parser.add_argument("--provider-root",type=Path,default=Path.home()/"Desktop/GeoFactorABCD")
    args=parser.parse_args()
    print(json.dumps(run(args.out,args.model,args.log,args.provider_root),ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
