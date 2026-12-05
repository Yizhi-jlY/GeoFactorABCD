"""Join frozen Qwen visibility observations into the metric-scale evidence request."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _sha256(path:Path)->str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):digest.update(block)
    return digest.hexdigest()


def _verify_qwen_bundle(path:Path)->dict[str,Any]:
    freeze_path=path.with_suffix(path.suffix+".freeze.json")
    sidecar=path.with_suffix(path.suffix+".freeze.sha256")
    if not freeze_path.is_file() or not sidecar.is_file():
        raise RuntimeError(f"Qwen input is not frozen: {path}")
    freeze_sha=_sha256(freeze_path)
    if sidecar.read_text(encoding="ascii").split()[0]!=freeze_sha:
        raise RuntimeError(f"Qwen freeze sidecar mismatch: {path}")
    manifest=json.loads(freeze_path.read_text(encoding="utf-8"))
    for item in manifest.get("files",[]):
        source=path.parent/Path(item["path"]).name
        if not source.is_file() or source.stat().st_size!=item.get("bytes") or _sha256(source)!=item.get("sha256"):
            raise RuntimeError(f"frozen Qwen artifact changed: {source}")
    return manifest


def enrich(scale_evidence_path:Path,qwen_relations_path:Path,request_path:Path,out:Path)->dict[str,Any]:
    scale_evidence_path=scale_evidence_path.resolve();qwen_relations_path=qwen_relations_path.resolve()
    request_path=request_path.resolve();out=out.resolve()
    if out.exists() or out.with_suffix(out.suffix+".freeze.json").exists():
        raise FileExistsError(f"refusing to overwrite enriched Qwen evidence: {out}")
    _verify_qwen_bundle(scale_evidence_path);_verify_qwen_bundle(qwen_relations_path)
    scale=json.loads(scale_evidence_path.read_text(encoding="utf-8"))
    qwen=json.loads(qwen_relations_path.read_text(encoding="utf-8"))
    request=json.loads(request_path.read_text(encoding="utf-8"))
    if scale.get("ground_truth_used") is True or qwen.get("ground_truth_used") is True:
        raise ValueError("Qwen evidence declares ground-truth use")
    if any(request.get(key) is True for key in (
        "sealed_ground_truth_loaded","sealed_evaluator_loaded","office_furniture_measurements_loaded",
        "office_furniture_measurements_used","furniture_tape_measurements_loaded",
        "furniture_measurement_photos_loaded")):
        raise ValueError("scale request declares a forbidden measurement/evaluator input")
    states=defaultdict(list)
    per_view=qwen.get("per_view",qwen.get("views",[]))
    if isinstance(per_view,dict):per_view=list(per_view.values())
    if not isinstance(per_view,list):per_view=[]
    for view in per_view:
        if not isinstance(view,dict):continue
        for row in view.get("object_visibility",[]):
            if not isinstance(row,dict):continue
            oid=str(row.get("physical_object_id",""))
            state=str(row.get("state","unknown")).lower()
            state={"visible":"full","unoccluded":"full","partially_visible":"partial",
                "partially_occluded":"partial","hidden":"occluded"}.get(state,state)
            if oid and state in {"full","partial","occluded","unknown"}:states[oid].append(state)
    priority={"full":3,"partial":2,"occluded":1,"unknown":0}
    visibility={oid:max(rows,key=lambda state:priority[state]) for oid,rows in states.items()}
    visibility_source={oid:"qwen_multi_view_best_observed_state" for oid in visibility}
    for row in request.get("objects",[]):
        if not isinstance(row,dict):continue
        oid=str(row.get("physical_object_id",""))
        if not oid or visibility.get(oid) not in (None,"unknown"):continue
        state=str(row.get("visibility_state","unknown")).lower()
        state={"visible":"full","unoccluded":"full","partially_visible":"partial",
            "partially_occluded":"partial","hidden":"occluded"}.get(state,state)
        if state in {"full","partial","occluded","unknown"}:
            visibility[oid]=state;visibility_source[oid]="frozen_v2_5_request_fallback"
    derived={**scale,"object_visibility_by_id":visibility,
        "visibility_evidence_provenance":{"source_qwen_relations_sha256":_sha256(qwen_relations_path),
            "source_qwen_scale_evidence_sha256":_sha256(scale_evidence_path),
            "source_scale_request_sha256":_sha256(request_path),
            "aggregation":"best observed per-view visibility state, then frozen V2.5 fallback",
            "source_by_object":visibility_source},
        "ground_truth_used":False}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(derived,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    manifest={"freeze_schema":"Qwen visibility-enriched metric scale evidence v1",
        "files":[{"path":out.name,"bytes":out.stat().st_size,"sha256":_sha256(out)}],
        "input_sha256":{"qwen_relations":_sha256(qwen_relations_path),
            "qwen_scale_evidence":_sha256(scale_evidence_path),"scale_evidence_request":_sha256(request_path)},
        "ground_truth_used":False}
    freeze_path=out.with_suffix(out.suffix+".freeze.json")
    freeze_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    digest=_sha256(freeze_path)
    out.with_suffix(out.suffix+".freeze.sha256").write_text(
        f"{digest}  {freeze_path.name}\n",encoding="ascii")
    counts={state:sum(value==state for value in visibility.values()) for state in priority}
    return {"status":"QWEN_VISIBILITY_JOINED_AND_FROZEN","output":str(out),
        "output_sha256":_sha256(out),"freeze_sha256":digest,
        "visibility_object_count":len(visibility),"visibility_state_counts":counts,
        "supporting_object_visibility":{oid:visibility.get(oid,"unknown")
            for oid in derived.get("supporting_object_ids",[])},
        "ground_truth_used":False}


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-scale-evidence",type=Path,required=True)
    parser.add_argument("--qwen-relations",type=Path,required=True)
    parser.add_argument("--scale-request",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(enrich(args.qwen_scale_evidence,args.qwen_relations,args.scale_request,args.out),
        ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
