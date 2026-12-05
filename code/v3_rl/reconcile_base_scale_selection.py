"""Build a scale-evidence input using base-Qwen support selection and current frozen visibility."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

CODE_ROOT=Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:sys.path.insert(0,str(CODE_ROOT))

from metric_scale.v21_cuboid_meter import _relative_edge
from v3_rl.qwen_size_prior import FURNITURE_SIZE_PRIOR_CATEGORIES


def _sha256(path:Path)->str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):digest.update(block)
    return digest.hexdigest()


def _verify_bundle(path:Path)->str:
    freeze_path=path.with_suffix(path.suffix+".freeze.json")
    sidecar=path.with_suffix(path.suffix+".freeze.sha256")
    if not freeze_path.is_file() or not sidecar.is_file():
        raise RuntimeError(f"scale evidence is not frozen: {path}")
    freeze_sha=_sha256(freeze_path)
    if sidecar.read_text(encoding="ascii").split()[0]!=freeze_sha:
        raise RuntimeError(f"freeze checksum mismatch: {path}")
    manifest=json.loads(freeze_path.read_text(encoding="utf-8"))
    for item in manifest.get("files",[]):
        source=path.parent/Path(item["path"]).name
        if not source.is_file() or source.stat().st_size!=item.get("bytes") or _sha256(source)!=item.get("sha256"):
            raise RuntimeError(f"frozen scale evidence changed: {source}")
    return freeze_sha


def reconcile(base_scale_path:Path,current_scale_path:Path,predictions_path:Path,out:Path)->dict[str,Any]:
    base_scale_path=base_scale_path.resolve();current_scale_path=current_scale_path.resolve()
    predictions_path=predictions_path.resolve();out=out.resolve()
    if out.exists() or out.with_suffix(out.suffix+".freeze.json").exists():
        raise FileExistsError(f"refusing to overwrite reconciled scale evidence: {out}")
    base_freeze_sha=_verify_bundle(base_scale_path);current_freeze_sha=_verify_bundle(current_scale_path)
    base=json.loads(base_scale_path.read_text(encoding="utf-8"))
    current=json.loads(current_scale_path.read_text(encoding="utf-8"))
    prediction=json.loads(predictions_path.read_text(encoding="utf-8"))
    if any(doc.get("ground_truth_used") is True for doc in (base,current,prediction)):
        raise ValueError("scale evidence or prediction declares ground-truth use")
    base_priors=base.get("qwen_furniture_size_priors",{})
    if not isinstance(base_priors,dict):base_priors={}
    base_map=base.get("object_subtype_by_id",base.get("category_by_object",{}))
    if not isinstance(base_map,dict):base_map={}
    visibility=current.get("object_visibility_by_id",{})
    if not isinstance(visibility,dict):visibility={}
    predicted={str(row.get("physical_object_id")):row for row in prediction.get("objects",[])
        if isinstance(row,dict) and row.get("physical_object_id")}
    raw_support=base.get("supporting_object_ids",[])
    if not isinstance(raw_support,list):raw_support=[]
    selected=[];dropped={}
    for object_id in dict.fromkeys(str(x) for x in raw_support):
        key=str(base_map.get(object_id,""))
        prior=base_priors.get(key)
        category=str((prior or {}).get("category",""))
        state=str(visibility.get(object_id,"unknown")).lower()
        obj=predicted.get(object_id)
        if obj is None:
            dropped[object_id]="object_missing_from_current_frozen_predictions";continue
        if category not in FURNITURE_SIZE_PRIOR_CATEGORIES or not isinstance(prior,dict):
            dropped[object_id]="no_Qwen_furniture_prior_for_frozen_base_selection";continue
        if state not in {"full","partial"}:
            dropped[object_id]="current_Qwen_visibility_is_not_scale_eligible";continue
        if any(_relative_edge(obj,axis)[0] is None for axis in "LWH"):
            dropped[object_id]="current_prediction_missing_a_relative_LWH_extent";continue
        selected.append(object_id)
    derived={**current,"qwen_furniture_size_priors":base_priors,
        "object_subtype_by_id":{str(oid):str(key) for oid,key in base_map.items() if str(key) in base_priors},
        "category_by_object":{str(oid):str(key) for oid,key in base_map.items() if str(key) in base_priors},
        "supporting_object_ids":selected,
        "scale_source":("room_anchor_and_furniture_prior" if current.get("room_anchor_candidates") and selected
            else "furniture_prior" if selected else "room_anchor" if current.get("room_anchor_candidates")
            else "relative_only"),
        "support_selection_reconciliation":{"selector":"frozen base-Qwen scale selector",
            "reason":"public scene-disjoint holdout showed no furniture-selection reward gain from the LoRA adapter",
            "base_scale_evidence_freeze_sha256":base_freeze_sha,
            "current_scale_evidence_freeze_sha256":current_freeze_sha,
            "current_predictions_sha256":_sha256(predictions_path),
            "selected_object_ids":selected,"dropped_object_reasons":dropped},
        "ground_truth_used":False}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(derived,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze={"freeze_schema":"Base-Qwen support selection reconciled with current visibility v1",
        "files":[{"path":out.name,"bytes":out.stat().st_size,"sha256":_sha256(out)}],
        "input_sha256":{"base_qwen_scale_evidence_freeze":base_freeze_sha,
            "current_scale_evidence_freeze":current_freeze_sha,"current_predictions":_sha256(predictions_path)},
        "ground_truth_used":False}
    freeze_path=out.with_suffix(out.suffix+".freeze.json")
    freeze_path.write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    digest=_sha256(freeze_path)
    out.with_suffix(out.suffix+".freeze.sha256").write_text(
        f"{digest}  {freeze_path.name}\n",encoding="ascii")
    return {"status":"BASE_QWEN_SCALE_SELECTION_RECONCILED",
        "output":str(out),"supporting_object_ids":selected,
        "dropped_object_reasons":dropped,"freeze_sha256":digest,"ground_truth_used":False}


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-scale-evidence",type=Path,required=True)
    parser.add_argument("--current-scale-evidence",type=Path,required=True)
    parser.add_argument("--current-predictions",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(reconcile(args.base_scale_evidence,args.current_scale_evidence,
        args.current_predictions,args.out),ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
