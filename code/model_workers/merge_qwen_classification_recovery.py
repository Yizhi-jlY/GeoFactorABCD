"""Create a new frozen Qwen scene file with individually recovered missing classes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path:Path)->str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):digest.update(block)
    return digest.hexdigest()


def _verify(path:Path)->str:
    freeze_path=path.with_suffix(path.suffix+".freeze.json")
    sidecar=path.with_suffix(path.suffix+".freeze.sha256")
    if not freeze_path.is_file() or not sidecar.is_file():
        raise RuntimeError(f"input file is not frozen: {path}")
    digest=_sha256(freeze_path)
    if sidecar.read_text(encoding="ascii").split()[0]!=digest:
        raise RuntimeError(f"freeze SHA mismatch: {path}")
    manifest=json.loads(freeze_path.read_text(encoding="utf-8"))
    for row in manifest.get("files",[]):
        source=path.parent/Path(row["path"]).name
        if not source.is_file() or source.stat().st_size!=row.get("bytes") or _sha256(source)!=row.get("sha256"):
            raise RuntimeError(f"frozen input changed: {source}")
    return digest


def merge(qwen_scene:Path,recovery:Path,out:Path)->dict[str,Any]:
    qwen_scene=qwen_scene.resolve();recovery=recovery.resolve();out=out.resolve()
    if out.exists() or out.with_suffix(out.suffix+".freeze.json").exists():
        raise FileExistsError(f"refusing to overwrite merged Qwen scene file: {out}")
    source_qwen_freeze_sha=_verify(qwen_scene);recovery_freeze_sha=_verify(recovery)
    qwen=json.loads(qwen_scene.read_text(encoding="utf-8"))
    supplement=json.loads(recovery.read_text(encoding="utf-8"))
    if qwen.get("ground_truth_used") is True or supplement.get("ground_truth_used") is True:
        raise ValueError("Qwen classification inputs declare ground-truth use")
    rows=supplement.get("classification_rows",[])
    if not isinstance(rows,list):rows=[]
    global_rows=qwen.get("object_classifications",{})
    if not isinstance(global_rows,dict):
        global_rows={str(row.get("physical_object_id")):row for row in global_rows
            if isinstance(row,dict) and row.get("physical_object_id")}
    merged={str(key):dict(value) if isinstance(value,dict) else {"category":value}
        for key,value in global_rows.items()}
    class_rows_added=[]
    per_view=qwen.get("per_view",[])
    view_by_id={str(view.get("view_id")):view for view in per_view if isinstance(view,dict)}
    for row in rows:
        oid=str(row.get("physical_object_id",""))
        if not oid or not row.get("category"):continue
        subtype=str(row.get("subtype") or row["category"]).strip()
        if not subtype or subtype.lower() in {"unknown","other"}:subtype=str(row["category"])
        merged[oid]={"physical_object_id":oid,"category":row["category"],
            "subtype":subtype,"confidence":row.get("confidence",0.0),
            "rationale":row.get("rationale",""),"supporting_views":[row.get("view_id")],
            "source":"single-object base-Qwen classification recovery"}
        class_rows_added.append(oid)
        view=view_by_id.get(str(row.get("view_id")))
        if view is not None:
            view.setdefault("object_classifications",[]).append({
                "physical_object_id":oid,"category":row["category"],
                "subtype":subtype,
                "confidence":row.get("confidence",0.0),"rationale":row.get("rationale",""),
                "view_id":row.get("view_id"),"observation_id":row.get("observation_id"),
                "source":"single-object base-Qwen classification recovery"})
    qwen["object_classifications"]=merged
    qwen["classification_recovery"]={"source_file_sha256":_sha256(recovery),
        "freeze_sha256":recovery_freeze_sha,"recovered_physical_object_ids":class_rows_added,
        "ground_truth_used":False}
    qwen["classification_coverage"]={"classified_unique_object_count":len(merged),
        "recovered_object_count":len(class_rows_added),"missing_ids_after_recovery":
            sorted(set(map(str,supplement.get("missing_ids",[])))-set(class_rows_added))}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(qwen,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze={"freeze_schema":"Qwen V3 scene output with classification recovery v1",
        "files":[{"path":out.name,"bytes":out.stat().st_size,"sha256":_sha256(out)}],
        "input_freeze_sha256":{"qwen_scene":source_qwen_freeze_sha,"classification_recovery":recovery_freeze_sha},
        "ground_truth_used":False}
    freeze_path=out.with_suffix(out.suffix+".freeze.json")
    freeze_path.write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    freeze_sha=_sha256(freeze_path)
    out.with_suffix(out.suffix+".freeze.sha256").write_text(
        f"{freeze_sha}  {freeze_path.name}\n",encoding="ascii")
    return {"status":"QWEN_CLASSIFICATION_RECOVERY_MERGED_AND_FROZEN",
        "output":str(out),"freeze_sha256":freeze_sha,"classified_unique_object_count":len(merged),
        "recovered_physical_object_ids":class_rows_added,
        "ground_truth_used":False}


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-scene",type=Path,required=True)
    parser.add_argument("--recovery",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(merge(args.qwen_scene,args.recovery,args.out),ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
