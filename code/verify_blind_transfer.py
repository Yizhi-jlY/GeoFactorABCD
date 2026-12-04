"""Read-only SHA-256 audit of the blind-only transfer on lf2."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path


def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def verify(root:Path,out:Path)->dict:
    manifest=json.loads((root/"blind_input_manifest.json").read_text(encoding="utf-8"))
    blind=root/"blind_input"
    forbidden=[p.relative_to(root).as_posix() for p in blind.rglob("*")
               if "sealed" in p.name.lower() or "ground_truth" in p.name.lower()]
    expected={x["relative_path"]:x for x in manifest.get("files",[])}
    actual={p.relative_to(root).as_posix():p for p in blind.rglob("*") if p.is_file()}
    missing=sorted(set(expected)-set(actual));extra=sorted(set(actual)-set(expected));mismatch=[]
    for rel in sorted(set(expected)&set(actual)):
        item=expected[rel];p=actual[rel]
        got=sha256(p)
        if p.stat().st_size!=item["bytes"] or got.lower()!=item["sha256"].lower():
            mismatch.append({"path":rel,"expected_sha256":item["sha256"],"actual_sha256":got,
                             "expected_bytes":item["bytes"],"actual_bytes":p.stat().st_size})
    result={"checked_at_utc":datetime.now(timezone.utc).isoformat(),
            "manifest_sha256":sha256(root/"blind_input_manifest.json"),
            "expected_file_count":len(expected),"actual_file_count":len(actual),
            "missing":missing,"extra":extra,"mismatch":mismatch,
            "forbidden_sealed_paths":forbidden,
            "status":"PASS" if not (missing or extra or mismatch or forbidden) else "FAIL",
            "scope":"blind_input only; no measurement source path was opened"}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result


def main()->int:
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    r=verify(a.root,a.out);print(json.dumps({"status":r["status"],"expected":r["expected_file_count"],
                                              "actual":r["actual_file_count"],"mismatches":len(r["mismatch"]),
                                              "sealed_paths":len(r["forbidden_sealed_paths"])}))
    return 0 if r["status"]=="PASS" else 1

if __name__=="__main__":raise SystemExit(main())
