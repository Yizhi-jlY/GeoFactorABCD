"""Verify every audited V1 output file still matches its pre-V2 SHA-256."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def verify(v1_root:Path,manifest:Path,out:Path)->dict:
    rows=list(csv.DictReader(manifest.open(encoding="utf-8-sig",newline="")))
    results=[]
    for r in rows:
        p=v1_root/Path(r["relative_path"])
        found=sha256(p) if p.is_file() else None
        expected=r["sha256"].strip().lower()
        results.append({"relative_path":r["relative_path"],"expected_sha256":r["sha256"],
                        "actual_sha256":found,"match":found is not None and found.lower()==expected})
    mismatch=[x for x in results if not x["match"]]
    report={"checked_at_utc":datetime.now(timezone.utc).isoformat(),
            "v1_root":str(v1_root),"files_expected":len(rows),"files_matching":len(rows)-len(mismatch),
            "files_missing_or_changed":mismatch,"v1_outputs_unchanged":not mismatch}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return report


def main()->int:
    ap=argparse.ArgumentParser();ap.add_argument("--v1-root",type=Path,required=True)
    ap.add_argument("--manifest",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();r=verify(a.v1_root,a.manifest,a.out)
    print(json.dumps({"expected":r["files_expected"],"matching":r["files_matching"],
                      "unchanged":r["v1_outputs_unchanged"]}))
    return 0 if r["v1_outputs_unchanged"] else 1

if __name__=="__main__":raise SystemExit(main())
