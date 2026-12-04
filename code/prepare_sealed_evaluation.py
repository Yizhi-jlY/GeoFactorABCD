"""Prepare an evaluator-only copy of sealed sources, guarded by the freeze manifest.

This script must not be run before FINAL_PREDICTIONS_FROZEN.json exists. It is never
called by the lf2 inference runner and writes outside blind_input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from zipfile import ZipFile

from evaluator import verify_frozen


def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def prepare(prediction_root:Path,archive_path:Path,sealed_root:Path)->dict:
    frozen=verify_frozen(prediction_root)
    if sealed_root.resolve().is_relative_to(prediction_root.resolve()):
        raise RuntimeError("sealed evaluator root must be outside the inference/prediction workspace")
    if not archive_path.is_file():raise FileNotFoundError(archive_path)
    if sealed_root.exists() and any(sealed_root.iterdir()):
        raise FileExistsError(f"refusing to overwrite sealed evaluator data: {sealed_root}")
    raw_out=sealed_root/"raw_measurement_sources"
    raw_out.mkdir(parents=True,exist_ok=True)
    extracted=[]
    with ZipFile(archive_path,"r") as zf:
        for info in zf.infolist():
            name=Path(info.filename).name
            is_measurement_photo=bool(re.fullmatch(r"(?:0[3-9]|1[0-9]|2[0-8])\.jpg",name,re.IGNORECASE))
            is_measurement_record=name.lower().endswith(".md")
            if not (is_measurement_photo or is_measurement_record):continue
            if Path(info.filename).is_absolute() or ".." in Path(info.filename).parts:
                raise RuntimeError(f"unsafe archive member path: {info.filename}")
            target=raw_out/name
            with zf.open(info,"r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src,dst)
            extracted.append({"archive_member_name":info.filename,"sealed_path":target.relative_to(sealed_root).as_posix(),
                              "bytes":target.stat().st_size,"sha256":sha256(target)})
    if not any(x["sealed_path"].lower().endswith(".md") for x in extracted):
        raise RuntimeError("measurement record Markdown was not found in the sealed source archive")
    manifest={"created_after_prediction_freeze":True,
              "prediction_freeze_sha256":sha256(prediction_root/"FINAL_PREDICTIONS_FROZEN.json"),
              "source_archive_path":str(archive_path),"source_archive_sha256":sha256(archive_path),
              "extracted_measurement_source_count":len(extracted),"files":extracted,
              "purpose":"independent evaluator only; never copy into inference_root or blind_input"}
    (sealed_root/"sealed_source_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest


def main()->int:
    ap=argparse.ArgumentParser();ap.add_argument("--predictions",type=Path,required=True)
    ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--sealed-root",type=Path,required=True)
    a=ap.parse_args();m=prepare(a.predictions,a.archive,a.sealed_root)
    print(json.dumps({"status":"SEALED_FOR_EVALUATION","n_files":m["extracted_measurement_source_count"],
                      "freeze_sha256":m["prediction_freeze_sha256"]}))
    return 0

if __name__=="__main__":raise SystemExit(main())
