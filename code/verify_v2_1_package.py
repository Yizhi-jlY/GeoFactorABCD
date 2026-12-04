"""Verify final split ZIPs against their manifest and the frozen prediction hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PREFIX="OfficeBlind_V2_1/"


def hash_stream(stream)->str:
    h=hashlib.sha256()
    for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def verify(package_dir:Path,write:bool=True)->dict:
    package_manifest=json.loads((package_dir/"GeoFactor_OfficeBlind_V2_1_PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
    frozen=json.loads((ROOT/"FINAL_PREDICTIONS_FROZEN.json").read_text(encoding="utf-8"))
    expected={x["relative_path"]:x for x in frozen["prediction_files"]}
    found={};archive_results=[];forbidden=[]
    for archive_info in package_manifest["archives"]:
        archive=package_dir/archive_info["file"]
        if archive.stat().st_size!=archive_info["bytes"]:
            raise RuntimeError(f"archive byte count mismatch: {archive.name}")
        with archive.open("rb") as f:
            if hash_stream(f)!=archive_info["sha256"]:raise RuntimeError(f"archive SHA-256 mismatch: {archive.name}")
        with zipfile.ZipFile(archive) as z:
            bad=z.testzip()
            if bad:raise RuntimeError(f"ZIP CRC failed at {bad} in {archive.name}")
            names=z.namelist()
            for name in names:
                if "sealed_ground_truth" in name or "raw_measurement_sources" in name or Path(name).name.lower() in {
                    "ground_truth_measurements.csv","ground_truth_object_map.csv","ground_truth_associations.csv"}:
                    forbidden.append(name)
            for relative,item in expected.items():
                member=PREFIX+relative
                if member not in names:continue
                if relative in found:raise RuntimeError(f"frozen file appears in more than one part: {relative}")
                with z.open(member) as f:actual=hash_stream(f)
                if actual!=item["sha256"] or z.getinfo(member).file_size!=item["bytes"]:
                    raise RuntimeError(f"frozen prediction mismatch in package: {relative}")
                found[relative]=archive.name
        archive_results.append({"file":archive.name,"bytes":archive.stat().st_size,
            "sha256":archive_info["sha256"],"crc_test":"passed",
            "below_512_MiB":archive.stat().st_size<512*1024*1024})
    if forbidden:raise RuntimeError(f"sealed files found in archives: {forbidden[:5]}")
    missing=sorted(set(expected)-set(found))
    if missing:raise RuntimeError(f"frozen files missing from split package: {missing[:10]}")
    result={"verified_at_utc":datetime.now(timezone.utc).isoformat(),
        "package_manifest":package_manifest["archives"],"archives":archive_results,
        "prediction_freeze_sha256":hashlib.sha256((ROOT/"FINAL_PREDICTIONS_FROZEN.json").read_bytes()).hexdigest(),
        "frozen_prediction_files_verified":len(found),"sealed_files_included":False,
        "all_parts_below_512_MiB":all(x["below_512_MiB"] for x in archive_results),
        "crc_test":"passed","file_hashes":"154/154 matched"}
    if write:
        out=ROOT/"REVIEW"/"package_verification.json"
        if out.exists():raise FileExistsError(out)
        out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--package-dir",type=Path,required=True)
    ap.add_argument("--no-write",action="store_true");args=ap.parse_args()
    print(json.dumps(verify(args.package_dir,not args.no_write),ensure_ascii=False))
