"""Package the runnable V2 system while excluding sealed raw Ground Truth sources."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path


STORED={".jpg",".jpeg",".png",".mp4",".npz",".ply",".glb",".zip"}


def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def package(root:Path,out_path:Path)->dict:
    required=["FINAL_PREDICTIONS_FROZEN.json","predictions.json","furniture_dimensions.csv",
              "room_reconstruction.json","camera_poses.json","instance_associations.json",
              "dimension_annotations.json","room_cloud_rgb.ply","scene.glb","viewer.html",
              "viewer_server.html","open_viewer_file.cmd","VIEWER_START_HERE.md",
              "REVIEW/viewer_open_validation.json","REVIEW/viewer_file_open_standalone.png",
              "report.md","REVIEW/INDEX.md",
              "evaluation_report/evaluation_report.json"]
    missing=[x for x in required if not (root/x).is_file()]
    if missing:raise RuntimeError(f"cannot package incomplete office V2 run: {missing}")
    frozen=json.loads((root/"FINAL_PREDICTIONS_FROZEN.json").read_text(encoding="utf-8"))
    if not frozen.get("prediction_files"):raise RuntimeError("frozen prediction manifest is empty")
    rel_files=[]
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        rel=p.relative_to(root).as_posix()
        if rel.startswith("deliverables/"):continue
        if rel.startswith("REVIEW/viewer_local_first_attempt_") or rel.startswith("REVIEW/viewer_local_direct_"):
            continue
        if rel.startswith("sealed_ground_truth/") and rel!="sealed_ground_truth/README.txt":continue
        if "/raw_measurement_sources/" in rel or rel.startswith("raw_measurement_sources/"):continue
        if "__pycache__" in p.parts or p.suffix==".pyc":continue
        rel_files.append((p,rel))
    out_path.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out_path,"w",allowZip64=True) as zf:
        for p,rel in rel_files:
            comp=zipfile.ZIP_STORED if p.suffix.lower() in STORED else zipfile.ZIP_DEFLATED
            zf.write(p,arcname=rel,compress_type=comp)
    with zipfile.ZipFile(out_path,"r") as zf:
        bad=zf.testzip()
        if bad:raise RuntimeError(f"ZIP CRC test failed at {bad}")
        names=zf.namelist()
        forbidden=[n for n in names if n.startswith("sealed_ground_truth/") and n!="sealed_ground_truth/README.txt"]
        if forbidden:raise RuntimeError(f"sealed files leaked into package: {forbidden[:5]}")
    entries=[{"path":rel,"bytes":p.stat().st_size,"sha256":sha256(p)} for p,rel in rel_files]
    manifest={"created_utc":datetime.now(timezone.utc).isoformat(),
              "archive":str(out_path),"archive_bytes":out_path.stat().st_size,
              "archive_sha256":sha256(out_path),"file_count":len(entries),
              "crc_test":"passed","sealed_raw_ground_truth_included":False,
              "prediction_freeze_sha256":sha256(root/"FINAL_PREDICTIONS_FROZEN.json"),
              "files":entries}
    manifest_path=out_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest


def main()->int:
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    m=package(a.root,a.out)
    print(json.dumps({"archive":m["archive"],"bytes":m["archive_bytes"],
                      "file_count":m["file_count"],"crc_test":m["crc_test"]},ensure_ascii=False))
    return 0

if __name__=="__main__":raise SystemExit(main())
