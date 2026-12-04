"""Hash every photo/video-derived file available to inference; excludes sealed GT."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def refresh(root:Path)->dict:
    blind=root/"blind_input"
    if not blind.is_dir(): raise RuntimeError("blind_input missing")
    if any("sealed" in p.name.lower() or "ground_truth" in p.name.lower() for p in blind.rglob("*")):
        raise RuntimeError("sealed marker found under blind_input")
    files=[]
    for p in sorted(x for x in blind.rglob("*") if x.is_file()):
        rel=p.relative_to(root).as_posix()
        files.append({"relative_path":rel,"bytes":p.stat().st_size,"sha256":sha256(p)})
    manifest={"task":"office_v2_blind_inference","created_date":"2026-12-03",
              "files":files,"n_files":len(files),
              "source_manifest_sha256":sha256(root/"normalized_inputs_manifest.json"),
              "video_keyframes_manifest_sha256":sha256(root/"video_keyframes.json"),
              "feature_tracks_sha256":sha256(root/"feature_tracks.csv"),
              "cross_view_feature_tracks_sha256":sha256(root/"feature_pair_tracks.csv"),
              "sealed_ground_truth_inference_access":False,
              "measurement_files_extracted":False,
              "source_archive_audit_sha256":sha256(root/"source_archive_audit.json"),
              "scope":"only normal room RGB photos, two room videos and their derived frames/normalized RGB"}
    target=root/"blind_input_manifest.json"
    target.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    digest=sha256(target)
    (root/"blind_input_manifest.sha256").write_text(f"{digest}  blind_input_manifest.json\n",encoding="ascii")
    return manifest


def main()->int:
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True);args=ap.parse_args()
    result=refresh(args.root);print(json.dumps({"n_files":result["n_files"],"sha256":sha256(args.root/"blind_input_manifest.json")}))
    return 0

if __name__=="__main__":raise SystemExit(main())
