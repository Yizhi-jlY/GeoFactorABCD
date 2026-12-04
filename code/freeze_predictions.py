"""Freeze V2 predictions after all blind inference artefacts are complete."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def freeze(root:Path)->dict:
    frozen=root/"FINAL_PREDICTIONS_FROZEN.json"
    if frozen.exists():raise FileExistsError(f"predictions already frozen: {frozen}")
    required=["predictions.json","furniture_dimensions.csv","room_reconstruction.json",
              "camera_poses.json","instance_associations.json","dimension_annotations.json",
              "geometry.npz","room_cloud_rgb.ply","scene.glb","inference_log.json",
              "inference_config.yaml","blind_input_manifest.json","model_weights_manifest.json",
              "camera_trajectory.csv","camera_pose_refinement.json","geometry_vggt_chunk_aligned.npz",
              "scale_estimate.json","room_frame.json","chunk_alignment.json"]
    missing=[name for name in required if not (root/name).is_file()]
    if missing:raise RuntimeError(f"cannot freeze; required artefacts missing: {missing}")
    if (root/"sealed_ground_truth").exists():
        raise RuntimeError("sealed Ground Truth must not be inside the inference output root")
    pred=json.loads((root/"predictions.json").read_text(encoding="utf-8"))
    if pred.get("ground_truth_used") is not False:
        raise RuntimeError("predictions.json lacks explicit ground_truth_used=false")
    # Update stage status before hashing so the frozen log agrees with this manifest.
    for log_path in (root/"inference_log.json", root/"inference_runs"/"run_001"/"inference_log.json",
                     root/"inference_runs"/"run_001"/"run.json"):
        if log_path.is_file():
            log=json.loads(log_path.read_text(encoding="utf-8"))
            log["status"]="PREDICTIONS_FROZEN"
            log.setdefault("stages",{})["freeze_predictions"]={"status":"DONE",
                "ended_utc":datetime.now(timezone.utc).isoformat(),
                "freeze_manifest":"FINAL_PREDICTIONS_FROZEN.json"}
            log_path.write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding="utf-8")
    try:
        commit=subprocess.run(["git","-C",str(root),"rev-parse","HEAD"],check=True,capture_output=True,text=True).stdout.strip()
    except Exception:
        commit=None
    paths=[]
    for name in required:
        paths.append(root/name)
    for rel in ("protocols","annotated"):
        d=root/rel
        if d.exists():paths.extend(sorted(p for p in d.rglob("*") if p.is_file()))
    run_dir=root/"inference_runs"/"run_001"
    # The parent runner is still writing this capture file while the freeze
    # subprocess runs. It is an audit log, not a prediction artifact; hashing it
    # here can record a partial byte stream and fail verification after close.
    excluded_logs = {"logs/freeze_predictions.log"}
    if run_dir.exists():
        paths.extend(sorted(p for p in run_dir.rglob("*") if p.is_file()
                            and p.relative_to(run_dir).as_posix() not in excluded_logs))
    paths=sorted(set(paths))
    items=[{"relative_path":p.relative_to(root).as_posix(),"bytes":p.stat().st_size,"sha256":sha256(p)} for p in paths]
    content={"freeze_schema":"GeoFactor office V2 frozen predictions v1",
             "frozen_at_utc":datetime.now(timezone.utc).isoformat(),
             "code_git_commit":commit,
             "inference_config_sha256":sha256(root/"inference_config.yaml"),
             "blind_input_manifest_sha256":sha256(root/"blind_input_manifest.json"),
             "model_weights_manifest_sha256":sha256(root/"model_weights_manifest.json"),
             "random_seed":42,"ground_truth_used_for_inference":False,
             "sealed_ground_truth_mounted_to_inference":False,
             "excluded_non_prediction_logs":["inference_runs/run_001/logs/freeze_predictions.log"],
             "prediction_files":items,"n_prediction_files":len(items)}
    frozen.write_text(json.dumps(content,ensure_ascii=False,indent=2),encoding="utf-8")
    digest=sha256(frozen)
    (root/"FINAL_PREDICTIONS_FROZEN.sha256").write_text(
        f"{digest}  FINAL_PREDICTIONS_FROZEN.json\n",encoding="ascii")
    for p in paths:
        try:os.chmod(p,p.stat().st_mode & ~(stat.S_IWUSR|stat.S_IWGRP|stat.S_IWOTH))
        except OSError:pass
    return content


def main()->int:
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True);a=ap.parse_args()
    result=freeze(a.root);print(json.dumps({"status":"FROZEN","n_files":result["n_prediction_files"],
                                             "commit":result["code_git_commit"]}))
    return 0

if __name__=="__main__":raise SystemExit(main())
