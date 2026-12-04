"""Freeze V2.1 blind prediction artifacts before starting the external evaluator."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def freeze(root: Path) -> dict:
    root=root.resolve()
    manifest_path=root/"FINAL_PREDICTIONS_FROZEN.json"
    if manifest_path.exists() or (root/"FINAL_PREDICTIONS_FROZEN.sha256").exists():
        raise FileExistsError("V2.1 prediction freeze already exists; never overwrite it")
    if (root/"sealed_ground_truth").exists() or (root/"evaluation_report").exists():
        raise RuntimeError("sealed data/evaluation outputs must be outside inference before the freeze")
    required=[
        "predictions.json","furniture_dimensions.csv","room_reconstruction.json","camera_poses.json",
        "camera_pose_refinement.json","camera_trajectory.csv","instance_associations.json",
        "instance_associations_table.csv","object_uniqueness_report.json","merged_object_map.json",
        "association_conflicts.csv","category_id_map.json","room_cloud_rgb.ply","room_cloud_aux.npz",
        "scale_estimate.json","room_frame.json","chunk_alignment.json","geometry.npz",
        "geometry_vggt_chunk_aligned.npz","geometry_room_frame.npz","model_weights_manifest.json",
        "dimension_annotations.json","scene.glb","inference_config.yaml","blind_input_manifest.json",
        "blind_input_manifest.sha256","normalized_inputs_manifest.json","feature_pair_tracks.csv",
        "feature_pair_summary.csv","feature_tracks.csv","inference_image_list.csv","video_keyframes.json",
        "vggt_chunk_plan.json","gpu_scheduler_audit.json","inference_log.json",
        "REVIEW/v2_1_input_boundary_manifest.json","REVIEW/camera_coordinate_audit.json",
        "REVIEW/instance_uniqueness_report.md","REVIEW/projection_fix_report.md",
        "REVIEW/pose_refinement_experiment.md","REVIEW/v2_1_projection_audit.json",
        "REVIEW/blind_input_verification.json","projection_probe/projection_pair_probe.csv",
        "projection_probe/projection_pair_probe_summary.json",
        "projection_probe_retry/projection_pair_probe.csv","projection_probe_retry/projection_pair_probe_summary.json"]
    missing=[x for x in required if not (root/x).is_file()]
    if missing:raise RuntimeError(f"cannot freeze incomplete V2.1 results: {missing}")
    pred=json.loads((root/"predictions.json").read_text(encoding="utf-8"))
    assoc=json.loads((root/"instance_associations.json").read_text(encoding="utf-8"))
    if pred.get("ground_truth_used") is not False or assoc.get("ground_truth_used") is not False:
        raise RuntimeError("V2.1 prediction/associations must record ground_truth_used=false")
    if len({o["physical_object_id"] for o in pred.get("objects",[])})!=len(pred.get("objects",[])):
        raise RuntimeError("physical_object_id values are not unique in predictions.json")
    if len({x["observation_id"] for x in assoc.get("observation_associations",[])})!=len(assoc.get("observation_associations",[])):
        raise RuntimeError("duplicate observation_id entries in associations")

    for log_path in (root/"inference_log.json",root/"inference_runs"/"run_001"/"run.json"):
        if not log_path.is_file():
            continue
        log=json.loads(log_path.read_text(encoding="utf-8"))
        log["status"]="PREDICTIONS_FROZEN"
        log.setdefault("stages",{})["freeze_predictions_v2_1"]={"status":"DONE",
            "ended_utc":datetime.now(timezone.utc).isoformat(),"manifest":"FINAL_PREDICTIONS_FROZEN.json"}
        log_path.write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding="utf-8")

    paths=[root/x for x in required]
    for name in ("protocols","annotated","inference_runs"):
        folder=root/name
        if folder.is_dir():paths.extend(sorted(p for p in folder.rglob("*") if p.is_file()))
    paths=sorted(set(paths))
    entries=[{"relative_path":p.relative_to(root).as_posix(),"bytes":p.stat().st_size,"sha256":sha256(p)} for p in paths]
    try:
        commit=subprocess.run(["git","-C",str(root),"rev-parse","HEAD"],check=True,capture_output=True,text=True).stdout.strip()
    except Exception:commit=None
    frozen={"freeze_schema":"GeoFactor OfficeBlind V2.1 frozen predictions v1",
        "frozen_at_utc":datetime.now(timezone.utc).isoformat(),"code_git_commit":commit,
        "baseline_v2_freeze_sha256":sha256(root/"baseline_v2"/"FINAL_PREDICTIONS_FROZEN.json"),
        "inference_config_sha256":sha256(root/"inference_config.yaml"),
        "blind_input_manifest_sha256":sha256(root/"blind_input_manifest.json"),
        "model_weights_manifest_sha256":sha256(root/"model_weights_manifest.json"),
        "random_seed":42,"ground_truth_used_for_inference":False,
        "sealed_ground_truth_mounted_to_inference":False,
        "unique_physical_object_count":len(pred.get("objects",[])),
        "observation_count":len(assoc.get("observation_associations",[])),
        "prediction_files":entries,"n_prediction_files":len(entries)}
    manifest_path.write_text(json.dumps(frozen,ensure_ascii=False,indent=2),encoding="utf-8")
    (root/"FINAL_PREDICTIONS_FROZEN.sha256").write_text(
        f"{sha256(manifest_path)}  FINAL_PREDICTIONS_FROZEN.json\n",encoding="ascii")
    for p in paths:
        try:os.chmod(p,p.stat().st_mode & ~(stat.S_IWUSR|stat.S_IWGRP|stat.S_IWOTH))
        except OSError:pass
    return frozen


def main()->int:
    parser=argparse.ArgumentParser();parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args();m=freeze(args.root)
    print(json.dumps({"status":"PREDICTIONS_FROZEN","n_prediction_files":m["n_prediction_files"],
                      "unique_objects":m["unique_physical_object_count"],"code_commit":m["code_git_commit"]}))
    return 0

if __name__=="__main__":raise SystemExit(main())
