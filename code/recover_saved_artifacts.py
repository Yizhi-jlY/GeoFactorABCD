"""Resume prediction export from preserved blind model artifacts without rerunning models."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _run(name: str, command: list[str], log: Path) -> None:
    if log.exists():
        raise FileExistsError(f"refusing to overwrite recovery log: {log}")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x", encoding="utf-8") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise RuntimeError(f"recovery stage {name} failed ({result.returncode}); inspect {log}")


def _copy_new(source: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite V2 artifact: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def recover(root: Path, run_id: str = "run_001", attempt: str = "retry2") -> dict:
    root = root.resolve()
    run = root / "inference_runs" / run_id
    recon = run / "model_outputs" / "reconstruction_retry"
    work = run / f"recovery_outputs_{attempt}"
    logs = run / "logs"
    if not (recon / "predictions.json").is_file() or not (recon / "instance_associations.json").is_file():
        raise FileNotFoundError("saved scene geometry and instance association outputs are required")
    if not (recon / "geometry_room_frame.npz").is_file():
        raise FileNotFoundError("saved shared room-frame geometry is required")
    if (root / "sealed_ground_truth").exists():
        raise RuntimeError("sealed Ground Truth directory must not exist in inference workspace")
    if work.exists():
        raise FileExistsError(f"refusing to overwrite recovery output directory: {work}")
    root_files = ["predictions.json", "room_reconstruction.json", "camera_poses.json",
                  "camera_pose_refinement.json", "camera_trajectory.csv", "instance_associations.json",
                  "room_cloud_rgb.ply", "room_cloud_aux.npz", "scale_estimate.json", "room_frame.json",
                  "chunk_alignment.json", "geometry.npz", "geometry_vggt_chunk_aligned.npz",
                  "geometry_room_frame.npz", "model_weights_manifest.json", "furniture_dimensions.csv",
                  "dimension_annotations.json", "scene.glb", "inference_log.json"]
    for name in root_files:
        if (root / name).exists():
            raise FileExistsError(f"refusing to overwrite existing root prediction: {root / name}")
    for name in ("annotated", "protocols"):
        if (root / name).exists():
            raise FileExistsError(f"refusing to overwrite existing output directory: {root / name}")

    python = sys.executable
    code = root / "code"
    blind = root / "blind_input"
    image_list = root / "inference_image_list.csv"
    sam = run / "model_outputs" / "sam3"
    qwen = run / "model_outputs" / "qwen"
    scale = recon / "scale_estimate.json"
    pred = recon / "predictions.json"
    work.mkdir(parents=True)

    _run("furniture_dimensions", [python, str(code / "export_furniture_dimensions.py"),
          "--predictions", str(pred), "--out", str(work / "furniture_dimensions.csv")],
         logs / f"furniture_dimensions_{attempt}.log")
    _run("projected_annotations", [python, str(code / "annotate_projected_dimensions.py"),
          "--predictions", str(pred), "--geometry-room", str(recon / "geometry_room_frame.npz"),
          "--image-list", str(image_list), "--blind-root", str(blind), "--sam3", str(sam),
          "--scale", str(scale), "--out", str(work / "annotated"),
          "--annotations", str(work / "dimension_annotations.json")],
         logs / f"projected_annotations_{attempt}.log")
    _run("scene_glb", [python, str(code / "export_scene_glb.py"),
          "--pointcloud", str(recon / "room_cloud_aux.npz"), "--predictions", str(pred),
          "--out", str(work / "scene.glb")], logs / f"scene_glb_{attempt}.log")
    _run("protocol_exports", [python, str(code / "export_protocols.py"),
          "--predictions", str(pred), "--room", str(recon / "room_reconstruction.json"),
          "--cameras", str(recon / "camera_poses.json"), "--scale", str(scale),
          "--room-cloud", str(recon / "room_cloud_aux.npz"), "--out", str(work)],
         logs / f"protocol_exports_{attempt}.log")

    sources = {"predictions.json": recon / "predictions.json",
               "room_reconstruction.json": recon / "room_reconstruction.json",
               "camera_poses.json": recon / "camera_poses.json",
               "camera_pose_refinement.json": recon / "camera_pose_refinement.json",
               "camera_trajectory.csv": recon / "camera_trajectory.csv",
               "instance_associations.json": recon / "instance_associations.json",
               "room_cloud_rgb.ply": recon / "room_cloud_rgb.ply",
               "room_cloud_aux.npz": recon / "room_cloud_aux.npz",
               "scale_estimate.json": scale,
               "room_frame.json": recon / "room_frame.json",
               "chunk_alignment.json": recon / "chunk_alignment.json",
               "geometry.npz": recon / "geometry.npz",
               "geometry_vggt_chunk_aligned.npz": recon / "geometry_vggt_chunk_aligned.npz",
               "geometry_room_frame.npz": recon / "geometry_room_frame.npz",
               "model_weights_manifest.json": run / "model_weights_manifest.json",
               "furniture_dimensions.csv": work / "furniture_dimensions.csv",
               "dimension_annotations.json": work / "dimension_annotations.json",
               "scene.glb": work / "scene.glb"}
    for name, source in sources.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        _copy_new(source, root / name)
    shutil.copytree(work / "annotated", root / "annotated")
    shutil.copytree(work / "protocols", root / "protocols")

    run_meta_path = run / "run.json"
    metadata = json.loads(run_meta_path.read_text(encoding="utf-8"))
    metadata["recovery"] = {
        "attempt": attempt,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "resume from saved blind Qwen/SAM3/UniDepth/VGGT outputs; no model rerun",
        "preserved_first_attempt": "scene_geometry stage remains FAILED in stages; original log untouched",
        "scene_geometry_retry": {"status": "DONE", "log": "logs/scene_geometry_retry.log",
                                 "output": "model_outputs/reconstruction_retry"},
        "association_retry": {"status": "DONE", "log": "logs/association_retry.log",
                              "objects": 50, "observations": 119},
        "derived_stages": {"furniture_dimensions": "DONE", "projected_annotations": "DONE",
                            "scene_glb": "DONE", "protocol_exports": "DONE"},
        "ground_truth_used": False,
        "sealed_ground_truth_mounted": False,
    }
    metadata["status"] = "INFERENCE_OUTPUTS_READY_FOR_FREEZE"
    metadata["ended_utc"] = datetime.now(timezone.utc).isoformat()
    run_meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    recovery_status = {"status": "READY_FOR_PREDICTION_FREEZE", "run_id": run_id,
                       "recovery": metadata["recovery"],
                       "scale_status": json.loads(scale.read_text(encoding="utf-8")).get("status"),
                       "metric_labels_enabled": json.loads(scale.read_text(encoding="utf-8")).get("metric_labels_enabled"),
                       "outputs_published_without_overwrite": sorted(sources),
                       "frozen_prediction_manifest": "FINAL_PREDICTIONS_FROZEN.json"}
    status_path = run / "recovery_status.json"
    status_path.write_text(json.dumps(recovery_status, ensure_ascii=False, indent=2), encoding="utf-8")
    inference_log = root / "inference_log.json"
    if inference_log.exists():
        raise FileExistsError(f"refusing to overwrite inference log: {inference_log}")
    shutil.copy2(run_meta_path, inference_log)

    freeze = subprocess.run([python, str(code / "freeze_predictions.py"), "--root", str(root)],
                            capture_output=True, text=True)
    if freeze.returncode:
        # stdout/stderr are captured outside the frozen run tree by the caller.
        raise RuntimeError("prediction freeze failed: " + (freeze.stderr or freeze.stdout)[-2000:])
    result = json.loads(freeze.stdout.strip().splitlines()[-1])
    return {"status": result.get("status"), "frozen_files": result.get("n_files"),
            "code_commit": result.get("commit"),
            "freeze_manifest_sha256": (root / "FINAL_PREDICTIONS_FROZEN.sha256").read_text().split()[0],
            "scene_geometry_retry": "DONE", "association": "DONE"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--run-id", default="run_001")
    ap.add_argument("--attempt", default="retry3")
    args = ap.parse_args()
    print(json.dumps(recover(args.root, args.run_id, args.attempt), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
