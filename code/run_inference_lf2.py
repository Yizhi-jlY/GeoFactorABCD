"""Run blind-only model inference on lf2; admit by free VRAM and never preempt jobs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hash_tree(paths: list[Path], out: Path) -> dict:
    files = []
    for root in paths:
        if not root.exists():
            files.append({"path": str(root), "status": "missing"})
            continue
        candidates = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for i, p in enumerate(candidates, 1):
            files.append({"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)})
            if i % 20 == 0:
                print(f"hashed {root}: {i}/{len(candidates)}", flush=True)
    result = {"files": files, "n_files": sum("sha256" in x for x in files),
              "policy": "model weight file SHA-256; no Ground Truth paths accessed"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["manifest_sha256"] = sha256(out)
    return result


def gpu_snapshot() -> list[dict]:
    p = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free",
                        "--format=csv,noheader,nounits"], check=True, capture_output=True,
                       text=True, timeout=20)
    rows = []
    for line in p.stdout.splitlines():
        cols = [x.strip() for x in line.split(",")]
        if len(cols) == 3:
            rows.append({"index": int(cols[0]), "utilization_percent": int(cols[1]),
                         "free_mib": int(cols[2])})
    return rows


def wait_for_gpu(min_free_mib: int, max_util: int, timeout_hours: float,
                 log_path: Path) -> tuple[int, object]:
    deadline = time.time() + timeout_hours * 3600
    lock_path=Path("/tmp/roomintel_gpu.lock")
    import fcntl
    while time.time() < deadline:
        rows = gpu_snapshot()
        # V2.5 follows the vram-first project policy: utilization is recorded but
        # does not block a run when the required free memory is available.
        ready = [r for r in rows if r["free_mib"] >= min_free_mib]
        acquired_lock=None;chosen=None;lock_status="not_attempted"
        if ready:
            acquired_lock=lock_path.open("a+")
            try:
                fcntl.flock(acquired_lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                lock_status="acquired"
                # Reserve the shared RoomIntel GPU queue lock, then recheck the card.
                rows_after=gpu_snapshot()
                ready_after=[r for r in rows_after if r["free_mib"]>=min_free_mib]
                if ready_after:
                    chosen=max(ready_after,key=lambda r:r["free_mib"])["index"]
                    rows=rows_after;ready=ready_after
                else:
                    lock_status="released_after_gpu_became_busy"
                    fcntl.flock(acquired_lock.fileno(),fcntl.LOCK_UN);acquired_lock.close();acquired_lock=None
            except BlockingIOError:
                lock_status="shared_roomintel_gpu_lock_busy"
                acquired_lock.close();acquired_lock=None
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time_utc": datetime.now(timezone.utc).isoformat(),
                                "gpu_snapshot": rows, "ready": ready,
                                "shared_lock":str(lock_path),"shared_lock_status":lock_status}, ensure_ascii=False) + "\n")
        if chosen is not None and acquired_lock is not None:
            return chosen,acquired_lock
        print(f"No shared GPU with >= {min_free_mib} MiB free VRAM; lock={lock_status}; current={rows}; retry in 60s", flush=True)
        time.sleep(60)
    raise TimeoutError("no suitable idle GPU became available before timeout")


def run_logged(name: str, cmd: list[str], env: dict, log_dir: Path, metadata: dict) -> None:
    log_path = log_dir / f"{name}.log"
    metadata.setdefault("stages", {})[name] = {"status": "RUNNING", "command": cmd,
                                               "started_utc": datetime.now(timezone.utc).isoformat(),
                                               "log": str(log_path)}
    metadata_path = log_dir.parent / "run.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    with log_path.open("w", encoding="utf-8") as f:
        p = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, text=True)
    stage = metadata["stages"][name]
    stage["status"] = "DONE" if p.returncode == 0 else "FAILED"
    stage["exit_code"] = p.returncode
    stage["ended_utc"] = datetime.now(timezone.utc).isoformat()
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    if p.returncode != 0:
        raise RuntimeError(f"stage {name} failed ({p.returncode}); see {log_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-root", type=Path, required=True)
    ap.add_argument("--gpu-timeout-hours", type=float, default=8.0)
    ap.add_argument("--min-free-mib", type=int, default=24576,
                    help="minimum free VRAM; default is the V2.5 Qwen3-VL 4B admission threshold")
    ap.add_argument("--max-utilization", type=int, default=100,
                    help="legacy telemetry field only; utilization no longer blocks when free VRAM passes")
    args = ap.parse_args()
    root = args.v2_root.resolve()
    blind = root / "blind_input"
    code = root / "code"
    if not blind.is_dir():
        raise SystemExit("blind_input directory missing")
    if any("sealed" in p.name.lower() or "ground_truth" in p.name.lower() for p in blind.rglob("*")):
        raise SystemExit("refusing inference: sealed marker under blind_input")
    required = [root / "inference_config.yaml", root / "inference_image_list.csv",
                root / "vggt_chunk_plan.json", root / "feature_pair_tracks.csv"]
    if any(not p.is_file() for p in required):
        raise SystemExit("frozen inputs/config/features/chunk plan are incomplete")
    out = root / "inference_runs" / "run_001"
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing inference run: {out}")
    logs = out / "logs"; logs.mkdir(parents=True)
    work = out / "model_outputs"; work.mkdir(parents=True)
    qwen_out = work / "qwen"; sam_out = work / "sam3"; depth_out = work / "depth"
    chunks_out = work / "vggt_chunks"; recon_out = work / "reconstruction"
    qpy = Path.home() / "local/geofactor/venv/bin/python"
    spy = Path.home() / "local/geofactor/s8_repro/sam3/venv/bin/python"
    model_paths = [Path.home() / "local/geofactor/models/Qwen3-VL-4B-Instruct-ebb281ec70b05090aa6165b016eac8ec08e71b17",
                   Path.home() / "local/geofactor/s8_repro/sam3/sam3.pt",
                   Path.home() / "local/geofactor/models/components/unidepth-v2-vitb14",
                   Path.home() / "local/geofactor/models/components/VGGT-1B"]
    metadata = {"run_id": "run_001", "created_utc": datetime.now(timezone.utc).isoformat(),
                "case_id": "office_blind", "data_boundary": "blind_input only; no sealed GT path mounted",
                "config_sha256": sha256(root / "inference_config.yaml"),
                "image_list_sha256": sha256(root / "inference_image_list.csv"),
                "feature_tracks_sha256": sha256(root / "feature_pair_tracks.csv"),
                "code_commit": subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                                capture_output=True, text=True).stdout.strip() or None,
                "seed": 42, "gpu": None,
                "gpu_wait_policy":{"minimum_free_memory_mib":args.min_free_mib,
                                   "maximum_utilization_percent":args.max_utilization,
                                   "utilization_is_hard_blocker":False,
                                   "shared_lock_path":"/tmp/roomintel_gpu.lock"},
                "stages": {}}
    (out / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    with (logs / "gpu_wait.jsonl").open("w", encoding="utf-8") as f:
        f.write("")
    gpu,lock = wait_for_gpu(args.min_free_mib, args.max_utilization, args.gpu_timeout_hours,
                            logs / "gpu_wait.jsonl")
    rows=gpu_snapshot();g=next((r for r in rows if r["index"]==gpu),None)
    if not g:
        raise RuntimeError("locked GPU disappeared from nvidia-smi; no job started")
    metadata["gpu"] = {**g, "cuda_visible_devices": str(gpu)}
    model_hashes = hash_tree(model_paths, out / "model_weights_manifest.json")
    metadata["model_weights_manifest_sha256"] = model_hashes["manifest_sha256"]
    (out / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = str(gpu); env["PYTHONUNBUFFERED"] = "1"
    image_args = ["--blind-root", str(blind), "--image-list", str(root / "inference_image_list.csv")]
    qwen_out.mkdir(parents=True, exist_ok=True); sam_out.mkdir(parents=True, exist_ok=True)
    depth_out.mkdir(parents=True, exist_ok=True); chunks_out.mkdir(parents=True, exist_ok=True)
    run_logged("qwen3_vl", [str(qpy), str(code / "model_workers/qwen_worker_v2.py"), *image_args,
                             "--out", str(qwen_out), "--log", str(logs / "qwen_calls.jsonl")], env, logs, metadata)
    qwen35_candidates = [Path.home() / "local/geofactor/models/Qwen3.5-VL-4B-Instruct",
                         Path.home() / "local/geofactor/models/Qwen3.5-VL-4B"]
    qwen35_model = next((p for p in qwen35_candidates if p.is_dir()), None)
    if qwen35_model is not None:
        qwen35_out = work / "qwen35"
        qwen35_out.mkdir(parents=True, exist_ok=True)
        run_logged("qwen35_auxiliary", [str(qpy), str(code / "model_workers/qwen_worker_v2.py"),
                                       *image_args, "--out", str(qwen35_out),
                                       "--log", str(logs / "qwen35_calls.jsonl"),
                                       "--model", str(qwen35_model)], env, logs, metadata)
    else:
        metadata["stages"]["qwen35_auxiliary"] = {
            "status": "NOT_AVAILABLE", "reason": "Qwen3.5-VL weights not present in local model registry",
            "weights_searched": [str(p) for p in qwen35_candidates]}
        (out / "qwen35_status.json").write_text(
            json.dumps(metadata["stages"]["qwen35_auxiliary"], ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    run_logged("sam3", [str(spy), str(code / "model_workers/sam3_worker.py"),
                         "--images", str(blind / "normalized_images"),
                         "--qwen", str(qwen_out), "--out", str(sam_out)], env, logs, metadata)
    run_logged("unidepth_v2", [str(qpy), str(code / "model_workers/depth_worker.py"),
                               "--images", str(blind / "normalized_images"),
                               "--qwen", str(qwen_out), "--out", str(depth_out)], env, logs, metadata)
    plan = json.loads((root / "vggt_chunk_plan.json").read_text(encoding="utf-8"))
    runtime_plan = {k: v for k, v in plan.items() if k != "chunks"}
    runtime_plan["chunks"] = []
    for chunk in plan["chunks"]:
        dest = chunks_out / chunk["chunk_id"]
        dest.mkdir(parents=True)
        run_logged(f"vggt_{chunk['chunk_id']}",
                   [str(qpy), str(code / "model_workers/vggt_worker_v2.py"), *image_args,
                    "--observations", *chunk["observation_ids"], "--out", str(dest)], env, logs, metadata)
        runtime_plan["chunks"].append({**chunk, "output_dir": str(dest)})
    runtime_plan_path = out / "vggt_chunk_plan_runtime.json"
    runtime_plan_path.write_text(json.dumps(runtime_plan, ensure_ascii=False, indent=2), encoding="utf-8")
    run_logged("vggt_merge", [str(qpy), str(code / "merge_vggt_chunks.py"),
                               "--plan", str(runtime_plan_path), "--out", str(recon_out)], env, logs, metadata)
    run_logged("scene_geometry", [str(qpy), str(code / "build_scene_geometry.py"),
                                  "--geometry", str(recon_out / "geometry.npz"),
                                  "--image-list", str(root / "inference_image_list.csv"),
                                  "--depth-root", str(depth_out),
                                  "--feature-tracks", str(root / "feature_pair_tracks.csv"),
                                  "--sam3", str(sam_out), "--qwen", str(qwen_out),
                                  "--out", str(recon_out)], env, logs, metadata)
    run_logged("associate_instances", [str(qpy), str(code / "associate_instances.py"),
                                       "--geometry", str(recon_out / "geometry.npz"),
                                       "--room-frame", str(recon_out / "room_frame.json"),
                                       "--scale", str(recon_out / "scale_estimate.json"),
                                       "--camera-poses", str(recon_out / "camera_poses.json"),
                                       "--image-list", str(root / "inference_image_list.csv"),
                                       "--qwen", str(qwen_out), "--sam3", str(sam_out),
                                       "--feature-tracks", str(root / "feature_pair_tracks.csv"),
                                       "--out", str(recon_out)], env, logs, metadata)
    run_logged("furniture_dimensions_csv", [str(qpy), str(code / "export_furniture_dimensions.py"),
                                             "--predictions", str(recon_out / "predictions.json"),
                                             "--out", str(out / "furniture_dimensions.csv")], env, logs, metadata)
    run_logged("projected_annotations", [str(qpy), str(code / "annotate_projected_dimensions.py"),
                                         "--predictions", str(recon_out / "predictions.json"),
                                         "--geometry-room", str(recon_out / "geometry_room_frame.npz"),
                                         "--image-list", str(root / "inference_image_list.csv"),
                                         "--blind-root", str(blind), "--sam3", str(sam_out),
                                         "--scale", str(recon_out / "scale_estimate.json"),
                                         "--out", str(out / "annotated"),
                                         "--annotations", str(out / "dimension_annotations.json")], env, logs, metadata)
    run_logged("scene_glb", [str(qpy), str(code / "export_scene_glb.py"),
                             "--pointcloud", str(recon_out / "room_cloud_aux.npz"),
                             "--predictions", str(recon_out / "predictions.json"),
                             "--out", str(out / "scene.glb")], env, logs, metadata)
    run_logged("protocol_exports", [str(qpy), str(code / "export_protocols.py"),
                                    "--predictions", str(recon_out / "predictions.json"),
                                    "--room", str(recon_out / "room_reconstruction.json"),
                                    "--cameras", str(recon_out / "camera_poses.json"),
                                    "--scale", str(recon_out / "scale_estimate.json"),
                                    "--room-cloud", str(recon_out / "room_cloud_aux.npz"),
                                    "--out", str(out)], env, logs, metadata)
    # Publish prediction-only artifacts into the independent V2 root. No pre-existing file is replaced.
    to_copy = {"predictions.json": recon_out / "predictions.json",
               "room_reconstruction.json": recon_out / "room_reconstruction.json",
               "camera_poses.json": recon_out / "camera_poses.json",
               "camera_pose_refinement.json": recon_out / "camera_pose_refinement.json",
               "camera_trajectory.csv": recon_out / "camera_trajectory.csv",
               "instance_associations.json": recon_out / "instance_associations.json",
               "room_cloud_rgb.ply": recon_out / "room_cloud_rgb.ply",
               "scale_estimate.json": recon_out / "scale_estimate.json",
               "room_frame.json": recon_out / "room_frame.json",
               "chunk_alignment.json": recon_out / "chunk_alignment.json",
               "geometry.npz": recon_out / "geometry.npz",
               "geometry_vggt_chunk_aligned.npz": recon_out / "geometry_vggt_chunk_aligned.npz",
               "furniture_dimensions.csv": out / "furniture_dimensions.csv",
               "dimension_annotations.json": out / "dimension_annotations.json",
               "scene.glb": out / "scene.glb",
               "model_weights_manifest.json": out / "model_weights_manifest.json"}
    for name, src in to_copy.items():
        dest = root / name
        if dest.exists():
            raise FileExistsError(f"refusing to overwrite V2 artifact: {dest}")
        shutil.copy2(src, dest)
    annotated_src = out / "annotated"
    annotated_dest = root / "annotated"
    if annotated_dest.exists():
        raise FileExistsError(f"refusing to overwrite V2 annotations: {annotated_dest}")
    shutil.copytree(annotated_src, annotated_dest)
    protocols_src=out/"protocols"; protocols_dest=root/"protocols"
    if protocols_dest.exists():
        raise FileExistsError(f"refusing to overwrite protocol outputs: {protocols_dest}")
    shutil.copytree(protocols_src,protocols_dest)
    metadata["status"] = "INFERENCE_OUTPUTS_READY_FOR_FREEZE"
    metadata["ended_utc"] = datetime.now(timezone.utc).isoformat()
    (out / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "inference_log.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    if (root / "inference_log.json").exists():
        raise FileExistsError("refusing to overwrite V2 inference_log.json")
    shutil.copy2(out / "inference_log.json", root / "inference_log.json")
    freeze_cmd=[str(qpy),str(code/"freeze_predictions.py"),"--root",str(root)]
    freeze_log=logs/"freeze_predictions.log"
    with freeze_log.open("w",encoding="utf-8") as f:
        p=subprocess.run(freeze_cmd,env=env,stdout=f,stderr=subprocess.STDOUT,text=True)
    if p.returncode!=0:raise RuntimeError(f"prediction freeze failed; see {freeze_log}")
    print(f"Blind model outputs frozen: {root/'FINAL_PREDICTIONS_FROZEN.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
