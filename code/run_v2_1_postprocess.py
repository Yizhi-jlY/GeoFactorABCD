"""Run the V2.1 CPU-only blind post-processing stages and keep recovery logs."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "inference_runs" / "run_001"
LOGS = RUN / "logs"
BASE = ROOT / "baseline_v2"


def run_stage(name: str, command: list[str], log_path: Path) -> dict:
    if log_path.exists():
        raise FileExistsError(f"refusing to overwrite stage log: {log_path}")
    started = datetime.now(timezone.utc).isoformat()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("x", encoding="utf-8") as f:
        proc = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, text=True)
    if proc.returncode:
        raise RuntimeError(f"stage {name} failed ({proc.returncode}); see {log_path}")
    return {"status": "DONE", "command": command, "started_utc": started,
            "ended_utc": datetime.now(timezone.utc).isoformat(),
            "log": log_path.relative_to(ROOT).as_posix(), "exit_code": proc.returncode}


def run() -> dict:
    for name in ("dimension_annotations.json", "furniture_dimensions.csv", "scene.glb",
                 "instance_associations_table.csv", "inference_log.json", "FINAL_PREDICTIONS_FROZEN.json"):
        if (ROOT / name).exists():
            raise FileExistsError(f"refusing to overwrite V2.1 output: {name}")
    if (ROOT / "sealed_ground_truth").exists() or (ROOT / "evaluation_report").exists():
        raise RuntimeError("sealed Ground Truth/evaluation data must remain outside inference until freeze")

    pred = json.loads((ROOT / "predictions.json").read_text(encoding="utf-8"))
    assoc = json.loads((ROOT / "instance_associations.json").read_text(encoding="utf-8"))
    room_path = ROOT / "room_reconstruction.json"
    baseline_room = json.loads((BASE / "room_reconstruction.json").read_text(encoding="utf-8"))
    room = json.loads(room_path.read_text(encoding="utf-8"))
    room["n_physical_objects"] = len(pred.get("objects", []))
    room["n_observations"] = assoc.get("n_observations")
    room["instance_identity_model"] = "one object row per projection-supported physical component; one observation can map to only one physical_object_id"
    room["instance_uniqueness_status"] = json.loads((ROOT / "object_uniqueness_report.json").read_text(encoding="utf-8")).get("status")
    room["ground_truth_used"] = False
    room["source_v2_room_reconstruction_sha256"] = __import__("hashlib").sha256(
        (BASE / "room_reconstruction.json").read_bytes()).hexdigest()
    room_path.write_text(json.dumps(room, ensure_ascii=False, indent=2), encoding="utf-8")

    py = sys.executable
    code = ROOT / "code"
    stages = {}
    stages["furniture_dimensions"] = run_stage("furniture_dimensions",
        [py, str(code/"export_furniture_dimensions.py"), "--predictions", str(ROOT/"predictions.json"),
         "--out", str(ROOT/"furniture_dimensions.csv")], LOGS/"v2_1_furniture_dimensions.log")
    stages["association_table"] = run_stage("association_table",
        [py, str(code/"export_association_table.py"), "--associations", str(ROOT/"instance_associations.json"),
         "--image-list", str(ROOT/"inference_image_list.csv"), "--out", str(ROOT/"instance_associations_table.csv")],
         LOGS/"v2_1_association_table.log")
    sam_root = BASE/"inference_runs"/"run_001"/"model_outputs"/"sam3"
    stages["projected_dimensions"] = run_stage("projected_dimensions",
        [py, str(code/"annotate_projected_dimensions.py"), "--predictions", str(ROOT/"predictions.json"),
         "--geometry-room", str(ROOT/"geometry_room_frame.npz"), "--image-list", str(ROOT/"inference_image_list.csv"),
         "--blind-root", str(ROOT/"blind_input"), "--sam3", str(sam_root), "--scale", str(ROOT/"scale_estimate.json"),
         "--out", str(ROOT/"annotated"), "--annotations", str(ROOT/"dimension_annotations.json")],
         LOGS/"v2_1_projected_dimensions.log")
    stages["scene_glb"] = run_stage("scene_glb",
        [py, str(code/"export_scene_glb.py"), "--pointcloud", str(ROOT/"room_cloud_aux.npz"),
         "--predictions", str(ROOT/"predictions.json"), "--out", str(ROOT/"scene.glb")],
         LOGS/"v2_1_scene_glb.log")
    stages["protocols"] = run_stage("protocols",
        [py, str(code/"export_protocols.py"), "--predictions", str(ROOT/"predictions.json"),
         "--room", str(ROOT/"room_reconstruction.json"), "--cameras", str(ROOT/"camera_poses.json"),
         "--scale", str(ROOT/"scale_estimate.json"), "--room-cloud", str(ROOT/"room_cloud_aux.npz"),
         "--out", str(ROOT/"protocols")], LOGS/"v2_1_protocols.log")

    metadata = {"run_id":"run_001","case_id":"office_blind_v2_1",
        "started_utc":datetime.now(timezone.utc).isoformat(),
        "status":"V2_1_POSTPROCESS_READY_FOR_FREEZE",
        "code_git_commit":None,
        "data_boundary":"blind_input plus V2 frozen blind artifacts only; no sealed GT mounted",
        "baseline_v2_freeze_manifest_sha256":__import__("hashlib").sha256((BASE/"FINAL_PREDICTIONS_FROZEN.json").read_bytes()).hexdigest(),
        "blind_input_manifest_sha256":__import__("hashlib").sha256((ROOT/"blind_input_manifest.json").read_bytes()).hexdigest(),
        "ground_truth_used":False,"sealed_ground_truth_mounted":False,
        "models":{"qwen3_vl":"REUSED_FROZEN_V2_OUTPUTS","sam3":"REUSED_FROZEN_V2_OUTPUTS",
                   "unidepth_v2":"REUSED_FROZEN_V2_OUTPUTS","vggt":"REUSED_FROZEN_V2_OUTPUTS",
                   "qwen35_auxiliary":"NOT_AVAILABLE_IN_BASELINE"},
        "gpu_forward_requested":False,"gpu_scheduler_audit":"gpu_scheduler_audit.json",
        "stages":stages,"instance_counts":{"baseline_v2":50,"v2_1_unique":len(pred.get("objects",[])),
                                              "observations":assoc.get("n_observations")},
        "ended_utc":datetime.now(timezone.utc).isoformat()}
    (RUN/"run.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    if (ROOT/"inference_log.json").exists(): raise FileExistsError(ROOT/"inference_log.json")
    (ROOT/"inference_log.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    return metadata


if __name__=="__main__":
    result=run()
    print(json.dumps({"status":result["status"],"stages":list(result["stages"]),
                      "n_objects":result["instance_counts"]["v2_1_unique"],
                      "gpu_forward_requested":result["gpu_forward_requested"]},ensure_ascii=False))
