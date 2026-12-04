from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SHARED_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = SHARED_ROOT / "code"
PYTHON = Path.home() / "local" / "geofactor" / "venv" / "bin" / "python"


def _run_stage(name: str, command: list[str], cwd: Path, log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{name}.log"
    print(f"START {name}; log={log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        proc = subprocess.run(command, cwd=cwd, env={**os.environ, "PYTHONUNBUFFERED": "1"},
                              stdout=stream, stderr=subprocess.STDOUT, text=True)
    if proc.returncode:
        raise RuntimeError(f"stage {name} failed with exit code {proc.returncode}; see {log}")
    print(f"DONE {name}", flush=True)


def run(batch_root: Path, case_ids: list[str] | None = None,
        gpu_timeout_hours: float = 8.0, min_free_mib: int = 24576) -> dict:
    batch_root = batch_root.resolve()
    previous_summary = batch_root / "batch_run_summary.json"
    if previous_summary.is_file():
        attempts = batch_root / "batch_attempts"
        attempts.mkdir(exist_ok=True)
        attempt_copy = attempts / f"batch_run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.json"
        shutil.copy2(previous_summary, attempt_copy)
    if not PYTHON.is_file():
        raise FileNotFoundError(PYTHON)
    inventory_path = batch_root / "batch_inventory_manifest.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    selected = [x for x in inventory["cases"] if case_ids is None or x["case_id"] in case_ids]
    unknown = sorted(set(case_ids or []) - {x["case_id"] for x in inventory["cases"]})
    if unknown:
        raise ValueError(f"unknown case IDs: {unknown}")
    results = []
    logs_root = batch_root / "batch_logs"
    for index, case in enumerate(selected, 1):
        case_root = batch_root / case["case_root"]
        case_log = logs_root / case["case_id"]
        print(f"[{index}/{len(selected)}] Preparing {case['case_id']} ({case['n_inference_images']} images)", flush=True)
        case_code = case_root / "code"
        if case_code.exists() or case_code.is_symlink():
            if not case_code.is_symlink() or case_code.resolve() != CODE_ROOT.resolve():
                raise FileExistsError(f"case code path already exists and is not the shared V2.5 link: {case_code}")
        else:
            case_code.symlink_to(CODE_ROOT, target_is_directory=True)
        result = {"case_id": case["case_id"], "started_utc": datetime.now(timezone.utc).isoformat(),
                  "status": "RUNNING", "n_inference_images": case["n_inference_images"],
                  "anchor_status": case.get("anchor_status")}
        try:
            plan_path = case_root / "vggt_chunk_plan.json"
            feature_paths = [case_root / "feature_pair_summary.csv", case_root / "feature_pair_tracks.csv"]
            reusable = all(p.is_file() for p in [*feature_paths, plan_path])
            if reusable:
                plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
                reusable = int(plan_doc.get("n_unique_observations", -1)) == int(case["n_inference_images"])
            if not reusable:
                _run_stage("feature_pairs", [str(PYTHON), str(CODE_ROOT / "test_dataset_batch" / "feature_pairs_batch.py"),
                                               "--image-list", str(case_root / "inference_image_list.csv"),
                                               "--blind-root", str(case_root / "blind_input"),
                                               "--summary", str(feature_paths[0]),
                                               "--tracks", str(feature_paths[1])], case_root, case_log)
                _run_stage("chunk_plan", [str(PYTHON), str(CODE_ROOT / "test_dataset_batch" / "build_chunk_plan_batch.py"),
                                           "--image-list", str(case_root / "inference_image_list.csv"),
                                           "--out", str(plan_path)], case_root, case_log)
            else:
                result["feature_and_chunk_preflight_reused"] = True
            _run_stage("v25_inference", [str(PYTHON), str(CODE_ROOT / "run_inference_lf2.py"),
                                          "--v2-root", str(case_root),
                                          "--gpu-timeout-hours", str(gpu_timeout_hours),
                                          "--min-free-mib", str(min_free_mib),
                                          "--max-utilization", "100"], case_root, case_log)
            _run_stage("v25_metric_and_viewer", [str(PYTHON), str(CODE_ROOT / "test_dataset_batch" / "finish_case_v25.py"),
                                                 "--case-root", str(case_root),
                                                 "--shared-root", str(batch_root)], case_root, case_log)
            result["status"] = "COMPLETED"
            result["case_result"] = str(case_root / "runs" / f"v25_metric_{case['case_id']}" / "case_result.json")
            if Path(result["case_result"]).is_file():
                result.update(json.loads(Path(result["case_result"]).read_text(encoding="utf-8")))
        except Exception as exc:
            result["status"] = "FAILED"
            result["error"] = str(exc)
            result["log_dir"] = str(case_log)
        result["ended_utc"] = datetime.now(timezone.utc).isoformat()
        results.append(result)
        progress_path = batch_root / "batch_run_progress.json"
        progress = {"schema_version": "1.0", "batch_root": str(batch_root),
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                    "completed_or_failed_cases": len(results), "total_cases": len(selected),
                    "cases": results}
        progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"case_id": result["case_id"], "status": result["status"],
                          "scale_status": result.get("scale_status"), "error": result.get("error")},
                         ensure_ascii=False), flush=True)
    summary = {"schema_version": "1.0", "project": "OfficeBlind V2.5 test-dataset batch",
               "created_utc": datetime.now(timezone.utc).isoformat(),
               "n_cases": len(results), "n_completed": sum(x["status"] == "COMPLETED" for x in results),
               "n_failed": sum(x["status"] == "FAILED" for x in results),
               "gpu_policy": {"minimum_free_vram_mib": min_free_mib,
                              "utilization_is_hard_blocker": False,
                              "preempt_existing_jobs": False},
               "evaluator_run": False, "ground_truth_used": False, "cases": results}
    (batch_root / "batch_run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                        encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-root", type=Path, default=SHARED_ROOT)
    parser.add_argument("--case-id", action="append", default=None)
    parser.add_argument("--gpu-timeout-hours", type=float, default=8.0)
    parser.add_argument("--min-free-mib", type=int, default=24576)
    args = parser.parse_args()
    summary = run(args.batch_root, args.case_id, args.gpu_timeout_hours, args.min_free_mib)
    print(json.dumps({"n_cases": summary["n_cases"], "n_completed": summary["n_completed"],
                      "n_failed": summary["n_failed"]}, ensure_ascii=False))
    return 1 if summary["n_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
