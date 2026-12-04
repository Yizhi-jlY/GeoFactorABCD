from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

PROJECT = Path.home() / "Desktop/GeoFactorABCD"
DEFAULT_MODEL = Path.home() / "local/geofactor/models/Qwen3-VL-4B-Instruct-ebb281ec70b05090aa6165b016eac8ec08e71b17"
sys.path.insert(0, str(PROJECT))
CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
from geofactor.providers.qwen import QwenVL  # noqa: E402
from run_inference_lf2 import wait_for_gpu  # noqa: E402

PROMPT = """Read this real-estate floorplan image. Return ONLY JSON with this schema:
{
  \"visible_room_labels\": [{\"text\": \"verbatim room label\", \"area_text\": \"verbatim area label or null\"}],
  \"dimension_labels\": [{\"text\": \"verbatim digits and unit if shown\", \"orientation\": \"horizontal|vertical|unknown\", \"near_room\": \"room label if visibly adjacent, otherwise unknown\"}],
  \"north_arrow_visible\": true,
  \"uncertain_or_unreadable_labels\": []
}
Rules: transcribe only labels that are visibly printed in the plan. Do not calculate room lengths from area, do not combine segments, do not infer missing dimensions, and do not invent units. Preserve each digit exactly as seen. Use null/unknown when the label-to-room association is unclear."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_model(model_path: Path):
    attempts = [
        dict(max_new_tokens=1000, local_files_only=True, enable_thinking=False,
             max_pixels=768 * 28 * 28),
        dict(max_new_tokens=1000, local_files_only=True, max_pixels=768 * 28 * 28),
        dict(max_new_tokens=1000, local_files_only=True),
    ]
    last = None
    for kwargs in attempts:
        try:
            return QwenVL(str(model_path), **kwargs)
        except TypeError as exc:
            last = exc
    raise last


def run(images: list[tuple[str, Path]], out: Path, model_path: Path) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    model = load_model(model_path)
    records = []
    for plan_id, path in images:
        if not path.is_file():
            raise FileNotFoundError(path)
        result = model.ask_json(PROMPT, images=[path])
        record = {"floorplan_id": plan_id, "source_path": str(path.resolve()),
                  "source_sha256": sha256(path), "qwen_model_path": str(model_path),
                  "extraction_method": "Qwen3-VL visible-text transcription proposal; not accepted without plan-image verification",
                  "transcription": result}
        (out / f"{plan_id}_qwen_transcription.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        records.append(record)
        print(f"floorplan OCR proposal completed: {plan_id}", flush=True)
    return {"status": "QWEN_FLOORPLAN_TRANSCRIPTION_PROPOSALS_READY",
            "n_floorplans": len(records), "ground_truth_used": False,
            "room_dimensions_inferred_from_area": False, "plans": records}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-id", action="append", required=True,
                        help="repeat as PLAN_ID=IMAGE_PATH")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--min-free-mib", type=int, default=24576)
    parser.add_argument("--gpu-timeout-hours", type=float, default=8.0)
    args = parser.parse_args()
    images = []
    for value in args.plan_id:
        if "=" not in value:
            raise ValueError("each --plan-id must be PLAN_ID=IMAGE_PATH")
        plan_id, path = value.split("=", 1)
        images.append((plan_id, Path(path)))
    gpu_log = args.out.parent / "logs" / "floorplan_ocr_gpu_wait.jsonl"
    gpu_log.parent.mkdir(parents=True, exist_ok=True)
    gpu, lock = wait_for_gpu(args.min_free_mib, 100, args.gpu_timeout_hours, gpu_log)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    try:
        result = run(images, args.out, args.model)
        result["gpu"] = {"physical_index": gpu, "min_free_memory_mib": args.min_free_mib,
                         "utilization_is_hard_blocker": False, "preempt_existing_jobs": False}
        (args.out / "floorplan_qwen_ocr_summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    finally:
        import fcntl
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
    print(json.dumps({"status": result["status"], "n_floorplans": result["n_floorplans"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
