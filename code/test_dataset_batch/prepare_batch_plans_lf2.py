from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
PYTHON = Path.home() / "local" / "geofactor" / "venv" / "bin" / "python"


def run(case_ids: list[str] | None = None) -> dict:
    inventory = json.loads((ROOT / "batch_inventory_manifest.json").read_text(encoding="utf-8"))
    selected = [c for c in inventory["cases"] if case_ids is None or c["case_id"] in case_ids]
    summary = []
    for index, case in enumerate(selected, 1):
        case_root = ROOT / case["case_root"]
        feature_summary = case_root / "feature_pair_summary.csv"
        feature_tracks = case_root / "feature_pair_tracks.csv"
        chunk_plan = case_root / "vggt_chunk_plan.json"
        print(f"[{index}/{len(selected)}] Building feature graph and VGGT windows for {case['case_id']}", flush=True)
        commands = [
            [str(PYTHON), str(CODE / "test_dataset_batch" / "feature_pairs_batch.py"),
             "--image-list", str(case_root / "inference_image_list.csv"),
             "--blind-root", str(case_root / "blind_input"),
             "--summary", str(feature_summary), "--tracks", str(feature_tracks)],
            [str(PYTHON), str(CODE / "test_dataset_batch" / "build_chunk_plan_batch.py"),
             "--image-list", str(case_root / "inference_image_list.csv"), "--out", str(chunk_plan)],
        ]
        for stage, command in zip(("feature_pairs", "chunk_plan"), commands):
            log = case_root / "preflight_logs" / f"{stage}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("w", encoding="utf-8") as stream:
                proc = subprocess.run(command, cwd=case_root, stdout=stream, stderr=subprocess.STDOUT, text=True)
            if proc.returncode:
                raise RuntimeError(f"{case['case_id']} {stage} failed; see {log}")
        image_count = len(list(csv.DictReader((case_root / "inference_image_list.csv").open(
            encoding="utf-8-sig", newline=""))))
        plan = json.loads(chunk_plan.read_text(encoding="utf-8"))
        n_pairs = max(0, sum(1 for _ in csv.DictReader(feature_summary.open(encoding="utf-8-sig", newline=""))))
        if image_count != int(case["n_inference_images"]) or plan.get("n_unique_observations") != image_count:
            raise RuntimeError(f"case coverage mismatch for {case['case_id']}")
        summary.append({"case_id": case["case_id"], "status": "PREFLIGHT_READY",
                        "n_images": image_count, "n_feature_pairs": n_pairs,
                        "n_vggt_chunks": len(plan["chunks"]), "chunk_sizes": plan["chunk_sizes"]})
        print(json.dumps(summary[-1], ensure_ascii=False), flush=True)
    result = {"schema_version": "1.0", "created_utc": datetime.now(timezone.utc).isoformat(),
              "n_cases": len(summary), "n_images": sum(x["n_images"] for x in summary), "cases": summary}
    (ROOT / "batch_preflight_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                                        encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-id", action="append", default=None)
    args = parser.parse_args()
    result = run(args.case_id)
    print(json.dumps({"n_cases": result["n_cases"], "n_images": result["n_images"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
