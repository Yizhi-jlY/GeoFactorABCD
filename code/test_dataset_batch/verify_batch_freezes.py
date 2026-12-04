from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(batch_root: Path) -> dict:
    batch_root = batch_root.resolve()
    inventory = json.loads((batch_root / "batch_inventory_manifest.json").read_text(encoding="utf-8"))
    case_results = []
    problems = []
    input_count = 0
    for case in inventory["cases"]:
        root = batch_root / case["case_root"]
        case_report = {"case_id": case["case_id"], "root_prediction_freeze": False,
                       "root_prediction_files_checked": 0, "v25_prediction_runs": [],
                       "input_images_checked": 0, "viewer_hashes_checked": 0}
        freeze_path = root / "FINAL_PREDICTIONS_FROZEN.json"
        checksum_path = root / "FINAL_PREDICTIONS_FROZEN.sha256"
        if not freeze_path.is_file() or not checksum_path.is_file():
            problems.append({"case_id": case["case_id"], "file": str(freeze_path), "reason": "root V2.1 freeze missing"})
        else:
            manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
            checksum = checksum_path.read_text(encoding="ascii").split()[0]
            if sha256(freeze_path) != checksum:
                problems.append({"case_id": case["case_id"], "file": str(freeze_path), "reason": "freeze manifest SHA mismatch"})
            for item in manifest.get("prediction_files", []):
                path = root / item["relative_path"]
                if not path.is_file() or path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
                    problems.append({"case_id": case["case_id"], "file": item["relative_path"],
                                     "reason": "root V2.1 frozen artifact mismatch"})
                case_report["root_prediction_files_checked"] += 1
            case_report["root_prediction_freeze"] = not any(x["case_id"] == case["case_id"] and
                                                              x["reason"] in {"freeze manifest SHA mismatch", "root V2.1 frozen artifact mismatch"}
                                                              for x in problems)
        input_manifest_path = root / "blind_input_manifest.json"
        if input_manifest_path.is_file():
            input_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
            for item in input_manifest.get("files", []):
                for key, digest_key in (("original_path", "source_sha256"),
                                         ("normalized_path", "normalized_sha256")):
                    rel = item.get(key)
                    if not rel:
                        continue
                    path = root / "blind_input" / rel
                    if not path.is_file() or sha256(path) != item[digest_key]:
                        problems.append({"case_id": case["case_id"], "file": rel,
                                         "reason": f"blind input {key} SHA mismatch"})
                    case_report["input_images_checked"] += 1
                    input_count += 1
        for metric_freeze in sorted(root.glob("runs/*/FINAL_PREDICTIONS_FROZEN.json")):
            run_root = metric_freeze.parent
            metric_manifest = json.loads(metric_freeze.read_text(encoding="utf-8"))
            metric_sha_file = run_root / "FINAL_PREDICTIONS_FROZEN.sha256"
            if not metric_sha_file.is_file() or sha256(metric_freeze) != metric_sha_file.read_text(encoding="ascii").split()[0]:
                problems.append({"case_id": case["case_id"], "file": str(metric_freeze),
                                 "reason": "V2.5 metric freeze SHA mismatch"})
            checked = 0
            for item in metric_manifest.get("prediction_files", []):
                path = run_root / item["relative_path"]
                if not path.is_file() or path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
                    problems.append({"case_id": case["case_id"], "file": item["relative_path"],
                                     "reason": "V2.5 metric frozen artifact mismatch"})
                checked += 1
            viewer_manifest_path = run_root / "viewer_v25_metric_manifest.json"
            if viewer_manifest_path.is_file():
                viewer_manifest = json.loads(viewer_manifest_path.read_text(encoding="utf-8"))
                viewer_path = run_root / viewer_manifest.get("viewer", "viewer_v25_metric.html")
                if not viewer_path.is_file() or sha256(viewer_path) != viewer_manifest.get("viewer_sha256"):
                    problems.append({"case_id": case["case_id"], "file": str(viewer_path),
                                     "reason": "Viewer SHA mismatch"})
                else:
                    case_report["viewer_hashes_checked"] += 1
            case_report["v25_prediction_runs"].append({"run_id": run_root.name,
                                                       "frozen_files_checked": checked,
                                                       "freeze_sha256": sha256(metric_freeze)})
        case_results.append(case_report)
        print(f"verified {case['case_id']}: root_files={case_report['root_prediction_files_checked']} inputs={case_report['input_images_checked']} metric_runs={len(case_report['v25_prediction_runs'])}", flush=True)
    result = {"schema_version": "1.0", "created_utc": datetime.now(timezone.utc).isoformat(),
              "batch_root": str(batch_root), "case_count": len(case_results),
              "input_files_checked": input_count, "all_checks_passed": not problems,
              "problems": problems, "cases": case_results,
              "sealed_ground_truth_read": False, "evaluator_run": False}
    output = batch_root / "freeze_verification.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.batch_root)
    print(json.dumps({"cases": result["case_count"], "input_files": result["input_files_checked"],
                      "all_checks_passed": result["all_checks_passed"], "problems": len(result["problems"])}, ensure_ascii=False))
    return 0 if result["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
