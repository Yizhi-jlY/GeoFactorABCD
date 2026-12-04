from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
from datetime import datetime, timezone
from pathlib import Path


LOG_RELATIVE_PATH = "inference_runs/run_001/logs/freeze_predictions.log"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _writable(path: Path) -> None:
    os.chmod(path, path.stat().st_mode | stat.S_IWUSR)


def _readonly(path: Path) -> None:
    os.chmod(path, path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def repair(case_root: Path) -> dict:
    manifest_path = case_root / "FINAL_PREDICTIONS_FROZEN.json"
    checksum_path = case_root / "FINAL_PREDICTIONS_FROZEN.sha256"
    if not manifest_path.is_file() or not checksum_path.is_file():
        raise FileNotFoundError(f"root freeze files missing for {case_root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_manifest_sha = checksum_path.read_text(encoding="ascii").split()[0]
    if sha256(manifest_path) != expected_manifest_sha:
        raise RuntimeError(f"freeze manifest checksum does not verify before repair: {case_root}")
    mismatches = []
    for item in manifest.get("prediction_files", []):
        path = case_root / item["relative_path"]
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            mismatches.append(item["relative_path"])
    unexpected = [x for x in mismatches if x != LOG_RELATIVE_PATH]
    if unexpected:
        raise RuntimeError(f"unexpected frozen prediction mismatch; no repair applied: {unexpected[:12]}")
    if not mismatches:
        return {"case_id": case_root.name, "status": "ALREADY_VALID",
                "old_sha256": expected_manifest_sha, "new_sha256": expected_manifest_sha,
                "removed_mutable_log_entry": False}
    log_path = case_root / LOG_RELATIVE_PATH
    if not log_path.is_file():
        raise FileNotFoundError(log_path)
    actual_log_hash = sha256(log_path)
    old_sha = expected_manifest_sha
    manifest["prediction_files"] = [x for x in manifest["prediction_files"]
                                    if x["relative_path"] != LOG_RELATIVE_PATH]
    manifest["n_prediction_files"] = len(manifest["prediction_files"])
    manifest["excluded_non_prediction_logs"] = sorted(set(manifest.get("excluded_non_prediction_logs", [])) |
                                                      {LOG_RELATIVE_PATH})
    manifest["freeze_integrity_repair"] = {
        "repaired_at_utc": datetime.now(timezone.utc).isoformat(),
        "reason": "freeze_predictions.log was hashed while its parent subprocess stream remained open; the log is not a prediction artifact",
        "removed_entry_relative_path": LOG_RELATIVE_PATH,
        "recorded_partial_log_sha256": next(x["sha256"] for x in json.loads(
            case_root.joinpath("FINAL_PREDICTIONS_FROZEN.json").read_text(encoding="utf-8"))["prediction_files"]
            if x["relative_path"] == LOG_RELATIVE_PATH),
        "closed_log_sha256": actual_log_hash,
        "prediction_values_modified": False,
    }
    _writable(manifest_path)
    _writable(checksum_path)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    new_sha = sha256(manifest_path)
    checksum_path.write_text(f"{new_sha}  FINAL_PREDICTIONS_FROZEN.json\n", encoding="ascii")
    _readonly(manifest_path)
    _readonly(checksum_path)
    if sha256(manifest_path) != new_sha or checksum_path.read_text(encoding="ascii").split()[0] != new_sha:
        raise RuntimeError(f"freeze manifest checksum repair did not verify: {case_root}")
    return {"case_id": case_root.name, "status": "REPAIRED_MUTABLE_FREEZE_LOG_ENTRY",
            "old_sha256": old_sha, "new_sha256": new_sha,
            "removed_mutable_log_entry": True, "prediction_values_modified": False}


def run(cases_root: Path) -> dict:
    results = []
    for case_root in sorted(p for p in cases_root.iterdir() if p.is_dir()):
        if (case_root / "FINAL_PREDICTIONS_FROZEN.json").is_file():
            results.append(repair(case_root))
    out = {"schema_version": "1.0", "created_utc": datetime.now(timezone.utc).isoformat(),
           "cases_checked": len(results),
           "cases_repaired": sum(x["status"] == "REPAIRED_MUTABLE_FREEZE_LOG_ENTRY" for x in results),
           "all_prediction_values_modified": False, "cases": results}
    (cases_root.parent / "freeze_manifest_repair.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases-root", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.cases_root)
    print(json.dumps({"cases_checked": result["cases_checked"], "cases_repaired": result["cases_repaired"],
                      "prediction_values_modified": result["all_prediction_values_modified"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
