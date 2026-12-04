from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import tarfile
from datetime import datetime, timezone
from pathlib import Path


ALLOWED_CASE_FILES = {"FINAL_PREDICTIONS_FROZEN.json", "FINAL_PREDICTIONS_FROZEN.sha256"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def apply(patch_tar: Path, output_root: Path, expected_sha256: str | None = None) -> dict:
    patch_tar = patch_tar.resolve()
    output_root = output_root.resolve()
    tar_sha = sha256(patch_tar)
    if expected_sha256 and tar_sha.lower() != expected_sha256.lower():
        raise RuntimeError("freeze patch archive SHA-256 does not match the recorded remote hash")
    written = []
    with tarfile.open(patch_tar, "r") as archive:
        members = archive.getmembers()
        for member in members:
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise RuntimeError(f"unsafe path in freeze patch: {member.name}")
            if member.name == "freeze_manifest_repair.json":
                target = output_root / member.name
            elif len(path.parts) == 3 and path.parts[0] == "cases" and path.parts[2] in ALLOWED_CASE_FILES:
                target = output_root / Path(*path.parts)
            else:
                raise RuntimeError(f"unexpected file in freeze patch: {member.name}")
            resolved = target.resolve()
            if output_root not in resolved.parents:
                raise RuntimeError(f"freeze patch target escapes result folder: {target}")
            data = archive.extractfile(member).read()
            if member.name != "freeze_manifest_repair.json" and not target.is_file():
                raise FileNotFoundError(f"expected frozen manifest already present: {target}")
            if target.exists():
                os.chmod(target, target.stat().st_mode | stat.S_IWUSR)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            if member.name != "freeze_manifest_repair.json":
                os.chmod(target, target.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
            written.append(member.name)
    checked_case_ids = []
    for manifest_path in sorted((output_root / "cases").glob("*/FINAL_PREDICTIONS_FROZEN.json")):
        checksum_path = manifest_path.with_name("FINAL_PREDICTIONS_FROZEN.sha256")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = checksum_path.read_text(encoding="ascii").split()[0]
        if sha256(manifest_path) != expected:
            raise RuntimeError(f"repaired freeze checksum invalid: {manifest_path}")
        if "inference_runs/run_001/logs/freeze_predictions.log" in {
                x["relative_path"] for x in manifest.get("prediction_files", [])}:
            raise RuntimeError(f"mutable freeze log remains in prediction list: {manifest_path}")
        checked_case_ids.append(manifest_path.parent.name)
    result = {"schema_version": "1.0", "applied_at_utc": datetime.now(timezone.utc).isoformat(),
              "patch_tar_sha256": tar_sha, "files_written": written,
              "case_freeze_manifests_checked": len(checked_case_ids),
              "case_ids": checked_case_ids, "prediction_values_modified": False}
    out = output_root / "freeze_manifest_patch_applied.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch-tar", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-sha256", default=None)
    args = parser.parse_args()
    result = apply(args.patch_tar, args.output_root, args.expected_sha256)
    print(json.dumps({"manifests_checked": result["case_freeze_manifests_checked"],
                      "patch_sha256": result["patch_tar_sha256"],
                      "prediction_values_modified": result["prediction_values_modified"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
