from __future__ import annotations

import argparse
from pathlib import Path

from metric_scale.common import read_json, sha256_file, write_json


def finalize(run_root: Path) -> dict:
    run_root = run_root.resolve()
    project_root = run_root.parents[1]
    run_path = run_root / "run.json"
    record = read_json(run_path)
    files = []
    for path in sorted(run_root.rglob("*")):
        if path.is_file() and path.name != "run.json" and "__pycache__" not in path.parts:
            files.append({"relative_path": path.relative_to(project_root).as_posix(),
                          "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    source_files = sorted(list((project_root / "code").rglob("*.py"))
                          + list((project_root / "tests").rglob("*.py")))
    record["code_sha256"] = [{"path": path.relative_to(project_root).as_posix(),
                              "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                             for path in source_files if "__pycache__" not in path.parts]
    record["output_files"] = files
    record["metadata_finalized_after_postfreeze_evaluation"] = True
    write_json(run_path, record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    record = finalize(args.run_root)
    print({"status": "RUN_METADATA_FINALIZED", "output_files": len(record["output_files"]),
           "code_files": len(record["code_sha256"]), "run_id": record["run_id"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
