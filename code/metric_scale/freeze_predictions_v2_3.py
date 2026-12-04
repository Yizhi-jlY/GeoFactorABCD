from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from metric_scale.common import read_json, sha256_file, write_json


PREDICTION_FILES = [
    "predictions_metric.json",
    "object_metric_dimensions.json",
    "object_axis_segments_metric.json",
    "furniture_dimensions.csv",
    "room_reconstruction.json",
    "instance_associations.json",
]


def freeze(root: Path) -> dict[str, Any]:
    root = root.resolve()
    manifest_path = root / "FINAL_PREDICTIONS_FROZEN.json"
    checksum_path = root / "FINAL_PREDICTIONS_FROZEN.sha256"
    if manifest_path.exists() or checksum_path.exists():
        raise FileExistsError("V2.3 predictions already frozen; refusing to replace freeze files")
    missing = [name for name in PREDICTION_FILES if not (root / name).is_file()]
    if missing:
        raise RuntimeError(f"cannot freeze; missing prediction artifacts: {missing}")
    predictions = read_json(root / "predictions_metric.json")
    associations = read_json(root / "instance_associations.json")
    if predictions.get("ground_truth_used") is not False or associations.get("ground_truth_used") is not False:
        raise RuntimeError("predictions/associations must explicitly record ground_truth_used=false")
    ids = [obj.get("physical_object_id") for obj in predictions.get("objects", [])]
    if len(ids) != len(set(ids)):
        raise RuntimeError("physical_object_id values are not unique in frozen predictions")
    entries = []
    for name in PREDICTION_FILES:
        path = root / name
        entries.append({"relative_path": name, "bytes": path.stat().st_size,
                        "sha256": sha256_file(path)})
    manifest = {"freeze_schema": "GeoFactor OfficeBlind V2.3 metric-scale predictions v1",
                "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                "ground_truth_used_for_inference": False,
                "sealed_ground_truth_mounted_to_inference": False,
                "room_dimensions_used_for_calibration": True,
                "room_dimensions_used_as_independent_accuracy_target": False,
                "unique_physical_object_count": len(ids),
                "prediction_files": entries, "n_prediction_files": len(entries),
                "evaluator_input_contract": {"furniture_dimensions.csv": "approximate estimated metres; no office furniture measurements",
                                              "room_reconstruction.json": "kept in VGGT units to exclude calibration room dimensions from room accuracy",
                                              "independent_evaluator_runs_only_after_this_freeze": True}}
    write_json(manifest_path, manifest)
    checksum = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    checksum_path.write_text(f"{checksum}  FINAL_PREDICTIONS_FROZEN.json\n", encoding="ascii")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    manifest = freeze(args.root)
    print(json.dumps({"status": "PREDICTIONS_FROZEN", "objects": manifest["unique_physical_object_count"],
                      "prediction_files": manifest["n_prediction_files"],
                      "manifest_sha256": sha256_file(args.root / "FINAL_PREDICTIONS_FROZEN.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
