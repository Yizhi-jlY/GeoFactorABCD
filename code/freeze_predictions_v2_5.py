from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PREDICTION_FILES = [
    "predictions_metric.json",
    "predictions_v2_5.json",
    "object_metric_dimensions.json",
    "object_axis_segments_metric.json",
    "furniture_dimensions.csv",
    "room_reconstruction.json",
    "instance_associations.json",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def freeze(root: Path) -> dict[str, Any]:
    root = root.resolve()
    manifest_path = root / "FINAL_PREDICTIONS_FROZEN.json"
    checksum_path = root / "FINAL_PREDICTIONS_FROZEN.sha256"
    if manifest_path.exists() or checksum_path.exists():
        raise FileExistsError("V2.5 predictions already frozen; refusing to replace freeze files")
    missing = [name for name in PREDICTION_FILES if not (root / name).is_file()]
    if missing:
        raise RuntimeError(f"cannot freeze; missing prediction artifacts: {missing}")
    prediction = json.loads((root / "predictions_metric.json").read_text(encoding="utf-8"))
    associations = json.loads((root / "instance_associations.json").read_text(encoding="utf-8"))
    if prediction.get("ground_truth_used") is not False or associations.get("ground_truth_used") is not False:
        raise RuntimeError("predictions and associations must explicitly record ground_truth_used=false")
    objects = prediction.get("objects", [])
    ids = [obj.get("physical_object_id") for obj in objects]
    if len(ids) != len(set(ids)):
        raise RuntimeError("frozen predictions need unique physical_object_id values")
    entries = [{"relative_path": name, "bytes": (root / name).stat().st_size,
                "sha256": sha256(root / name)} for name in PREDICTION_FILES]
    route = json.loads((root / "scale_route.json").read_text(encoding="utf-8"))
    manifest = {
        "freeze_schema": "GeoFactor OfficeBlind V2.5 metric-scale predictions v1",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "ground_truth_used_for_inference": False,
        "sealed_ground_truth_mounted_to_inference": False,
        "room_dimensions_used_for_calibration": True,
        "room_dimensions_used_as_independent_accuracy_target": False,
        "route": route.get("route"),
        "selected_route": route.get("selected_route", route.get("route")),
        "scale_m_per_vggt_unit": route.get("estimated_m_per_unit"),
        "scale_confidence": route.get("confidence"),
        "unique_physical_object_count": len(ids),
        "prediction_files": entries,
        "n_prediction_files": len(entries),
        "evaluator_input_contract": {
            "furniture_dimensions.csv": "approximate estimated metres; no office furniture measurements",
            "room_reconstruction.json": "kept in VGGT units to exclude calibration dimensions from room accuracy",
            "independent_evaluator_runs_only_after_this_freeze": True,
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    checksum_path.write_text(f"{sha256(manifest_path)}  FINAL_PREDICTIONS_FROZEN.json\n", encoding="ascii")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze a completed V2.5 metric prediction run.")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    manifest = freeze(args.root)
    print(json.dumps({"status": "PREDICTIONS_FROZEN", "objects": manifest["unique_physical_object_count"],
                      "prediction_files": manifest["n_prediction_files"],
                      "manifest_sha256": sha256(args.root / "FINAL_PREDICTIONS_FROZEN.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
