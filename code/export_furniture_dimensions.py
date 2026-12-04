"""Export prediction-only object dimensions; never reads Ground Truth."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def export(predictions: Path, out_csv: Path) -> int:
    data = json.loads(predictions.read_text(encoding="utf-8"))
    fields = ["physical_object_id", "room_id", "room_type", "category", "name",
              "L", "L_unit", "L_confidence", "L_uncertainty", "L_identifiability",
              "W", "W_unit", "W_confidence", "W_uncertainty", "W_identifiability",
              "H", "H_unit", "H_confidence", "H_uncertainty", "H_identifiability",
              "observed_extent_L", "observed_extent_W", "observed_extent_H",
              "center_x", "center_y", "center_z", "center_source", "yaw_rad",
              "observed_views", "geometry_model", "scale_source", "scale_confidence",
              "surface_completeness", "observation_ids"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for obj in data.get("objects", []):
            row = {"physical_object_id": obj["physical_object_id"], "room_id": obj["room_id"],
                   "room_type": obj["room_type"], "category": obj["category"], "name": obj["name"],
                   "center_source": obj.get("center_source"), "yaw_rad": obj.get("yaw_rad"),
                   "observed_views": obj.get("observed_views"),
                   "geometry_model": obj.get("geometry_model"),
                   "scale_source": obj.get("scale_source"),
                   "scale_confidence": obj.get("scale_confidence"),
                   "surface_completeness": obj.get("surface_completeness"),
                   "observation_ids": json.dumps(obj.get("observation_ids", []), ensure_ascii=False)}
            center = obj.get("center") or [None, None, None]
            row.update({"center_x": center[0], "center_y": center[1], "center_z": center[2]})
            observed = obj.get("observed_extent") or {}
            for axis in ("L", "W", "H"):
                dim = (obj.get("dimensions") or {}).get(axis) or {}
                row[axis] = dim.get("value")
                row[f"{axis}_unit"] = dim.get("unit")
                row[f"{axis}_confidence"] = dim.get("confidence")
                row[f"{axis}_uncertainty"] = dim.get("uncertainty")
                row[f"{axis}_identifiability"] = dim.get("identifiability")
                row[f"observed_extent_{axis}"] = observed.get(axis)
            w.writerow(row)
    return len(data.get("objects", []))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    print(f"rows={export(args.predictions, args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
