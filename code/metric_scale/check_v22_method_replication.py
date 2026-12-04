from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from metric_scale.common import read_json, sha256_file, write_json


def check(run_root: Path, v22_e1_predictions: Path) -> dict[str, Any]:
    run_root = run_root.resolve()
    v22_e1_predictions = v22_e1_predictions.resolve()
    current = read_json(run_root / "predictions_metric.json")
    reference = read_json(v22_e1_predictions)
    current_by_id = {x["physical_object_id"]: x for x in current.get("objects", [])}
    reference_by_id = {x["physical_object_id"]: x for x in reference.get("objects", [])}
    common_ids = sorted(set(current_by_id) & set(reference_by_id))
    diffs = []
    compared = 0
    for pid in common_ids:
        cur = current_by_id[pid].get("estimated_dimensions_m") or {}
        ref = reference_by_id[pid].get("estimated_dimensions_m") or {}
        for axis in "LWH":
            a, b = cur.get(axis), ref.get(axis)
            if a is None or b is None:
                if a != b:
                    diffs.append({"physical_object_id": pid, "axis": axis,
                                  "current_value_present": a is not None,
                                  "reference_value_present": b is not None,
                                  "absolute_difference_m": None})
                continue
            compared += 1
            diffs.append({"physical_object_id": pid, "axis": axis,
                          "current_value_present": True,
                          "reference_value_present": True,
                          "absolute_difference_m": abs(float(a) - float(b))})
    numeric = [x["absolute_difference_m"] for x in diffs if x["absolute_difference_m"] is not None]
    route = read_json(run_root / "scale_route_A_office_v22_method.json")
    presence_mismatch = any(x["absolute_difference_m"] is None for x in diffs)
    result = {"status": "method_reproduction_match" if not presence_mismatch and len(numeric) == compared and (not numeric or max(numeric) <= 1e-7) else "method_reproduction_difference",
              "method_source": "OfficeBlind_V2.2 room_anchor.solve + export_v22.object_dimensions",
              "V2.2_E1_predictions_sha256": sha256_file(v22_e1_predictions),
              "V2.3_prediction_sha256": sha256_file(run_root / "predictions_metric.json"),
              "common_physical_object_count": len(common_ids),
              "numeric_axis_comparison_count": compared,
              "axis_presence_mismatch_count": sum(1 for x in diffs if x["absolute_difference_m"] is None),
              "max_absolute_axis_difference_m": max(numeric) if numeric else None,
              "mean_absolute_axis_difference_m": sum(numeric) / len(numeric) if numeric else None,
              "scale_recomputed_from_v21_inputs_m_per_unit": route.get("estimated_m_per_unit"),
              "V2.2_saved_scale_m_per_unit": route.get("recomputed_vs_saved_V2_2_reference", {}).get("saved_reference_scale_m_per_unit"),
              "scale_computation_used_saved_V2_2_output": False,
              "used_ground_truth": False,
              "axis_differences": diffs}
    write_json(run_root / "v22_method_replication_check.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--v22-e1-predictions", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.run_root, args.v22_e1_predictions)
    print({"status": result["status"], "axes": result["numeric_axis_comparison_count"],
           "max_abs_diff_m": result["max_absolute_axis_difference_m"]})
    return 0 if result["status"] == "method_reproduction_match" else 2


if __name__ == "__main__":
    raise SystemExit(main())
