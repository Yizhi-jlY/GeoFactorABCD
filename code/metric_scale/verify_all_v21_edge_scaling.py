from __future__ import annotations

import argparse
import math
from pathlib import Path

from metric_scale.common import read_json, write_json


def verify(run_root: Path, tolerance: float = 1e-10) -> dict:
    run_root = run_root.resolve()
    doc = read_json(run_root / "object_metric_dimensions.json")
    audit = read_json(run_root / "scale_application_audit.json")
    scale = float(audit["scale_m_per_vggt_unit"])
    seen = set()
    errors = []
    scaled = {axis: 0 for axis in "LWH"}
    null_edges = {axis: 0 for axis in "LWH"}
    max_error = 0.0
    for obj in doc.get("objects", []):
        pid = obj.get("physical_object_id")
        if pid in seen:
            errors.append({"physical_object_id": pid, "reason": "duplicate physical_object_id"})
        seen.add(pid)
        for axis in "LWH":
            relative = (obj.get("relative_dimensions") or {}).get(axis)
            estimate = (obj.get("estimated_dimensions_m") or {}).get(axis)
            value = relative.get("value") if relative else None
            if value is None:
                null_edges[axis] += 1
                if estimate is not None:
                    errors.append({"physical_object_id": pid, "axis": axis,
                                   "reason": "estimated value invented for a missing V2.1 relative edge"})
                continue
            expected = scale * float(value)
            if estimate is None:
                errors.append({"physical_object_id": pid, "axis": axis,
                               "reason": "available V2.1 relative edge was not scaled"})
                continue
            error = abs(float(estimate) - expected)
            max_error = max(max_error, error)
            scaled[axis] += 1
            if error > tolerance:
                errors.append({"physical_object_id": pid, "axis": axis,
                               "reason": "metric value differs from s * relative_edge",
                               "absolute_error_m": error})
    result = {"status": "PASS" if not errors else "FAIL",
              "scale_m_per_vggt_unit": scale,
              "object_count": len(seen), "scaled_edge_count": sum(scaled.values()),
              "scaled_edges_by_axis": scaled, "unavailable_edges_left_null_by_axis": null_edges,
              "max_abs_formula_error_m": max_error,
              "formula": "estimated_dimensions_m[axis] = relative_dimensions[axis].value * s for every non-null V2.1 edge",
              "no_missing_edge_filled": True,
              "metric_labels_enabled": False,
              "used_ground_truth": False,
              "errors": errors}
    write_json(run_root / "scale_application_verification.json", result)
    if errors:
        raise RuntimeError(f"all-edge scale application failed: {len(errors)} contract errors")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.run_root)
    print({"status": result["status"], "scaled_edges": result["scaled_edge_count"],
           "max_abs_formula_error_m": result["max_abs_formula_error_m"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
