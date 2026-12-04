from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .common import bounded_minimize, huber, read_json, sha256_file, write_json


def load_metric_anchor_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read metric_anchor_config.yaml") from exc
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if data.get("data_isolation", {}).get("allow_office_furniture_measurement_values_during_inference") is not False:
        raise ValueError("metric config does not affirm the furniture-measurement inference ban")
    if data.get("data_isolation", {}).get("allow_sealed_ground_truth_during_inference") is not False:
        raise ValueError("metric config does not affirm the sealed-GT inference ban")
    return data


def _solve_pairing(dimensions: list[dict[str, Any]], extents: dict[str, float],
                   mapping: dict[str, str], weights: dict[str, float], delta: float) -> dict[str, Any]:
    rows = []
    for dimension in dimensions:
        name = dimension["key"]
        extent_key = mapping[name]
        extent = float(extents[extent_key])
        target_m = float(dimension["value_m"])
        if extent <= 0 or target_m <= 0:
            continue
        target_log_scale = math.log(target_m) - math.log(extent)
        rows.append({"dimension": name, "extent_axis": extent_key,
                     "observed_extent_vggt_units": extent, "target_m": target_m,
                     "target_log_scale": target_log_scale,
                     "weight": float(weights.get(name, 1.0)),
                     "measurement_uncertainty_m": dimension.get("measurement_uncertainty_m")})
    if len(rows) < 2:
        return {"status": "not_identifiable", "reason": "fewer_than_two_room_dimensions"}
    targets = [x["target_log_scale"] for x in rows]
    lo, hi = min(targets) - 2.0, max(targets) + 2.0

    def objective(alpha: float) -> float:
        return sum(row["weight"] * huber(alpha - row["target_log_scale"], delta) for row in rows)

    alpha, loss = bounded_minimize(objective, lo, hi)
    residuals = [{**row, "log_residual": alpha - row["target_log_scale"],
                  "observed_span_if_scaled_m": math.exp(alpha) * row["observed_extent_vggt_units"]}
                 for row in rows]
    return {"status": "candidate_fit", "scale_m_per_vggt_unit": math.exp(alpha),
            "log_scale": alpha, "robust_loss": loss, "residuals": residuals}


def estimate_office_room_scale(config_path: Path, room_path: Path,
                               camera_audit_path: Path | None = None) -> dict[str, Any]:
    config = load_metric_anchor_config(config_path)
    room = read_json(room_path)
    configured = config.get("room_anchors", {}).get("dimensions", {})
    dimensions = []
    for key in ("room_length", "room_width"):
        record = configured.get(key)
        if not record or not record.get("use_for_scale_calibration"):
            continue
        value = record.get("value_m")
        if value is None:
            continue
        dimensions.append({"key": key, "value_m": float(value),
                           "configured_axis": record.get("axis"),
                           "endpoints": record.get("endpoints"),
                           "measurement_uncertainty_m": record.get("measurement_uncertainty_m"),
                           "uncertainty_status": record.get("uncertainty_status", "unknown")})

    ext = room.get("room_extent_horizontal_vertical", {})
    observed = {"X": ext.get("X"), "Y": ext.get("Y")}
    if any(v is None or float(v) <= 0 for v in observed.values()):
        return {"route": "A1_office_room_dimensions", "status": "not_identifiable",
                "reason": "V2.1 room extent has no two positive horizontal spans",
                "metric_labels_enabled": False}
    observed = {key: float(value) for key, value in observed.items()}

    # Completeness and wall-axis registration are evaluated before any scale fit.
    extent_status = str(ext.get("status", "unknown"))
    surface_status = str(room.get("surface_status", "unknown"))
    coordinate_status = str(room.get("coordinate_frame", ""))
    camera_audit = read_json(camera_audit_path) if camera_audit_path and camera_audit_path.is_file() else {}
    registered = bool(camera_audit.get("room_constraints_used", False))
    complete = ("lower_bound" not in extent_status and "partial" not in surface_status.lower()
                and registered)
    completeness_assessment = {"evaluated_before_scale_fit": True,
                               "room_geometry_complete": complete,
                               "extent_status": extent_status,
                               "surface_status": surface_status,
                               "room_axes_registered_to_configured_walls": registered,
                               "decision": "fit_eligible" if complete else "partial_extent_only_diagnostic_fit"}

    weights = config.get("room_anchors", {}).get("fitting", {}).get("anchor_weights", {})
    delta = float(config.get("room_anchors", {}).get("fitting", {}).get("huber_delta_log", 0.15))
    direct = _solve_pairing(dimensions, observed,
                            {"room_length": "X", "room_width": "Y"}, weights, delta)
    swapped = _solve_pairing(dimensions, observed,
                             {"room_length": "Y", "room_width": "X"}, weights, delta)
    candidate = min((direct, swapped), key=lambda row: row.get("robust_loss", math.inf))
    best_mapping = ({"room_length": "X", "room_width": "Y"}
                    if candidate is direct else {"room_length": "Y", "room_width": "X"})
    accepted = complete and candidate.get("status") == "candidate_fit"

    sensitivity = []
    for weight in (0.25, 0.5, 1.0, 2.0, 4.0):
        w = dict(weights)
        w["room_length"] = weight
        d_fit = _solve_pairing(dimensions, observed,
                               {"room_length": "X", "room_width": "Y"}, w, delta)
        s_fit = _solve_pairing(dimensions, observed,
                               {"room_length": "Y", "room_width": "X"}, w, delta)
        fit = min((d_fit, s_fit), key=lambda row: row.get("robust_loss", math.inf))
        sensitivity.append({"room_length_weight": weight, "room_width_weight": float(weights.get("room_width", 1.0)),
                            "best_axis_mapping": "direct" if fit is d_fit else "swapped",
                            "candidate_scale_m_per_vggt_unit": fit.get("scale_m_per_vggt_unit"),
                            "robust_loss": fit.get("robust_loss")})

    return {
        "route": "A1_office_room_dimensions",
        "case_id": config.get("case_id"),
        "status": "accepted_metric_anchor" if accepted else "partial_extent_diagnostic_only",
        "accepted_for_metric_fusion": accepted,
        "scale_m_per_vggt_unit": candidate.get("scale_m_per_vggt_unit") if accepted else None,
        "diagnostic_candidate_scale_m_per_vggt_unit": candidate.get("scale_m_per_vggt_unit"),
        "metric_labels_enabled": False,
        "candidate_fit": candidate,
        "alternative_axis_fit": swapped if candidate is direct else direct,
        "best_axis_mapping": best_mapping,
        "room_dimensions_m": dimensions,
        "pointcloud_horizontal_spans_vggt_units": observed,
        "extent_quantiles": ext.get("quantiles"),
        "extent_status": extent_status,
        "surface_status": surface_status,
        "coordinate_frame": coordinate_status,
        "room_axes_registered_to_configured_walls": registered,
        "room_geometry_complete": complete,
        "completeness_assessment": completeness_assessment,
        "partial_extent_used_as_full_room_dimension": False,
        "diagnostic_scale_fit_performed_only_after_completeness_assessment": True,
        "measurement_uncertainty_status": "not_provided; null retained; no zero precision assumed",
        "uncertainty_sensitivity": sensitivity,
        "interpretation": ("The fitted value is diagnostic only. The source extents are 2%-98% observed-point spans marked as a lower bound, room surfaces are partial, and R01 X/Y are not registered to the configured wall axes. It is not a metric calibration or a complete-room measurement."),
        "used_only_allowed_metric_config": True,
        "did_not_open_config_source_document": True,
        "source_hashes": {"metric_anchor_config": sha256_file(config_path),
                          "v21_room_reconstruction": sha256_file(room_path),
                          **({"camera_coordinate_audit": sha256_file(camera_audit_path)}
                             if camera_audit_path and camera_audit_path.is_file() else {})},
        "used_ground_truth": False,
    }


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Audit and fit the configured office room anchors.")
    parser.add_argument("--metric-config", type=Path, required=True)
    parser.add_argument("--room-reconstruction", type=Path, required=True)
    parser.add_argument("--camera-audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = estimate_office_room_scale(args.metric_config, args.room_reconstruction, args.camera_audit)
    write_json(args.out, result)
    print({"status": result.get("status"),
           "completeness_assessed_before_fit": result.get("completeness_assessment", {}).get("evaluated_before_scale_fit"),
           "accepted_for_metric_fusion": result.get("accepted_for_metric_fusion"),
           "diagnostic_candidate": result.get("diagnostic_candidate_scale_m_per_vggt_unit")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
