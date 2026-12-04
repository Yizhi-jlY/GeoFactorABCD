from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from metric_scale.v22_room_anchor import room_pairs, vertical_planes


def solve_room_length(points: np.ndarray, cameras: np.ndarray, anchor: dict[str, Any],
                      cfg: dict[str, Any], seed: int = 42,
                      objects: tuple[dict[str, Any], ...] | list[dict[str, Any]] = ()) -> dict[str, Any]:
    """Correct V2.2 axis mapping: door-window direction denotes room length.

    It seeks length-aligned opposing wall-pair spans first. If none are complete,
    it emits a low-confidence diagnostic from the door/window wall-plane centers;
    that endpoint proxy is explicitly not accepted as a complete room boundary.
    """
    records = anchor.get("room_anchors", {}).get("dimensions", {})
    length = records.get("room_length", {})
    if not anchor.get("room_anchors", {}).get("enabled") or length.get("value_m") is None:
        return {"route": "V2.2_method_room_length_corrected", "status": "missing_room_length_anchor",
                "estimated_m_per_unit": None, "confidence": "unreliable",
                "supporting_anchors": [], "metric_labels_enabled": False,
                "used_ground_truth": False}
    target = float(length["value_m"])
    if not math.isfinite(target) or target <= 0:
        raise ValueError("room_length anchor must be a positive metre value")

    wall_cfg = cfg.get("room_wall", cfg)
    length_cfg = cfg.get("length_fallback", {})
    planes = vertical_planes(points, seed, wall_cfg["distance_threshold_relative"], wall_cfg["max_tilt_deg"])
    pairs = room_pairs(planes, points, cameras, wall_cfg)
    fixed = {
        category: sorted([obj for obj in objects if obj.get("category") == category and obj.get("center")],
                         key=lambda obj: (-obj.get("observed_views", 0), obj.get("physical_object_id", "")))
        for category in ("door", "window")
    }
    if not all(fixed.values()):
        return {"route": "V2.2_method_room_length_corrected", "status": "not_identifiable_missing_door_or_window_center",
                "estimated_m_per_unit": None, "confidence": "unreliable",
                "wall_pairs": [{k: v for k, v in p.items() if k != "_points"} for p in pairs],
                "supporting_anchors": [], "measurement_uncertainty_m": length.get("measurement_uncertainty_m"),
                "metric_labels_enabled": False, "used_ground_truth": False}

    door, window = fixed["door"][0], fixed["window"][0]
    door_xy = np.asarray(door["center"][:2], dtype=np.float64)
    window_xy = np.asarray(window["center"][:2], dtype=np.float64)
    vector = window_xy - door_xy
    span = float(np.linalg.norm(vector))
    if span <= 1e-8:
        return {"route": "V2.2_method_room_length_corrected", "status": "not_identifiable_zero_door_window_span",
                "estimated_m_per_unit": None, "confidence": "unreliable",
                "supporting_anchors": [], "metric_labels_enabled": False,
                "used_ground_truth": False}
    direction = vector / span
    cos_gate = math.cos(math.radians(15))
    length_pairs = [row for row in pairs
                    if row["status"] == "complete_candidate"
                    and abs(float(np.dot(direction, row["axis"]))) >= cos_gate]
    other_axis_pairs = [row for row in pairs
                        if abs(float(np.dot(direction, row["axis"]))) <= math.sin(math.radians(15))]
    sorted_length_pairs = sorted(length_pairs, key=lambda row: -row["quality"])
    width = len(sorted_length_pairs) >= 2 and min(door.get("observed_views", 0),
                                                  window.get("observed_views", 0)) >= 3
    method_cfg = length_cfg
    result: dict[str, Any] = {
        "route": "V2.2_method_room_length_corrected",
        "anchor_axis": "room_length",
        "status": "not_identifiable",
        "estimated_m_per_unit": None,
        "confidence": "unreliable",
        "supporting_anchors": [],
        "room_length_anchor_m": target,
        "room_length_measurement_uncertainty_m": length.get("measurement_uncertainty_m"),
        "door_window_axis_direction_xy": direction.tolist(),
        "door_object_id": door.get("physical_object_id"),
        "window_object_id": window.get("physical_object_id"),
        "door_window_observed_views": {"door": door.get("observed_views"), "window": window.get("observed_views")},
        "door_window_center_span_relative": span,
        "longitudinal_wall_pairs": [{k: v for k, v in row.items() if k != "_points"} for row in length_pairs],
        "transverse_wall_pairs": [{k: v for k, v in row.items() if k != "_points"} for row in other_axis_pairs],
        "wall_pairs_count": len(pairs),
        "complete_longitudinal_pair_count": len(length_pairs),
        "metric_labels_enabled": False,
        "length_is_complete_room_boundary": False,
        "used_ground_truth": False,
    }

    if width:
        scales = target / np.asarray([row["extent_relative"] for row in sorted_length_pairs], dtype=np.float64)
        if np.ptp(np.log(scales)) <= wall_cfg["anchor_log_disagreement"]:
            scale = float(scales[0])
            result.update({"status": "estimated_from_room_length_wall_pairs",
                           "estimated_m_per_unit": scale,
                           "confidence": "low" if length.get("measurement_uncertainty_m") is None else "moderate",
                           "supporting_anchors": ["room_length"],
                           "selected_longitudinal_wall_pair": {k: v for k, v in sorted_length_pairs[0].items() if k != "_points"},
                           "alternate_scales_m_per_unit": scales.tolist(),
                           "ci95": (np.asarray([float(np.min(scales)), float(np.max(scales))])
                                    * np.exp([-0.12, 0.12])).tolist(),
                           "ci95_kind": "V2.2 geometry sensitivity envelope across longitudinal wall pairs; not empirical GT coverage",
                           "room_length_residual_m": float(scale * sorted_length_pairs[0]["extent_relative"] - target),
                           "length_is_complete_room_boundary": True})
            return result

    # The exact V2.2 wall-pair implementation found no complete longitudinal pair here.
    # A door/window center span is kept only as an approximate diagnostic, never as a complete-room anchor.
    if method_cfg.get("use_door_window_wall_plane_center_span_as_diagnostic", False):
        scale = target / span
        result.update({"status": "estimated_from_door_window_center_span_length_partial",
                       "estimated_m_per_unit": float(scale), "confidence": "low",
                       "supporting_anchors": ["room_length", "door_window_wall_plane_centers"],
                       "ci95": None,
                       "ci95_kind": "unavailable; only one partial door/window center-span proxy and no complete longitudinal wall-pair alternatives",
                       "length_is_complete_room_boundary": False,
                       "diagnostic_endpoint_proxy": "horizontal distance between V2.1 door/window wall-plane object centers",
                       "used_as_complete_room_dimension": False,
                       "width_anchor_used": False,
                       "reason": "No complete room-length wall pair was recovered; the door/window center span is a partial endpoint proxy and does not establish the full inner-face room length."})
    return result
