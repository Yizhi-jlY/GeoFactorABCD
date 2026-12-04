from __future__ import annotations

import math
from typing import Any


def _route_record(name: str, scale: float | None, ci: list[Any] | None,
                  accepted: bool, confidence: str | None, reason: str | None = None) -> dict[str, Any]:
    if scale is None or scale <= 0:
        return {"route": name, "available": False, "accepted": False,
                "reliability_weight": 0.0, "reason": reason or "no_numeric_scale"}
    width = None
    if ci and len(ci) == 2 and ci[0] is not None and ci[1] is not None and ci[0] > 0:
        width = math.log(float(ci[1]) / float(ci[0]))
    confidence_factor = {"high": 1.0, "medium": 0.65, "low": 0.25, "unreliable": 0.08}.get(confidence, 0.1)
    uncertainty_factor = 1.0 / max(width * width, 0.04) if width is not None else 0.1
    weight = confidence_factor * uncertainty_factor if accepted else 0.0
    return {"route": name, "available": True, "accepted": bool(accepted),
            "scale_m_per_vggt_unit": float(scale), "scale_ci95": ci,
            "log_ci_width": width, "confidence": confidence,
            "reliability_weight": weight,
            "reason": reason}


def fuse_route_a_and_b(room: dict[str, Any], floorplan: dict[str, Any],
                       furniture: dict[str, Any], conflict_log_tolerance: float = 0.20) -> dict[str, Any]:
    route_a_candidates = []
    room_candidate = room.get("scale_m_per_vggt_unit")
    if room_candidate is not None:
        route_a_candidates.append(("A1_office", float(room_candidate), None,
                                   bool(room.get("accepted_for_metric_fusion")), room.get("confidence")))
    plan_candidate = floorplan.get("scale_m_per_vggt_unit")
    if plan_candidate is not None:
        route_a_candidates.append(("A2_floorplan", float(plan_candidate), floorplan.get("scale_ci95"),
                                   bool(floorplan.get("accepted_for_metric_fusion")), floorplan.get("confidence")))
    route_a_accepted = [x for x in route_a_candidates if x[3]]
    b_scale = furniture.get("scale_m_per_vggt_unit")
    b_accepted = bool(furniture.get("accepted_for_approximate_object_estimates")) and b_scale is not None
    b_record = _route_record("B_furniture_prior", b_scale,
                             furniture.get("scale_ci95"), b_accepted,
                             furniture.get("confidence"), furniture.get("reason"))

    # Route A uses only accepted room/floorplan anchors. A partial room fit remains a diagnostic.
    a_scale = None
    a_ci = None
    a_conf = None
    a_weight = 0.0
    a_internal_conflict = None
    if route_a_accepted:
        logs = [math.log(x[1]) for x in route_a_accepted]
        if len(logs) > 1 and max(logs) - min(logs) > conflict_log_tolerance:
            a_internal_conflict = {"status": "route_a_anchor_conflict",
                                   "candidate_scales": [{"route": x[0], "scale": x[1]} for x in route_a_accepted],
                                   "log_scale_gap": max(logs) - min(logs)}
        else:
            a_scale = math.exp(sum(logs) / len(logs))
            a_conf = "medium" if len(route_a_accepted) > 1 else "low"
            a_weight = float(len(route_a_accepted))

    partial_a_candidate = room.get("diagnostic_candidate_scale_m_per_vggt_unit")
    if partial_a_candidate is None:
        partial_a_candidate = room.get("scale_m_per_vggt_unit")
    partial_gap = (abs(math.log(float(partial_a_candidate) / float(b_scale)))
                   if partial_a_candidate and b_scale else None)
    partial_diagnostic = None
    if partial_gap is not None:
        partial_diagnostic = {"status": "partial_extent_vs_furniture_prior_diagnostic",
                              "room_partial_candidate_scale": float(partial_a_candidate),
                              "furniture_prior_candidate_scale": float(b_scale),
                              "absolute_log_scale_gap": partial_gap,
                              "relative_scale_difference_percent": abs(float(partial_a_candidate) / float(b_scale) - 1.0) * 100.0,
                              "would_exceed_conflict_tolerance": partial_gap > conflict_log_tolerance,
                              "used_for_fusion": False,
                              "reason": "The room candidate is based on incomplete, unregistered point-cloud spans and is not an accepted anchor."}

    a_record = _route_record("A_room_or_floorplan", a_scale, a_ci,
                             a_scale is not None and a_internal_conflict is None, a_conf,
                             "no accepted room/floorplan metric anchor" if a_scale is None else None)
    eligible = [x for x in (a_record, b_record) if x.get("accepted") and x.get("scale_m_per_vggt_unit")]
    conflict = None
    fused = None
    fused_ci = None
    if a_internal_conflict:
        conflict = a_internal_conflict
    elif len(eligible) >= 2:
        logs = [math.log(x["scale_m_per_vggt_unit"]) for x in eligible]
        gap = max(logs) - min(logs)
        if gap > conflict_log_tolerance:
            conflict = {"status": "route_a_vs_route_b_conflict", "log_scale_gap": gap,
                        "candidate_scales": [{"route": x["route"], "scale": x["scale_m_per_vggt_unit"]}
                                             for x in eligible],
                        "action": "abstain_from_fused_scale"}
        else:
            total = sum(x["reliability_weight"] for x in eligible)
            fused_log = sum(math.log(x["scale_m_per_vggt_unit"]) * x["reliability_weight"] for x in eligible) / total
            fused = math.exp(fused_log)
            a_interval = room.get("scale_ci95") or room.get("candidate_fit", {}).get("scale_ci95")
            b_interval = furniture.get("scale_ci95")
            if a_interval and b_interval and all(x is not None for x in a_interval + b_interval):
                fused_ci = [min(a_interval[0], b_interval[0]), max(a_interval[1], b_interval[1])]
    elif len(eligible) == 1:
        conflict = {"status": "single_route_only_no_fusion",
                    "available_accepted_routes": [eligible[0]["route"]],
                    "action": "keep_route_specific_estimate_without_claiming_A_plus_B_fusion"}
    else:
        conflict = {"status": "no_accepted_metric_route", "action": "abstain"}

    # Preserve a B-only approximate scale for per-object display when there is no valid A anchor.
    display_scale = fused if fused is not None else (float(b_scale) if b_accepted else None)
    display_ci = fused_ci if fused is not None else furniture.get("scale_ci95")
    display_source = ("M4_A_plus_B_reliability_weighted_fusion" if fused is not None
                      else "M3_furniture_prior_single_route_approximation" if display_scale is not None
                      else None)
    status = ("fused" if fused is not None else
              "single_route_only_approximate" if display_scale is not None else
              "conflict_abstained" if conflict and "conflict" in conflict.get("status", "") else
              "not_identifiable")
    return {"route": "M4_A_plus_B_fusion",
            "status": status,
            "scale_fused_m_per_vggt_unit": fused,
            "fused_scale_ci95": fused_ci,
            "scale_for_approximate_object_display_m_per_vggt_unit": display_scale,
            "display_scale_ci95": display_ci,
            "display_scale_source": display_source,
            "display_scale_confidence": (furniture.get("confidence") if fused is None else "low"),
            "accepted_for_metric_labels": False,
            "metric_labels_enabled": False,
            "conflict_log_tolerance": conflict_log_tolerance,
            "route_reliability": {"A": a_record, "B": b_record},
            "route_a_internal_conflict": a_internal_conflict,
            "partial_candidate_diagnostic": partial_diagnostic,
            "conflict_diagnostic": conflict,
            "fusion_weights": {x["route"]: x["reliability_weight"] for x in eligible},
            "used_ground_truth": False}
