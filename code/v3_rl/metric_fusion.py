"""Reliability-weighted fusion for V3 room and furniture scale evidence."""
from __future__ import annotations

import math
from typing import Any


def _positive(value: Any) -> float | None:
    try:
        result=float(value)
    except (TypeError,ValueError):
        return None
    return result if math.isfinite(result) and result>0 else None


def _log_sigma(candidate: dict[str, Any]) -> float:
    scale=_positive(candidate.get("scale_m_per_vggt_unit"))
    ci=candidate.get("scale_ci95")
    if scale is not None and isinstance(ci,(list,tuple)) and len(ci)==2:
        lo,hi=_positive(ci[0]),_positive(ci[1])
        if lo is not None and hi is not None and hi>=lo:
            return max((math.log(hi)-math.log(lo))/3.92,0.015)
    confidence=str(candidate.get("confidence",candidate.get("scale_confidence","low"))).lower()
    return {"high":0.06,"medium":0.14,"low":0.30,"unreliable":0.55}.get(confidence,0.30)


def _reliability(candidate: dict[str, Any]) -> float:
    confidence=str(candidate.get("confidence",candidate.get("scale_confidence","low"))).lower()
    base={"high":1.0,"medium":0.70,"low":0.35,"unreliable":0.10}.get(confidence,0.35)
    status=str(candidate.get("status","")).lower()
    if "partial" in status or candidate.get("surface_completeness")=="partial_extent":
        base*=0.35
    if candidate.get("qwen_anchor_confidence") is not None:
        try:base*=max(0.05,min(1.0,float(candidate["qwen_anchor_confidence"])))
        except (TypeError,ValueError):base*=0.25
    return max(base,0.01)


def _candidate(candidate: dict[str, Any] | None, source: str) -> dict[str, Any] | None:
    if not candidate:
        return None
    scale=_positive(candidate.get("scale_m_per_vggt_unit",candidate.get("estimated_m_per_unit")))
    if scale is None:
        return None
    normalized={**candidate,"scale_m_per_vggt_unit":scale,"source":source}
    normalized["log_sigma"]=_log_sigma({**candidate,"scale_m_per_vggt_unit":scale})
    normalized["reliability"]=_reliability(candidate)
    normalized["log_weight"]=normalized["reliability"]/max(normalized["log_sigma"]**2,1e-6)
    return normalized


def fuse_scale_evidence(room_anchor: dict[str, Any] | None,
                        furniture_prior: dict[str, Any] | None,
                        conflict_floor_relative: float=0.20) -> dict[str, Any]:
    """Fuse independent scale candidates or report disagreement without averaging it away."""
    room=_candidate(room_anchor,"room_anchor")
    furniture=_candidate(furniture_prior,"public_furniture_prior")
    candidates=[x for x in (room,furniture) if x is not None]
    if not candidates:
        return {"status":"relative_only_not_identifiable","scale_m_per_vggt_unit":None,
            "scale_ci95":None,"confidence":"unreliable","identifiability":"not_identifiable",
            "candidates":[],"fusion_applied":False}
    if len(candidates)==1:
        item=candidates[0]
        raw_confidence=str(item.get("confidence",item.get("scale_confidence","low"))).lower()
        confidence=("high" if raw_confidence=="high" and item["reliability"]>=0.85
                    else "medium" if raw_confidence in {"high","medium"} and item["reliability"]>=0.50
                    else "low")
        return {"status":"approximate_estimate_single_route","scale_m_per_vggt_unit":item["scale_m_per_vggt_unit"],
            "scale_ci95":item.get("scale_ci95"),"confidence":confidence,
            "identifiability":item.get("identifiability",item.get("status")),"selected_route":item["source"],
            "candidates":candidates,"fusion_applied":False}
    log_room=math.log(room["scale_m_per_vggt_unit"])
    log_furniture=math.log(furniture["scale_m_per_vggt_unit"])
    delta=abs(log_room-log_furniture)
    min_threshold=math.log(1.0+max(0.0,float(conflict_floor_relative)))
    def log_bounds(item):
        ci=item.get("scale_ci95")
        if not isinstance(ci,(list,tuple)) or len(ci)!=2:return None
        try:lo,hi=float(ci[0]),float(ci[1])
        except (TypeError,ValueError):return None
        if not (math.isfinite(lo) and math.isfinite(hi) and 0<lo<=hi):return None
        return math.log(lo),math.log(hi)
    room_bounds,furniture_bounds=log_bounds(room),log_bounds(furniture)
    intervals_disjoint=(room_bounds is not None and furniture_bounds is not None
        and (room_bounds[1]<furniture_bounds[0] or furniture_bounds[1]<room_bounds[0]))
    threshold=min_threshold
    if delta>threshold and (intervals_disjoint or room_bounds is None or furniture_bounds is None):
        return {"status":"scale_conflict_require_review","scale_m_per_vggt_unit":None,
            "scale_ci95":None,"confidence":"unreliable","identifiability":"conflicting_independent_routes",
            "relative_disagreement":math.expm1(delta),"conflict_threshold":math.expm1(threshold),
            "candidates":candidates,"fusion_applied":False,
            "diagnostic":"Room anchor and public furniture priors disagree; no single metric scale was selected."}
    w1,w2=room["log_weight"],furniture["log_weight"]
    estimate=math.exp((w1*log_room+w2*log_furniture)/(w1+w2))
    sigma=math.sqrt(1.0/(w1+w2))
    ci=[estimate*math.exp(-1.96*sigma),estimate*math.exp(1.96*sigma)]
    room_confidence=str(room.get("confidence",room.get("scale_confidence","low"))).lower()
    furniture_confidence=str(furniture.get("confidence",furniture.get("scale_confidence","low"))).lower()
    if room_confidence=="high" and furniture_confidence=="high" \
            and room["reliability"]>=0.85 and furniture["reliability"]>=0.85:
        confidence="high"
    elif room_confidence in {"high","medium"} and furniture_confidence in {"high","medium"} \
            and room["reliability"]>=0.50 and furniture["reliability"]>=0.50:
        confidence="medium"
    else:
        confidence="low"
    return {"status":"approximate_estimate_fused","scale_m_per_vggt_unit":estimate,
        "scale_ci95":ci,"confidence":confidence,"identifiability":"two_route_consistent_estimate",
        "selected_route":"room_anchor+public_furniture_prior","relative_disagreement":math.expm1(delta),
        "fusion_weights":{"room_anchor":w1/(w1+w2),"public_furniture_prior":w2/(w1+w2)},
        "candidates":candidates,"fusion_applied":True,
        "note":"Reliability-weighted log-scale fusion; a conflict is returned without forced averaging."}
