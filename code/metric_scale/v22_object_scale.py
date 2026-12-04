"""V2.2 per-object metric conversion gate, isolated for the V2.3 method port."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np


def object_dimensions_v22(obj: dict[str, Any], route: dict[str, Any],
                          rotation: np.ndarray | None = None) -> dict[str, Any]:
    """Port of V2.2 export_v22.object_dimensions for one width-anchor route."""
    out = deepcopy(obj)
    scale = route.get("estimated_m_per_unit")
    scale = float(scale) if scale is not None else None
    mult = scale or 1.0
    ci95 = route.get("ci95")
    R = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    if out.get("center") is not None:
        center = R @ np.asarray(out["center"], dtype=float) * mult
        out["center"] = center.tolist()
        out.update({k: float(v) for k, v in zip(("center_x", "center_y", "center_z"), center)})
        out["center_estimated_m"] = center.tolist() if scale else None
    out["relative_dimensions"] = {}
    out["estimated_dimensions_m"] = {}
    out["uncertainty"] = {}
    out["identifiability"] = {}
    out["supporting_anchors"] = route.get("supporting_anchors", [])
    out["scale_source"] = route.get("status")
    out["scale_confidence"] = route.get("confidence", "unavailable")
    minimum_confidence = 0.50
    minimum_views = 2
    for axis in "LWH":
        d = out["dimensions"].setdefault(axis, {})
        rel = d.get("observed_extent_relative")
        confidence = d.get("confidence") or 0
        if rel is None:
            rel = (obj.get("observed_extent") or {}).get(axis)
        estimate = bool(scale and rel is not None
                        and not (out.get("geometry_model") == "wall_plane" and axis == "W")
                        and confidence >= minimum_confidence
                        and out.get("observed_views", 0) >= minimum_views)
        value = float(rel * scale) if estimate else None
        d["value"] = value
        d["unit"] = "m estimated" if estimate else "relative"
        local_sigma = d.get("uncertainty")
        lower = (float(ci95[0] * max(0.0, rel - (local_sigma or 0)))
                 if value is not None and ci95 else None)
        upper = (float(ci95[1] * (rel + (local_sigma or 0)))
                 if value is not None and ci95 else None)
        reason = "approximate_metric_observed_extent" if estimate else "relative_or_unobservable"
        d.update(observed_extent_relative=rel, identifiability=reason,
                 estimated_m_interval=[lower, upper] if upper is not None else None)
        out["relative_dimensions"][axis] = rel
        out["estimated_dimensions_m"][axis] = value
        out["uncertainty"][axis] = {"relative_geometry_reported": local_sigma,
                                     "metric_interval": d["estimated_m_interval"],
                                     "kind": "scale/observability sensitivity; not empirical GT coverage"}
        out["identifiability"][axis] = reason
    if out.get("observed_extent"):
        out["observed_extent"] = {k: (v * mult if isinstance(v, (int, float)) else v)
                                  for k, v in out["observed_extent"].items()}
    if out.get("wall_plane") and out["wall_plane"].get("status") == "fitted_observed_plane":
        plane = out["wall_plane"]
        for key in ("basis_u", "basis_v", "normal"):
            if plane.get(key) is not None:
                plane[key] = (R @ np.asarray(plane[key], dtype=float)).tolist()
        plane["center"] = (R @ np.asarray(plane["center"], dtype=float) * mult).tolist()
        plane["plane_extents"] = [v * mult if v is not None else None for v in plane["plane_extents"]]
    for key, axis_vector in (out.get("local_axes") or {}).items():
        if len(axis_vector) == 2:
            out["local_axes"][key] = (R @ np.r_[axis_vector, 0.0])[:2].tolist()
        if len(axis_vector) == 3:
            out["local_axes"][key] = (R @ np.asarray(axis_vector, dtype=float)).tolist()
    if out.get("yaw_rad") is not None:
        yaw = float(out["yaw_rad"] + np.arctan2(R[1, 0], R[0, 0]))
        out["yaw"] = out["yaw_rad"] = float((yaw + np.pi) % (2 * np.pi) - np.pi)
    return out
