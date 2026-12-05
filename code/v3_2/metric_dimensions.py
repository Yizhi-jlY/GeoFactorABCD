"""Resolve the authoritative relative extent for a V3.2 metric prediction."""
from __future__ import annotations

import math
from typing import Any


AXES = ("L", "W", "H")


def _positive(value: Any) -> float | None:
    if isinstance(value, dict):
        candidate = value.get("value")
        value = candidate if candidate is not None else value.get("observed_extent_relative")
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and result > 0 else None


def canonical_relative_dimensions(obj: dict[str, Any]) -> tuple[dict[str, float | None], dict[str, str]]:
    """Prefer explicitly reprojection-refined extents over stale legacy fields.

    V3 geometry refinement writes the promoted cuboid extent to
    ``dimensions[axis].observed_extent_relative`` and ``observed_extent``.
    Older outputs can still retain the pre-refinement scalar in
    ``relative_dimensions``. A promoted, but unobservable, axis stays null.
    """
    existing = obj.get("relative_dimensions") or {}
    dimensions = obj.get("dimensions") or {}
    observed = obj.get("observed_extent") or {}
    refinement = obj.get("reprojection_refinement") or {}
    promoted_extents = refinement.get("candidate_extent_vggt_room") or {}
    promoted = str(refinement.get("status", "")).startswith("reprojection_consensus_promoted")
    result: dict[str, float | None] = {}
    sources: dict[str, str] = {}
    for axis in AXES:
        dim = dimensions.get(axis) or {}
        if dim.get("reprojection_refined"):
            value = _positive(dim.get("observed_extent_relative"))
            result[axis] = value
            sources[axis] = (f"dimensions.{axis}.observed_extent_relative_reprojection_refined"
                if value is not None else f"dimensions.{axis}.reprojection_refined_unobservable")
            continue
        if promoted and axis in promoted_extents:
            value = _positive(promoted_extents.get(axis))
            result[axis] = value
            sources[axis] = (f"reprojection_refinement.candidate_extent_vggt_room.{axis}"
                if value is not None else f"reprojection_refinement.candidate_extent_vggt_room.{axis}_unobservable")
            continue
        value = _positive(existing.get(axis))
        if value is not None:
            result[axis] = value
            sources[axis] = f"relative_dimensions.{axis}"
            continue
        value = _positive(observed.get(axis))
        result[axis] = value
        sources[axis] = f"observed_extent.{axis}" if value is not None else "unavailable"
    return result, sources


def _write_relative_dimensions(obj: dict[str, Any], extents: dict[str, float | None]) -> None:
    current = obj.get("relative_dimensions")
    relative = dict(current) if isinstance(current, dict) else {}
    for axis in AXES:
        old = relative.get(axis)
        value = extents.get(axis)
        if isinstance(old, dict):
            updated = dict(old)
            updated["value"] = value
            updated["observed_extent_relative"] = value
            updated["unit"] = "VGGT units"
            relative[axis] = updated
        else:
            relative[axis] = value
    obj["relative_dimensions"] = relative


def _refined_axes(obj: dict[str, Any]) -> set[str]:
    dimensions = obj.get("dimensions") or {}
    refinement = obj.get("reprojection_refinement") or {}
    promoted = str(refinement.get("status", "")).startswith("reprojection_consensus_promoted")
    return {axis for axis in AXES if (dimensions.get(axis) or {}).get("reprojection_refined")
        or (promoted and axis in (refinement.get("candidate_extent_vggt_room") or {}))}


def _endpoints(obj: dict[str, Any], axis: str, extent: float) -> list[list[float]] | None:
    center = obj.get("center")
    vector = (obj.get("local_axes") or {}).get(axis)
    if not isinstance(center, (list, tuple)) or len(center) != 3 or not isinstance(vector, (list, tuple)):
        return None
    if len(vector) == 2:
        vector = [vector[0], vector[1], 0.0]
    if len(vector) != 3:
        return None
    try:
        c = [float(value) for value in center]
        v = [float(value) for value in vector]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in c + v):
        return None
    return [[c[i] - .5 * extent * v[i] for i in range(3)],
        [c[i] + .5 * extent * v[i] for i in range(3)]]


def sync_metric_geometry(obj: dict[str, Any], scale: float, scale_source: str) -> None:
    """Align dimension fields and rendered segments to the selected 3D geometry."""
    extents, sources = canonical_relative_dimensions(obj)
    _write_relative_dimensions(obj, extents)
    obj["relative_dimension_source_by_axis"] = sources
    observed = dict(obj.get("observed_extent") or {})
    dimensions = obj.get("dimensions") or {}
    for axis in AXES:
        if axis in _refined_axes(obj):
            observed[axis] = extents.get(axis)
            if isinstance(dimensions.get(axis), dict):
                dimensions[axis]["observed_extent_relative"] = extents.get(axis)
    if observed:
        obj["observed_extent"] = observed
    obj["estimated_dimensions_m"] = {axis: extents[axis] * scale if extents[axis] is not None else None
        for axis in AXES}
    obj["estimated_dimensions_interval95_m"] = {axis: None for axis in AXES}
    for field in ("axis_segments", "axis_segments_metric"):
        segments = obj.get(field)
        if not isinstance(segments, list):
            continue
        retained = []
        for segment in segments:
            axis = segment.get("axis")
            if axis in _refined_axes(obj) and extents.get(axis) is None:
                continue
            retained.append(segment)
            if axis not in _refined_axes(obj) or extents.get(axis) is None:
                continue
            length = float(extents[axis])
            segment["relative_length_vggt_units"] = length
            points = _endpoints(obj, axis, length)
            if points is not None:
                segment["relative_endpoints_vggt_units"] = points
            segment["scale_source"] = scale_source
            if field == "axis_segments_metric":
                segment["estimated_length_m"] = length * scale
                if points is not None:
                    segment["estimated_endpoints_m"] = [[coord * scale for coord in point] for point in points]
        obj[field] = retained
