"""Standalone metre conversion module for all available V2.1 cuboid edges.

The module accepts the versioned V2.5 room-length/room-width config and emits
one route-specific, auditable conversion run at a time. It never reads office
furniture tape measurements or sealed evaluator data.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from geometry_core import wall_plane_lwh_mapping, evidence_adjusted_axis_confidence

from metric_scale.common import environment_record, read_json, sha256_file, write_json
from metric_scale.v22_length_anchor import solve_room_length
from metric_scale.v22_room_anchor import room_pairs as v22_room_pairs
from metric_scale.v22_room_anchor import solve as solve_v22_room_anchors
from metric_scale.v22_room_anchor import vertical_planes as v22_vertical_planes


def _hash(path: Path, role: str) -> dict[str, Any]:
    return {"path": str(path.resolve()), "role": role, "bytes": path.stat().st_size,
            "sha256": sha256_file(path)}


def _axis_vector(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) not in (2, 3):
        return None
    v = [float(x) for x in value]
    if len(v) == 2:
        v.append(0.0)
    norm = float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm < 1e-9:
        return None
    return [x / norm for x in v]


def _relative_edge(obj: dict[str, Any], axis: str) -> tuple[float | None, str | None]:
    if obj.get("geometry_model")=="wall_plane":
        mapped=wall_plane_lwh_mapping(obj.get("wall_plane") or {})
        value=(mapped.get("relative_extents") or {}).get(axis)
        if value is not None and math.isfinite(float(value)) and float(value)>0:
            return float(value),"wall_plane.plane_extents_mapped_to_room_z_up_LWH"
    dim = (obj.get("dimensions") or {}).get(axis) or {}
    candidates = [(dim.get("observed_extent_relative"), "dimensions.observed_extent_relative"),
                  ((obj.get("observed_extent") or {}).get(axis), "observed_extent")]
    for value, source in candidates:
        try:
            x = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x) and x > 0:
            return x, source
    return None, None


def required_room_anchors(route_name: str) -> tuple[str, ...]:
    if route_name == "room_length":
        return ("room_length",)
    if route_name == "room_width":
        return ("room_width",)
    if route_name == "both":
        return ("room_length", "room_width")
    raise ValueError(f"unsupported anchor route: {route_name}")


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = ["physical_object_id", "room_id", "room_type", "category", "name", "L", "W", "H",
              "L_relative", "W_relative", "H_relative", "L_confidence", "W_confidence", "H_confidence",
              "L_scope_confidence", "W_scope_confidence", "H_scope_confidence",
              "L_uncertainty_m", "W_uncertainty_m", "H_uncertainty_m",
              "scale_source", "scale_confidence", "geometry_model", "surface_completeness"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in rows:
            row = {key: item.get(key) for key in ("physical_object_id", "room_id", "room_type", "category", "name",
                                                  "scale_source", "scale_confidence", "geometry_model", "surface_completeness")}
            for axis in "LWH":
                rel = item["relative_dimensions"].get(axis)
                row[axis] = item["estimated_dimensions_m"].get(axis)
                row[f"{axis}_relative"] = rel.get("value") if rel else None
                row[f"{axis}_confidence"] = rel.get("confidence") if rel else None
                row[f"{axis}_scope_confidence"] = rel.get("scope_confidence") if rel else None
                row[f"{axis}_uncertainty_m"] = item["uncertainty"].get(axis, {}).get("geometry_sigma_m_at_candidate_scale")
            writer.writerow(row)


def estimate_scale(route_name: str, points: np.ndarray, cameras: np.ndarray,
                   objects: list[dict[str, Any]], anchor: dict[str, Any],
                   wall_config: dict[str, Any], length_config: dict[str, Any]) -> dict[str, Any]:
    if route_name == "room_width":
        result, _ = solve_v22_room_anchors(points, cameras, anchor, wall_config,
                                           boot=int(wall_config.get("bootstrap", 500)),
                                           seed=int(wall_config.get("seed", 42)), objects=objects)
        result.update({"route": "room_width_wall_pair_route",
                       "anchor_axis": "room_width",
                       "room_length_input_m": anchor["room_anchors"]["dimensions"]["room_length"]["value_m"],
                       "room_width_input_m": anchor["room_anchors"]["dimensions"]["room_width"]["value_m"],
                       "room_width_input_source": anchor["room_anchors"]["dimensions"]["room_width"].get("source"),
                       "room_width_input_document_verified": False,
                       "door_window_direction": "room_length; width wall-pair normal is perpendicular",
                       "width_anchor_used": True})
    elif route_name == "room_length":
        result = solve_room_length(points, cameras, anchor, length_config,
                                   seed=int(length_config.get("seed", 42)), objects=objects)
        result.update({"route": "room_length_door_window_route",
                       "room_length_input_m": anchor["room_anchors"]["dimensions"]["room_length"]["value_m"],
                       "room_width_input_m": anchor["room_anchors"]["dimensions"]["room_width"]["value_m"],
                       "room_width_input_used": False,
                       "width_anchor_used": False})
    else:
        raise ValueError(f"unsupported anchor route: {route_name}")
    result["units"] = "metres per VGGT unit"
    result["metric_labels_enabled"] = False
    result["used_ground_truth"] = False
    return result


def solve_room_width_only(points: np.ndarray, cameras: np.ndarray, objects: list[dict[str, Any]],
                          anchor: dict[str, Any], wall_cfg: dict[str, Any], seed: int = 42) -> dict[str, Any]:
    """V2.2 width fallback isolated so a room_width-only config needs no length value."""
    record = anchor.get("room_anchors", {}).get("dimensions", {}).get("room_width", {})
    target = record.get("value_m")
    if not anchor.get("room_anchors", {}).get("enabled") or target is None or float(target) <= 0:
        return {"route": "room_width_wall_pair_route", "status": "missing_room_width_anchor",
                "estimated_m_per_unit": None, "confidence": "unreliable", "supporting_anchors": [],
                "metric_labels_enabled": False, "used_ground_truth": False}
    planes = v22_vertical_planes(points, seed, wall_cfg["distance_threshold_relative"], wall_cfg["max_tilt_deg"])
    pairs = v22_room_pairs(planes, points, cameras, wall_cfg)
    fixed = {category: sorted([obj for obj in objects if obj.get("category") == category and obj.get("center")],
                              key=lambda obj: (-obj.get("observed_views", 0), obj.get("physical_object_id", "")))
             for category in ("door", "window")}
    if not all(fixed.values()):
        return {"route": "room_width_wall_pair_route", "status": "not_identifiable_missing_door_or_window_center",
                "estimated_m_per_unit": None, "confidence": "unreliable", "supporting_anchors": [],
                "wall_pairs": [{k: v for k, v in x.items() if k != "_points"} for x in pairs],
                "metric_labels_enabled": False, "used_ground_truth": False}
    door, window = fixed["door"][0], fixed["window"][0]
    track = np.asarray(window["center"][:2], dtype=float) - np.asarray(door["center"][:2], dtype=float)
    direction = track / max(float(np.linalg.norm(track)), 1e-9)
    is_width = lambda row: abs(float(np.dot(direction, row["axis"]))) <= math.sin(math.radians(15))
    width_pairs = sorted([x for x in pairs if is_width(x) and x["status"] == "complete_candidate"],
                         key=lambda x: -x["quality"])
    longitudinal_pairs = [x for x in pairs
                          if abs(float(np.dot(direction, x["axis"]))) >= math.cos(math.radians(15))]
    route = {"route": "room_width_wall_pair_route", "anchor_axis": "room_width",
             "status": "partial_extent_or_inconsistent_width_wall_pairs",
             "estimated_m_per_unit": None, "confidence": "unreliable", "supporting_anchors": [],
             "room_width_input_m": float(target), "room_width_input_source": record.get("source"),
             "door_window_direction": "room_length; width wall-pair normal is perpendicular",
             "door_object_id": door.get("physical_object_id"), "window_object_id": window.get("physical_object_id"),
             "door_window_axis_direction": direction.tolist(),
             "width_wall_pairs": [{k: v for k, v in x.items() if k != "_points"} for x in width_pairs],
             "longitudinal_wall_pairs": [{k: v for k, v in x.items() if k != "_points"} for x in longitudinal_pairs],
             "metric_labels_enabled": False, "used_ground_truth": False}
    if len(width_pairs) < 2 or min(door.get("observed_views", 0), window.get("observed_views", 0)) < 3:
        route["reason"] = "V2.2 width fallback requires at least two complete transverse wall pairs and 3+ door/window views"
        return route
    extents = np.asarray([x["extent_relative"] for x in width_pairs], dtype=float)
    scales = float(target) / extents
    if np.ptp(np.log(scales)) > wall_cfg["anchor_log_disagreement"]:
        route.update({"reason": "alternative supported width-pair scales disagree beyond configured tolerance",
                      "alternative_scales_m_per_unit": scales.tolist()})
        return route
    route.update({"status": "estimated_from_width_only_length_partial",
                  "estimated_m_per_unit": float(scales[0]), "confidence": "low",
                  "supporting_anchors": ["room_width"],
                  "ci95": (np.asarray([float(np.min(scales)), float(np.max(scales))])
                           * np.exp([-0.12, 0.12])).tolist(),
                  "ci95_kind": "geometry sensitivity envelope across supported width wall pairs, not calibrated 95% coverage",
                  "selected_width_pair": {k: v for k, v in width_pairs[0].items() if k != "_points"},
                  "alternative_scales_m_per_unit": scales.tolist(),
                  "width_anchor_residual_m": float(scales[0] * width_pairs[0]["extent_relative"] - float(target)),
                  "room_length_used_for_scale": False,
                  "length_status": "partial_or_unobserved"})
    return route


def scale_all_edges(objects: list[dict[str, Any]], route: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], int, dict[str, int]]:
    scale = route.get("estimated_m_per_unit")
    scale = float(scale) if scale is not None and float(scale) > 0 else None
    scaled_objects = []
    metric_records = []
    segments = []
    counts = {axis: 0 for axis in "LWH"}
    for obj in objects:
        out = json.loads(json.dumps(obj))
        wall_mapping=None
        if obj.get("geometry_model")=="wall_plane":
            wall_mapping=wall_plane_lwh_mapping(obj.get("wall_plane") or {})
            if wall_mapping.get("axes"):
                out["local_axes"]={**(obj.get("local_axes") or {}),**wall_mapping["axes"]}
                out["wall_plane_axis_mapping"]={"status":wall_mapping["status"],
                                                  "vertical_basis":wall_mapping["vertical_basis"],
                                                  "source":"wall_plane.basis_u/basis_v z-component in room Z-up frame"}
        relative: dict[str, Any] = {}
        estimate: dict[str, float | None] = {}
        uncertainty: dict[str, Any] = {}
        intervals: dict[str, Any] = {}
        dimension_confidence: dict[str, float | None] = {}
        dimension_scope_confidence: dict[str, float | None] = {}
        dimension_confidence_components: dict[str, Any] = {}
        for axis in "LWH":
            rel, source_field = _relative_edge(obj, axis)
            dim = (obj.get("dimensions") or {}).get(axis) or {}
            if rel is None:
                relative[axis] = None
                estimate[axis] = None
                intervals[axis] = None
                dimension_confidence[axis] = None
                dimension_scope_confidence[axis] = None
                dimension_confidence_components[axis] = None
                uncertainty[axis] = {"geometry_sigma_vggt_units": dim.get("uncertainty"),
                                     "scale_ci95": route.get("ci95"),
                                     "combined_interval_95_m": None,
                                     "reason": "V2.1 relative edge unavailable; no value imputed"}
                continue
            counts[axis] += 1
            value_m = rel * scale if scale is not None else None
            fusion_counts=obj.get("extent_fusion_view_count") or {}
            fusion_spread=obj.get("extent_fusion_view_spread95") or {}
            confidence_audit=evidence_adjusted_axis_confidence(
                dim.get("confidence"),rel,obj.get("observed_views"),
                obj.get("truncated_observation_fraction"),
                obj.get("qwen_full_visibility_fraction"),
                fusion_counts.get(axis),fusion_spread.get(axis))
            dimension_confidence[axis]=confidence_audit["score"]
            dimension_scope_confidence[axis]=confidence_audit["scope_confidence"]
            dimension_confidence_components[axis]=confidence_audit["components"]
            relative[axis] = {"value": rel, "unit": "VGGT units", "source_field": source_field,
                              "confidence": confidence_audit["score"],
                              "scope_confidence":confidence_audit["scope_confidence"],
                              "confidence_components":confidence_audit["components"],
                              "uncertainty": dim.get("uncertainty"),
                              "identifiability_v21": dim.get("identifiability")}
            estimate[axis] = value_m
            intervals[axis] = None
            sigma = dim.get("uncertainty")
            try:
                sigma_value = float(sigma) if sigma is not None else None
            except (TypeError, ValueError):
                sigma_value = None
            uncertainty[axis] = {"geometry_sigma_vggt_units": sigma_value,
                                 "geometry_sigma_m_at_candidate_scale": (sigma_value * scale
                                                                         if sigma_value is not None and scale is not None else None),
                                 "scale_ci95": route.get("ci95"),
                                 "combined_interval_95_m": None,
                                 "kind": "geometry-only propagation; room-length/width scale uncertainty is unquantified"}

        line_segments = []
        center = obj.get("center")
        local_axes = obj.get("local_axes") or {}
        if isinstance(center, list) and len(center) == 3:
            c = [float(x) for x in center]
            for axis in "LWH":
                if relative[axis] is None:
                    continue
                vector = _axis_vector((out.get("local_axes") or local_axes).get(axis))
                if vector is None:
                    continue
                rel = float(relative[axis]["value"])
                p0 = [c[i] - 0.5 * rel * vector[i] for i in range(3)]
                p1 = [c[i] + 0.5 * rel * vector[i] for i in range(3)]
                mline = ([[scale * x for x in p0], [scale * x for x in p1]] if scale is not None else None)
                line = {"physical_object_id": obj.get("physical_object_id"), "axis": axis,
                        "relative_length_vggt_units": rel,
                        "relative_endpoints_vggt_units": [p0, p1],
                        "estimated_length_m": estimate[axis], "estimated_endpoints_m": mline,
                        "scale_source": route.get("route"), "scale_confidence": route.get("confidence", "low")}
                line_segments.append(line)
                segments.append(line)
        out["relative_dimensions"] = {axis: (relative[axis]["value"] if relative[axis] else None) for axis in "LWH"}
        out["estimated_dimensions_m"] = estimate
        out["dimension_confidence"] = dimension_confidence
        out["dimension_scope_confidence"] = dimension_scope_confidence
        out["dimension_confidence_components"] = dimension_confidence_components
        out["scale_source"] = route.get("status")
        out["scale_confidence"] = route.get("confidence", "low")
        out["metric_label_status"] = "approximate_estimated_not_measured" if scale is not None else "relative_only"
        out["axis_segments_metric"] = line_segments
        scaled_objects.append(out)
        metric_records.append({"physical_object_id": obj.get("physical_object_id"),
                               "room_id": obj.get("room_id"), "room_type": obj.get("room_type"),
                               "category": obj.get("category"), "name": obj.get("name"),
                               "relative_dimensions": relative,
                               "estimated_dimensions_m": estimate,
                               "dimension_confidence":dimension_confidence,
                               "dimension_scope_confidence":dimension_scope_confidence,
                               "dimension_confidence_components":dimension_confidence_components,
                               "estimated_dimensions_interval95_m": intervals,
                               "uncertainty": uncertainty,
                               "scale_source": route.get("route"),
                               "scale_status": route.get("status"),
                               "scale_confidence": route.get("confidence", "low"),
                               "identifiability": "relative_edge_scaled_with_low_confidence_scale" if scale else "not_metric_identifiable",
                               "supporting_anchors": route.get("supporting_anchors", []),
                               "geometry_model": obj.get("geometry_model"),
                               "local_axes": out.get("local_axes"),
                               "wall_plane": obj.get("wall_plane") if obj.get("geometry_model")=="wall_plane" else None,
                               "wall_plane_axis_mapping": out.get("wall_plane_axis_mapping"),
                               "surface_completeness": obj.get("surface_completeness"),
                               "observed_views": obj.get("observed_views"),
                               "axis_segments": line_segments,
                               "used_ground_truth": False})
    metric_doc = {"schema_version": "1.0", "module": "V2.1 cuboid edge metre conversion",
                  "scale_m_per_vggt_unit": scale, "scale_ci95": route.get("ci95"),
                  "scale_confidence": route.get("confidence", "low"),
                  "geometry_confidence_method":"observed-extent confidence combines fit stability with positive complete-view consensus; dimension scope completeness and low metric-scale confidence are separate",
                  "metric_labels_enabled": False, "objects": metric_records,
                  "relative_edges_by_axis": counts, "scaled_edges_by_axis": counts,
                  "used_ground_truth": False}
    segment_doc = {"schema_version": "1.0", "coordinate_frame": "V2.1 R01; X/Y horizontal, Z up",
                   "units": "VGGT units and estimated metres", "segments": segments,
                   "used_ground_truth": False}
    return {"objects": scaled_objects, "metric_doc": metric_doc, "segment_doc": segment_doc,
            "estimated_edge_count": sum(counts.values()), "edge_counts": counts}


def run(args: argparse.Namespace) -> dict[str, Any]:
    project_root = args.project_root.resolve()
    run_root = project_root / "runs" / args.run_id
    if run_root.exists():
        raise FileExistsError(f"route-specific run already exists: {run_root}")
    run_root.mkdir(parents=True, exist_ok=False)
    v21 = args.v21_root.resolve()
    anchor_path = args.anchor_config.resolve()
    wall_path = args.wall_config.resolve()
    length_path = args.length_config.resolve()
    if not (v21 / "FINAL_PREDICTIONS_FROZEN.json").is_file():
        raise FileNotFoundError(v21 / "FINAL_PREDICTIONS_FROZEN.json")
    frozen_path = v21 / "FINAL_PREDICTIONS_FROZEN.json"
    frozen_sum = (v21 / "FINAL_PREDICTIONS_FROZEN.sha256").read_text(encoding="ascii").split()[0]
    if sha256_file(frozen_path) != frozen_sum:
        raise RuntimeError("input prediction freeze checksum does not verify")
    freeze_doc=read_json(frozen_path)
    derived_geometry=freeze_doc.get("freeze_schema")=="GeoFactor OfficeBlind V2.5 corrected geometry input v1"
    source_v21_freeze_sha256=freeze_doc.get("source_v21_freeze_sha256")
    refinement_manifest_path=v21/"geometry_refinement_manifest.json"
    if derived_geometry:
        if not source_v21_freeze_sha256 or not refinement_manifest_path.is_file():
            raise RuntimeError("corrected geometry freeze is missing its source freeze or refinement manifest")
        if sha256_file(refinement_manifest_path)!=freeze_doc.get("geometry_refinement_manifest_sha256"):
            raise RuntimeError("geometry refinement manifest checksum does not verify")
    import yaml
    anchor = yaml.safe_load(anchor_path.read_text(encoding="utf-8")) or {}
    wall_cfg = yaml.safe_load(wall_path.read_text(encoding="utf-8")) or {}
    length_cfg = yaml.safe_load(length_path.read_text(encoding="utf-8")) or {}
    room_config = anchor.get("room_anchors", {}).get("dimensions", {})
    required_anchors = required_room_anchors(args.route)
    if not all(room_config.get(k, {}).get("value_m") for k in required_anchors):
        raise ValueError(f"standalone route {args.route} requires room anchors: {required_anchors}")

    cloud = np.load(v21 / "room_cloud_aux.npz", allow_pickle=False)
    points = np.asarray(cloud["xyz"], dtype=np.float64)
    camera_doc = read_json(v21 / "camera_poses.json")
    cameras = np.asarray([row["camera_center_room"] for row in camera_doc.get("poses", [])], dtype=np.float64)
    prediction = read_json(v21 / "predictions.json")
    assoc = read_json(v21 / "instance_associations.json")

    if args.route == "room_width":
        route = solve_room_width_only(points, cameras, prediction.get("objects", []), anchor,
                                      wall_cfg["room_wall"], seed=int(wall_cfg.get("seed", 42)))
        route.update({"room_length_input_m": room_config.get("room_length", {}).get("value_m"),
                      "room_width_input_m": room_config["room_width"]["value_m"],
                      "room_width_source": room_config["room_width"].get("source"),
                      "room_width_user_confirmed": bool(room_config["room_width"].get("user_confirmed", False)),
                      "room_width_document_verified": bool(room_config["room_width"].get("documentation_verified", False)),
                      "width_anchor_used": route.get("estimated_m_per_unit") is not None})
    elif args.route == "room_length":
        route = solve_room_length(points, cameras, anchor, length_cfg,
                                  seed=int(length_cfg.get("seed", 42)),
                                  objects=prediction.get("objects", []))
        route.update({"route": "room_length_door_window_route",
                      "room_length_input_m": room_config["room_length"]["value_m"],
                      "room_width_input_m": room_config.get("room_width", {}).get("value_m"),
                      "room_width_input_used": False, "width_anchor_used": False})
    elif args.route == "both":
        full_route = solve_v22_room_anchors(points, cameras, anchor, wall_cfg["room_wall"],
                                            boot=int(wall_cfg.get("bootstrap", 500)),
                                            seed=int(wall_cfg.get("seed", 42)),
                                            objects=prediction.get("objects", []))[0]
        length_route = solve_room_length(points, cameras, anchor, length_cfg,
                                         seed=int(length_cfg.get("seed", 42)),
                                         objects=prediction.get("objects", []))
        pair = (full_route.get("width_axis_evidence") or {}).get("selected_width_pair") or {}
        width_pair_supported = (full_route.get("estimated_m_per_unit") is not None
                                and pair.get("status") == "complete_candidate")
        length_complete = (length_route.get("status") == "estimated_from_room_length_wall_pairs"
                           and length_route.get("estimated_m_per_unit") is not None)
        if full_route.get("status") == "estimated_from_observed_wall_pairs" and full_route.get("estimated_m_per_unit") is not None:
            route = {**full_route, "route": "both_room_anchors_joint_wall_pairs",
                     "selected_route": "room_length_and_room_width",
                     "room_length_used_for_scale": True, "room_width_used": True,
                     "fusion_effect": True}
        elif width_pair_supported:
            route = {**full_route,
                     "route": "both_room_anchors_single_route_fallback",
                     "v22_joint_solver_status": full_route.get("status"),
                     "status": "single_route_fallback_room_width_length_partial",
                     "selected_route": "room_width",
                     "supporting_anchors": ["room_width"],
                     "room_length_used_for_scale": False,
                     "room_width_used": True,
                     "room_length_partial_diagnostic": length_route,
                     "fusion_effect": False,
                     "fusion_reason": "V2.2 joint fit fell back to complete width wall-pair support; longitudinal room-length geometry is partial, so no forced average."}
        elif length_complete:
            route = {**length_route,
                     "route": "both_room_anchors_single_route_fallback",
                     "selected_route": "room_length",
                     "room_length_used_for_scale": True,
                     "room_width_used": False,
                     "width_anchor_diagnostic": full_route,
                     "fusion_effect": False,
                     "fusion_reason": "Only the room-length wall-pair route passed the completeness gate."}
        elif length_route.get("estimated_m_per_unit") is not None:
            route = {**length_route,
                     "route": "both_room_anchors_length_partial_diagnostic",
                     "selected_route": None,
                     "room_length_used_for_scale": False,
                     "room_width_used": False,
                     "diagnostic_candidate_m_per_unit": length_route.get("estimated_m_per_unit"),
                     "estimated_m_per_unit": None,
                     "confidence": "unreliable",
                     "width_anchor_diagnostic": full_route,
                     "fusion_effect": False,
                     "fusion_reason": "Neither dimension route has complete wall-pair support; candidates retained without a fused scale."}
        else:
            route = {"route": "both_room_anchors", "status": "no_supported_metric_route",
                     "estimated_m_per_unit": None, "confidence": "unreliable",
                     "supporting_anchors": [], "metric_labels_enabled": False,
                     "room_length_diagnostic": length_route, "room_width_diagnostic": full_route,
                     "fusion_effect": False, "used_ground_truth": False}
        route.update({"anchor_inputs": ["room_length", "room_width"],
                      "room_length_input_m": room_config["room_length"]["value_m"],
                      "room_width_input_m": room_config["room_width"]["value_m"],
                      "room_width_source": room_config["room_width"].get("source"),
                      "room_width_user_confirmed": bool(room_config["room_width"].get("user_confirmed", False)),
                      "room_width_document_verified": bool(room_config["room_width"].get("documentation_verified", False))})
    else:
        raise ValueError("route must be room_length, room_width, or both")
    route["units"] = "metres per VGGT unit"
    route["metric_labels_enabled"] = False
    route["used_ground_truth"] = False
    route["geometry_input_mode"]="category_corrected_reprocess_from_frozen_model_outputs" if derived_geometry else "original_v21_frozen_geometry"
    if source_v21_freeze_sha256:
        route["source_v21_freeze_sha256"]=source_v21_freeze_sha256
    scaled = scale_all_edges(prediction.get("objects", []), route)
    scale = route.get("estimated_m_per_unit")

    write_json(run_root / "scale_route.json", route)
    write_json(run_root / "predictions_metric.json", {
        "room_id": prediction.get("room_id"), "room_type": prediction.get("room_type"),
        "protocol_id": (f"standalone_v25_corrected_geometry_edge_meter_{args.route}" if derived_geometry
                        else f"standalone_v21_edge_meter_{args.route}"),
        "geometry_input_mode":route["geometry_input_mode"],
        "dimension_confidence_method":"observed-extent evidence can rise with consistent complete-view support; scope and metric-scale confidence are separate",
        "units": "metres estimated (approximate; low-confidence room anchor)",
        "scale_status": route.get("status"), "scale": scale, "scale_ci95": route.get("ci95"),
        "scale_confidence": route.get("confidence"), "metric_labels_enabled": False,
        "objects": scaled["objects"], "ground_truth_used": False})
    write_json(run_root / "object_metric_dimensions.json", scaled["metric_doc"])
    write_json(run_root / "object_axis_segments_metric.json", scaled["segment_doc"])
    room_doc = {"room_id": prediction.get("room_id"), "room_type": prediction.get("room_type"),
                "units": "VGGT arbitrary units", "scale_status": "partial_extent",
                "room_extent_horizontal_vertical": {"X": None, "Y": None, "status": "partial_extent"},
                "calibration_inputs_excluded": [args.route],
                "room_length_width_calibration_inputs_excluded_from_accuracy": True,
                "ground_truth_used": False}
    write_json(run_root / "room_reconstruction.json", room_doc)
    shutil.copy2(v21 / "instance_associations.json", run_root / "instance_associations.json")
    _csv(run_root / "furniture_dimensions.csv", scaled["metric_doc"]["objects"])
    write_json(run_root / "scale_application_audit.json", {
        "formula": "estimated_edge_m = s * V2.1 observed_extent_relative (all non-null L/W/H edges)",
        "route": args.route, "scale_m_per_vggt_unit": scale,
        "dimension_confidence_method":"observed-extent evidence score; scope and metric-scale confidence are reported separately",
        "room_length_input_m": room_config.get("room_length", {}).get("value_m"),
        "room_width_input_m": room_config.get("room_width", {}).get("value_m"),
        "room_width_input_source": room_config.get("room_width", {}).get("source"),
        "room_width_user_confirmed": bool(room_config.get("room_width", {}).get("user_confirmed", False)),
        "room_width_document_verified": bool(room_config.get("room_width", {}).get("documentation_verified", False)),
        "metric_labels_enabled": False, "edge_counts": scaled["edge_counts"],
        "no_confidence_or_view_threshold_applied_to_existing_edges": True,
        "missing_relative_edges_remain_null": True, "used_ground_truth": False})

    v22_root = args.v22_source.resolve()
    v21_files = ["FINAL_PREDICTIONS_FROZEN.json", "FINAL_PREDICTIONS_FROZEN.sha256",
                 "room_cloud_aux.npz", "camera_poses.json", "predictions.json", "instance_associations.json"]
    if derived_geometry:
        role_by_name={"FINAL_PREDICTIONS_FROZEN.json":"corrected geometry input freeze manifest",
                      "FINAL_PREDICTIONS_FROZEN.sha256":"corrected geometry freeze checksum",
                      "predictions.json":"reprocessed predictions from cached V2.1 observations",
                      "instance_associations.json":"reprocessed associations from cached V2.1 observations",
                      "room_cloud_aux.npz":"original V2.1 frozen geometry/cloud input",
                      "camera_poses.json":"original V2.1 frozen camera input"}
    else:
        role_by_name={name:f"V2.1 frozen input: {name}" for name in v21_files}
    files = [{"path": str(v21 / name), "role": role_by_name[name],
              "bytes": (v21 / name).stat().st_size, "sha256": sha256_file(v21 / name)} for name in v21_files]
    if derived_geometry:
        files.append({"path":str(refinement_manifest_path),"role":"corrected geometry refinement provenance",
                      "bytes":refinement_manifest_path.stat().st_size,"sha256":sha256_file(refinement_manifest_path)})
    files.extend([{"path": str(path), "role": role, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                  for path, role in ((anchor_path, "V2.5 versioned room-length/room-width config"),
                                     (wall_path, "copied V2.2 wall-pair method settings"),
                                     (length_path, "user-corrected V2.2 room-length settings"))])
    confidence_manifest_path=v21/"dimension_confidence_manifest.json"
    confidence_manifest_sha256=None
    if confidence_manifest_path.is_file():
        confidence_manifest_sha256=sha256_file(confidence_manifest_path)
        files.append({"path":str(confidence_manifest_path),"role":"dimension confidence method and code provenance",
                      "bytes":confidence_manifest_path.stat().st_size,"sha256":confidence_manifest_sha256})
    input_manifest = {"schema_version": "1.0", "route": args.route,
                      "files": files,
                      "geometry_input_mode":"category_corrected_reprocess_from_frozen_model_outputs" if derived_geometry else "original_v21_frozen_geometry",
                      "source_v21_freeze_sha256":source_v21_freeze_sha256,
                      "dimension_confidence_manifest_sha256":confidence_manifest_sha256,
                      "data_isolation": {"furniture_measurements_read": False,
                                         "furniture_measurement_photos_read": False,
                                         "sealed_ground_truth_read_in_inference": False,
                                         "room_length_and_width_from_versioned_config": all(bool(room_config.get(k, {}).get("value_m")) for k in ("room_length", "room_width")),
                                         "room_width_value_from_input_config_m": room_config.get("room_width", {}).get("value_m"),
                                         "room_width_value_user_confirmed": bool(room_config.get("room_width", {}).get("user_confirmed", False)),
                                         "room_width_measurement_uncertainty_known": room_config.get("room_width", {}).get("measurement_uncertainty_m") is not None,
                                         "room_width_used_by_this_route": (args.route == "room_width"
                                                                            or bool(route.get("width_anchor_used") or route.get("room_width_used"))),
                                         "room_length_used_by_this_route": (args.route == "room_length"
                                                                            or bool(route.get("room_length_used_for_scale") or route.get("room_length_anchor_used"))),
                                         "gpu_used": False, "model_forward_rerun": False}}
    write_json(run_root / "input_manifest.json", input_manifest)
    route_report = {"status": "COMPLETED_LOW_CONFIDENCE_STANDALONE_EDGE_METER_ROUTE",
                    "run_id": run_root.name, "route": args.route,
                    "scale_m_per_vggt_unit": scale, "scale_status": route.get("status"),
                    "confidence": route.get("confidence"), "ci95": route.get("ci95"),
                    "edge_counts": scaled["edge_counts"], "estimated_edge_count": scaled["estimated_edge_count"],
                    "n_objects": len(scaled["objects"]), "used_ground_truth": False,
                    "data_isolation": input_manifest["data_isolation"],
                    "input_manifest_sha256": sha256_file(run_root / "input_manifest.json"),
                    "environment": environment_record()}
    write_json(run_root / "run.json", route_report)
    return route_report


def main() -> int:
    parser = argparse.ArgumentParser(description="V2.5 standalone V2.1 cuboid-edge-to-metre module with room length/width inputs.")
    parser.add_argument("--v21-root", type=Path, required=True)
    parser.add_argument("--anchor-config", type=Path, required=True)
    parser.add_argument("--wall-config", type=Path, required=True)
    parser.add_argument("--length-config", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--v22-source", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--route", choices=("room_length", "room_width", "both"), required=True)
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({"status": result["status"], "run_id": result["run_id"],
                      "route": result["route"], "scale": result["scale_m_per_vggt_unit"],
                      "estimated_edge_count": result["estimated_edge_count"], "gpu_used": False}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
