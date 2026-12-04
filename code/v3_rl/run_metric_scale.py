"""Route V3 room anchors or Qwen-selected public furniture priors to metres.

Qwen supplies evidence selection only. Numeric scale and every metric edge are
computed by deterministic geometry/statistics code, and remain approximate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from metric_scale.v21_cuboid_meter import _relative_edge, scale_all_edges
from v3_rl.furniture_prior_scale import estimate_scale


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _room_anchor_values(config_path: Path | None) -> dict[str, Any]:
    if config_path is None:
        return {}
    import yaml
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    dims = config.get("room_anchors", {}).get("dimensions", {})
    return {key: dims.get(key, {}) for key in ("room_length", "room_width")}


def _prior_evidence(objects: list[dict[str, Any]], response: dict[str, Any]) -> list[dict[str, Any]]:
    selected = list(dict.fromkeys(str(x) for x in response.get("supporting_object_ids", [])))
    by_id = {str(x.get("physical_object_id", x.get("id", ""))): x for x in objects}
    category_by_id = response.get("category_by_object", {})
    evidence = []
    for object_id in selected:
        obj = by_id.get(object_id)
        if obj is None:
            raise ValueError(f"Qwen selected an unknown physical_object_id: {object_id}")
        extents = {axis: _relative_edge(obj, axis)[0] for axis in "LWH"}
        if any(value is None for value in extents.values()):
            continue
        axis_weights = {}
        for axis in "LWH":
            dim = (obj.get("dimensions") or {}).get(axis) or {}
            score = dim.get("confidence")
            try:
                axis_weights[axis] = max(0.05, min(1.0, float(score))) if score is not None else 0.5
            except (TypeError, ValueError):
                axis_weights[axis] = 0.5
        category = category_by_id.get(object_id, obj.get("category", "other"))
        evidence.append({
            "physical_object_id": object_id,
            "category": str(category),
            "observed_extent_vggt_units": extents,
            "visibility_state": obj.get("visibility_state", "unknown"),
            "axis_weights": axis_weights,
            "sigma_log": {axis: 0.12 for axis in "LWH"},
            "qwen_selection_rationale": response.get("rationale"),
        })
    return evidence


def run(args: argparse.Namespace) -> dict[str, Any]:
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite V3 metric output: {out}")
    prediction = _read(args.predictions)
    objects = prediction.get("objects", [])
    if not isinstance(objects, list):
        raise ValueError("predictions must contain an objects list")
    anchor_values = _room_anchor_values(args.room_anchor_config)
    supplied = {}
    for name, row in anchor_values.items():
        try:
            value=float(row.get("value_m"))
        except (TypeError,ValueError):
            continue
        if value>0:
            supplied[name]=row

    if supplied:
        if args.room_scale_route is None:
            raise ValueError("room dimensions are present; supply the result of the matching V2.5 room-anchor route")
        room_route = _read(args.room_scale_route)
        scale = room_route.get("estimated_m_per_unit")
        if scale is None:
            scale = room_route.get("scale_m_per_vggt_unit")
        scale = float(scale) if scale is not None and float(scale) > 0 else None
        route = {
            "route": "room_anchor_" + "+".join(sorted(supplied)),
            "status": room_route.get("status", "room_anchor_diagnostic"),
            "estimated_m_per_unit": scale,
            "ci95": room_route.get("ci95", room_route.get("scale_ci95")),
            "confidence": room_route.get("confidence", "unreliable"),
            "supporting_anchors": room_route.get("supporting_anchors", []),
            "source_route_file": str(args.room_scale_route.resolve()),
            "room_anchor_inputs": {name: row for name, row in supplied.items()},
            "scale_source": "user_or_floorplan_room_anchor",
            "identifiability": "room_axis_anchor_solution",
            "metric_labels_enabled": False,
            "used_ground_truth": False,
        }
        route_family = "room_anchor"
    else:
        if args.qwen_scale_evidence is None or args.furniture_priors is None:
            raise ValueError("without room length/width, require Qwen evidence and public furniture priors")
        qwen = _read(args.qwen_scale_evidence)
        if qwen.get("scale_source") not in {"furniture_prior", "relative_only"}:
            raise ValueError("Qwen scale_source must be furniture_prior or relative_only")
        priors_doc = _read(args.furniture_priors)
        if priors_doc.get("split") not in {None, "train"}:
            raise ValueError("furniture prior library must come from public training split")
        if any(priors_doc.get(key) is True for key in (
                "office_measurements_used","ground_truth_used","sealed_evaluator_loaded",
                "office_furniture_measurements_loaded","furniture_measurement_photos_loaded")):
            raise ValueError("office furniture measurements are forbidden in the prior library")
        source_text=json.dumps(priors_doc,ensure_ascii=False).lower()
        if any(token in source_text for token in ("sealed_ground_truth/","sealed_evaluator/","office furniture tape")):
            raise ValueError("sealed or office-measurement source marker found in the prior library")
        prior_map=priors_doc.get("priors",priors_doc)
        valid_categories=set(prior_map)
        qwen["category_by_object"]={str(k):str(v) for k,v in qwen.get("category_by_object",{}).items()
                                    if str(v) in valid_categories}
        evidence = _prior_evidence(objects, qwen) if qwen.get("scale_source") == "furniture_prior" else []
        prior_result = estimate_scale(evidence, priors_doc.get("priors", priors_doc),
                                      bootstrap_samples=args.bootstrap, seed=args.seed,
                                      min_objects=args.min_objects, min_categories=args.min_categories)
        scale = prior_result.get("estimated_m_per_vggt_unit")
        route = {
            "route": "furniture_prior",
            "status": prior_result.get("status"),
            "estimated_m_per_unit": scale,
            "ci95": prior_result.get("scale_ci95"),
            "confidence": "medium" if prior_result.get("status") == "prior_supported_estimate" else "low",
            "supporting_anchors": prior_result.get("category_contributions", []),
            "scale_source": prior_result.get("scale_source", "public_furniture_size_priors"),
            "identifiability": prior_result.get("identifiability", "relative_only_not_identifiable"),
            "qwen_selected_object_ids": qwen.get("supporting_object_ids", []),
            "qwen_rationale": qwen.get("rationale"),
            "furniture_prior_result": prior_result,
            "metric_labels_enabled": False,
            "used_ground_truth": False,
            "office_measurements_used": False,
        }
        route_family = "furniture_prior"

    scaled = scale_all_edges(objects, route)
    metric_prediction = {
        "room_id": prediction.get("room_id"),
        "room_type": prediction.get("room_type"),
        "protocol_id": "GeoFactor_OfficeBlind_V3_metric_scale",
        "units": "approximate estimated metres; not measured",
        "scale_m_per_vggt_unit": route.get("estimated_m_per_unit"),
        "scale_ci95": route.get("ci95"),
        "scale_status": route.get("status"),
        "scale_confidence": route.get("confidence"),
        "scale_source": route.get("scale_source"),
        "metric_labels_enabled": False,
        "objects": scaled["objects"],
        "ground_truth_used": False,
    }
    summary = {
        "schema_version": "1.0",
        "status": "approximate_metric_estimate" if route.get("estimated_m_per_unit") else "relative_only_not_identifiable",
        "route_family": route_family,
        "scale_m_per_vggt_unit": route.get("estimated_m_per_unit"),
        "scale_ci95": route.get("ci95"),
        "scale_confidence": route.get("confidence"),
        "identifiability": route.get("identifiability"),
        "supporting_anchors": route.get("supporting_anchors", []),
        "relative_edges_by_axis": scaled["metric_doc"].get("relative_edges_by_axis"),
        "estimated_edges_by_axis": scaled["edge_counts"],
        "object_count": len(objects),
        "ground_truth_used": False,
        "metric_labels_enabled": False,
        "note": "Numeric scale is computed by deterministic geometry/statistics code; Qwen contributes evidence selection only.",
    }
    _write(out / "scale_route.json", route)
    _write(out / "predictions_metric.json", metric_prediction)
    _write(out / "object_metric_dimensions.json", scaled["metric_doc"])
    _write(out / "object_axis_segments_metric.json", scaled["segment_doc"])
    _write(out / "v3_metric_scale_summary.json", summary)
    output_files=[out/name for name in ("scale_route.json","predictions_metric.json",
        "object_metric_dimensions.json","object_axis_segments_metric.json","v3_metric_scale_summary.json")]
    inputs={"predictions":_sha256(args.predictions)}
    for key,path in (("room_anchor_config",args.room_anchor_config),
                     ("room_scale_route",args.room_scale_route),
                     ("qwen_scale_evidence",args.qwen_scale_evidence),
                     ("furniture_priors",args.furniture_priors)):
        inputs[key]=_sha256(path) if path is not None else None
    manifest={"freeze_schema":"GeoFactor OfficeBlind V3 metric scale candidate v1",
        "route_family":route_family,"input_sha256":inputs,
        "source_code_sha256":_sha256(Path(__file__).resolve()),
        "ground_truth_used":False,"office_measurements_used":False,
        "files":[{"path":path.name,"sha256":_sha256(path),"bytes":path.stat().st_size}
                 for path in output_files]}
    freeze_path=out/"V3_METRIC_PREDICTIONS_FROZEN.json"
    _write(freeze_path,manifest)
    (out/"V3_METRIC_PREDICTIONS_FROZEN.sha256").write_text(
        f"{_sha256(freeze_path)}  {freeze_path.name}\n",encoding="ascii")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply V3 room-anchor or furniture-prior metric scale to V2.1/V2.5 cuboids")
    parser.add_argument("--predictions", type=Path, required=True, help="frozen relative-size predictions JSON")
    parser.add_argument("--out", type=Path, required=True, help="new isolated V3 output directory")
    parser.add_argument("--room-anchor-config", type=Path, default=None)
    parser.add_argument("--room-scale-route", type=Path, default=None, help="output of the existing room_length/room_width/both solver")
    parser.add_argument("--qwen-scale-evidence", type=Path, default=None, help="scale_source and supporting_object_ids; no numeric scale")
    parser.add_argument("--furniture-priors", type=Path, default=None, help="public train-only category size distributions")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-objects", type=int, default=3)
    parser.add_argument("--min-categories", type=int, default=2)
    args = parser.parse_args()
    result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
