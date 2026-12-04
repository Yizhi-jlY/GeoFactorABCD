from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))

from build_file_viewer import build as build_viewer
from freeze_predictions_v2_5 import freeze
from scene_relations import generate as generate_scene_relations
from metric_scale.common import read_json, write_json
from metric_scale.v21_cuboid_meter import run as run_meter


DEFAULT_ANCHOR = ROOT / "config" / "metric_scale_v25" / "metric_anchor_config.yaml"
WALL_CONFIG = ROOT / "config" / "metric_scale_v25" / "room_wall_method.yaml"
LENGTH_CONFIG = ROOT / "config" / "metric_scale_v25" / "room_length_method.yaml"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _positive(value: float | None, label: str) -> None:
    if value is not None and value <= 0:
        raise ValueError(f"{label} must be greater than zero")


def _route_for(args: argparse.Namespace, config: dict[str, Any]) -> str:
    if args.route != "auto":
        route = args.route
    elif args.room_length_m is not None and args.room_width_m is None:
        route = "room_length"
    elif args.room_width_m is not None and args.room_length_m is None:
        route = "room_width"
    else:
        route = "both"
    dims = config.get("room_anchors", {}).get("dimensions", {})
    required = {"room_length": ("room_length",), "room_width": ("room_width",),
                "both": ("room_length", "room_width")}[route]
    absent = [key for key in required if not dims.get(key, {}).get("value_m")]
    if absent:
        raise ValueError(f"route {route} requires explicit anchor input(s): {', '.join(absent)}")
    return route


def _make_anchor_config(args: argparse.Namespace, run_id: str) -> Path:
    if not DEFAULT_ANCHOR.is_file():
        raise FileNotFoundError(DEFAULT_ANCHOR)
    config = yaml.safe_load(DEFAULT_ANCHOR.read_text(encoding="utf-8")) or {}
    dims = config.setdefault("room_anchors", {}).setdefault("dimensions", {})
    provided = {"room_length": args.room_length_m, "room_width": args.room_width_m}
    for key, value in provided.items():
        if value is not None:
            _positive(value, key)
            dims.setdefault(key, {})["value_m"] = float(value)
            dims[key]["source"] = "user-supplied V2.5 command-line calibration input"
            dims[key]["user_confirmed"] = True
            dims[key]["use_for_scale_calibration"] = True
            dims[key]["use_as_independent_test_target"] = False
            uncertainty = getattr(args, f"{key}_uncertainty_m")
            dims[key]["measurement_uncertainty_m"] = uncertainty
    if args.room_length_m is not None and args.room_width_m is None:
        dims["room_width"] = {"value_m": None, "axis": "y", "measurement_uncertainty_m": None,
                               "source": "not supplied for this single-anchor run",
                               "use_for_scale_calibration": False, "use_as_independent_test_target": False}
    elif args.room_width_m is not None and args.room_length_m is None:
        dims["room_length"] = {"value_m": None, "axis": "x", "measurement_uncertainty_m": None,
                               "source": "not supplied for this single-anchor run",
                               "use_for_scale_calibration": False, "use_as_independent_test_target": False}
    route = _route_for(args, config)
    out_dir = ROOT / "config" / "metric_scale_v25" / "run_configs"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run_id}_room_anchors.yaml"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite run config: {path}")
    config["project"] = "GeoFactor_OfficeBlind_V2.5"
    config["workflow_route"] = route
    config["data_isolation"] = {
        "allow_office_furniture_measurement_values_during_inference": False,
        "allow_office_furniture_tape_measurement_photos_during_inference": False,
        "allow_sealed_ground_truth_during_inference": False,
        "allow_hidden_furniture_measurements_for_parameter_tuning": False,
        "room_dimensions_used_as_independent_accuracy_targets": False,
        "freeze_prediction_artifacts_before_independent_evaluation": True,
    }
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _merge_viewer_prediction(run_root: Path) -> Path:
    base = read_json(ROOT / "predictions.json")
    metric_doc = read_json(run_root / "object_metric_dimensions.json")
    metric_by_id = {obj["physical_object_id"]: obj for obj in metric_doc.get("objects", [])}
    merged = copy.deepcopy(base)
    merged["protocol_id"] = "GeoFactor OfficeBlind V2.5 · V2.1 geometry with estimated metric labels"
    route = read_json(run_root / "scale_route.json")
    merged["scale_status"] = route.get("status", "not metric identifiable")
    merged["scale_m_per_vggt_unit"] = route.get("estimated_m_per_unit")
    merged["scale_confidence"] = route.get("confidence", "low")
    merged["metric_label_rendering_enabled"] = True
    merged["metric_labels_enabled"] = False
    merged["metric_label_status"] = "approximate_estimated_not_measured"
    merged["objects"] = []
    for obj in base.get("objects", []):
        record = metric_by_id.get(obj.get("physical_object_id"))
        if record is None:
            raise RuntimeError(f"metric output missing V2.1 object {obj.get('physical_object_id')}")
        item = copy.deepcopy(obj)
        for key in ("relative_dimensions", "estimated_dimensions_m", "estimated_dimensions_interval95_m",
                    "uncertainty", "scale_source", "scale_status", "scale_confidence",
                    "identifiability", "supporting_anchors", "metric_label_status", "axis_segments",
                    "local_axes", "wall_plane_axis_mapping", "dimension_confidence",
                    "dimension_scope_confidence", "dimension_confidence_components"):
            if key in record:
                item[key] = copy.deepcopy(record[key])
        merged["objects"].append(item)
    path = run_root / "predictions_v2_5.json"
    path.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _write_run_report(run_root: Path, route_run: dict[str, Any], freeze_doc: dict[str, Any],
                      viewer_manifest: dict[str, Any]) -> None:
    route = read_json(run_root / "scale_route.json")
    geometry_refinement_path=ROOT/"geometry_refinement_manifest.json"
    if geometry_refinement_path.is_file():
        refinement=read_json(geometry_refinement_path)
        geometry_line=("- Geometry was reprocessed from cached V2.1 blind model outputs using category-based model selection and robust complete-view extent fusion; "
                       f"source V2.1 freeze SHA-256 `{refinement.get('source_v21_freeze_sha256')}`. "
                       "No Qwen, SAM3, UniDepth or VGGT forward pass was rerun.")
    else:
        geometry_line="- V2.1 centers, axes, relative extents, observed RGB points and line geometry are preserved. The viewer uses the metric estimates only for label text."
    lines = [
        "# OfficeBlind V2.5 metric-scale run",
        "",
        f"- Run: `{run_root.name}`",
        f"- Route: `{route.get('route')}`; selected route: `{route.get('selected_route', route.get('route'))}`",
        f"- Scale: `{route.get('estimated_m_per_unit')}` metres per VGGT unit",
        f"- Confidence: `{route.get('confidence', 'low')}`; labels are approximate estimates, not measured values",
        f"- Objects: {route_run['n_objects']}; converted edges: {route_run['estimated_edge_count']} ({route_run['edge_counts']})",
        f"- Freeze SHA-256: `{_sha256(run_root / 'FINAL_PREDICTIONS_FROZEN.json')}`",
        f"- Viewer: `{viewer_manifest['viewer']}` ({viewer_manifest['viewer_bytes']} bytes)",
        geometry_line,
        "- Per-axis geometry confidence is an evidence score; view-scope coverage and room-scale confidence are shown separately, and the confidence score is not a calibrated probability.",
        "- Room anchors are explicit local calibration inputs recorded in the route config; no office-specific dimensions are embedded in this source release.",
        "- No office furniture measurements or sealed evaluator values were used during inference.",
        "- Run the independent evaluator only after this freeze; do not use its results to tune the route.",
        "",
    ]
    (run_root / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    _positive(args.room_length_m, "room_length_m")
    _positive(args.room_width_m, "room_width_m")
    if args.scene_relations_config is not None and not args.scene_relations_config.is_file():
        raise FileNotFoundError(args.scene_relations_config)
    for label in ("room_length_uncertainty_m", "room_width_uncertainty_m"):
        value = getattr(args, label)
        if value is not None and value < 0:
            raise ValueError(f"{label} must be zero or greater")
    if not args.run_id or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in args.run_id):
        raise ValueError("run_id may contain only letters, digits, underscores and hyphens")
    if not ROOT.joinpath("FINAL_PREDICTIONS_FROZEN.json").is_file():
        raise FileNotFoundError("V2.1 frozen predictions are missing from the V2.5 baseline copy")
    if not WALL_CONFIG.is_file() or not LENGTH_CONFIG.is_file():
        raise FileNotFoundError("V2.5 room-anchor method configs are missing")
    anchor_path = _make_anchor_config(args, args.run_id)
    config = yaml.safe_load(anchor_path.read_text(encoding="utf-8")) or {}
    route = _route_for(args, config)
    result = run_meter(SimpleNamespace(
        project_root=ROOT,
        v21_root=ROOT,
        v22_source=ROOT,
        anchor_config=anchor_path,
        wall_config=WALL_CONFIG,
        length_config=LENGTH_CONFIG,
        run_id=args.run_id,
        route=route,
    ))
    run_root = ROOT / "runs" / args.run_id
    _merge_viewer_prediction(run_root)
    frozen = freeze(run_root)
    viewer_out = run_root / "viewer_v25_metric.html"
    viewer_manifest_path = run_root / "viewer_v25_metric_manifest.json"
    viewer_manifest = build_viewer(viewer_out, viewer_manifest_path, run_root / "predictions_v2_5.json")
    _write_run_report(run_root, result, frozen, viewer_manifest)
    interaction_result = None
    if args.scene_relations_config is not None:
        interaction_out = run_root / "scene_interaction_candidates"
        interaction_result = generate_scene_relations(
            run_root=run_root,
            relation_config_path=args.scene_relations_config,
            project_root=ROOT,
            output_dir=interaction_out,
        )
    result.update({
        "run_root": str(run_root),
        "viewer": str(viewer_out),
        "freeze_sha256": _sha256(run_root / "FINAL_PREDICTIONS_FROZEN.json"),
        "prediction_sha256": _sha256(run_root / "predictions_v2_5.json"),
        "viewer_sha256": viewer_manifest["viewer_sha256"],
    })
    if interaction_result is not None:
        result["scene_interaction_candidates"] = interaction_result
        with (run_root / "report.md").open("a", encoding="utf-8") as report:
            report.write("\n## Scene relations and interaction candidates\n\n")
            report.write(f"- Candidate freeze SHA-256: `{interaction_result['candidate_freeze_sha256']}`\n")
            report.write(f"- Relation candidate count: {interaction_result['relation_count']}\n")
            report.write(f"- Separate candidate Viewer: `{interaction_result['candidate_viewer']}`\n")
            report.write("- These relation-derived candidates do not modify the frozen V2.5 base predictions.\n")
    write_json(run_root / "workflow_summary.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the additive V2.5 metric workflow on frozen V2.1 geometry.")
    parser.add_argument("--run-id", default="office_v25_both_3035")
    parser.add_argument("--route", choices=("auto", "both", "room_length", "room_width"), default="auto")
    parser.add_argument("--room-length-m", type=float, default=None)
    parser.add_argument("--room-width-m", type=float, default=None)
    parser.add_argument("--room-length-uncertainty-m", type=float, default=None)
    parser.add_argument("--room-width-uncertainty-m", type=float, default=None)
    parser.add_argument("--scene-relations-config", type=Path, default=None,
                        help="optional qualitative support/contact relation config; writes separate candidates after base freeze")
    args = parser.parse_args()
    result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
