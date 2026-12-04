"""Create a post-freeze, visibility-filtered presentation layer.

This script reads only frozen blind predictions, their projected edges, and
blind RGB images. It never edits a frozen file and writes into a new directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from evaluator import verify_frozen


ROOT = Path(__file__).resolve().parents[1]
AXIS_COLORS = {"L": (235, 45, 45), "W": (30, 200, 70), "H": (40, 105, 245)}
MIN_EDGE_MATCH = 0.72
MIN_AXIS_CONFIDENCE = 0.65
MIN_POLYLINE_LENGTH_PX = 48.0
MAX_OBJECTS_PER_VIEW = 6


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def line_length(points: list[list[float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 5) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or
                a[3] + pad <= b[1] or b[3] + pad <= a[1])


def place_label(draw: ImageDraw.ImageDraw, points: list[list[float]], label: str,
                font: ImageFont.FreeTypeFont, size: tuple[int, int],
                occupied: list[tuple[int, int, int, int]]) -> tuple[tuple[int, int], tuple[int, int, int, int]] | None:
    mid = points[len(points) // 2]
    dx, dy = points[-1][0] - points[0][0], points[-1][1] - points[0][1]
    length = max(math.hypot(dx, dy), 1.0)
    nx, ny = -dy / length, dx / length
    offsets = [(nx * d, ny * d) for d in (22, -22, 38, -38)] + [
        (0, -28), (0, 28), (26, 0), (-26, 0), (0, -50), (0, 50)]
    for ox, oy in offsets:
        x = int(min(max(mid[0] + ox, 3), size[0] - 3))
        y = int(min(max(mid[1] + oy, 3), size[1] - 3))
        box = draw.textbbox((x, y), label, font=font, stroke_width=0)
        box = (box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3)
        if box[2] >= size[0] or box[3] >= size[1]:
            continue
        if not any(overlaps(box, other) for other in occupied):
            occupied.append(box)
            return (x, y), box
    return None


def draw_dashed(draw: ImageDraw.ImageDraw, points: list[list[float]], color: tuple[int, int, int],
                width: int = 4, dash: float = 22, gap: float = 14) -> None:
    for p0, p1 in zip(points, points[1:]):
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy)
        if length < 1:
            continue
        ux, uy = dx / length, dy / length
        pos = 0.0
        while pos < length:
            end = min(length, pos + dash)
            draw.line((p0[0] + ux * pos, p0[1] + uy * pos,
                       p0[0] + ux * end, p0[1] + uy * end), fill=color, width=width)
            pos = end + gap


def _rejection_reasons(edge: dict[str, Any]) -> list[str]:
    reasons = []
    if edge.get("status") != "visible_matched":
        reasons.append(f"visibility_status:{edge.get('status', 'missing')}")
    if float(edge.get("edge_match_score") or 0) < MIN_EDGE_MATCH:
        reasons.append("edge_match_below_strict_threshold")
    if float(edge.get("axis_confidence") or 0) < MIN_AXIS_CONFIDENCE:
        reasons.append("axis_confidence_below_threshold")
    if float(edge.get("inside_ratio") or 0) < 0.95:
        reasons.append("edge_not_fully_inside_image")
    if float(edge.get("occluded_ratio") or 0) > 0.30:
        reasons.append("edge_mostly_occluded")
    points = edge.get("polyline_px") or []
    if len(points) < 2 or line_length(points) < MIN_POLYLINE_LENGTH_PX:
        reasons.append("projected_edge_too_short")
    if edge.get("label_value") is None:
        reasons.append("dimension_not_observable")
    return reasons


def build(out_dir: Path) -> dict[str, Any]:
    frozen = verify_frozen(ROOT)
    out_dir = out_dir.resolve()
    if out_dir == ROOT or ROOT in out_dir.parents and out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"output directory must be new and empty: {out_dir}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite presentation derivative: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    annotation_path = ROOT / "dimension_annotations.json"
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    image_rows = {r["observation_id"]: r for r in csv.DictReader(
        (ROOT / "inference_image_list.csv").open(encoding="utf-8-sig", newline=""))}
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
    except Exception:
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)
        except Exception:
            font = ImageFont.load_default()

    overlay_views = []
    projected_views = []
    debug_edges = []
    summary = {"source_edge_status": {}, "drawn": 0, "filtered": 0,
               "label_collision": 0, "object_budget_filtered": 0,"alternate_edges_filtered": 0}

    for view in annotations.get("views", []):
        view_id = view["view_id"]
        projected_views.append(view)
        image_row = image_rows.get(view_id)
        if not image_row:
            for edge in view.get("edges", []):
                debug_edges.append({"physical_object_id": view["physical_object_id"],
                    "view_id": view_id, "axis": edge.get("axis"), "edge_index": edge.get("edge_index"),
                    "source_status": edge.get("status"), "draw": False,
                    "reasons": ["view_missing_from_image_manifest"]})
                summary["filtered"] += 1
            continue

        eligible = []
        for edge in view.get("edges", []):
            status = str(edge.get("status") or "missing")
            summary["source_edge_status"][status] = summary["source_edge_status"].get(status, 0) + 1
            reasons = _rejection_reasons(edge)
            if reasons:
                debug_edges.append({"physical_object_id": view["physical_object_id"],
                    "view_id": view_id, "axis": edge.get("axis"), "edge_index": edge.get("edge_index"),
                    "source_status": status, "edge_match_score": edge.get("edge_match_score"),
                    "axis_confidence": edge.get("axis_confidence"), "draw": False, "reasons": reasons})
                summary["filtered"] += 1
                continue
            points = edge["polyline_px"]
            score = (float(edge.get("edge_match_score") or 0) *
                     float(edge.get("axis_confidence") or 0) *
                     (1.0 - 0.5 * float(edge.get("occluded_ratio") or 0)))
            eligible.append((score, line_length(points), edge))

        # Keep the strongest projected edge for each physical object's local axis.
        best_axis: dict[str, tuple[float, float, dict[str, Any]]] = {}
        for candidate in eligible:
            edge = candidate[2]
            axis = str(edge.get("axis") or "")
            if axis not in best_axis or candidate[0] > best_axis[axis][0]:
                best_axis[axis] = candidate
        best_edge_keys={(axis,str(candidate[2].get("edge_index"))) for axis,candidate in best_axis.items()}
        for candidate in eligible:
            edge=candidate[2];axis=str(edge.get("axis") or "")
            if (axis,str(edge.get("edge_index"))) in best_edge_keys:continue
            debug_edges.append({"physical_object_id":view["physical_object_id"],"view_id":view_id,
                "axis":axis,"edge_index":edge.get("edge_index"),"source_status":edge.get("status"),
                "edge_match_score":edge.get("edge_match_score"),"axis_confidence":edge.get("axis_confidence"),
                "draw":False,"reasons":["lower_ranked_edge_for_same_object_axis"]})
            summary["alternate_edges_filtered"]+=1
        object_score = max((x[0] for x in best_axis.values()), default=0.0)
        # Keep candidate metadata in a local bucket shared by records for this image.
        view["_strict_candidates"] = [(object_score, view, axis, candidate)
            for axis, candidate in best_axis.items()]

    # Apply a per-image budget so dense rooms do not turn into overlapping labels.
    by_view: dict[str, list[tuple[float, dict[str, Any], str, tuple[float, float, dict[str, Any]]]]] = {}
    for rec in projected_views:
        for candidate in rec.pop("_strict_candidates", []):
            by_view.setdefault(rec["view_id"], []).append(candidate)

    for view_id, object_axis_candidates in by_view.items():
        object_quality: dict[str, float] = {}
        for quality, rec, axis, candidate in object_axis_candidates:
            pid = rec["physical_object_id"]
            object_quality[pid] = max(object_quality.get(pid, 0), quality)
        keep_ids = {pid for pid, _ in sorted(object_quality.items(), key=lambda x: (-x[1], x[0]))[:MAX_OBJECTS_PER_VIEW]}
        for quality, rec, axis, candidate in object_axis_candidates:
            pid = rec["physical_object_id"]
            edge = candidate[2]
            if pid not in keep_ids:
                debug_edges.append({"physical_object_id": pid, "view_id": view_id,
                    "axis": axis, "edge_index": edge.get("edge_index"), "source_status": edge.get("status"),
                    "edge_match_score": edge.get("edge_match_score"), "draw": False,
                    "reasons": ["view_object_budget_exceeded"]})
                summary["object_budget_filtered"] += 1

    out_images = out_dir / "annotated_strict"
    out_images.mkdir(parents=True, exist_ok=True)
    overlay_records: dict[tuple[str, str], dict[str, Any]] = {}
    chosen: dict[str, list[tuple[float, dict[str, Any], str, tuple[float, float, dict[str, Any]]]]] = {}
    for view_id, object_axis_candidates in by_view.items():
        object_quality: dict[str, float] = {}
        for quality, rec, axis, candidate in object_axis_candidates:
            object_quality[rec["physical_object_id"]] = max(object_quality.get(rec["physical_object_id"], 0), quality)
        keep_ids = {pid for pid, _ in sorted(object_quality.items(), key=lambda x: (-x[1], x[0]))[:MAX_OBJECTS_PER_VIEW]}
        chosen[view_id] = [x for x in object_axis_candidates if x[1]["physical_object_id"] in keep_ids]

    for view_id, candidates in chosen.items():
        image_row = image_rows[view_id]
        source = ROOT / "blind_input" / image_row["original_path"]
        with Image.open(source) as img:
            canvas = img.convert("RGB").copy()
        draw = ImageDraw.Draw(canvas)
        occupied: list[tuple[int, int, int, int]] = []
        for quality, rec, axis, candidate in sorted(candidates, key=lambda x: -x[0]):
            edge = candidate[2]
            points = edge["polyline_px"]
            color = AXIS_COLORS[axis]
            unit = "m" if edge.get("unit") == "m" else "rel"
            value = float(edge["label_value"])
            label = (f"{rec.get('name') or rec.get('physical_object_id')} · {rec['physical_object_id']} · "
                     f"{axis} {value:.2f} {unit} · axis {float(edge.get('axis_confidence') or 0):.2f}")
            placed = place_label(draw, points, label, font, canvas.size, occupied)
            if not placed:
                summary["label_collision"] += 1
                debug_edges.append({"physical_object_id": rec["physical_object_id"], "view_id": view_id,
                    "axis": axis, "edge_index": edge.get("edge_index"), "source_status": edge.get("status"),
                    "edge_match_score": edge.get("edge_match_score"), "axis_confidence": edge.get("axis_confidence"),
                    "draw": False, "label_collision": True, "reasons": ["no_nonoverlapping_label_position"]})
                continue
            if float(edge.get("occluded_ratio") or 0) > 0.12:
                draw_dashed(draw, points, color)
            else:
                draw.line([tuple(p) for p in points], fill=color, width=4, joint="curve")
            output_edge = {k: v for k, v in edge.items()}
            output_edge["rendered_label"] = label
            output_edge["label_px"] = list(placed[0])
            output_edge["strict_display_score"] = quality
            output_edge["metric_scale_confidence"] = "low_or_unverified" if unit != "m" else "see scale estimate"
            key = (view_id, rec["physical_object_id"])
            record = overlay_records.setdefault(key, {"view_id": view_id,
                "physical_object_id": rec["physical_object_id"], "name": rec.get("name"), "edges": []})
            record["edges"].append(output_edge)
            xy, box = placed
            draw.rectangle(box, fill=(15, 20, 26))
            draw.text(xy, label, fill=color, font=font)
            summary["drawn"] += 1
            debug_edges.append({"physical_object_id": rec["physical_object_id"], "view_id": view_id,
                "axis": axis, "edge_index": edge.get("edge_index"), "source_status": edge.get("status"),
                "edge_match_score": edge.get("edge_match_score"), "axis_confidence": edge.get("axis_confidence"),
                "draw": True, "label_collision": False, "reasons": []})

        kind = "static" if image_row["source_kind"] == "static_photo" else "video"
        target_dir = out_images / kind
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{Path(image_row['original_path']).stem}_dimensions_strict.jpg"
        canvas.save(target, quality=93, optimize=True)

    for view_id, image_row in image_rows.items():
        if view_id in chosen:
            continue
        source = ROOT / "blind_input" / image_row["original_path"]
        with Image.open(source) as img:
            canvas = img.convert("RGB")
        kind = "static" if image_row["source_kind"] == "static_photo" else "video"
        target_dir = out_images / kind
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{Path(image_row['original_path']).stem}_dimensions_strict.jpg"
        canvas.save(target, quality=93, optimize=True)

    overlay = {"schema": "GeoFactor V2.1 post-freeze strict dimension overlay v1",
        "source_prediction_freeze_sha256": sha256(ROOT / "FINAL_PREDICTIONS_FROZEN.json"),
        "source_dimension_annotations_sha256": sha256(annotation_path),
        "ground_truth_used": False, "unit_policy": "meters only when frozen metric scale is enabled; otherwise relative VGGT units",
        "edge_selection": {"min_edge_match_score": MIN_EDGE_MATCH,
            "min_axis_confidence": MIN_AXIS_CONFIDENCE,"min_projected_length_px": MIN_POLYLINE_LENGTH_PX,
            "max_objects_per_image": MAX_OBJECTS_PER_VIEW,"best_one_edge_per_object_axis": True},
        "red": "L", "green": "W", "blue": "H",
        "views": list(overlay_records.values())}
    projected = {"schema": "GeoFactor V2.1 projected edge audit v1",
        "source_prediction_freeze_sha256": overlay["source_prediction_freeze_sha256"],
        "source_dimension_annotations_sha256": overlay["source_dimension_annotations_sha256"],
        "ground_truth_used": False, "views": projected_views}
    visibility = {"schema": "GeoFactor V2.1 strict visibility debug v1",
        "source_prediction_freeze_sha256": overlay["source_prediction_freeze_sha256"],
        "ground_truth_used": False, "thresholds": overlay["edge_selection"],
        "summary": summary, "edges": debug_edges}

    (out_dir / "dimension_overlay.json").write_text(json.dumps(overlay, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "projected_edges.json").write_text(json.dumps(projected, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "visibility_debug.json").write_text(json.dumps(visibility, ensure_ascii=False, indent=2), encoding="utf-8")
    after = verify_frozen(ROOT)
    if after["prediction_files"] != frozen["prediction_files"]:
        raise RuntimeError("frozen prediction manifest changed while building the presentation overlay")
    manifest = {"status": "POSTFREEZE_PRESENTATION_DERIVATIVE", "prediction_files_modified": False,
        "prediction_freeze_sha256": sha256(ROOT / "FINAL_PREDICTIONS_FROZEN.json"),
        "dimension_overlay_sha256": sha256(out_dir / "dimension_overlay.json"),
        "projected_edges_sha256": sha256(out_dir / "projected_edges.json"),
        "visibility_debug_sha256": sha256(out_dir / "visibility_debug.json"),
        "summary": summary, "ground_truth_used": False}
    (out_dir / "presentation_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.out_dir), ensure_ascii=False))
