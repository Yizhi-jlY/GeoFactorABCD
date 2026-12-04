from __future__ import annotations

from pathlib import Path
from typing import Any


def floorplan_route_outputs(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    floor = config.get("floorplan_anchors", {})
    enabled = bool(floor.get("enabled"))
    source = floor.get("source_path")
    source_path = Path(source).expanduser() if source else None
    if not enabled or source_path is None:
        status, reason = "not_configured", floor.get("reason", "No floor plan source configured.")
    elif not source_path.is_file():
        status, reason = "configured_source_missing", "Configured floor plan file does not exist."
    else:
        status, reason = "source_available_not_processed", (
            "A floor plan was configured, but OCR/geometry registration must be completed before this route can emit anchors.")

    base = {"route": "A2_floorplan", "status": status, "reason": reason,
            "source_path": str(source_path) if source_path else None,
            "explicit_dimension_labels_only": True,
            "area_only_is_sufficient_for_unique_length_width": False,
            "used_ground_truth": False}
    geometry = {**base, "detected_wall_lines_px": [], "detected_dimension_lines_px": [],
                "detected_doors_windows_corners": [], "ocr_tokens": [],
                "processing_stages": {name: "not_run_no_configured_plan" if status == "not_configured" else "not_run"
                                       for name in ("ocr", "wall_line_detection", "dimension_line_detection",
                                                    "dimension_text_matching", "door_window_corner_detection",
                                                    "plan_to_room_registration", "pixel_to_metre_conversion")}}
    anchors = {**base, "anchors": [], "n_anchors": 0,
               "note": "No numeric dimensions are inferred from area or from office photos."}
    registration = {**base, "registration_transform": None,
                    "status": "not_configured" if status == "not_configured" else "not_registered",
                    "reason": "No floor plan was supplied or configured." if status == "not_configured" else reason}
    scale = {**base, "scale_m_per_vggt_unit": None, "metric_labels_enabled": False,
             "accepted_for_metric_fusion": False,
             "identifiability": "not_identifiable_without_explicit_dimension_anchors_and_registration"}
    return {"floorplan_geometry.json": geometry,
            "floorplan_dimension_anchors.json": anchors,
            "floorplan_registration.json": registration,
            "scale_route_A_floorplan.json": scale}
