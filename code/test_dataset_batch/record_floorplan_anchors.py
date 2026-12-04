from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def record(catalog_path: Path, batch_root: Path) -> dict:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    case_by_key = {(x.get("floorplan_id"), x["room_type"]): x for x in catalog["cases"]}
    geometry = {"schema_version": "1.0", "case_id": "test_dataset_batch_2026-12-04",
                "source_policy": "explicit plan dimension labels only; no lengths/widths derived from area",
                "extraction_method": "manual visual transcription of printed labels; Qwen OCR is a separate proposal and must be checked",
                "automated_ocr_status": "not_run_yet",
                "wall_line_detection_status": "not_run",
                "dimension_line_detection_status": "manual_reviewed_dimension_segments",
                "dimension_text_room_matching_status": "manual room-label association recorded in anchor ledger",
                "plan_to_3d_registration_status": "not_performed; no pixel-to-3D homography is claimed",
                "pixel_to_metre_status": "not_required_for explicit metric dimension labels; numeric mm labels converted to metres",
                "ground_truth_used": False, "floorplans": []}
    anchors = {"schema_version": "1.0", "unit": "m", "anchors": [],
               "area_only_rooms_rejected_as_non_unique": [], "unobserved_plan_rooms": [],
               "ground_truth_used": False}
    routes = {"schema_version": "1.0", "route": "A2_floorplan", "cases": [],
              "ground_truth_used": False}
    for plan in catalog.get("floorplans", []):
        img = batch_root / "floorplans" / f"{plan['floorplan_id']}.jpg"
        if not img.is_file():
            raise FileNotFoundError(img)
        plan_doc = {"floorplan_id": plan["floorplan_id"], "source_path": plan["source_path"],
                    "local_copy": str(img), "source_sha256": sha256(img),
                    "extraction_method": plan["extraction_method"],
                    "dimension_labels": sorted({int(d) for room in plan.get("anchors", [])
                                                 for d in room.get("dimension_labels_mm", [])}),
                    "rooms": []}
        for room in plan.get("anchors", []):
            case = case_by_key.get((plan["floorplan_id"], room["room_type"]))
            photo_case = bool(case and case.get("static_paths"))
            row = {**room, "source_floorplan_id": plan["floorplan_id"],
                   "source_sha256": sha256(img), "used_for_scale_calibration": bool(photo_case),
                   "use_as_independent_accuracy_target": False,
                   "dimension_uncertainty_m": None,
                   "anchor_status_for_photos": ("explicit_dimension_input_geometry_pending" if photo_case
                                                  else "dimensioned_on_plan_but_no_room_photo")}
            anchors["anchors"].append(row)
            plan_doc["rooms"].append(row)
            routes["cases"].append({"case_id": case["case_id"] if case else None,
                                    "floorplan_id": plan["floorplan_id"], "room_type": room["room_type"],
                                    "status": row["anchor_status_for_photos"],
                                    "input_length_m": room["room_length_m"],
                                    "input_width_m": room["room_width_m"],
                                    "estimated_scale_before_geometry_run": None,
                                    "estimated_scale_status": "pending_room_geometry" if photo_case else "not_applicable_no_room_photo"})
        geometry["floorplans"].append(plan_doc)
        for room in plan.get("unanchored_plan_rooms", []):
            anchors["area_only_rooms_rejected_as_non_unique"].append(
                {"floorplan_id": plan["floorplan_id"], **room, "used_for_scale_calibration": False})
        for room in plan.get("unobserved_plan_rooms", []):
            anchors["unobserved_plan_rooms"].append({"floorplan_id": plan["floorplan_id"], **room,
                                                      "used_for_scale_calibration": False})
    for case in catalog["cases"]:
        if case.get("floorplan_id") is None:
            routes["cases"].append({"case_id": case["case_id"], "floorplan_id": None,
                                    "room_type": case["room_type"], "status": "not_configured_no_floorplan_anchor",
                                    "input_length_m": None, "input_width_m": None,
                                    "estimated_scale_before_geometry_run": None})
    for name, doc in (("floorplan_geometry.json", geometry),
                      ("floorplan_dimension_anchors.json", anchors),
                      ("floorplan_registration.json", {
                          "schema_version": "1.0", "status": "not_performed",
                          "reason": "V2.5 batch consumes explicit room-dimension labels as scale anchors; it does not claim plan-pixel to 3D-room registration",
                          "registration_transform": None, "ground_truth_used": False}),
                      ("scale_route_A_floorplan.json", routes)):
        (batch_root / name).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"floorplans": len(geometry["floorplans"]), "anchors": len(anchors["anchors"]),
            "metric_anchor_cases": sum(bool(x.get("case_id")) and x["status"].startswith("explicit")
                                        for x in routes["cases"])}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(record(args.catalog, args.batch_root), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
