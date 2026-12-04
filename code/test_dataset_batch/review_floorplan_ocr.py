from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _numbers(value: str | None) -> list[float]:
    if not value:
        return []
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", value)]


def review(catalog_path: Path, batch_root: Path, qwen_dir: Path) -> dict:
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    geometry_path = batch_root / "floorplan_geometry.json"
    anchor_path = batch_root / "floorplan_dimension_anchors.json"
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    anchors = json.loads(anchor_path.read_text(encoding="utf-8"))
    plan_by_id = {x["floorplan_id"]: x for x in catalog["floorplans"]}
    review_rows = []
    for plan_doc in geometry["floorplans"]:
        plan_id = plan_doc["floorplan_id"]
        proposal_path = qwen_dir / f"{plan_id}_qwen_transcription.json"
        if not proposal_path.is_file():
            raise FileNotFoundError(proposal_path)
        proposal_doc = json.loads(proposal_path.read_text(encoding="utf-8"))
        transcription = proposal_doc.get("transcription") or {}
        qwen_dimensions = sorted({int(v) for x in transcription.get("dimension_labels", [])
                                  for v in _numbers(x.get("text"))})
        manual_dimensions = sorted({int(v) for room in plan_by_id[plan_id].get("anchors", [])
                                    for v in room.get("dimension_labels_mm", [])})
        missing = sorted(set(manual_dimensions) - set(qwen_dimensions))
        qwen_areas = []
        for room in transcription.get("visible_room_labels", []):
            area_values = _numbers(room.get("area_text"))
            if area_values:
                qwen_areas.append({"room_text": room.get("text"), "area_text": room.get("area_text"),
                                   "area_value": area_values[0]})
        manual_areas = [{"room_type": a["room_type"], "area_m2": a.get("cross_check_area_m2")}
                        for a in plan_by_id[plan_id].get("anchors", [])
                        if a.get("cross_check_area_m2") is not None]
        plan_doc["qwen_transcription_proposal"] = transcription
        plan_doc["qwen_proposal_source_sha256"] = proposal_doc.get("source_sha256")
        plan_doc["qwen_missed_visual_verified_dimension_tokens_mm"] = missing
        plan_doc["calibration_inputs_taken_from_qwen_without_visual_review"] = False
        review_rows.append({"floorplan_id": plan_id, "qwen_proposal_path": str(proposal_path),
                            "qwen_dimension_tokens_mm": qwen_dimensions,
                            "manual_visual_dimension_tokens_mm": manual_dimensions,
                            "manual_tokens_missing_from_qwen": missing,
                            "qwen_area_transcription": qwen_areas,
                            "manual_area_cross_checks_only": manual_areas,
                            "dimension_room_association": "manual visual mapping; Qwen returned unknown for proximity",
                            "anchor_source_used": "visually verified plan dimension-line labels",
                            "qwen_values_used_as_calibration_inputs": False})
    geometry["automated_ocr_status"] = "Qwen3-VL transcription proposals received; calibration tokens manually checked against the supplied plan images"
    geometry["qwen_ocr_transcription_only"] = True
    anchors["ocr_review"] = review_rows
    anchors["calibration_source"] = "manual visual verification of explicit plan dimension lines; Qwen OCR proposals were not accepted without verification"
    geometry_path.write_text(json.dumps(geometry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    anchor_path.write_text(json.dumps(anchors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"n_floorplans": len(review_rows),
            "qwen_dimension_mismatches": sum(bool(x["manual_tokens_missing_from_qwen"]) for x in review_rows),
            "qwen_values_used_as_calibration_inputs": False}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--batch-root", type=Path, required=True)
    parser.add_argument("--qwen-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(review(args.catalog, args.batch_root, args.qwen_dir), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
