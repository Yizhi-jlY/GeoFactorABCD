from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def summarize(batch_root: Path) -> dict:
    inventory = json.loads((batch_root / "batch_inventory_manifest.json").read_text(encoding="utf-8"))
    rows = []
    for case in inventory["cases"]:
        case_root = batch_root / case["case_root"]
        result_files = sorted(case_root.glob("runs/*/case_result.json"), key=lambda p: p.stat().st_mtime)
        result = json.loads(result_files[-1].read_text(encoding="utf-8")) if result_files else {}
        metric_run_root = result_files[-1].parent if result_files else None
        scale_route = (json.loads((metric_run_root / "scale_route.json").read_text(encoding="utf-8"))
                       if metric_run_root and (metric_run_root / "scale_route.json").is_file() else {})
        frozen_files = sorted(case_root.glob("runs/*/FINAL_PREDICTIONS_FROZEN.json"), key=lambda p: p.stat().st_mtime)
        model_log_path = case_root / "inference_runs" / "run_001" / "run.json"
        model_log = json.loads(model_log_path.read_text(encoding="utf-8")) if model_log_path.is_file() else {}
        stages = {key: value.get("status") for key, value in model_log.get("stages", {}).items()}
        model_out = case_root / "inference_runs" / "run_001" / "model_outputs"
        qwen_count = len(list((model_out / "qwen").glob("*.json"))) if (model_out / "qwen").is_dir() else 0
        sam3_count = len(list((model_out / "sam3").glob("*.json"))) if (model_out / "sam3").is_dir() else 0
        mask_count = len(list((model_out / "sam3" / "masks").glob("*.npz"))) if (model_out / "sam3" / "masks").is_dir() else 0
        depth_count = len(list((model_out / "depth").rglob("*.npz"))) if (model_out / "depth").is_dir() else 0
        chunk_root = model_out / "vggt_chunks"
        vggt_chunk_count = len([p for p in chunk_root.iterdir() if p.is_dir()]) if chunk_root.is_dir() else 0
        observation_path = model_out / "reconstruction" / "observation_ids.json"
        merged_observation_count = len(json.loads(observation_path.read_text(encoding="utf-8"))) if observation_path.is_file() else 0
        rows.append({
            "case_id": case["case_id"], "house_id": case["house_id"], "room_type": case["room_type"],
            "floorplan_id": case.get("floorplan_id"), "anchor_status": case.get("anchor_status"),
            "plan_room_length_input_m": result.get("plan_room_length_input_m", case.get("room_length_m")),
            "plan_room_width_input_m": result.get("plan_room_width_input_m", case.get("room_width_m")),
            "n_static_photos": case["n_static_photos"], "n_video_frames": case["n_video_frames"],
            "n_inference_images": case["n_inference_images"],
            "qwen_outputs": qwen_count, "sam3_image_outputs": sam3_count,
            "sam3_mask_files": mask_count, "unidepth_depth_maps": depth_count,
            "vggt_chunks": vggt_chunk_count, "merged_observations": merged_observation_count,
            "model_status": model_log.get("status", "not_started"), "model_stages": stages,
            "metric_run_status": result.get("scale_status", "not_postprocessed"),
            "scale_m_per_vggt_unit": result.get("selected_scale_m_per_vggt_unit"),
            "diagnostic_candidate_m_per_vggt_unit": scale_route.get("diagnostic_candidate_m_per_unit"),
            "scale_confidence": result.get("confidence"), "scale_ci95": result.get("ci95"),
            "supporting_anchors": result.get("supporting_anchors", scale_route.get("supporting_anchors", [])),
            "selected_route": result.get("selected_route", scale_route.get("selected_route")),
            "fusion_effect": scale_route.get("fusion_effect"),
            "n_objects": result.get("n_objects"), "edges_by_axis": result.get("edge_counts", {}),
            "freeze_manifest": str(frozen_files[-1]) if frozen_files else None,
            "freeze_manifest_sha256": sha256(frozen_files[-1]) if frozen_files else None,
            "viewer": str(result_files[-1].parent / "viewer_v25_metric.html") if result_files else None,
            "viewer_sha256": result.get("viewer_sha256"), "used_ground_truth": False,
        })
    statuses = [r["metric_run_status"] for r in rows]
    summary = {
        "schema_version": "1.0", "project": "OfficeBlind V2.5 test-dataset batch",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_houses": len({r["house_id"] for r in rows}), "n_room_cases": len(rows),
        "n_images": sum(r["n_inference_images"] for r in rows),
        "n_plan_anchor_cases": sum(r["plan_room_length_input_m"] is not None and r["plan_room_width_input_m"] is not None for r in rows),
        "n_cases_with_metric_scale": sum(r["scale_m_per_vggt_unit"] is not None for r in rows),
        "n_cases_without_metric_scale": sum(r["scale_m_per_vggt_unit"] is None for r in rows),
        "n_completed_model_runs": sum(r["model_status"] == "PREDICTIONS_FROZEN" for r in rows),
        "qwen_outputs_total": sum(r["qwen_outputs"] for r in rows),
        "sam3_image_outputs_total": sum(r["sam3_image_outputs"] for r in rows),
        "sam3_mask_files_total": sum(r["sam3_mask_files"] for r in rows),
        "unidepth_depth_maps_total": sum(r["unidepth_depth_maps"] for r in rows),
        "vggt_chunks_total": sum(r["vggt_chunks"] for r in rows),
        "merged_observations_total": sum(r["merged_observations"] for r in rows),
        "evaluator_run": False, "sealed_ground_truth_read": False,
        "route_status_counts": {status: statuses.count(status) for status in sorted(set(statuses))},
        "cases": rows,
    }
    out_json = batch_root / "batch_results_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = ["case_id", "house_id", "room_type", "floorplan_id", "anchor_status",
              "plan_room_length_input_m", "plan_room_width_input_m", "n_static_photos", "n_video_frames",
              "n_inference_images", "qwen_outputs", "sam3_image_outputs", "sam3_mask_files",
              "unidepth_depth_maps", "vggt_chunks", "merged_observations",
              "model_status", "metric_run_status", "scale_m_per_vggt_unit",
              "scale_confidence", "n_objects", "edges_by_axis", "freeze_manifest_sha256", "viewer_sha256"]
    with (batch_root / "batch_results_summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            value = dict(row)
            value["edges_by_axis"] = json.dumps(value["edges_by_axis"], ensure_ascii=False)
            value["scale_ci95"] = json.dumps(value["scale_ci95"], ensure_ascii=False)
            value["supporting_anchors"] = json.dumps(value["supporting_anchors"], ensure_ascii=False)
            value["model_stages"] = json.dumps(value["model_stages"], ensure_ascii=False)
            writer.writerow(value)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.batch_root)
    print(json.dumps({k: result[k] for k in ("n_houses", "n_room_cases", "n_images",
                                            "n_plan_anchor_cases", "n_cases_with_metric_scale",
                                            "n_completed_model_runs")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
