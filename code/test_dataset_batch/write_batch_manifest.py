from __future__ import annotations

import argparse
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


def file_record(path: Path, base: Path, role: str) -> dict:
    return {"path": path.relative_to(base).as_posix(), "role": role,
            "bytes": path.stat().st_size, "sha256": sha256(path)}


def build(batch_root: Path) -> dict:
    batch_root = batch_root.resolve()
    v25_root = batch_root.parent
    results_root = batch_root / "lf2_case_outputs"
    inventory = json.loads((batch_root / "batch_inventory_manifest.json").read_text(encoding="utf-8"))
    final = json.loads((batch_root / "final_batch_results.json").read_text(encoding="utf-8"))
    verify = json.loads((results_root / "freeze_verification.json").read_text(encoding="utf-8"))
    remote_case_tar = batch_root / "officeblind_v25_case_outputs.tar"
    patch_tar = results_root / "freeze_manifest_repair_patch.tar"
    package_manifest = json.loads((batch_root / "remote_package_manifest_v5.json").read_text(encoding="utf-8"))
    source_snapshot = results_root / "remote_metadata" / "code_snapshot_house10_inference.json"

    case_records = []
    source_manifests = []
    for row in final["cases"]:
        case_root = results_root / "cases" / row["case_id"]
        v21_freeze = case_root / "FINAL_PREDICTIONS_FROZEN.json"
        v21_sha = (case_root / "FINAL_PREDICTIONS_FROZEN.sha256").read_text(encoding="ascii").split()[0]
        inference_log = case_root / "inference_runs" / "run_001" / "run.json"
        run_doc = json.loads(inference_log.read_text(encoding="utf-8"))
        weights_manifest = case_root / "model_weights_manifest.json"
        input_manifest = case_root / "blind_input_manifest.json"
        source_manifests.append(file_record(input_manifest, results_root, "per-case blind-input SHA manifest"))
        metric_runs = []
        for manifest_path in sorted(case_root.glob("runs/*/FINAL_PREDICTIONS_FROZEN.json")):
            run_dir = manifest_path.parent
            metric_run = json.loads((run_dir / "case_result.json").read_text(encoding="utf-8"))
            route_doc = json.loads((run_dir / "scale_route.json").read_text(encoding="utf-8"))
            viewer_path = run_dir / "viewer_v25_metric.html"
            metric_runs.append({
                "run_id": run_dir.name,
                "freeze_manifest_sha256": sha256(manifest_path),
                "freeze_checksum_file": (run_dir / "FINAL_PREDICTIONS_FROZEN.sha256").read_text(encoding="ascii").strip(),
                "prediction_files_checked": len(json.loads(manifest_path.read_text(encoding="utf-8")).get("prediction_files", [])),
                "viewer_path": viewer_path.relative_to(results_root).as_posix(),
                "viewer_sha256": sha256(viewer_path),
                "route_status": route_doc.get("status"),
                "accepted_scale_m_per_vggt_unit": route_doc.get("estimated_m_per_unit"),
                "diagnostic_candidate_m_per_vggt_unit": route_doc.get("diagnostic_candidate_m_per_unit"),
                "scale_confidence": route_doc.get("confidence"),
                "supporting_anchors": route_doc.get("supporting_anchors", []),
                "n_objects": metric_run.get("n_objects"),
                "estimated_metric_edges": metric_run.get("estimated_metric_edges", 0),
            })
        case_records.append({
            "case_id": row["case_id"], "house_id": row["house_id"], "room_type": row["room_type"],
            "floorplan_id": row.get("floorplan_id"), "anchor_status": row.get("anchor_status"),
            "room_length_input_m": row.get("room_length_input_m"), "room_width_input_m": row.get("room_width_input_m"),
            "n_static_photos": row["n_inference_images"] - row.get("n_video_frames", 0),
            "n_video_frames": row.get("n_video_frames", 0), "n_inference_images": row["n_inference_images"],
            "model_status": run_doc.get("status"),
            "model_stages": {k: v.get("status") for k, v in run_doc.get("stages", {}).items()},
            "gpu_at_start": run_doc.get("gpu"),
            "minimum_free_vram_mib": run_doc.get("gpu_wait_policy", {}).get("minimum_free_memory_mib"),
            "utilization_is_hard_blocker": run_doc.get("gpu_wait_policy", {}).get("utilization_is_hard_blocker"),
            "weights_manifest_sha256": sha256(weights_manifest) if weights_manifest.is_file() else None,
            "blind_input_manifest_sha256": sha256(input_manifest),
            "v21_root_freeze_sha256": sha256(v21_freeze),
            "v21_root_freeze_checksum_matches": sha256(v21_freeze) == v21_sha,
            "model_prediction_file_count": len(json.loads(v21_freeze.read_text(encoding="utf-8")).get("prediction_files", [])),
            "v25_metric_runs": metric_runs,
            "used_ground_truth": False,
        })

    code_files = [p for p in sorted((v25_root / "code").rglob("*"))
                  if p.is_file() and p.suffix in {".py", ".js"} and "__pycache__" not in p.parts]
    code_hashes = [file_record(p, v25_root, "current V2.5 batch code") for p in code_files]
    partial_rows = [r for r in case_records if any(x.get("diagnostic_candidate_m_per_vggt_unit") is not None
                                                    for x in r.get("v25_metric_runs", []))]
    outputs = []
    for rel, role in [
        ("report.md", "final batch report"),
        ("final_batch_results.json", "final structured batch summary"),
        ("scale_route_A_floorplan.json", "final floorplan route outcomes"),
        ("floorplan_geometry.json", "floorplan text/geometry review"),
        ("floorplan_dimension_anchors.json", "explicit plan dimension inputs"),
        ("floorplan_registration.json", "plan-to-3D registration status"),
        ("floorplan_qwen_ocr_review.md", "Qwen OCR proposal review"),
        ("room_mapping_review.md", "post-run room/plan mapping review"),
        ("lf2_case_outputs/batch_results_summary.json", "per-case processing summary"),
        ("lf2_case_outputs/batch_results_summary.csv", "per-case CSV summary"),
        ("lf2_case_outputs/freeze_verification.json", "full frozen prediction and input hash verification"),
        ("lf2_case_outputs/freeze_verification_attempt_01.json", "pre-repair freeze verification attempt; log-race mismatch only"),
        ("lf2_case_outputs/freeze_manifest_repair.json", "V2.1 freeze log hash race repair record"),
        ("lf2_case_outputs/freeze_manifest_patch_applied.json", "local freeze metadata patch record"),
        ("room_mapping_review.md", "post-run room/plan matching review"),
        ("room_catalog_postrun_review.json", "post-run room/plan identity annotation copy"),
        ("floorplan_dimension_anchors_postrun_review.json", "post-run floorplan anchor mapping review copy"),
        ("lf2_case_outputs/remote_metadata/code_snapshot_house10_inference.json", "code snapshot for first inference run"),
        ("lf2_case_outputs/remote_metadata/batch_run_summary.json", "LF2 batch attempt summary"),
        ("lf2_case_outputs/remote_metadata/batch_preflight_summary.json", "feature/chunk preflight coverage"),
        ("lf2_case_outputs/remote_metadata/batch_run_progress.json", "LF2 batch run progress record"),
        ("lf2_case_outputs/remote_metadata/batch_attempts/batch_run_20261203T171439.json", "initial H10 postprocess attempt log"),
        ("lf2_case_outputs/officeblind_v25_case_outputs.tar", "full LF2 case-output archive"),
        ("lf2_case_outputs/freeze_manifest_repair_patch.tar", "freeze manifest correction patch archive"),
        ("lf2_case_outputs/room_mapping_review.md", "copy of room mapping note in results package"),
    ]:
        path = batch_root / rel
        if path.is_file():
            outputs.append(file_record(path, batch_root, role))
    floorplans = [file_record(p, batch_root, "supplied plan image")
                  for p in sorted((batch_root / "floorplans").glob("*")) if p.is_file()]
    ocr_outputs = [file_record(p, batch_root, "Qwen floorplan OCR transcription proposal")
                   for p in sorted((batch_root / "floorplan_qwen_ocr").glob("*.json")) if p.is_file()]
    data = {
        "schema_version": "1.0", "project": "GeoFactor OfficeBlind V2.5 test-dataset batch",
        "task_id": "test_dataset_batch_2026-12-04", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "workflow_sources": [
            "AGENTS.md",
            "README.md",
            "docs/PIPELINE.md",
            "docs/MATHEMATICAL_MODEL.md",
        ],
        "data_isolation": {
            "only_listed_real_photos_video_frames_and_plan_images_used": True,
            "dataset_root_metric_anchor_config_used": False,
            "office_previous_room_length_width_anchor_used": False,
            "furniture_measurement_values_read": False,
            "furniture_measurement_photos_read": False,
            "sealed_ground_truth_read": False,
            "evaluator_run": False,
            "evaluation_rows_used_for_tuning": False,
            "area_used_to_infer_missing_length_width": False,
            "qwen_floorplan_ocr_values_accepted_without_visual_check": False,
        },
        "scope": {
            "dataset_root": "C:/Users/JLY/Desktop/房屋/测试数据集",
            "residential_houses": 3, "office_room_cases": 1, "room_cases": final["counts"]["n_room_cases"],
            "inference_images": final["counts"]["n_inference_images"],
            "floorplan_images": final["counts"]["n_floorplan_images"],
            "qwen_outputs": final["counts"]["model_outputs"]["qwen"],
            "sam3_outputs": final["counts"]["model_outputs"]["sam3"],
            "sam3_masks": final["counts"]["model_outputs"]["sam3_masks"],
            "unidepth_maps": final["counts"]["model_outputs"]["unidepth"],
            "vggt_chunks": final["counts"]["model_outputs"]["vggt_chunks"],
            "merged_observations": final["counts"]["model_outputs"]["merged_observations"],
        },
        "result": {
            "unique_objects_across_room_cases": final["counts"]["n_objects"],
            "relative_edges_by_axis": final["counts"]["relative_edges_by_axis"],
            "estimated_metric_edges": final["counts"]["estimated_metric_edges"],
            "explicit_plan_anchor_cases": final["counts"]["n_explicit_plan_anchor_cases"],
            "plan_anchor_cases_with_low_room_match_confidence": final["counts"].get("n_plan_anchor_cases_with_low_room_match_confidence"),
            "accepted_metric_scale_cases": final["counts"]["n_cases_with_accepted_metric_scale"],
            "metric_route_status_counts": final["route_status_counts"],
            "partial_candidates": [{"case_id": r["case_id"],
                                    "candidate_m_per_vggt_unit": next(x["diagnostic_candidate_m_per_vggt_unit"]
                                        for x in r["v25_metric_runs"]
                                        if x.get("diagnostic_candidate_m_per_vggt_unit") is not None),
                                    "status": "partial/unreliable; no selected scale and no metre conversion"}
                                   for r in partial_rows],
            "qwen_plan_ocr_errors": ["H12 2917 transcribed once as 2817", "H12 1292 transcribed as 1922",
                                     "H12 6.5 m2 transcribed as 8.5 m2"],
            "house10_bathroom_plan_photo_match": "low confidence; dimension input was not accepted by the route",
            "unphotographed_plan_room": "H12 passage; dimensioned on plan but no room photo",
            "plan_pixel_to_3d_registration_performed": False,
            "prediction_freeze_verification_passed": final["counts"]["prediction_freeze_verification_passed"],
            "evaluator_run": False,
        },
        "gpu_policy": {
            "user_instruction": "use high-utilization GPU if free VRAM is available",
            "minimum_free_vram_mib": 24576, "utilization_is_hard_blocker": False,
            "preempt_existing_jobs": False, "remote_server": "user-designated ssh lf2",
        },
        "remote_transfer": {
            "destination": "results/OfficeBlind_V2.5/test_dataset_batch",
            "package_zip_sha256": package_manifest["sha256"],
            "case_output_tar_sha256": sha256(remote_case_tar) if remote_case_tar.is_file() else None,
            "freeze_patch_tar_sha256": sha256(patch_tar) if patch_tar.is_file() else None,
            "raw_data_sent_to_third_party": False,
        },
        "input_manifests": source_manifests,
        "plan_images": floorplans,
        "qwen_floorplan_ocr_outputs": ocr_outputs,
        "inference_code_snapshot": json.loads(source_snapshot.read_text(encoding="utf-8")) if source_snapshot.is_file() else None,
        "current_code_sha256": code_hashes,
        "case_results": case_records,
        "output_files": outputs,
        "notes": [
            "All plan length/width values are calibration inputs, not independent accuracy targets.",
            "The only partial door/window center-span scale is retained as a diagnostic and not used for metre edge estimates.",
            "The V2.1 freeze helper originally included its still-open freeze_predictions.log in the artifact list. The log was removed from the prediction manifest and the manifest was re-signed; no prediction or model-output values changed. The separate repair JSON records old/new hashes.",
            "The first H10 bedroom metric postprocess attempt failed on a pre-created run directory. The V2.1 frozen inference result was reused; a uniquely named retry created the final V2.5 metric output.",
        ],
    }
    review = v25_root / "REVIEW" / "test_dataset_batch_2026-12-04"
    review.mkdir(parents=True, exist_ok=True)
    manifest_path = review / "manifest.json"
    manifest_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (review / "manifest.sha256").write_text(
        f"{sha256(manifest_path)}  manifest.json\n", encoding="ascii")
    return {"manifest": str(manifest_path), "sha256": sha256(manifest_path),
            "case_records": len(case_records), "code_files": len(code_hashes),
            "outputs": len(outputs), "freeze_verified": final["counts"]["prediction_freeze_verification_passed"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.batch_root), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
