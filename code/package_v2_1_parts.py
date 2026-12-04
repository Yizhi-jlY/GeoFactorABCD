"""Build two small, self-contained V2.1 delivery archives without sealed GT."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MAX_BYTES=512*1024*1024
STORED={".jpg",".jpeg",".png",".mp4",".npz",".ply",".glb",".zip"}
PREFIX="OfficeBlind_V2_1/"

PART1_FROZEN={
    "predictions.json","furniture_dimensions.csv","room_reconstruction.json","camera_poses.json",
    "camera_trajectory.csv","instance_associations.json","instance_associations_table.csv",
    "object_uniqueness_report.json","merged_object_map.json","association_conflicts.csv",
    "dimension_annotations.json","dimension_overlay.json","projected_edges.json","visibility_debug.json",
    "room_cloud_rgb.ply","room_cloud_aux.npz","scene.glb","FINAL_PREDICTIONS_FROZEN.json",
    "FINAL_PREDICTIONS_FROZEN.sha256","REVIEW/instance_uniqueness_report.md",
    "REVIEW/projection_fix_report.md","REVIEW/pose_refinement_experiment.md",
    "REVIEW/camera_coordinate_audit.json","REVIEW/v2_1_projection_audit.json",
    "REVIEW/blind_input_verification.json","REVIEW/v2_1_input_boundary_manifest.json",
}
PART1_EXACT={
    "README.md","report.md","viewer.html","viewer_server.html","open_viewer_file.cmd",
    "open_viewer.cmd","run_viewer.ps1","VIEWER_START_HERE.md",
    "evaluation_report/evaluation_report.json","evaluation_report/furniture_dimensions_evaluated.csv",
    "REVIEW/INDEX.md","REVIEW/instance_uniqueness_report.md","REVIEW/projection_fix_report.md",
    "REVIEW/projection_fix_postfreeze.md","REVIEW/evaluation_blocker_report.md",
    "REVIEW/cross_view_association_report.md","REVIEW/viewer_upgrade_report.md",
    "REVIEW/camera_coordinate_audit.json","REVIEW/v2_1_projection_audit.json",
    "REVIEW/blind_input_verification.json","REVIEW/v1_preservation_audit_v2_1.json",
    "REVIEW/v2_1_input_boundary_manifest.json","REVIEW/pose_refinement_experiment.md",
    "REVIEW/DELIVERY_README.md",
    "REVIEW/postfreeze_presentation_manifest.json","REVIEW/viewer_standalone_manifest.json",
    "REVIEW/viewer_open_validation.json","REVIEW/viewer_interaction_validation.log",
    "REVIEW/unit_tests_v2_1_final_2026-12-03.log","REVIEW/unit_tests_v2_1_final_2026-12-03_final.log",
}
PART2_EXACT={
    "blind_input_manifest.json","blind_input_manifest.sha256","normalized_inputs_manifest.json",
    "normalized_inputs_manifest.sha256","inference_config.yaml","inference_log.json",
    "gpu_scheduler_policy.yaml","gpu_scheduler_audit.json","model_weights_manifest.json",
    "external_dependencies_manifest.json","feature_pair_summary.csv","feature_pair_tracks.csv",
    "feature_tracks.csv","inference_image_list.csv","video_keyframes.json","vggt_chunk_plan.json",
    "category_id_map.json","chunk_alignment.json","scale_estimate.json","room_frame.json",
    "camera_pose_refinement.json","REVIEW/01_evidence_and_boundary.md","REVIEW/audit_v2_1_inputs.py",
    "REVIEW/build_v2_1_pre_evaluation_reports.py","REVIEW/prepare_freeze_metadata.py",
    "REVIEW/gpu_snapshot_current.json","REVIEW/v2_gpu_wait_policy_baseline.json",
    "REVIEW/v2_gpu_wait_policy_30g.json","REVIEW/v2_gpu_wait_snapshots.jsonl",
    "REVIEW/unique_conflict_finalization.json","baseline_v2/FINAL_PREDICTIONS_FROZEN.json",
    "baseline_v2/FINAL_PREDICTIONS_FROZEN.sha256",
}


def sha256(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()


def rel_files(folder:Path)->set[str]:
    return {p.relative_to(ROOT).as_posix() for p in folder.rglob("*") if p.is_file()
            and "__pycache__" not in p.parts and p.suffix!=".pyc"}


def collect(out_dir:Path)->dict:
    frozen=json.loads((ROOT/"FINAL_PREDICTIONS_FROZEN.json").read_text(encoding="utf-8"))
    frozen_paths={x["relative_path"] for x in frozen["prediction_files"]}
    p1=set(PART1_EXACT)|{x for x in frozen_paths if x in PART1_FROZEN}
    p1|=rel_files(ROOT/"annotated_strict")
    p1|=rel_files(ROOT/"REVIEW"/"comparison_screenshots_final")
    p1|=rel_files(ROOT/"REVIEW"/"viewer_screenshots")
    p1|=rel_files(ROOT/"REVIEW"/"viewer_screenshots_validation_run_01")
    p2=set(PART2_EXACT)|{x for x in frozen_paths if x not in PART1_FROZEN}
    p2|=rel_files(ROOT/"blind_input")
    p2|=rel_files(ROOT/"code")
    # Preserve the frozen V2.1 hash closure across the two extracted parts.
    missing=frozen_paths-(p1|p2)
    if missing:raise RuntimeError(f"package is missing frozen prediction artifacts: {sorted(missing)[:8]}")
    overlap=p1&p2
    if overlap:raise RuntimeError(f"package part overlap found: {sorted(overlap)[:8]}")
    all_paths=p1|p2
    forbidden=[x for x in all_paths if "sealed_ground_truth" in x or "raw_measurement_sources" in x
               or Path(x).name.lower() in {"ground_truth_measurements.csv","ground_truth_object_map.csv","ground_truth_associations.csv"}]
    if forbidden:raise RuntimeError(f"sealed sources leaked into the package: {forbidden[:8]}")
    out_dir.mkdir(parents=True,exist_ok=True)
    package_notes={
        "part1":"Extract both archives into the same parent folder. Open OfficeBlind_V2_1/viewer.html directly; this standalone file embeds its RGB point cloud and linked room views.",
        "part2":"Contains blind room inputs, source code and remaining frozen V2.1 audit artifacts. It has no tape-measure photos, measurement record or sealed evaluator tables.",
    }
    groups={"part1":sorted(p1),"part2":sorted(p2)}
    archives=[]
    for key,paths in groups.items():
        archive=out_dir/f"GeoFactor_OfficeBlind_V2_1_{key.upper()}_2026-12-03.zip"
        if archive.exists():raise FileExistsError(archive)
        with zipfile.ZipFile(archive,"w",allowZip64=True) as z:
            note=f"GeoFactor OfficeBlind V2.1\n\n{package_notes[key]}\n\nPrediction freeze SHA-256: {sha256(ROOT/'FINAL_PREDICTIONS_FROZEN.json')}\n".encode("utf-8")
            z.writestr(PREFIX+f"PACKAGE_{key.upper()}_README.txt",note,compress_type=zipfile.ZIP_DEFLATED)
            for rel in paths:
                path=ROOT/rel
                if not path.is_file():raise FileNotFoundError(path)
                compression=zipfile.ZIP_STORED if path.suffix.lower() in STORED else zipfile.ZIP_DEFLATED
                z.write(path,arcname=PREFIX+rel,compress_type=compression)
        with zipfile.ZipFile(archive) as z:
            bad=z.testzip()
            if bad:raise RuntimeError(f"CRC error in {archive.name}: {bad}")
            names=z.namelist()
            if any("sealed_ground_truth" in n or "raw_measurement_sources" in n or
                   Path(n).name.lower() in {"ground_truth_measurements.csv","ground_truth_object_map.csv","ground_truth_associations.csv"}
                   for n in names):raise RuntimeError(f"sealed data found in {archive.name}")
        size=archive.stat().st_size
        if size>=MAX_BYTES:raise RuntimeError(f"{archive.name} exceeds 512 MiB: {size}")
        archives.append({"file":archive.name,"bytes":size,"mib":round(size/1024/1024,2),
            "sha256":sha256(archive),"crc_test":"passed","files":len(paths)+1,
            "frozen_prediction_paths":sum(1 for x in paths if x in frozen_paths)})
    manifest={"created_utc":datetime.now(timezone.utc).isoformat(),"schema":"OfficeBlind V2.1 split package v1",
        "prediction_freeze_sha256":sha256(ROOT/"FINAL_PREDICTIONS_FROZEN.json"),
        "inference_code_commit":frozen.get("code_git_commit"),
        "sealed_ground_truth_included":False,"raw_measurement_sources_included":False,
        "archives":archives,"part1_paths":groups["part1"],"part2_paths":groups["part2"]}
    mf=out_dir/"GeoFactor_OfficeBlind_V2_1_PACKAGE_MANIFEST.json"
    if mf.exists():raise FileExistsError(mf)
    mf.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return {"archives":archives,"manifest":mf.name,"frozen_prediction_paths":len(frozen_paths),
            "included_paths":len(all_paths),"sealed_ground_truth_included":False}


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out-dir",type=Path,required=True)
    args=ap.parse_args();print(json.dumps(collect(args.out_dir),ensure_ascii=False))
