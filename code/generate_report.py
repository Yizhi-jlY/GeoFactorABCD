"""Generate the final case report only from actual V1/V2 files and evaluator outputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _read_csv(path:Path)->list[dict]:
    if not path.is_file():return []
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def _j(path:Path,default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def _data_rows(path:Path)->int:
    if not path.is_file():return 0
    with path.open(encoding="utf-8-sig") as f:return max(0,sum(1 for _ in f)-1)


def generate(v2_root:Path,v1_root:Path,out:Path)->str:
    v1=_read_csv(v1_root/"furniture_dimensions.csv")
    v2=_read_csv(v2_root/"furniture_dimensions.csv")
    pred=_j(v2_root/"predictions.json",{}) or {}
    room=_j(v2_root/"room_reconstruction.json",{}) or {}
    scale=_j(v2_root/"scale_estimate.json",{}) or {}
    assoc=_j(v2_root/"instance_associations.json",{}) or {}
    freeze=_j(v2_root/"FINAL_PREDICTIONS_FROZEN.json",{}) or {}
    evalr=_j(v2_root/"evaluation_report"/"evaluation_report.json",{}) or {}
    run=_j(v2_root/"inference_log.json",{}) or {}
    blind=_j(v2_root/"blind_input_manifest.json",{}) or {}
    v1_manifest=v2_root/"REVIEW"/"v1_output_manifest.csv"
    v1_center=sum(1 for r in v1 if any(str(r.get(k) or "").strip() for k in ("center_x","center_y","center_z")))
    v1_views={x:sum(1 for r in v1 if r.get("observed_views")==x) for x in sorted({r.get("observed_views") for r in v1})}
    result_status=run.get("status","NOT_RUN")
    lines=["# GeoFactor Office V2 Report","",
           "## Scope and data boundary","",
           f"- Blind inputs: {blind.get('n_files','NOT_RECORDED')} hashed files under `blind_input/` (ordinary office RGB photos/videos and derived frames only).",
           f"- Ground Truth used during inference: `{blind.get('sealed_ground_truth_inference_access', 'NOT_RECORDED')}`.",
           f"- Prediction freeze: {'DONE' if freeze else 'NOT_DONE'}.",
           f"- Inference run status: `{result_status}`.",
           "- Physical room: `R01` / `office`; single-image semantic room labels do not split this physical room.","",
           "## Input sampling and duplicate checks","",
           f"- Video keyframes selected: {len((_j(v2_root/'video_keyframes.json',{}) or {}).get('keyframes',[]))}.",
           f"- Feature-pair rows: {_data_rows(v2_root/'feature_pair_tracks.csv') if (v2_root/'feature_pair_tracks.csv').is_file() else 'NOT_RUN'}.",
           f"- Video track rows: {_data_rows(v2_root/'feature_tracks.csv') if (v2_root/'feature_tracks.csv').is_file() else 'NOT_RUN'}.",
           "- Cross-view image duplicate checks: see `feature_pair_summary.csv` and `video_keyframes.json`.","",
           "## V1 audit and structural comparison","",
           f"- V1 furniture records: {len(v1)}; `observed_views` counts: `{v1_views}`; records with non-empty center: {v1_center}.",
           f"- V2 physical objects: {len(pred.get('objects',[])) if pred else 'NOT_RUN'}; observations: {assoc.get('n_observations','NOT_RUN')}.",
           f"- V1 unchanged-file check: see `REVIEW/v1_preservation_check.json` (baseline manifest `{v1_manifest.name}`).","",
           "## Geometry and absolute scale","",
           f"- Coordinate frame: {room.get('coordinate_frame','NOT_RUN')}.",
           f"- RGB point count: {room.get('n_rgb_points_after_voxel_fusion','NOT_RUN')}.",
           f"- Surface status: {room.get('surface_status','NOT_RUN')}.",
           f"- Scale status: {scale.get('status','NOT_RUN')}; confidence: {scale.get('confidence','NOT_REPORTED')}.",
           f"- Scale source: {scale.get('scale_source','NOT_RUN')}.",
           f"- Metric labels enabled: {scale.get('metric_labels_enabled','NOT_RUN')}.",
           "- Per-view scale residuals / bootstrap interval: `scale_estimate.json`.",
           "- Room tape dimensions and furniture measurements were not used as anchors.","",
           "## Instance association and dimensions","",
           f"- Accepted association edges: {assoc.get('n_accepted_association_edges','NOT_RUN')}; rejected edges: {assoc.get('n_rejected_association_edges','NOT_RUN')}.",
           f"- Room geometry residuals: `room_reconstruction.json`; pose refinement: `camera_pose_refinement.json`.",
           f"- Per-object dimensions with axis confidence/uncertainty: {len(v2)} rows in `furniture_dimensions.csv`.",
           "- Unobserved axes remain null/relative; height is always the Z axis. Fixed wall objects use planar geometry.",
           "- Projected edge labels are retained only when the 3D projection passes depth visibility and image-edge/mask-boundary checks; mismatches are listed in `dimension_annotations.json`.","",
           "## Independent evaluation","",
           "- Evaluation is permitted only after `FINAL_PREDICTIONS_FROZEN.json` exists."]
    if evalr:
        lines += [f"- Frozen prediction SHA: `{evalr.get('prediction_freeze_sha256')}`.",
                  f"- Confirmed furniture comparisons: {evalr.get('furniture_dimensions',{}).get('metrics_all_axes',{}).get('n',0)} axis rows.",
                  "- Furniture metrics by ground-truth axis: "]
        for axis,metrics in (evalr.get("furniture_dimensions",{}).get("metrics_by_ground_truth_axis",{}) or {}).items():
            lines.append(f"  - {axis}: MAE={metrics.get('MAE')} m, MAPE={metrics.get('MAPE_percent')}%, RMSE={metrics.get('RMSE')} m, n={metrics.get('n')}.")
        lines += [f"- Room size evaluation: `{evalr.get('room_dimensions',{}).get('status','NOT_REPORTED')}`.",
                  f"- Cross-view association evaluation: `{evalr.get('cross_view_association',{}).get('status','NOT_REPORTED')}`.",
                  f"- Position error: `{evalr.get('center_position_error',{}).get('status','NOT_REPORTED')}`; yaw error: `{evalr.get('yaw_error',{}).get('status','NOT_REPORTED')}`.",
                  f"- Ambiguous/incomplete/missing values excluded: `{evalr.get('missing_or_ambiguous_values_excluded')}`."]
    else:
        lines.append("- Evaluation report not present; no accuracy values are reported.")
    lines += ["", "## Interactive scene and package", "",
              "- `scene.glb`: actual RGB point cloud with semantic object nodes and observed-extent outlines.",
              "- `room_cloud_rgb.ply`: true RGB multi-view point cloud; surfaces are partial observations.",
              "- `viewer.html`: interactive point cloud, selectable physical instances, category filters, dimension toggle, and photo links.",
              "- `run_viewer.ps1` starts the local viewer server.",
              "- `FINAL_PREDICTIONS_FROZEN.json` and `inference_log.json` record provenance and run status.","",
              "## Limitations and interpretation","",
              "A model-based depth alignment is not an external metric calibration. If camera-to-camera consistency fails the configured gate, outputs remain in relative VGGT units and no exact meter labels are rendered. The room cloud and furniture bounds use only visible point samples; a closed textured mesh is not claimed when completeness is not evidenced.","",
              "All reported predictions, run metrics and evaluation values must come from the saved artifacts. Missing inference/evaluation files are reported as not run rather than filled with placeholders.",""]
    text="\n".join(lines);out.write_text(text,encoding="utf-8");return text


def main()->int:
    ap=argparse.ArgumentParser();ap.add_argument("--v2",type=Path,required=True)
    ap.add_argument("--v1",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();generate(a.v2,a.v1,a.out);print(f"report={a.out}");return 0

if __name__=="__main__":raise SystemExit(main())
