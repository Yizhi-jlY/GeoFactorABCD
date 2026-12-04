from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .common import read_json, sha256_file


def audit_m0(v21_root: Path) -> dict[str, Any]:
    scale_path = v21_root / "scale_estimate.json"
    room_path = v21_root / "room_reconstruction.json"
    audit_path = v21_root / "REVIEW" / "camera_coordinate_audit.json"
    pose_path = v21_root / "camera_pose_refinement.json"
    poses_path = v21_root / "camera_poses.json"
    scale = read_json(scale_path)
    room = read_json(room_path)
    audit = read_json(audit_path)
    pose = read_json(pose_path)
    poses = read_json(poses_path)

    view_ids = [x.get("observation_id") for x in poses.get("poses", [])]
    medians = scale.get("view_log_residual_median", [])
    mads = scale.get("view_log_residual_mad", [])
    per_view = []
    for i, median in enumerate(medians):
        per_view.append({"observation_id": view_ids[i] if i < len(view_ids) else None,
                         "log_residual_median": median,
                         "log_residual_mad": mads[i] if i < len(mads) else None})

    scale_value = float(scale["scale"])
    ci = scale.get("camera_bootstrap_scale_ci95") or [None, None]
    ci_width = ((float(ci[1]) - float(ci[0])) / scale_value
                if ci[0] is not None and ci[1] is not None else None)
    med_abs = [abs(float(x)) for x in medians if x is not None]
    med_spread = float(1.4826 * np.median(np.abs(np.asarray(medians, dtype=float)
                                                - np.median(np.asarray(medians, dtype=float))))) if medians else None
    pose_run = read_json(v21_root / "inference_runs" / "run_003" / "run.json")
    relaxed_path = (v21_root / "inference_runs" / "run_003" / "model_outputs"
                    / "reconstruction" / "scale_estimate.json")
    relaxed = read_json(relaxed_path) if relaxed_path.is_file() else {}
    room_extent = room.get("room_extent_horizontal_vertical", {})
    return {
        "route": "M0_unidepth_vggt_depth_baseline",
        "status": "preserved_low_confidence_baseline",
        "scale_m_per_vggt_unit": scale_value,
        "scale_ci95_m_per_vggt_unit": ci,
        "scale_ci_relative_width": ci_width,
        "between_view_log_mad": scale.get("between_view_log_mad"),
        "confidence": scale.get("confidence"),
        "metric_labels_enabled": False,
        "n_views": scale.get("n_views"),
        "per_view_log_residuals": per_view,
        "residual_summary": {"median_absolute_per_view_median": float(np.median(med_abs)) if med_abs else None,
                             "min_per_view_median": float(np.min(medians)) if medians else None,
                             "max_per_view_median": float(np.max(medians)) if medians else None,
                             "robust_spread_log_mad": med_spread},
        "depth_and_transform_review": {
            "unidepth": {"nominal_unit": "metres", "source": "UniDepth v2 model output",
                          "office_absolute_scale_verified": False,
                          "evidence": "V2.1 depth_worker stores depth in model-native metric units; log explicitly calls scale unverified without LiDAR."},
            "vggt": {"nominal_unit": "arbitrary VGGT units", "depth_semantics": "per-view camera-space depth",
                     "world_point_unit": "same arbitrary scale gauge; shared chunks aligned with Sim3"},
            "fit": {"definition": "s = exp(alpha), alpha minimizes equal-view weighted Huber(log(d_unidepth_m)-log(d_vggt)-alpha)",
                    "reported_unit": "metres per VGGT depth unit",
                    "depths_compared_in_same_518x518_padded_pixel_domain": True,
                    "preprocessing": "VGGT official pad transform with saved original-to-network affine; UniDepth depth resampled/padded into the same domain by V2.1 assembler"},
            "camera_transform": {"extrinsics": "ext_world_to_camera=[R|t]",
                                 "camera_axes": "OpenCV x-right, y-down, z-forward",
                                 "room_axes": "R01 X/Y horizontal, Z up (candidate floor aligned)",
                                 "max_inverse_transform_abs_error": audit.get("max_ext_inverse_c2w_abs_error"),
                                 "world_to_room_rotation_determinant": audit.get("world_to_room_rotation_determinant"),
                                 "camera_poses_enter_pixelwise_depth_ratio_directly": False,
                                 "pose_effect_path": "pose/chunk errors affect VGGT depth/world reconstruction and downstream geometry; scalar fit itself compares camera-space depth maps"},
        },
        "camera_pose_sensitivity": {
            "baseline_refined_views": pose_run.get("baseline_pnp_refined_views"),
            "relaxed_refined_views": pose_run.get("relaxed_pnp_refined_views"),
            "baseline_scale": scale_value,
            "relaxed_scale": relaxed.get("scale"),
            "baseline_between_view_log_mad": scale.get("between_view_log_mad"),
            "relaxed_between_view_log_mad": relaxed.get("between_view_log_mad"),
            "baseline_confidence": scale.get("confidence"),
            "relaxed_confidence": relaxed.get("confidence"),
            "baseline_ci95": ci,
            "relaxed_ci95": relaxed.get("camera_bootstrap_scale_ci95"),
            "adopted": False,
            "decision": pose_run.get("adoption_decision"),
            "interpretation": "The fitted central scale barely moved, while cross-view consistency degraded; stability of the point estimate alone does not establish metric reliability."},
        "room_boundary_review": {"extent_vggt_units": {k: room_extent.get(k) for k in ("X", "Y", "Z")},
                                 "quantiles": room_extent.get("quantiles"),
                                 "extent_status": room_extent.get("status"),
                                 "surface_status": room.get("surface_status"),
                                 "room_constraints_used_in_v21": audit.get("room_constraints_used"),
                                 "complete_room_boundary_verified": False,
                                 "reason": "V2.1 labels the 2%-98% point-cloud extent as a lower bound; room surfaces are partial and no room dimensions were used."},
        "bootstrap_scope": {"method": "camera/view resampling", "ci95": ci,
                             "captures_between_view_sampling_variation": True,
                             "captures_shared_model_bias_or_correlated_view_systematics": False,
                             "systematic_error_bound_available": False,
                             "reason": "All views share the same depth models and much of the same scene/scale gauge; view bootstrap is not a model-bias interval."},
        "used_ground_truth": False,
        "source_hashes": {"scale_estimate": sha256_file(scale_path),
                          "room_reconstruction": sha256_file(room_path),
                          "camera_coordinate_audit": sha256_file(audit_path),
                          "camera_pose_refinement": sha256_file(pose_path),
                          "camera_poses": sha256_file(poses_path),
                          **({"relaxed_pose_run": sha256_file(relaxed_path)} if relaxed_path.is_file() else {})},
    }
