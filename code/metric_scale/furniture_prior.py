from __future__ import annotations

import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .common import bounded_minimize, huber, positive_float, read_json, sha256_file


OFFICIAL_SOURCE = "https://github.com/apple/ARKitScenes/tree/main/threedod"
CATEGORY_MAP = {
    "desk": ("table", "generic_table_transfer_to_desk"),
    "table": ("table", "generic_table"),
    "chair": ("chair", "chair"),
    "stool": ("stool", "stool"),
    "cabinet": ("cabinet", "cabinet"),
    "bookcase": ("shelf", "shelf_transfer_to_bookcase"),
    "monitor": ("tv_monitor", "display_transfer_to_monitor"),
}


def _sample_std(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) > 1 else None


def build_training_priors(arkit_root: Path) -> dict[str, Any]:
    split_path = arkit_root / "3dod_train_val_splits.csv"
    with split_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    training_rows = [row for row in rows if row.get("fold", "").strip().lower() == "training"]
    samples: dict[str, dict[str, list[float]]] = defaultdict(lambda: {axis: [] for axis in ("L", "W", "H")})
    used_scenes: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    for row in training_rows:
        video_id = row["video_id"]
        annotation = arkit_root / video_id / video_id / f"{video_id}_3dod_annotation.json"
        if not annotation.is_file():
            continue
        payload = read_json(annotation)
        n_scene = 0
        for obj in payload.get("data", []):
            box = (obj.get("segments") or {}).get("obbAligned") or {}
            lengths = box.get("axesLengths")
            axes = box.get("normalizedAxes")
            if not lengths or len(lengths) != 3 or not axes or len(axes) != 9:
                rejected["missing_obbAligned_axes_or_lengths"] += 1
                continue
            lengths = [float(x) for x in lengths]
            if any(not math.isfinite(x) or x <= 0 for x in lengths):
                rejected["nonpositive_or_nonfinite_dimensions"] += 1
                continue
            basis = np.asarray(axes, dtype=np.float64).reshape(3, 3)
            # ARKitScenes aligned OBB convention: the third axis follows gravity (+Z).
            vertical_idx = int(np.argmax(np.abs(basis[:, 2])))
            if abs(float(basis[vertical_idx, 2])) < 0.9:
                rejected["vertical_axis_not_reliably_aligned"] += 1
                continue
            horizontal = sorted(lengths[i] for i in range(3) if i != vertical_idx)
            category = str(obj.get("label", "unknown")).strip().lower()
            samples[category]["L"].append(horizontal[0])
            samples[category]["W"].append(horizontal[1])
            samples[category]["H"].append(lengths[vertical_idx])
            n_scene += 1
        used_scenes.append({"video_id": video_id, "fold": "Training", "objects_with_valid_obb": n_scene,
                            "annotation_sha256": sha256_file(annotation)})

    priors: dict[str, Any] = {}
    for category in sorted(samples):
        axes_record: dict[str, Any] = {}
        n = len(samples[category]["H"])
        for axis in ("L", "W", "H"):
            vals = samples[category][axis]
            logs = [math.log(x) for x in vals]
            axes_record[axis] = {
                "distribution": "lognormal",
                "mean_m": statistics.mean(vals),
                "std_m": _sample_std(vals),
                "mu_log_m": statistics.mean(logs),
                "sigma_log": _sample_std(logs),
                "sample_count": len(vals),
            }
        priors[category] = {
            "category": category, "subtype": "ARKitScenes_3DOD_class_label",
            "dimensions": axes_record, "sample_count": n,
            "source": {"dataset": "ARKitScenes 3DOD", "split": "Training only",
                       "official_reference": OFFICIAL_SOURCE,
                       "local_split_manifest": split_path.as_posix(),
                       "training_scene_count_used": len(used_scenes),
                       "included_video_ids": [x["video_id"] for x in used_scenes]},
            "applicability": {
                "axis_convention": "L/W are sorted horizontal dimensions; H is gravity-aligned vertical Z; L/W may swap at inference; H never swaps.",
                "dataset_scope": "Local 10-scene subset of official 3DOD Training split; not the full training distribution.",
                "transfer_limitations": "Broad indoor category labels are not office subtype labels. desk/table, bookcase/shelf, and monitor/tv_monitor mappings are explicit transfer assumptions. Built-in/fixed furniture and unmatched classes are excluded.",
            },
        }
    return {"schema_version": "1.0", "source_policy": "public_dataset_training_statistics_only",
            "used_office_furniture_measurements": False, "used_sealed_ground_truth": False,
            "units": "m", "categories": priors,
            "dataset_audit": {"split_rows_total": len(rows), "official_training_rows_total": len(training_rows),
                              "local_training_scenes_used": used_scenes,
                              "local_training_scene_count_used": len(used_scenes),
                              "valid_object_count": sum(len(x["H"]) for x in samples.values()),
                              "category_object_counts": {k: len(v["H"]) for k, v in sorted(samples.items())},
                              "rejected_annotation_counts": dict(rejected),
                              "split_csv_sha256": sha256_file(split_path)},
            "method": {"distribution_fit": "empirical lognormal by class and canonical axis",
                       "reported_statistics": "arithmetic mean/std plus log-space mu/sigma",
                       "one_training_box_per_annotated_object": True}}


def _load_qwen_observations(v21_root: Path) -> dict[tuple[str, int], dict[str, Any]]:
    image_list = v21_root / "inference_image_list.csv"
    qwen_root = v21_root / "baseline_v2" / "inference_runs" / "run_001" / "model_outputs" / "qwen"
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    if not image_list.is_file() or not qwen_root.is_dir():
        return by_key
    with image_list.open(encoding="utf-8-sig", newline="") as stream:
        image_rows = list(csv.DictReader(stream))
    for image in image_rows:
        view_id = image.get("observation_id")
        filename = Path(image.get("normalized_path", "")).stem + ".json"
        record_path = qwen_root / filename
        if not view_id or not record_path.is_file():
            continue
        record = read_json(record_path)
        for index, item in enumerate(record.get("furniture", [])):
            by_key[(view_id, index)] = item
    return by_key


def _axis_vector(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) not in (2, 3):
        return None
    result = [float(x) for x in value]
    if len(result) == 2:
        result.append(0.0)
    norm = math.sqrt(sum(x * x for x in result))
    if not math.isfinite(norm) or norm < 1e-8:
        return None
    return [x / norm for x in result]


def build_object_anchors(v21_root: Path, priors: dict[str, Any],
                         partial_surface_weight: float = 0.5) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pred = read_json(v21_root / "predictions.json")
    assoc = read_json(v21_root / "instance_associations.json")
    qwen = _load_qwen_observations(v21_root)
    obs_by_id = {row["observation_id"]: row for row in assoc.get("observations", [])}
    anchors: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for obj in pred.get("objects", []):
        pid = obj.get("physical_object_id")
        prediction_category = str(obj.get("category", "unknown")).strip().lower()
        base = {"physical_object_id": pid, "prediction_category": prediction_category,
                "geometry_model": obj.get("geometry_model"),
                "fixed_structure": bool(obj.get("fixed_structure")),
                "surface_completeness": obj.get("surface_completeness")}
        if obj.get("geometry_model") != "observed_surface_obb":
            decisions.append({**base, "status": "excluded_geometry_not_observed_surface_obb"})
            continue
        if obj.get("fixed_structure"):
            decisions.append({**base, "status": "excluded_fixed_structure"})
            continue

        linked = []
        for observation_id in obj.get("observation_ids", []):
            row = obs_by_id.get(observation_id)
            if row is None:
                continue
            qitem = qwen.get((row.get("view_id", ""), int(row.get("local_observation_index", -1))), {})
            visibility = str(qitem.get("visible", row.get("visible", "unknown"))).lower()
            fixed = bool(qitem.get("fixed_structure", False))
            linked.append({"observation_id": observation_id, "view_id": row.get("view_id"),
                           "visible": visibility, "truncated": bool(row.get("truncated")),
                           "fixed_structure_qwen": fixed,
                           "qwen_name": qitem.get("name", row.get("name")),
                           "visual_description": qitem.get("visual_description"),
                           "mask_score": row.get("mask_score"),
                           "mask_box_iou": row.get("mask_box_iou"),
                           "observed_point_count": row.get("observed_point_count"),
                           "category_qwen": str(qitem.get("category", row.get("category", "unknown"))).strip().lower(),
                           "qwen_record_found": bool(qitem)})
        usable_views = [x for x in linked if x["visible"] == "full" and not x["truncated"]
                        and not x["fixed_structure_qwen"]]
        if not usable_views:
            decisions.append({**base, "status": "abstained_no_full_untruncated_qwen_view",
                              "qwen_visibility_evidence": linked})
            continue
        category_votes = Counter(x["category_qwen"] for x in usable_views
                                 if x.get("category_qwen") not in {"", "unknown", "none"})
        if category_votes:
            top_count = max(category_votes.values())
            top_categories = sorted(category for category, count in category_votes.items() if count == top_count)
            mapped_top = {CATEGORY_MAP.get(category, (None, None))[0] for category in top_categories}
            mapped_top.discard(None)
            if len(mapped_top) > 1:
                decisions.append({**base, "status": "abstained_qwen_category_conflict",
                                  "qwen_category_votes": dict(category_votes),
                                  "usable_qwen_views": usable_views})
                continue
            category = top_categories[0]
            category_source = "qwen_full_untruncated_view_mode"
        else:
            category = prediction_category
            category_source = "prediction_category_fallback_no_qwen_category_field"
        source_category, subtype = CATEGORY_MAP.get(category, (None, None))
        base.update({"category_qwen": category, "prior_category": source_category,
                     "prior_subtype": subtype, "category_source": category_source,
                     "qwen_category_votes": dict(category_votes)})
        if source_category is None or source_category not in priors.get("categories", {}):
            decisions.append({**base, "status": "no_public_prior_for_qwen_category",
                              "qwen_visibility_evidence": linked})
            continue
        best_view = max(usable_views, key=lambda x: (positive_float(x["mask_score"]) or 0.0,
                                                     int(x["observed_point_count"] or 0)))
        dims = obj.get("dimensions", {})
        prior = priors["categories"][source_category]["dimensions"]
        observed: dict[str, Any] = {}
        axis_confidences = []
        for axis in ("L", "W", "H"):
            source_dim = dims.get(axis, {})
            r = positive_float(source_dim.get("observed_extent_relative"))
            sigma_abs = positive_float(source_dim.get("uncertainty"))
            confidence = positive_float(source_dim.get("confidence"))
            prior_sigma = positive_float(prior.get(axis, {}).get("sigma_log"))
            prior_mu = prior.get(axis, {}).get("mu_log_m")
            if r is None or sigma_abs is None or confidence is None or prior_sigma is None or prior_mu is None:
                continue
            sigma_geom_log = sigma_abs / r
            if sigma_geom_log <= 0:
                continue
            observed[axis] = {"relative_value_vggt_units": r,
                              "geometry_sigma_vggt_units": sigma_abs,
                              "geometry_sigma_log": sigma_geom_log,
                              "geometry_confidence": confidence,
                              "prior_mu_log_m": float(prior_mu),
                              "prior_sigma_log": prior_sigma,
                              "combined_sigma_log": math.sqrt(prior_sigma ** 2 + sigma_geom_log ** 2),
                              "pre_normalized_axis_weight": confidence,
                              "prior_mean_m": prior.get(axis, {}).get("mean_m"),
                              "prior_std_m": prior.get(axis, {}).get("std_m")}
            axis_confidences.append(confidence)
        if "H" not in observed or not ({"L", "W"} & set(observed)):
            decisions.append({**base, "status": "abstained_missing_vertical_or_horizontal_axis",
                              "usable_qwen_view": best_view, "available_axes": sorted(observed)})
            continue
        axis_weight_sum = sum(x["pre_normalized_axis_weight"] for x in observed.values())
        for axis in observed:
            observed[axis]["normalized_axis_weight"] = observed[axis]["pre_normalized_axis_weight"] / axis_weight_sum
        mask_weight = positive_float(best_view.get("mask_score")) or 0.0
        geometry_weight = float(np.mean(axis_confidences))
        completeness_weight = partial_surface_weight
        object_weight = mask_weight * geometry_weight * completeness_weight
        anchor = {**base, "prior_category": source_category, "prior_subtype": subtype,
                  "dimensions": observed, "usable_qwen_view": best_view,
                  "qwen_visibility_evidence": linked,
                  "n_qwen_full_untruncated_views": len(usable_views),
                  "n_observations_for_same_physical_object": len(linked),
                  "object_weight": object_weight,
                  "weight_components": {"best_full_view_mask_score": mask_weight,
                                         "mean_axis_geometry_confidence": geometry_weight,
                                         "partial_surface_weight": completeness_weight,
                                         "one_vote_per_physical_object": True},
                  "horizontal_lw_exchange_allowed": True, "height_exchange_allowed": False}
        anchors.append(anchor)
        decisions.append({**base, "status": "included_once_as_physical_object",
                          "prior_category": source_category,
                          "usable_qwen_view": best_view,
                          "available_axes": sorted(observed),
                          "object_weight": object_weight})
    return anchors, decisions


def _axis_cost(alpha: float, anchor: dict[str, Any], swap_lw: bool, delta: float) -> float:
    dim = anchor["dimensions"]
    total = 0.0
    for axis, value in dim.items():
        prior_axis = axis
        if swap_lw and axis == "L":
            prior_axis = "W"
        elif swap_lw and axis == "W":
            prior_axis = "L"
        prior = dim.get(prior_axis, value)
        mu = prior["prior_mu_log_m"]
        variance = math.sqrt(value["geometry_sigma_log"] ** 2 + prior["prior_sigma_log"] ** 2)
        residual = (alpha + math.log(value["relative_value_vggt_units"]) - mu) / variance
        total += value["normalized_axis_weight"] * huber(residual, delta)
    return total


def _fit_anchor_scale(anchors: list[dict[str, Any]], delta: float = 1.5) -> tuple[float, float]:
    if not anchors:
        raise ValueError("no eligible furniture anchors")
    targets = []
    spreads = []
    for anchor in anchors:
        for axis, dim in anchor["dimensions"].items():
            targets.append(dim["prior_mu_log_m"] - math.log(dim["relative_value_vggt_units"]))
            spreads.append(dim["combined_sigma_log"])
    margin = max(2.0, 6.0 * max(spreads))
    lo, hi = min(targets) - margin, max(targets) + margin

    def objective(alpha: float) -> float:
        return sum(anchor["object_weight"] * min(_axis_cost(alpha, anchor, False, delta),
                                                  _axis_cost(alpha, anchor, True, delta))
                   for anchor in anchors)

    return bounded_minimize(objective, lo, hi)


def estimate_furniture_scale(v21_root: Path, priors: dict[str, Any], seed: int = 42,
                             bootstrap_replicates: int = 2000,
                             partial_surface_weight: float = 0.5,
                             huber_delta: float = 1.5) -> tuple[dict[str, Any], dict[str, Any]]:
    anchors, decisions = build_object_anchors(v21_root, priors, partial_surface_weight)
    estimate = None
    ci = [None, None]
    residuals: list[dict[str, Any]] = []
    if len(anchors) >= 3:
        alpha, loss = _fit_anchor_scale(anchors, huber_delta)
        scale = math.exp(alpha)
        rng = np.random.default_rng(seed)
        boot = []
        for _ in range(bootstrap_replicates):
            picked = rng.integers(0, len(anchors), len(anchors))
            sample = [anchors[int(i)] for i in picked]
            try:
                a, _ = _fit_anchor_scale(sample, huber_delta)
                boot.append(math.exp(a))
            except (ValueError, FloatingPointError):
                continue
        if boot:
            ci = [float(x) for x in np.percentile(boot, [2.5, 97.5])]
        residuals = []
        for anchor in anchors:
            direct = _axis_cost(alpha, anchor, False, huber_delta)
            swapped = _axis_cost(alpha, anchor, True, huber_delta)
            chosen_swap = swapped < direct
            terms = []
            for axis, dim in anchor["dimensions"].items():
                prior_axis = ("W" if axis == "L" else "L") if chosen_swap and axis in {"L", "W"} else axis
                prior_dim = anchor["dimensions"].get(prior_axis, dim)
                sigma = math.sqrt(dim["geometry_sigma_log"] ** 2 + prior_dim["prior_sigma_log"] ** 2)
                resid = (alpha + math.log(dim["relative_value_vggt_units"])
                         - prior_dim["prior_mu_log_m"]) / sigma
                terms.append({"axis": axis, "prior_axis": prior_axis,
                              "standardized_log_residual": resid,
                              "normalized_axis_weight": dim["normalized_axis_weight"]})
            residuals.append({"physical_object_id": anchor["physical_object_id"],
                              "prior_category": anchor["prior_category"],
                              "assignment": "lw_swapped" if chosen_swap else "direct",
                              "robust_loss_contribution": anchor["object_weight"] * min(direct, swapped),
                              "axis_residuals": terms})
        abs_res = []
        for item in residuals:
            vals = [abs(x["standardized_log_residual"]) for x in item["axis_residuals"]]
            abs_res.append(float(np.median(vals)))
        between = float(1.4826 * np.median(np.abs(np.asarray(abs_res) - np.median(abs_res))))
        ci_rel_width = ((ci[1] - ci[0]) / scale) if ci[0] is not None else None
        confidence = "medium" if len(anchors) >= 20 and ci_rel_width is not None and ci_rel_width <= 0.25 and between <= 1.5 else "low"
        if len(anchors) < 5 or ci_rel_width is None or ci_rel_width > 0.75:
            confidence = "unreliable" if len(anchors) < 3 or ci_rel_width is None else "low"
        estimate = {"scale_m_per_vggt_unit": scale, "scale_ci95": ci,
                    "status": "prior_supported_approximate",
                    "accepted_for_approximate_object_estimates": True,
                    "metric_labels_enabled": False,
                    "confidence": confidence,
                    "n_unique_physical_objects": len(anchors),
                    "n_categories": len({x["prior_category"] for x in anchors}),
                    "objective": "sum over unique objects of min(direct L/W, swapped L/W) weighted Huber((log(s*r)-mu)/sqrt(sigma_prior^2+sigma_geometry^2)); H fixed",
                    "huber_delta_standardized": huber_delta,
                    "partial_surface_weight": partial_surface_weight,
                    "bootstrap": {"method": "physical_object_id resampling with replacement",
                                  "seed": seed, "replicates_requested": bootstrap_replicates,
                                  "replicates_valid": len(boot), "ci95": ci},
                    "robust_loss": loss, "between_object_standardized_log_mad": between,
                    "object_residuals": residuals,
                    "anchors": anchors,
                    "limitations": ["Only seven unique office objects currently pass Qwen-full/untruncated and three-axis geometry gates.",
                                    "The available ARKitScenes priors are based on a local 10-scene Training subset, not the full public training split.",
                                    "Category transfer for desk/table, bookcase/shelf, and monitor/tv_monitor is an explicit assumption.",
                                    "Qwen and partial 3D surfaces are not independent metric measurements."],
                    "used_office_furniture_measurements": False,
                    "used_sealed_ground_truth": False}
    else:
        estimate = {"scale_m_per_vggt_unit": None, "scale_ci95": [None, None],
                    "status": "not_identifiable", "accepted_for_approximate_object_estimates": False,
                    "metric_labels_enabled": False, "confidence": "unreliable",
                    "n_unique_physical_objects": len(anchors),
                    "reason": "fewer_than_three_unique_physical_objects_with_valid category prior, full visibility, and uncertainty-bearing axes",
                    "anchors": anchors, "used_office_furniture_measurements": False,
                    "used_sealed_ground_truth": False}
    category_names = sorted({x["prior_category"] for x in anchors})
    total_weighted_loss = sum(x.get("robust_loss_contribution", 0.0) for x in residuals) if estimate.get("scale_m_per_vggt_unit") else None
    per_category = []
    for category in sorted(priors.get("categories", {})):
        subset = [x for x in anchors if x["prior_category"] == category]
        if subset:
            c_alpha, c_loss = _fit_anchor_scale(subset, huber_delta)
            leave = [x for x in anchors if x["prior_category"] != category]
            leave_scale = math.exp(_fit_anchor_scale(leave, huber_delta)[0]) if len(leave) >= 3 else None
            category_loss = sum(x.get("robust_loss_contribution", 0.0) for x in residuals
                                if x.get("prior_category") == category) if estimate.get("scale_m_per_vggt_unit") else None
            per_category.append({"category": category, "n_unique_physical_objects": len(subset),
                                 "prior_sample_count": priors["categories"][category]["sample_count"],
                                 "total_object_weight": sum(x["object_weight"] for x in subset),
                                 "full_fit_robust_loss_contribution": category_loss,
                                 "share_of_full_fit_robust_loss": (category_loss / total_weighted_loss
                                                                    if category_loss is not None and total_weighted_loss
                                                                    else None),
                                 "standalone_scale_m_per_vggt_unit": math.exp(c_alpha),
                                 "standalone_robust_loss": c_loss,
                                 "leave_one_category_out_scale_m_per_vggt_unit": leave_scale,
                                 "delta_log_scale_vs_full": (math.log(leave_scale) - math.log(estimate["scale_m_per_vggt_unit"])
                                                              if leave_scale and estimate["scale_m_per_vggt_unit"] else None),
                                 "excluded_from_fit": False})
        else:
            per_category.append({"category": category, "n_unique_physical_objects": 0,
                                 "prior_sample_count": priors["categories"][category]["sample_count"],
                                 "standalone_scale_m_per_vggt_unit": None,
                                 "leave_one_category_out_scale_m_per_vggt_unit": None,
                                 "excluded_from_fit": True,
                                 "reason": "no eligible office physical object mapped to this prior category"})
    ablation = {"method": "leave-one-prior-category-out refit; one physical object contributes one grouped likelihood",
                "full_fit_scale_m_per_vggt_unit": estimate.get("scale_m_per_vggt_unit"),
                "full_fit_ci95": estimate.get("scale_ci95"),
                "categories_with_office_evidence": category_names,
                "category_contributions": per_category,
                "used_ground_truth": False,
                "used_office_furniture_measurements": False}
    estimate["category_contributions"] = per_category
    return estimate, {"decisions": decisions, "ablation": ablation}
