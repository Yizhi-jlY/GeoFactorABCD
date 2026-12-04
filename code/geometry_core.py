"""Auditable geometric primitives for the blind office reconstruction.

Coordinate convention: VGGT input/output uses OpenCV camera axes (x right, y down,
z forward). VGGT ``ext`` is world-to-camera [R|t]. The delivered room frame is right
handed with X/Y horizontal and Z up. No per-case tape measurement is read here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

WALL_PLANE_CATEGORIES=frozenset({"window","door","whiteboard","mirror"})


def geometry_model_for_category(category: str, qwen_fixed_structure_hint: bool = False) -> str:
    """Choose geometry type from object class, never from the generic Qwen hint.

    A generic Qwen ``fixed_structure`` hint is not sufficient: movable cabinets and
    bookcases often stand against a wall but still need a volumetric OBB.
    """
    del qwen_fixed_structure_hint  # retained in signature to make the ignored hint explicit
    return ("wall_plane" if str(category or "").strip().lower() in WALL_PLANE_CATEGORIES
            else "observed_surface_obb")


def fuse_per_view_extents(view_points: list[np.ndarray], axes: dict[str, Any],
                          pooled_extents: dict[str, float | None], min_views: int = 3,
                          seed: int = 42, n_boot: int = 1000) -> dict:
    """Robustly fuse OBB spans across complete views in a shared room-frame basis.

    Each view contributes one 2--98 percentile span. With enough views, retain
    the pooled estimate when it agrees with the complete-view spread; otherwise
    use the per-axis median to resist cross-view drift. Sparse cases retain the
    original pooled estimate.
    """
    if min_views < 1:
        raise ValueError("min_views must be positive")
    out={"extents":{},"ci95":{},"view_extent_spread95":{},"view_count":{},
         "method_by_axis":{},"per_view_extents":{}}
    for axis in "LWH":
        raw=axes.get(axis)
        if raw is None:
            vector=np.asarray([0.0,0.0,1.0] if axis=="H" else [0.0,0.0,0.0],dtype=float)
        else:
            vector=np.asarray(raw,dtype=float).reshape(-1)
            if vector.size==2:
                vector=np.r_[vector,0.0]
        norm=float(np.linalg.norm(vector))
        spans=[]
        if norm>1e-12 and np.isfinite(vector).all():
            vector=vector/norm
            for points in view_points:
                p=np.asarray(points,dtype=float)
                if p.ndim!=2 or p.shape[1]!=3:
                    continue
                p=p[np.isfinite(p).all(axis=1)]
                if len(p)<30:
                    continue
                projection=p@vector
                lo,hi=np.percentile(projection,[2,98])
                if np.isfinite(lo) and np.isfinite(hi) and hi>lo:
                    spans.append(float(hi-lo))
        out["per_view_extents"][axis]=spans
        out["view_count"][axis]=len(spans)
        if len(spans)>=min_views:
            spread=[float(x) for x in np.percentile(spans,[2.5,97.5])]
            out["view_extent_spread95"][axis]=spread
            pooled=pooled_extents.get(axis)
            if pooled is not None and spread[0]<=float(pooled)<=spread[1]:
                out["extents"][axis]=float(pooled)
                out["ci95"][axis]=None
                out["method_by_axis"][axis]="pooled_extent_consistent_with_complete_view_spread"
            else:
                out["extents"][axis]=float(np.median(spans))
                rng=np.random.default_rng(seed+len(axis))
                samples=rng.choice(np.asarray(spans,dtype=float),size=(n_boot,len(spans)),replace=True)
                medians=np.median(samples,axis=1)
                out["ci95"][axis]=[float(x) for x in np.percentile(medians,[2.5,97.5])]
                out["method_by_axis"][axis]="median_of_complete_view_2_98_spans_pooled_outlier"
        else:
            out["extents"][axis]=pooled_extents.get(axis)
            out["ci95"][axis]=None
            out["view_extent_spread95"][axis]=None
            out["method_by_axis"][axis]="pooled_visible_surface_fallback_insufficient_complete_views"
    out["ci95_method"]="bootstrap CI of median per-view 2-98% span; view spread is reported separately and does not infer hidden surfaces"
    return out


def evidence_adjusted_axis_confidence(base_confidence: Any, extent_value: float | None,
                                      observed_views: int | None,
                                      truncated_observation_fraction: float | None = None,
                                      full_visibility_fraction: float | None = None,
                                      complete_view_count: int | None = None,
                                      view_spread95: list[float] | None = None) -> dict:
    """Return observed-extent evidence confidence and a separate scope score.

    Repeated, consistent complete views can raise confidence in the observed
    extent. Truncation/visibility affects the separate scope score, so a stable
    partial surface is not mislabeled as a complete object dimension. Neither
    score is a calibrated probability; metric-scale confidence remains separate.
    """
    def bounded(value: Any, default: float) -> float:
        try:
            x=float(value)
        except (TypeError,ValueError):
            return default
        return float(np.clip(x,0.0,1.0)) if np.isfinite(x) else default

    base=bounded(base_confidence,0.0)
    try:n_views=max(0,int(observed_views)) if observed_views is not None else None
    except (TypeError,ValueError):n_views=None
    n_complete=None
    try:n_complete=max(0,int(complete_view_count)) if complete_view_count is not None else None
    except (TypeError,ValueError):n_complete=None
    trunc=bounded(truncated_observation_fraction,0.0)
    full=bounded(full_visibility_fraction,1.0)
    if n_complete is not None and n_views and n_views>0:
        view_coverage=min(1.0,n_complete/n_views)*(0.5+0.5*full)
        independent_view_support=min(1.0,n_complete/3.0)
        coverage_source="complete_full_untruncated_views"
    elif n_views is not None and (truncated_observation_fraction is not None or full_visibility_fraction is not None):
        view_coverage=(1.0-trunc)*(0.5+0.5*full)*min(1.0,n_views/3.0)
        independent_view_support=0.0
        coverage_source="visibility_and_truncation_fallback_no_extent_consensus"
    else:
        view_coverage=1.0
        independent_view_support=0.0
        coverage_source="coverage_unavailable_neutral_fallback"
    consistency=1.0
    consistency_available=False
    try:
        lo,hi=float(view_spread95[0]),float(view_spread95[1])
        extent=float(extent_value) if extent_value is not None else None
        if extent is not None and np.isfinite(extent) and extent>1e-12 and np.isfinite([lo,hi]).all() and hi>=lo:
            consistency=1.0/(1.0+(hi-lo)/extent)
            consistency_available=True
    except (TypeError,ValueError,IndexError):
        pass
    consensus_support=float(np.clip(independent_view_support*consistency,0.0,1.0))
    # Noisy-OR combines independent evidence sources without calling the result
    # a probability. The separate scope score carries partial/truncated coverage.
    score=float(np.clip(1.0-(1.0-base)*(1.0-consensus_support),0.0,1.0))
    return {"score":score,"scope_confidence":float(np.clip(view_coverage,0.0,1.0)),
            "components":{"base_fit_stability":base,
            "view_coverage":float(view_coverage),"view_coverage_source":coverage_source,
            "independent_view_support":float(independent_view_support),
            "consensus_support":consensus_support,
            "complete_view_count":n_complete,"observed_view_count":n_views,
            "truncated_observation_fraction":trunc,
            "qwen_full_visibility_fraction":full,
            "cross_view_consistency":float(consistency),
            "cross_view_consistency_available":consistency_available,
            "interpretation":"observed-extent evidence score; not a calibrated probability; scope completeness and metric-scale confidence are separate"}}


@dataclass(frozen=True)
class PadTransform:
    original_width: int
    original_height: int
    target_size: int
    resized_width: int
    resized_height: int
    pad_left: int
    pad_top: int
    scale_x: float
    scale_y: float
    # Pixel-center-aware affine map from original pixels to network pixels.
    affine_original_to_network: np.ndarray


def pad_transform(width: int, height: int, target: int = 518, multiple: int = 14) -> PadTransform:
    """Match VGGT ``load_and_preprocess_images(mode='pad')`` and save its affine map."""
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if width >= height:
        new_w = target
        new_h = round(height * (new_w / width) / multiple) * multiple
    else:
        new_h = target
        new_w = round(width * (new_h / height) / multiple) * multiple
    new_w = min(target, max(multiple, new_w))
    new_h = min(target, max(multiple, new_h))
    left = (target - new_w) // 2
    top = (target - new_h) // 2
    sx, sy = new_w / width, new_h / height
    # PIL resize uses pixel centers; include the half-pixel offset in K mapping.
    A = np.array([[sx, 0.0, left + (sx - 1.0) / 2.0],
                  [0.0, sy, top + (sy - 1.0) / 2.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    return PadTransform(width, height, target, new_w, new_h, left, top, sx, sy, A)


def intrinsics_network_to_original(K_network: np.ndarray, transform: PadTransform) -> np.ndarray:
    """Map pinhole intrinsics from padded VGGT input pixels back to original pixels."""
    K = np.asarray(K_network, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"K must be 3x3, got {K.shape}")
    return np.linalg.inv(transform.affine_original_to_network) @ K


def original_to_network_xy(xy: np.ndarray, transform: PadTransform) -> np.ndarray:
    p = np.asarray(xy, dtype=np.float64)
    return p @ transform.affine_original_to_network[:2, :2].T + transform.affine_original_to_network[:2, 2]


def network_to_original_xy(xy: np.ndarray, transform: PadTransform) -> np.ndarray:
    p = np.asarray(xy, dtype=np.float64)
    A = transform.affine_original_to_network
    return (p - A[:2, 2]) @ np.linalg.inv(A[:2, :2]).T


def transform_mask_to_network(mask: np.ndarray, transform: PadTransform) -> np.ndarray:
    """Nearest-neighbour mask resize plus zero padding; padded pixels stay invalid."""
    import cv2
    m = np.asarray(mask, dtype=np.uint8)
    if m.shape != (transform.original_height, transform.original_width):
        raise ValueError("mask dimensions do not match its original image")
    resized = cv2.resize(m, (transform.resized_width, transform.resized_height),
                         interpolation=cv2.INTER_NEAREST)
    out = np.zeros((transform.target_size, transform.target_size), dtype=bool)
    y0, x0 = transform.pad_top, transform.pad_left
    out[y0:y0 + transform.resized_height, x0:x0 + transform.resized_width] = resized > 0
    return out


def transform_rgb_to_network(rgb: np.ndarray, transform: PadTransform,
                             fill: int = 255) -> np.ndarray:
    import cv2
    arr = np.asarray(rgb)
    if arr.shape[:2] != (transform.original_height, transform.original_width):
        raise ValueError("RGB dimensions do not match transform")
    resized = cv2.resize(arr, (transform.resized_width, transform.resized_height),
                         interpolation=cv2.INTER_CUBIC)
    out = np.full((transform.target_size, transform.target_size, 3), fill, dtype=np.uint8)
    y0, x0 = transform.pad_top, transform.pad_left
    out[y0:y0 + transform.resized_height, x0:x0 + transform.resized_width] = resized
    return out


def transform_depth_to_network(depth: np.ndarray, transform: PadTransform,
                               invalid: float = np.nan) -> np.ndarray:
    import cv2
    d = np.asarray(depth, dtype=np.float32)
    if d.shape != (transform.original_height, transform.original_width):
        raise ValueError("depth dimensions do not match transform")
    resized = cv2.resize(d, (transform.resized_width, transform.resized_height),
                         interpolation=cv2.INTER_LINEAR)
    out = np.full((transform.target_size, transform.target_size), invalid, dtype=np.float32)
    y0, x0 = transform.pad_top, transform.pad_left
    out[y0:y0 + transform.resized_height, x0:x0 + transform.resized_width] = resized
    return out


def transform_record(t: PadTransform) -> dict[str, Any]:
    return {"original_width": t.original_width, "original_height": t.original_height,
            "target_size": t.target_size, "resized_width": t.resized_width,
            "resized_height": t.resized_height, "pad_left": t.pad_left,
            "pad_top": t.pad_top, "scale_x": t.scale_x, "scale_y": t.scale_y,
            "affine_original_to_network": t.affine_original_to_network.tolist(),
            "pixel_coordinate_convention": "pixel centers; half-pixel resize offset included"}


def camera_to_world(ext_w2c: np.ndarray) -> np.ndarray:
    """Invert VGGT's world-to-camera [R|t] into camera-to-world 4x4."""
    ext = np.asarray(ext_w2c, dtype=np.float64)
    if ext.shape != (3, 4):
        raise ValueError(f"world-to-camera ext must be 3x4, got {ext.shape}")
    T = np.eye(4, dtype=np.float64)
    T[:3, :4] = ext
    return np.linalg.inv(T)


def world_to_camera(points_world: np.ndarray, ext_w2c: np.ndarray) -> np.ndarray:
    p = np.asarray(points_world, dtype=np.float64)
    ext = np.asarray(ext_w2c, dtype=np.float64)
    return p @ ext[:, :3].T + ext[:, 3]


def project(points_camera: np.ndarray, K: np.ndarray) -> np.ndarray:
    p = np.asarray(points_camera, dtype=np.float64)
    z = p[..., 2]
    xy = np.full(p.shape[:-1] + (2,), np.nan, dtype=np.float64)
    ok = np.isfinite(p).all(axis=-1) & (z > 1e-8)
    xy[..., 0][ok] = K[0, 0] * p[..., 0][ok] / z[ok] + K[0, 2]
    xy[..., 1][ok] = K[1, 1] * p[..., 1][ok] / z[ok] + K[1, 2]
    return xy


def reprojection_audit(world_points: np.ndarray, ext_w2c: np.ndarray, K_network: np.ndarray,
                       valid_pixels: np.ndarray | None = None, stride: int = 10) -> dict:
    """Self-projection check for VGGT world_points/ext/intr consistency in network pixels."""
    pts = np.asarray(world_points, dtype=np.float64)
    h, w = pts.shape[:2]
    yy, xx = np.mgrid[0:h:stride, 0:w:stride]
    q = pts[::stride, ::stride].reshape(-1, 3)
    net_xy = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1).astype(np.float64)
    ok = np.isfinite(q).all(axis=1)
    if valid_pixels is not None:
        ok &= np.asarray(valid_pixels, dtype=bool)[::stride, ::stride].reshape(-1)
    cam = world_to_camera(q[ok], ext_w2c)
    predicted = project(cam, np.asarray(K_network, dtype=np.float64))
    err = np.linalg.norm(predicted - net_xy[ok], axis=1)
    err = err[np.isfinite(err)]
    if not err.size:
        return {"n": 0, "median_px": None, "p95_px": None, "max_px": None}
    return {"n": int(err.size), "median_px": float(np.median(err)),
            "p95_px": float(np.percentile(err, 95)), "max_px": float(np.max(err))}


def _huber(x: np.ndarray, delta: float) -> np.ndarray:
    a = np.abs(x)
    return np.where(a <= delta, 0.5 * x * x, delta * (a - 0.5 * delta))


def _fit_huber_location(views: list[tuple[np.ndarray, np.ndarray]],
                        delta: float = 0.15, iterations: int = 20) -> float:
    alpha = float(np.median(np.concatenate([x for x, _ in views])))
    for _ in range(iterations):
        means = []
        for logs, weights in views:
            residual = logs - alpha
            robust = np.minimum(1.0, delta / np.maximum(np.abs(residual), 1e-12))
            w = weights * robust
            means.append(float(np.sum(w * logs) / max(float(w.sum()), 1e-12)))
        updated = float(np.mean(means))
        if abs(updated - alpha) < 1e-8:
            break
        alpha = updated
    return alpha


def estimate_global_scale(depth_vggt: list[np.ndarray], depth_unidepth: list[np.ndarray],
                          confidence: list[np.ndarray], seed: int = 42,
                          max_samples_per_view: int = 12000) -> dict:
    """Robust joint log-depth fit over valid pixels with equal weight per camera.

    Minimize sum_v mean_p w_vp * Huber(log(d_uni)-log(d_vggt)-alpha).
    The estimate is exp(alpha); no per-view median or case measurement enters.
    """
    if not (len(depth_vggt) == len(depth_unidepth) == len(confidence)):
        raise ValueError("depth/confidence lists must have equal lengths")
    rng = np.random.default_rng(seed)
    per_view: list[tuple[np.ndarray, np.ndarray]] = []
    for dv, du, cf in zip(depth_vggt, depth_unidepth, confidence):
        dv = np.asarray(dv, dtype=np.float64)
        du = np.asarray(du, dtype=np.float64)
        cf = np.asarray(cf, dtype=np.float64)
        if dv.shape != du.shape or dv.shape != cf.shape:
            raise ValueError("VGGT depth, UniDepth depth, confidence shapes must match")
        good = np.isfinite(dv) & np.isfinite(du) & np.isfinite(cf) & (dv > 1e-4) & (du > 0.05)
        if good.sum() < 100:
            continue
        threshold = np.quantile(cf[good], 0.35)
        good &= cf >= threshold
        idx = np.flatnonzero(good)
        if len(idx) > max_samples_per_view:
            idx = np.sort(rng.choice(idx, max_samples_per_view, replace=False))
        ratio_log = np.log(du.flat[idx]) - np.log(dv.flat[idx])
        w = cf.flat[idx]
        w = np.clip(w / max(float(np.median(w)), 1e-8), 0.05, 5.0)
        per_view.append((ratio_log, w))
    if len(per_view) < 3:
        return {"scale": None, "status": "not_identifiable",
                "reason": "fewer_than_three_views_with_valid_overlap", "n_views": len(per_view)}
    all_logs = np.concatenate([x for x, _ in per_view])
    lo, hi = np.percentile(all_logs, [2, 98])
    lo, hi = float(lo - 0.5), float(hi + 0.5)
    alpha = _fit_huber_location(per_view)
    alpha = float(np.clip(alpha, lo, hi))
    scale = float(np.exp(alpha))
    view_residuals = [logs - alpha for logs, _ in per_view]
    view_medians = np.array([np.median(x) for x in view_residuals])
    view_mad = np.array([1.4826 * np.median(np.abs(x - np.median(x))) for x in view_residuals])
    # Camera bootstrap quantifies between-view uncertainty, not a hidden-size fit.
    boot = []
    for _ in range(120):
        picked = rng.integers(0, len(per_view), len(per_view))
        views_b = []
        for i in picked:
            logs_i, weights_i = per_view[i]
            if len(logs_i) > 1500:
                ids = rng.choice(len(logs_i), 1500, replace=False)
                logs_i, weights_i = logs_i[ids], weights_i[ids]
            views_b.append((logs_i, weights_i))
        boot.append(float(np.exp(np.clip(_fit_huber_location(views_b, iterations=12), lo, hi))))
    ci = np.percentile(boot, [2.5, 97.5]).tolist()
    median_abs = float(np.median(np.abs(view_medians)))
    spread = float(1.4826 * np.median(np.abs(view_medians - np.median(view_medians))))
    if spread <= 0.15 and median_abs <= 0.15:
        confidence_label = "medium"
    elif spread <= 0.30 and median_abs <= 0.30:
        confidence_label = "low"
    else:
        confidence_label = "unreliable"
    return {"scale": scale, "status": "metric_model_prior_unverified",
            "scale_source": "joint robust log-depth alignment: VGGT camera-space depth + UniDepth v2",
            "confidence": confidence_label, "n_views": len(per_view),
            "samples_per_view": [int(len(x)) for x, _ in per_view],
            "view_log_residual_median": view_medians.tolist(),
            "view_log_residual_mad": view_mad.tolist(),
            "between_view_log_mad": spread,
            "camera_bootstrap_scale_ci95": [float(x) for x in ci],
            "objective": "equal-view mean of confidence-weighted Huber(0.15) log-depth residuals",
            "used_ground_truth": False}


def estimate_floor_frame(world_points: list[np.ndarray], confidence: list[np.ndarray],
                         transforms: list[PadTransform], camera_to_world_mats: list[np.ndarray],
                         seed: int = 42, iterations: int = 600,
                         exclude_masks: list[np.ndarray] | None = None) -> dict:
    """Find a candidate floor plane from lower image regions and make Z point upward."""
    rng = np.random.default_rng(seed)
    samples = []
    exclude_masks = exclude_masks or [None] * len(world_points)
    for pts, conf, tr, excluded in zip(world_points, confidence, transforms, exclude_masks):
        h, w = pts.shape[:2]
        y0 = tr.pad_top + int(tr.resized_height * 0.58)
        finite_conf = np.isfinite(conf)
        if not finite_conf.any():
            continue
        valid = np.isfinite(pts).all(axis=2) & finite_conf & (conf >= np.quantile(conf[finite_conf], 0.55))
        valid[:y0] = False
        if excluded is not None:
            valid &= ~np.asarray(excluded, dtype=bool)
        pix = pts[valid]
        if len(pix) > 2500:
            pix = pix[rng.choice(len(pix), 2500, replace=False)]
        if len(pix):
            samples.append(pix)
    if not samples:
        return {"status": "unreliable", "reason": "no_floor_candidate_points"}
    X = np.concatenate(samples, axis=0)
    if len(X) < 50:
        return {"status": "unreliable", "reason": "too_few_floor_candidate_points"}
    scale_span = float(np.linalg.norm(np.percentile(X, 95, axis=0) - np.percentile(X, 5, axis=0)))
    threshold = max(scale_span * 0.004, 1e-5)
    best = np.zeros(len(X), dtype=bool)
    for _ in range(iterations):
        ids = rng.choice(len(X), 3, replace=False)
        p0, p1, p2 = X[ids]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-10:
            continue
        n /= norm
        d = -np.dot(n, p0)
        inliers = np.abs(X @ n + d) <= threshold
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < max(50, int(len(X) * 0.08)):
        return {"status": "unreliable", "reason": "no_dominant_floor_plane",
                "candidate_points": int(len(X)), "best_inliers": int(best.sum()),
                "threshold_vggt_units": threshold}
    P = X[best]
    center = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - center, full_matrices=False)
    z_up = vt[-1] / np.linalg.norm(vt[-1])
    cams = np.stack([T[:3, 3] for T in camera_to_world_mats])
    if np.dot(z_up, cams.mean(axis=0) - center) < 0:
        z_up = -z_up
    # X is the first camera's right axis projected onto the floor plane.
    x_axis = camera_to_world_mats[0][:3, 0]
    x_axis = x_axis - np.dot(x_axis, z_up) * z_up
    if np.linalg.norm(x_axis) < 1e-8:
        x_axis = np.array([1.0, 0.0, 0.0]) - z_up * z_up[0]
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_up, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_up)
    R_world_to_room = np.stack([x_axis, y_axis, z_up], axis=1)
    distances = (X @ z_up + (-np.dot(z_up, center)))
    residuals = np.abs(distances[best])
    return {"status": "candidate_floor_aligned", "origin_world_vggt": center.tolist(),
            "R_world_to_room": R_world_to_room.tolist(), "z_up_world": z_up.tolist(),
            "candidate_points": int(len(X)), "inlier_points": int(best.sum()),
            "inlier_fraction": float(best.mean()), "threshold_vggt_units": threshold,
            "plane_residual_median_vggt_units": float(np.median(residuals)),
            "plane_residual_p95_vggt_units": float(np.percentile(residuals, 95)),
            "coordinate_convention": "X/Y horizontal, Z up; origin on candidate floor plane",
            "used_ground_truth": False}


def transform_points_world_to_room(points: np.ndarray, origin: np.ndarray,
                                   R_world_to_room: np.ndarray) -> np.ndarray:
    return (np.asarray(points, dtype=np.float64) - np.asarray(origin)) @ np.asarray(R_world_to_room)


def transform_pose_world_to_room(c2w_world: np.ndarray, origin: np.ndarray,
                                 R_world_to_room: np.ndarray) -> np.ndarray:
    T = np.asarray(c2w_world, dtype=np.float64).copy()
    R = np.asarray(R_world_to_room, dtype=np.float64)
    T[:3, :3] = R.T @ T[:3, :3]
    T[:3, 3] = (T[:3, 3] - origin) @ R
    return T


def wall_plane_lwh_mapping(plane: dict) -> dict:
    """Map a fitted wall-plane basis to horizontal L, unobservable W, and vertical H.

    Legacy V2.1 predictions stored the plane extents in ``basis_u/basis_v`` order,
    but some objects attached those vectors to L/H without checking which basis was
    vertical. This mapping keeps the observed lengths and endpoint directions paired.
    """
    try:
        u=np.asarray(plane["basis_u"],dtype=float).reshape(3)
        v=np.asarray(plane["basis_v"],dtype=float).reshape(3)
        extents=np.asarray(plane["plane_extents"],dtype=float).reshape(2)
    except (KeyError,TypeError,ValueError):
        return {"axes":{},"relative_extents":{"L":None,"W":None,"H":None},
                "edge_pairs":{},"vertical_basis":None,"status":"wall_plane_basis_unavailable"}
    nu=float(np.linalg.norm(u));nv=float(np.linalg.norm(v))
    if (not np.isfinite(u).all() or not np.isfinite(v).all() or not np.isfinite(extents).all()
            or nu<=1e-12 or nv<=1e-12):
        return {"axes":{},"relative_extents":{"L":None,"W":None,"H":None},
                "edge_pairs":{},"vertical_basis":None,"status":"wall_plane_basis_degenerate"}
    u=u/nu;v=v/nv
    if abs(float(u[2]))>=abs(float(v[2])):
        axis_l,span_l,axis_h,span_h=v,float(extents[1]),u,float(extents[0])
        vertical_basis="basis_u"
        edge_pairs={"L":[(0,2),(1,3)],"H":[(0,1),(2,3)]}
    else:
        axis_l,span_l,axis_h,span_h=u,float(extents[0]),v,float(extents[1])
        vertical_basis="basis_v"
        edge_pairs={"L":[(0,1),(2,3)],"H":[(0,2),(1,3)]}
    normal=plane.get("normal")
    axes={"L":axis_l.tolist(),"H":axis_h.tolist()}
    if normal is not None:
        w=np.asarray(normal,dtype=float).reshape(3)
        norm=float(np.linalg.norm(w))
        if np.isfinite(w).all() and norm>1e-12:
            axes["W"]=(w/norm).tolist()
    return {"axes":axes,"relative_extents":{"L":span_l,"W":None,"H":span_h},
            "edge_pairs":edge_pairs,"vertical_basis":vertical_basis,"status":"mapped_from_room_z_up"}


def robust_obb(points_room: np.ndarray) -> dict:
    """Observed-surface horizontal PCA box; Z remains vertical and is never sorted."""
    p = np.asarray(points_room, dtype=np.float64)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) < 30:
        return {"status": "insufficient_observed_surface", "n_points": int(len(p)),
                "center": None, "yaw_rad": None, "L": None, "W": None, "H": None}
    center_xy = np.median(p[:, :2], axis=0)
    cov = np.cov((p[:, :2] - center_xy).T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    major, minor = vecs[:, order[0]], vecs[:, order[1]]
    proj_l = (p[:, :2] - center_xy) @ major
    proj_w = (p[:, :2] - center_xy) @ minor
    z = p[:, 2]
    ql, qw, qz = np.percentile(proj_l, [2, 98]), np.percentile(proj_w, [2, 98]), np.percentile(z, [2, 98])
    cxy = center_xy + major * np.mean(ql) + minor * np.mean(qw)
    cz = float(np.mean(qz))
    ratio = float(max(vals[order[0]], 1e-12) / max(vals[order[1]], 1e-12))
    return {"status": "observed_surface_obb", "n_points": int(len(p)),
            "center": [float(cxy[0]), float(cxy[1]), cz],
            "yaw_rad": float(np.arctan2(major[1], major[0])) if ratio >= 1.12 else None,
            "L": float(ql[1] - ql[0]), "W": float(qw[1] - qw[0]),
            "H": float(qz[1] - qz[0]),
            "local_axes_room": {"L": major.tolist(), "W": minor.tolist(), "H": [0.0, 0.0, 1.0]},
            "pca_eigenvalue_ratio_LW": ratio,
            "extent_quantiles": [0.02, 0.98],
            "dimensions_semantics": "visible fused surface extent; not full-object GT"}


def obb_corners(obb: dict) -> np.ndarray:
    if obb.get("center") is None or any(obb.get(k) is None for k in ("L", "W", "H")):
        return np.empty((0, 3), dtype=np.float64)
    c = np.array(obb["center"], dtype=np.float64)
    axis_l = np.array(obb["local_axes_room"]["L"], dtype=np.float64)
    axis_w = np.array(obb["local_axes_room"]["W"], dtype=np.float64)
    axis_h = np.array([0.0, 0.0, 1.0])
    corners = []
    for z in (-0.5, 0.5):
        for y in (-0.5, 0.5):
            for x in (-0.5, 0.5):
                corners.append(c + x * obb["L"] * axis_l + y * obb["W"] * axis_w + z * obb["H"] * axis_h)
    return np.asarray(corners)

