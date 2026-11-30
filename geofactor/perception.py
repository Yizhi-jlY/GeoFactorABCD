"""Perception front-end: masks -> 3-D points -> oriented cuboid init -> 2-D lines.

Inputs are RGB + an instance mask + a depth map, i.e. the outputs a segmenter and a
depth/SfM stage would provide. Masks are *proposals*: they may be eroded, may merge two
instances, and are never treated as ground truth. Nothing here reads GT sizes.
"""
import numpy as np
from .geometry import camera_project, cuboid


def backproject(mask, depth, view, stride=1):
    """Mask pixels + depth -> world points (metres)."""
    v, u = np.nonzero(mask[::stride, ::stride])
    v, u = v * stride, u * stride
    d = depth[v, u]
    ok = np.isfinite(d) & (d > 0.05) & (d < 30)
    u, v, d = u[ok], v[ok], d[ok]
    if len(d) < 20:
        return np.zeros((0, 3))
    K = np.asarray(view["K"]); pose = np.asarray(view["pose"])
    from scipy.spatial.transform import Rotation
    R = Rotation.from_rotvec(pose[3:6]).as_matrix()
    xc = (u - K[2]) / K[0] * d
    yc = (v - K[3]) / K[1] * d
    cam = np.stack([xc, yc, d], 1)
    return cam @ R + pose[:3]


def init_cuboid(points):
    """Oriented bounding box from a point cluster -> q = [c, log(L,W,H), yaw].

    Yaw is resolved up to a 90 degree ambiguity; the caller keeps both as hypotheses.
    """
    if len(points) < 30:
        return None
    xy = points[:, :2] - points[:, :2].mean(0)
    cov = xy.T @ xy / max(len(xy), 1)
    w, V = np.linalg.eigh(cov)
    yaw = float(np.arctan2(V[1, -1], V[0, -1]))
    R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    loc = xy @ R.T
    lo, hi = loc.min(0), loc.max(0)
    # robust trim: ignore 2% tail from mask bleed
    lo = np.percentile(loc, 2, axis=0); hi = np.percentile(loc, 98, axis=0)
    L, W = float(max(hi[0] - lo[0], .08)), float(max(hi[1] - lo[1], .08))
    cxy = R.T @ ((lo + hi) / 2) + points[:, :2].mean(0)
    z_lo, z_hi = np.percentile(points[:, 2], 2), np.percentile(points[:, 2], 98)
    H = float(max(z_hi - z_lo, .08))
    cz = float(z_lo + H / 2)   # bottom anchored; the floor factor encodes contact
    return np.r_[cxy, cz, np.log([L, W, H]), yaw]


def lines_from_mask(mask, min_len=24, max_lines=14):
    """Line segments on the visible silhouette of the mask (Canny + Hough inside mask)."""
    try:
        import cv2
    except ImportError:  # pragma: no cover
        return np.zeros((0, 4))
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    edges = cv2.Canny(m * 255, 40, 120)
    edges = cv2.bitwise_and(edges, cv2.dilate(m, np.ones((5, 5), np.uint8)) * 255)
    found = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=18, minLineLength=min_len, maxLineGap=4)
    if found is None:
        return np.zeros((0, 4))
    segs = found.reshape(-1, 4).astype(float)
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    order = np.argsort(-lens)[:max_lines]
    return segs[order]


def degrade_mask(mask, rng, erode=1, dropout=0.0, merge=None):
    """Simulate segmenter imperfections without changing the underlying image."""
    try:
        import cv2
    except ImportError:  # pragma: no cover
        return mask
    m = mask.astype(np.uint8)
    if erode:
        m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=erode)
    if dropout > 0:
        keep = rng.random(m.shape) > dropout
        m = (m & keep).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if merge is not None:
        m = np.maximum(m, merge.astype(np.uint8))
    return m.astype(bool)


def observe(instance, depth, view, rng, labels, erode=1, dropout=0.0, merge_prob=0.0):
    """Per-instance proposals: mask (possibly merged) + points + initial cuboid + lines."""
    out = []
    ids = sorted({int(i) for i in np.unique(instance) if i >= 0})
    for oi in ids:
        mask = instance == oi
        if mask.sum() < 250:
            continue
        merged_into = None
        if merge_prob > 0 and len(ids) > 1 and rng.random() < merge_prob:
            others = [j for j in ids if j != oi]
            oj = int(rng.choice(others))
            mask = np.maximum(mask, instance == oj)
            merged_into = oj
        dm = degrade_mask(mask, rng, erode=erode, dropout=dropout)
        pts = backproject(dm, depth, view)
        q0 = init_cuboid(pts) if len(pts) else None
        out.append({"instance": int(oi), "label": labels[oi] if oi < len(labels) else "object",
                    "mask": dm, "points": pts, "q0": q0, "merged_into": merged_into,
                    "lines": lines_from_mask(dm), "mask_area": int(dm.sum())})
    return out


def refine_cuboid(q0, view_masks, height_grid=None, yaw_offsets=(-np.pi / 2, 0.0, np.pi / 2),
                  scale_grid=(0.85, 1.0, 1.18), z_bottom=None, topk=1):
    """Coarse silhouette-IoU search over height / yaw branch / size scale.

    The depth-based box is biased (only visible surfaces are seen), so a discrete search
    over the ambiguous degrees of freedom is run before continuous optimisation. This is a
    deterministic, GT-free initialisation; the returned box is still only a hypothesis.
    """
    from .silhouette import mask_iou
    from .geometry import cuboid
    if q0 is None or not view_masks:
        return q0
    q0 = np.asarray(q0, float)
    heights = np.asarray(height_grid if height_grid is not None else np.linspace(0.35, 2.25, 11))
    best, best_score = q0.copy(), -1.0
    if z_bottom is None:
        z_bottom = float(q0[2] - np.exp(q0[5]) / 2)
    for dyaw in yaw_offsets:
        for dsc in scale_grid:
            for H in heights:
                q = q0.copy()
                q[6] = q0[6] + dyaw
                q[3:5] = q0[3:5] + np.log(dsc)
                q[5] = np.log(H)
                q[2] = float(z_bottom) + H / 2
                scores = [mask_iou(q, v, m, m.shape) for v, m in view_masks]
                s = float(np.mean(scores)) if scores else -1
                if s > best_score:
                    best, best_score = q.copy(), s
    return best
