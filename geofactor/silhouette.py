"""Silhouette observation model.

A projected cuboid is a convex polygon; a segmented mask gives contour points. The
residual is the signed distance from each observed contour point to the projected
silhouette polygon (positive outside). This avoids brittle per-edge correspondence while
remaining an exact, differentiable-in-practice measurement: no GT enters the factor.
"""
import numpy as np
from .geometry import cuboid, camera_project


def convex_hull(points):
    p = np.unique(np.round(np.asarray(points, float), 6), axis=0)
    if len(p) < 3:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo = []
    for q in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    up = []
    for q in p[::-1]:
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0:
            up.pop()
        up.append(q)
    return np.array(lo[:-1] + up[:-1])


def project_silhouette(q, view):
    uv, z = camera_project(cuboid(np.asarray(q, float)), np.asarray(view["pose"]),
                           view["K"], view.get("distortion", [0, 0]))
    if np.any(z < 0.05):
        return None
    return convex_hull(uv)


def signed_distance(points, poly):
    """Signed distance of image points to a convex polygon (inside negative)."""
    p = np.asarray(points, float).reshape(-1, 2)
    if poly is None or len(poly) < 3:
        return np.full(len(p), 50.0)
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    denom = np.maximum((ab ** 2).sum(1), 1e-12)
    ap = p[:, None, :] - a[None, :, :]
    t = np.clip((ap * ab[None]).sum(2) / denom, 0, 1)
    proj = a[None] + t[..., None] * ab[None]
    dist = np.linalg.norm(p[:, None, :] - proj, axis=2).min(1)
    e = b - a
    v = p[:, None, :] - a[None, :, :]
    cr = e[None, :, 0] * v[..., 1] - e[None, :, 1] * v[..., 0]
    inside = np.all(cr >= -1e-9, 1) | np.all(cr <= 1e-9, 1)
    return np.where(inside, -dist, dist)


def contour_points(mask, max_points=36, eps=1.5):
    """Deterministic contour subsampling from a binary mask."""
    try:
        import cv2
    except ImportError:  # pragma: no cover
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return np.zeros((0, 2))
        idx = np.linspace(0, len(xs) - 1, min(max_points, len(xs))).astype(int)
        return np.stack([xs[idx], ys[idx]], 1).astype(float)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros((0, 2))
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2)
    # densify: keep the polygon but sample uniformly along it (arc-length)
    if len(c) > max_points:
        idx = np.linspace(0, len(c) - 1, max_points).astype(int)
        pts = c[idx]
    else:
        pts = c
    approx = cv2.approxPolyDP(c.reshape(-1, 1, 2).astype(np.int32), eps, True).reshape(-1, 2)
    if len(approx) >= 4:
        # re-sample along the simplified polygon so corners are represented
        seg = np.linalg.norm(np.diff(np.vstack([approx, approx[:1]]), axis=0), axis=1)
        cum = np.r_[0, np.cumsum(seg)]
        total = cum[-1]
        if total > 4:
            t = np.linspace(0, total, max_points, endpoint=False)
            k = np.clip(np.searchsorted(cum, t) - 1, 0, len(approx) - 1)
            frac = (t - cum[k]) / np.maximum(seg[k], 1e-6)
            poly = approx[k] + frac[:, None] * (approx[(k + 1) % len(approx)] - approx[k])
            pts = np.vstack([poly, approx])
    return pts.astype(float)


def mask_iou(q, view, mask, shape):
    poly = project_silhouette(q, view)
    if poly is None:
        return 0.0
    try:
        import cv2
        canvas = np.zeros(shape, np.uint8)
        cv2.fillPoly(canvas, [np.round(poly).astype(np.int32)], 1)
    except ImportError:  # pragma: no cover
        return 0.0
    inter = np.logical_and(canvas, mask).sum()
    union = np.logical_or(canvas, mask).sum()
    return float(inter / union) if union else 0.0
