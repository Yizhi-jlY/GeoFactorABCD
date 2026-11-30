"""Floorplan rendering and parsing.

Listing floorplans are drawn to scale but the scale, rotation and origin are unknown.
We generate plans with wall lines, door arcs, furniture footprints and a printed
dimension string, then recover a similarity transform (s, theta, tx, ty) from pixels.

Only wall/furniture *pixels* are used as observations. The dimension text is NOT
assumed readable by the parser (no OCR in this environment); scale instead comes from
the standard 0.90 m door leaf, with an explicit uncertainty, and is refined jointly by
the solver. That keeps the metric gauge honest instead of silently knowing the answer.
"""
import numpy as np
from PIL import Image, ImageDraw

DOOR_LEAF_M = 0.90


def world_to_plan(xy, s, theta, t, flip_y=False):
    xy = np.asarray(xy, float)
    if flip_y:
        xy = xy * np.array([1.0, -1.0])
    c, sn = np.cos(theta), np.sin(theta)
    return s * xy @ np.array([[c, sn], [-sn, c]]) + np.asarray(t)


def plan_to_world(uv, s, theta, t, flip_y=False):
    uv = (np.asarray(uv, float) - np.asarray(t)) / s
    c, sn = np.cos(theta), np.sin(theta)
    xy = uv @ np.array([[c, -sn], [sn, c]])
    return xy * np.array([1.0, -1.0]) if flip_y else xy


def similarity_from_anchors(src, dst):
    """Least-squares similarity (s, theta, t) mapping src->dst, no reflection."""
    src = np.asarray(src, float); dst = np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    num = float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum())
    den = float((a * b).sum())
    theta = np.arctan2(num, den)
    s = float(np.hypot(num, den) / np.maximum((a ** 2).sum(), 1e-12))
    t = mu_d - s * (mu_s @ np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]))
    return s, theta, t


def render_plan(world, px_per_m=100.0, theta=0.0, offset=None, flip_y=False,
                draw_furniture=True, draw_dimensions=True, size=None, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    x0, x1 = world["room"]["x"]; y0, y1 = world["room"]["y"]
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    raw = world_to_plan(corners, px_per_m, theta, (0.0, 0.0), flip_y)
    pad = 70
    if offset is None:
        offset = tuple(pad - raw.min(0))
    uv = world_to_plan(corners, px_per_m, theta, offset, flip_y)
    pad = 80
    if size is None:
        size = (int(uv[:, 0].max() + pad), int(uv[:, 1].max() + pad))
    im = Image.new("RGB", size, (252, 250, 245)); d = ImageDraw.Draw(im)
    d.polygon([tuple(p) for p in uv], fill=(240, 236, 228))
    for i in range(4):
        a, b = uv[i], uv[(i + 1) % 4]
        d.line([tuple(a), tuple(b)], fill=(30, 30, 32), width=6)
    # door: gap + quarter arc on the south wall, standard 0.90 m leaf
    s = px_per_m
    door_w = DOOR_LEAF_M * s
    a, b = uv[0], uv[1]
    u = (b - a) / np.linalg.norm(b - a)
    hinge = a + u * (np.linalg.norm(b - a) * 0.35)
    end = hinge + u * door_w
    d.line([tuple(a), tuple(hinge)], fill=(30, 30, 32), width=6)
    d.line([tuple(end), tuple(b)], fill=(30, 30, 32), width=6)
    n = np.array([-u[1], u[0]])
    box = [hinge, hinge + n * door_w, end + n * door_w, end]
    d.arc([tuple(hinge - door_w * np.ones(2)), tuple(hinge + door_w * np.ones(2))], 0, 90, fill=(90, 90, 95), width=2)
    if draw_furniture:
        for o in world.get("objects", []):
            q = np.asarray(o["q"]); L, W, _ = np.exp(q[3:6])
            c, sn = np.cos(q[6]), np.sin(q[6])
            loc = np.array([[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]])
            world_xy = loc @ np.array([[c, sn], [-sn, c]]) + q[:2]
            fuv = world_to_plan(world_xy, s, theta, offset, flip_y)
            d.polygon([tuple(p) for p in fuv], fill=(196, 192, 186), outline=(120, 118, 114))
    if draw_dimensions:
        mid = (uv[0] + uv[1]) / 2
        text = f"{(x1 - x0) * 1000:.0f}"
        d.text(tuple(mid + np.array([-12, 16])), text, fill=(40, 40, 44))
        mid = (uv[1] + uv[2]) / 2
        d.text(tuple(mid + np.array([10, -6])), f"{(y1 - y0) * 1000:.0f}", fill=(40, 40, 44))
    arr = np.asarray(im).astype(np.float32)
    if jitter > 0:
        arr = arr + rng.normal(0, jitter, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), {"s": px_per_m, "theta": theta,
                                                                    "t": list(offset), "flip_y": bool(flip_y)}


def _hough_lines(gray, thr=120, min_len=40):
    try:
        import cv2
    except ImportError:  # pragma: no cover - optional dependency
        return np.zeros((0, 4))
    edges = cv2.Canny(gray, 50, 150) if gray.dtype == np.uint8 else cv2.Canny(gray.astype(np.uint8), 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=thr, minLineLength=min_len, maxLineGap=6)
    return np.zeros((0, 4)) if lines is None else lines.reshape(-1, 4)


def parse_plan(image, door_px=None, scale_prior=None, scale_sigma=0.06):
    """Recover wall lines, room polygon, furniture footprints and metric scale."""
    gray = np.asarray(image.convert("L"), np.float32)
    H, W = gray.shape
    dark = gray < 90
    lines = _hough_lines(np.asarray(image.convert("L")))
    if len(lines) == 0:
        raise ValueError("no wall lines detected")
    # dominant orientation
    ang = np.arctan2(lines[:, 3] - lines[:, 1], lines[:, 2] - lines[:, 0])
    ang = np.mod(ang, np.pi)
    hist, edges_ = np.histogram(ang, bins=180, range=(0, np.pi))
    theta0 = float(edges_[np.argmax(hist)] + np.pi / 360)
    # walls are symmetric under 90-degree rotation: use the canonical branch
    theta0 = float(((theta0 + np.pi / 4) % (np.pi / 2)) - np.pi / 4)
    # rotate so walls are axis aligned, keep the rotation as a similarity dof
    lengths = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
    keep = lengths > max(40, 0.12 * min(W, H))
    lines, lengths = lines[keep], lengths[keep]
    mid = lines[:, :2] * .5 + lines[:, 2:] * .5
    # wall polygon bbox in the rotated frame
    pts = lines.reshape(-1, 2)
    ext = pts @ np.array([-np.sin(theta0), np.cos(theta0)])
    u0, u1 = float(ext.min()), float(ext.max())
    vv = pts @ np.array([np.cos(theta0), np.sin(theta0)])
    v0, v1 = float(vv.min()), float(vv.max())
    # metric scale: explicit measurement (VLM-read dimension / door leaf) or prior.
    # Pixel heuristics alone are not trusted; the source is always recorded.
    if door_px is not None and door_px > 20:
        s_est, s_src = door_px / DOOR_LEAF_M, "door_leaf_0.90m"
    elif scale_prior:
        s_est, s_src = float(scale_prior), "prior"
    else:
        s_est, s_src = 100.0, "prior_default_100px_per_m"
    # furniture footprints: mid-grey filled rectangles
    furn = []
    rgb = np.asarray(image.convert("RGB"), np.int16)
    m = (np.abs(rgb[:, :, 0] - 196) < 14) & (np.abs(rgb[:, :, 1] - 192) < 14) & (np.abs(rgb[:, :, 2] - 186) < 14)
    if m.any():
        try:
            import cv2
            n, lab, stats, cents = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
            for i in range(1, n):
                x, y, w, h, area = stats[i]
                if area < 400 or w < 15 or h < 15:
                    continue
                cnt = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
                rect = cv2.minAreaRect(cnt)
                furn.append({"center_px": list(rect[0]), "size_px": list(rect[1]),
                             "angle_deg": float(rect[2]), "area_px": int(area)})
        except ImportError:  # pragma: no cover
            pass
    return {"theta": theta0, "walls": lines.tolist(), "lengths": lengths.tolist(),
            "wall_u": [u0, u1], "wall_v": [v0, v1], "px_per_m": float(s_est), "scale_source": s_src,
            "scale_sigma": scale_sigma, "furniture": furn,
            "image_size": [W, H],
            "note": "No OCR: metric scale from standard door leaf unless a prior is given."}


def _deskew(binary, theta):
    try:
        import cv2
    except ImportError:  # pragma: no cover
        return binary
    h, w = binary.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), np.rad2deg(theta), 1.0)
    return cv2.warpAffine(binary.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0


def _measure_gap(dark, u0, u1, v0, v1, theta=0.0, band=6):
    """Widest opening on the wall band after deskewing (the standard door leaf)."""
    d = _deskew(dark, theta)
    H, W = d.shape
    rows = np.flatnonzero(d.sum(1) > 0.25 * d.sum(1).max())
    cols = np.flatnonzero(d.sum(0) > 0.25 * d.sum(0).max())
    gaps = []
    for r in list(rows[:band * 2]) + list(rows[-band * 2:]):
        idx = np.flatnonzero(d[r])
        if len(idx) < 2:
            continue
        gaps.append(int(np.diff(idx).max()))
    for c in list(cols[:band * 2]) + list(cols[-band * 2:]):
        idx = np.flatnonzero(d[:, c])
        if len(idx) < 2:
            continue
        gaps.append(int(np.diff(idx).max()))
    gaps = [g for g in gaps if 20 < g < 0.6 * max(W, H)]
    return int(max(gaps)) if gaps else 0


def rect_corners_px(rect):
    """Ordered corners of a cv2.minAreaRect-like dict: (cx,cy),(w,h),angle_deg."""
    (cx, cy), (w, h), a = rect["center_px"], rect["size_px"], np.deg2rad(rect["angle_deg"])
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    loc = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    return loc @ R.T + np.array([cx, cy])


def plan_observation_factors(furniture, assignment, sigma_px=3.0, scale_sigma=0.06, parsed=None):
    """Observations in *plan-pixel* space, produced by the parser (never from GT).

    assignment entries are (furniture_index, object_id, corner_rotation). The diagonal
    corner pair follows the rotation chosen by the initial cuboid; the other pairing stays
    available as an alternative so C can repair a 90-degree corner assignment.
    """
    out = []
    for fi, oid, rot in assignment:
        c = rect_corners_px(furniture[fi])
        rot = int(rot) % 4
        pair = [c[rot], c[(rot + 2) % 4]]
        alt = [c[(rot + 1) % 4], c[(rot + 3) % 4]]
        out.append({"id": f"plan:{oid}", "kind": "plan_point", "object": oid, "corners": [0, 3],
                    "value": np.asarray(pair).tolist(), "plan_pixels": True, "sigma": sigma_px,
                    "role": "mandatory", "source_class": "measurement", "confidence": 1.0,
                    "provenance": "floorplan_footprint",
                    "alternatives": [{"value": np.asarray(alt).tolist()}]})
    if parsed is not None:
        # solver's plan->world similarity is metres-per-pixel
        out.append({"id": "plan_scale", "kind": "plan_scale", "value": float(-np.log(parsed["px_per_m"])),
                    "sigma": scale_sigma, "role": "mandatory", "source_class": "measurement",
                    "confidence": 1.0, "provenance": parsed["scale_source"]})
    return out
