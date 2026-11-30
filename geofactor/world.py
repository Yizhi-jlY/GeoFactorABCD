"""Procedural metric rooms with GT. Used for controlled experiments only.

Objects are metric cuboids with category priors that a *baseline* may exploit; the
proposed method must not read `gt`. Sizes are sampled around real furniture statistics
so that category-prior baselines are meaningful (that is their whole point).
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import look_at

# category: (length, width, height) metres, typical residential furniture
CATEGORIES = {
    "bed": (1.95, 1.50, 0.55),
    "wardrobe": (1.20, 0.60, 2.05),
    "cabinet": (0.90, 0.45, 0.85),
    "refrigerator": (0.70, 0.68, 1.80),
    "sofa": (1.90, 0.85, 0.80),
    "desk": (1.20, 0.60, 0.75),
    "table": (1.00, 0.90, 0.75),
    "nightstand": (0.45, 0.40, 0.55),
}
COLORS = {"bed": (196, 190, 182), "wardrobe": (150, 122, 96), "cabinet": (176, 156, 128),
          "refrigerator": (198, 202, 206), "sofa": (96, 118, 140), "desk": (168, 142, 112),
          "table": (140, 116, 92), "nightstand": (158, 138, 116)}


def _place(rng, room, placed, size, tries=200):
    x0, x1 = room[0]; y0, y1 = room[1]
    for _ in range(tries):
        yaw = float(rng.choice([0.0, np.pi / 2, np.pi, -np.pi / 2]) + rng.normal(0, 0.06))
        L, Wd, _ = size
        c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
        ex = (L * c + Wd * s) / 2 + 0.12; ey = (L * s + Wd * c) / 2 + 0.12
        cx = rng.uniform(x0 + ex, x1 - ex); cy = rng.uniform(y0 + ey, y1 - ey)
        if all(abs(cx - p[0]) > (ex + p[2] + 0.25) or abs(cy - p[1]) > (ey + p[3] + 0.25) for p in placed):
            return cx, cy, yaw
    return None


def _coverage(world, view, size=(320, 240)):
    """Fraction of each object's projected silhouette that is actually visible."""
    from . import render as _r
    from .silhouette import project_silhouette
    from PIL import Image
    import numpy as _np
    res = _r.render(world, view, size=size, anti_alias=False)
    out = {}
    for oi, o in enumerate(world["objects"]):
        poly = project_silhouette(_np.asarray(o["q"]), _r.scaled_view(view, size))
        if poly is None:
            out[o["id"]] = 0.0; continue
        try:
            import cv2
            canvas = _np.zeros((size[1], size[0]), _np.uint8)
            cv2.fillPoly(canvas, [_np.round(poly).astype(_np.int32)], 1)
            area = canvas.sum()
            vis = ((res["instance"] == oi) & (canvas > 0)).sum()
            inside = ((poly[:, 0] >= 2) & (poly[:, 0] <= size[0] - 3) &
                      (poly[:, 1] >= 2) & (poly[:, 1] <= size[1] - 3)).mean()
            out[o["id"]] = float(vis / area) * float(inside) if area else 0.0
        except ImportError:
            out[o["id"]] = 0.0
    return out


def generate(seed=0, n_objects=2, room_wh=(4.6, 5.4), height=2.70, n_views=4,
             categories=None, K=(480.0, 480.0, 319.5, 239.5), size=(640, 480),
             noise_level=0.0, occlusion=True, min_full_views=2, min_coverage=0.92,
             max_attempts=6):
    rng = np.random.default_rng(seed)
    room = (-room_wh[0] / 2, room_wh[0] / 2), (-room_wh[1] / 2, room_wh[1] / 2)
    cats = categories or list(rng.choice(["bed", "wardrobe", "cabinet", "refrigerator", "sofa", "desk"], n_objects, replace=False))
    placed, objects = [], []
    for i, name in enumerate(cats):
        # real furniture varies far more than +-8%; a narrow band would make the
        # category-median baseline trivially strong and the experiment meaningless
        base = np.array(CATEGORIES[name], float) * np.clip(rng.lognormal(0, 0.13, 3), 0.78, 1.30)
        slot = _place(rng, room, placed, base)
        if slot is None:
            continue
        cx, cy, yaw = slot
        q = np.r_[[cx, cy, base[2] / 2], np.log(base), yaw]
        placed.append((cx, cy, base[0] / 2, base[1] / 2))
        objects.append({"id": f"o{len(objects)}", "category": name, "q": q.tolist(),
                        "color": list(COLORS[name]), "size_m": base.tolist()})
    # cameras: eye height, wide FOV, look at a point slightly below centre, mild roll
    centres = []
    guard = 0
    while len(centres) < n_views and guard < 4000:
        guard += 1
        c = np.array([rng.uniform(room[0][0] + .45, room[0][1] - .45),
                      rng.uniform(room[1][0] + .45, room[1][1] - .45),
                      rng.uniform(1.35, 1.70)])
        clear = True
        for o in objects:
            q = np.asarray(o["q"]); L, Wd, _ = np.exp(q[3:6])
            hx = (L * abs(np.cos(q[6])) + Wd * abs(np.sin(q[6]))) / 2
            hy = (L * abs(np.sin(q[6])) + Wd * abs(np.cos(q[6]))) / 2
            dx = max(abs(c[0] - q[0]) - hx, 0.0); dy = max(abs(c[1] - q[1]) - hy, 0.0)
            if np.hypot(dx, dy) < 0.85:      # keep the camera outside furniture with clearance
                clear = False; break
        if clear and all(np.linalg.norm(c - o) > 0.55 for o in centres):
            centres.append(c)
    while len(centres) < n_views:      # last resort: keep the pipeline well-defined
        centres.append(np.array([rng.uniform(room[0][0] + .3, room[0][1] - .3),
                                 rng.uniform(room[1][0] + .3, room[1][1] - .3),
                                 rng.uniform(1.3, 1.6)]))
    tgt = np.array([0., 0., 0.55]) + rng.normal(0, 0.12, 3)

    def make_views(cs):
        out = []
        for i, c in enumerate(cs):
            pose = look_at(c, tgt)
            pose[3:6] += rng.normal(0, [0.02, 0.02, 0.03])
            out.append({"id": f"v{i}", "pose": pose.tolist(), "K": list(K), "size": list(size)})
        return out

    views = make_views(centres)
    if min_full_views:
        for _ in range(max_attempts):
            cov = {v["id"]: _coverage({"room": {"x": list(room[0]), "y": list(room[1]), "height": height,
                                                "openings": []}, "objects": objects}, v, size=(320, 240))
                   for v in views}
            ok = all(sum(cov[v["id"]][o["id"]] >= min_coverage for v in views) >= min_full_views
                     for o in objects)
            if ok:
                break
            # resample cameras that do not help, keeping the ones that do
            new_c = []
            for c in centres:
                cc = c
                for _try in range(30):
                    cand = np.array([rng.uniform(room[0][0] + .45, room[0][1] - .45),
                                     rng.uniform(room[1][0] + .45, room[1][1] - .45),
                                     rng.uniform(1.30, 1.65)])
                    if all(np.linalg.norm(cand - q) > 0.9 for q in new_c):
                        cc = cand; break
                new_c.append(cc)
            centres = new_c
            views = make_views(centres)
    return {"id": f"room-{seed}", "seed": int(seed), "room": {"x": list(room[0]), "y": list(room[1]),
            "height": height, "openings": [], "wall_color": [225, 220, 208],
            "floor_color": [148, 136, 120]},
            "objects": objects, "views": views,
            "meta": {"categories": cats, "noise_level": noise_level, "occlusion": occlusion}}
