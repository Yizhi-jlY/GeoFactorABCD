"""Metric scene renderer: RGB + depth + instance for controlled multi-view experiments.

Z-up world (metres), OpenCV camera convention (world->camera rotation, camera centre).
Rasterisation is a z-buffered triangle splat with perspective-correct depth. Shading is
flat Lambert + procedural texture; it is *not* photoreal and is never used as evidence
for real-image accuracy. The renderer exists so that A/B/C/D share exact GT (depth,
instance, visibility) while the perception stack only receives RGB + masks.
"""
from dataclasses import dataclass, field
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.spatial.transform import Rotation

from .geometry import cuboid, camera_project, CORNERS

FACES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


@dataclass
class View:
    id: str
    pose: list          # [cx,cy,cz, rx,ry,rz] world->camera axis-angle
    K: list             # [fx,fy,cx,cy]
    size: list = field(default_factory=lambda: [640, 480])


def rot(pose):
    return Rotation.from_rotvec(np.asarray(pose[3:6], float)).as_matrix()


def to_camera(points, pose):
    return (np.asarray(points, float) - np.asarray(pose[:3])) @ rot(pose).T


def project(points, view):
    p = to_camera(points, view["pose"])
    z = p[:, 2]
    xy = p[:, :2] / np.maximum(z[:, None], 1e-6)
    return xy * np.asarray(view["K"][:2]) + np.asarray(view["K"][2:]), z


def _quad_tris(corners, color, inst, nrm):
    """Two triangles of an ordered planar quadrilateral (p00, p10, p11, p01)."""
    p00, p10, p11, p01 = [np.asarray(c, float) for c in corners]
    return [(p00, p10, p11, color, inst, nrm), (p00, p11, p01, color, inst, nrm)]


def wall_quads(world):
    """Split each wall rectangle into cells minus door/window openings."""
    room = world["room"]; x0, x1 = room["x"]; y0, y1 = room["y"]; H = room["height"]
    walls = {"south": (y0, (x0, x1), (0, 1, 0)), "north": (y1, (x0, x1), (0, -1, 0)),
             "west": (x0, (y0, y1), (1, 0, 0)), "east": (x1, (y0, y1), (-1, 0, 0))}
    quads = []
    for name, (fixed, (u0, u1), inward) in walls.items():
        holes = [o for o in room.get("openings", []) if o["wall"] == name]
        us = sorted({u0, u1} | {min(max(o["u0"], u0), u1) for o in holes} | {min(max(o["u1"], u0), u1) for o in holes})
        zs = sorted({0.0, H} | {min(max(o.get("z0", 0.0), 0.0), H) for o in holes} | {min(max(o.get("z1", H), 0.0), H) for o in holes})
        for i in range(len(us) - 1):
            for j in range(len(zs) - 1):
                uc, zc = (us[i] + us[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2
                if any(o["u0"] <= uc <= o["u1"] and o.get("z0", 0) <= zc <= o.get("z1", H) for o in holes):
                    continue
                a, b = us[i], us[i + 1]; z0, z1 = zs[j], zs[j + 1]
                if name in ("south", "north"):
                    corners = [(a, fixed, z0), (b, fixed, z0), (b, fixed, z1), (a, fixed, z1)]
                else:
                    corners = [(fixed, a, z0), (fixed, b, z0), (fixed, b, z1), (fixed, a, z1)]
                quads.append((corners, room.get("wall_color", [222, 216, 203]), -2, inward))
    return quads


def _clip_near(poly, near=0.02):
    """Sutherland-Hodgman clip of a camera-space polygon against z >= near."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ina, inb = a[2] >= near, b[2] >= near
        if ina:
            out.append(a)
        if ina != inb:
            t = (near - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return out


def _shade(color, nrm, view):
    v = -rot(view["pose"]) @ np.asarray(nrm, float)
    light = np.array([-0.35, 0.45, 0.82]); light = light / np.linalg.norm(light)
    lam = 0.66 + 0.34 * max(0.0, float(v @ light))
    return np.clip(np.asarray(color) * lam, 0, 255)


def scaled_view(view, size):
    """Copy of a view with K rescaled to a different raster size (same intrinsics, new sensor)."""
    W, H = size
    v = dict(view)
    vw, vh = view.get("size", [W, H])
    if (vw, vh) != (W, H):
        K = list(view["K"])
        sx, sy = W / vw, H / vh
        v["K"] = [K[0] * sx, K[1] * sy, K[2] * sx, K[3] * sy]
    v["size"] = [W, H]
    return v


def render(world, view, size=None, anti_alias=True):
    """Return rgb (H,W,3 uint8), depth (H,W float), instance (H,W int16), and screen data."""
    if size is not None and tuple(size) != tuple(view.get("size", size)):
        view = scaled_view(view, size)
    W, H = size or view.get("size", [640, 480])
    rgb = np.zeros((H, W, 3), np.float64)
    rgb[:] = np.array([28, 29, 32])
    depth = np.full((H, W), np.inf)
    inst = np.full((H, W), -1, np.int32)
    nrmap = np.zeros((H, W, 3))

    tris = []
    x0, x1 = world["room"]["x"]; y0, y1 = world["room"]["y"]; Hh = world["room"]["height"]
    tris += _quad_tris([(x0, y0, 0.), (x1, y0, 0.), (x1, y1, 0.), (x0, y1, 0.)],
                       world["room"].get("floor_color", [150, 138, 121]), -1, (0, 0, 1))
    tris += _quad_tris([(x0, y0, Hh), (x1, y0, Hh), (x1, y1, Hh), (x0, y1, Hh)],
                       world["room"].get("ceil_color", [238, 236, 231]), -3, (0, 0, -1))
    for corners, color, inst_id, nrm in wall_quads(world):
        tris += _quad_tris(corners, color, inst_id, nrm)
    for oi, o in enumerate(world["objects"]):
        X = cuboid(np.asarray(o["q"], float))
        for f in FACES:
            pts = X[list(f)]
            n = np.cross(pts[1] - pts[0], pts[3] - pts[0]); n = n / (np.linalg.norm(n) + 1e-12)
            c = np.mean(pts, axis=0)
            if n @ (np.asarray(view["pose"][:3]) - c) < 0:
                n = -n
            col = o.get("color", [110, 140, 165])
            shade_col = np.clip(np.asarray(col, float) * (0.86 + 0.07 * (f[0] % 3)), 0, 255)
            tris.append((pts[0], pts[1], pts[2], shade_col, oi, n))
            tris.append((pts[0], pts[2], pts[3], shade_col * 0.96, oi, n))

    R = rot(view["pose"]); C = np.asarray(view["pose"][:3], float); K = np.asarray(view["K"], float)
    for tri in tris:
        a, b, c = tri[0], tri[1], tri[2]
        color, oi, nrm = np.asarray(tri[3], float), int(tri[4]), np.asarray(tri[5], float)
        cam = _clip_near([R @ (np.asarray(p, float) - C) for p in (a, b, c)])
        if len(cam) < 3:
            continue
        screen = []
        for p in cam:
            screen.append(np.array([K[0] * p[0] / p[2] + K[2], K[1] * p[1] / p[2] + K[3]]))
        zs = np.array([p[2] for p in cam])
        for k in range(1, len(screen) - 1):
            pts = np.stack([screen[0], screen[k], screen[k + 1]])
            z = np.array([zs[0], zs[k], zs[k + 1]])
            lo = np.maximum(np.floor(pts.min(axis=0)).astype(int), 0)
            hi = np.minimum(np.ceil(pts.max(axis=0)).astype(int), [W - 1, H - 1])
            if np.any(hi < lo):
                continue
            xs = np.arange(lo[0], hi[0] + 1); ys = np.arange(lo[1], hi[1] + 1)
            Xg, Yg = np.meshgrid(xs, ys)
            M = np.stack([pts[1] - pts[0], pts[2] - pts[0]], axis=1)
            det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
            if abs(det) < 1e-12:
                continue
            Minv = np.array([[M[1, 1], -M[0, 1]], [-M[1, 0], M[0, 0]]]) / det
            bary = np.stack([Xg - pts[0, 0], Yg - pts[0, 1]], -1) @ Minv.T
            s, t = bary[..., 0], bary[..., 1]
            u = 1 - s - t
            inside = (s >= -1e-6) & (t >= -1e-6) & (u >= -1e-6)
            if not inside.any():
                continue
            zz = z[0] * u + z[1] * s + z[2] * t
            dep = np.where(zz > 1e-6, zz, np.inf)
            sl = np.s_[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
            win = inside & (dep < depth[sl])
            if not win.any():
                continue
            tex_t = np.where(np.isfinite(dep), Xg * 0.021 + Yg * 0.017 + dep * 0.03, 0.0)
            col = _shade(color, nrm, view)
            colmap = np.clip(col[None, None, :] * (0.985 + 0.035 * np.sin(tex_t))[..., None], 0, 255)
            sub_rgb = rgb[sl]; sub_rgb[win] = colmap[win]
            depth[sl][win] = dep[win]; inst[sl][win] = oi
            nrmap[sl][win] = nrm

    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    if anti_alias:
        img = img.filter(ImageFilter.GaussianBlur(0.55))
    return {"rgb": np.asarray(img), "depth": depth, "instance": inst, "normal": nrmap,
            "size": [W, H], "view": view}


def save_view(result, path):
    Image.fromarray(result["rgb"]).save(path)


def gt_labels(world, result, visibility_tol=0.06):
    """Renderer-derived visibility/points. Eval-only; never fed to inference."""
    view = result["view"]; depth = result["depth"]; inst = result["instance"]
    H, W = depth.shape
    out = {"view_id": view["id"], "size": [W, H], "objects": []}
    for oi, o in enumerate(world["objects"]):
        X = cuboid(np.asarray(o["q"], float)); uv, z = project(X, view)
        obj = {"id": o["id"], "points": [], "edges": []}
        vis = []
        for k, p in enumerate(uv):
            x, y = int(round(p[0])), int(round(p[1]))
            ok = (0 <= x < W and 0 <= y < H and z[k] > 0.02
                  and abs(depth[y, x] - z[k]) <= visibility_tol and inst[y, x] == oi)
            vis.append(ok)
            obj["points"].append({"corner": int(k), "visible": bool(ok),
                                  "xy": p.tolist() if ok else None, "depth": float(z[k])})
        for i, j in [(a, b) for a in range(8) for b in range(a + 1, 8) if (a ^ b) in (1, 2, 4)]:
            obj["edges"].append({"corners": [i, j], "visible": bool(vis[i] and vis[j])})
        out["objects"].append(obj)
    return out


def load_world(path):
    with open(path, encoding="utf8") as f:
        return json.load(f)
