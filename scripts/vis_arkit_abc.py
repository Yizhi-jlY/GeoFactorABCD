"""Visualize GT box + predicted cuboids on real RGB frames for the ABC comparison.

For each view, project the ADT GT box (obbAligned) and each method's predicted
cuboid onto the RGB image, drawing coloured 3D boxes. Read-only w.r.t. source
images. Output: one PNG per (view, method) plus a combined contact sheet.

Usage:
  python scripts/vis_arkit_abc.py --scene results/.../abc_chair/scene.json \
      --run results/.../abc_chair/run/report.json --out results/.../abc_chair/vis
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float) - 0.5
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]


def cuboid_from_gt(g):
    """GT box is stored as world corners implicitly via size/centre; use axis-aligned."""
    c = np.asarray(g["center_m"], float)
    s = np.asarray(g["size_m"], float)
    return CORNERS * s + c


def cuboid_from_pred(p):
    c = np.asarray(p["center_m"], float)
    s = np.asarray(p["size_m"], float)
    yaw = float(p.get("yaw_rad", 0.0))
    cs, sn = np.cos(yaw), np.sin(yaw)
    R = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]])
    return CORNERS * s @ R.T + c


def project(points, pose, K):
    R = Rotation.from_rotvec(pose[3:6]).as_matrix()
    p = (np.asarray(points) - pose[:3]) @ R.T
    z = p[:, 2]
    uv = p[:, :2] / np.maximum(z[:, None], 1e-6) * np.asarray(K[:2]) + np.asarray(K[2:])
    return uv, z


def draw_box(draw, pts, color, width=2):
    for a, b in EDGES:
        draw.line([tuple(pts[a]), tuple(pts[b])], fill=color, width=width)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    scene = json.loads(Path(args.scene).read_text(encoding="utf8"))
    report = json.loads(Path(args.run).read_text(encoding="utf8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    methods = ["depth_box", "category_prior", "A", "B", "C"]
    predictions = {m: {p["id"]: p for p in report["results"][m]["predictions"]}
                   for m in methods if "predictions" in report["results"][m]}

    sheets = []
    for v in scene["views"]:
        img = Image.open(v["image"]).convert("RGB")
        draw = ImageDraw.Draw(img)
        # GT boxes (green)
        gt_by_id = {g["id"]: g for g in scene["gt"]}
        for oid, g in gt_by_id.items():
            uv, z = project(cuboid_from_gt(g), v["pose"], v["K"])
            if np.any(z <= 0):
                continue
            draw_box(draw, uv, (0, 200, 0), 2)
        # predicted boxes for A (red) and category_prior (blue)
        for m, color in (("A", (220, 40, 40)), ("category_prior", (40, 80, 220))):
            if m not in predictions:
                continue
            for oid, p in predictions[m].items():
                uv, z = project(cuboid_from_pred(p), v["pose"], v["K"])
                if np.any(z <= 0):
                    continue
                draw_box(draw, uv, color, 1)
        img.save(out / f"{v['id']}.png")
        sheets.append(img)

    if sheets:
        w = max(i.width for i in sheets)
        h = sum(i.height for i in sheets)
        contact = Image.new("RGB", (w, h), (255, 255, 255))
        y = 0
        for im in sheets:
            contact.paste(im, (0, y))
            y += im.height
        contact.save(out / "contact_sheet.png")
    print(json.dumps({"out": str(out), "views": len(sheets),
                      "legend": "green=GT obbAligned, red=A prediction, blue=category_prior"},
                     indent=2))


if __name__ == "__main__":
    main()
