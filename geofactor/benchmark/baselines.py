"""Baselines under the same input budget.

All baselines read only what the proposed method reads (masks, depth, plan or priors);
the category-prior baseline is fit on the *train* split median only.
"""
import json
from collections import defaultdict
import numpy as np


def category_prior_from_train(scene_paths):
    """Median size per category from train GT. Learned statistic, not a leak."""
    per = defaultdict(list)
    for p in scene_paths:
        raw = json.loads(open(p, encoding="utf8").read())
        for g in raw.get("gt", []):
            per[g.get("category", "unknown")].append(g["size_m"])
    return {k: np.median(np.asarray(v, float), 0).tolist() for k, v in per.items()}


def category_prior_predict(raw, priors, fallback=(0.8, 0.6, 0.8)):
    out = []
    for o in raw["objects"]:
        s = priors.get(o.get("category"), list(fallback))
        out.append({"id": o["id"], "category": o.get("category"), "size_m": list(s),
                    "center_m": np.asarray(o["q"][:3]).tolist(), "yaw_rad": float(o["q"][6])})
    return out


def depth_box_predict(raw):
    """Initial depth-box without any optimisation (ablation of the whole solver)."""
    return [{"id": o["id"], "category": o.get("category"),
             "size_m": np.exp(np.asarray(o["q"][3:6])).tolist(),
             "center_m": np.asarray(o["q"][:3]).tolist(), "yaw_rad": float(o["q"][6])}
            for o in raw["objects"]]


def plan_only_predict(raw):
    """Use only the floorplan footprint: sizes from plan, height from the depth box."""
    out = []
    plan_pts = {f["object"]: f for f in raw["factors"] if f["kind"] == "plan_point"}
    s_m_per_px = np.exp(raw.get("plan_transform", [-np.log(100)])[0])
    for o in raw["objects"]:
        q = np.asarray(o["q"], float).copy()
        f = plan_pts.get(o["id"])
        if f is not None and f.get("value"):
            v = np.asarray(f["value"], float).reshape(-1, 2)
            d_px = float(np.linalg.norm(v[0] - v[1]))
            side = d_px * s_m_per_px                      # diagonal length in metres
            # keep the initial aspect ratio, rescale so that the diagonal matches the plan
            L, W = np.exp(q[3]), np.exp(q[4])
            scale = side / max(np.hypot(L, W), 1e-6)
            q[3] = np.log(max(L * scale, 0.05)); q[4] = np.log(max(W * scale, 0.05))
        out.append({"id": o["id"], "category": o.get("category"),
                    "size_m": np.exp(q[3:6]).tolist(), "center_m": q[:3].tolist(), "yaw_rad": float(q[6])})
    return out
