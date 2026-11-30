"""Cross-view instance association and plan-to-scene correspondence.

Association is deliberately *not* assumed correct: views are matched by 3-D proximity of
mask-derived cuboid hypotheses with a category gate, and duplicate/merged masks produce
tracks that can be wrong. C gets these wrong associations as its repair target.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from .plan import world_to_plan, plan_to_world


def _centre(o):
    return o["q0"][:3] if o.get("q0") is not None else (o["points"].mean(0) if len(o["points"]) else None)


def match_views(obs_by_view, max_dist=1.6, category_gate=True):
    """Greedy/Hungarian multi-view tracking over per-view observations."""
    view_ids = list(obs_by_view.keys())
    tracks = []          # each: {label, members:{view:instance_idx}, centres:[]}
    if not view_ids:
        return tracks
    base = obs_by_view[view_ids[0]]
    for i, o in enumerate(base):
        c = _centre(o)
        tracks.append({"label": o["label"], "members": {view_ids[0]: i},
                       "centres": [c], "q0s": [o["q0"]] if o.get("q0") is not None else []})
    for vid in view_ids[1:]:
        obs = obs_by_view[vid]
        if not obs:
            continue
        cost = np.full((len(tracks), len(obs)), 1e6)
        for ti, t in enumerate(tracks):
            ref = np.mean([c for c in t["centres"] if c is not None], axis=0) if t["centres"] else None
            if ref is None:
                continue
            for oi, o in enumerate(obs):
                c = _centre(o)
                if c is None:
                    continue
                d = float(np.linalg.norm(c - ref))
                if category_gate and o["label"] != t["label"]:
                    d += 0.55
                if d < max_dist:
                    cost[ti, oi] = d
        rows, cols = linear_sum_assignment(cost)
        used_obs = set()
        for ti, oi in zip(rows, cols):
            if cost[ti, oi] >= 1e5:
                continue
            tracks[ti]["members"][vid] = int(oi)
            tracks[ti]["centres"].append(_centre(obs[oi]))
            if obs[oi].get("q0") is not None:
                tracks[ti]["q0s"].append(obs[oi]["q0"])
            used_obs.add(int(oi))
        for oi, o in enumerate(obs):
            if oi in used_obs:
                continue
            c = _centre(o)
            tracks.append({"label": o["label"], "members": {vid: oi}, "centres": [c],
                           "q0s": [o["q0"]] if o.get("q0") is not None else []})
    for t in tracks:
        t["q0"] = np.median(np.stack(t["q0s"]), 0) if t["q0s"] else None
        t["n_views"] = len(t["members"])
    return tracks


def inject_swap(tracks, rng, n_swaps=1):
    """Create a genuine association error: two tracks exchange membership in one view."""
    if len(tracks) < 2:
        return []
    swaps = []
    for _ in range(n_swaps):
        a, b = (int(v) for v in rng.choice(len(tracks), 2, replace=False))
        shared = [v for v in tracks[a]["members"] if v in tracks[b]["members"]]
        if shared:
            v = shared[0]
            tracks[a]["members"][v], tracks[b]["members"][v] = tracks[b]["members"][v], tracks[a]["members"][v]
            swaps.append({"view": str(v), "a": int(a), "b": int(b)})
    return swaps


def estimate_plan_similarity(track_centres, furn_centres, px_per_m=100.0, n_pairs=40, seed=0):
    """RANSAC similarity world->plan from unmatched point sets (no GT correspondence)."""
    rng = np.random.default_rng(seed)
    P = np.asarray([c[:2] for c in track_centres if c is not None], float)
    F = np.asarray(furn_centres, float)
    if len(P) < 2 or len(F) < 2:
        return {"s": px_per_m, "theta": 0.0, "t": np.array([0.0, 0.0]), "inliers": 0,
                "note": "fallback: prior scale, identity placement"}
    best = None
    for _ in range(n_pairs * 4):
        pi = rng.choice(len(P), 2, replace=False)
        fi = rng.choice(len(F), 2, replace=False)
        if len(P) < 2 or len(F) < 2:
            break
        # similarity from 2 correspondences (no reflection)
        dp, df = P[pi[1]] - P[pi[0]], F[fi[1]] - F[fi[0]]
        if np.linalg.norm(dp) < 1e-6:
            continue
        s = np.linalg.norm(df) / np.linalg.norm(dp)
        if not (30 < s < 400):
            continue
        th = np.arctan2(df[1], df[0]) - np.arctan2(dp[1], dp[0])
        t = F[fi[0]] - s * (P[pi[0]] @ np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]))
        pred = world_to_plan(P, s, th, t)
        d = np.linalg.norm(pred[:, None, :] - F[None, :, :], axis=2)
        inl = int((d.min(1) < 12).sum())
        err = float(d.min(1)[d.min(1) < 12].sum()) if inl else 1e9
        if best is None or (inl, -err) > (best[0], -best[1]):
            best = (inl, err, s, th, t)
    if best is None:
        return {"s": px_per_m, "theta": 0.0, "t": np.array([0.0, 0.0]), "inliers": 0}
    return {"s": float(best[2]), "theta": float(best[3]), "t": np.asarray(best[4]), "inliers": int(best[0])}


def assign_plan(track_q0, furniture, sim, max_res_px=16.0):
    """Assign parsed furniture rectangles to tracks and pick the corner correspondence.

    The rectangle's four cyclic corner orders are tried against the projected footprint
    of the *initial* cuboid (never GT), keeping the best consistent pairing.
    """
    from .geometry import cuboid
    from .plan import rect_corners_px
    if not furniture or not track_q0:
        return []
    P = np.asarray([q[:2] for q in track_q0], float)
    pred = world_to_plan(P, sim["s"], sim["theta"], sim["t"])
    F = np.asarray([f["center_px"] for f in furniture], float)
    d = np.linalg.norm(pred[:, None, :] - F[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(d)
    out = []
    for r, c in zip(rows, cols):
        if d[r, c] > max_res_px:
            continue
        q = track_q0[r]
        foot = cuboid(np.asarray(q, float))[[0, 3], :2]
        want = world_to_plan(foot, sim["s"], sim["theta"], sim["t"])
        rect = rect_corners_px(furniture[c])
        best, best_err = None, 1e18
        for rot in range(4):
            cand = np.stack([rect[rot], rect[(rot + 2) % 4]])
            e = float(np.linalg.norm(cand - want).sum())
            if e < best_err:
                best, best_err = rot, e
        out.append((int(c), int(r), int(best)))
    return out
