"""Benchmark metrics: per-axis size error, bootstrap CIs, coverage-risk, calibration.

Per-axis reporting is deliberate: the paper's claim is about *which axis* is identifiable,
not only an aggregate MAPE. Unmatched GT is counted as uncovered rather than dropped.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def per_object_rows(pred, gt, match_by="gt_id"):
    by_id = {p["id"]: p for p in pred}
    rows = []
    for g in gt:
        key = g.get(match_by, g["id"])
        p = by_id.get(key) or by_id.get(g["id"])
        if p is None:
            rows.append({"id": g["id"], "status": "missing", "abs_rel": [None, None, None]})
            continue
        a = np.asarray(p["size_m"], float); b = np.asarray(g["size_m"], float)
        rel = np.abs(a - b) / b
        rows.append({"id": g["id"], "status": "matched", "abs_rel": rel.tolist(),
                     "abs_cm": (100 * np.abs(a - b)).tolist(), "pred": a.tolist(), "gt": b.tolist(),
                     "category": g.get("category")})
    return rows


def axis_errors(rows):
    arr = [r["abs_rel"] for r in rows if r["status"] == "matched"]
    if not arr:
        return {}
    a = np.asarray(arr, float)
    return {"mape_all": float(a.mean()), "mape_length": float(a[:, 0].mean()),
            "mape_width": float(a[:, 1].mean()), "mape_height": float(a[:, 2].mean()),
            "median_all": float(np.median(a)), "within10": float((a <= 0.10).mean()),
            "within20": float((a <= 0.20).mean()), "n_objects": len(a)}


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    v = np.asarray([x for x in values if x is not None], float)
    if len(v) < 3:
        return {"mean": float(v.mean()) if len(v) else None, "lo": None, "hi": None, "n": len(v)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (n_boot, len(v)))
    means = v[idx].mean(1)
    return {"mean": float(v.mean()), "lo": float(np.quantile(means, alpha / 2)),
            "hi": float(np.quantile(means, 1 - alpha / 2)), "n": len(v)}


def coverage_risk(conf, correct, bins=10):
    """Risk-coverage curve: accept the most confident fraction, measure error."""
    conf = np.asarray(conf, float); correct = np.asarray(correct, bool)
    if len(conf) == 0:
        return {}
    order = np.argsort(-conf)
    curve = []
    for k in range(1, len(conf) + 1):
        sel = order[:k]
        curve.append({"coverage": k / len(conf), "error": float(1 - correct[sel].mean()),
                      "threshold": float(conf[order[k - 1]])})
    aurc = float(np.trapezoid([c["error"] for c in curve], [c["coverage"] for c in curve])) \
        if hasattr(np, "trapezoid") else float(np.trapz([c["error"] for c in curve],
                                                       [c["coverage"] for c in curve]))
    return {"curve": curve, "aurc": aurc}


def expected_calibration_error(p, y, bins=10):
    p = np.asarray(p, float); y = np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def match_instances(pred, gt, iou_fn, threshold=0.25):
    """Hungarian matching by a caller-provided pairwise score (higher = better)."""
    if not pred or not gt:
        return []
    S = np.array([[iou_fn(p, g) for g in gt] for p in pred])
    r, c = linear_sum_assignment(-S)
    return [(int(i), int(j), float(S[i, j])) for i, j in zip(r, c) if S[i, j] >= threshold]
