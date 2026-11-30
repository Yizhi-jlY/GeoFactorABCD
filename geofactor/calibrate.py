"""Conformal intervals and calibration for the B line.

Split-conformal on a validation split gives finite-sample coverage under exchangeability;
we report empirical coverage on test and abstain when the interval is unbounded (null
space directions), never inventing a finite interval for an unidentifiable axis.
"""
import numpy as np


def conformal_quantile(residuals, alpha=0.1):
    r = np.sort(np.asarray([x for x in residuals if x is not None], float))
    if len(r) == 0:
        return None
    k = int(np.ceil((len(r) + 1) * (1 - alpha)))
    return float(r[min(k, len(r)) - 1])


def per_axis_scales(rows, alpha=0.1):
    """rows: list of {'abs_rel': [3]} from a calibration split."""
    vals = [[r["abs_rel"][j] for r in rows if r["status"] == "matched"] for j in range(3)]
    return [conformal_quantile(v, alpha) for v in vals]


def interval(pred_size, scale, identifiable=True):
    p = np.asarray(pred_size, float)
    if not identifiable or scale is None:
        return None
    lo = p * (1 - scale); hi = p * (1 + scale)
    return [[float(a), float(b)] for a, b in zip(lo, hi)]


def empirical_coverage(intervals, gt):
    hit, total = 0, 0
    for iv, g in zip(intervals, gt):
        if iv is None:
            continue
        for (lo, hi), v in zip(iv, g):
            hit += int(lo <= v <= hi); total += 1
    return hit / total if total else None


def abstention_rate(identifiable):
    a = np.asarray(identifiable, bool)
    return float(1 - a.mean()) if len(a) else None
