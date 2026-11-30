"""B line: split-conformal calibration on real solver outputs.

Calibration split (val) sets per-axis relative-error quantiles; the held-out
evaluation split (test) reports empirical coverage, abstention and selective
risk. No re-fitting and no tuning on the evaluation split.

This is a *coverage* calibration, not a classification ECE: the B line emits
finite intervals only for locally identifiable axes and abstains otherwise.
Unparsable / unidentifiable axes are never given an invented interval.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor import calibrate  # noqa: E402


def axes_from(summary):
    """Flatten benchmark rows into per-axis records using the SAME indexing as
    scripts/run_benchmark.py (object index oi, axis ax -> identifiable[oi*3+ax])."""
    out = []
    for scene in summary.get("rows", []):
        m = scene.get("metrics")
        if not m:
            continue
        ident = scene.get("identifiable")
        for oi, row in enumerate(m["rows"]):
            if row.get("status") == "missing":
                continue
            for ax in range(3):
                ok = (bool(ident[oi * 3 + ax])
                      if ident is not None and len(ident) > oi * 3 + ax else True)
                out.append({
                    "scene": scene.get("scene"), "object": row["id"], "axis": ax,
                    "abs_rel": float(row["relative"][ax]),
                    "pred": float(row["pred_m"][ax]),
                    "gt": float(row["gt_m"][ax]),
                    "identifiable": ok,
                })
    return out


def calibration_rows(axes):
    """One row per object for calibrate.per_axis_scales (expects abs_rel[3])."""
    by = {}
    for a in axes:
        by.setdefault((a["scene"], a["object"]), {})[a["axis"]] = a["abs_rel"]
    return [{"status": "matched", "abs_rel": [v.get(j, 0.0) for j in range(3)]}
            for v in by.values()]


def report_for(method, calib, evaluation, alpha):
    scales = calibrate.per_axis_scales(calibration_rows(calib), alpha=alpha)
    intervals, gts, rows = [], [], []
    for a in evaluation:
        scale = scales[a["axis"]]
        iv = calibrate.interval([a["pred"]], scale, a["identifiable"])
        pair = iv[0] if iv is not None else None
        if pair is not None:
            intervals.append([pair])
            gts.append([a["gt"]])
        rows.append({"scene": a["scene"], "id": a["object"], "axis": a["axis"],
                     "abs_rel": a["abs_rel"], "identifiable": a["identifiable"],
                     "interval": pair, "covered": (pair[0] <= a["gt"] <= pair[1])
                     if pair is not None else None})
    covered = [r for r in rows if r["interval"] is not None]
    non_abst = [r["abs_rel"] for r in rows if r["identifiable"]]
    abst = [r["abs_rel"] for r in rows if not r["identifiable"]]
    cov = calibrate.empirical_coverage(intervals, gts)
    return {
        "method": method, "alpha": alpha, "target_coverage": 1 - alpha,
        "n_calib_axes": len(calib), "n_eval_axes": len(evaluation),
        "per_axis_scales": scales,
        "n_intervals": len(intervals),
        "empirical_coverage": cov,
        "coverage_gap": (abs(cov - (1 - alpha)) if cov is not None else None),
        "abstention_rate": calibrate.abstention_rate([r["identifiable"] for r in rows]),
        "selective_mape_identifiable": float(np.mean(non_abst)) if non_abst else None,
        "mape_abstained": float(np.mean(abst)) if abst else None,
        "mape_all": float(np.mean([r["abs_rel"] for r in rows])) if rows else None,
        "n_covered": sum(1 for r in covered if r["covered"]),
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", required=True, help="val-split summary.json")
    ap.add_argument("--evaluation", required=True, help="test-split summary.json")
    ap.add_argument("--methods", default="A,B,C")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    calib = json.loads(Path(args.calibration).read_text())
    evaln = json.loads(Path(args.evaluation).read_text())
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    results = {}
    for m in args.methods.split(","):
        if m not in calib or m not in evaln:
            continue
        results[m] = report_for(m, axes_from(calib[m]), axes_from(evaln[m]), args.alpha)
    payload = {
        "protocol": "split-conformal on per-axis absolute relative error",
        "calibration": args.calibration, "evaluation": args.evaluation,
        "alpha": args.alpha, "results": results,
        "caveat": "finite-sample coverage assumes exchangeability; val/test are small "
                  "synthetic splits (6/8 scenes) and must not be extrapolated to real data",
    }
    (out / "calibration.json").write_text(json.dumps(payload, indent=2, default=float))
    lines = ["| method | target cov | emp. cov | gap | abstain | MAPE ident | MAPE abst | scales L/W/H | n intervals |",
             "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for m, r in results.items():
        f = lambda k: f"{r[k]*100:.2f}" if r.get(k) is not None else "-"
        sc = "/".join(f"{s*100:.1f}" if s is not None else "-" for s in r["per_axis_scales"])
        lines.append(f"| {m} | {r['target_coverage']*100:.0f} | {f('empirical_coverage')} | "
                     f"{f('coverage_gap')} | {f('abstention_rate')} | "
                     f"{f('selective_mape_identifiable')} | {f('mape_abstained')} | "
                     f"{sc} | {r['n_intervals']} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps({m: {k: r[k] for k in ("empirical_coverage", "abstention_rate",
                                            "selective_mape_identifiable", "per_axis_scales")}
                      for m, r in results.items()}, indent=2, default=float))


if __name__ == "__main__":
    main()
