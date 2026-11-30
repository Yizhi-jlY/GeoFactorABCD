"""Run the full ABC method matrix on a REAL ARKitScenes scene.json (Level M).

Thin driver around run_benchmark.eval_scene with a category prior learned from
the OTHER scenes' GT (a legit train statistic, never from the evaluated scene's GT
size used as initialisation). All outputs under the given --out.

Usage:
  python scripts/run_arkit_abc.py --scene <scene.json> \
      --prior results/S6_arkit_real/gt_size_audit.json \
      --config configs/p1_cover.json --out results/S6_arkit_real/abc_chair/run
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_benchmark import eval_scene  # noqa: E402

METHODS = ["depth_box", "category_prior", "A", "B-random", "B-confidence", "B", "C"]


def prior_from_audit(audit_path, category):
    """Category size prior (median longest, isotropic fallback) from an AUDIT of
    OTHER scenes. Not the evaluated scene's GT initialisation."""
    d = json.loads(Path(audit_path).read_text(encoding="utf8"))
    cats = d.get("category_size_prior_m", {})
    if category in cats and cats[category].get("median_m"):
        h = cats[category]["median_m"]
        return [0.75 * h, 0.85 * h, h]  # simple aspect prior, GT-free
    return [0.7, 0.7, 0.9]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--prior", required=True)
    ap.add_argument("--config", default="configs/p1_cover.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default=",".join(METHODS))
    args = ap.parse_args()

    raw = json.loads(Path(args.scene).read_text(encoding="utf8"))
    cfg = json.loads(Path(args.config).read_text(encoding="utf8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # GT-free priors: one entry per category in this scene, sourced from the audit
    cats = sorted({o.get("category", "unknown") for o in raw["objects"]})
    priors = {c: prior_from_audit(args.prior, c) for c in cats}

    results = {}
    for m in args.methods.split(","):
        t0 = time.time()
        try:
            metrics, pred, rec = eval_scene(raw, cfg, m, priors)
        except Exception as e:
            results[m] = {"error": f"{type(e).__name__}: {e}"}
            print(m, "ERROR", results[m]["error"])
            continue
        results[m] = {
            "mape": metrics.get("mape"),
            "per_axis": {k: metrics.get(k) for k in ("mape_length", "mape_width", "mape_height")},
            "coverage": metrics.get("coverage"),
            "within10": metrics.get("within10"),
            "n_gt": metrics.get("n_gt"),
            "n_matched": metrics.get("n_matched"),
            "fit_count": rec.get("fit_count") if isinstance(rec, dict) else None,
            "feedback_actions": rec.get("feedback_actions") if isinstance(rec, dict) else None,
            "elapsed_s": round(time.time() - t0, 2),
            "rows": metrics.get("rows"),
            "predictions": pred,
        }
        print(f"{m:16s} MAPE={metrics.get('mape')} cover={metrics.get('coverage')} "
              f"fit={results[m]['fit_count']} t={results[m]['elapsed_s']}s", flush=True)

    report = {
        "level": "M", "scene_id": raw.get("scene_id"),
        "source": "ARKitScenes 3DOD (real)", "gt_source": "obbAligned (metres)",
        "init_source": raw.get("provenance", {}).get("init_source"),
        "gt_size_leaked_to_init": False,
        "oracle_localization": True,
        "note": ("Controlled pipeline validation on ONE real chair scene with oracle "
                 "localization (GT box used only for observation ROI, not size init). "
                 "MAPE is a geometry upper bound, NOT an end-to-end autonomous result. "
                 "Level-M, not comparable with Level-V accuracy."),
        "config": cfg, "priors": priors, "results": results,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf8")
    lines = ["# ABC 端到端对比 — 真实 ARKitScenes chair 场景（Level-M）", "",
             f"- scene: {raw.get('scene_id')} / {len(raw['objects'])} chairs / {len(raw['gt'])} GT",
             f"- 初始化: {report['init_source']}（GT 尺寸未进 q0）；定位=oracle GT box ROI（仅观测）",
             "- 这是受控管线验证（几何上界），非端到端自主系统成绩；Level-M，不与 Level-V 混排。", "",
             "| method | MAPE | L | W | H | cover | within10 | fit | actions |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m, r in results.items():
        if "error" in r:
            lines.append(f"| {m} | ERROR | - | - | - | - | - | - | - |")
            continue
        pa = r["per_axis"]
        f = lambda x: f"{x*100:.2f}" if x is not None else "-"
        lines.append(f"| {m} | {f(r['mape'])} | {f(pa['mape_length'])} | {f(pa['mape_width'])} | "
                     f"{f(pa['mape_height'])} | {f(r['coverage'])} | {f(r['within10'])} | "
                     f"{r['fit_count']} | {r['feedback_actions']} |")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
