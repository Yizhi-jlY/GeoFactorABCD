"""Run the P1 method matrix over a built dataset and report per-axis errors + bootstrap CI."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor import problem, run as runner, calibrate  # noqa: E402
from geofactor.benchmark import eval as bencheval, baselines  # noqa: E402

METHODS = ["depth_box", "category_prior", "plan_only", "A", "B-random", "B-confidence", "B", "C", "C-reassoc"]


def eval_scene(raw, cfg, method, priors):
    p = problem.Problem(raw)
    if method == "category_prior":
        pred = baselines.category_prior_predict(raw, priors)
    elif method == "depth_box":
        pred = baselines.depth_box_predict(raw)
    elif method == "plan_only":
        pred = baselines.plan_only_predict(raw)
    else:
        rec = runner.run(p, cfg, method)
        if rec.get("uncertainty"):
            ident = np.asarray(rec["uncertainty"].get("identifiable", []), bool)
        else:
            ident = None
        metrics = dict(rec["metrics"])
        if ident is not None and len(ident) == 3 * len(rec["predictions"]):
            per = []
            for oi, row in enumerate(metrics["rows"]):
                if row.get("status") == "missing":
                    continue
                for ax in range(3):
                    per.append((row["relative"][ax], bool(ident[oi * 3 + ax])))
            ids = [v for v, k in per if k]
            metrics["mape_ident"] = float(np.mean(ids)) if ids else None
            metrics["abstain_rate"] = float(1 - np.mean([k for _, k in per])) if per else None
        pred = [{"id": o["id"], "category": o.get("category"), "size_m": o["size_m"],
                 "center_m": o["center_m"], "yaw_rad": o["yaw_rad"]} for o in rec["predictions"]]
        return metrics, pred, rec
    from geofactor.evaluate import sizes
    return sizes(pred, raw["gt"]), pred, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/p0.json")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    ds = Path(args.dataset)
    manifest = json.loads((ds / "manifest.json").read_text())
    scenes = manifest["splits"][args.split]
    if args.limit:
        scenes = scenes[:args.limit]
    train_scenes = [Path(s["dir"]) / "scene.json" for s in manifest["splits"]["train"]]
    priors = baselines.category_prior_from_train(train_scenes)
    methods = args.methods.split(",")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    results = {}
    for m in methods:
        t0 = time.time(); rows = []; mape = []
        for s in scenes:
            path = Path(s["dir"]) / "scene.json"
            if not path.exists():
                continue
            raw = json.loads(path.read_text(encoding="utf8"))
            try:
                metrics, pred, rec = eval_scene(raw, cfg, m, priors)
            except Exception as e:  # keep going, record the failure honestly
                rows.append({"scene": s["seed"], "error": f"{type(e).__name__}: {e}"})
                continue
            if not metrics:
                continue
            rows.append({"scene": s["seed"], "metrics": metrics, "pred": pred,
                         "identifiable": (rec.get("uncertainty") or {}).get("identifiable"),
                         "feedback_actions": rec.get("feedback_actions"),
                         "reassoc_meta": rec.get("reassoc_meta")})
            if metrics.get("mape") is not None:
                mape.append(metrics["mape"])
        per_axis = {k: [r["metrics"][k] for r in rows if "metrics" in r and r["metrics"].get(k) is not None]
                    for k in ("mape", "mape_length", "mape_width", "mape_height", "within10",
                              "mape_ident", "abstain_rate")}
        summary = {k: bencheval.bootstrap_ci(v, seed=11) for k, v in per_axis.items()}
        acts = [r["feedback_actions"] for r in rows if r.get("feedback_actions") is not None]
        metas = [r["reassoc_meta"] for r in rows if r.get("reassoc_meta")]
        results[m] = {"summary": summary, "n_scenes": len(rows),
                      "failures": sum(1 for r in rows if "error" in r),
                      "mean_feedback_actions": (float(np.mean(acts)) if acts else None),
                      "reassoc_acceptance_rate": (float(np.mean([bool(x["accepted"]) for x in metas]))
                                                  if metas else None),
                      "elapsed_s": round(time.time() - t0, 1), "rows": rows}
        print(m, {k: (round(v["mean"] * 100, 2) if v.get("mean") is not None else None)
                  for k, v in summary.items()})
    (out / "summary.json").write_text(json.dumps(results, indent=2, default=float))
    lines = ["| method | MAPE all | length | width | height | within10 | MAPE ident. | abstain | n |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m, r in results.items():
        s = r["summary"]
        f = lambda k: f"{s[k]['mean'] * 100:.2f}" if s[k].get("mean") is not None else "-"
        lines.append(f"| {m} | {f('mape')} | {f('mape_length')} | {f('mape_width')} | {f('mape_height')} | "
                     f"{f('within10')} | {f('mape_ident')} | {f('abstain_rate')} | {s['mape']['n']} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
