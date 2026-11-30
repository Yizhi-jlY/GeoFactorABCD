"""Run the P1 method matrix over a built dataset and report per-axis errors + bootstrap CI."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor import problem, run as runner, calibrate, checkpoint as ckptmod  # noqa: E402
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
    ap.add_argument("--checkpoint-dir", default="",
                    help="enable checkpoint-level resume (default: off, behaviour unchanged)")
    ap.add_argument("--checkpoint-stop-after", type=int, default=0,
                    help="debug only: exit(2) after N newly checkpointed items, to test recovery")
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
    ckpt = None
    if args.checkpoint_dir:
        spec = {"dataset": str(ds.resolve()), "config": str(Path(args.config).resolve()),
                "config_body": cfg, "methods": methods, "split": args.split,
                "limit": args.limit}
        ckpt = ckptmod.RunCheckpoint(Path(args.checkpoint_dir), spec)
        print(f"checkpoint: dir={ckpt.root} fingerprint={ckpt.fingerprint[:12]} "
              f"resumed={ckpt.done_count()} corrupt_lines={ckpt.corrupt_lines}", flush=True)

    def _record(key, row):
        n = ckpt.record(key, row)
        if args.checkpoint_stop_after and n >= args.checkpoint_stop_after:
            print(f"checkpoint stop-after={n} reached: exiting before summary "
                  f"(simulated interruption)", flush=True)
            raise SystemExit(2)

    results = {}
    for m in methods:
        t0 = time.time(); rows = []; mape = []
        for s in scenes:
            key = ckptmod.item_key(m, args.split, s["seed"]) if ckpt else None
            if ckpt and ckpt.is_done(key):
                row = ckpt.get_row(key)
                rows.append(row)
                if isinstance(row, dict) and "metrics" in row and row["metrics"].get("mape") is not None:
                    mape.append(row["metrics"]["mape"])
                continue
            path = Path(s["dir"]) / "scene.json"
            if not path.exists():
                # deliberately not checkpointed: rechecking a missing file is harmless
                continue
            raw = json.loads(path.read_text(encoding="utf8"))
            try:
                metrics, pred, rec = eval_scene(raw, cfg, m, priors)
            except Exception as e:  # keep going, record the failure honestly
                row = {"scene": s["seed"], "error": f"{type(e).__name__}: {e}"}
                rows.append(row)
                if ckpt:
                    _record(key, row)
                continue
            if not metrics:
                continue
            row = {"scene": s["seed"], "metrics": metrics, "pred": pred,
                   "identifiable": (rec.get("uncertainty") or {}).get("identifiable"),
                   "feedback_actions": rec.get("feedback_actions"),
                   "reassoc_meta": rec.get("reassoc_meta")}
            rows.append(row)
            if ckpt:
                _record(key, row)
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
    if ckpt:
        print(f"checkpoint final: items={ckpt.done_count()} "
              f"appended_this_run={ckpt.n_appended} corrupt_lines={ckpt.corrupt_lines}")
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
