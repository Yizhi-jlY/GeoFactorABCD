"""A line: deterministic multi-start initialisation, selected WITHOUT ground truth.

The joint fit is a non-convex robust least-squares problem. A single depth-box
initialisation can sit in a bad basin. This script evaluates a FIXED set of
deterministic starts (yaw / log-size perturbations, no random search) and picks
the one with the lowest training loss. GT is used only by the final metric.

Selection criterion is training loss, never MAPE. The extra cost (5 fits per
scene) is reported explicitly, so this is not a budget-matched comparison.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor import problem, solve  # noqa: E402
from geofactor.evaluate import sizes  # noqa: E402

STARTS = {"base": (0.0, 0.0), "yaw+": (0.15, 0.0), "yaw-": (-0.15, 0.0),
          "size+": (0.0, 0.10), "size-": (0.0, -0.10)}


def starts_for(p):
    out = {}
    for name, (dyaw, dlog) in STARTS.items():
        x = p.x0.copy()
        for o in p.objects:
            j = p.oi[o["id"]]
            x[j + 6] += dyaw
            x[j + 3:j + 6] += dlog
        out[name] = np.clip(x, *p.bounds())
    return out


def run_scene(raw, cfg):
    p = problem.Problem(raw)
    ids = [f["id"] for f in p.factors if f["role"] in ("mandatory", "candidate")]
    trials = []
    for name, x0 in starts_for(p).items():
        opt = solve.fit(p, ids, cfg, x0=x0)
        trials.append({"start": name, "train_loss": solve.loss(p, opt.x, ids, cfg),
                       "success": bool(opt.success), "x": opt.x})
    best = min(trials, key=lambda t: t["train_loss"])
    base = next(t for t in trials if t["start"] == "base")
    pred = p.export(best["x"])
    m = sizes(pred, raw["gt"]) if "gt" in raw else {}
    return {"n_fits": len(trials), "chosen": best["start"],
            "train_loss_base": base["train_loss"], "train_loss_chosen": best["train_loss"],
            "loss_gain": base["train_loss"] - best["train_loss"],
            "per_start_loss": {t["start"]: t["train_loss"] for t in trials},
            "mape": m.get("mape"), "mape_base": sizes(p.export(base["x"]), raw["gt"])["mape"],
            "length": m.get("mape_length"), "width": m.get("mape_width"),
            "height": m.get("mape_height")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/p1_cover.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    ds = Path(args.dataset)
    manifest = json.loads((ds / "manifest.json").read_text())
    scenes = manifest["splits"][args.split]
    if args.limit:
        scenes = scenes[:args.limit]
    rows, t0 = [], time.time()
    for s in scenes:
        path = Path(s["dir"]) / "scene.json"
        if not path.is_file():
            continue
        raw = json.loads(path.read_text(encoding="utf8"))
        try:
            r = run_scene(raw, cfg)
            r["scene"] = s["seed"]
        except Exception as e:  # noqa: BLE001
            r = {"scene": s["seed"], "error": f"{type(e).__name__}: {e}"}
        rows.append(r)
        print(r.get("scene"), r.get("chosen"), r.get("mape"), flush=True)
    ok = [r for r in rows if "error" not in r and r.get("mape") is not None]
    agg = lambda k: float(np.mean([r[k] for r in ok if r.get(k) is not None])) if ok else None
    report = {
        "protocol": "fixed 5-start deterministic init, choose min TRAIN loss (no GT in selection)",
        "starts": list(STARTS), "config": str(args.config), "split": args.split,
        "n_scenes": len(ok), "failures": len(rows) - len(ok),
        "elapsed_s": round(time.time() - t0, 1),
        "mean_mape_single_start": agg("mape_base"),
        "mean_mape_multistart": agg("mape"),
        "mean_loss_gain": agg("loss_gain"),
        "chosen_counts": {k: sum(1 for r in ok if r["chosen"] == k) for k in STARTS},
        "rows": rows,
    }
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "multistart.json").write_text(json.dumps(report, indent=2, default=float))
    lines = ["| metric | single start | multi-start |", "|---|---:|---:|",
             f"| MAPE | {agg('mape_base')*100:.2f} | {agg('mape')*100:.2f} |",
             f"| length | {agg('length')*100:.2f} (multi) | |",
             f"| chosen starts | {report['chosen_counts']} | |",
             f"| mean train-loss gain | {agg('loss_gain'):.5f} | |",
             f"| fits per scene | 1 | {STARTS.__len__()} |"]
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: report[k] for k in ("n_scenes", "mean_mape_single_start",
                                             "mean_mape_multistart", "chosen_counts")}, indent=2))


if __name__ == "__main__":
    main()
