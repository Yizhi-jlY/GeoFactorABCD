"""Compare B before and after Qwen labels candidate evidence."""

import argparse
import copy
import json
from pathlib import Path
from statistics import mean
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor import problem, run as runner
from geofactor.providers.qwen import MockVL, QwenVL, label_scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--revision")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--config", default="configs/p0.json")
    ap.add_argument("--max-pixels", type=int, default=640 * 480)
    ap.add_argument("--mock", action="store_true", help="contract test only, never reported")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf8"))
    ds = Path(args.dataset)
    manifest = json.loads((ds / "manifest.json").read_text(encoding="utf8"))
    scenes = manifest["splits"]["test"][:args.limit]
    if args.limit < 1 or not scenes:
        ap.error("the limit and test split must both be nonempty")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    calls_path = out / "qwen_calls.jsonl"
    model = None if args.mock else QwenVL(args.model, revision=args.revision,
                                          log_path=calls_path, max_pixels=args.max_pixels)
    rows = []
    for scene in scenes:
        directory = Path(scene["dir"])
        if not directory.is_absolute() and not (directory / "scene.json").is_file():
            directory = ds / directory.parent.name / directory.name
        raw = json.loads((directory / "scene.json").read_text(encoding="utf8"))
        base = runner.run(problem.Problem(raw), cfg, "B")
        candidates = [f for f in raw["factors"] if f["role"] == "candidate"]
        if args.mock:
            model = MockVL(default={"labels": [
                {"factor_id": f["id"], "visibility": "visible",
                 "confidence": f.get("confidence", 1.0), "alternative": None}
                for f in candidates
            ]})
        row = {"scene": scene["seed"], "n_candidates": len(candidates),
               "mape_B": base["metrics"]["mape"], "mape_B_qwen": None,
               "cov_B": base["metrics"]["coverage"], "cov_B_qwen": None,
               "fit_ids_B": base["fit_ids"], "solver_success_B": base["solver_success"]}
        start = time.perf_counter()
        try:
            labeled = label_scene(model, copy.deepcopy(raw), directory)
        except (KeyError, TypeError, ValueError) as exc:
            row["label_error"] = f"{type(exc).__name__}: {exc}"
        else:
            (out / f"labeled_{scene['seed']}.json").write_text(json.dumps(labeled, indent=2), encoding="utf8")
            after = runner.run(problem.Problem(labeled), cfg, "B")
            row.update(mape_B_qwen=after["metrics"]["mape"], cov_B_qwen=after["metrics"]["coverage"],
                       fit_ids_B_qwen=after["fit_ids"], solver_success_B_qwen=after["solver_success"],
                       n_excluded=sum(f["role"] == "excluded" for f in labeled["factors"]))
        row["label_validated"] = "label_error" not in row
        row["seconds"] = round(time.perf_counter() - start, 2)
        rows.append(row)
        print(row, flush=True)
    paired = [r for r in rows if r["mape_B"] is not None and r["mape_B_qwen"] is not None]
    calls = [json.loads(line) for line in calls_path.read_text(encoding="utf8").splitlines()] if calls_path.exists() else []
    summary = {
        "mode": "mock" if args.mock else "qwen", "model": None if args.mock else args.model,
        "revision": None if args.mock else args.revision, "config": cfg, "max_pixels": args.max_pixels,
        "rows": rows, "paired_scenes": len(paired), "calls": len(calls),
        "json_valid_calls": sum(c["json_valid"] for c in calls),
        "mean_mape_B": mean(r["mape_B"] for r in paired) if paired else None,
        "mean_mape_B_qwen": mean(r["mape_B_qwen"] for r in paired) if paired else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    print("paired scenes", len(paired), "mean MAPE", summary["mean_mape_B"], summary["mean_mape_B_qwen"])


if __name__ == "__main__":
    main()
