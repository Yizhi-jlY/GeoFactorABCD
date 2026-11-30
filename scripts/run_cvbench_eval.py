"""Level-V unified VLM evaluation entry (CV-Bench).

One entry, one prompt suffix, one answer extractor, one scoring function for
every VLM baseline. Level-V accuracy is NEVER mixed with the Level-M metric
reconstruction table (MAPE in metres).

Usage (contract check, no model, never reported):
  python scripts/run_cvbench_eval.py --data-root /tmp/data/CV-Bench --out <dir> --mock

Usage (Qwen zero-shot, on lf2):
  python scripts/run_cvbench_eval.py --data-root /tmp/data/CV-Bench --out <dir> \
      --model ~/local/geofactor/models/Qwen3-VL-4B-Instruct-<rev> --per-task 5
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor.data import cvbench  # noqa: E402


def preflight(root, items):
    """Fail loudly if images are unavailable; never silently skip samples."""
    missing = []
    for it in items:
        try:
            cvbench.image_path(root, it)
        except FileNotFoundError as e:
            missing.append({"uid": it.uid, "reason": str(e)})
            if len(missing) >= 3:
                break
    return missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-task", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--splits", default="2D,3D")
    ap.add_argument("--mock", action="store_true",
                    help="contract check only; produces NO reported accuracy")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--revision")
    ap.add_argument("--max-pixels", type=int, default=307200)
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    root = Path(args.data_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = cvbench.load_items(root, splits=args.splits.split(","))
    subset = cvbench.stratified_subset(items, args.per_task, seed=args.seed)
    chosen = [it for _, it in subset]

    meta = {
        "level": cvbench.LEVEL,
        "contract_version": cvbench.CONTRACT_VERSION,
        "benchmark": "CV-Bench",
        "source": "nyu-visionx/CV-Bench (apache-2.0)",
        "data_root": str(root),
        "n_annotations": len(items),
        "n_subset": len(chosen),
        "per_task": args.per_task,
        "seed": args.seed,
        "splits": args.splits,
        "has_metric_size_gt_m": False,
        "target_size_is_pixel_area": True,
        "metric_main_table": "NOT APPLICABLE - accuracy cannot be compared with MAPE",
        "mode": "mock" if args.mock else "qwen",
        "model": None if args.mock else args.model,
        "revision": None if args.mock else args.revision,
    }
    missing = preflight(root, chosen)
    (out / "subset_manifest.json").write_text(json.dumps(
        {"meta": meta, "items": [cvbench.item_dict(it) for it in chosen],
         "missing_images": missing}, indent=2, ensure_ascii=False), encoding="utf8")

    if missing:
        (out / "BLOCKED.json").write_text(json.dumps(
            {"status": "BLOCKED", "reason": "CV-Bench images not available",
             "examples": missing,
             "action": "finish deploy/download_cvbench.sh and run build_img.py"},
            indent=2, ensure_ascii=False), encoding="utf8")
        print(f"BLOCKED: {len(missing)}+ images unavailable; see {out/'BLOCKED.json'}")
        return 2

    if args.mock:
        (out / "contract_check.json").write_text(json.dumps(
            {"status": "CONTRACT_OK", "n": len(chosen),
             "note": "mock mode validates the loader/subset/answer parser only; "
                     "no model was run and NO accuracy is reported",
             "sample_prompt": chosen[0].prompt + cvbench.ANSWER_PROMPT_SUFFIX,
             "parse_selftest": [cvbench.parse_model_answer({"answer": "(C)"}, 4),
                                cvbench.parse_model_answer("B", 4),
                                cvbench.parse_model_answer("nothing", 4)]},
            indent=2, ensure_ascii=False), encoding="utf8")
        print(f"CONTRACT_OK n={len(chosen)} (mock, not a result)")
        return 0

    from geofactor.providers.qwen import QwenVL
    model = QwenVL(args.model, revision=args.revision, max_pixels=args.max_pixels,
                   log_path=out / "qwen_calls.jsonl",
                   local_files_only=args.local_files_only)
    records = []
    t0 = time.time()
    for it in chosen:
        img = cvbench.image_path(root, it)
        try:
            response = model.ask_json(it.prompt + cvbench.ANSWER_PROMPT_SUFFIX,
                                      [str(img)], retries=1)
            pred = cvbench.parse_model_answer(response, len(it.choices))
            err = None
        except Exception as e:  # keep the failure honest, count as wrong
            response, pred, err = None, None, f"{type(e).__name__}: {e}"
        records.append({"uid": it.uid, "split": it.split, "task": it.task,
                        "gold": it.answer_letter, "pred_letter": pred,
                        "correct": bool(pred == it.answer_letter),
                        "choices": it.choices, "response": response, "error": err})
        print(f"{it.uid[-40:]:40s} gold={it.answer_letter} pred={pred} "
              f"{'OK' if pred == it.answer_letter else 'X'}", flush=True)

    report = {"meta": {**meta, "elapsed_s": round(time.time() - t0, 1)},
              "score": cvbench.score(records), "records": records}
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                default=float), encoding="utf8")
    lines = ["| split/task | n | accuracy |", "|---|---:|---:|"]
    for k, v in report["score"]["by_task"].items():
        lines.append(f"| {k} | {v['n']} | {v['accuracy']:.3f} |")
    lines.append(f"| **overall** | {report['score']['n']} | "
                 f"{report['score']['accuracy']:.3f} |")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(json.dumps(report["score"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
