"""MindCube Level-V evaluation (single entry point, mindcube-1.0 contract).

Qwen3-VL-4B zero-shot on MindCube multiple-choice spatial reasoning. Uses the
same QwenVL provider and the same "unparsed = wrong" discipline as cvbench-1.0.
MUST NOT be compared with Level-M MAPE.

Usage (lf2):
  python scripts/run_mindcube_eval.py \
      --data-root /tmp/data/mindcube/data \
      --out results/S5_mindcube/qwen3vl_4b_tiny \
      --model <local-Qwen3-VL-4B-path> \
      --split tinybench --per-task 25 --max-pixels 307200 --local-files-only

  # contract-only (no model, reports no accuracy):
  python scripts/run_mindcube_eval.py --data-root <root> --out <dir> --mock --per-task 4
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor.data import mindcube  # noqa: E402


def resolve_images(data_root, item):
    """MindCube images are listed relative to data/ root (data/other_all_image/...)."""
    paths = []
    for rel in item.images:
        p = Path(data_root) / rel
        if not p.is_file():
            # fallback: strip leading 'data/'
            alt = Path(data_root) / rel[len("data/"):] if rel.startswith("data/") else p
            if alt.is_file():
                p = alt
            else:
                raise FileNotFoundError(f"MindCube image missing: {p}")
        paths.append(str(p))
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="extracted data/ dir (contains raw/ and other_all_image/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="tinybench", choices=list(mindcube.SPLITS))
    ap.add_argument("--per-task", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--max-pixels", type=int, default=307200)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--mock", action="store_true", help="contract check only; no model, no accuracy")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    items = mindcube.load_items(data_root / "raw", split=args.split)
    chosen = mindcube.stratified_subset(items, args.per_task, seed=args.seed)
    audit = mindcube.audit(items)
    meta = {"level": mindcube.LEVEL, "contract_version": mindcube.CONTRACT_VERSION,
            "benchmark": "MindCube", "source": mindcube.SOURCE,
            "data_root": str(data_root), "split": args.split,
            "n_annotations": len(items), "n_subset": len(chosen),
            "per_task": args.per_task, "seed": args.seed,
            "has_metric_size_gt_m": False,
            "metric_main_table": "NOT APPLICABLE - accuracy cannot be compared with MAPE"}

    if args.mock:
        # verify every chosen item's images resolve; report no accuracy
        missing = []
        for it in chosen[:50]:
            try:
                resolve_images(data_root, it)
            except FileNotFoundError as e:
                missing.append(str(e))
        (out / "contract_check.json").write_text(json.dumps({
            "contract_ok": not missing, "n_checked": min(50, len(chosen)),
            "missing_images": missing, "audit": audit, "meta": meta,
            "note": "mock: no model run, NO accuracy reported",
            "parse_selftest": [mindcube.parse_model_answer("C"),
                               mindcube.parse_model_answer("(B)"),
                               mindcube.parse_model_answer("nothing")],
        }, indent=2, ensure_ascii=False), encoding="utf8")
        print(f"CONTRACT_OK n={len(chosen)} missing={len(missing)} (mock, not a result)")
        return 0

    from geofactor.providers.qwen import QwenVL
    model = QwenVL(args.model, revision=args.revision, max_pixels=args.max_pixels,
                   log_path=out / "qwen_calls.jsonl",
                   local_files_only=args.local_files_only)
    records = []
    t0 = time.time()
    for it in chosen:
        try:
            images = resolve_images(data_root, it)
            response = model.ask(it.question + "\n" + mindcube.PROMPT_SUFFIX,
                                 images, temperature=0.0)
            pred = mindcube.parse_model_answer(response)
            err = None
        except Exception as e:
            response, pred, err = None, None, f"{type(e).__name__}: {e}"
        records.append({"uid": it.uid, "category": it.category, "qtype": it.qtype,
                        "gold": it.gt_answer, "pred": pred,
                        "correct": bool(pred == it.gt_answer),
                        "choices": it.choices, "response": response, "error": err})
        print(f"{it.uid[-36:]:36s} gold={it.gt_answer} pred={pred} "
              f"{'OK' if pred == it.gt_answer else 'X'}", flush=True)

    score = mindcube.score([(it, r["pred"]) for it, r in zip(chosen, records)])
    report = {"meta": {**meta, "elapsed_s": round(time.time() - t0, 1)},
              "score": score, "audit": audit, "records": records}
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                default=float), encoding="utf8")
    lines = ["# MindCube 评测 — Qwen3-VL-4B-Instruct（Level-V）", "",
             f"- 契约 {mindcube.CONTRACT_VERSION} / split={args.split}",
             f"- 样本 {len(chosen)} 题，解析成功 {score['n_parsed']}/{score['n']}",
             f"- **accuracy = {score['accuracy']:.4f}**，随机基线 {score['random_baseline']:.4f}", "",
             "Level-V（VQA accuracy），不得与 Level-M MAPE 混排；零样本 baseline，非外部论文复现。"]
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(json.dumps(score, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
