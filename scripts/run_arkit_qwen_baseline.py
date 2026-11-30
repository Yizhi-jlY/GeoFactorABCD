"""Qwen direct size baseline on REAL ARKitScenes 3DOD scenes (Level M).

STRICT GT SEPARATION (user requirement): the model receives ONLY RGB frames and a
list of object CATEGORY NAMES for the scene. It NEVER receives GT boxes, GT sizes,
obbAligned/obb values, GT mesh, depth, pose, or any quantity derived from them.
Frame selection is a deterministic timestamp-even sample (independent of GT).

Because multiple same-category objects (e.g. 3 chairs) cannot be disambiguated
from category names alone, Qwen predicts ONE size per (scene, category); the GT
for that category is the median of all its obbAligned sizes in the scene. This
ambiguity is recorded, not hidden. Results are Level-M (MAPE in metres) and MUST
NOT be mixed with Level-V accuracy.

Usage (lf2, GPU):
  python scripts/run_arkit_qwen_baseline.py \
      --root C:/Users/JLY/Desktop/房屋/ARKitScenes_2scenes \
      --model <local-Qwen3-VL-4B> --out results/S6_arkit_real/qwen_direct \
      --frames 3 --max-pixels 307200 --local-files-only
  # contract-only (no model): add --mock
"""
import argparse
import collections
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor.data import arkitscenes  # noqa: E402

ANSWER_PROMPT = (
    "Estimate the real-world physical size of each listed object in METRES. "
    "For each object output its three axis-aligned dimensions sorted ASCENDING as "
    "[smallest, middle, largest] (e.g. thickness, width, height for a screen). "
    "Use only the images and everyday knowledge of object scale; no measurement "
    "annotations are visible. Reply with JSON only: "
    '{"predictions":[{"category":"<name>","size_m":[smallest,middle,largest]}]}. '
    "If an object is not visible or cannot be judged, use null for size_m."
)


def list_frames(scene_dir, n_frames):
    wid = scene_dir / "lowres_wide"
    files = sorted(wid.glob("*.png"), key=lambda p: p.name)
    if not files:
        return []
    if len(files) <= n_frames:
        return files
    idx = [round(i * (len(files) - 1) / (n_frames - 1)) for i in range(n_frames)] if n_frames > 1 else [len(files) // 2]
    return [files[i] for i in sorted(set(idx))]


def parse_predictions(text, categories):
    """Parse Qwen JSON -> {category: sorted size_m} ; None for missing/invalid."""
    s = str(text).strip()
    # tolerate ```json fences
    if "```" in s:
        s = s.split("```", 2)[1].strip()
        if s.startswith("json"):
            s = s[4:].strip()
    start, end = s.find("{"), s.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        data = json.loads(s[start:end + 1])
    except (ValueError, TypeError):
        return {}
    out = {}
    for p in data.get("predictions", []):
        cat = str(p.get("category", "")).strip().lower()
        size = p.get("size_m")
        if cat not in categories or not isinstance(size, list) or len(size) != 3:
            continue
        try:
            vals = [float(x) for x in size]
        except (TypeError, ValueError):
            continue
        if all(0 < x < 20 for x in vals):
            out[cat] = sorted(vals)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--max-pixels", type=int, default=307200)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--limit-scenes", type=int, default=None)
    args = ap.parse_args()

    root = Path(args.root)
    # archive layout: ROOT/<video_id>/<video_id>/<video_id>_3dod_annotation.json
    ann_paths = sorted(root.glob("*/*/*_3dod_annotation.json"))
    if not ann_paths:
        ann_paths = sorted(root.glob("*/*_3dod_annotation.json"))
    if args.limit_scenes:
        ann_paths = ann_paths[:args.limit_scenes]
    if not ann_paths:
        raise SystemExit(f"no 3dod annotation json under {root}")

    scenes = []
    for p in ann_paths:
        sid = p.name.split("_")[0]
        rows = arkitscenes.load_3dod_json(p)
        if not rows:
            continue
        scene_dir = root / sid / sid / f"{sid}_frames"
        frames = list_frames(scene_dir, args.frames)
        if not frames:
            continue
        cats = collections.defaultdict(list)
        for r in rows:
            cats[r["label"].lower()].append(r["size_m"])
        gt = {c: sorted(statistics.median(x) for x in zip(*sizes))
              for c, sizes in cats.items()}
        # above: per-axis median across objects of same category, then sorted
        scenes.append({"video_id": sid, "frames": [str(f) for f in frames],
                       "gt": gt, "n_objects": len(rows),
                       "n_per_cat": {c: len(v) for c, v in cats.items()}})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"level": "M", "benchmark": "ARKitScenes 3DOD (real)",
            "gt_source": "segments.obbAligned.axesLengths (metres)",
            "input": "RGB frames + category names ONLY; NO GT box/size/depth/pose/mesh",
            "frame_selection": f"deterministic evenly-spaced {args.frames} frames (GT-independent)",
            "ambiguity": "one prediction per (scene,category); GT=per-axis median of that category",
            "n_scenes": len(scenes), "model": args.model if not args.mock else "MOCK"}

    if args.mock:
        (out / "contract_check.json").write_text(json.dumps({
            "contract_ok": all(s["frames"] and s["gt"] for s in scenes),
            "n_scenes": len(scenes), "meta": meta,
            "sample": [{k: s[k] for k in ("video_id", "frames", "gt", "n_per_cat")} for s in scenes[:2]],
            "note": "mock: no model run, NO MAPE reported"},
            indent=2, ensure_ascii=False), encoding="utf8")
        print(json.dumps({"n_scenes": len(scenes), "contract_ok": True}, indent=2))
        return 0

    from geofactor.providers.qwen import QwenVL
    model = QwenVL(args.model, revision=args.revision, max_pixels=args.max_pixels,
                   log_path=out / "qwen_calls.jsonl",
                   local_files_only=args.local_files_only)

    records = []
    t0 = time.time()
    for sc in scenes:
        categories = sorted(sc["gt"].keys())
        q = ANSWER_PROMPT + "\nObjects in these images: " + json.dumps(categories, ensure_ascii=False)
        try:
            response = model.ask(q, sc["frames"], temperature=0.0)
            preds = parse_predictions(response, set(categories))
            err = None
        except Exception as e:
            response, preds, err = None, {}, f"{type(e).__name__}: {e}"
        for cat in categories:
            gt = sc["gt"][cat]
            pred = preds.get(cat)
            rec = {"video_id": sc["video_id"], "category": cat,
                   "n_objects_gt": sc["n_per_cat"][cat], "gt_size_m": gt,
                   "pred_size_m": pred, "error": err,
                   "axis_abs_error_cm": None, "relative_errors": None,
                   "mape": None, "covered": False}
            if pred:
                ae = [abs(p - g) * 100 for p, g in zip(pred, gt)]  # cm
                re = [abs(p - g) / g if g else None for p, g in zip(pred, gt)]
                rec["axis_abs_error_cm"] = [round(x, 2) for x in ae]
                rec["relative_errors"] = [round(x, 4) if x is not None else None for x in re]
                rec["mape"] = round(statistics.mean(x for x in re if x is not None), 4)
                rec["covered"] = all(x <= 0.20 for x in re if x is not None)
            records.append(rec)
            print(f"{sc['video_id']} {cat:12s} gt={[round(x,3) for x in gt]} "
                  f"pred={[round(x,3) for x in pred] if pred else None} "
                  f"MAPE={rec['mape']}", flush=True)

    valid = [r for r in records if r["mape"] is not None]
    failed = [r for r in records if r["mape"] is None]
    score = {
        "level": "M", "has_metric_size_gt_m": True, "gt_is_real": True,
        "n_predictions": len(records), "n_parsed": len(valid), "n_failed": len(failed),
        "mape": round(statistics.mean(r["mape"] for r in valid), 4) if valid else None,
        "within_10pct": round(sum(1 for r in valid if r["mape"] <= 0.10) / len(valid), 4) if valid else None,
        "coverage_within_20pct": round(sum(1 for r in valid if r["covered"]) / len(valid), 4) if valid else None,
        "note": "tiny n; Level-M MAPE, not comparable with Level-V accuracy",
    }
    report = {"meta": {**meta, "elapsed_s": round(time.time() - t0, 1)},
              "score": score, "records": records}
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                default=float), encoding="utf8")
    (out / "table.md").write_text(
        "# ARKitScenes Qwen direct size baseline (Level-M)\n\n"
        f"- {len(scenes)} real scenes, {len(records)} scene-category predictions\n"
        f"- MAPE={score['mape']} within10={score['within_10pct']} "
        f"cover20={score['coverage_within_20pct']} parsed={score['n_parsed']}/{score['n_predictions']}\n"
        "- GT=obbAligned metres; input=RGB+category only; NO GT leakage.\n"
        "- Tiny sample, pipeline validation only, NOT a paper main table.\n",
        encoding="utf8")
    print(json.dumps(score, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
