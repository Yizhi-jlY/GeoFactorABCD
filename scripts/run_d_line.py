"""Evaluate Qwen pixel proposals and their contribution to metric reconstruction."""

import argparse
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor import problem, run as runner
from geofactor.providers.qwen import MockVL, QwenVL
from geofactor.sketch.metrics import evaluate, renderer_reference
from geofactor.sketch.predict import annotate_scene
from geofactor.sketch.render import composite, layer, preserve_metrics


def empty_doc(view_id, size):
    return {"view_id": view_id, "width": size[0], "height": size[1],
            "coordinate_system": "original_pixel_xy", "objects": []}


def reconstruction(raw, cfg):
    result = runner.run(problem.Problem(raw), cfg, "A")
    return result["metrics"]["mape"] if result["metrics"] else None, result["solver_success"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--revision")
    ap.add_argument("--config", default="configs/p0_abcd.json")
    ap.add_argument("--limit", type=int, default=4)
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
        views = [v for v in raw["views"] if v.get("role") == "candidate"]
        if args.mock:
            responses = []
            for view in views:
                with Image.open(directory / view["image"]) as image:
                    responses.append(empty_doc(view["id"], image.size))
            model = MockVL(responses=responses)

        proposals, docs, errors = annotate_scene(
            model, raw, directory, verified=True, mode="points",
            sigma_px=cfg.get("annotation_sigma_px", 3.0), min_support=cfg.get("min_pixel_support", 0.5),
            threshold_px=cfg.get("support_radius_px", 5),
        )
        annotations = []
        for view in views:
            vid = view["id"]
            gt = renderer_reference(raw, vid)
            doc = docs.get(vid)
            result = {"view": vid, "contract_valid": doc is not None}
            if doc is not None:
                stem = f"{scene['seed']}_{vid}"
                (out / f"annotation_{stem}.json").write_text(json.dumps(doc, indent=2), encoding="utf8")
                overlay = layer(doc, stroke=3)
                overlay.save(out / f"layer_{stem}.png")
                with Image.open(directory / view["image"]) as image:
                    result.update(preserve_metrics(image, composite(image, overlay), np.asarray(overlay)[:, :, 3] > 0))
            if gt is not None:
                result.update(evaluate(doc or empty_doc(vid, (gt["width"], gt["height"])), gt, cfg.get("pck_px", 5)))
            annotations.append(result)

        # Remove only the candidate silhouette family. Independent depth, priors,
        # and held-out evidence are identical across the three reconstruction arms.
        common = [f for f in raw["factors"] if f["role"] != "candidate" or f["kind"] != "silhouette"]
        mape_mask, success_mask = reconstruction(raw, cfg)
        mape_common, success_common = reconstruction({**raw, "factors": common}, cfg)
        mape_d, success_d = reconstruction({**raw, "factors": common + proposals}, cfg)
        row = {
            "scene": scene["seed"], "d_factors": len(proposals), "errors": errors,
            "annotation": annotations, "mape_D_A": mape_d, "mape_mask_A": mape_mask,
            "mape_no_silhouette_A": mape_common, "solver_success_D_A": success_d,
            "solver_success_mask_A": success_mask, "solver_success_no_silhouette_A": success_common,
        }
        rows.append(row)
        print({k: row[k] for k in ("scene", "d_factors", "mape_D_A", "mape_mask_A", "mape_no_silhouette_A")}, flush=True)
    calls = [json.loads(line) for line in calls_path.read_text(encoding="utf8").splitlines()] if calls_path.exists() else []
    annotations = [a for row in rows for a in row["annotation"]]
    report = {
        "mode": "mock" if args.mock else "qwen", "model": None if args.mock else args.model,
        "revision": None if args.mock else args.revision, "config": cfg, "max_pixels": args.max_pixels,
        "calls": len(calls), "json_valid_calls": sum(c["json_valid"] for c in calls),
        "candidate_views": len(annotations), "validated_views": sum(a["contract_valid"] for a in annotations),
        "verified_proposals": sum(row["d_factors"] for row in rows),
    }
    for field in ("mape_mask_A", "mape_no_silhouette_A", "mape_D_A"):
        values = [row[field] for row in rows if row[field] is not None]
        report[f"mean_{field}"] = mean(values) if values else None
    for name, count in (("pck_recall_all_gt", "n_gt_visible"), ("pck_precision", "n_pred_visible")):
        defined = [a for a in annotations if a.get(name) is not None]
        denominator = sum(a[count] for a in defined)
        report[name] = sum(a[name] * a[count] for a in defined) / denominator if denominator else None
    (out / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf8")
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
