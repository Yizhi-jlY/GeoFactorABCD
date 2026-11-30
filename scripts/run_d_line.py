"""D line: Qwen annotates original pixels -> strict contract -> factors -> A; report annotation
quality and downstream size error. Guard/test views are never annotated."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor import problem, run as runner
from geofactor.providers.qwen import QwenVL, MockVL
from geofactor.sketch.predict import annotate_scene
from geofactor.sketch.metrics import evaluate
from geofactor.sketch.render import layer, composite, preserve_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--config", default="configs/p0_abcd.json")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    ds = Path(a.dataset); manifest = json.loads((ds / "manifest.json").read_text())
    model = MockVL() if a.mock else QwenVL(a.model, revision=a.revision,
                                           log_path=Path(a.out) / "qwen_calls.jsonl")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in manifest["splits"]["test"][: a.limit]:
        d = Path(s["dir"]); raw = json.loads((d / "scene.json").read_text(encoding="utf8"))
        fac, docs, errors = annotate_scene(model, raw, d, verified=True,
                                           mode="points", sigma_px=cfg.get("annotation_sigma_px", 3.0),
                                           min_support=cfg.get("min_pixel_support", 0.5),
                                           threshold_px=cfg.get("support_radius_px", 5))
        ann = []
        for vid, doc in docs.items():
            gt = (raw.get("gt_views") or {}).get(vid)
            if gt is not None:
                ann.append(evaluate(doc, gt, cfg.get("pck_px", 5)))
            im = __import__("PIL.Image", fromlist=["Image"]).open(d / next(v["image"] for v in raw["views"] if v["id"] == vid))
            ov = layer(doc, stroke=3); comp = composite(im, ov)
            ov.save(out / f"layer_{s['seed']}_{vid}.png")
            ann[-1].update(preserve_metrics(im, comp, np.asarray(ov)[:, :, 3] > 0))
        scene = json.loads(json.dumps(raw))
        scene["factors"] = [f for f in scene["factors"] if f["role"] != "candidate"] + fac
        rec = runner.run(problem.Problem(scene), cfg, "A")
        mask_rec = runner.run(problem.Problem(raw), cfg, "A")
        rows.append({"scene": s["seed"], "d_factors": len(fac), "errors": errors,
                     "annotation": ann, "mape_D_A": rec["metrics"]["mape"],
                     "mape_mask_A": mask_rec["metrics"]["mape"]})
        print({k: rows[-1][k] for k in ("scene", "d_factors", "mape_D_A", "mape_mask_A")})
    (out / "summary.json").write_text(json.dumps(rows, indent=2, default=float))
    print("mean D->A", np.mean([r["mape_D_A"] for r in rows]), "mean mask A",
          np.mean([r["mape_mask_A"] for r in rows]))


if __name__ == "__main__":
    main()
