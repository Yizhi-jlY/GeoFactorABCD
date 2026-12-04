"""GPU worker: UniDepth v2 metric-depth per image (runs on lf2).

UniDepth returns a metric depth map, but on arbitrary real-estate photos its absolute
scale is *unverified* — there is no LiDAR here.  The worker therefore stores the map plus
the depth it predicts inside each furniture box, and the assembler labels the scale as
unverified unless a validated anchor (floor plan chain) exists.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

UNIDEPTH_CODE = Path.home() / "local/geofactor/baselines/UniDepth"
UNIDEPTH_CKPT = Path.home() / "local/geofactor/models/components/unidepth-v2-vitb14"
sys.path.insert(0, str(UNIDEPTH_CODE))


def load_runner():
    import torch
    from unidepth.models import UniDepthV2

    class Runner:
        def __init__(self):
            self.model = UniDepthV2.from_pretrained(str(UNIDEPTH_CKPT)).to("cuda").eval()

        @torch.no_grad()
        def __call__(self, image):
            rgb = np.asarray(image.convert("RGB"), np.float32) / 255.0
            rgb = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).cuda()
            pred = self.model.infer(rgb)
            d = pred["depth"].detach().float().cpu().numpy()
            while d.ndim > 2:
                d = d[0]
            conf = pred.get("confidence")
            c = None if conf is None else np.squeeze(conf.detach().float().cpu().numpy())
            return d, c

    return Runner()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--qwen", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    (args.out / "depth").mkdir(parents=True, exist_ok=True)

    runner = load_runner()
    images = sorted(p for p in args.images.rglob("*")
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if args.limit:
        images = images[:args.limit]
    for i, path in enumerate(images, 1):
        if (args.out / f"{path.stem}.json").is_file():
            continue                      # resume: this image is already done
        from PIL import Image
        with Image.open(path) as img:
            image = img.convert("RGB")
        depth, conf = runner(image)
        stem = path.stem
        np.savez_compressed(args.out / "depth" / f"{stem}.npz",
                            depth=depth.astype(np.float16),
                            confidence=None if conf is None else conf.astype(np.float16))
        rec_path = args.qwen / f"{stem}.json"
        boxes = []
        if rec_path.is_file():
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            h, w = depth.shape
            for item in rec.get("furniture", []):
                x0, y0, x1, y1 = [int(round(v)) for v in item["bbox_px"]]
                x0, x1 = sorted((max(0, min(w - 1, x0)), max(0, min(w - 1, x1))))
                y0, y1 = sorted((max(0, min(h - 1, y0)), max(0, min(h - 1, y1))))
                patch = depth[y0:y1 + 1, x0:x1 + 1]
                valid = patch[np.isfinite(patch) & (patch > 0.05)]
                boxes.append({"category": item["category"], "bbox_px": item["bbox_px"],
                              "depth_median_m": float(np.median(valid)) if valid.size else None,
                              "depth_p10_m": float(np.percentile(valid, 10)) if valid.size else None,
                              "depth_p90_m": float(np.percentile(valid, 90)) if valid.size else None,
                              "valid_frac": float(valid.size / max(1, patch.size))})
        (args.out / f"{stem}.json").write_text(json.dumps(
            {"image": path.name, "width": depth.shape[1], "height": depth.shape[0],
             "depth_median_m": float(np.nanmedian(depth)),
             "depth_p05_m": float(np.nanpercentile(depth, 5)),
             "depth_p95_m": float(np.nanpercentile(depth, 95)),
             "instances": boxes,
             "scale_status": "unverified_zero_shot"}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        print(f"[{i}/{len(images)}] {path.name}: median {np.nanmedian(depth):.2f} m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
