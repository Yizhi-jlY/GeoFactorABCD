"""GPU worker: SAM3 instance masks for the furniture boxes proposed by Qwen (runs on lf2).

Box prompts only.  Text prompts were tried first, but on real-estate photos SAM3's text
head returns every chair/table in the frame, which cannot be matched back to a specific
instance; the Qwen box is the instance identity we already have.

For every instance the worker records mask statistics that let the assembler decide
whether a mask is trustworthy (mask/box IoU, border contact, area ratio).

Usage:
    python sam3_worker.py --images <dir> --qwen <dir> --out <dir> [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SAM3_REPO = Path.home() / "local/geofactor/s8_repro/sam3/repo"
CKPT = Path.home() / "local/geofactor/s8_repro/sam3/sam3.pt"
sys.path.insert(0, str(SAM3_REPO))


def load_sam3(device="cuda"):
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    model = build_sam3_image_model(checkpoint_path=str(CKPT), load_from_HF=False,
                                   device=device, eval_mode=True,
                                   enable_segmentation=True, enable_inst_interactivity=False)
    proc = Sam3Processor(model, resolution=1008, device=device, confidence_threshold=0.5)
    return torch, proc


def box_to_cxcywh(box, w, h):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return [cx / w, cy / h, (x1 - x0) / w, (y1 - y0) / h]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--qwen", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    (args.out / "masks").mkdir(parents=True, exist_ok=True)

    torch, proc = load_sam3()
    images = sorted(p for p in args.images.rglob("*")
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if args.limit:
        images = images[:args.limit]

    for i, path in enumerate(images, 1):
        if (args.out / f"{path.stem}.json").is_file():
            continue                      # resume: masks for this image already exist
        rec_path = args.qwen / f"{path.stem}.json"
        if not rec_path.is_file():
            print(f"{path.name}: no qwen json, skipped", flush=True)
            continue
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        from PIL import Image
        with Image.open(path) as img:
            image = img.convert("RGB")
        width, height = image.size
        if not rec.get("furniture"):
            (args.out / "masks" / f"{path.stem}.npz").write_bytes(b"")
            (args.out / f"{path.stem}.json").write_text(json.dumps(
                {"image": path.name, "instances": []}, ensure_ascii=False), encoding="utf-8")
            continue
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = proc.set_image(image)
        out, masks = [], []
        for idx, item in enumerate(rec["furniture"]):
            box = item["bbox_px"]
            w_img, h_img = image.size
            with torch.autocast("cuda", dtype=torch.bfloat16):
                st = proc.add_geometric_prompt(
                    box=[box_to_cxcywh(box, w_img, h_img)], label=True, state=state)
                m_t, scores = st.get("masks"), st.get("scores")
                if m_t is not None and len(scores):
                    m = np.squeeze(m_t[int(scores.argmax())].cpu().numpy()).astype(bool)
                    score = float(scores.max())
                else:
                    m = np.zeros((height, width), dtype=bool)
                    score = 0.0
                proc.reset_all_prompts(state)
            x0, y0, x1, y1 = [int(round(v)) for v in box]
            box_mask = np.zeros_like(m)
            box_mask[max(0, y0):min(height, y1 + 1), max(0, x0):min(width, x1 + 1)] = True
            inter = float((m & box_mask).sum())
            union = float((m | box_mask).sum())
            border = bool(m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any())
            masks.append(m)
            out.append({"index": idx, "category": item["category"], "name": item.get("name"),
                        "bbox_px": box, "mask_px": int(m.sum()),
                        "box_px": int(box_mask.sum()),
                        "mask_box_iou": round(inter / union, 4) if union else None,
                        "area_ratio": round(float(m.sum()) / max(1, box_mask.sum()), 3),
                        "touches_border": border, "score": round(score, 4)})
        np.savez_compressed(args.out / "masks" / f"{path.stem}.npz",
                            masks=np.stack(masks) if masks else np.zeros((0, height, width), bool))
        (args.out / f"{path.stem}.json").write_text(json.dumps(
            {"image": path.name, "width": width, "height": height, "instances": out},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{i}/{len(images)}] {path.name}: {len(out)} masks", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
