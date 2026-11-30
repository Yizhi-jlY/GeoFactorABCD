"""Qwen-VL contract smoke: load once, one image inference, one B-label pass, optional LoRA steps.

Writes a machine-readable report so the run is auditable (model id, revision, dtype, GPU,
tokens, latency, JSON validity). No reported metric may come from this script.
"""
import argparse
import json
import os
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor.providers.qwen import QwenVL, extract_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--scene", required=True, help="dataset scene directory with scene.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-pixels", type=int, default=640 * 480)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    import torch
    report = {"model": args.model, "revision": args.revision, "torch": torch.__version__,
              "cuda": torch.cuda.is_available(), "n_gpu": torch.cuda.device_count(),
              "python": sys.version.split()[0], "steps": {}}
    if torch.cuda.is_available():
        report["gpu_name"] = torch.cuda.get_device_name(0)
    t0 = time.time()
    model = QwenVL(args.model, revision=args.revision, max_pixels=args.max_pixels,
                   log_path=out / "calls.jsonl")
    report["steps"]["load_s"] = round(time.time() - t0, 2)
    if torch.cuda.is_available():
        report["vram_after_load_gib"] = round(torch.cuda.memory_allocated() / 2 ** 30, 2)

    scene_dir = Path(args.scene)
    raw = json.loads((scene_dir / "scene.json").read_text(encoding="utf8"))
    view = next(v for v in raw["views"] if v.get("role") == "candidate")
    image = scene_dir / view["image"]

    t0 = time.time()
    text = model.ask('Reply with JSON only: {"ok": true, "objects": <number of furniture items>}.',
                     [image])
    dt = time.time() - t0
    try:
        parsed = extract_json(text)
        ok = isinstance(parsed.get("ok"), bool)
    except Exception:  # noqa: BLE001
        parsed, ok = None, False
    report["steps"]["single_image"] = {"seconds": round(dt, 2), "json_valid": ok,
                                       "raw": text[:400]}

    # B-line label pass on candidate factors (never guard/test)
    t0 = time.time()
    from geofactor.providers.qwen import label_scene
    views = [v for v in raw["views"] if v.get("role") == "candidate"]
    images = [str(scene_dir / v["image"]) for v in views]
    from geofactor.providers.qwen import label_prompt
    t0 = time.time()
    resp = model.ask_json(label_prompt(raw, [v["id"] for v in views]), images)
    report["steps"]["label_pass"] = {"seconds": round(time.time() - t0, 2),
                                     "n_labels": len(resp.get("labels", [])),
                                     "n_candidates": sum(1 for f in raw["factors"] if f["role"] == "candidate")}
    try:
        from geofactor.providers.qwen import apply_labels
        labeled = apply_labels(json.loads(json.dumps(raw)), resp)
        (out / "labeled_scene.json").write_text(json.dumps(labeled, indent=2)[:200000])
        report["steps"]["label_pass"]["validated"] = True
    except Exception as e:  # noqa: BLE001
        report["steps"]["label_pass"]["validated"] = False
        report["steps"]["label_pass"]["error"] = f"{type(e).__name__}: {e}"

    if torch.cuda.is_available():
        report["vram_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
