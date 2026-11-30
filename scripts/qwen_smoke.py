"""Qwen-VL contract check for single-image inference and B labeling."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geofactor.providers.qwen import QwenVL, apply_labels, extract_json, label_inputs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--revision")
    ap.add_argument("--scene", required=True, help="dataset scene directory with scene.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-pixels", type=int, default=640 * 480)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)

    import torch
    from transformers import __version__ as transformers_version

    cuda = torch.cuda.is_available()
    report = {
        "model": args.model, "revision": args.revision, "torch": torch.__version__,
        "transformers": transformers_version, "cuda": cuda, "cuda_runtime": torch.version.cuda,
        "n_gpu": torch.cuda.device_count(), "python": sys.version.split()[0],
        "max_pixels": args.max_pixels, "steps": {},
    }
    if cuda:
        report["gpu_name"] = torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    model = QwenVL(args.model, revision=args.revision, max_pixels=args.max_pixels,
                   log_path=out / "calls.jsonl")
    report["steps"]["load_s"] = round(time.perf_counter() - start, 2)
    report["dtype"] = str(model.model.dtype)
    report["device"] = str(model.model.device)
    if cuda:
        report["vram_after_load_gib"] = round(torch.cuda.memory_allocated() / 2 ** 30, 2)

    scene_dir = Path(args.scene)
    raw = json.loads((scene_dir / "scene.json").read_text(encoding="utf8"))
    view = next(v for v in raw["views"] if v.get("role") == "candidate")
    image = scene_dir / view["image"]
    start = time.perf_counter()
    response = model.ask('Reply with JSON only: {"ok": true, "objects": <number of furniture items>}.',
                         [image], max_new_tokens=64)
    single = {"seconds": round(time.perf_counter() - start, 2), "raw": response}
    try:
        parsed = extract_json(response)
        single["json_valid"] = True
        single["contract_valid"] = parsed.get("ok") is True and type(parsed.get("objects")) is int
    except ValueError:
        single.update(json_valid=False, contract_valid=False)
    report["steps"]["single_image"] = single

    prompt, images = label_inputs(raw, scene_dir)
    start = time.perf_counter()
    label = {"n_candidates": sum(f["role"] == "candidate" for f in raw["factors"]),
             "n_images": len(images), "json_valid": False, "validated": False}
    try:
        response = model.ask_json(prompt, images)
        label["json_valid"] = True
        labels = response.get("labels")
        label["n_labels"] = len(labels) if isinstance(labels, list) else None
        labeled = apply_labels(raw, response)
    except (KeyError, TypeError, ValueError) as exc:
        label["error"] = f"{type(exc).__name__}: {exc}"
    else:
        label["validated"] = True
        (out / "labeled_scene.json").write_text(json.dumps(labeled, indent=2), encoding="utf8")
    label["seconds"] = round(time.perf_counter() - start, 2)
    report["steps"]["label_pass"] = label

    calls = [json.loads(line) for line in (out / "calls.jsonl").read_text(encoding="utf8").splitlines()]
    report["calls"] = len(calls)
    report["json_valid_calls"] = sum(call["json_valid"] for call in calls)
    if cuda:
        report["vram_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        report["vram_peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
