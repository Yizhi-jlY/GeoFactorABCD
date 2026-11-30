"""Local Qwen-VL backend (no remote upload, no silent fallback).

Supports the official Qwen2.5-VL / Qwen3-VL checkpoints through `transformers`
(`AutoProcessor` + `AutoModelForImageTextToText`). The model id and revision must be
given explicitly; every prompt/response is logged so a paper table can cite the exact
weights. GPU is required in practice; a `MockVL` is provided for CPU contract tests
only, and is never allowed to masquerade as model output in reported results.
"""
import json
import re
import time
from pathlib import Path


def extract_json(text):
    """Extract the first balanced JSON object from a VLM response."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in response")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


parse_json = extract_json


class QwenVL:
    def __init__(self, model_id="Qwen/Qwen3-VL-4B-Instruct", revision=None, device_map="auto",
                 max_new_tokens=1024, dtype="bfloat16", min_pixels=None, max_pixels=None,
                 log_path=None, local_files_only=False):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.model_id = model_id
        self.revision = revision
        self.max_new_tokens = max_new_tokens
        self.log_path = Path(log_path) if log_path else None
        pixel_limits = {k: v for k, v in {"min_pixels": min_pixels, "max_pixels": max_pixels}.items()
                        if v is not None}
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision,
                                                       local_files_only=local_files_only, **pixel_limits)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, dtype=getattr(torch, dtype),
            device_map=device_map, local_files_only=local_files_only).eval()

    def ask(self, prompt, images=(), max_new_tokens=None, temperature=0.0):
        import torch
        from PIL import Image
        content = []
        for p in images:
            if isinstance(p, (str, Path)):
                with Image.open(p) as source:
                    im = source.convert("RGB")
            else:
                im = p.convert("RGB")
            content.append({"type": "image", "image": im})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt").to(self.model.device)
        gen_kwargs = {"max_new_tokens": max_new_tokens or self.max_new_tokens}
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature)
        else:
            gen_kwargs.update(do_sample=False)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen_kwargs)
        input_tokens = inputs["input_ids"].shape[1]
        generated = out[:, input_tokens:]
        text = self.processor.batch_decode(generated, skip_special_tokens=True)[0]
        if self.log_path:
            try:
                extract_json(text)
                json_valid = True
            except ValueError:
                json_valid = False
            with open(self.log_path, "a", encoding="utf8") as f:
                f.write(json.dumps({"model": self.model_id, "revision": self.revision,
                                    "prompt": prompt, "images": [str(i) for i in images],
                                    "response": text, "seconds": round(time.perf_counter() - t0, 3),
                                    "input_tokens": input_tokens, "output_tokens": generated.shape[1],
                                    "json_valid": json_valid},
                                   ensure_ascii=False) + "\n")
        return text

    def ask_json(self, prompt, images=(), retries=2, repair_hint=True):
        last = None
        for _ in range(retries + 1):
            text = self.ask(prompt if not last or not repair_hint else
                            prompt + "\nYour previous reply was invalid JSON. Reply with JSON only.",
                            images)
            try:
                return extract_json(text)
            except ValueError as e:
                last = f"{type(e).__name__}: {e}"
        raise ValueError(f"could not parse VLM JSON after {retries + 1} attempts: {last}")


# backward-compatible alias used by older scripts
Qwen = QwenVL


class MockVL:
    """Deterministic offline stub for CPU contract tests (never for reported numbers)."""

    def __init__(self, responses=None, default=None):
        self.responses = list(responses or [])
        self.default = default or {"labels": []}

    def ask(self, prompt, images=(), **kw):
        obj = self.responses.pop(0) if self.responses else self.default
        return obj if isinstance(obj, str) else json.dumps(obj)

    def ask_json(self, prompt, images=(), **kw):
        return extract_json(self.ask(prompt, images))


def apply_labels(raw, response):
    """B: choose reliability and association among candidates; cannot modify pixels."""
    byid = {f["id"]: f for f in raw["factors"] if f["role"] == "candidate"}
    labels = response["labels"]
    seen = set()
    for a in labels:
        i = a["factor_id"]
        if i not in byid or i in seen:
            raise ValueError("unknown/duplicate factor")
        seen.add(i)
        f = byid[i]
        conf = float(a["confidence"])
        if not 0 <= conf <= 1:
            raise ValueError("confidence range")
        if a["visibility"] not in ["visible", "partial", "occluded", "unknown"]:
            raise ValueError("visibility")
        if a["visibility"] in ["occluded", "unknown"]:
            f["role"] = "excluded"
        k = a.get("alternative")
        if k is not None:
            if not isinstance(k, int) or k < 0 or k >= len(f.get("alternatives", [])):
                raise ValueError("bad alternative")
            old = {j: f[j] for j in f["alternatives"][k]}
            f.update(f["alternatives"][k])
            f["alternatives"][k] = old
        f["confidence"] = conf
        f["visibility"] = a["visibility"]
    if seen != set(byid):
        raise ValueError("label every candidate explicitly")
    return raw


def label_prompt(raw, view_ids):
    candidates = [f for f in raw["factors"] if f["role"] == "candidate"]
    return ("You are inspecting indoor photographs of the same room. Image order corresponds to view IDs "
            f"{view_ids}. For each candidate observation decide whether its silhouette is fully visible, "
            "partially visible, occluded, or unknown, and how reliable the mask is (0-1). "
            "Do not invent hidden endpoints and do not change any pixel value. "
            'Return only JSON {"labels":[{"factor_id":...,"visibility":"visible|partial|occluded|unknown",'
            '"confidence":0.0,"alternative":null}]} with exactly one entry per candidate.\n'
            + json.dumps({"objects": [{"id": o["id"], "category": o.get("category")} for o in raw["objects"]],
                          "candidates": [{"factor_id": f["id"], "view": f.get("view"),
                                          "object": f.get("object")} for f in candidates]}))


def label_inputs(raw, root):
    """Build the B prompt and image list from candidate evidence."""
    views = [v for v in raw["views"]
             if v.get("role", "candidate") == "candidate"
             and any(f.get("view") == v["id"] and f["role"] == "candidate" for f in raw["factors"])]
    images = [str(Path(root) / v["image"]) for v in views]
    return label_prompt(raw, [v["id"] for v in views]), images


def label_scene(model, raw, root):
    """Label candidate factors from images only; guard/test factors are not exposed."""
    prompt, images = label_inputs(raw, root)
    return apply_labels(raw, model.ask_json(prompt, images))


def repair_proposer(model, images, render_fn=None):
    def propose(diagnostics, state=None, choices=None, ids=None):
        active_images = render_fn(state, choices, ids) if render_fn else images
        r = model.ask_json("Rank discrete repairs only. Do not change observation values or remove evidence. "
                           'Return JSON {"actions":[["factor_id", 0]]} with zero-based alternative indexes.\n'
                           + json.dumps(diagnostics), active_images)
        return [(a[0], int(a[1])) for a in r["actions"]]
    return propose
