"""Qwen-driven D annotator: emits the strict vector contract, then compiles to factors."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

from .contract import validate, minimal_prompt
from .compile import factors


def _normalise(doc, view_id, w, h):
    """Repair only *format* issues (view id / canvas); never invent geometry."""
    if not isinstance(doc, dict):
        raise ValueError("D response is not an object")
    doc.setdefault("view_id", view_id)
    doc["view_id"] = view_id
    doc["width"] = int(w)
    doc["height"] = int(h)
    doc["coordinate_system"] = "original_pixel_xy"
    for obj in doc.get("objects", []):
        for p in obj.get("points", []):
            if p.get("visibility") == "visible" and p.get("xy") is not None:
                x, y = p["xy"]
                p["xy"] = [float(np.clip(x, 0, w - 1)), float(np.clip(y, 0, h - 1))]
        for e in obj.get("edges", []):
            seg = e.get("segment")
            if seg is not None:
                e["segment"] = [[float(np.clip(a, 0, w - 1)), float(np.clip(b, 0, h - 1))] for a, b in seg]
    return doc


def predict_view(model, image_path, view_id=None, objects=None, max_attempts=2):
    with Image.open(image_path) as im:
        w, h = im.size
    vid = view_id or Path(image_path).stem
    prompt = minimal_prompt(vid, w, h, objects or {})
    last = None
    for _ in range(max_attempts):
        try:
            doc = model.ask_json(prompt, [str(image_path)])
            return validate(_normalise(doc, vid, w, h), objects=objects, view=vid)
        except Exception as e:  # noqa: BLE001 - retried once with a stricter reminder
            last = e
            prompt = prompt + "\nYour previous reply violated the schema. Reply with valid JSON only."
    raise ValueError(f"D annotation failed for {vid}: {last}")


def annotate_scene(model, raw, root, views=None, verified=False, **kw):
    """Return candidate factors produced from D annotations (guard/test views excluded)."""
    root = Path(root)
    view_ids = views or [v["id"] for v in raw["views"] if v.get("role") == "candidate"]
    objs = {o["id"] for o in raw["objects"]}
    out, docs, errors = [], {}, {}
    for vid in view_ids:
        v = next(v for v in raw["views"] if v["id"] == vid)
        try:
            doc = predict_view(model, root / v["image"], vid, objs)
        except Exception as e:  # noqa: BLE001
            errors[vid] = f"{type(e).__name__}: {e}"
            continue
        docs[vid] = doc
        out.extend(factors(doc, Image.open(root / v["image"]), verified=verified, **kw))
    return out, docs, errors
