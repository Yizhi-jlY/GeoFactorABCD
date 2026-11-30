"""Predict D annotations and compile candidate factors from original pixels."""

from pathlib import Path

from PIL import Image

from .contract import minimal_prompt, validate
from .compile import factors


def predict_view(model, image_path, view_id=None, objects=None, max_attempts=2, *, points_only=False):
    with Image.open(image_path) as image:
        width, height = image.size
    vid = view_id or Path(image_path).stem
    prompt = minimal_prompt(vid, width, height, objects or {}, points_only=points_only)
    last = None
    for _ in range(max_attempts):
        try:
            doc = validate(model.ask_json(prompt, [str(image_path)], retries=0), objects=objects, view=vid)
            if (doc["width"], doc["height"]) != (width, height):
                raise ValueError("canvas does not match original image")
            return doc
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            last = exc
            prompt = (prompt + "\nYour previous reply violated the schema. "
                      "Use the exact image dimensions and keep all coordinates inside the canvas.")
    raise ValueError(f"D annotation failed for {vid}: {last}")


def annotate_scene(model, raw, root, views=None, verified=False, **kw):
    """Return candidate factors, valid documents and per-view contract errors."""
    root = Path(root)
    candidates = {v["id"]: v for v in raw["views"] if v.get("role") == "candidate"}
    view_ids = list(candidates) if views is None else views
    objs = {o["id"]: o.get("category") for o in raw["objects"]}
    out, docs, errors = [], {}, {}
    for vid in view_ids:
        if vid not in candidates:
            raise ValueError(f"not a candidate view: {vid}")
        image_path = root / candidates[vid]["image"]
        try:
            doc = predict_view(model, image_path, vid, objs, points_only=kw.get("mode") == "points")
        except ValueError as exc:
            errors[vid] = f"{type(exc).__name__}: {exc}"
            continue
        docs[vid] = doc
        with Image.open(image_path) as image:
            out.extend(factors(doc, image, verified=verified, **kw))
    return out, docs, errors
