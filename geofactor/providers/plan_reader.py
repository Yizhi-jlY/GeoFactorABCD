"""Read metric dimensions off a floorplan with Qwen-VL (semantic evidence for A/B)."""
import json
import re
import numpy as np

PROMPT = ("This is a residential floorplan drawn to scale. Read the printed dimension numbers "
          "(they are in millimetres). Also locate the room's outer wall rectangle in pixels. "
          'Return only JSON: {"room_width_mm": <number|null>, "room_depth_mm": <number|null>, '
          '"door_width_mm": <number|null>, "wall_bbox_px": [x0,y0,x1,y1] , "confidence": 0.0}')


def read_plan(model, image_path):
    out = model.ask_json(PROMPT, [image_path])
    w_mm = out.get("room_width_mm")
    bbox = out.get("wall_bbox_px")
    px_per_m = None
    if w_mm and bbox and len(bbox) == 4:
        px = abs(float(bbox[2]) - float(bbox[0]))
        if px > 20 and float(w_mm) > 500:
            px_per_m = px / (float(w_mm) / 1000.0)
    return {"px_per_m": px_per_m, "raw": out, "confidence": out.get("confidence"),
            "source": "qwen_plan_reader" if px_per_m else "unreadable"}
