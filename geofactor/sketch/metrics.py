"""D metrics: correct semantic matches, missing predictions and spurious predictions."""
import numpy as np
from .contract import AXIS, validate


def renderer_reference(raw, view_id):
    """Convert renderer labels to the D contract using evaluation-only track IDs."""
    source = (raw.get("gt_views") or {}).get(view_id)
    if source is None or "coordinate_system" in source:
        return source
    width, height = source["size"]
    by_world_id = {obj["id"]: obj for obj in source["objects"]}
    associations = {obj["id"]: obj.get("gt_id", obj["id"]) for obj in raw.get("gt", [])}
    objects = []
    for track in raw["objects"]:
        oid = track["id"]
        world = by_world_id.get(associations.get(oid, oid), {})
        points = []
        visible_xy = {}
        for point in world.get("points", []):
            xy = point["xy"]
            visible = point["visible"] and xy is not None and 0 <= xy[0] < width and 0 <= xy[1] < height
            if visible:
                xy = [min(xy[0], width - 1), min(xy[1], height - 1)]
                visible_xy[point["corner"]] = xy
            points.append({"corner": point["corner"], "xy": xy if visible else None,
                           "visibility": "visible" if visible else "occluded", "confidence": 1.0})
        edges = []
        for edge in world.get("edges", []):
            a, b = edge["corners"]
            if edge["visible"] and a in visible_xy and b in visible_xy:
                segment = [visible_xy[a], visible_xy[b]]
                if np.linalg.norm(np.subtract(*segment)) >= 2:
                    edges.append({"corners": [a, b], "axis": AXIS[a ^ b], "segment": segment,
                                  "visibility": "visible", "confidence": 1.0})
        objects.append({"id": oid, "points": points, "edges": edges})
    return {"view_id": view_id, "width": width, "height": height,
            "coordinate_system": "original_pixel_xy", "objects": objects}


def _items(d,key):
    return {(o["id"], (a["corner"] if key=="points" else tuple(a["corners"]))):a for o in d["objects"] for a in o[key]}
def evaluate(pred,gt,pck_px=5.):
    validate(gt); validate(pred,{o["id"] for o in gt["objects"]},gt["view_id"])
    if (pred["width"],pred["height"])!=(gt["width"],gt["height"]): raise ValueError("canvas mismatch")
    ps,gs=_items(pred,"points"),_items(gt,"points")
    def vis(a):return a["visibility"]=="visible"
    p={k:a for k,a in ps.items() if vis(a)}
    g={k:a for k,a in gs.items() if vis(a)}
    matched=p.keys()&g.keys()
    err=[float(np.linalg.norm(np.array(p[k]["xy"])-g[k]["xy"])) for k in sorted(matched)]
    correct=sum(e<=pck_px for e in err)
    pe,ge=_items(pred,"edges"),_items(gt,"edges")
    pe={k:a for k,a in pe.items() if a["segment"] is not None}; ge={k:a for k,a in ge.items() if a["segment"] is not None}
    line_err=[]; edge_ok=0
    for k in pe.keys()&ge.keys():
        a,b=np.array(pe[k]["segment"]),np.array(ge[k]["segment"])
        e=min(np.linalg.norm(a-b,axis=1).mean(),np.linalg.norm(a-b[::-1],axis=1).mean())
        line_err.append(float(e)); edge_ok+=e<=pck_px
    return {"n_gt_visible":len(g),"n_pred_visible":len(p),"matched":len(matched),
            "point_mae_px":float(np.mean(err)) if err else None,
            "pck_recall_all_gt":correct/len(g) if g else None,"pck_precision":correct/len(p) if p else None,
            "false_visible":len(p.keys()-g.keys()),"missing_visible":len(g.keys()-p.keys()),
            "edge_n_gt":len(ge),"edge_n_pred":len(pe),
            "edge_endpoint_mae_px":float(np.mean(line_err)) if line_err else None,
            "edge_recall":edge_ok/len(ge) if ge else None,"edge_precision":edge_ok/len(pe) if pe else None}
