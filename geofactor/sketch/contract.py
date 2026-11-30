"""D: strict vector annotation contract. Original-image pixels, cuboid corner IDs.
Predicted points are hypotheses, not new independent measurements.
"""
import math
from ..assemble import EDGES

VIS = ("visible","partial","occluded","unknown","out_of_frame")
AXIS = {4:"length",2:"width",1:"height"}
def unit_to_pixel(xy,w,h):
    return [float(xy[0])*(w-1)/999.,float(xy[1])*(h-1)/999.]
def pixel_to_unit(xy,w,h):
    return [int(round(float(xy[0])*999/(w-1))),int(round(float(xy[1])*999/(h-1)))]
def _xy(a,w,h):
    return (isinstance(a,list) and len(a)==2 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in a)
            and 0<=a[0]<=w-1 and 0<=a[1]<=h-1)
def validate(doc,objects=None,view=None):
    """Return doc or raise; no dynamic SVG code and no fabricated auto-correction."""
    w,h=doc["width"],doc["height"]
    if not isinstance(w,int) or not isinstance(h,int) or min(w,h)<2: raise ValueError("invalid canvas")
    if doc.get("coordinate_system")!="original_pixel_xy": raise ValueError("original pixel coordinate required")
    if not isinstance(doc["view_id"],str) or (view is not None and doc["view_id"]!=view): raise ValueError("wrong view")
    seen=set()
    for obj in doc["objects"]:
        oid=obj["id"]
        if not isinstance(oid,str) or oid in seen or (objects is not None and oid not in objects): raise ValueError("unknown/duplicate object")
        seen.add(oid)
        for key in ("points","edges"):
            ids=set()
            for a in obj[key]:
                v=a["visibility"]; conf=a["confidence"]
                if v not in VIS or not isinstance(conf,(int,float)) or not math.isfinite(conf) or not 0<=conf<=1: raise ValueError("visibility/confidence")
                if key=="points":
                    k=a["corner"]
                    if type(k) is not int or k not in range(8) or k in ids: raise ValueError("corner Id")
                    ids.add(k)
                    if v=="visible":
                        if not _xy(a["xy"],w,h): raise ValueError("visible point coordinate")
                    elif a.get("xy") is not None: raise ValueError("nonvisible point has coordinate; use hypothesis separate")
                else:
                    k=tuple(a["corners"])
                    if k not in EDGES or k in ids or a["axis"]!=AXIS[k[0]^k[1]]: raise ValueError("wrong/duplicate edge semantic")
                    ids.add(k)
                    seg=a.get("segment")
                    if v in ("visible","partial"):
                        if not isinstance(seg,list) or len(seg)!=2 or not all(_xy(p,w,h) for p in seg): raise ValueError("invalid visible segment")
                        if math.dist(*seg)<2: raise ValueError("short segment")
                    elif seg is not None: raise ValueError("nonvisible edge segment")
    return doc

def minimal_prompt(view_id,w,h,objects,*,points_only=False):
    # Fixed corner convention for all views, do not invent unseen points.
    if points_only:
        geometry = ('For each object return only confidently identified visible corners. '
                    'Omit uncertain or hidden corners and use an empty edges array. ')
        edges = '[]'
    else:
        geometry = ('For each object return visible geometric corners and edges '
                    '(only visible portion for partially occluded edge). '
                    'For hidden points/edges use null and visibility occluded/unknown/out_of_frame. ')
        edges = ('[{"corners":[0,1],"axis":"height","segment":[[x1,y1],[x2,y2]],'
                 '"visibility":"partial","confidence":0.8}]')
    return (f"Annotate scene view {view_id}, original image {w}x{h}. Coordinate x right, y down; original pixels, not resized. "
      "Object IDs below are allowed. Corner index = 4*x_side + 2*y_side + z_side, low=0 high=1 in canonical object frame; "
      "if side orientation uncertain mark unknown. Axis: bit4 length, bit2 width, bit1 height. "
      + geometry + "Confidence from 0 to 1. No metric values. Return JSON only, schema "
      '{"view_id":"...","width":W,"height":H,"coordinate_system":"original_pixel_xy","objects":[{"id":"...","points":'
      '[{"corner":0,"xy":[x,y],"visibility":"visible","confidence":0.8}],"edges":'
      + edges + '}]}. Allowed objects: ' + str(objects))
