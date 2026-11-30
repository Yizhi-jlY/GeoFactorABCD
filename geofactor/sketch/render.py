"""Deterministic transparent layer and exact alpha composite. No image editing of source."""
import numpy as np
from PIL import Image,ImageDraw
from xml.etree.ElementTree import Element,SubElement,tostring
from .contract import validate

COLORS={"length":(255,70,70),"width":(65,210,255),"height":(255,210,45)}
def layer(doc,stroke=3,labels=False):
    validate(doc); im=Image.new("RGBA",(doc["width"],doc["height"]),(0,0,0,0)); d=ImageDraw.Draw(im)
    for obj in doc["objects"]:
        for edge in obj["edges"]:
            if edge["visibility"] in ("visible","partial"):
                a,b=edge["segment"]; color=COLORS[edge["axis"]]+(255,)
                d.line([tuple(a),tuple(b)],fill=color,width=stroke)
        for p in obj["points"]:
            if p["visibility"]!="visible": continue
            x,y=p["xy"]; r=stroke+1
            d.ellipse((x-r,y-r,x+r,y+r),fill=(255,255,255,255),outline=(30,30,30,255),width=1)
            if labels: d.text((x+4,y+4),f'{obj["id"]}:{p["corner"]}',fill=(0,255,150,255))
    return im

def composite(image,overlay):
    src=image.convert("RGBA")
    if src.size!=overlay.size or overlay.mode!="RGBA": raise ValueError("RGBA same-size layer required")
    return Image.alpha_composite(src,overlay)
def preserve_metrics(raw,annotated,planned_mask):
    a=np.asarray(raw.convert("RGB"),dtype=np.int16); b=np.asarray(annotated.convert("RGB"),dtype=np.int16)
    if a.shape!=b.shape or planned_mask.shape!=a.shape[:2]: raise ValueError("size mismatch")
    d=np.abs(a-b); off=~planned_mask.astype(bool)
    return {"off_mark_mae":float(d[off].mean()) if off.any() else None,
            "off_mark_changed_fraction":float((d[off]>0).any(axis=1).mean()) if off.any() else None,
            "marked_fraction":float(np.mean(planned_mask))}
def svg(doc,stroke=3):
    validate(doc); root=Element("svg",xmlns="http://www.w3.org/2000/svg",width=str(doc["width"]),height=str(doc["height"]),viewBox=f'0 0 {doc["width"]} {doc["height"]}')
    for o in doc["objects"]:
        for e in o["edges"]:
            if e["visibility"] not in ("visible","partial"):continue
            (a,b),(c,d)=e["segment"]; color='#%02x%02x%02x'%COLORS[e["axis"]]
            SubElement(root,"line",x1=str(a),y1=str(b),x2=str(c),y2=str(d),stroke=color,**{"stroke-width":str(stroke)})
        for p in o["points"]:
            if p["visibility"]=="visible":
                SubElement(root,"circle",cx=str(p["xy"][0]),cy=str(p["xy"][1]),r=str(stroke+1),fill="white",stroke="black")
    return tostring(root,encoding="unicode")
