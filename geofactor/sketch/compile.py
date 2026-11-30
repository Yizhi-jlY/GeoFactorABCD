"""D -> immutable candidate factors consumed by A/B/C. No guard/test leakage."""
import numpy as np
from .contract import validate
from ..assemble import EDGES

def gradient_distance(image,quantile=.86):
    """Cheap independent raw-pixel verifier (not semantic correctness)."""
    from scipy.ndimage import sobel,distance_transform_edt
    a=np.asarray(image.convert("RGB"),float)
    mag=np.sqrt(sum((sobel(a[:,:,i],axis=j)/8)**2 for i in range(3) for j in range(2)))
    thr=max(5.,float(np.quantile(mag,quantile)))
    edges=mag>=thr
    return distance_transform_edt(~edges) if edges.any() else np.full(mag.shape,np.inf)
def support(distance,xy,threshold):
    xy=np.rint(np.asarray(xy)).astype(int); x=xy[:,0]; y=xy[:,1]
    return float(np.mean(distance[y,x]<=threshold))
def factors(doc,image,*,mode="points",sigma_px=3.,min_support=.6,threshold_px=4.,verified=False):
    validate(doc)
    if image.size!=(doc["width"],doc["height"]): raise ValueError("image/document size mismatch")
    if mode not in ("points","lines"): raise ValueError("choose one measurement family to avoid shared-pixel double counting")
    dist=gradient_distance(image) if verified else None; out=[]
    for o in doc["objects"]:
        oid=o["id"]; vid=doc["view_id"]
        if mode=="points":
            rows=[(p["corner"],p["xy"],p) for p in o["points"] if p["visibility"]=="visible"]
        else:
            rows=[(tuple(e["corners"]),e["segment"],e) for e in o["edges"] if e["visibility"] in ("visible","partial")]
        for k,xy,a in rows:
            samples=np.asarray([xy]) if mode=="points" else np.linspace(*xy,20)
            s=support(dist,samples,threshold_px) if verified else None
            if verified and s<min_support: continue
            # Passing pixel verifier is not independent ground truth; don't double count proposal as measurement.
            kind="pixel" if mode=="points" else "line"; ks=[k] if mode=="points" else list(k)
            if mode=="points": value=[xy]
            else:
                line=np.cross([*xy[0],1],[*xy[1],1]); value=(line/np.linalg.norm(line[:2])).tolist()
            # Alternatives defined by all other canonical vertices or same-axis edges, not GT.
            alts=[{"corners":[i]} for i in range(8) if i!=k] if mode=="points" else [
                {"corners":list(e)} for e in EDGES if e!=k and (e[0]^e[1])==(k[0]^k[1])]
            out.append({"id":f"D:{vid}:{oid}:{kind}:{'-'.join(map(str,ks))}","view":vid,"object":oid,"kind":kind,
                  "corners":ks,"value":value,"sigma":sigma_px,"confidence":a["confidence"],
                  "role":"candidate","source_class":"proposal","provenance":"D_predicted_annotation",
                  "pixel_support":s,"cost":1,"alternatives":alts})
    return out

def assemble(scene,docs,image_root,**kw):
    """Keep only original non-image candidate factors, retain guard/test. No source/GT overwritten."""
    import copy
    from pathlib import Path
    from PIL import Image
    out=copy.deepcopy(scene); views={v["id"]:v for v in out["views"]}; objs={o["id"] for o in out["objects"]}
    withheld={f["view"] for f in out["factors"] if f["role"] in ("guard","test") and f["kind"] in ("pixel","line")}
    withheld.update(v["id"] for v in out["views"] if v.get("role") in ("guard","test"))
    out["factors"]=[f for f in out["factors"] if f["role"]!="candidate" or f["kind"] not in ("pixel","line")]
    seen=set()
    for doc in docs:
        vid=doc["view_id"]
        if vid in withheld or vid in seen or vid not in views: raise ValueError("withheld/duplicate/unknown view")
        seen.add(vid); validate(doc,objs,vid)
        with Image.open(Path(image_root)/views[vid]["image"]) as image:
            out["factors"].extend(factors(doc,image,**kw))
    return out
