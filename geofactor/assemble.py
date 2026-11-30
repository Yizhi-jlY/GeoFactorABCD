"""Build candidate line factors from matched masks/lines and initial boxes.
Masks/instance ids and calibrated initial cameras are a manifest input, not oracle.
"""
import numpy as np
from .geometry import cuboid,camera_project
EDGES=[(i,j) for i in range(8) for j in range(i+1,8) if (i^j) in (1,2,4)]
def line_candidates(q,view,segments,mask,topk=3,min_overlap=.35):
    uv,z=camera_project(cuboid(q),np.asarray(view["pose"]),view["K"],view.get("distortion",[0,0]))
    H,W=mask.shape; out=[]
    for seg in np.asarray(segments).reshape(-1,4):
        a,b=seg[:2],seg[2:]; points=np.linspace(a,b,20)
        xy=np.rint(points).astype(int)
        inside=(xy[:,0]>=0)&(xy[:,0]<W)&(xy[:,1]>=0)&(xy[:,1]<H)
        frac=0 if not inside.any() else float(mask[xy[inside,1],xy[inside,0]].sum()/len(xy))
        if frac<min_overlap or np.linalg.norm(a-b)<8: continue
        line=np.cross(np.r_[a,1.],np.r_[b,1.]); line=line/np.linalg.norm(line[:2])
        scored=[]
        for i,j in EDGES:
            if min(z[i],z[j])<=.03: continue
            # line distance and orientation (infinite line alone is ambiguous).
            v=uv[j]-uv[i]; u=b-a
            if np.linalg.norm(v)<2: continue
            angle=1-abs(float(v@u)/(np.linalg.norm(v)*np.linalg.norm(u)))
            dist=np.abs(uv[[i,j]]@line[:2]+line[2]).mean()
            scored.append((dist+40*angle,[i,j]))
        if scored:
            ranked=sorted(scored)[:topk]
            out.append({"value":line.tolist(),"corners":ranked[0][1],
                        "alternatives":[{"corners":e} for _,e in ranked[1:]],"mask_overlap":frac})
    return out
