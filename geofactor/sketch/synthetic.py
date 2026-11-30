"""Procedural cuboid renderer for software checks, not photorealistic benchmark.
Exact ideal-pinhole rasterization & per-point/visible-edge ground truth (no distortion here).
"""
import json,copy
from pathlib import Path
import numpy as np
from PIL import Image
from ..geometry import cuboid,look_at,camera_project
from ..assemble import EDGES
from .contract import AXIS,validate
FACES=[[i for i in range(8) if (i&bit)==s] for bit in (4,2,1) for s in (0,bit)]
# face order cyclic (input list indexes binary-product, reorder)
FACES=[ [f[0],f[1],f[3],f[2]] for f in FACES]
def project_render(qs,pose,K,w,h):
    """Rasterize triangular faces with inverse-depth interpolation."""
    yy,xx=np.mgrid[:h,:w]
    rgb=np.empty((h,w,3),np.uint8); rgb[:]=[194,188,175]
    rgb[yy>int(h*.65)]=[163,150,134]
    depth=np.full((h,w),np.inf); inst=np.full((h,w),-1,np.int16)
    base=np.array([[86,140,166],[173,106,75],[113,156,102]])
    uvs=[]; zs=[]
    for oi,q in enumerate(qs):
        uv,z=camera_project(cuboid(q),pose,K); uvs.append(uv); zs.append(z)
        for fi,f in enumerate(FACES):
            for ids in ([f[0],f[1],f[2]],[f[0],f[2],f[3]]):
                a,b,c=uv[ids]; dz=z[ids]
                if min(dz)<=0:continue
                lo=np.maximum(np.floor(np.min([a,b,c],axis=0)).astype(int),0)
                hi=np.minimum(np.ceil(np.max([a,b,c],axis=0)).astype(int),[w-1,h-1])
                if np.any(hi<lo): continue
                X,Y=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1))
                try: inv=np.linalg.inv(np.stack([b-a,c-a],axis=1))
                except np.linalg.LinAlgError:continue
                bary=(np.stack([X-a[0],Y-a[1]],axis=-1)@inv.T)
                s,t=bary[...,0],bary[...,1]; u=1-s-t
                inside=(s>=-1e-7)&(t>=-1e-7)&(u>=-1e-7)
                dep=1/np.maximum(u/dz[0]+s/dz[1]+t/dz[2],1e-9)
                sl=np.s_[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
                win=inside&(dep<depth[sl])
                depth[sl][win]=dep[win]; inst[sl][win]=oi
                # face shading & subtle texture, not semantic markings
                color=np.clip(base[oi%len(base)]*(.69+.065*fi),0,255)
                texture=2*np.sin(.15*X+.1*Y)
                rgb[sl][win]=np.clip(color+texture[win,None],0,255).astype(np.uint8)
    return Image.fromarray(rgb),depth,inst,uvs,zs

def visible(xy,z,depth,mask,oi,tolerance=.075):
    h,w=depth.shape; x,y=map(int,np.rint(xy))
    if not (0<=x<w and 0<=y<h and z>0):return False
    xs=slice(max(0,x-1),min(w,x+2)); ys=slice(max(0,y-1),min(h,y+2))
    # compare visible surface near subpixel query; silhouette pixel discretization allowed.
    sub=depth[ys,xs]; m=(mask[ys,xs]==oi)
    return bool(np.any(m&(np.abs(sub-z)<=tolerance)))

def labels(qs,pose,K,w,h,vid,depth,mask,uvs,zs):
    doc={"view_id":vid,"width":w,"height":h,"coordinate_system":"original_pixel_xy","objects":[]}
    for oi,q in enumerate(qs):
        X=cuboid(q); uv=uvs[oi]; z=zs[oi]
        obj={"id":f"o{oi}","points":[],"edges":[]}
        def inframe(p):return bool(0<=p[0]<=w-1 and 0<=p[1]<=h-1)
        for k,p in enumerate(uv):
            ok=inframe(p) and visible(p,z[k],depth,mask,oi)
            obj["points"].append({"corner":k,"visibility":"visible" if ok else ("occluded" if inframe(p) else "out_of_frame"),
                                  "xy":p.tolist() if ok else None,"confidence":1.})
        for i,j in EDGES:
            seg3=np.linspace(X[i],X[j],65); seg2,zz=camera_project(seg3,pose,K)
            good=np.array([inframe(p) and visible(p,d,depth,mask,oi) for p,d in zip(seg2,zz)])
            # Longest contiguous visible interval; never bridge occluded gap.
            groups=np.split(np.flatnonzero(good),np.where(np.diff(np.flatnonzero(good))!=1)[0]+1)
            run=max(groups,key=len)
            seg=seg2[[run[0],run[-1]]].tolist() if len(run)>=3 else None
            if seg is not None and np.linalg.norm(np.array(seg[0])-seg[1])<2:seg=None
            status=("visible" if len(run)>=63 else "partial") if seg else ("occluded" if any(inframe(p) for p in seg2) else "out_of_frame")
            obj["edges"].append({"corners":[i,j],"axis":AXIS[i^j],"visibility":status,"segment":seg,"confidence":1.})
        doc["objects"].append(obj)
    return validate(doc)

def make_scene(root,seed=42,split="test"):
    root=Path(root); root.mkdir(parents=True,exist_ok=False); rng=np.random.default_rng(seed)
    w,h=640,480; K=[520.,520.,319.5,239.5]
    dims=[np.array([1.25,.75,1.1])*rng.uniform(.85,1.15,3),
          np.array([.8,.64,1.65])*rng.uniform(.85,1.15,3)]
    qs=[np.r_[[-.72,0,dims[0][2]/2],np.log(dims[0]),.18],
        np.r_[[.85,.22,dims[1][2]/2],np.log(dims[1]),-.21]]
    centers=[[-.2,-4,1.6],[3,-2.8,1.9],[-3.2,-2.8,1.9],[.8,4.2,1.8]]
    poses=[look_at(np.asarray(c),np.array([0.,0.,.75])) for c in centers]
    raw={"scene_id":f"rendered-{split}-{seed}","split":split,"objects":[],"views":[],"factors":[],
         "gt":[{"id":f"o{i}","size_m":d.tolist()} for i,d in enumerate(dims)],
         "note":"Synthetic posed-diagnostic z-buffer cuboids. Labels are renderer-derived, not VLM outputs."}
    docs=[]
    for i,q in enumerate(qs):
        x0=q+rng.normal(0,[.08,.08,.05,.15,.15,.15,.08]); oid=f"o{i}"
        raw["objects"].append({"id":oid,"category":["cabinet","refrigerator"][i],"q":x0.tolist()})
        raw["factors"]+=[{"id":f"floor:{oid}","kind":"floor","object":oid,"role":"mandatory","value":0.,"sigma":.015,"source_class":"measurement","confidence":1.},
            {"id":f"plan:{oid}","kind":"plan_point","object":oid,"corners":[0,6],"value":(cuboid(q)[[0,6],:2]+rng.normal(0,.02,(2,2))).tolist(),
            "role":"mandatory","sigma":.025,"source_class":"measurement","confidence":1.}]
    for i,pose in enumerate(poses):
        vid=f"v{i}"; role=["candidate","candidate","guard","test"][i]
        rgb,depth,mask,uv,z=project_render(qs,pose,K,w,h)
        image=f"{vid}.png"; rgb.save(root/image)
        doc=labels(qs,pose,K,w,h,vid,depth,mask,uv,z); docs.append(doc)
        (root/f"{vid}_gt.json").write_text(json.dumps(doc,indent=2))
        p0=pose+rng.normal(0,[.02]*3+[.012]*3)
        raw["views"].append({"id":vid,"image":image,"pose":p0.tolist(),"K":K,"role":role})
        raw["factors"].append({"id":f"cam:{vid}","kind":"camera","view":vid,"role":"mandatory","value":p0.tolist(),
                               "sigma":[.04]*3+[.02]*3,"confidence":1.,"source_class":"measurement"})
        # independent guard/test labels from renderer, not exposed to D/B/C.
        if role!="candidate":
            for o in doc["objects"]:
                for p in o["points"]:
                    if p["visibility"]=="visible":
                        raw["factors"].append({"id":f"{role}:{vid}:{o['id']}:{p['corner']}","kind":"pixel","view":vid,
                            "object":o["id"],"value":[p["xy"]],"corners":[p["corner"]],"sigma":2.,"confidence":1.,
                            "source_class":"measurement","role":role})
    (root/"scene.json").write_text(json.dumps(raw,indent=2))
    if split in ("train","val"):
        (root/"calibration_gt.json").write_text(json.dumps({f"v{i}":{"pose":pose.tolist(),"K":K} for i,pose in enumerate(poses[:2])},indent=2))
    return raw,docs

def perturb(doc,seed,sigma=3.,corrupt=False):
    """Synthetic error injector; no model. All outputs valid, hidden coords stay null."""
    d=copy.deepcopy(doc); rng=np.random.default_rng(seed); w,h=d["width"],d["height"]
    def noisy(x):
        return np.clip(np.array(x)+rng.normal(0,sigma,(2,)),[0,0],[w-1,h-1]).tolist()
    for obj in d["objects"]:
        for p in obj["points"]:
            if p["xy"] is not None:
                p["xy"]=noisy(p["xy"]); p["confidence"]=.85
        if corrupt:
            a=[p for p in obj["points"] if p["xy"] is not None]
            if len(a)>=2: a[0]["xy"],a[1]["xy"]=a[1]["xy"],a[0]["xy"]
        for e in obj["edges"]:
            if e["segment"] is not None:
                seg=[noisy(x) for x in e["segment"]]
                if np.linalg.norm(np.array(seg[0])-seg[1])>=2:e["segment"]=seg
                e["confidence"]=.85
    return validate(d)
