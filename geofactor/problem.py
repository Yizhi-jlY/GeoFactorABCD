"""JSON contract; all factors have source, sigma, confidence, and immutable observation."""
from dataclasses import dataclass
import json
import numpy as np
from .geometry import cuboid,camera_project,similarity_2d

@dataclass
class Problem:
    raw: dict
    def __post_init__(self):
        self.objects=list(self.raw["objects"]); self.views=list(self.raw["views"])
        self.oi={o["id"]:7*i for i,o in enumerate(self.objects)}
        self.vi={v["id"]:7*len(self.objects)+6*i for i,v in enumerate(self.views)}
        self.pi=7*len(self.objects)+6*len(self.views)
        self.x0=np.array([a for o in self.objects for a in o["q"]]+
            [a for v in self.views for a in v["pose"]]+self.raw.get("plan_transform",[]),float)
        self.target=np.array([self.oi[o["id"]]+j for o in self.objects for j in (3,4,5)])
        self.factors=list(self.raw["factors"])
        self.byid={f["id"]:f for f in self.factors}
        if len(self.byid)!=len(self.factors): raise ValueError("duplicate factor id")
        self.viewinfo={v["id"]:v for v in self.views}
    def q(self,x,obj):
        j=self.oi[obj]; return x[j:j+7]
    def pose(self,x,view):
        j=self.vi[view]; return x[j:j+6]
    def residual(self,x,f,choice=None):
        kind=f["kind"]; value=np.asarray(f["value"],float)
        # choice swaps object or corner association, never observed image values.
        a={**f,**(choice or {})}
        if kind in ("pixel","line","silhouette","points","plan_point","plan_center","floor","size","size_prior","center"):
            q=self.q(x,a["object"])
            pts=cuboid(q)
        if kind in ("pixel","line","silhouette"):
            v=self.viewinfo[a["view"]]
            if kind=="silhouette":
                from .silhouette import project_silhouette,signed_distance
                poly=project_silhouette(q,v)
                r=signed_distance(value,poly)
                # "cover": a segmenter mask is conservative (inside the true silhouette), so
                # only points OUTSIDE the projected polygon are penalised. This removes the
                # systematic shrink bias of the two-sided residual.
                if f.get("mode")=="cover":
                    r=np.maximum(r,0.0)
                return np.asarray(r).ravel()/np.asarray(f["sigma"])
            uv,z=camera_project(pts[np.asarray(a["corners"],int)],self.pose(x,a["view"]),v["K"],v.get("distortion",[0,0]))
            if kind=="pixel":
                r=(uv-value).ravel()
            else:
                # observed line ax+by+c=0; normal normalized in pixels
                line=value/np.linalg.norm(value[:2])
                r=uv@line[:2]+line[2]
            r=np.r_[r, np.maximum(.03-z,0)*1000]
        elif kind=="points":
            # observed surface points must lie on/inside the box (outside distance only)
            c,sn=np.cos(q[6]),np.sin(q[6])
            R=np.array([[c,sn,0],[-sn,c,0],[0,0,1.]])
            local=(value-q[:3])@R.T
            half=np.exp(q[3:6])/2
            out=np.maximum(np.abs(local)-half,0)
            r=np.linalg.norm(out,axis=1)
            return r/np.asarray(f["sigma"])
        elif kind=="plan_point":
            predicted=pts[np.asarray(a["corners"],int),:2]
            if f.get("plan_pixels",False):
                s,th,tx,ty=x[self.pi:self.pi+4]
                value=similarity_2d(value,s,th,np.array([tx,ty]))
            r=(predicted-value).ravel()
        elif kind=="plan_center":
            r=q[:2]-value
        elif kind=="floor":
            r=np.array([q[2]-np.exp(q[5])/2-value.item()])
        elif kind=="size":
            # size anchors/prior in log-meters; individually observed axes
            r=q[np.asarray(a.get("axes",[0,1,2]))+3]-value
        elif kind=="size_prior":
            # depth-box prior in log-meters (source_class=prior, never counted as observation)
            r=q[np.asarray(a.get("axes",[0,1,2]))+3]-value
        elif kind=="center":
            r=q[:3]-value
        elif kind=="camera":
            r=self.pose(x,a["view"])-value
        elif kind=="plan_scale":
            r=np.array([x[self.pi]-value.item()])
        else:
            raise ValueError(f"unsupported factor kind: {kind}")
        return np.asarray(r).ravel()/np.asarray(f["sigma"])
    def bounds(self):
        lo=np.full(len(self.x0),-np.inf); hi=-lo
        for j in self.oi.values():
            lo[j+3:j+6]=np.log(.05); hi[j+3:j+6]=np.log(15.)
        if len(self.x0)>self.pi:
            lo[self.pi],hi[self.pi]=-12,8
        return lo,hi
    def export(self,x):
        return [{"id":o["id"],"category":o.get("category","unknown"),
                 "center_m":self.q(x,o["id"])[:3].tolist(),
                 "size_m":np.exp(self.q(x,o["id"])[3:6]).tolist(),
                 "yaw_rad":float(self.q(x,o["id"])[6])} for o in self.objects]

def load(path):
    with open(path,encoding="utf8") as f: return Problem(json.load(f))
