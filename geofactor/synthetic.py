"""Small generated inverse problem with injected association error (not benchmark)."""
import numpy as np
from .geometry import cuboid,look_at,camera_project
def make(cfg):
    rng=np.random.default_rng(cfg["seed"])
    true=[np.r_[[-.9,0,.55],np.log([1.4,.85,1.1]),.1],
          np.r_[[1.1,.4,.8],np.log([.85,.65,1.6]),-.2]]
    names=["desk","cabinet"]; K=[850.,850.,640.,480.]
    poses=[look_at(np.array(c),np.array([0,0,.6])) for c in [[0,-4,2],[3,-3,2.2],[-3,-2.5,1.7],[.5,3.6,2.2]]]
    factors=[]; n=0
    def add(kind,value,sigma,role,**kw):
        nonlocal n
        n+=1; factors.append({"id":f"f{n:03d}","kind":kind,"value":np.asarray(value).tolist(),
                              "sigma":sigma,"role":role,"confidence":1.,"source_class":"measurement",**kw})
    views=[]
    for i,pose in enumerate(poses):
        vi=f"v{i}"; noisy=pose+rng.normal(0,[.045]*3+[.025]*3)
        views.append({"id":vi,"pose":noisy.tolist(),"K":K})
        # Synthetic calibrated position measurement, with physically correct sigma.
        add("camera",noisy,[cfg["camera_prior_sigma_m"]]*3+[cfg["camera_prior_sigma_rad"]]*3,"mandatory",view=vi)
    objs=[]
    for j,q in enumerate(true):
        oi=f"o{j}"; q0=q+rng.normal(0,[.17]*3+[.23]*3+[.13])
        objs.append({"id":oi,"category":names[j],"q":q0.tolist()})
        add("floor",0.,.015,"mandatory",object=oi)
        pts=cuboid(q)
        # actual measured metric footprint; only two bottom vertices, no height
        add("plan_point",pts[[0,6],:2]+rng.normal(0,cfg["plan_sigma_m"],(2,2)),
            cfg["plan_sigma_m"],"mandatory",object=oi,corners=[0,6])
        for i,pose in enumerate(poses):
            # Assumed observed corner IDs (not pixel-visible renderer): synthetic unit test.
            corners=[0,1,2,3,4,5,6,7] if i!=0 else [0,1,4,5]
            uv,_=camera_project(pts[corners],pose,K)
            uv+=rng.normal(0,cfg["pixel_sigma"],uv.shape)
            role="test" if i==3 else ("guard" if i==2 else "candidate")
            for k,xy in zip(corners,uv):
                wrong=(j==0 and i==1 and k==7)
                add("pixel",[xy.tolist()],cfg["pixel_sigma"],role,object=oi,view=f"v{i}",
                    corners=[6 if wrong else k],alternatives=[{"corners":[k]}] if wrong else [])
    return {"scene_id":"synthetic-p0","objects":objs,"views":views,"factors":factors,
            "gt":[{"id":f"o{i}","size_m":np.exp(q[3:6]).tolist()} for i,q in enumerate(true)],
            "note":"Oracle-marked synthetic points and camera priors; not real inference performance."}
