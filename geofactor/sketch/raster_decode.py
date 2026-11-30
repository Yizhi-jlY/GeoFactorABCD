"""RGBA generator baseline decoder. Discrete palette pixels -> segment hypotheses.
Does not infer object identity or hidden geometry; separate association needed.
"""
import numpy as np
from scipy.ndimage import label
from .render import COLORS
def decode_rgba(image,tolerance=65.,alpha_min=80,min_pixels=12):
    if image.mode!="RGBA": raise ValueError("grounded alpha channel required, no fake RGB->RGBA")
    a=np.asarray(image,dtype=float); rgb=a[:,:,:3]; out=[]
    for axis,c in COLORS.items():
        m=(np.linalg.norm(rgb-np.array(c),axis=2)<=tolerance)&(a[:,:,3]>=alpha_min)
        labels,n=label(m,structure=np.ones((3,3),int))
        for j in range(1,n+1):
            y,x=np.where(labels==j)
            if len(y)<min_pixels: continue
            points=np.c_[x,y]; center=points.mean(0); U,S,Vt=np.linalg.svd(points-center,full_matrices=False)
            if S[0]/max(S[1],1e-9)<3: continue # avoid blobs
            d=Vt[0]; t=(points-center)@d; a0=center+d*t.min(); a1=center+d*t.max()
            out.append({"axis":axis,"segment":[a0.tolist(),a1.tolist()],"pixel_count":len(y),
                        "identity":None,"source_class":"proposal"})
    return out
