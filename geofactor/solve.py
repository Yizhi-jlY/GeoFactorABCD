"""A: MAP/robust geometric fit; confidence is applied exactly once."""
import numpy as np
from scipy.optimize import least_squares

def weight(f,cfg):
    return np.clip(f.get("confidence",1.),cfg["confidence_floor"],1.)
def residual_vector(p,x,ids,cfg,choices=None):
    choices=choices or {}
    return np.concatenate([np.sqrt(weight(p.byid[i],cfg))*p.residual(x,p.byid[i],choices.get(i)) for i in ids])
def fit(p,ids,cfg,x0=None,choices=None):
    return least_squares(lambda x:residual_vector(p,x,ids,cfg,choices),
        p.x0 if x0 is None else x0,bounds=p.bounds(),loss="huber",
        f_scale=cfg["huber"],max_nfev=cfg["max_nfev"])
def loss(p,x,ids,cfg,choices=None):
    r=residual_vector(p,x,ids,cfg,choices)
    a=np.abs(r); d=cfg["huber"]
    return float(np.mean(np.where(a<=d,.5*r*r,d*(a-.5*d))))
