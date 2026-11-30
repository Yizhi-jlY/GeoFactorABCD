"""B: nuisance-aware information; posterior prior support vs actual observation rank."""
import numpy as np
from .geometry import jacobian
from .solve import weight

def information(p,x,ids,cfg,choices=None):
    H=np.zeros((len(x),len(x)))
    for i in ids:
        f=p.byid[i]
        H+=factor_info(p,x,f,cfg,(choices or {}).get(i))
    return H

def factor_info(p,x,f,cfg,choice=None):
    r=p.residual(x,f,choice)
    J=jacobian(lambda q:p.residual(q,f,choice),x)
    # Solve uses Huber on sqrt(conf)*r, approximate IRLS curvature.
    w=weight(f,cfg)
    robust=np.minimum(1.,cfg["huber"]/np.maximum(np.abs(r)*np.sqrt(w),1e-12))
    return (J.T*(w*robust))@J

def schur(H,target,ridge=0.):
    n=np.setdiff1d(np.arange(len(H)),target)
    A=H[np.ix_(target,target)]; B=H[np.ix_(target,n)]; C=H[np.ix_(n,n)]
    S=A-B@np.linalg.pinv(C+ridge*np.eye(len(n)),rcond=1e-9)@B.T
    return (S+S.T)/2

def logdet(H,target,ridge):
    eig=np.linalg.eigvalsh(schur(H,target,ridge))
    return float(np.log(np.maximum(eig,0)+ridge).sum())

def select(p,x,mandatory,candidates,cfg,mode="information"):
    H=information(p,x,mandatory,cfg)
    matrices={i:factor_info(p,x,p.byid[i],cfg) for i in candidates}
    rng=np.random.default_rng(cfg["seed"])
    chosen=[]; trace=[]; budget=cfg["budget"]
    while candidates:
        feasible=[i for i in candidates if p.byid[i].get("cost",1)<=budget]
        if not feasible: break
        base=logdet(H,p.target,cfg["ridge"])
        gains={i:(logdet(H+matrices[i],p.target,cfg["ridge"])-base)/p.byid[i].get("cost",1) for i in feasible}
        if mode=="random": best=rng.choice(feasible).item()
        elif mode=="confidence": best=max(feasible,key=lambda i:p.byid[i].get("confidence",1)/p.byid[i].get("cost",1))
        elif mode=="information": best=max(feasible,key=lambda i:gains[i])
        else: raise ValueError(mode)
        chosen.append(best); H+=matrices[best]; budget-=p.byid[best].get("cost",1)
        trace.append({"factor_id":best,"gain_per_cost":gains[best],"budget_left":budget})
        candidates=[i for i in candidates if i!=best]
    return list(mandatory)+chosen, trace

def uncertainty(p,x,ids,cfg,choices=None):
    # Exclude uncertain category-size/camera regularizers from observability claim;
    # true calibrated metric anchors must carry source_class=measurement.
    obs=[i for i in ids if p.byid[i].get("source_class")=="measurement"]
    H=information(p,x,obs,cfg,choices)
    S=schur(H,p.target)
    e,U=np.linalg.eigh(S); tol=cfg["rank_tol"]*max(1.,float(np.max(e)))
    null=U[:,e<=tol]
    locally_identifiable=np.sum(null**2,axis=1)<1e-5
    # unidentified directions must NOT get a finite pseudoinverse-based interval.
    C=np.linalg.pinv(S,rcond=cfg["rank_tol"])
    std=np.sqrt(np.maximum(np.diag(C),0))
    values=np.exp(x[p.target])
    intervals=[([float(v*np.exp(-1.96*s)),float(v*np.exp(1.96*s))] if ok and s<10 else None)
               for v,s,ok in zip(values,std,locally_identifiable)]
    return {"rank":int((e>tol).sum()),"target_dimension":len(e),
            "eigenvalues":e.tolist(),"local_intervals_95_m":intervals,
            "identifiable":locally_identifiable.tolist(),
            "note":"local linearized measurement-only intervals, not calibrated coverage"}
