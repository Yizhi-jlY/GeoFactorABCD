"""C: alternating discrete assignment and continuous state. Guard is independent evidence."""
import numpy as np
from .solve import fit,loss
def diagnostics(p,x,ids,choices):
    return sorted([{"factor_id":i,"rms":float(np.sqrt(np.mean(p.residual(x,p.byid[i],choices.get(i))**2))),
                    "current":choices.get(i,{}),"alternatives":p.byid[i].get("alternatives",[])}
                   for i in ids],key=lambda d:-d["rms"])

def repair(p,x,ids,guard,cfg,proposer=None,initial_choices=None):
    if not guard: raise ValueError("C requires disjoint guard observations")
    if set(ids)&set(guard): raise ValueError("guard overlaps fit")
    choices=dict(initial_choices or {}); history=[]
    for t in range(cfg["max_feedback_rounds"]):
        d=diagnostics(p,x,ids,choices)
        # Default deterministic proposal baseline; VLM can rank same permitted actions.
        actions=proposer(d,x,choices,ids) if proposer else [(v["factor_id"],k) for v in d for k,_ in enumerate(v["alternatives"])]
        base_train=loss(p,x,ids,cfg,choices); base_guard=loss(p,x,guard,cfg)
        found=None
        for i,k in actions[:cfg.get("max_attempts_per_round",16)]:
            if i not in ids or not isinstance(k,int) or k<0 or k>=len(p.byid[i].get("alternatives",[])): continue
            alt=p.byid[i]["alternatives"][k]
            if alt==choices.get(i): continue
            c={**choices,i:alt}
            out=fit(p,ids,cfg,x,c); xx=out.x
            a=loss(p,xx,ids,cfg,c); b=loss(p,xx,guard,cfg)
            # trust region: never accept a repair that triples an object's size estimate
            jump=float(np.max(np.abs(xx[p.target]-x[p.target]))) if len(p.target) else 0.0
            accept=(a<base_train-cfg["accept_eps"] and b<base_guard-cfg["accept_eps"]
                    and jump<cfg.get("max_log_size_jump",1.1))
            history.append({"round":t,"factor":i,"alternative":k,"train_before":base_train,
                            "guard_before":base_guard,"train_after":a,"guard_after":b,
                            "max_log_size_jump":jump,"accepted":bool(accept)})
            if accept:
                found=(xx,c); break
        if found is None: break
        x,choices=found
    return x,choices,history
