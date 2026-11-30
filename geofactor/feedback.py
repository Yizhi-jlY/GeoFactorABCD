"""C: alternating discrete assignment and continuous state. Guard is independent evidence."""
import itertools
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


# ---------------------------------------------------------------------------
# C, second edit space: atomic cross-view instance re-association.
#
# ``inject_swap`` exchanges two tracks' membership in ONE view, so every
# observation of that view (silhouette contour AND back-projected points) is
# bound to the wrong object at once. ``repair`` above can only flip one factor's
# ``object`` field via ``alternatives`` (silhouette only), which cannot undo a
# pairwise swap. The compound choice below re-binds a whole view atomically.
# ---------------------------------------------------------------------------

REASSOC_KINDS = ("silhouette", "points", "pixel", "line")


def reassociation_actions(p, choices=None, kinds=REASSOC_KINDS):
    """Enumerate view-level pairwise instance swaps as compound choice dicts.

    Only factors carrying BOTH ``view`` and ``object`` are re-bound. Object-level
    priors (``size_prior``/``floor``) and plan factors stay with their object: the
    object parameters are correct, only the image observations were mis-associated.
    Guard/test factors are not excluded here on purpose -- the caller decides which
    views are editable; keeping them in the enumeration makes the limitation
    measurable (guard mis-binding cannot be repaired without breaking guard
    independence).
    """
    by_view = {}
    for f in p.factors:
        v, o = f.get("view"), f.get("object")
        if v is None or o is None or f["kind"] not in kinds:
            continue
        by_view.setdefault(v, {}).setdefault(o, []).append(f["id"])
    objs = sorted({o["id"] for o in p.objects})
    out = []
    for v in sorted(by_view):
        for a, b in itertools.combinations(objs, 2):
            ids_a, ids_b = by_view[v].get(a, []), by_view[v].get(b, [])
            if not ids_a and not ids_b:
                continue
            c = dict(choices or {})
            c.update({fid: {"object": b} for fid in ids_a})
            c.update({fid: {"object": a} for fid in ids_b})
            out.append({"view": v, "a": a, "b": b, "choices": c,
                        "touched": ids_a + ids_b})
    return out


def repair_reassoc(p, x, ids, guard, cfg, initial_choices=None, action_budget=None,
                   editable_views=None):
    """C with atomic instance re-association, gated by disjoint guard evidence.

    Differences from ``repair`` (kept deliberately, both are reported):
      * one action = one whole-view pairwise re-binding (compound choice);
      * the log-size trust region is NOT applied: undoing a swap MUST move the
        size estimate from a distant corrupted optimum back, so a jump cap would
        reject every genuine repair. The disjoint guard loss is the sole
        protection, and ``history`` records train/guard losses and the jump for
        audit.
      * all admissible actions are evaluated once (no iterative rounds); the
        accepted action with the lowest fit loss wins.

    ``history`` has exactly one row per evaluated action, so its length is a
    comparable budget against ``repair``'s trace.
    """
    if not guard:
        raise ValueError("C requires disjoint guard observations")
    if set(ids) & set(guard):
        raise ValueError("guard overlaps fit")
    choices = dict(initial_choices or {})
    actions = reassociation_actions(p, choices)
    if editable_views is not None:
        actions = [a for a in actions if a["view"] in set(editable_views)]
    budget = action_budget if action_budget is not None else (
        cfg.get("max_attempts_per_round", 16) * cfg.get("max_feedback_rounds", 4))
    base_train = loss(p, x, ids, cfg, choices)
    base_guard = loss(p, x, guard, cfg)
    eps = cfg["accept_eps"]
    history, best = [], None
    for act in actions[:budget]:
        c = act["choices"]
        xx = fit(p, ids, cfg, x, c).x
        a = loss(p, xx, ids, cfg, c)
        b = loss(p, xx, guard, cfg)
        jump = float(np.max(np.abs(xx[p.target] - x[p.target]))) if len(p.target) else 0.0
        accept = bool(a < base_train - eps and b < base_guard - eps)
        row = {"action": {k: act[k] for k in ("view", "a", "b")},
               "touched": act["touched"], "train_before": base_train,
               "guard_before": base_guard, "train_after": a, "guard_after": b,
               "max_log_size_jump": jump, "accepted": accept}
        history.append(row)
        if accept and (best is None or a < best[0]):
            best = (a, xx, c, row)
    meta = {"accepted": best is not None, "n_actions": len(history),
            "n_admissible": len(actions), "budget": int(budget)}
    if best is None:
        return x, choices, history, meta
    meta.update({"train_gain": float(base_train - best[0]), "chosen": best[3]["action"]})
    return best[1], best[2], history, meta
