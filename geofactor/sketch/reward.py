"""Reference vector reward; training split only. Separate supervised semantic and geometry terms."""
from .metrics import evaluate
def reward(pred,gt,*,split,geometry_error=None,token_cost=0.,pck_px=5.):
    if split!="train":raise ValueError("reward truth allowed on train only")
    try:m=evaluate(pred,gt,pck_px)
    except (TypeError,KeyError,ValueError,IndexError):return -2.,{"valid":False}
    # Mean point/edge F1 with zero recall for abstaining on visible GT.
    def f1(p,r):
        if p is None or r is None or p+r==0:return 0.
        return 2*p*r/(p+r)
    score=.55*f1(m["pck_precision"],m["pck_recall_all_gt"])+.45*f1(m["edge_precision"],m["edge_recall"])
    penalty=.15*m["false_visible"]/max(1,m["n_pred_visible"])
    # geometry error must be from independent calibrated training evidence, not self-fit;
    # missing residual gives no bonus, low residual alone never sufficient.
    gp=0. if geometry_error is None else .1*min(1.,max(0.,geometry_error)/pck_px)
    return score-penalty-gp-.02*min(1.,max(0.,token_cost)),{"valid":True,"semantic":score,"false_visible_penalty":penalty,"geometry_penalty":gp}
