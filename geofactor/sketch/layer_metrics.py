"""Independent GT stroke support masks, same-canvas comparison. No alignment oracle."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from .render import preserve_metrics
def alpha_metrics(pred,gt,raw=None,full_edit=None,tol=2,threshold=80):
    if pred.mode!="RGBA" or gt.mode!="RGBA" or pred.size!=gt.size:raise ValueError("native same canvas RGBA required")
    a=np.asarray(pred)[:,:,3]>=threshold;b=np.asarray(gt)[:,:,3]>=threshold
    union=(a|b).sum();iou=float((a&b).sum()/union) if union else None
    prec=float((distance_transform_edt(~b)[a]<=tol).mean()) if a.any() and b.any() else (0. if a.any() else None)
    rec=float((distance_transform_edt(~a)[b]<=tol).mean()) if a.any() and b.any() else (0. if b.any() else None)
    result={"gt_alpha_iou":iou,"stroke_precision_tol":prec,"stroke_recall_tol":rec,"stroke_pred_fraction":float(a.mean()),"stroke_gt_fraction":float(b.mean())}
    if raw is not None and full_edit is not None:
        allowed=distance_transform_edt(~b)<=tol if b.any() else b
        result.update(preserve_metrics(raw,full_edit,allowed))
    return result
