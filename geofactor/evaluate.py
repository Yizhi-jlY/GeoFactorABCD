"""Known-instance size metrics; unmatched GT counted as uncovered, not excluded silently."""
import numpy as np
def sizes(pred,gt):
    byid={p["id"]:p for p in pred}; errors=[]; rows=[]
    for g in gt:
        if g["id"] not in byid:
            rows.append({"id":g["id"],"status":"missing"}); continue
        a=np.asarray(byid[g["id"]]["size_m"]); b=np.asarray(g["size_m"])
        e=np.abs(a-b); errors.extend((e/b).tolist())
        rows.append({"id":g["id"],"abs_cm":(100*e).tolist(),"relative":(e/b).tolist(),
                     "pred_m":a.tolist(),"gt_m":b.tolist()})
    err=np.asarray(errors)
    per_axis=err.reshape(-1,3).mean(0) if len(err) else np.full(3,np.nan)
    return {"n_gt":len(gt),"n_matched":sum(r.get("status")!="missing" for r in rows),
            "coverage":len(err)/(3*len(gt)) if gt else None,
            "mape":float(err.mean()) if len(err) else None,
            "mape_length":float(per_axis[0]),"mape_width":float(per_axis[1]),
            "mape_height":float(per_axis[2]),
            "within_10pct_all_gt":float((err<=.1).sum()/(3*len(gt))) if gt else None,
            "within10":float((err<=.1).mean()) if len(err) else None,
            "rows":rows}
