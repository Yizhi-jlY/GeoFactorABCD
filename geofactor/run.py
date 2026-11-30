"""One reproducible scene. Each run gets separate output; no silent overwrite."""
import argparse,json,time,hashlib,platform
from pathlib import Path
import numpy as np
from .problem import Problem,load
from .synthetic import make
from .solve import fit,loss
from .evidence import select,uncertainty
from .feedback import repair,repair_reassoc
from .evaluate import sizes

def run(p,cfg,method,proposer=None):
    groups={k:[f["id"] for f in p.factors if f["role"]==k] for k in ("mandatory","candidate","guard","test")}
    base,cand=groups["mandatory"],groups["candidate"]
    trace=[]; history=[]; choices={}; reassoc_meta=None
    if method=="A":
        ids=base+cand
    else:
        mode={"B-random":"random","B-confidence":"confidence","B":"information","C":"information",
              "C-reassoc":"information"}[method]
        ids,trace=select(p,p.x0,base,cand,cfg,mode)
    opt=fit(p,ids,cfg)
    x=opt.x
    if method=="C": x,choices,history=repair(p,x,ids,groups["guard"],cfg,proposer=proposer)
    if method=="C-reassoc":
        x,choices,history,reassoc_meta=repair_reassoc(p,x,ids,groups["guard"],cfg)
    pred=p.export(x)
    return {"method":method,"scene_id":p.raw["scene_id"],"solver_success":bool(opt.success),
            "fit_count":len(ids),"fit_ids":ids,"selection_trace":trace,"feedback_trace":history,
            "feedback_actions":len(history),"reassoc_meta":reassoc_meta,
            "choices":choices,"predictions":pred,"uncertainty":uncertainty(p,x,ids,cfg,choices),
            "test_loss":loss(p,x,groups["test"],cfg) if groups["test"] else None,
            "metrics":sizes(pred,p.raw["gt"]) if "gt" in p.raw else None}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",default="configs/p0.json"); ap.add_argument("--scene")
    ap.add_argument("--method",choices=["A","B-random","B-confidence","B","C","C-reassoc","all"],default="all")
    ap.add_argument("--out",required=True); ap.add_argument("--qwen-repair-revision"); ap.add_argument("--image-root",default="."); args=ap.parse_args()
    cfg=json.loads(Path(args.config).read_text()); p=load(args.scene) if args.scene else Problem(make(cfg))
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    start=time.time()
    methods=["A","B-random","B-confidence","B","C","C-reassoc"] if args.method=="all" else [args.method]
    proposer=None
    if args.qwen_repair_revision:
        from .providers.qwen import Qwen,repair_proposer
        views={f["view"] for f in p.factors if f["role"]=="candidate" and "view" in f}
        images=[str(Path(args.image_root)/v["image"]) for v in p.views if v["id"] in views]
        from .overlay import render
        counter=[0]
        def render_fn(x,choices,ids):
            counter[0]+=1
            return render(p,x,ids,args.image_root,out/f"overlay_{counter[0]}",choices)
        proposer=repair_proposer(Qwen(revision=args.qwen_repair_revision),images,render_fn)
    records=[run(p,cfg,m,proposer) for m in methods]
    (out/"scene.json").write_text(json.dumps(p.raw,ensure_ascii=False,indent=2))
    (out/"config.json").write_text(json.dumps(cfg,indent=2))
    (out/"run.json").write_text(json.dumps({"status":"P0_SYNTHETIC" if not args.scene else "LOCAL_SCENE",
        "seed":cfg["seed"],"methods":methods,"elapsed_s":time.time()-start,"python":platform.python_version(),
        "scene_sha256":hashlib.sha256((out/"scene.json").read_bytes()).hexdigest(),"records":records},indent=2,allow_nan=False))
    for r in records: print(r["method"], "fit",r["fit_count"],"test_loss",r["test_loss"],"rank",r["uncertainty"]["rank"])
if __name__=="__main__": main()
