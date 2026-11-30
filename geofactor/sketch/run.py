"""Integrated D→B→A→C smoke from rendered toy scene. No trained model scores."""
import json,argparse,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from .synthetic import make_scene,perturb
from .render import layer,composite,preserve_metrics,svg
from .metrics import evaluate
from .compile import assemble
from ..problem import Problem
from ..run import run

def main():
    p=argparse.ArgumentParser();p.add_argument("--config",default="configs/p0_abcd.json");p.add_argument("--out",required=True)
    a=p.parse_args();cfg=json.loads(Path(a.config).read_text());out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    start=time.time();raw,docs=make_scene(out/"scene",cfg["seed"])
    rows=[]; fit_records=[]
    for variant in ("oracle_renderer","noisy","corrupt","verified_corrupt"):
        predictions=[]; vdir=out/variant;vdir.mkdir()
        for i,doc in enumerate(docs[:2]):
            pred=doc if variant=="oracle_renderer" else perturb(doc,cfg["seed"]+i,cfg["annotation_noise_px"],"corrupt" in variant)
            predictions.append(pred); image=Image.open(out/"scene"/f"v{i}.png")
            overlay=layer(pred,stroke=3); ann=composite(image,overlay)
            overlay.save(vdir/f"v{i}_layer.png");ann.save(vdir/f"v{i}_overlay.png")
            (vdir/f"v{i}.svg").write_text(svg(pred)); (vdir/f"v{i}.json").write_text(json.dumps(pred,indent=2))
            rows.append({"variant":variant,"view":f"v{i}",**evaluate(pred,doc,cfg["pck_px"]),**preserve_metrics(image,ann,np.array(overlay)[:,:,3]>0)})
        scene=assemble(raw,predictions,out/"scene",mode=cfg["annotation_factor_mode"],sigma_px=cfg["annotation_sigma_px"],
                       min_support=cfg["min_pixel_support"],threshold_px=cfg["support_radius_px"],verified=variant=="verified_corrupt")
        (vdir/"compiled_scene.json").write_text(json.dumps(scene,indent=2))
        # Keep old A/B/C algorithm; use D producer with B evidence selection, C repair.
        rec=run(Problem(scene),cfg,"B")
        fit_records.append({"variant":variant,**rec})
        if variant=="verified_corrupt":
            rec=run(Problem(scene),cfg,"C")
            fit_records.append({"variant":variant,**rec})
    (out/"config.json").write_text(json.dumps(cfg,indent=2))
    result={"status":"P0_SYNTHETIC_RENDERED_NOT_MODEL","seed":cfg["seed"],"annotation_metrics":rows,
        "records":fit_records,"elapsed_s":time.time()-start,"scene_sha256":hashlib.sha256((out/"scene"/"scene.json").read_bytes()).hexdigest()}
    (out/"run.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("D toy-render smoke:",len(rows),"annotation rows,",len(fit_records),"solver rows.",round(result["elapsed_s"],2),"s")
    for r in fit_records:print(r["variant"],r["method"],r["fit_count"],"size MAPE",r["metrics"]["mape"],"test",r["test_loss"])
if __name__=="__main__":main()
