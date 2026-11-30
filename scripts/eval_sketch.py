"""D annotation benchmark, JSON directories of candidate predictions/GT. Missing view counted.
Per-scene ID matched track; no GT used during prediction.
"""
import argparse,json
from pathlib import Path
from geofactor.sketch.metrics import evaluate
def main():
    p=argparse.ArgumentParser();p.add_argument("scene");p.add_argument("pred");p.add_argument("out");p.add_argument("--pck",type=float,default=5);a=p.parse_args()
    root=Path(a.scene);scene=json.loads((root/"scene.json").read_text());rows=[]
    for v in scene["views"]:
        if v.get("role")!="candidate":continue
        vid=v["id"];gt=json.loads((root/f"{vid}_gt.json").read_text());path=Path(a.pred)/f"{vid}.json"
        empty={**gt,"objects":[]};pred=empty;status="MISSING"
        if path.exists():
            try:pred=json.loads(path.read_text());m=evaluate(pred,gt,a.pck);status="OK"
            except (ValueError,KeyError,TypeError,IndexError):pred=empty;status="INVALID"
        rows.append({"view":vid,"status":status,**evaluate(pred,gt,a.pck)})
    out=Path(a.out)
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps({"scene_id":scene["scene_id"],"pck_px":a.pck,"rows":rows},indent=2))
if __name__=="__main__":main()
