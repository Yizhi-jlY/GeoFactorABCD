"""Direct Qwen dimensions, no optimization, same input view budget; ids supplied by query."""
import argparse,json
from pathlib import Path
from geofactor.providers.qwen import Qwen,parse_json
p=argparse.ArgumentParser(); p.add_argument("scene"); p.add_argument("out"); p.add_argument("--root",required=True); p.add_argument("--revision",required=True)
a=p.parse_args(); raw=json.loads(Path(a.scene).read_text()); pool=[f for f in raw["factors"] if f["role"]=="candidate"]
views={f.get("view") for f in pool}; imgs=[str(Path(a.root)/v["image"]) for v in raw["views"] if v["id"] in views]
query=[{"id":o["id"],"category":o.get("category")} for o in raw["objects"]]
r=parse_json(Qwen(revision=a.revision).ask("Estimate object dimensions in meters in canonical length,width,height. If not observable return null. Only JSON {predictions:[{id,size_m:[l,w,h] or null}]}: "+json.dumps(query),imgs))
pred=[]
for v in r["predictions"]:
    if v["id"] not in {o["id"] for o in query}: raise ValueError("unknown id")
    if v["size_m"] is not None:
        if len(v["size_m"])!=3 or not all(0<float(d)<20 for d in v["size_m"]): raise ValueError("invalid size")
        pred.append(v)
with open(a.out,"x") as f: json.dump(pred,f,indent=2)
