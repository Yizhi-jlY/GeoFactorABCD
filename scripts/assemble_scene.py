"""Manifest specifies initial objects/views and per-view instance mask paths, lines files.
Writes a solve-ready candidate graph. Association and initialization remain explicit upstream."""
import argparse,json
from pathlib import Path
import numpy as np
from geofactor.assemble import line_candidates
p=argparse.ArgumentParser(); p.add_argument("manifest"); p.add_argument("out"); p.add_argument("--root",default=".")
a=p.parse_args(); root=Path(a.root); raw=json.loads(Path(a.manifest).read_text())
obj={o["id"]:o for o in raw["objects"]}; view={v["id"]:v for v in raw["views"]}
factors=list(raw.get("factors",[])); idx=0
for item in raw.pop("perception"):
    v=view[item["view"]]; o=obj[item["object"]]
    mask=np.load(root/item["mask"]).astype(bool)
    lines=json.loads((root/item["lines"]).read_text())["lines_xyxy"]
    for c in line_candidates(np.asarray(o["q"]),v,lines,mask):
        idx+=1
        factors.append({"id":f"line-auto-{idx}","kind":"line","object":o["id"],"view":v["id"],
            "sigma":3.,"confidence":.5,"source_class":"measurement","role":item["role"],
            "cost":1,"source":item["lines"],**c})
raw["factors"]=factors
with open(a.out,"x") as f: json.dump(raw,f,indent=2)
