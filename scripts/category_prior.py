"""Train-set medians baseline; unknown category is uncovered. Independent of test GT."""
import argparse,json,collections
import numpy as np
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument("train"); p.add_argument("scene"); p.add_argument("out")
a=p.parse_args(); train=json.loads(Path(a.train).read_text()); stats=collections.defaultdict(list)
for obj in train:
    if obj["split"]!="train": raise ValueError("train-only categories")
    stats[obj["category"]].append(obj["size_m"])
scene=json.loads(Path(a.scene).read_text()); pred=[{"id":o["id"],"size_m":np.median(stats[o["category"]],axis=0).tolist()}
    for o in scene["objects"] if o["category"] in stats]
with open(a.out,"x") as f: json.dump(pred,f,indent=2)
