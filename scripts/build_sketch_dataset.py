"""Make tiny train/validation scene-level disjoint procedural data and SFT JSONL.
NOT official benchmark or photorealistic data. Need external renderer/data for P1/P2.
"""
import argparse,json
from pathlib import Path
from PIL import Image
from geofactor.sketch.synthetic import make_scene
from geofactor.sketch.contract import minimal_prompt
from geofactor.sketch.render import layer
p=argparse.ArgumentParser();p.add_argument("out");p.add_argument("--train",type=int,default=2);p.add_argument("--val",type=int,default=1);a=p.parse_args()
root=Path(a.out);root.mkdir(parents=True,exist_ok=False); manifest=[]
for split,n,offset in [("train",a.train,1000),("val",a.val,2000)]:
    rows=[]
    for k in range(n):
        d=root/f"{split}_{k:04d}"
        raw,docs=make_scene(d,offset+k,split=split)
        roster=[{"id":o["id"],"category":o["category"]} for o in raw["objects"]]
        for doc in docs[:2]:
            v=doc["view_id"]; path=d/f"{v}.png";l=layer(doc);l.save(d/f"{v}_layer.png")
            rows.append({"scene_id":raw["scene_id"],"split":split,"images":[str(path.relative_to(root))],
                "prompt":minimal_prompt(v,doc["width"],doc["height"],roster),"target":doc,
                "target_rgba":str((d/f"{v}_layer.png").relative_to(root))})
        manifest.append({"scene_id":raw["scene_id"],"split":split,"path":str(d.relative_to(root))})
    (root/f"{split}.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
(root/"manifest.json").write_text(json.dumps(manifest,indent=2))
