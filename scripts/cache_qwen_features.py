"""Frozen Qwen embedding producer for D keypoint head, GPU-only (not run in P0).
Pool final prompt token per object: same explicitly known-ID/axis condition for each view.
Only train data, candidate views; calibrated training P is not part of inference prompt.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from geofactor.sketch.consistency import matrix
def main():
    import torch
    from geofactor.providers.qwen import Qwen
    p=argparse.ArgumentParser();p.add_argument("dataset");p.add_argument("out");p.add_argument("--model",default="Qwen/Qwen3.5-4B");p.add_argument("--revision",required=True);a=p.parse_args()
    root=Path(a.dataset);out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    provider=Qwen(a.model,a.revision);rows=[]
    for item in json.loads((root/"manifest.json").read_text()):
        if item["split"]!="train":continue
        d=root/item["path"];scene=json.loads((d/"scene.json").read_text());cal=json.loads((d/"calibration_gt.json").read_text())
        objects=scene["objects"];z=[];xy=[];vis=[];Ps=[]
        for vid,c in cal.items():
            im=Image.open(d/f"{vid}.png").convert("RGB");w,h=im.size
            gt=json.loads((d/f"{vid}_gt.json").read_text());g={o["id"]:o for o in gt["objects"]}
            zv=[];xv=np.zeros((len(objects),8,2),np.float32);vv=np.zeros((len(objects),8),np.float32)
            for oi,o in enumerate(objects):
                prompt=f"Identify visible cuboid corners of object {o['id']} ({o['category']}); canonical side convention shared across views. Unknown corners stay invisible."
                inputs=provider.processor.apply_chat_template([{"role":"user","content":[{"type":"image","image":im},{"type":"text","text":prompt}]}],tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt",enable_thinking=False).to(provider.model.device)
                with torch.inference_mode():
                    r=provider.model(**inputs,output_hidden_states=True,return_dict=True)
                    # Fail clearly if checkpoint doesn't expose expected final hidden state.
                    if r.hidden_states is None:raise RuntimeError("checkpoint-specific hidden-state adapter required")
                    zv.append(r.hidden_states[-1][0,-1].float().cpu().numpy())
                for pt in g[o["id"]]["points"]:
                    k=pt["corner"]
                    if pt["visibility"]=="visible":vv[oi,k]=1;xv[oi,k]=np.array(pt["xy"])/[w-1,h-1]
            z.append(zv);xy.append(xv);vis.append(vv);Ps.append(np.diag([1/(w-1),1/(h-1),1])@matrix(c["pose"],c["K"]))
        name=item["scene_id"]+".npz";np.savez_compressed(out/name,z=np.asarray(z),xy=np.asarray(xy),vis=np.asarray(vis),P=np.asarray(Ps))
        rows.append({"scene_id":item["scene_id"],"split":"train","npz":name})
    if not rows:raise ValueError("no training rows")
    (out/"manifest.json").write_text(json.dumps(rows,indent=2));(out/"config.json").write_text(json.dumps(vars(a),indent=2))
if __name__=="__main__":main()
