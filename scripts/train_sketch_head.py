"""Optional local training on frozen feature NPZ files.
Each file represents a scene. z[V,O,D], xy[V,O,8,2], vis[V,O,8], P[V,3,4] normalized.
Never use heldout images/features for training.
"""
import argparse,json
from pathlib import Path
import numpy as np
def main():
    import torch
    from geofactor.sketch.torch_head import SketchHead,loss
    p=argparse.ArgumentParser();p.add_argument("manifest");p.add_argument("out");p.add_argument("--steps",type=int,default=100)
    p.add_argument("--geo-weight",type=float,default=1.);p.add_argument("--lr",type=float,default=1e-3);p.add_argument("--seed",type=int,default=42)
    a=p.parse_args();torch.manual_seed(a.seed)
    rows=json.loads(Path(a.manifest).read_text());root=Path(a.manifest).parent
    if not rows or any(r["split"]!="train" for r in rows):raise ValueError("only training scenes")
    samples=[np.load(root/r["npz"]) for r in rows]
    model=SketchHead(samples[0]["z"].shape[-1]).to("cuda");optim=torch.optim.AdamW(model.parameters(),lr=a.lr)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    with (out/"loss.jsonl").open("w") as log:
        for step in range(a.steps):
            x=samples[step%len(samples)]
            z,xy,vis,P=[torch.tensor(x[k],device="cuda",dtype=torch.float32)[None] for k in ("z","xy","vis","P")]
            pred=model(z);L,stats=loss(pred,xy,vis,P,a.geo_weight)
            if not torch.isfinite(L):raise ValueError("nonfinite loss")
            optim.zero_grad();L.backward();optim.step();log.write(json.dumps({"step":step,"loss":float(L.detach()),**{k:float(v) for k,v in stats.items()}})+"\n")
    torch.save(model.state_dict(),out/"head.pt");(out/"config.json").write_text(json.dumps(vars(a),indent=2))
if __name__=="__main__":main()
