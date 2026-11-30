"""GPU-only trained frozen Qwen + MLP head inference. No GT, pose or depth read.
Same prompt and frozen checkpoint used as cache_qwen_features; known-instance track.
"""
import argparse,json
from pathlib import Path
from PIL import Image
from geofactor.sketch.contract import validate
from geofactor.sketch.render import layer,composite,svg
def main():
    import torch
    from geofactor.providers.qwen import Qwen
    from geofactor.sketch.torch_head import SketchHead
    p=argparse.ArgumentParser();p.add_argument("scene");p.add_argument("head");p.add_argument("out");p.add_argument("--root",required=True);p.add_argument("--model",default="Qwen/Qwen3.5-4B");p.add_argument("--revision",required=True);p.add_argument("--visibility-min",type=float,default=.5);a=p.parse_args()
    scene=json.loads(Path(a.scene).read_text());out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    provider=Qwen(a.model,a.revision)
    state=torch.load(a.head,map_location="cpu",weights_only=True)
    head=SketchHead(state["net.0.weight"].numel()).cuda().eval();head.load_state_dict(state)
    withheld={f.get("view") for f in scene.get("factors",[]) if f["role"] in ("guard","test")}
    for v in scene["views"]:
        if v["id"] in withheld or v.get("role") not in (None,"candidate"):continue
        im=Image.open(Path(a.root)/v["image"]).convert("RGB");w,h=im.size
        doc={"view_id":v["id"],"width":w,"height":h,"coordinate_system":"original_pixel_xy","objects":[]}
        for o in scene["objects"]:
            prompt=f"Identify visible cuboid corners of object {o['id']} ({o['category']}); canonical side convention shared across views. Unknown corners stay invisible."
            inputs=provider.processor.apply_chat_template([{"role":"user","content":[{"type":"image","image":im},{"type":"text","text":prompt}]}],tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt",enable_thinking=False).to(provider.model.device)
            with torch.inference_mode():
                z=provider.model(**inputs,output_hidden_states=True,return_dict=True).hidden_states[-1][0,-1].float().cuda()
                pred=head(z);xy=pred["xy"].cpu().numpy()*[w-1,h-1];vis=pred["visible_logit"].sigmoid().cpu().tolist()
            pts=[{"corner":k,"xy":xy[k].tolist() if vis[k]>=a.visibility_min else None,"visibility":"visible" if vis[k]>=a.visibility_min else "unknown","confidence":float(vis[k])} for k in range(8)]
            # No edge visibility head: endpoints alone cannot certify no occlusion.
            doc["objects"].append({"id":o["id"],"points":pts,"edges":[]})
        validate(doc);vid=v["id"];(out/f"{vid}.json").write_text(json.dumps(doc,indent=2))
        l=layer(doc);l.save(out/f"{vid}_layer.png");composite(im,l).save(out/f"{vid}_overlay.png");(out/f"{vid}.svg").write_text(svg(doc))
    (out/"config.json").write_text(json.dumps(vars(a),indent=2))
if __name__=="__main__":main()
