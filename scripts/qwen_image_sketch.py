"""D image generation baselines: run official Qwen checkpoint locally.
GPU path NOT executed in current environment. Preserve raw photo; reject implicit coordinate rescaling.
"""
import argparse,json
from pathlib import Path
from PIL import Image
p=argparse.ArgumentParser();p.add_argument("image");p.add_argument("out");p.add_argument("--revision",required=True)
p.add_argument("--model",choices=["Qwen/Qwen-Image-2.1","Qwen/Qwen-Image-2.1-Turbo","Qwen/Qwen-Image-Edit-2511"],default="Qwen/Qwen-Image-2.1")
p.add_argument("--mode",choices=["rgba","full"],default="rgba");p.add_argument("--seed",type=int,default=42)
a=p.parse_args()
import torch
from diffusers import QwenImage21Pipeline,QwenImageEditPlusPipeline
raw=Image.open(a.image).convert("RGB");w,h=raw.size
out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
if a.model.endswith("2511") and a.mode=="rgba":raise ValueError("2511 full edit baseline only")
prompt=("Trace visible object edges aligned to the original image coordinate frame. Red for object length, cyan for width, "
        "yellow for height. No hidden edges, no numerical scale or invented furniture. Keep each pixel position anchored.")
if a.mode=="rgba":prompt="This is an RGBA image with transparency. "+prompt+" Only the colored annotation strokes, no copied background; the image has alpha channel and the background is transparent."
else:prompt+=" Keep the entire original photo, only overlay these strokes."
cls=QwenImageEditPlusPipeline if a.model.endswith("2511") else QwenImage21Pipeline
model=cls.from_pretrained(a.model,revision=a.revision,torch_dtype=torch.bfloat16).to("cuda")
n=8 if a.model.endswith("Turbo") else 40
# Official pipeline chooses a compatible canvas. Only compare to raw if exact size;
# a separately documented coordinate transform is required for different shapes.
r=model(image=raw,prompt=prompt,num_inference_steps=n,generator=torch.Generator("cuda").manual_seed(a.seed)).images[0]
r.save(out/"native.png")
meta={"model":a.model,"revision":a.revision,"seed":a.seed,"steps":n,"mode_requested":a.mode,
      "mode_actual":r.mode,"input_size":[w,h],"output_size":list(r.size),"prompt":prompt}
if r.size!=(w,h):
    meta["status"]="CANVAS_MISMATCH_NO_EVALUATION"
elif a.mode=="rgba":
    if r.mode!="RGBA":meta["status"]="NO_NATIVE_ALPHA"
    else:
        from geofactor.sketch.raster_decode import decode_rgba
        from geofactor.sketch.render import composite
        composite(raw,r).save(out/"overlay.png")
        (out/"decoded_segments.json").write_text(json.dumps(decode_rgba(r),indent=2))
        meta["status"]="DECODED_UNASSOCIATED_PROPOSALS"
else:meta["status"]="FULL_EDIT_NOT_MEASUREMENT"
(out/"metadata.json").write_text(json.dumps(meta,indent=2))
print(meta["status"])
