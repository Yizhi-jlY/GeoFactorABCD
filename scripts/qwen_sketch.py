"""D zero-shot vector grounding. Optional local checkpoint; no external uploads.
Inputs: scene manifest (object roster, candidate image files); outputs per-view JSON+PNG+SVG.
Known object ID/axes track, automatic association separate.
"""
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw
from geofactor.providers.qwen import Qwen,parse_json
from geofactor.sketch.contract import minimal_prompt,validate
from geofactor.sketch.render import layer,composite,svg
p=argparse.ArgumentParser();p.add_argument("scene");p.add_argument("out")
p.add_argument("--root",required=True);p.add_argument("--model",default="Qwen/Qwen3.5-4B");p.add_argument("--revision",required=True)
p.add_argument("--grid",type=int,default=0,help="style baseline: grid overlay, not official SketchVLM");p.add_argument("--adapter");p.add_argument("--max-tokens",type=int,default=4096);a=p.parse_args()
raw=json.loads(Path(a.scene).read_text());out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
roster=[{"id":o["id"],"category":o["category"]} for o in raw["objects"]]
heldout={f["view"] for f in raw["factors"] if f["role"] in ("guard","test") and f["kind"] in ("pixel","line")}
m=Qwen(a.model,a.revision,a.max_tokens,adapter=a.adapter)
for v in raw["views"]:
    if v["id"] in heldout or v.get("role") not in (None,"candidate"):continue
    path=Path(a.root)/v["image"];im=Image.open(path);w,h=im.size
    prompt=minimal_prompt(v["id"],w,h,roster)
    model_path=path
    if a.grid>0:
        grid=im.convert("RGB").copy();draw=ImageDraw.Draw(grid)
        step=max(20,w//a.grid)
        for x in range(0,w,step): draw.line((x,0,x,h-1),fill=(255,0,255),width=1);draw.text((x+2,1),str(x),fill=(255,255,255),stroke_width=1,stroke_fill=(0,0,0))
        for y in range(0,h,step): draw.line((0,y,w-1,y),fill=(255,0,255),width=1);draw.text((1,y+2),str(y),fill=(255,255,255),stroke_width=1,stroke_fill=(0,0,0))
        model_path=out/f'{v["id"]}_grid.png';grid.save(model_path)
        prompt+=" Grid is artificial coordinate reference, never annotate grid lines."
    response=m.ask(prompt,[str(model_path)])
    (out/f'{v["id"]}_response.txt').write_text(response)
    try:
        doc=validate(parse_json(response),{o["id"] for o in roster},v["id"])
        if (doc["width"],doc["height"])!=(w,h):raise ValueError("model canvas mismatch")
    except (ValueError,TypeError,KeyError,IndexError) as ex:
        (out/f'{v["id"]}_failure.txt').write_text(str(ex));continue
    (out/f'{v["id"]}.json').write_text(json.dumps(doc,indent=2))
    l=layer(doc);l.save(out/f'{v["id"]}_layer.png');composite(im,l).save(out/f'{v["id"]}_overlay.png')
    (out/f'{v["id"]}.svg').write_text(svg(doc))
