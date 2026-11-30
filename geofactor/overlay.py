"""Optional C fit-view diagnostic overlays. Does not display guard/test."""
from pathlib import Path
import numpy as np
from .geometry import camera_project,cuboid
from .assemble import EDGES
def render(p,x,ids,root,out,choices=None):
    from PIL import Image,ImageDraw
    root,out=Path(root),Path(out); out.mkdir(parents=True,exist_ok=True)
    paths=[]
    for vid in {p.byid[i].get("view") for i in ids if p.byid[i]["kind"] in ("pixel","line")}:
        v=p.viewinfo[vid]; im=Image.open(root/v["image"]).convert("RGB"); d=ImageDraw.Draw(im)
        for obj in p.objects:
            uv,z=camera_project(cuboid(p.q(x,obj["id"])),p.pose(x,vid),v["K"],v.get("distortion",[0,0]))
            for i,j in EDGES:
                if min(z[i],z[j])>.03: d.line([tuple(uv[i]),tuple(uv[j])],fill="cyan",width=2)
        for i in ids:
            f=p.byid[i]
            if f.get("view")!=vid or f["kind"]!="pixel": continue
            a={**f,**(choices or {}).get(i,{})}
            uv,z=camera_project(cuboid(p.q(x,a["object"]))[a["corners"]],p.pose(x,vid),v["K"],v.get("distortion",[0,0]))
            for obs,est in zip(np.asarray(f["value"]),uv):
                u,w=obs; d.ellipse((u-3,w-3,u+3,w+3),fill="red"); d.line([tuple(obs),tuple(est)],fill="orange",width=2); d.text((u,w),i,fill="yellow")
        path=out/f"{vid}.png"; im.save(path); paths.append(str(path))
    return paths
