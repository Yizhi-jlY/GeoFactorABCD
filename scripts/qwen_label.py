"""Given assembled candidate graph, run B local Qwen perception. Raw images stay local."""
import argparse,json
from pathlib import Path
from geofactor.providers.qwen import Qwen,label_scene
p=argparse.ArgumentParser(); p.add_argument("scene"); p.add_argument("out")
p.add_argument("--image-root",required=True); p.add_argument("--model",default="Qwen/Qwen3.5-4B")
p.add_argument("--revision",required=True)
a=p.parse_args(); raw=json.loads(Path(a.scene).read_text())
out=label_scene(Qwen(a.model,a.revision),raw,a.image_root)
with open(a.out,"x") as f: json.dump(out,f,indent=2)
