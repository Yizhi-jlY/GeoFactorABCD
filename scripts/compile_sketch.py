"""Turn D annotations into the canonical A/B/C inverse problem JSON."""
import argparse,json
from pathlib import Path
from geofactor.sketch.compile import assemble
p=argparse.ArgumentParser();p.add_argument("scene");p.add_argument("out");p.add_argument("--docs",nargs="+",required=True)
p.add_argument("--root",required=True);p.add_argument("--mode",choices=["points","lines"],default="points");p.add_argument("--verify-pixels",action="store_true")
a=p.parse_args();raw=json.loads(Path(a.scene).read_text());docs=[json.loads(Path(d).read_text()) for d in a.docs]
r=assemble(raw,docs,a.root,mode=a.mode,verified=a.verify_pixels)
with open(a.out,"x") as f: json.dump(r,f,indent=2)
