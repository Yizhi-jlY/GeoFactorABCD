"""First-stage raw image perception, records proposals not measurements."""
import argparse,json
from pathlib import Path
from geofactor.providers.sam import segment
from geofactor.providers.lines import detect
p=argparse.ArgumentParser()
p.add_argument("image"); p.add_argument("out"); p.add_argument("--phrases",nargs="+",required=True)
a=p.parse_args()
r=segment(a.image,a.phrases,a.out); r["lines_xyxy"]=detect(a.image)
Path(a.out,"perception.json").write_text(json.dumps(r,indent=2))
