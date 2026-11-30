"""Evaluate any external method via known-instance standardized JSON."""
import argparse,json
from pathlib import Path
from geofactor.evaluate import sizes
p=argparse.ArgumentParser(); p.add_argument("pred"); p.add_argument("gt")
a=p.parse_args()
pred=json.loads(Path(a.pred).read_text()); gt=json.loads(Path(a.gt).read_text())
print(json.dumps(sizes(pred,gt),indent=2))
