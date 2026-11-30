"""Plot from actual run JSON. No fabricated results; synthetic visualization only."""
import sys,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from geofactor.geometry import cuboid
from geofactor.assemble import EDGES
p=Path(sys.argv[1]); r=json.loads(p.read_text())
fig=plt.figure(figsize=(11,6),layout="constrained")
ax=fig.add_subplot(121,projection="3d")
rr=next(a for a in r["records"] if a["method"]=="C")
for i,o in enumerate(rr["predictions"]):
    q=np.r_[o["center_m"],np.log(o["size_m"]),o["yaw_rad"]]
    for j,k in EDGES:
        pts=cuboid(q)[[j,k]]
        ax.plot(*pts.T,color=["#277DA1","#E07A5F"][i%2],lw=2)
    ax.text(*o["center_m"],o["category"],fontsize=9)
ax.set(xlabel="x (m)",ylabel="y (m)",zlabel="z (m)",title="C: fitted cuboids (synthetic)")
ax.set_box_aspect((3,2,2))
b=fig.add_subplot(122)
m=[x["method"] for x in r["records"]]; err=[100*x["metrics"]["mape"] for x in r["records"]]
b.barh(m,err,color="#277DA1")
b.invert_yaxis();b.set(xlabel="Matched size MAPE (%)",title="One generated scene only")
b.grid(axis="x",alpha=.25)
for i,v in enumerate(err): b.text(v+.015,i,f"{v:.2f}%",va="center")
b.set_xlim(0,max(err)*1.35)
fig.suptitle("P0 software validation · seed 42 · not a research benchmark",fontsize=14)
fig.savefig(sys.argv[2],dpi=160)
