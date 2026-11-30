"""Only reads zip metadata. Avoid __MACOSX resource forks. No private names in report."""
import sys,zipfile,re,json,collections
from pathlib import Path
p=Path(sys.argv[1]); z=zipfile.ZipFile(p)
files=[n for n in z.namelist() if not n.endswith("/") and not n.startswith("__MACOSX/") and not n.split("/")[-1].startswith(".")]
ext=collections.Counter(Path(n).suffix.lower() for n in files)
ids=collections.Counter()
for n in files:
    m=re.search(r'(?:^|/)(\d{2})_[^/]+',n)
    if m and Path(n).suffix.lower() in (".jpg",".jpeg",".png"): ids[m[1]]+=1
r={"zip":p.name,"type_counts":dict(ext),"rooms_with_images":len(ids),"image_counts_per_room":dict(sorted(ids.items())),
   "note":"counts only; no metric GT or camera calibration verified automatically"}
print(json.dumps(r,ensure_ascii=False,indent=2))
