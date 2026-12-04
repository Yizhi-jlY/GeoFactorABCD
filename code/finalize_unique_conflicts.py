"""Resolve diagnostic rows whose groups were merged transitively in V2.1."""
from __future__ import annotations
import csv, hashlib, json, shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()

def finalize(root:Path=ROOT,attempt:str="attempt_01")->dict:
    pred_path=root/"predictions.json"
    before=sha(pred_path)
    conflict_path=root/"association_conflicts.csv"
    map_path=root/"merged_object_map.json"
    report_path=root/"object_uniqueness_report.json"
    assoc_path=root/"instance_associations.json"
    attempt_dir=root/"REVIEW"/f"{attempt}_unique_fusion"
    attempt_dir.mkdir(parents=True,exist_ok=True)
    for src in (conflict_path,map_path,report_path,assoc_path):
        dst=attempt_dir/src.name
        if dst.exists(): raise FileExistsError(dst)
        shutil.copy2(src,dst)

    mapping=json.loads(map_path.read_text(encoding="utf-8"))
    id_map=mapping["baseline_object_to_v2_1_physical_object_id"]
    rows=list(csv.DictReader(conflict_path.open(encoding="utf-8-sig",newline="")))
    fields=list(rows[0]) if rows else []
    for col in ("final_physical_object_a","final_physical_object_b"):
        if col not in fields: fields.append(col)
    resolved=[]; unresolved=[]
    for row in rows:
        a=row.get("object_a","");b=row.get("object_b","")
        fa,fb=id_map.get(a,a),id_map.get(b,b)
        row["final_physical_object_a"]=fa;row["final_physical_object_b"]=fb
        if fa==fb and row.get("decision") not in {"merged_projection_supported","rejected_same_view_conflict"}:
            row["decision"]="resolved_by_transitive_merge"
            row["reason"]="connected through other independently projection-supported merge edges; this pair did not pass the direct pair gate"
            resolved.append(row)
        elif row.get("decision") in {"unresolved_low_projection_support","rejected_same_view_conflict"} and fa!=fb:
            unresolved.append(row)
    with conflict_path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

    mapping["candidate_resolution_records"]=rows
    mapping["resolved_by_transitive_merge"]=resolved
    mapping["unresolved_or_rejected_candidates"]=unresolved
    map_path.write_text(json.dumps(mapping,ensure_ascii=False,indent=2),encoding="utf-8")

    report=json.loads(report_path.read_text(encoding="utf-8"))
    report["resolved_by_transitive_merge_pairs"]=len(resolved)
    report["unresolved_or_rejected_candidate_pairs"]=len(unresolved)
    report["unresolved_pairs"]=[{"object_a":r.get("object_a"),"object_b":r.get("object_b"),
                                  "final_id_a":r.get("final_physical_object_a"),
                                  "final_id_b":r.get("final_physical_object_b"),
                                  "reason":r.get("reason")} for r in unresolved]
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")

    assoc=json.loads(assoc_path.read_text(encoding="utf-8"))
    old_rejected=[r for r in assoc.get("rejected_edges",[]) if not r.get("decision")]
    assoc["rejected_edges"]=old_rejected+unresolved
    base=json.loads((root/"baseline_v2"/"instance_associations.json").read_text(encoding="utf-8"))
    assoc["n_rejected_association_edges"]=int(base.get("n_rejected_association_edges",len(old_rejected)))+len(unresolved)
    assoc["n_accepted_association_edges"]=int(base.get("n_accepted_association_edges",0))+int(report.get("accepted_additional_group_merges",0))
    assoc["resolved_by_transitive_merge"]=resolved
    assoc["unresolved_identity_candidates"]=unresolved
    assoc_path.write_text(json.dumps(assoc,ensure_ascii=False,indent=2),encoding="utf-8")
    after=sha(pred_path)
    if before!=after: raise RuntimeError("predictions.json changed during conflict-report finalization")
    result={"status":"PASS","resolved_by_transitive_merge":len(resolved),
            "unresolved_or_rejected_candidate_pairs":len(unresolved),
            "predictions_sha256_unchanged":after}
    (root/"REVIEW"/f"unique_conflict_finalization_{attempt}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--attempt",default="attempt_01");args=parser.parse_args()
    print(json.dumps(finalize(attempt=args.attempt),ensure_ascii=False))
