from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path
import yaml

from gpu_scheduler_v2_1 import assess

ROOT=Path(__file__).resolve().parents[1]
policy=yaml.safe_load((ROOT/"gpu_scheduler_policy.yaml").read_text(encoding="utf-8"))
current=json.loads((ROOT/"REVIEW"/"gpu_snapshot_current.json").read_text(encoding="utf-8"))
baseline_run=json.loads((ROOT/"baseline_v2"/"inference_runs"/"run_001"/"run.json").read_text(encoding="utf-8"))
weights=json.loads((ROOT/"baseline_v2"/"model_weights_manifest.json").read_text(encoding="utf-8"))
by_task={"qwen3_vl_4b":0,"sam3":0,"unidepth_v2":0,"vggt_window_8":0}
for item in weights.get("files",[]):
    p=item["path"].lower()
    key="qwen3_vl_4b" if "qwen" in p else "sam3" if "sam3" in p else "unidepth_v2" if "unidepth" in p else "vggt_window_8" if "vggt" in p else None
    if key: by_task[key]+=int(item.get("bytes",0))
thresholds=policy["estimated_task_thresholds_mib"]
legacy=baseline_run.get("gpu_wait_policy",{})
decision=assess(current["gpus"],thresholds,int(legacy.get("minimum_free_memory_mib",30720)),
                int(legacy.get("maximum_utilization_percent",10)))
history=[]
for line in (ROOT/"REVIEW"/"v2_gpu_wait_snapshots.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip(): history.append(json.loads(line))
history_first=history[0] if history else {}
history_gpus=history_first.get("gpu_snapshot",[])
old_mem_ready=[g for g in history_gpus if int(g.get("free_mib",0))>=30720]
new_light_ready=[g for g in history_gpus if int(g.get("free_mib",0))>=thresholds["unidepth_v2"]]
audit={"created_utc":datetime.now(timezone.utc).isoformat(),
    "scheduler_policy":"opportunistic Vram-first; utilization is logged but not a hard admission gate",
    "this_v2_1_run":{"gpu_forward_requested":False,"gpu_allocated":False,
        "wait_reason":"no GPU task requested; V2 frozen Qwen/SAM3/UniDepth/VGGT artifacts were reused",
        "processes_preempted_or_stopped":0,"cpu_postprocess_only":True},
    "current_gpu_snapshot":current,
    "task_weight_footprint_bytes":by_task,
    "task_thresholds_and_admission":decision,
    "threshold_basis":policy["threshold_basis"],
    "peak_vram_measured_for_these_tasks":False,
    "out_of_memory_statement":"No model forward was launched in V2.1, so no new OOM risk was introduced. Configured thresholds are conservative planning guards, not measured peak memory.",
    "historical_v2_gate_audit":{"legacy_policy":baseline_run.get("gpu_wait_policy"),
        "observed_snapshot":history_first,
        "memory_ready_by_30_gib":len(old_mem_ready),
        "memory_ready_for_light_unidepth_by_new_threshold":len(new_light_ready),
        "memory_ready_but_blocked_by_legacy_utilization_gate":sum(1 for g in old_mem_ready if int(g.get("utilization_percent",0))>10),
        "interpretation":"The 30 GiB snapshot included GPU 0 with 31,491 MiB free and 100% utilization. The old 10% utilization gate rejected it; the V2.1 rule would admit it for tasks whose VRAM threshold is met. The 34/38 GiB queues were memory-threshold blocked at that snapshot."},
    "ground_truth_used":False}
out=ROOT/"gpu_scheduler_audit.json"
if out.exists(): raise FileExistsError(out)
out.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"status":"AUDIT_WRITTEN","current_gpus":len(current["gpus"]),
    "new_policy_util_gate":False,"gpu_forward_requested":False,
    "historical_30g_free_memory_but_util_blocked":audit["historical_v2_gate_audit"]["memory_ready_but_blocked_by_legacy_utilization_gate"]}))
