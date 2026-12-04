"""VRAM-first, non-preemptive GPU admission helpers for OfficeBlind V2.1."""
from __future__ import annotations


def eligible_devices(devices: list[dict], min_free_mib: int) -> list[int]:
    """Utilization is telemetry only; it never rejects a device by itself."""
    return sorted(int(d["index"]) for d in devices if int(d["free_mib"]) >= min_free_mib)


def legacy_eligible_devices(devices: list[dict], min_free_mib: int,
                            max_utilization_percent: int) -> list[int]:
    return sorted(int(d["index"]) for d in devices
                  if int(d["free_mib"]) >= min_free_mib
                  and int(d["utilization_percent"]) <= max_utilization_percent)


def assess(devices: list[dict], thresholds_mib: dict[str, int],
           legacy_min_free_mib: int, legacy_max_utilization_percent: int) -> dict:
    old = legacy_eligible_devices(devices, legacy_min_free_mib, legacy_max_utilization_percent)
    decisions = {}
    for task, threshold in thresholds_mib.items():
        new = eligible_devices(devices, int(threshold))
        decisions[task] = {"minimum_free_vram_mib": int(threshold),
                           "new_policy_eligible_gpu_indices": new,
                           "legacy_policy_eligible_gpu_indices": old,
                           "eligible_despite_high_utilization": [
                               int(d["index"]) for d in devices
                               if int(d["index"]) in new and int(d["utilization_percent"]) > legacy_max_utilization_percent],
                           "dispatch_if_task_requested": bool(new)}
    return {"legacy_policy": {"minimum_free_vram_mib": legacy_min_free_mib,
                              "maximum_utilization_percent": legacy_max_utilization_percent},
            "utilization_is_hard_blocker": False,
            "free_vram_is_hard_blocker": True,
            "task_decisions": decisions}
