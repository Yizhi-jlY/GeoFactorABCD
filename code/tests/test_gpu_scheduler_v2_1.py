from __future__ import annotations
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gpu_scheduler_v2_1 import assess,eligible_devices

class SchedulerTests(unittest.TestCase):
    def test_high_utilization_does_not_block_sufficient_vram(self):
        devices=[{"index":0,"free_mib":24576,"utilization_percent":100},
                 {"index":1,"free_mib":8191,"utilization_percent":0}]
        self.assertEqual(eligible_devices(devices,20000),[0])

    def test_oom_gate_remains_vram_based(self):
        devices=[{"index":0,"free_mib":8191,"utilization_percent":0}]
        result=assess(devices,{"unidepth_v2":8192},30720,10)
        self.assertEqual(result["task_decisions"]["unidepth_v2"]["new_policy_eligible_gpu_indices"],[])
        self.assertFalse(result["task_decisions"]["unidepth_v2"]["dispatch_if_task_requested"])

if __name__=="__main__":unittest.main()
