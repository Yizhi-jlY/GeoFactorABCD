from __future__ import annotations
import json,sys,unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

_LOCAL_FROZEN_INPUTS=("predictions.json","instance_associations.json","dimension_annotations.json",
                      "scale_estimate.json")

@unittest.skipUnless(all((ROOT/name).is_file() for name in _LOCAL_FROZEN_INPUTS),
                     "requires local frozen V2.1 artifacts; they are intentionally not in the public repository")
class V21UniqueIntegrationTests(unittest.TestCase):
    def test_each_observation_has_exactly_one_unique_physical_object(self):
        pred=json.loads((ROOT/"predictions.json").read_text(encoding="utf-8"))
        assoc=json.loads((ROOT/"instance_associations.json").read_text(encoding="utf-8"))
        ids=[x["physical_object_id"] for x in pred["objects"]]
        observations=assoc["observation_associations"]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(len({x["observation_id"] for x in observations}),len(observations))
        self.assertEqual(len(observations),119)
        self.assertTrue(all(x.get("is_unique_assignment") for x in observations))
        for obj in pred["objects"]:
            views=[x.split("|inst:")[0] for x in obj.get("observation_ids",[])]
            self.assertEqual(len(views),len(set(views)),obj["physical_object_id"])
            self.assertTrue(obj.get("is_unique"))
        self.assertFalse(pred.get("ground_truth_used",True))

    def test_v2_1_uses_relative_dimensions_when_scale_gate_fails(self):
        scale=json.loads((ROOT/"scale_estimate.json").read_text(encoding="utf-8"))
        pred=json.loads((ROOT/"predictions.json").read_text(encoding="utf-8"))
        if not scale.get("metric_labels_enabled"):
            self.assertTrue(all(d.get("value") is None for o in pred["objects"] for d in o["dimensions"].values()))
            self.assertFalse(scale.get("used_ground_truth",True))

    def test_projected_edges_keep_visibility_and_failure_records(self):
        p=json.loads((ROOT/"dimension_annotations.json").read_text(encoding="utf-8"))
        keys=[(x.get("physical_object_id"),x.get("view_id")) for x in p.get("views",[])]
        self.assertEqual(len(keys),len(set(keys)))
        edges=[e for v in p.get("views",[]) for e in v.get("edges",[])]
        self.assertGreater(len(edges),0)
        self.assertTrue(any(e.get("status")=="projection_mismatch" for e in edges))
        self.assertFalse(p.get("ground_truth_used",True))

if __name__=="__main__":unittest.main()
