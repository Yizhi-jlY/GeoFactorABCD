from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from associate_instances import _pair_evidence


def observation(oid,view,offset=0.0,appearance=None,extent=(1.0,.5),visible="full"):
    p=np.array([[offset,0,0],[offset+.05,0,0],[offset,.05,0],[offset,.05,.1]],dtype=np.float32)
    mask=np.ones((20,20),dtype=bool)
    return {"observation_id":oid,"view_id":view,"category":"desk","centroid":p.mean(axis=0),
            "points":p,"appearance":np.asarray(appearance if appearance is not None else [1.,0.]),
            "extent_horizontal":extent,"visible":visible,"truncated":False,
            "mask_original":mask,"occlusion_relations":[],"units":"VGGT units"}


class AssociationEvidenceTests(unittest.TestCase):
    def test_semantic_category_alone_never_merges_different_geometry(self):
        a=observation("a","view_a",0,[1,0],(1,.5))
        b=observation("b","view_b",8,[0,1],(8,4))
        r=_pair_evidence(a,b,.05,{})
        self.assertEqual(r["semantic_compatibility"],1.0)
        self.assertFalse(r["merge_candidate"])
        self.assertLess(r["association_score"],.58)

    def test_combined_geometry_feature_and_appearance_can_merge(self):
        a=observation("a","view_a",0,[1,0],(1,.5))
        b=observation("b","view_b",.01,[1,0],(1.02,.51),"partial")
        tracks={("view_a","view_b"):[{"source_x_px":x,"source_y_px":y,
                "target_x_px":x,"target_y_px":y} for x,y in [(2,2),(5,5),(8,8),(10,10),(12,12),(15,15)]]}
        r=_pair_evidence(a,b,.05,tracks)
        self.assertTrue(r["merge_candidate"])
        self.assertGreaterEqual(r["masked_local_feature_inliers"],4)
        self.assertIn("occlusion_complementarity",r["evidence_components"])

    def test_duplicate_observations_in_one_view_are_rejected(self):
        a=observation("a","same_view",0,[1,0],(1,.5))
        b=observation("b","same_view",0,[1,0],(1,.5))
        r=_pair_evidence(a,b,.05,{})
        self.assertTrue(r["same_view_rejected"])
        self.assertFalse(r["merge_candidate"])


if __name__=="__main__":unittest.main()
