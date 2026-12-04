from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from build_scene_geometry import refine_camera_poses_with_tracks
from geometry_core import pad_transform, project


class PoseRefinementTests(unittest.TestCase):
    def test_cross_view_tracks_refine_camera_pose_in_shared_world(self):
        rng=np.random.default_rng(23)
        K=np.array([[400.,0,259.],[0,400.,259.],[0,0,1.]])
        points=rng.uniform([-0.75,-0.55,3.0],[0.75,0.55,5.0],size=(120,3))
        ext_a=np.concatenate([np.eye(3),np.zeros((3,1))],axis=1)
        ext_true=np.concatenate([np.eye(3),np.array([[-.22],[.02],[0.]])],axis=1)
        uv_a=project(points, K); uv_b=project(points@ext_true[:,:3].T+ext_true[:,3], K)
        world=np.full((2,518,518,3),np.nan,dtype=np.float32)
        for p,xy in zip(points,uv_a):
            x,y=np.rint(xy).astype(int)
            if 0<=x<518 and 0<=y<518: world[0,y,x]=p
        ext_init=np.stack([ext_a,np.concatenate([np.eye(3),np.array([[-.46],[.05],[0.]])],axis=1)])
        transforms=[pad_transform(518,518,target=518,multiple=14) for _ in range(2)]
        with tempfile.TemporaryDirectory() as td:
            tracks=Path(td)/"tracks.csv"
            fields=["source_observation_id","target_observation_id","source_x_px","source_y_px",
                    "target_x_px","target_y_px","fundamental_ransac_inlier"]
            with tracks.open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
                for a,b in zip(uv_a,uv_b):
                    w.writerow({"source_observation_id":"view_a","target_observation_id":"view_b",
                                "source_x_px":a[0],"source_y_px":a[1],"target_x_px":b[0],"target_y_px":b[1],
                                "fundamental_ransac_inlier":"True"})
            refined,report=refine_camera_poses_with_tracks(ext_init,np.stack([K,K]),world,transforms,
                                                            ["view_a","view_b"],tracks,seed=5)
        view_b=next(x for x in report if x["observation_id"]=="view_b")
        self.assertTrue(view_b["applied"],view_b)
        self.assertLess(view_b["reprojection_after_candidate"]["median"],
                        view_b["reprojection_before"]["median"])
        self.assertGreater(view_b["n_ransac_inliers"],80)
        self.assertFalse(np.allclose(refined[1],ext_init[1]))


if __name__=="__main__":unittest.main()
