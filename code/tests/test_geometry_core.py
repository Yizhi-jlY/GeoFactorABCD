from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from geometry_core import (camera_to_world, estimate_floor_frame, estimate_global_scale,
                           intrinsics_network_to_original, pad_transform, project,
                           reprojection_audit, robust_obb, transform_points_world_to_room,
                           wall_plane_lwh_mapping, geometry_model_for_category,
                           fuse_per_view_extents, evidence_adjusted_axis_confidence,
                           world_to_camera)
from merge_vggt_chunks import fit_similarity_ransac
from build_scene_geometry import _fundamental_from_poses


class GeometryCoreTests(unittest.TestCase):
    def test_pad_transform_keeps_portrait_content_and_maps_intrinsics(self):
        tr = pad_transform(720, 1280)
        self.assertEqual((tr.resized_width, tr.resized_height), (294, 518))
        self.assertEqual(tr.pad_left, 112)
        self.assertEqual(tr.pad_top, 0)
        Knet = np.array([[420.0, 0, 259.0], [0, 420.0, 259.0], [0, 0, 1.0]])
        Korig = intrinsics_network_to_original(Knet, tr)
        self.assertGreater(Korig[0, 0], 900.0)
        self.assertAlmostEqual(Korig[1, 2], 1280 / 2, delta=5.0)

    def test_world_to_camera_and_inverse(self):
        ext = np.array([[1, 0, 0, -1], [0, 1, 0, 2], [0, 0, 1, -3]], dtype=float)
        c2w = camera_to_world(ext)
        self.assertTrue(np.allclose(c2w[:3, 3], [1, -2, 3]))
        point = np.array([[1.0, 2.0, 5.0]])
        self.assertTrue(np.allclose(world_to_camera(point, ext), [[0, 4, 2]]))

    def test_pose_fundamental_accepts_json_matrix_lists(self):
        e1=[[1,0,0,0],[0,1,0,0],[0,0,1,0]]
        e2=[[1,0,0,-.2],[0,1,0,0],[0,0,1,0]]
        K=[[420,0,259],[0,420,259],[0,0,1]]
        F=_fundamental_from_poses(e1,e2,K,K)
        self.assertEqual(F.shape,(3,3))
        self.assertTrue(np.isfinite(F).all())
        self.assertGreater(np.linalg.norm(F),0)

    def test_vggt_self_reprojection_audit(self):
        h, w = 32, 40
        K = np.array([[25.0, 0, 20.0], [0, 25.0, 16.0], [0, 0, 1.0]])
        yy, xx = np.mgrid[:h, :w]
        points = np.stack([(xx - 20) / 25.0, (yy - 16) / 25.0, np.ones_like(xx)], axis=-1)
        ext = np.concatenate([np.eye(3), np.zeros((3, 1))], axis=1)
        audit = reprojection_audit(points, ext, K, stride=4)
        self.assertLess(audit["median_px"], 1e-5)

    def test_robust_joint_scale_resists_pixel_outliers(self):
        rng = np.random.default_rng(7)
        true_scale = 1.72
        vggt, uni, conf = [], [], []
        for _ in range(6):
            d = rng.uniform(0.8, 5.0, size=(48, 48)).astype(np.float32)
            u = (true_scale * d * (1 + rng.normal(0, 0.01, size=d.shape))).astype(np.float32)
            c = np.ones_like(d, dtype=np.float32)
            bad = rng.random(d.shape) < 0.08
            u[bad] *= 4.5
            vggt.append(d); uni.append(u); conf.append(c)
        result = estimate_global_scale(vggt, uni, conf, seed=3, max_samples_per_view=1500)
        self.assertAlmostEqual(result["scale"], true_scale, delta=0.06)
        self.assertEqual(result["n_views"], 6)
        self.assertFalse(result["used_ground_truth"])
        self.assertIn("Huber", result["objective"])

    def test_floor_normal_orients_toward_cameras(self):
        yy, xx = np.mgrid[:64, :64]
        p = np.stack([xx / 64.0, yy / 64.0, np.zeros_like(xx)], axis=-1).astype(float)
        conf = np.ones((64, 64), dtype=float)
        tr = pad_transform(64, 64, target=64, multiple=1)
        c2w = np.eye(4); c2w[:3, 3] = [0.5, 0.5, 2.0]
        result = estimate_floor_frame([p], [conf], [tr], [c2w], iterations=100)
        self.assertEqual(result["status"], "candidate_floor_aligned")
        self.assertGreater(result["z_up_world"][2], 0.9)

    def test_obb_keeps_height_on_vertical_axis(self):
        x = np.linspace(-1.5, 1.5, 11)
        y = np.linspace(-0.5, 0.5, 7)
        z = np.linspace(0.0, 0.5, 4)
        p = np.array(np.meshgrid(x, y, z)).reshape(3, -1).T
        result = robust_obb(p)
        self.assertAlmostEqual(result["L"], 2.94, delta=0.08)
        self.assertAlmostEqual(result["W"], 0.98, delta=0.08)
        self.assertAlmostEqual(result["H"], 0.49, delta=0.08)
        self.assertEqual(result["local_axes_room"]["H"], [0.0, 0.0, 1.0])

    def test_wall_plane_basis_maps_height_to_most_vertical_basis(self):
        u_vertical=wall_plane_lwh_mapping({"basis_u":[0.0,0.0,-1.0],"basis_v":[1.0,0.0,0.0],
                                           "normal":[0.0,-1.0,0.0],"plane_extents":[2.0,.5]})
        self.assertEqual(u_vertical["relative_extents"],{"L":.5,"W":None,"H":2.0})
        self.assertEqual(u_vertical["vertical_basis"],"basis_u")
        self.assertEqual(u_vertical["edge_pairs"],{"L":[(0,2),(1,3)],"H":[(0,1),(2,3)]})
        self.assertAlmostEqual(abs(u_vertical["axes"]["L"][2]),0.0)
        self.assertAlmostEqual(abs(u_vertical["axes"]["H"][2]),1.0)
        v_vertical=wall_plane_lwh_mapping({"basis_u":[1.0,0.0,0.0],"basis_v":[0.0,0.0,1.0],
                                           "normal":[0.0,-1.0,0.0],"plane_extents":[.5,2.0]})
        self.assertEqual(v_vertical["relative_extents"],{"L":.5,"W":None,"H":2.0})
        self.assertEqual(v_vertical["vertical_basis"],"basis_v")
        self.assertEqual(v_vertical["edge_pairs"],{"L":[(0,1),(2,3)],"H":[(0,2),(1,3)]})

    def test_furniture_category_is_not_flattened_by_generic_fixed_structure_hint(self):
        self.assertEqual(geometry_model_for_category("cabinet",qwen_fixed_structure_hint=True),
                         "observed_surface_obb")
        self.assertEqual(geometry_model_for_category("bookcase",qwen_fixed_structure_hint=True),
                         "observed_surface_obb")
        self.assertEqual(geometry_model_for_category("whiteboard"),"wall_plane")
        self.assertEqual(geometry_model_for_category("window"),"wall_plane")

    def test_per_view_extent_fusion_uses_median_and_falls_back_when_views_are_sparse(self):
        def line_points(span):
            x=np.linspace(-span/2,span/2,101)
            return np.stack([x,np.zeros_like(x),np.zeros_like(x)],axis=1)
        axes={"L":[1,0,0],"W":[0,1,0],"H":[0,0,1]}
        fused=fuse_per_view_extents([line_points(2.0),line_points(2.1),line_points(8.0)],
                                    axes,{"L":8.0,"W":.4,"H":.5},min_views=3,seed=9)
        self.assertAlmostEqual(fused["extents"]["L"],2.016,delta=1e-9)
        self.assertEqual(fused["view_count"]["L"],3)
        self.assertEqual(fused["method_by_axis"]["L"],"median_of_complete_view_2_98_spans_pooled_outlier")
        self.assertIsNotNone(fused["ci95"]["L"])
        consistent=fuse_per_view_extents([line_points(2.0),line_points(2.1),line_points(2.0)],
                                         axes,{"L":2.0,"W":.4,"H":.5},min_views=3,seed=9)
        self.assertEqual(consistent["extents"]["L"],2.0)
        self.assertEqual(consistent["method_by_axis"]["L"],"pooled_extent_consistent_with_complete_view_spread")
        self.assertIsNone(consistent["ci95"]["L"])
        sparse=fuse_per_view_extents([line_points(2.0),line_points(2.1)],
                                     axes,{"L":8.0,"W":.4,"H":.5},min_views=3,seed=9)
        self.assertEqual(sparse["extents"]["L"],8.0)
        self.assertEqual(sparse["method_by_axis"]["L"],"pooled_visible_surface_fallback_insufficient_complete_views")

    def test_observed_extent_confidence_grows_with_consistent_views_and_scope_stays_separate(self):
        cabinet=evidence_adjusted_axis_confidence(.98,.633,9,.556,.889,4,[.415,.644])
        self.assertGreater(cabinet["score"],.98)
        self.assertLess(cabinet["scope_confidence"],.5)
        self.assertAlmostEqual(cabinet["scope_confidence"],(4/9)*(.5+.5*.889),delta=1e-12)
        monitor=evidence_adjusted_axis_confidence(.946,.212,11,.091,.909,10,[.190,.236])
        self.assertGreater(monitor["score"],.946)
        whiteboard=evidence_adjusted_axis_confidence(.656,.397,7,1.0,1.0,None,None)
        self.assertEqual(whiteboard["score"],.656)
        self.assertEqual(whiteboard["scope_confidence"],0.0)

    def test_chunk_similarity_alignment_rejects_outliers(self):
        rng = np.random.default_rng(12)
        src = rng.normal(size=(500, 3))
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        scale = 2.3; trans = np.array([0.5, -2.0, 1.2])
        dst = scale * (src @ q.T) + trans
        dst[:60] += rng.normal(0, 10, size=(60, 3))
        fit = fit_similarity_ransac(src, dst, seed=22, iterations=250)
        self.assertAlmostEqual(fit["scale"], scale, delta=0.03)
        self.assertGreater(fit["inlier_ratio"], 0.85)
        self.assertLess(fit["median_residual_target_units"], 1e-5)


if __name__ == "__main__":
    unittest.main()
