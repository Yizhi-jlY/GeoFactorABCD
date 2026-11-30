"""Contract tests for the perception/plan/pipeline additions (CPU, no model weights)."""
import json
import unittest
from pathlib import Path
import tempfile

import numpy as np

from geofactor import world, render, plan, silhouette, associate, perception
from geofactor.providers.qwen import MockVL, apply_labels, extract_json, label_prompt
from geofactor import calibrate


class TestRender(unittest.TestCase):
    def test_depth_matches_projection(self):
        w = world.generate(seed=1, n_objects=2, n_views=2)
        r = render.render(w, w["views"][0], size=(320, 240))
        self.assertEqual(r["rgb"].shape, (240, 320, 3))
        # most pixels must hit a surface at a positive depth
        fin = np.isfinite(r["depth"])
        self.assertGreater(fin.mean(), 0.9)
        self.assertTrue(np.all(r["depth"][fin] > 0.05))
        g = render.gt_labels(w, r)
        self.assertEqual(len(g["objects"]), len(w["objects"]))
        # every visible point must agree with the depth map within tolerance
        for o in g["objects"]:
            for p in o["points"]:
                if p["visible"]:
                    x, y = int(round(p["xy"][0])), int(round(p["xy"][1]))
                    self.assertAlmostEqual(r["depth"][y, x], p["depth"], delta=0.1)

    def test_occlusion_never_shows_back_faces(self):
        w = world.generate(seed=2, n_objects=1, n_views=1)
        r = render.render(w, w["views"][0], size=(320, 240))
        d = r["depth"]
        self.assertTrue(np.all(np.isnan(d) | (d > 0)))


class TestPlan(unittest.TestCase):
    def test_similarity_roundtrip(self):
        xy = np.array([[0., 0.], [1.0, 0.], [1.0, 2.0]])
        uv = plan.world_to_plan(xy, 95.0, 0.2, (100, 80))
        back = plan.plan_to_world(uv, 95.0, 0.2, (100, 80))
        np.testing.assert_allclose(back, xy, atol=1e-9)
        s, th, t = plan.similarity_from_anchors(xy, uv)
        self.assertAlmostEqual(s, 95.0, places=6)
        self.assertAlmostEqual(th, 0.2, places=6)

    def test_parse_finds_walls_and_furniture(self):
        w = world.generate(seed=4, n_objects=2, n_views=2)
        im, gt = plan.render_plan(w, px_per_m=90.0, theta=0.05, seed=4)
        parsed = plan.parse_plan(im, scale_prior=90.0)
        self.assertGreater(len(parsed["walls"]), 2)
        self.assertEqual(len(parsed["furniture"]), len(w["objects"]))
        self.assertLess(abs(parsed["theta"]), 0.25)


class TestSilhouette(unittest.TestCase):
    def test_signed_distance_signs(self):
        poly = np.array([[0., 0.], [10., 0.], [10., 10.], [0., 10.]])
        inside = silhouette.signed_distance(np.array([[5., 5.]]), poly)
        outside = silhouette.signed_distance(np.array([[15., 5.]]), poly)
        self.assertLess(inside[0], 0)
        self.assertGreater(outside[0], 0)
        self.assertAlmostEqual(abs(outside[0]), 5.0, places=6)

    def test_silhouette_matches_mask(self):
        w = world.generate(seed=6, n_objects=1, n_views=1)
        r = render.render(w, w["views"][0], size=(320, 240))
        oi = 0
        mask = r["instance"] == oi
        r = render.render(w, w["views"][0], size=(320, 240))
        mask = r["instance"] == oi
        iou = silhouette.mask_iou(np.asarray(w["objects"][oi]["q"]), r["view"], mask, mask.shape)
        self.assertGreater(iou, 0.9)


class TestPerceptionAndAssociation(unittest.TestCase):
    def test_init_cuboid_recovers_box(self):
        q = np.r_[[0.2, -0.4, 0.55], np.log([1.4, 0.8, 1.1]), 0.3]
        from geofactor.geometry import cuboid
        pts = cuboid(q)
        cloud = np.repeat(pts, 40, axis=0) + np.random.default_rng(0).normal(0, 0.005, (320, 3))
        est = perception.init_cuboid(cloud)
        np.testing.assert_allclose(np.exp(est[3:6]), np.exp(q[3:6]), rtol=0.12)
        np.testing.assert_allclose(est[:2], q[:2], atol=0.06)

    def test_plan_assignment_prefers_projected_corners(self):
        furn = [{"center_px": [100.0, 100.0], "size_px": [80.0, 40.0], "angle_deg": 0.0}]
        q = np.r_[[0.0, 0.0, 0.5], np.log([0.8, 0.4, 1.0]), 0.0]
        sim = {"s": 100.0, "theta": 0.0, "t": np.array([100.0, 100.0])}
        out = associate.assign_plan([q], furn, sim)
        self.assertEqual(len(out), 1)
        fi, ti, rot = out[0]
        self.assertEqual((fi, ti), (0, 0))

    def test_swap_is_detectable(self):
        tracks = [{"members": {"v0": 0, "v1": 0}}, {"members": {"v0": 1, "v1": 1}}]
        rng = np.random.default_rng(0)
        swaps = associate.inject_swap(tracks, rng, 1)
        self.assertEqual(len(swaps), 1)
        self.assertNotEqual(tracks[0]["members"]["v0"], 0)


class TestQwenContract(unittest.TestCase):
    def test_extract_json_handles_fences(self):
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(extract_json('{"description": "loose brace }"}'), {"description": "loose brace }"})
        with self.assertRaises(ValueError):
            extract_json("not json")

    def test_label_validation_rejects_unknown_id(self):
        raw = {"factors": [{"id": "f1", "role": "candidate"}], "objects": []}
        with self.assertRaises(ValueError):
            apply_labels(raw, {"labels": [{"factor_id": "nope", "visibility": "visible", "confidence": 0.5}]})
        apply_labels(raw, {"labels": [{"factor_id": "f1", "visibility": "visible", "confidence": 0.5}]})

    def test_mock_model_only_for_tests(self):
        m = MockVL(responses=[{"labels": [{"factor_id": "f1", "visibility": "occluded",
                                           "confidence": 0.2, "alternative": None}]}])
        raw = {"factors": [{"id": "f1", "role": "candidate"}], "objects": []}
        out = apply_labels(raw, m.ask_json(label_prompt(raw, ["v0"]), []))
        self.assertEqual(out["factors"][0]["role"], "excluded")


class TestCalibration(unittest.TestCase):
    def test_conformal_coverage(self):
        rng = np.random.default_rng(0)
        resid = np.abs(rng.normal(0, 0.05, 500))
        q = calibrate.conformal_quantile(resid, 0.1)
        self.assertGreater(q, 0.06)
        self.assertLess(q, 0.12)

    def test_interval_none_when_unidentifiable(self):
        self.assertIsNone(calibrate.interval([1.0, 2.0, 3.0], 0.1, identifiable=False))


if __name__ == "__main__":
    unittest.main()
