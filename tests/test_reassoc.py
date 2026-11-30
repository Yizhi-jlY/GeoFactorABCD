"""Contract tests for C's atomic cross-view instance re-association edit space.

A single ``inject_swap`` exchanges two tracks' membership in ONE view, which
mis-binds that view's silhouette contour AND back-projected points at once. The
compound choice must undo the whole view atomically, keep object-level priors
attached to their object, and be gated by disjoint guard evidence.
"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from geofactor import problem, scene_builder, solve
from geofactor.feedback import reassociation_actions, repair_reassoc


class TestReassociation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.cfg = json.loads((root / "configs" / "p1_cover.json").read_text())
        with tempfile.TemporaryDirectory() as d:
            cls.raw = scene_builder.build(4242, Path(d) / "s", cls.cfg,
                                          n_objects=3, n_views=4, split="test")

    def _group_ids(self, p):
        return ([f["id"] for f in p.factors if f["role"] in ("mandatory", "candidate")],
                [f["id"] for f in p.factors if f["role"] == "guard"])

    def test_compound_choice_exactly_undoes_pairwise_swap(self):
        p = problem.Problem(self.raw)
        ids, _ = self._group_ids(p)
        acts = [a for a in reassociation_actions(p) if len(a["touched"]) >= 4]
        self.assertTrue(acts, "expected at least one view binding silhouette + points")
        act = acts[0]
        base = solve.loss(p, p.x0, ids, self.cfg, {})
        bad = solve.loss(p, p.x0, ids, self.cfg, act["choices"])
        self.assertGreater(bad, base, "swapping a whole view must raise the fit loss")

        # A corrupted scene is the same as applying the swap to the factor's object field.
        corrupt = copy.deepcopy(self.raw)
        by_id = {f["id"]: f for f in corrupt["factors"]}
        for fid, ch in act["choices"].items():
            by_id[fid]["object"] = ch["object"]
        pc = problem.Problem(corrupt)
        fix = next(a for a in reassociation_actions(pc)
                   if a["view"] == act["view"] and {a["a"], a["b"]} == {act["a"], act["b"]})
        loss_bad = solve.loss(pc, pc.x0, ids, self.cfg, {})
        loss_fix = solve.loss(pc, pc.x0, ids, self.cfg, fix["choices"])
        self.assertLess(loss_fix, loss_bad)
        self.assertAlmostEqual(loss_fix, base, places=8,
                               msg="the compound action must restore the exact original binding")

    def test_actions_never_rebind_object_level_priors(self):
        p = problem.Problem(self.raw)
        for act in reassociation_actions(p):
            for fid in act["touched"]:
                f = p.byid[fid]
                self.assertIn(f["kind"], ("silhouette", "points", "pixel", "line"))
                self.assertIsNotNone(f.get("view"))
            for fid in act["choices"]:
                self.assertNotIn(p.byid[fid]["kind"], ("size_prior", "floor", "plan_point"))

    def test_repair_reassoc_accepts_swap_under_disjoint_guard(self):
        p = problem.Problem(self.raw)
        ids, guard = self._group_ids(p)
        self.assertTrue(guard)
        self.assertFalse(set(ids) & set(guard))
        act = next(a for a in reassociation_actions(p) if len(a["touched"]) >= 4)
        corrupt = copy.deepcopy(self.raw)
        by_id = {f["id"]: f for f in corrupt["factors"]}
        for fid, ch in act["choices"].items():
            by_id[fid]["object"] = ch["object"]
        pc = problem.Problem(corrupt)
        x0 = solve.fit(pc, ids, self.cfg).x
        _, _, history, meta = repair_reassoc(pc, x0, ids, guard, self.cfg, action_budget=12)
        self.assertTrue(meta["accepted"])
        self.assertEqual(len(history), meta["n_actions"])
        self.assertTrue(any(h["accepted"] for h in history))
        # every evaluated action records train/guard losses and the size jump for audit
        for h in history:
            self.assertIn("guard_after", h)
            self.assertIn("max_log_size_jump", h)


if __name__ == "__main__":
    unittest.main()
