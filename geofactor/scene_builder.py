"""End-to-end scene builder: world -> render -> perceive -> associate -> factors -> JSON.

The perception stack only sees rendered RGB, instance masks (as a segmenter would give)
and a depth map (as a depth/SfM stage would give). GT never enters `raw` except under the
`gt` key, which run.py only uses for evaluation.
"""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

from . import world as world_gen
from . import render as render_mod
from . import perception, associate, plan as plan_mod, compile_factors


def _shoot(world, view, rng, size):
    r = render_mod.render(world, view, size=size)
    img = Image.fromarray(r["rgb"]).filter(ImageFilter.GaussianBlur(0.6))
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = np.clip(arr * rng.uniform(0.95, 1.05) + rng.normal(0, 0.012, arr.shape), 0, 1)
    img = Image.fromarray((arr * 255).astype(np.uint8))
    depth = r["depth"].copy()
    depth = depth * (1 + rng.normal(0, 0.006, depth.shape))      # depth sensor noise
    holes = rng.random(depth.shape) < 0.01
    depth[holes] = np.inf
    return img, depth, r["instance"]


def build(seed, out_dir, cfg, n_objects=None, n_views=4, size=(640, 480), split="train",
          mask_erode=1, mask_dropout=0.0, merge_prob=0.0, pose_noise=(0.04, 0.015),
          pixel_noise=0.0, inject_swap_errors=0, plan_jitter=2.0):
    rng = np.random.default_rng(seed + 1000)
    n_objects = n_objects or cfg.get("n_objects", 3)
    world = world_gen.generate(seed=seed, n_objects=n_objects, n_views=n_views, size=list(size))
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    labels = [o["category"] for o in world["objects"]]
    obs_by_view, image_names, gt_labels = {}, {}, {}
    views_obs = []
    for vi, wv in enumerate(world["views"]):
        img, depth, instance = _shoot(world, wv, rng, size)
        name = f"{wv['id']}.jpg"
        img.save(out / name, quality=86)
        image_names[wv["id"]] = name
        # pose prior used by the pipeline (noisy); GT pose stays in world only
        pose_obs = np.asarray(wv["pose"], float) + rng.normal(0, [pose_noise[0]] * 3 + [pose_noise[1]] * 3)
        K = np.asarray(wv["K"], float).copy()
        K[0] *= rng.normal(1, 0.02); K[1] *= rng.normal(1, 0.02)
        K[2] += rng.normal(0, 2.5); K[3] += rng.normal(0, 2.5)
        v = {"id": wv["id"], "pose": pose_obs.tolist(), "K": K.tolist(), "size": list(size)}
        views_obs.append((v, depth, instance))
        obs_by_view[wv["id"]] = perception.observe(
            instance, depth, v, rng, labels, erode=mask_erode, dropout=mask_dropout, merge_prob=merge_prob)
        gt_labels[wv["id"]] = render_mod.gt_labels(world, {"view": wv, "depth": depth,
                                                           "instance": instance, "size": list(size)})
    # plan: rendered from the *true* wall/furniture layout (a listing plan), parsed back to pixels
    plan_img, gt_sim = plan_mod.render_plan(world, px_per_m=95.0, theta=float(rng.uniform(-.12, .12)),
                                            offset=(70, 60), jitter=plan_jitter, seed=seed)
    plan_img.save(out / "plan.png")
    image_names["plan"] = "plan.png"
    parsed = plan_mod.parse_plan(plan_img, scale_prior=cfg.get('plan_scale_prior', 100.0))
    # tracking on noisy cuboid hypotheses
    tracks = associate.match_views(obs_by_view)
    view_by_id = {v["id"]: v for v, _, _ in views_obs}
    for t in tracks:
        vm = [(view_by_id[vid], obs_by_view[vid][oi]["mask"]) for vid, oi in t["members"].items()]
        cloud = [obs_by_view[vid][oi]["points"] for vid, oi in t["members"].items()]
        cloud = np.vstack([c for c in cloud if len(c)]) if any(len(c) for c in cloud) else None
        if cloud is not None and len(cloud) > 40:
            # multi-view union: a single view only sees one face, the union sees several
            q = perception.init_cuboid(cloud)
            if q is not None:
                t["q0"] = q
        if t.get("q0") is not None:
            zb = float(np.percentile(cloud[:, 2], 2)) if cloud is not None and len(cloud) else None
            t["q0"] = perception.refine_cuboid(t["q0"], vm, height_grid=cfg.get("height_grid"),
                                               z_bottom=zb)
    swap_log = associate.inject_swap(tracks, rng, inject_swap_errors) if inject_swap_errors else []
    valid = [ti for ti, t in enumerate(tracks) if t.get("q0") is not None]
    track_q0 = [tracks[ti]["q0"] for ti in valid]
    sim = associate.estimate_plan_similarity([q[:3] for q in track_q0],
                                             [f["center_px"] for f in parsed["furniture"]])
    local_assignment = associate.assign_plan(track_q0, parsed["furniture"], sim)
    plan_assignment = [(fi, f"t{valid[li]}", rot) for fi, li, rot in local_assignment]
    n_cand = max(1, len(views_obs) - 2)
    roles = (["candidate"] * n_cand + ["guard", "test"])[:len(views_obs)]
    raw = compile_factors.build_scene(world, obs_by_view, tracks, parsed, plan_assignment, sim, cfg,
                                      image_names, roles, f"syn-{split}-{seed}",
                                      view_poses={v["id"]: v["pose"] for v, _, _ in views_obs})
    raw["split"] = split
    raw["provenance"] = {"seed": seed, "mask_erode": mask_erode, "mask_dropout": mask_dropout,
                         "merge_prob": merge_prob, "pose_noise": list(pose_noise),
                         "swap_errors": swap_log, "plan_scale_source": parsed["scale_source"],
                         "track_count": len(tracks), "gt_sim": {k: (v.tolist() if hasattr(v, "tolist") else v)
                                                                for k, v in gt_sim.items()}}
    raw["gt_views"] = gt_labels
    (out / "scene.json").write_text(json.dumps(raw, indent=2, ensure_ascii=False))
    (out / "plan_parse.json").write_text(json.dumps({k: (v.tolist() if hasattr(v, "tolist") else v)
                                                     for k, v in parsed.items() if k != "walls"},
                                                    indent=2, ensure_ascii=False))
    return raw


def build_many(seeds, out_root, cfg, split="train", **kw):
    rows = []
    for s in seeds:
        raw = build(s, Path(out_root) / f"{split}-{s}", cfg, split=split, **kw)
        rows.append({"seed": s, "path": str(Path(out_root) / f"{split}-{s}" / "scene.json"),
                     "objects": len(raw["objects"]), "factors": len(raw["factors"])})
    return rows
