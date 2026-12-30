#!/usr/bin/env python3
"""Build a 11-model demo_clean RGB-D pointcloud template bank for place_container_plate."""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN = ROOT / "tra_pipe/RoboTwin"
sys.path[:0] = [str(ROOT), str(ROBOTWIN), str(ROBOTWIN / "envs/curobo/src")]

from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.handover.initial_depth import split_depth_masks
from adapters.pillbottle_compiled_runner import _load_pillbottle_script

MODELS = [
    ("002_bowl", 1, "bowl_1_points_world"),
    ("002_bowl", 2, "bowl_2_points_world"),
    ("002_bowl", 3, "bowl_3_points_world"),
    ("002_bowl", 5, "bowl_5_points_world"),
    ("021_cup", 1, "cup_1_points_world"),
    ("021_cup", 2, "cup_2_points_world"),
    ("021_cup", 3, "cup_3_points_world"),
    ("021_cup", 4, "cup_4_points_world"),
    ("021_cup", 5, "cup_5_points_world"),
    ("021_cup", 6, "cup_6_points_world"),
    ("021_cup", 7, "cup_7_points_world"),
]


@contextmanager
def _force_container_model(family: str, model_id: int):
    orig = np.random.choice
    fam_pool = np.asarray(["002_bowl", "021_cup"])
    id_pool = np.asarray([1, 2, 3, 5] if family == "002_bowl" else [1, 2, 3, 4, 5, 6, 7])

    def choice(a, size=None, replace=True, p=None):
        arr = np.asarray(a)
        if arr.shape == fam_pool.shape and np.array_equal(arr, fam_pool):
            return family
        if arr.shape == id_pool.shape and np.array_equal(arr, id_pool):
            return int(model_id)
        return orig(a, size=size, replace=replace, p=p)

    np.random.choice = choice
    try:
        yield
    finally:
        np.random.choice = orig


def main():
    old_cwd = os.getcwd()
    os.chdir(ROBOTWIN)
    mod = _load_pillbottle_script()
    from envs.place_container_plate import place_container_plate

    fake_args = SimpleNamespace(
        task_config="demo_clean",
        arm=None,
        camera_shader="default",
        render_freq=0,
        clear_cache_freq=1,
        eval_video_log=False,
        video=False,
        randomized=False,
        seed=0,
        episodes=1,
        output=ROOT / "derived/pointcloud_templates/place_container_plate",
        instruction="Place the container onto the plate.",
        object_prompt="bowl|cup|container|mixing bowl",
        target_prompt="plate|dish|tray|dinner plate",
        max_vla_steps=400,
    )
    cfg = mod.task_config(fake_args)
    cfg["need_plan"] = False
    cfg["render_freq"] = 0
    cfg["save_data"] = False

    bank = {}
    try:
        for family, model_id, key in MODELS:
            task = place_container_plate()
            try:
                with _force_container_model(family, model_id):
                    task.setup_demo(now_ep_num=0, seed=0, **cfg)
                obs = task.get_obs()
                cam = obs["observation"]["head_camera"]
                depth = np.asarray(cam["depth"], dtype=float)
                if depth.size and float(np.nanmax(depth)) < 20.0:
                    depth = depth * 1000.0
                intr = np.asarray(cam["intrinsic_cv"], dtype=float)
                ext = np.asarray(cam["extrinsic_cv"], dtype=float)
                world, valid = world_points_image(depth, intr, ext)
                table_z = visual_table_height(world, valid)
                fg = valid & (world[..., 2] > table_z + 0.005)
                masks = split_depth_masks(fg, world)
                c_xy = np.asarray(task.container.get_pose().p[:2], dtype=float)
                best_pts = None
                best_dist = float("inf")
                for m in masks:
                    pts = world[m]
                    if len(pts) < 20:
                        continue
                    dist = float(np.linalg.norm(np.median(pts[:, :2], axis=0) - c_xy))
                    if dist < best_dist:
                        best_dist = dist
                        best_pts = pts
                assert best_pts is not None and best_dist < 0.08, f"failed {key}: dist={best_dist}"
                bank[key] = best_pts.astype(np.float32)
                ext_m = best_pts.max(axis=0) - best_pts.min(axis=0)
                print(f"[bank] {key:22s} n={len(best_pts):4d} dist={best_dist:.4f}m size_xyz={ext_m.round(4).tolist()}", flush=True)
            finally:
                try:
                    task.close_env()
                except Exception:
                    pass
    finally:
        os.chdir(old_cwd)

    out_path = ROOT / "derived/pointcloud_templates/place_container_plate/container_bank.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **bank)
    print(f"Saved {len(bank)} templates to {out_path}", flush=True)


if __name__ == "__main__":
    main()
