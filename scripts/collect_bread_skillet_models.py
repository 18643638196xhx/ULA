#!/usr/bin/env python3
"""Collect one successful expert demo per bread model and arm, covering all pans.

Asset identities are set only to construct the offline collection scenes. The
privileged benchmark expert supplies demonstrations; deployment selects their
measured RGB-D templates without reading simulator identities or object poses.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adapters.pillbottle_compiled_runner import _load_pillbottle_script
from adapters.unified_plan_a.pilot_runners import _make_cfg, _extract_head_rgbd
from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.runtime_frame_calibration import pose_wxyz_to_matrix
from build_bread_skillet_demo_bank import supplement_existing


@contextmanager
def collection_models(bread_id, skillet_id):
    original = np.random.choice

    def choice(values, size=None, replace=True, p=None):
        array = np.asarray(values)
        if size is None and array.shape == (5,) and np.array_equal(array, [0, 1, 3, 5, 6]):
            return int(bread_id)
        if size is None and array.shape == (4,) and np.array_equal(array, [0, 1, 2, 3]):
            return int(skillet_id)
        return original(values, size=size, replace=replace, p=p)

    np.random.choice = choice
    try:
        yield
    finally:
        np.random.choice = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-attempts", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bread-models", nargs="+", type=int, default=[0, 1, 3, 5, 6])
    parser.add_argument("--arms", nargs="+", choices=["left", "right"], default=["left", "right"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extra-manifest", type=Path, action="append", default=[])
    parser.add_argument("--skillet-grasp-offset", type=float, default=0.,
                        help="Offline expert grasp depth correction in metres; benchmark control is unchanged")
    parser.add_argument("--minimum-skillet-clearance", type=float, default=0.,
                        help="Offline expert: keep the held pan functional point above the observed table")
    parser.add_argument("--bread-placement-distance", type=float, default=0.,
                        help="Offline expert release distance, with preplace 1 cm farther away")
    args = parser.parse_args()
    output = args.output.resolve()
    extra_manifests = [path.resolve() for path in args.extra_manifest]
    output.mkdir(parents=True, exist_ok=args.resume)
    mod = _load_pillbottle_script()
    os.chdir(ROOT / "tra_pipe/RoboTwin")
    from envs.place_bread_skillet import place_bread_skillet

    manifest = output / "manifest.json"
    entries = json.loads(manifest.read_text())["entries"] if args.resume and manifest.exists() else []
    known_names = {entry["name"] for entry in entries}
    for extra in extra_manifests:
        for entry in json.loads(extra.read_text())["entries"]:
            if entry["name"] not in known_names:
                entries.append(entry)
                known_names.add(entry["name"])
    attempts_path = output / "attempts.json"
    attempts = json.loads(attempts_path.read_text()) if args.resume and attempts_path.exists() else []
    entries = supplement_existing(entries, Path("/root/autodl-tmp/data/ula_demo_rgbd"))
    profile = f"g{args.skillet_grasp_offset:.4f}_h{args.minimum_skillet_clearance:.4f}_p{args.bread_placement_distance:.4f}"
    attempted = {(a["name"], a["seed"], a.get("teacher_profile",
                  f"g{a.get('teacher_skillet_grasp_offset_m', 0.):.4f}_h{a.get('teacher_minimum_skillet_clearance_m', 0.):.4f}_p0.0000"))
                 for a in attempts}
    wanted = {(role, arm, model) for arm in args.arms for role, models in
              (("bread", args.bread_models), ("skillet", [0, 1, 2, 3])) for model in models}

    def coverage():
        return {(role, e["skillet_arm"], e[f"{role}_model"])
                for e in entries for role in ("bread", "skillet")}

    def save():
        manifest.write_text(json.dumps({
            "schema": "ula_bread_skillet_demonstrations_v1", "entries": entries,
            "requested_roles": len(wanted), "covered_roles": len(wanted & coverage()),
            "complete": wanted <= coverage(),
        }, indent=2))

    save()
    jobs = []
    for arm in args.arms:
        for bread_id in args.bread_models:
            for skillet_id in [0, 1, 2, 3]:
                jobs.append(("bread", bread_id, arm, bread_id, skillet_id))
        for skillet_id in [0, 1, 2, 3]:
            for bread_id in args.bread_models:
                jobs.append(("skillet", skillet_id, arm, bread_id, skillet_id))
    for role, model, arm, bread_id, skillet_id in jobs:
            if (role, arm, model) in coverage():
                continue
            name = f"bread{bread_id}_skillet{skillet_id}_{arm}"
            directory = output / name
            directory.mkdir(exist_ok=args.resume)
            found = False
            for seed in range(args.seed, args.seed + args.max_attempts):
                if (name, seed, profile) in attempted:
                    continue
                task = place_bread_skillet()
                row = dict(name=name, seed=seed, bread_model=bread_id,
                           skillet_model=skillet_id, skillet_arm=arm, success=False,
                           teacher_profile=profile)
                try:
                    cfg = _make_cfg(mod, "demo_clean", "Place the bread onto the skillet.", directory, 1000)
                    cfg.update(save_path=str(directory), save_freq=15,
                               task_name="place_bread_skillet")
                    cfg["camera"].update(collect_head_camera=True, collect_wrist_camera=True)
                    cfg["data_type"].update(rgb=True, depth=True, endpose=True, qpos=True,
                                            mesh_segmentation=False, actor_segmentation=False)
                    with collection_models(bread_id, skillet_id):
                        task.setup_demo(now_ep_num=seed, seed=seed, **cfg)
                    actual_arm = "right" if task.skillet.get_pose().p[0] > 0 else "left"
                    if actual_arm != arm:
                        row["reason"] = "other_arm_scene"
                        continue
                    task.save_data = True
                    task._take_picture()
                    if args.bread_placement_distance:
                        original_place = task.place_actor

                        def place(actor, *positional, **keywords):
                            if actor is task.bread:
                                keywords.update(pre_dis=args.bread_placement_distance + .01,
                                                dis=args.bread_placement_distance)
                            return original_place(actor, *positional, **keywords)

                        task.place_actor = place
                        row["teacher_bread_place_distances_m"] = [args.bread_placement_distance + .01,
                                                                 args.bread_placement_distance]
                    if args.minimum_skillet_clearance:
                        _, depth, intrinsic, extrinsic = _extract_head_rgbd(task)
                        world, valid = world_points_image(depth, intrinsic, extrinsic)
                        minimum_z = visual_table_height(world, valid) + args.minimum_skillet_clearance
                        original_move = task.move_to_pose

                        def transport(arm_tag, target_pose):
                            target = np.asarray(target_pose, dtype=float).copy()
                            if str(arm_tag) == arm:
                                hand = pose_wxyz_to_matrix(task.get_arm_pose(arm_tag))
                                point = np.asarray(task.skillet.get_functional_point(0, "matrix"))
                                predicted = pose_wxyz_to_matrix(target) @ np.linalg.solve(hand, point)
                                lift = max(0., minimum_z - float(predicted[2, 3]))
                                target[2] += lift
                                row["teacher_transport_added_lift_m"] = lift
                            return original_move(arm_tag, target)

                        task.move_to_pose = transport
                        row["teacher_minimum_skillet_clearance_m"] = args.minimum_skillet_clearance
                    if args.skillet_grasp_offset:
                        original_grasp = task.grasp_actor

                        def grasp(actor, *positional, **keywords):
                            if actor is task.skillet:
                                keywords["grasp_dis"] = args.skillet_grasp_offset
                            return original_grasp(actor, *positional, **keywords)

                        task.grasp_actor = grasp
                        row["teacher_skillet_grasp_offset_m"] = args.skillet_grasp_offset
                    task.play_once()
                    legal, _ = task.planned_joints_legal()
                    row.update(plan_success=bool(task.plan_success),
                               task_success=bool(task.check_success()), legal_joints=bool(legal))
                    row["final_evaluation"] = {
                        "bread_xyz": np.asarray(task.bread.get_pose().p).tolist(),
                        "skillet_fp": np.asarray(task.skillet.get_functional_point(0)).tolist(),
                    }
                    row["success"] = all(row[k] for k in ("plan_success", "task_success", "legal_joints"))
                    if row["success"]:
                        task.merge_pkl_to_hdf5_video(instructions=["Place the bread onto the skillet."])
                        demo = directory / "data" / f"episode_{seed:07d}.hdf5"
                        if not demo.is_file():
                            raise RuntimeError("Successful teacher did not produce its HDF5")
                        entry = dict(row, demo=str(demo), teacher_uses_object_truth=True,
                                     runtime_uses_object_truth=False)
                        entries.append(entry)
                        (directory / "metadata.json").write_text(json.dumps(entry, indent=2))
                        found = True
                except Exception as exc:
                    row["reason"] = f"{type(exc).__name__}:{exc}"
                    traceback.print_exc()
                finally:
                    attempts.append(row)
                    attempted.add((name, seed, profile))
                    (output / "attempts.json").write_text(json.dumps(attempts, indent=2))
                    try:
                        if hasattr(task, "folder_path"):
                            task.remove_data_cache()
                        task.close_env(clear_cache=True)
                    except Exception:
                        pass
                print("[model-demo]", json.dumps(row), flush=True)
                if found:
                    break
            if not found:
                print(f"[model-demo] MISSING {name}", flush=True)
            save()
    return 0 if wanted <= coverage() else 1


if __name__ == "__main__":
    raise SystemExit(main())
