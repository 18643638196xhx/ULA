"""Extract zero-CAD, zero-truth compiled rules (left & right) from live press_stapler demos."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import yaml

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
if str(ULA_ROOT) not in sys.path:
    sys.path.insert(0, str(ULA_ROOT))

from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.pillbottle_compiled_runner import _load_pillbottle_script
from adapters.press_stapler_compiled_runner import DEFAULT_STAPLER_TEMPLATE
from adapters.runtime_frame_calibration import pose_wxyz_to_matrix
from adapters.unified_perception import (
    PERCEPTION_SPEC,
    UnifiedPerceptionWorker,
    UnifiedVisionPerception,
    estimate_template_z_yaw_rotation,
)


def _observe_stapler_rgbd(task, perception: UnifiedVisionPerception) -> np.ndarray:
    obs = task.get_obs()
    cam = obs["observation"]["head_camera"]
    rgb = np.asarray(cam["rgb"])
    depth = np.asarray(cam["depth"], dtype=float)
    if depth.size and float(np.nanmax(depth)) < 20.0:
        depth = depth * 1000.0
    intr = np.asarray(cam["intrinsic_cv"], dtype=float)
    ext = np.asarray(cam["extrinsic_cv"], dtype=float)
    grid, valid = world_points_image(depth, intr, ext)
    table_z = visual_table_height(grid, valid)
    ws_mask = (
        valid
        & (np.abs(grid[:, :, 0]) <= 0.35)
        & (grid[:, :, 1] >= -0.22)
        & (grid[:, :, 1] <= 0.18)
        & (grid[:, :, 2] > table_z + 0.004)
        & (grid[:, :, 2] < table_z + 0.15)
    )
    rgb_m = np.where(ws_mask[..., None], rgb, 0)
    depth_m = np.where(ws_mask, depth, 0.0)
    est = perception.estimate(rgb_m, depth_m, intr, ext)
    pts = np.asarray(est.cup_points_world, dtype=float)
    if len(pts) < 10:
        raise RuntimeError(f"stapler_not_observed: n_pts={len(pts)}")
    zmax = float(pts[:, 2].max())
    topm = pts[:, 2] >= (zmax - 0.005)
    stapler_xyz = (
        np.concatenate([pts[topm][:, :2].mean(axis=0), [zmax]])
        if topm.sum() >= 10
        else np.median(pts, axis=0)
    )
    T_stapler = np.eye(4, dtype=float)
    T_stapler[:3, 3] = stapler_xyz
    if len(pts) >= 20:
        yaw_tpl = ULA_ROOT / "results/demo_multiview_template_press_stapler_v1/merged_template.npz"
        yaw_spec = (
            f"{yaw_tpl}#stapler_points_world"
            if yaw_tpl.is_file()
            else f"{DEFAULT_STAPLER_TEMPLATE}#stapler_points_world"
        )
        Rz, _ = estimate_template_z_yaw_rotation(pts, yaw_spec)
        if Rz is not None:
            T_stapler[:3, :3] = Rz
    return T_stapler


def _extract_one_arm(
    target_arm: str,
    seed_start: int,
    worker: UnifiedPerceptionWorker,
    work_dir: Path,
) -> tuple[dict, dict]:
    pb = _load_pillbottle_script()
    if str(ROBOTWIN_ROOT) not in sys.path:
        sys.path.insert(0, str(ROBOTWIN_ROOT))
    from envs.press_stapler import press_stapler

    fake_args = SimpleNamespace(
        task_config="demo_clean",
        arm=None,
        camera_shader="default",
        render_freq=0,
        clear_cache_freq=1,
        eval_video_log=False,
        video=False,
        randomized=False,
        seed=seed_start,
        episodes=1,
        output=work_dir,
        instruction="Press the stapler.",
        object_prompt="stapler|office stapler",
        target_prompt=None,
        max_vla_steps=400,
    )
    cfg = pb.task_config(fake_args)
    cfg["need_plan"] = True
    cfg["render_freq"] = 0
    cfg["save_data"] = False

    for seed in range(seed_start, seed_start + 30):
        task = press_stapler()
        try:
            task.setup_demo(now_ep_num=0, seed=seed, **cfg)
        except Exception:
            try:
                task.close_env(clear_cache=True)
            except Exception:
                pass
            continue
        try:
            perception = UnifiedVisionPerception(ULA_ROOT, work_dir / f"perc_{target_arm}_s{seed}", worker=worker)
            T_stapler = _observe_stapler_rgbd(task, perception)
            chosen_arm = "right" if float(T_stapler[0, 3]) >= 0.0 else "left"
            if chosen_arm != target_arm:
                continue

            trace: list[dict] = []
            orig_render = task._update_render

            def _rec_render(*a, **kw):
                out = orig_render(*a, **kw)
                ee = (
                    task.robot.get_left_ee_pose()
                    if target_arm == "left"
                    else task.robot.get_right_ee_pose()
                )
                gval = (
                    task.robot.get_left_gripper_val()
                    if target_arm == "left"
                    else task.robot.get_right_gripper_val()
                )
                trace.append({"ee": [float(x) for x in ee], "g": float(gval)})
                return out

            task._update_render = _rec_render
            try:
                task.play_once()
            except Exception as exc:
                print(f"[extract_press_stapler] seed={seed} arm={target_arm} play_once failed: {exc}", flush=True)
                continue
            ok = bool(task.check_success())
            if not ok or len(trace) < 10:
                continue

            gvals = np.array([f["g"] for f in trace], dtype=float)
            zs = np.array([f["ee"][2] for f in trace], dtype=float)
            # Gripper closes overhead before descending to press
            closed_idx = np.where(gvals < 0.25)[0]
            if len(closed_idx) == 0:
                continue
            press_start = int(closed_idx[0])
            # Press end = lowest Z after gripper closed
            press_end = int(press_start + int(np.argmin(zs[press_start:])))
            if press_end <= press_start:
                continue

            T_s_inv = np.linalg.inv(T_stapler)
            T_ee_start = pose_wxyz_to_matrix(trace[press_start]["ee"])
            T_ee_end = pose_wxyz_to_matrix(trace[press_end]["ee"])

            T_approach = T_s_inv @ T_ee_start
            T_contact_path = T_s_inv @ T_ee_start
            T_contact = T_s_inv @ T_ee_end
            delta_xyz = (T_ee_end[:3, 3] - T_ee_start[:3, 3]).tolist()

            rule = {
                "schema": "ula_demo_primitives_v1",
                "task": "press_stapler",
                "description": f"demonstration-extracted {target_arm}-arm press_stapler rule",
                "geometry_schema_version": 1,
                "source_demo": {
                    "seed": seed,
                    "arm": target_arm,
                    "task_config": "demo_clean",
                    "frames": len(trace),
                    "official_success": True,
                    "uses_CAD": False,
                    "uses_actor_pose": False,
                },
                "active_arms": [target_arm],
                "bindings": {"object": "stapler", "object_arm": target_arm},
                "stages": [
                    {
                        "id": "approach_stapler",
                        "primitive": "move",
                        "role": "approach",
                        "arm": target_arm,
                        "object": "stapler",
                        "reference": "stapler",
                        "controller": "deterministic",
                        "executor": "motion_planner",
                        "depends_on": [],
                        "geometry": {
                            "demonstrated_relations": [
                                {
                                    "name": "approach",
                                    "reference": "stapler",
                                    "controlled": "recorded_ee",
                                    "frame": press_start,
                                    "T_reference_controlled": T_approach.tolist(),
                                    "source": "synchronous_RGBD_demo",
                                }
                            ]
                        },
                    },
                    {
                        "id": "press_stapler",
                        "primitive": "press",
                        "arm": target_arm,
                        "object": "stapler",
                        "reference": "stapler",
                        "controller": "deterministic",
                        "executor": "motion_planner",
                        "depends_on": ["approach_stapler"],
                        "geometry": {
                            "motion_delta_xyz_m": delta_xyz,
                            "demonstrated_relations": [
                                {
                                    "name": "contact_path",
                                    "reference": "stapler",
                                    "controlled": "recorded_ee",
                                    "frame": press_start,
                                    "T_reference_controlled": T_contact_path.tolist(),
                                    "source": "synchronous_RGBD_demo",
                                },
                                {
                                    "name": "contact",
                                    "reference": "stapler",
                                    "controlled": "recorded_ee",
                                    "frame": press_end,
                                    "T_reference_controlled": T_contact.tolist(),
                                    "source": "synchronous_RGBD_demo",
                                },
                            ],
                        },
                    },
                ],
            }
            audit = {
                "arm": target_arm,
                "seed": seed,
                "frames": len(trace),
                "press_start": press_start,
                "press_end": press_end,
                "stapler_xyz_rgbd": [round(float(x), 4) for x in T_stapler[:3, 3]],
                "approach_xyz_in_stapler": [round(float(x), 4) for x in T_approach[:3, 3]],
                "contact_xyz_in_stapler": [round(float(x), 4) for x in T_contact[:3, 3]],
                "delta_xyz_world": [round(float(x), 4) for x in delta_xyz],
            }
            return rule, audit
        finally:
            try:
                task.close_env(clear_cache=True)
            except Exception:
                pass
    raise RuntimeError(f"Could not find valid demo for arm={target_arm}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-left", required=True)
    parser.add_argument("--output-right", required=True)
    parser.add_argument("--output-audit", required=True)
    args = parser.parse_args()

    out_left = Path(args.output_left).resolve()
    out_right = Path(args.output_right).resolve()
    out_audit = Path(args.output_audit).resolve()
    out_left.parent.mkdir(parents=True, exist_ok=True)
    out_right.parent.mkdir(parents=True, exist_ok=True)
    out_audit.parent.mkdir(parents=True, exist_ok=True)

    PERCEPTION_SPEC.update({
        "object_prompt": "stapler|office stapler",
        "support_prompt": None,
        "object_cad": None,
        "support_cad": None,
        "object_hints": None,
        "support_hints": None,
        "object_template": f"{DEFAULT_STAPLER_TEMPLATE}#stapler_points_world",
        "support_template": None,
    })

    prev_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    worker = UnifiedPerceptionWorker(ULA_ROOT, out_audit.parent / "vision_worker")
    try:
        rule_l, audit_l = _extract_one_arm("left", 0, worker, out_audit.parent)
        rule_r, audit_r = _extract_one_arm("right", 0, worker, out_audit.parent)
    finally:
        try:
            worker.close()
        except Exception:
            pass
        os.chdir(prev_cwd)

    out_left.write_text(yaml.safe_dump(rule_l, sort_keys=False), encoding="utf-8")
    out_right.write_text(yaml.safe_dump(rule_r, sort_keys=False), encoding="utf-8")
    audit = {"left": audit_l, "right": audit_r}
    out_audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
