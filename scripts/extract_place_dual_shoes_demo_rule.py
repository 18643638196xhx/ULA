#!/usr/bin/env python3
"""Collect a clean RGB-D demonstration of place_dual_shoes and extract a ula_demo_primitives_v1 rule.

Uses only head RGB-D measurements + recorded robot EE poses / gripper openings (zero CAD, zero actor poses in rule).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import yaml

import numpy as np

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
for p in (str(ULA_ROOT), str(ROBOTWIN_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from adapters.cup_target_focus import visual_table_height
from adapters.handover.initial_depth import split_depth_masks
from adapters.pillbottle_compiled_runner import _load_pillbottle_script
from adapters.place_dual_shoes_compiled_runner import _canonical_shoe_rotation_dual
from adapters.place_shoe_compiled_runner import _rgbd
from adapters.runtime_frame_calibration import pose_wxyz_to_matrix


def _measure_initial_scene(task):
    """Measure shoe_box, left_shoe, right_shoe strictly from head RGB-D."""
    _, _, _, _, grid, valid = _rgbd(task)
    table_z = visual_table_height(grid, valid)
    l_ee = pose_wxyz_to_matrix(task.get_obs()["endpose"]["left_endpose"])[:3, 3]
    r_ee = pose_wxyz_to_matrix(task.get_obs()["endpose"]["right_endpose"])[:3, 3]
    not_arm = valid.copy()
    for ep in (l_ee, r_ee):
        not_arm &= np.linalg.norm(grid - ep[None, None, :], axis=-1) > 0.10

    box_roi = (
        not_arm
        & (np.abs(grid[:, :, 0]) <= 0.18)
        & (grid[:, :, 1] >= -0.25)
        & (grid[:, :, 1] <= 0.01)
        & (grid[:, :, 2] > table_z + 0.012)
        & (grid[:, :, 2] < table_z + 0.18)
    )
    box_pts = None
    for conn_m in (0.022, 0.035):
        cands = []
        for cm in split_depth_masks(box_roi, grid, minimum=200, connection_m=conn_m):
            pts = grid[cm]
            ext = np.quantile(pts, 0.98, axis=0) - np.quantile(pts, 0.02, axis=0)
            if 0.15 <= max(float(ext[0]), float(ext[1])) <= 0.38 and 0.04 <= float(ext[2]) <= 0.16:
                cands.append((len(pts), pts))
        if cands:
            cands.sort(key=lambda x: x[0], reverse=True)
            box_pts = cands[0][1]
            break
    if box_pts is None:
        raise RuntimeError("shoe_box_not_observed_in_demo")

    b_lo, b_hi = np.quantile(box_pts[:, :2], [0.02, 0.98], axis=0)
    b_mid = 0.5 * (b_lo + b_hi)
    T_box = np.eye(4, dtype=float)
    T_box[:3, 3] = [float(b_mid[0]), float(b_mid[1]), float(table_z)]

    outside_box = (
        (grid[:, :, 0] < float(b_lo[0]) - 0.015)
        | (grid[:, :, 0] > float(b_hi[0]) + 0.015)
        | (grid[:, :, 1] < float(b_lo[1]) - 0.015)
        | (grid[:, :, 1] > float(b_hi[1]) + 0.015)
    )
    shoe_ws = (
        not_arm
        & outside_box
        & (grid[:, :, 1] >= -0.22)
        & (grid[:, :, 1] <= 0.18)
        & (grid[:, :, 2] > table_z + 0.008)
        & (grid[:, :, 2] < table_z + 0.22)
    )
    poses = {"shoe_box": T_box}
    for key, side_mask in (
        ("left_shoe", shoe_ws & (grid[:, :, 0] >= -0.40) & (grid[:, :, 0] < float(b_mid[0]) - 0.05)),
        ("right_shoe", shoe_ws & (grid[:, :, 0] <= 0.40) & (grid[:, :, 0] > float(b_mid[0]) + 0.05)),
    ):
        pts = None
        for conn_m in (0.020, 0.030):
            cands = []
            for cm in split_depth_masks(side_mask, grid, minimum=60, connection_m=conn_m):
                p = grid[cm]
                ext = np.quantile(p, 0.98, axis=0) - np.quantile(p, 0.02, axis=0)
                if 0.06 <= max(float(ext[0]), float(ext[1])) <= 0.30 and 0.025 <= float(ext[2]) <= 0.18:
                    cands.append((len(p), p))
            if cands:
                cands.sort(key=lambda x: x[0], reverse=True)
                pts = cands[0][1]
                break
        if pts is None:
            raise RuntimeError(f"{key}_not_observed_in_demo")
        s_lo, s_hi = np.quantile(pts[:, :2], [0.02, 0.98], axis=0)
        s_mid = 0.5 * (s_lo + s_hi)
        T_s = np.eye(4, dtype=float)
        T_s[:3, 3] = [float(s_mid[0]), float(s_mid[1]), float(table_z)]
        T_s[:3, :3] = _canonical_shoe_rotation_dual(pts)
        poses[key] = T_s
    return poses, table_z


def _find_arm_events(trace: list[dict], arm: str) -> dict[str, int]:
    """Detect grasp closure, pregrasp, preplace, and release frames purely from recorded EE + gripper trace."""
    g = np.array([row[f"{arm}_gripper"] for row in trace], dtype=float)
    z = np.array([row[f"{arm}_ee"][2] for row in trace], dtype=float)
    # First transition from open (>0.7) to closed (<0.3)
    closed_idx = np.where(g < 0.35)[0]
    if len(closed_idx) == 0:
        raise RuntimeError(f"{arm}_never_closed_in_demo")
    f_close = int(closed_idx[0])
    # Pregrasp: ~12 frames before closure while still open, or local z peak just before descent
    f_pregrasp = max(0, f_close - 15)
    for k in range(f_close - 1, max(0, f_close - 45), -1):
        if g[k] > 0.7 and z[k] >= z[f_close] + 0.08:
            f_pregrasp = k
            break
    # Release: first transition back to open (>0.7) after closure
    open_after = np.where((np.arange(len(g)) > f_close + 5) & (g > 0.7))[0]
    if len(open_after) == 0:
        raise RuntimeError(f"{arm}_never_released_in_demo")
    f_release = int(open_after[0]) - 1
    # Preplace: frame right before final descent to release (z >= z[f_release] + 0.06)
    f_preplace = max(f_close + 1, f_release - 12)
    for k in range(f_release - 1, f_close, -1):
        if z[k] >= z[f_release] + 0.06:
            f_preplace = k
            break
    return {
        "pregrasp": f_pregrasp,
        "closure": f_close,
        "preplace": f_preplace,
        "release": f_release,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-rule", type=Path, required=True)
    ap.add_argument("--output-audit", type=Path, required=True)
    args = ap.parse_args()

    out_rule = args.output_rule.resolve()
    out_audit = args.output_audit.resolve()
    out_rule.parent.mkdir(parents=True, exist_ok=True)
    out_audit.parent.mkdir(parents=True, exist_ok=True)

    pb = _load_pillbottle_script()
    prev_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    try:
        from envs.place_dual_shoes import place_dual_shoes

        pargs = pb.parse_args(["--output", str(out_audit.parent / "_cfg_tmp")])
        pargs.task_config = "demo_clean"
        cfg = pb.task_config(pargs)
        cfg["task_name"] = "place_dual_shoes"
        cfg["eval_mode"] = False
        cfg["render_freq"] = 0
        cfg["save_data"] = False
        cfg["need_plan"] = True
        cfg["camera"].update(collect_head_camera=True, collect_wrist_camera=True)
        cfg["data_type"].update(rgb=True, depth=True, endpose=True, qpos=True, mesh_segmentation=False, actor_segmentation=False)

        task = place_dual_shoes()
        task.setup_demo(now_ep_num=0, seed=args.seed, is_test=False, **cfg)
        init_poses, table_z = _measure_initial_scene(task)

        trace: list[dict] = []
        orig_update = task._update_render

        def _rec_update():
            res = orig_update()
            try:
                trace.append({
                    "step": len(trace),
                    "left_ee": [float(x) for x in task.robot.get_left_ee_pose()],
                    "right_ee": [float(x) for x in task.robot.get_right_ee_pose()],
                    "left_gripper": float(task.robot.get_left_gripper_val()),
                    "right_gripper": float(task.robot.get_right_gripper_val()),
                })
            except Exception:
                pass
            return res

        task._update_render = _rec_update
        task.play_once()
        ok = bool(task.check_success())
        task.close_env(clear_cache=True)
        if not ok:
            raise RuntimeError(f"Demo seed={args.seed} failed check_success()")
    finally:
        os.chdir(prev_cwd)

    T_box = init_poses["shoe_box"]
    T_box_inv = np.linalg.inv(T_box)
    relations = []
    events_summary = {}

    for arm, shoe_key in (("left", "left_shoe"), ("right", "right_shoe")):
        ev = _find_arm_events(trace, arm)
        events_summary[arm] = ev
        T_shoe0 = init_poses[shoe_key]
        T_ee_pre = pose_wxyz_to_matrix(trace[ev["pregrasp"]][f"{arm}_ee"])
        T_ee_close = pose_wxyz_to_matrix(trace[ev["closure"]][f"{arm}_ee"])
        T_ee_preplace = pose_wxyz_to_matrix(trace[ev["preplace"]][f"{arm}_ee"])
        T_ee_release = pose_wxyz_to_matrix(trace[ev["release"]][f"{arm}_ee"])

        T_approach = np.linalg.inv(T_shoe0) @ T_ee_pre
        T_attachment = np.linalg.inv(T_ee_close) @ T_shoe0
        T_preplace_obj = T_box_inv @ (T_ee_preplace @ T_attachment)
        T_goal_obj = T_box_inv @ (T_ee_release @ T_attachment)

        relations.extend([
            {"name": f"{arm}_approach", "reference": shoe_key, "controlled": "recorded_ee", "frame": ev["pregrasp"], "T_reference_controlled": T_approach.tolist(), "source": "synchronous_RGBD_demo"},
            {"name": f"{arm}_attachment", "reference": "recorded_ee", "controlled": shoe_key, "frame": ev["closure"], "T_reference_controlled": T_attachment.tolist(), "source": "synchronous_RGBD_demo"},
            {"name": f"{arm}_preplace", "reference": "shoe_box", "controlled": shoe_key, "frame": ev["preplace"], "T_reference_controlled": T_preplace_obj.tolist(), "source": "synchronous_RGBD_demo"},
            {"name": f"{arm}_goal", "reference": "shoe_box", "controlled": shoe_key, "frame": ev["release"], "T_reference_controlled": T_goal_obj.tolist(), "source": "synchronous_RGBD_demo"},
        ])

    rule = {
        "schema": "ula_demo_primitives_v1",
        "task": "place_dual_shoes",
        "description": "demonstration-extracted dual-arm shoe placement into shoe box",
        "geometry_schema_version": 1,
        "source_demo": {
            "seed": args.seed,
            "task_config": "demo_clean",
            "frames": len(trace),
            "official_success": True,
            "uses_CAD": False,
            "uses_actor_pose": False,
        },
        "active_arms": ["left", "right"],
        "bindings": {"object": "left_shoe", "target": "shoe_box", "object_arm": "left"},
        "stages": [{
            "id": "place_dual_shoes",
            "primitive": "place",
            "arm": "left",
            "object": "left_shoe",
            "reference": "shoe_box",
            "controller": "vla",
            "executor": "local_policy",
            "depends_on": [],
            "geometry": {
                "gripper_open_value": 1.0,
                "demonstrated_relations": relations,
            },
        }],
    }
    out_rule.write_text(yaml.safe_dump(rule, sort_keys=False))
    audit = {
        "seed": args.seed,
        "table_z": table_z,
        "frames": len(trace),
        "events": events_summary,
        "extracted_translations": {
            r["name"]: [round(r["T_reference_controlled"][i][3], 4) for i in range(3)]
            for r in relations
        },
    }
    out_audit.write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
