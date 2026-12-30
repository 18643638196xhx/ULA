"""Extract zero-CAD, zero-truth compiled rules (left & right scanner) from live scan_object demos."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import yaml

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
if str(ULA_ROOT) not in sys.path:
    sys.path.insert(0, str(ULA_ROOT))

from adapters.cup_target_focus import visual_table_height
from adapters.pillbottle_compiled_runner import _load_pillbottle_script
from adapters.runtime_frame_calibration import pose_wxyz_to_matrix
from adapters.scan_object_compiled_runner import (
    TEMPLATE,
    _pca_frame_from_cloud,
    _rgbd,
    _scanner_frame_from_cloud,
)
from adapters.unified_perception import (
    PERCEPTION_SPEC,
    UnifiedPerceptionWorker,
    UnifiedVisionPerception,
)


def _query_cloud(view, worker, out_dir: Path, prompt: str, template: str, mask: np.ndarray) -> np.ndarray:
    rgb, depth, intr, extr, _, _ = view
    rgb = np.where(mask[..., None], rgb, 0)
    depth = np.where(mask, depth, 0.0)
    prev = PERCEPTION_SPEC.copy()
    try:
        PERCEPTION_SPEC.update(
            object_prompt=prompt, support_prompt=None,
            object_template=template, support_template=None,
            object_cad=None, support_cad=None, object_hints=None, support_hints=None,
        )
        return np.asarray(
            UnifiedVisionPerception(ULA_ROOT, out_dir, worker=worker).estimate(rgb, depth, intr, extr).cup_points_world,
            dtype=float,
        )
    finally:
        PERCEPTION_SPEC.clear()
        PERCEPTION_SPEC.update(prev)


def _extract_one_side(target_sc_arm: str, worker: UnifiedPerceptionWorker, work_dir: Path) -> tuple[dict, dict]:
    pb = _load_pillbottle_script()
    if str(ROBOTWIN_ROOT) not in sys.path:
        sys.path.insert(0, str(ROBOTWIN_ROOT))
    from envs.scan_object import scan_object

    args = pb.parse_args(["--output", str(work_dir / f"_cfg_{target_sc_arm}")])
    args.task_config = "demo_clean"
    cfg = pb.task_config(args)
    cfg["task_name"] = "scan_object"
    cfg["eval_mode"] = False
    cfg["render_freq"] = 0
    cfg["save_data"] = False
    cfg["need_plan"] = True
    cfg["camera"].update(collect_head_camera=True, collect_wrist_camera=False)
    cfg["data_type"].update(rgb=True, depth=True, endpose=True, qpos=True, mesh_segmentation=False, actor_segmentation=False)

    ob_arm = "right" if target_sc_arm == "left" else "left"

    seed_order = [9, 5] + [s for s in range(0, 30) if s not in (9, 5)]
    for seed in seed_order:
        task = scan_object()
        try:
            task.setup_demo(now_ep_num=0, seed=seed, is_test=False, **cfg)
        except Exception:
            try:
                task.close_env(clear_cache=True)
            except Exception:
                pass
            continue
        try:
            view = _rgbd(task)
            _, _, _, _, grid, valid = view
            table_z = visual_table_height(grid, valid)
            T_table = np.eye(4, dtype=float)
            T_table[2, 3] = table_z
            l_ee = np.asarray(task.robot.get_left_ee_pose()[:3], dtype=float)
            r_ee = np.asarray(task.robot.get_right_ee_pose()[:3], dtype=float)
            mid_x = 0.5 * (float(l_ee[0]) + float(r_ee[0]))

            trace: list[dict] = []
            orig_render = task._update_render

            def _rec_render(*a, **kw):
                out = orig_render(*a, **kw)
                trace.append({
                    "left_ee": [float(x) for x in task.robot.get_left_ee_pose()],
                    "right_ee": [float(x) for x in task.robot.get_right_ee_pose()],
                    "left_g": float(task.robot.get_left_gripper_val()),
                    "right_g": float(task.robot.get_right_gripper_val()),
                })
                return out

            task._update_render = _rec_render
            try:
                task.play_once()
            except Exception as exc:
                print(f"[extract_scan] seed={seed} play_once err: {exc}", flush=True)
                continue
            ok = bool(task.check_success())
            if not ok or len(trace) < 20:
                continue

            ws_all = (
                valid
                & (np.abs(grid[:, :, 0]) <= 0.34)
                & (grid[:, :, 1] >= -0.27)
                & (grid[:, :, 1] <= 0.06)
                & (grid[:, :, 2] > table_z + 0.008)
                & (grid[:, :, 2] < table_z + 0.16)
            )
            for ep in (l_ee, r_ee):
                ws_all &= np.linalg.norm(grid - ep[None, None, :], axis=-1) > 0.10

            sc_pts = _query_cloud(
                view, worker, work_dir / f"sc_{target_sc_arm}_s{seed}",
                "barcode scanner|handheld scanner|scanner", f"{TEMPLATE}#scanner_points_world", ws_all,
            )
            if len(sc_pts) < 50:
                continue
            sc_side = "left" if float(np.median(sc_pts[:, 0])) < mid_x else "right"
            if sc_side != target_sc_arm:
                continue

            ob_mask = ws_all & ((grid[:, :, 0] < mid_x) if ob_arm == "left" else (grid[:, :, 0] >= mid_x))
            ob_pts = _query_cloud(
                view, worker, work_dir / f"ob_{target_sc_arm}_s{seed}",
                "tea box|cardboard box|box|carton", f"{TEMPLATE}#object_points_world", ob_mask,
            )
            if len(ob_pts) < 50:
                continue

            T_sc0 = _scanner_frame_from_cloud(sc_pts, table_z)
            T_ob0 = _pca_frame_from_cloud(ob_pts, table_z)
            print(f"[extract_scan] MATCH seed={seed} arm={target_sc_arm} ok={ok} frames={len(trace)}", flush=True)

            sc_g = np.array([f[f"{target_sc_arm}_g"] for f in trace], dtype=float)
            ob_g = np.array([f[f"{ob_arm}_g"] for f in trace], dtype=float)
            print(f"[extract_scan] seed={seed} sc_g=[{sc_g.min():.3f},{sc_g.max():.3f}] ob_g=[{ob_g.min():.3f},{ob_g.max():.3f}]", flush=True)
            sc_closed = np.where(sc_g < 0.92)[0]
            ob_closed = np.where(ob_g < 0.92)[0]
            if len(sc_closed) == 0 or len(ob_closed) == 0:
                continue
            sc_close_idx = int(sc_closed[0])
            ob_close_idx = int(ob_closed[0])
            sc_pre_idx = max(0, sc_close_idx - 12)
            ob_pre_idx = max(0, ob_close_idx - 12)
            end_idx = len(trace) - 1

            T_sc_pre = pose_wxyz_to_matrix(trace[sc_pre_idx][f"{target_sc_arm}_ee"])
            T_sc_close = pose_wxyz_to_matrix(trace[sc_close_idx][f"{target_sc_arm}_ee"])
            T_sc_end = pose_wxyz_to_matrix(trace[end_idx][f"{target_sc_arm}_ee"])

            T_ob_pre = pose_wxyz_to_matrix(trace[ob_pre_idx][f"{ob_arm}_ee"])
            T_ob_close = pose_wxyz_to_matrix(trace[ob_close_idx][f"{ob_arm}_ee"])
            T_ob_end = pose_wxyz_to_matrix(trace[end_idx][f"{ob_arm}_ee"])

            T_sc_app = np.linalg.inv(T_sc0) @ T_sc_pre
            T_sc_att = np.linalg.inv(T_sc_close) @ T_sc0
            T_ob_app = np.linalg.inv(T_ob0) @ T_ob_pre
            T_ob_att = np.linalg.inv(T_ob_close) @ T_ob0

            T_ob_hold_world = T_ob_end @ T_ob_att
            T_sc_end_world = T_sc_end @ T_sc_att

            T_table_inv = np.linalg.inv(T_table)
            T_ob_hold_goal = T_table_inv @ T_ob_hold_world
            T_ob_hold_ee = T_table_inv @ T_ob_end

            T_ob_pos_end = np.eye(4, dtype=float)
            T_ob_pos_end[:3, 3] = T_ob_hold_world[:3, 3]
            T_sc_to_ob = np.linalg.inv(T_ob_pos_end) @ T_sc_end_world

            rule = {
                "schema": "ula_demo_primitives_v1",
                "task": "scan_object",
                "description": f"demonstration-extracted head-anchored scan_object rule (scanner={target_sc_arm})",
                "geometry_schema_version": 1,
                "source_demo": {
                    "seed": seed,
                    "scanner_arm": target_sc_arm,
                    "task_config": "demo_clean",
                    "frames": len(trace),
                    "official_success": True,
                    "uses_CAD": False,
                    "uses_actor_pose": False,
                },
                "active_arms": ["left", "right"],
                "bindings": {"scanner": "scanner", "object": "object", "scanner_arm": target_sc_arm, "object_arm": ob_arm},
                "stages": [
                    {
                        "id": "scanner_approach",
                        "primitive": "move",
                        "arm": target_sc_arm,
                        "object": "scanner",
                        "reference": "scanner",
                        "controller": "traditional",
                        "depends_on": [],
                        "geometry": {
                            "demonstrated_relations": [{
                                "name": "approach",
                                "reference": "scanner",
                                "controlled": "recorded_ee",
                                "T_reference_controlled": T_sc_app.tolist(),
                            }]
                        },
                    },
                    {
                        "id": "scanner_grasp",
                        "primitive": "grasp",
                        "arm": target_sc_arm,
                        "object": "scanner",
                        "reference": "scanner",
                        "controller": "vla",
                        "executor": "local_policy",
                        "depends_on": ["scanner_approach"],
                        "geometry": {
                            "demonstrated_relations": [
                                {"name": "precontact", "reference": "scanner", "controlled": "recorded_ee", "T_reference_controlled": T_sc_app.tolist()},
                                {"name": "attachment", "reference": "recorded_ee", "controlled": "scanner", "T_reference_controlled": T_sc_att.tolist()},
                            ]
                        },
                    },
                    {
                        "id": "object_approach",
                        "primitive": "move",
                        "arm": ob_arm,
                        "object": "object",
                        "reference": "object",
                        "controller": "traditional",
                        "depends_on": ["scanner_grasp"],
                        "geometry": {
                            "demonstrated_relations": [{
                                "name": "approach",
                                "reference": "object",
                                "controlled": "recorded_ee",
                                "T_reference_controlled": T_ob_app.tolist(),
                            }]
                        },
                    },
                    {
                        "id": "object_grasp",
                        "primitive": "grasp",
                        "arm": ob_arm,
                        "object": "object",
                        "reference": "object",
                        "controller": "vla",
                        "executor": "local_policy",
                        "depends_on": ["object_approach"],
                        "geometry": {
                            "demonstrated_relations": [
                                {"name": "precontact", "reference": "object", "controlled": "recorded_ee", "T_reference_controlled": T_ob_app.tolist()},
                                {"name": "attachment", "reference": "recorded_ee", "controlled": "object", "T_reference_controlled": T_ob_att.tolist()},
                            ]
                        },
                    },
                    {
                        "id": "align_and_scan",
                        "primitive": "place",
                        "arm": target_sc_arm,
                        "object": "scanner",
                        "reference": "object",
                        "controller": "traditional",
                        "depends_on": ["scanner_grasp", "object_grasp"],
                        "geometry": {
                            "gripper_open_value": 0.0,
                            "demonstrated_relations": [
                                {"name": "object_hold_goal", "reference": "table", "controlled": "object", "T_reference_controlled": T_ob_hold_goal.tolist()},
                                {"name": "object_hold_ee", "reference": "table", "controlled": "recorded_ee", "T_reference_controlled": T_ob_hold_ee.tolist()},
                                {"name": "scanner_to_object", "reference": "object", "controlled": "scanner", "T_reference_controlled": T_sc_to_ob.tolist()},
                            ]
                        },
                    },
                ],
            }
            audit = {
                "scanner_arm": target_sc_arm,
                "seed": seed,
                "frames": len(trace),
                "sc_close_idx": sc_close_idx,
                "ob_close_idx": ob_close_idx,
                "sc_to_ob_xyz": [round(float(x), 4) for x in T_sc_to_ob[:3, 3]],
                "ob_hold_goal_xyz": [round(float(x), 4) for x in T_ob_hold_goal[:3, 3]],
            }
            return rule, audit
        finally:
            try:
                task.close_env(clear_cache=True)
            except Exception:
                pass
    raise RuntimeError(f"Could not extract scan_object demo for scanner_arm={target_sc_arm}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-left", required=True)
    parser.add_argument("--output-right", required=True)
    parser.add_argument("--output-audit", required=True)
    args = parser.parse_args()

    out_l = Path(args.output_left).resolve()
    out_r = Path(args.output_right).resolve()
    out_a = Path(args.output_audit).resolve()
    out_l.parent.mkdir(parents=True, exist_ok=True)
    out_r.parent.mkdir(parents=True, exist_ok=True)
    out_a.parent.mkdir(parents=True, exist_ok=True)

    prev_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    worker = UnifiedPerceptionWorker(ULA_ROOT, out_a.parent / "vision_worker")
    try:
        rl, al = _extract_one_side("left", worker, out_a.parent)
        rr, ar = _extract_one_side("right", worker, out_a.parent)
    finally:
        try:
            worker.close()
        except Exception:
            pass
        os.chdir(prev_cwd)

    out_l.write_text(yaml.safe_dump(rl, sort_keys=False), encoding="utf-8")
    out_r.write_text(yaml.safe_dump(rr, sort_keys=False), encoding="utf-8")
    audit = {"left": al, "right": ar}
    out_a.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
