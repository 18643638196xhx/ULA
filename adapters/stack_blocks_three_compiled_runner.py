"""Live RoboTwin runner for compiled stack_blocks_three rules (zero CAD, zero runtime truth)."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.handover.initial_depth import split_depth_masks
from adapters.pillbottle_compiled_runner import (
    DEFAULT_WORLDLA_ASSET_CKPT,
    DEFAULT_WORLDLA_MODEL_DIR,
    _closure_attachment_for_arm,
    _load_pillbottle_script,
    _rollout_worldla_grasp,
)
from adapters.primitive_executors import (
    RuntimeContext,
    StageExecutionOutcome,
    _move_arm_to_recorded_ee_goal,
    execute_stage,
)
from adapters.rule_runtime import CompiledRuleRunner, RoboTwinRobotBackend
from adapters.unified_perception import PERCEPTION_SPEC, UnifiedPerceptionWorker, UnifiedVisionPerception
from adapters.visual_grasp import ObjectTruthTerminationGuard
from adapters.worldla import WorldLA

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
TEMPLATE = ULA_ROOT / "derived/pointcloud_templates/stack_blocks_three/template.npz"
INSTRUCTION = "Stack the red, green, and blue blocks into a three-block tower."


def _rgbd(task):
    camera = task.get_camera_observation("head_camera")
    rgb, depth = np.asarray(camera["rgb"]), np.asarray(camera["depth"], dtype=float)
    if float(np.nanmax(depth)) < 20.0:
        depth = depth * 1000.0
    intr = np.asarray(camera["intrinsic_cv"], dtype=float)
    extr = np.asarray(camera["extrinsic_cv"], dtype=float)
    grid, valid = world_points_image(depth, intr, extr)
    return rgb, depth, intr, extr, grid, valid


def _block_pose_from_cloud(cloud: np.ndarray, table_z: float) -> np.ndarray:
    """Canonical RGB-D pose for a cube (exact match with offline demo extraction)."""
    if len(cloud) < 30:
        raise ValueError("block_surface_unobserved")
    z_hi = float(np.quantile(cloud[:, 2], 0.98))
    pose = np.eye(4, dtype=float)
    pose[:3, 3] = [
        float(np.median(cloud[:, 0])),
        float(np.median(cloud[:, 1])),
        float(0.5 * (float(table_z) + z_hi)),
    ]
    return pose


def _outcome(stage, success, reason="ok", **details):
    return StageExecutionOutcome(
        stage.stage_id, stage.primitive, stage.controller, stage.executor, success, reason, details,
    )


class StackBlocksThreeEpisode:
    def __init__(self, task, calibration, policy, worker, output, pickup_steps, policy_guard):
        self.task = task
        self.policy = policy
        self.worker = worker
        self.output = output
        self.pickup_steps = pickup_steps
        self.policy_guard = policy_guard
        self.poses = {}
        self.clouds = {}
        self.ctx = RuntimeContext(
            robot_backend=RoboTwinRobotBackend(task),
            calibration=calibration,
            perception_fn=lambda name, _reason: self.poses.get(name),
            object_cloud_fn=self.clouds.get,
            vla_fn=None,
            enable_approach_yaw_symmetry=False,
            pos_tol_m=0.015,
            rot_tol_deg=12.0,
        )
        self.home_left = self.ctx.current_ee_matrix("left")
        self.home_right = self.ctx.current_ee_matrix("right")

    def _query(self, view, label, prompt, *, mask=None, template=None):
        rgb, depth, intr, extr, _, _ = view
        if mask is not None:
            rgb = np.where(mask[..., None], rgb, 0)
            depth = np.where(mask, depth, 0.0)
        prev = PERCEPTION_SPEC.copy()
        try:
            PERCEPTION_SPEC.update(
                object_prompt=prompt, support_prompt=None,
                object_template=template, support_template=None,
                object_cad=None, support_cad=None, object_hints=None, support_hints=None,
            )
            return UnifiedVisionPerception(ULA_ROOT, self.output / label, worker=self.worker).estimate(
                rgb, depth, intr, extr,
            ).cup_points_world
        finally:
            PERCEPTION_SPEC.clear()
            PERCEPTION_SPEC.update(prev)

    def initial_observation(self):
        view = _rgbd(self.task)
        rgb, _, _, _, grid, valid = view
        table_z = visual_table_height(grid, valid)
        self.ctx.table_z = table_z
        T_table = np.eye(4, dtype=float)
        T_table[2, 3] = table_z
        self.poses["table"] = T_table

        l_ee = self.home_left[:3, 3]
        r_ee = self.home_right[:3, 3]
        ws = (
            valid
            & (np.abs(grid[:, :, 0]) <= 0.34)
            & (grid[:, :, 1] >= -0.22)
            & (grid[:, :, 1] <= 0.14)
            & (grid[:, :, 2] > table_z + 0.008)
            & (grid[:, :, 2] < table_z + 0.085)
        )
        for ep in (l_ee, r_ee):
            ws = ws & (np.linalg.norm(grid - ep[None, None, :], axis=-1) > 0.09)

        cands = []
        for cm in split_depth_masks(ws, grid, minimum=45, connection_m=0.015):
            pts = grid[cm]
            ext = np.quantile(pts, 0.98, axis=0) - np.quantile(pts, 0.02, axis=0)
            if 0.025 <= max(ext[:2]) <= 0.11 and 0.020 <= ext[2] <= 0.080:
                cols = np.median(rgb[cm].astype(float), axis=0)
                cands.append((cols, pts))

        if len(cands) >= 3:
            red_pts = max(cands, key=lambda x: x[0][0] - max(x[0][1], x[0][2]))[1]
            green_pts = max(cands, key=lambda x: x[0][1] - max(x[0][0], x[0][2]))[1]
            blue_pts = max(cands, key=lambda x: x[0][2] - max(x[0][0], x[0][1]))[1]
        else:
            red_pts = self._query(
                view, "initial_block1", "red cube|red block",
                mask=ws, template=f"{TEMPLATE}#block1_points_world",
            )
            green_pts = self._query(
                view, "initial_block2", "green cube|green block",
                mask=ws, template=f"{TEMPLATE}#block2_points_world",
            )
            blue_pts = self._query(
                view, "initial_block3", "blue cube|blue block",
                mask=ws, template=f"{TEMPLATE}#block3_points_world",
            )
            if any(p is None or len(p) < 30 for p in (red_pts, green_pts, blue_pts)):
                raise ValueError("blocks_unobserved")

        for name, pts in (("block1", red_pts), ("block2", green_pts), ("block3", blue_pts)):
            self.poses[name] = _block_pose_from_cloud(pts, table_z)
            self.clouds[name] = pts

    def _reobserve_layer_xy(self, cx: float, cy: float, z_lo_rel: float, z_hi_rel: float) -> np.ndarray | None:
        _, _, _, _, grid, valid = _rgbd(self.task)
        table_z = float(self.ctx.table_z)
        roi = (
            valid
            & (((grid[:, :, 0] - cx) ** 2 + (grid[:, :, 1] - cy) ** 2) <= (0.075 ** 2))
            & (grid[:, :, 2] > table_z + z_lo_rel)
            & (grid[:, :, 2] < table_z + z_hi_rel)
        )
        pts = grid[roi]
        if len(pts) < 25:
            return None
        return np.array([float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))], dtype=float)

    def _return_home(self, arm: str):
        home = self.home_left if arm == "left" else self.home_right
        _move_arm_to_recorded_ee_goal(self.ctx, arm, home, label=f"return_home_{arm}")

    def _grasp_block(self, arm: str, block_name: str, start_pose: np.ndarray) -> dict:
        self.policy.load()
        self.task.set_instruction(INSTRUCTION)
        result = {}
        for attempt in range(2):
            if hasattr(self.policy, "reset"):
                self.policy.reset()
            self.task.step_lim = int(self.task.take_action_cnt) + max(600, int(self.pickup_steps) + 300)
            with self.policy_guard(self.policy):
                result = _rollout_worldla_grasp(
                    self.task, self.policy, arm, max_steps=int(self.pickup_steps),
                )
            if result.get("physical_grasp_confirmed"):
                break
            if attempt == 0:
                self.ctx.robot_backend.set_gripper(arm, 1.0)
                _move_arm_to_recorded_ee_goal(self.ctx, arm, start_pose, label=f"{block_name}_retry_reset")
        if not result.get("physical_grasp_confirmed"):
            return {**result, "success": False, "reason": f"{block_name}_grasp_not_confirmed"}
        att, info = _closure_attachment_for_arm(self.poses[block_name], result["commands"], arm)
        return {**result, "success": True, "attachment": np.asarray(att, dtype=float), "attachment_info": info}

    def execute_stage(self, stage, _ctx):
        if stage.stage_id != "stack_three_blocks":
            return execute_stage(stage, self.ctx)

        rel = {k: np.asarray(v.T_reference_controlled, dtype=float) for k, v in stage.relations.items()}
        T_table = self.poses["table"]
        table_z = float(self.ctx.table_z)
        mid_x = 0.5 * (float(self.home_left[0, 3]) + float(self.home_right[0, 3]))

        arms_used = []
        reobs_log = {}

        # --- Block 1 (red): place on table at demo-learned block1_place ---
        b1_pose = self.poses["block1"]
        arm1 = "left" if b1_pose[0, 3] < mid_x else "right"
        arms_used.append(arm1)
        self.ctx.robot_backend.set_gripper(arm1, 1.0)
        T_app1 = b1_pose @ rel[f"{arm1}_approach"]
        if not _move_arm_to_recorded_ee_goal(self.ctx, arm1, T_app1, label="b1_approach")["reached"]:
            return _outcome(stage, False, "b1_approach_failed", arms=arms_used)
        res1 = self._grasp_block(arm1, "block1", T_app1)
        if not res1.get("success"):
            return _outcome(stage, False, "b1_grasp_failed", arms=arms_used)
        att1 = res1["attachment"]

        cur1 = self.ctx.current_ee_matrix(arm1)
        lift1 = cur1.copy(); lift1[2, 3] += 0.08
        _move_arm_to_recorded_ee_goal(self.ctx, arm1, lift1, label="b1_lift")

        T_b1_goal = T_table @ rel["block1_place"]
        place_ee1 = T_b1_goal @ np.linalg.inv(att1)
        pre_ee1 = place_ee1.copy(); pre_ee1[2, 3] += 0.06
        _move_arm_to_recorded_ee_goal(self.ctx, arm1, pre_ee1, label="b1_pre_place")
        if not _move_arm_to_recorded_ee_goal(self.ctx, arm1, place_ee1, label="b1_place")["reached"]:
            return _outcome(stage, False, "b1_place_failed", arms=arms_used)
        self.ctx.robot_backend.set_gripper(arm1, 1.0)
        ret1 = place_ee1.copy(); ret1[2, 3] += 0.08
        _move_arm_to_recorded_ee_goal(self.ctx, arm1, ret1, label="b1_retreat")
        self._return_home(arm1)

        b1_live_xy = self._reobserve_layer_xy(float(T_b1_goal[0, 3]), float(T_b1_goal[1, 3]), 0.008, 0.080)
        if b1_live_xy is None:
            b1_live_xy = T_b1_goal[:2, 3]
        reobs_log["b1_xy"] = [round(float(v), 4) for v in b1_live_xy]

        # --- Block 2 (green): stack on live block1 using demo-learned block2_stack ---
        b2_pose = self.poses["block2"]
        arm2 = "left" if b2_pose[0, 3] < mid_x else "right"
        arms_used.append(arm2)
        self.ctx.robot_backend.set_gripper(arm2, 1.0)
        T_app2 = b2_pose @ rel[f"{arm2}_approach"]
        if not _move_arm_to_recorded_ee_goal(self.ctx, arm2, T_app2, label="b2_approach")["reached"]:
            return _outcome(stage, False, "b2_approach_failed", arms=arms_used)
        res2 = self._grasp_block(arm2, "block2", T_app2)
        if not res2.get("success"):
            return _outcome(stage, False, "b2_grasp_failed", arms=arms_used)
        att2 = res2["attachment"]

        cur2 = self.ctx.current_ee_matrix(arm2)
        lift2 = cur2.copy(); lift2[2, 3] += 0.10
        _move_arm_to_recorded_ee_goal(self.ctx, arm2, lift2, label="b2_lift")

        z_b2_goal = table_z + float(rel["block1_place"][2, 3]) + float(rel["block2_stack"][2, 3])
        T_b2_goal = np.eye(4, dtype=float)
        T_b2_goal[0, 3] = float(b1_live_xy[0]) + float(rel["block2_stack"][0, 3])
        T_b2_goal[1, 3] = float(b1_live_xy[1]) + float(rel["block2_stack"][1, 3])
        T_b2_goal[2, 3] = z_b2_goal
        place_ee2 = T_b2_goal @ np.linalg.inv(att2)
        pre_ee2 = place_ee2.copy(); pre_ee2[2, 3] += 0.06
        _move_arm_to_recorded_ee_goal(self.ctx, arm2, pre_ee2, label="b2_pre_stack")
        if not _move_arm_to_recorded_ee_goal(self.ctx, arm2, place_ee2, label="b2_stack")["reached"]:
            return _outcome(stage, False, "b2_stack_failed", arms=arms_used)
        self.ctx.robot_backend.set_gripper(arm2, 1.0)
        ret2 = place_ee2.copy(); ret2[2, 3] += 0.08
        _move_arm_to_recorded_ee_goal(self.ctx, arm2, ret2, label="b2_retreat")
        self._return_home(arm2)

        b2_live_xy = self._reobserve_layer_xy(float(T_b2_goal[0, 3]), float(T_b2_goal[1, 3]), 0.055, 0.130)
        if b2_live_xy is None:
            b2_live_xy = T_b2_goal[:2, 3]
        reobs_log["b2_xy"] = [round(float(v), 4) for v in b2_live_xy]

        # --- Block 3 (blue): stack on live block2 using demo-learned block3_stack ---
        b3_pose = self.poses["block3"]
        arm3 = "left" if b3_pose[0, 3] < mid_x else "right"
        arms_used.append(arm3)
        self.ctx.robot_backend.set_gripper(arm3, 1.0)
        T_app3 = b3_pose @ rel[f"{arm3}_approach"]
        if not _move_arm_to_recorded_ee_goal(self.ctx, arm3, T_app3, label="b3_approach")["reached"]:
            return _outcome(stage, False, "b3_approach_failed", arms=arms_used)
        res3 = self._grasp_block(arm3, "block3", T_app3)
        if not res3.get("success"):
            return _outcome(stage, False, "b3_grasp_failed", arms=arms_used)
        att3 = res3["attachment"]

        cur3 = self.ctx.current_ee_matrix(arm3)
        lift3 = cur3.copy(); lift3[2, 3] += 0.13
        _move_arm_to_recorded_ee_goal(self.ctx, arm3, lift3, label="b3_lift")

        z_b3_goal = z_b2_goal + float(rel["block3_stack"][2, 3])
        T_b3_goal = np.eye(4, dtype=float)
        T_b3_goal[0, 3] = float(b2_live_xy[0]) + float(rel["block3_stack"][0, 3])
        T_b3_goal[1, 3] = float(b2_live_xy[1]) + float(rel["block3_stack"][1, 3])
        T_b3_goal[2, 3] = z_b3_goal
        place_ee3 = T_b3_goal @ np.linalg.inv(att3)
        pre_ee3 = place_ee3.copy(); pre_ee3[2, 3] += 0.06
        _move_arm_to_recorded_ee_goal(self.ctx, arm3, pre_ee3, label="b3_pre_stack")
        if not _move_arm_to_recorded_ee_goal(self.ctx, arm3, place_ee3, label="b3_stack")["reached"]:
            return _outcome(stage, False, "b3_stack_failed", arms=arms_used)
        self.ctx.robot_backend.set_gripper(arm3, 1.0)
        ret3 = place_ee3.copy(); ret3[2, 3] += 0.08
        _move_arm_to_recorded_ee_goal(self.ctx, arm3, ret3, label="b3_retreat")
        return _outcome(stage, True, "ok", arms=arms_used, reobs=reobs_log)


def _eval_stack_blocks_three(task) -> dict:
    try:
        p1 = np.asarray(task.block1.get_pose().p, dtype=float)
        p2 = np.asarray(task.block2.get_pose().p, dtype=float)
        p3 = np.asarray(task.block3.get_pose().p, dtype=float)
        err12 = np.abs(p2 - np.array([p1[0], p1[1], p1[2] + 0.05]))
        err23 = np.abs(p3 - np.array([p2[0], p2[1], p2[2] + 0.05]))
        return {
            "official_success": bool(task.check_success()),
            "err12_m": [round(float(v), 4) for v in err12],
            "err23_m": [round(float(v), 4) for v in err23],
            "left_open": bool(task.is_left_gripper_open()),
            "right_open": bool(task.is_right_gripper_open()),
        }
    except Exception as exc:
        return {"official_success": False, "error": f"{type(exc).__name__}:{exc}"}


def run_stack_blocks_three_compiled_episodes(
    plan,
    calibration,
    *,
    output_dir: Path,
    task_config_name: str = "demo_clean",
    episodes: int = 5,
    seed: int = 0,
    pickup_steps: int = 120,
    worldla_model_dir: Path = DEFAULT_WORLDLA_MODEL_DIR,
    worldla_asset_checkpoint: Path = DEFAULT_WORLDLA_ASSET_CKPT,
    task_name: str = "stack_blocks_three",
) -> dict:
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pb = _load_pillbottle_script()
    prev_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    rows = []
    worker = None
    try:
        import sys
        if str(ROBOTWIN_ROOT) not in sys.path:
            sys.path.insert(0, str(ROBOTWIN_ROOT))
        from envs.stack_blocks_three import stack_blocks_three
        from envs.utils.create_actor import UnStableError

        args = pb.parse_args(["--output", str(output_dir / "_pb_cfg_tmp")])
        args.task_config = task_config_name
        cfg = pb.task_config(args)
        cfg["task_name"] = task_name
        cfg["eval_mode"] = True
        cfg["render_freq"] = 0
        cfg["save_data"] = False
        cfg["need_plan"] = True
        cfg["camera"].update(collect_head_camera=True, collect_wrist_camera=True)
        cfg["data_type"].update(
            rgb=True, depth=True, endpose=True, qpos=True,
            mesh_segmentation=False, actor_segmentation=False,
        )
        policy_guard = pb.policy_without_truth
        worker = UnifiedPerceptionWorker(ULA_ROOT, output_dir / "vision_worker")
        policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)
        next_seed = seed
        for index in range(episodes):
            started = time.perf_counter()
            ep_dir = output_dir / f"episode_{index:04d}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            task = None
            used_seed = next_seed
            for _attempt in range(25):
                cand = stack_blocks_three()
                try:
                    cand.setup_demo(now_ep_num=index, seed=next_seed, is_test=True, **cfg)
                    task = cand
                    used_seed = next_seed
                    next_seed += 1
                    break
                except UnStableError:
                    try:
                        cand.close_env(clear_cache=True)
                    except Exception:
                        pass
                    next_seed += 1
                except Exception:
                    try:
                        cand.close_env(clear_cache=True)
                    except Exception:
                        pass
                    raise
            if task is None:
                raise RuntimeError("too_many_unstable_seeds")
            task.step_lim = 3500
            task.set_instruction(INSTRUCTION)
            try:
                ep = StackBlocksThreeEpisode(
                    task, calibration, policy, worker, ep_dir, pickup_steps, policy_guard,
                )
                try:
                    ep.initial_observation()
                except Exception as exc:
                    final_eval = _eval_stack_blocks_three(task)
                    row = {
                        "episode": index, "seed": used_seed,
                        "task_success": False, "controller_complete": False,
                        "failure_stage": "initial_perception",
                        "failure_reason": f"{type(exc).__name__}:{exc}",
                        "final_evaluation": final_eval,
                        "elapsed_s": round(time.perf_counter() - started, 3),
                    }
                    rows.append(row)
                    (ep_dir / "report.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
                    continue

                runner = CompiledRuleRunner(plan, ep.ctx, stage_executor=ep.execute_stage)
                with ObjectTruthTerminationGuard(task):
                    run_result = runner.run()
                final_eval = _eval_stack_blocks_three(task)
                stages = run_result.get("stages", [])
                failed = next((o for o in stages if not o.get("success")), None)
                row = {
                    "episode": index,
                    "seed": used_seed,
                    "task_success": bool(final_eval.get("official_success")),
                    "controller_complete": bool(run_result.get("success")),
                    "failure_stage": failed.get("stage_id") if failed else None,
                    "failure_reason": failed.get("reason") if failed else None,
                    "details": stages[0].get("details", {}) if stages else {},
                    "final_evaluation": final_eval,
                    "elapsed_s": round(time.perf_counter() - started, 3),
                }
                rows.append(row)
                (ep_dir / "report.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
            finally:
                try:
                    task.close_env(clear_cache=True)
                except Exception:
                    pass
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        if worker is not None:
            try:
                worker.close()
            except Exception:
                pass
        os.chdir(prev_cwd)

    successes = sum(1 for r in rows if r["task_success"])
    summary = {
        "task": task_name,
        "episodes": len(rows),
        "task_success": successes,
        "success_rate": round(successes / len(rows), 4) if rows else 0.0,
        "rows": rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
