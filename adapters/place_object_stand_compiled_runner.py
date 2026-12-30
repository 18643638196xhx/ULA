"""Live RoboTwin runner for compiled place_object_stand rules (zero CAD, zero runtime truth)."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation as _R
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
    _principal_axis_short_yaw,
    execute_stage,
)
from adapters.rule_runtime import CompiledRuleRunner, RoboTwinRobotBackend
from adapters.unified_perception import PERCEPTION_SPEC, UnifiedPerceptionWorker, UnifiedVisionPerception
from adapters.visual_grasp import ObjectTruthTerminationGuard
from adapters.worldla import WorldLA

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
TEMPLATE = ULA_ROOT / "derived/pointcloud_templates/place_object_stand/template.npz"
INSTRUCTION = "Pick up the object and place it on the display stand."


def _rgbd(task):
    camera = task.get_camera_observation("head_camera")
    rgb, depth = np.asarray(camera["rgb"]), np.asarray(camera["depth"], dtype=float)
    if float(np.nanmax(depth)) < 20.0:
        depth = depth * 1000.0
    intr = np.asarray(camera["intrinsic_cv"], dtype=float)
    extr = np.asarray(camera["extrinsic_cv"], dtype=float)
    grid, valid = world_points_image(depth, intr, extr)
    return rgb, depth, intr, extr, grid, valid


def _stand_top_pose(cloud: np.ndarray, table_z: float) -> tuple[np.ndarray, float]:
    """Measure the display stand top surface center and height from RGB-D (zero CAD)."""
    if len(cloud) < 60:
        raise ValueError("stand_surface_unobserved")
    z = cloud[:, 2]
    z_hi = float(np.quantile(z, 0.95))
    top_band = cloud[z >= z_hi - 0.008]
    if len(top_band) < 30:
        top_band = cloud[z >= float(np.quantile(z, 0.70))]
    lo, hi = np.quantile(top_band, [0.03, 0.97], axis=0)
    top_z = max(float(np.median(top_band[:, 2])), float(table_z) + 0.010)
    pose = np.eye(4, dtype=float)
    pose[:3, 3] = [float(0.5 * (lo[0] + hi[0])), float(0.5 * (lo[1] + hi[1])), top_z]
    return pose, top_z


def _object_pose_and_half_h(cloud: np.ndarray, table_z: float) -> tuple[np.ndarray, float]:
    if len(cloud) < 35:
        raise ValueError("object_surface_unobserved")
    lo, hi = np.quantile(cloud, [0.02, 0.98], axis=0)
    bottom = max(float(lo[2]), float(table_z))
    top = max(float(hi[2]), bottom + 0.015)
    pose = np.eye(4, dtype=float)
    pose[:3, 3] = [
        float(0.5 * (lo[0] + hi[0])),
        float(0.5 * (lo[1] + hi[1])),
        float(0.5 * (bottom + top)),
    ]
    half_h = float(max((top - bottom) / 2.0, 0.012))
    return pose, half_h


def _outcome(stage, success, reason="ok", **details):
    return StageExecutionOutcome(
        stage.stage_id, stage.primitive, stage.controller, stage.executor, success, reason, details,
    )


class ObjectStandEpisode:
    def __init__(self, task, calibration, policy, worker, output, pickup_steps, policy_guard):
        self.task = task
        self.policy = policy
        self.worker = worker
        self.output = output
        self.pickup_steps = pickup_steps
        self.policy_guard = policy_guard
        self.poses = {}
        self.clouds = {}
        self.obj_half_h = 0.025
        self.stand_top_z = 0.80
        self.ctx = RuntimeContext(
            robot_backend=RoboTwinRobotBackend(task),
            calibration=calibration,
            perception_fn=lambda name, _reason: self.poses.get(name),
            object_cloud_fn=self.clouds.get,
            vla_fn=self.pickup,
            enable_approach_yaw_symmetry=False,
            pos_tol_m=0.018,
            rot_tol_deg=12.0,
        )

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
        _, _, _, _, grid, valid = view
        table_z = visual_table_height(grid, valid)
        self.ctx.table_z = table_z

        # Physical tabletop manipulation workspace (covers displaystand & object, excludes back-edge clutter)
        workspace = (
            valid
            & (np.abs(grid[:, :, 0]) <= 0.36)
            & (grid[:, :, 1] >= -0.25)
            & (grid[:, :, 1] <= 0.14)
            & (grid[:, :, 2] > table_z + 0.004)
            & (grid[:, :, 2] < table_z + 0.24)
        )

        # 1. Segment display stand near front-center first using displaystand template
        stand_zone = workspace & (np.abs(grid[:, :, 0]) <= 0.18) & (grid[:, :, 1] <= 0.02)
        stand_pts = None
        for lbl, m in (("initial_stand", stand_zone), ("initial_stand_wide", workspace)):
            try:
                cand = self._query(
                    view, lbl, "display stand|pedestal|wooden stand|platform|riser|stand",
                    mask=m,
                    template=f"{TEMPLATE}#displaystand_points_world",
                )
                if cand is not None and len(cand) >= 60:
                    stand_pts = cand
                    break
            except Exception:
                continue
        if stand_pts is None:
            raise ValueError("initial_stand_unobserved")

        stand_pose, self.stand_top_z = _stand_top_pose(stand_pts, table_z)
        self.poses["stand"] = stand_pose
        self.clouds["stand"] = stand_pts

        # 2. Mask out the display stand region and segment the manipulated object on the same side
        s_lo, s_hi = np.quantile(stand_pts[:, :2], [0.01, 0.99], axis=0)
        outside_stand = (
            (grid[:, :, 0] < s_lo[0] - 0.018) | (grid[:, :, 0] > s_hi[0] + 0.018)
            | (grid[:, :, 1] < s_lo[1] - 0.018) | (grid[:, :, 1] > s_hi[1] + 0.018)
        )
        mid_x = 0.5 * (self.ctx.current_ee_matrix("left")[0, 3] + self.ctx.current_ee_matrix("right")[0, 3])
        same_side = (grid[:, :, 0] < mid_x) if (stand_pose[0, 3] < mid_x) else (grid[:, :, 0] >= mid_x)
        obj_zone = workspace & outside_stand & same_side & (np.abs(grid[:, :, 0]) >= 0.10) & (grid[:, :, 1] >= -0.12)

        obj_pts = None
        for lbl, m in (
            ("initial_object", obj_zone),
            ("initial_object_side", workspace & outside_stand & same_side),
            ("initial_object_wide", workspace & outside_stand),
        ):
            try:
                cand = self._query(
                    view, lbl, "computer mouse|stapler|service bell|desk bell|rubik cube|toy car|remote control",
                    mask=m,
                    template=f"{TEMPLATE}#object_points_world",
                )
                if cand is not None and len(cand) >= 35:
                    obj_pts = cand
                    break
            except Exception:
                continue

        if obj_pts is None:
            clusters = []
            for cm in split_depth_masks(obj_zone, grid, minimum=35, connection_m=0.018):
                pts = grid[cm]
                ext = np.quantile(pts, 0.98, axis=0) - np.quantile(pts, 0.02, axis=0)
                if 0.025 <= max(ext[:2]) <= 0.22 and ext[2] <= 0.14:
                    dist_to_stand = float(np.linalg.norm(np.median(pts[:, :2], axis=0) - stand_pose[:2, 3]))
                    if dist_to_stand >= 0.09:
                        clusters.append((dist_to_stand, pts))
            if not clusters:
                raise ValueError("initial_object_unobserved")
            clusters.sort(key=lambda x: x[0])
            obj_pts = clusters[0][1]

        obj_pose, self.obj_half_h = _object_pose_and_half_h(obj_pts, table_z)
        self.poses["object"] = obj_pose
        self.clouds["object"] = obj_pts
        return "right" if obj_pose[0, 3] > mid_x else "left"

    def approach_object(self, stage):
        arm = stage.arm
        base_target = self.poses["object"] @ np.asarray(stage.relations["approach"].T_reference_controlled, dtype=float)
        delta_deg = _principal_axis_short_yaw(self.clouds["object"], base_target[:3, 1])
        if delta_deg is not None and abs(float(delta_deg)) > 1e-3:
            target = base_target.copy()
            target[:3, :3] = _R.from_euler("z", float(delta_deg), degrees=True).as_matrix() @ base_target[:3, :3]
            move = _move_arm_to_recorded_ee_goal(self.ctx, arm, target, label="object_approach_aligned")
            if move["reached"]:
                return _outcome(stage, True, "ok", move=move, jaw_align_deg=round(float(delta_deg), 1))
        move = _move_arm_to_recorded_ee_goal(self.ctx, arm, base_target, label="object_approach")
        return _outcome(stage, move["reached"], "ok" if move["reached"] else "object_approach_not_reached", move=move)

    def pickup(self, stage, _ctx):
        arm = stage.arm
        self.policy.load()
        self.task.set_instruction("Pick up the object.")
        start_pose = self.ctx.current_ee_matrix(arm)
        result = {}
        for attempt in range(2):
            with self.policy_guard(self.policy):
                result = _rollout_worldla_grasp(
                    self.task, self.policy, arm, max_steps=self.pickup_steps,
                )
            if result.get("physical_grasp_confirmed"):
                break
            if attempt == 0:
                self.ctx.robot_backend.set_gripper(arm, 1.0)
                _move_arm_to_recorded_ee_goal(self.ctx, arm, start_pose, label="object_grasp_retry_reset")
                if hasattr(self.policy, "reset"):
                    self.policy.reset()
                self.task.step_lim = int(self.task.take_action_cnt) + max(600, self.pickup_steps + 300)
        if not result.get("physical_grasp_confirmed"):
            return {**result, "success": False, "reason": "object_grasp_not_confirmed"}
        attachment, info = _closure_attachment_for_arm(self.poses["object"], result["commands"], arm)
        return {
            **result, "success": True, "attachment": attachment.tolist(),
            "attachment_info": info, "attachment_source": "initial_RGBD_and_measured_closure",
        }

    def place_on_stand(self, stage):
        arm = stage.arm
        attachment = self.ctx.attachments[arm]
        if attachment is None:
            return _outcome(stage, False, "missing_runtime_object_attachment")

        # 1. Lift straight up cleanly from table before transporting
        cur_ee = self.ctx.current_ee_matrix(arm)
        lift_ee = cur_ee.copy()
        lift_ee[2, 3] = max(float(cur_ee[2, 3]) + 0.12, float(self.stand_top_z) + 0.22)
        _move_arm_to_recorded_ee_goal(self.ctx, arm, lift_ee, label="object_lift")

        # 2. Target object pose centered on the measured display stand top surface (orientation free)
        stand_pose = self.poses["stand"]
        cur_ee = self.ctx.current_ee_matrix(arm)
        cur_obj_rot = (cur_ee @ attachment)[:3, :3]
        inv_attach = np.linalg.inv(attachment)

        target_obj = np.eye(4, dtype=float)
        target_obj[:3, :3] = cur_obj_rot
        target_obj[:3, 3] = [
            float(stand_pose[0, 3]),
            float(stand_pose[1, 3]),
            float(self.stand_top_z) + float(self.obj_half_h) + 0.014,
        ]

        moved = None
        chosen_ee = None
        for yaw_deg in (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0):
            cand_obj = target_obj.copy()
            if abs(yaw_deg) > 1e-3:
                cand_obj[:3, :3] = _R.from_euler("z", yaw_deg, degrees=True).as_matrix() @ cur_obj_rot
            cand_ee = cand_obj @ inv_attach
            pre_ee = cand_ee.copy()
            pre_ee[2, 3] = max(float(cand_ee[2, 3]) + 0.08, float(self.stand_top_z) + 0.22)
            m_pre = _move_arm_to_recorded_ee_goal(self.ctx, arm, pre_ee, label="object_pre_place")
            if not m_pre["reached"]:
                continue
            m = _move_arm_to_recorded_ee_goal(self.ctx, arm, cand_ee, label="object_place")
            if m["reached"]:
                moved = m
                chosen_ee = cand_ee
                break
        if moved is None or chosen_ee is None:
            return _outcome(stage, False, "stand_place_not_reached")

        # 3. Release object gently and lift straight up without bumping the lightweight stand
        self.ctx.robot_backend.set_gripper(arm, 1.0)
        retreat = chosen_ee.copy()
        retreat[2, 3] = float(chosen_ee[2, 3]) + 0.10
        _move_arm_to_recorded_ee_goal(self.ctx, arm, retreat, label="object_retreat")
        self.ctx.attachments[arm] = None
        return _outcome(stage, True, "ok", move=moved)

    def execute_stage(self, stage, _ctx):
        if stage.stage_id == "object_approach":
            return self.approach_object(stage)
        if stage.stage_id == "object_grasp":
            res = self.pickup(stage, self.ctx)
            if res.get("success") and res.get("attachment") is not None:
                self.ctx.attachments[stage.arm] = np.asarray(res["attachment"], dtype=float)
            return _outcome(
                stage,
                bool(res.get("success")),
                str(res.get("reason", "ok")),
                **{k: v for k, v in res.items() if k not in ("commands", "success", "reason")},
            )
        if stage.stage_id == "object_place":
            return self.place_on_stand(stage)
        return execute_stage(stage, self.ctx)


def _eval_object_stand(task) -> dict:
    try:
        op = np.asarray(task.object.get_pose().p, dtype=float)
        sp = np.asarray(task.displaystand.get_pose().p, dtype=float)
        diff = np.abs(op[:2] - sp[:2])
        return {
            "official_success": bool(task.check_success()),
            "xy_abs_diff_m": [round(float(diff[0]), 4), round(float(diff[1]), 4)],
            "obj_z": round(float(op[2]), 4),
            "stand_z": round(float(sp[2]), 4),
        }
    except Exception as exc:
        return {"official_success": False, "error": f"{type(exc).__name__}:{exc}"}


def run_place_object_stand_compiled_episodes(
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
    right_plan=None,
    task_name: str = "place_object_stand",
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
        from envs.place_object_stand import place_object_stand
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
                cand = place_object_stand()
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
            task.step_lim = 1200
            task.set_instruction(INSTRUCTION)
            try:
                ep = ObjectStandEpisode(
                    task, calibration, policy, worker, ep_dir, pickup_steps, policy_guard,
                )
                try:
                    pickup_arm = ep.initial_observation()
                except Exception as exc:
                    final_eval = _eval_object_stand(task)
                    row = {
                        "episode": index, "seed": used_seed,
                        "object_name": str(getattr(task, "selected_modelname", "")),
                        "object_id": int(getattr(task, "selected_model_id", -1)),
                        "stand_id": int(getattr(task, "displaystand_id", -1)),
                        "pickup_arm": None,
                        "task_success": False, "controller_complete": False,
                        "failure_stage": "initial_perception",
                        "failure_reason": f"{type(exc).__name__}:{exc}",
                        "final_evaluation": final_eval,
                        "elapsed_s": round(time.perf_counter() - started, 3),
                    }
                    rows.append(row)
                    (ep_dir / "report.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
                    continue

                active_plan = right_plan if (pickup_arm == "right" and right_plan is not None) else plan
                runner = CompiledRuleRunner(active_plan, ep.ctx, stage_executor=ep.execute_stage)
                with ObjectTruthTerminationGuard(task):
                    run_result = runner.run()
                final_eval = _eval_object_stand(task)
                stages = run_result.get("stages", [])
                failed = next((o for o in stages if not o.get("success")), None)
                row = {
                    "episode": index,
                    "seed": used_seed,
                    "object_name": str(getattr(task, "selected_modelname", "")),
                    "object_id": int(getattr(task, "selected_model_id", -1)),
                    "stand_id": int(getattr(task, "displaystand_id", -1)),
                    "pickup_arm": pickup_arm,
                    "task_success": bool(final_eval.get("official_success")),
                    "controller_complete": bool(run_result.get("success")),
                    "failure_stage": failed.get("stage_id") if failed else None,
                    "failure_reason": failed.get("reason") if failed else None,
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
