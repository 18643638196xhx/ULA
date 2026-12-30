"""Live RoboTwin runner for compiled rotate_qrcode rules (zero CAD, zero runtime truth)."""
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
    execute_stage,
)
from adapters.rule_runtime import CompiledRuleRunner, RoboTwinRobotBackend
from adapters.unified_perception import PERCEPTION_SPEC, UnifiedPerceptionWorker, UnifiedVisionPerception
from adapters.visual_grasp import ObjectTruthTerminationGuard
from adapters.worldla import WorldLA

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
TEMPLATE = ULA_ROOT / "derived/pointcloud_templates/rotate_qrcode/template.npz"
INSTRUCTION = "Rotate the QR code on the table so that it faces forward."


def _rgbd(task):
    camera = task.get_camera_observation("head_camera")
    rgb, depth = np.asarray(camera["rgb"]), np.asarray(camera["depth"], dtype=float)
    if float(np.nanmax(depth)) < 20.0:
        depth = depth * 1000.0
    intr = np.asarray(camera["intrinsic_cv"], dtype=float)
    extr = np.asarray(camera["extrinsic_cv"], dtype=float)
    grid, valid = world_points_image(depth, intr, extr)
    return rgb, depth, intr, extr, grid, valid


def _qrcode_frame_from_cloud(cloud: np.ndarray, table_z: float) -> np.ndarray:
    """Canonical RGB-D frame for the upright QR code sign (zero CAD, zero truth)."""
    if len(cloud) < 40:
        raise ValueError("qrcode_surface_unobserved")
    z_hi = float(np.quantile(cloud[:, 2], 0.98))
    h = max(z_hi - float(table_z), 0.06)
    top_pts = cloud[cloud[:, 2] >= float(table_z) + 0.55 * h]
    if len(top_pts) < 30:
        top_pts = cloud
    xy = top_pts[:, :2]
    cxy_top = np.median(xy, axis=0)
    cov = np.cov((xy - cxy_top).T)
    _, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, 1]
    if major[0] < 0:
        major = -major
    minor = np.array([-major[1], major[0]], dtype=float)
    cxy = np.median(cloud[:, :2], axis=0)
    pose = np.eye(4, dtype=float)
    pose[:3, 0] = [float(major[0]), float(major[1]), 0.0]
    pose[:3, 1] = [float(minor[0]), float(minor[1]), 0.0]
    pose[:3, 2] = [0.0, 0.0, 1.0]
    pose[:3, 3] = [float(cxy[0]), float(cxy[1]), float(table_z)]
    return pose


def _outcome(stage, success, reason="ok", **details):
    return StageExecutionOutcome(
        stage.stage_id, stage.primitive, stage.controller, stage.executor, success, reason, details,
    )


class RotateQRCodeEpisode:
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

    def initial_observation(self) -> str:
        view = _rgbd(self.task)
        _, _, _, _, grid, valid = view
        table_z = visual_table_height(grid, valid)
        self.ctx.table_z = table_z
        T_table = np.eye(4, dtype=float)
        T_table[2, 3] = table_z
        self.poses["table"] = T_table

        l_ee = self.ctx.current_ee_matrix("left")[:3, 3]
        r_ee = self.ctx.current_ee_matrix("right")[:3, 3]
        ws = (
            valid
            & (np.abs(grid[:, :, 0]) <= 0.34)
            & (grid[:, :, 1] >= -0.26)
            & (grid[:, :, 1] <= 0.08)
            & (grid[:, :, 2] > table_z + 0.008)
            & (grid[:, :, 2] < table_z + 0.20)
        )
        for ep in (l_ee, r_ee):
            d = np.linalg.norm(grid - ep[None, None, :], axis=-1)
            ws = ws & (d > 0.12)

        qr_pts = None
        try:
            cand = self._query(
                view, "initial_qrcode", "QR code sign|payment sign|table stand|sign|placard",
                mask=ws,
                template=f"{TEMPLATE}#qrcode_points_world",
            )
            if cand is not None and len(cand) >= 60:
                ext = np.quantile(cand, 0.98, axis=0) - np.quantile(cand, 0.02, axis=0)
                if 0.04 <= max(ext[:2]) <= 0.22 and 0.06 <= ext[2] <= 0.20:
                    qr_pts = cand
        except Exception:
            pass

        if qr_pts is None:
            cands = []
            for cm in split_depth_masks(ws, grid, minimum=60, connection_m=0.018):
                pts = grid[cm]
                ext = np.quantile(pts, 0.98, axis=0) - np.quantile(pts, 0.02, axis=0)
                if 0.04 <= max(ext[:2]) <= 0.22 and 0.06 <= ext[2] <= 0.20:
                    cands.append((len(pts), pts))
            if not cands:
                raise ValueError("initial_qrcode_unobserved")
            cands.sort(key=lambda x: x[0], reverse=True)
            qr_pts = cands[0][1]

        qr_pose = _qrcode_frame_from_cloud(qr_pts, table_z)
        self.poses["qrcode"] = qr_pose
        self.clouds["qrcode"] = qr_pts
        mid_x = 0.5 * (float(l_ee[0]) + float(r_ee[0]))
        return "left" if qr_pose[0, 3] < mid_x else "right"

    def approach_qrcode(self, stage):
        arm = stage.arm
        target = self.poses["qrcode"] @ np.asarray(stage.relations["approach"].T_reference_controlled, dtype=float)
        move = _move_arm_to_recorded_ee_goal(self.ctx, arm, target, label="qrcode_approach")
        return _outcome(stage, move["reached"], "ok" if move["reached"] else "qrcode_approach_not_reached", move=move)

    def pickup(self, stage, _ctx):
        arm = stage.arm
        self.policy.load()
        self.task.set_instruction(INSTRUCTION)
        start_pose = self.ctx.current_ee_matrix(arm)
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
                _move_arm_to_recorded_ee_goal(self.ctx, arm, start_pose, label="qrcode_grasp_retry_reset")
        if not result.get("physical_grasp_confirmed"):
            return {**result, "success": False, "reason": "qrcode_grasp_not_confirmed"}
        attachment, info = _closure_attachment_for_arm(self.poses["qrcode"], result["commands"], arm)
        return {
            **result, "success": True, "attachment": attachment.tolist(),
            "attachment_info": info, "attachment_source": "initial_RGBD_and_measured_closure",
        }

    def place_qrcode(self, stage):
        arm = stage.arm
        attachment = self.ctx.attachments[arm]
        if attachment is None:
            return _outcome(stage, False, "missing_runtime_qrcode_attachment")

        cur_ee = self.ctx.current_ee_matrix(arm)
        lift_ee = cur_ee.copy()
        lift_ee[2, 3] = float(cur_ee[2, 3]) + 0.08
        _move_arm_to_recorded_ee_goal(self.ctx, arm, lift_ee, label="qrcode_lift")

        T_qr_goal = self.poses["table"] @ np.asarray(stage.relations["goal"].T_reference_controlled, dtype=float)
        place_ee = T_qr_goal @ np.linalg.inv(np.asarray(attachment, dtype=float))

        pre_place = place_ee.copy()
        pre_place[2, 3] += 0.07
        m_pre = _move_arm_to_recorded_ee_goal(self.ctx, arm, pre_place, label="qrcode_pre_place")
        if not m_pre["reached"]:
            cur_lifted = self.ctx.current_ee_matrix(arm)
            R_rel = pre_place[:3, :3] @ cur_lifted[:3, :3].T
            rotvec = _R.from_matrix(R_rel).as_rotvec()
            mid_ee = cur_lifted.copy()
            mid_ee[:3, :3] = _R.from_rotvec(0.5 * rotvec).as_matrix() @ cur_lifted[:3, :3]
            mid_ee[:3, 3] = 0.5 * (cur_lifted[:3, 3] + pre_place[:3, 3])
            mid_ee[2, 3] = max(float(cur_lifted[2, 3]), float(pre_place[2, 3]))
            _move_arm_to_recorded_ee_goal(self.ctx, arm, mid_ee, label="qrcode_rotate_mid")
            m_pre = _move_arm_to_recorded_ee_goal(self.ctx, arm, pre_place, label="qrcode_pre_place_after_mid")
            if not m_pre["reached"]:
                return _outcome(stage, False, "qrcode_pre_place_not_reached", move=m_pre)

        m_place = _move_arm_to_recorded_ee_goal(self.ctx, arm, place_ee, label="qrcode_place")
        if not m_place["reached"]:
            return _outcome(stage, False, "qrcode_place_not_reached", move=m_place)

        self.ctx.robot_backend.set_gripper(arm, 1.0)
        retreat = place_ee.copy()
        retreat[2, 3] += 0.08
        _move_arm_to_recorded_ee_goal(self.ctx, arm, retreat, label="qrcode_retreat")
        self.ctx.attachments[arm] = None
        return _outcome(stage, True, "ok", move=m_place)

    def execute_stage(self, stage, _ctx):
        if stage.stage_id == "qrcode_approach":
            return self.approach_qrcode(stage)
        if stage.stage_id == "qrcode_grasp":
            res = self.pickup(stage, self.ctx)
            if res.get("success") and res.get("attachment") is not None:
                self.ctx.attachments[stage.arm] = np.asarray(res["attachment"], dtype=float)
            return _outcome(
                stage,
                bool(res.get("success")),
                str(res.get("reason", "ok")),
                **{k: v for k, v in res.items() if k not in ("commands", "success", "reason")},
            )
        if stage.stage_id == "qrcode_place":
            return self.place_qrcode(stage)
        return execute_stage(stage, self.ctx)


def _eval_rotate_qrcode(task) -> dict:
    try:
        q = np.asarray(task.qrcode.get_pose().q, dtype=float)
        if q[0] < 0:
            q = -q
        p = np.asarray(task.qrcode.get_pose().p, dtype=float)
        target_q = np.array([0.707, 0.707, 0.0, 0.0])
        return {
            "official_success": bool(task.check_success()),
            "quat_max_err": round(float(np.max(np.abs(q - target_q))), 4),
            "qrcode_p": [round(float(v), 4) for v in p],
            "qrcode_q": [round(float(v), 4) for v in q],
        }
    except Exception as exc:
        return {"official_success": False, "error": f"{type(exc).__name__}:{exc}"}


def run_rotate_qrcode_compiled_episodes(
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
    task_name: str = "rotate_qrcode",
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
        from envs.rotate_qrcode import rotate_qrcode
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
                cand = rotate_qrcode()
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
            task.step_lim = 2000
            task.set_instruction(INSTRUCTION)
            try:
                ep = RotateQRCodeEpisode(
                    task, calibration, policy, worker, ep_dir, pickup_steps, policy_guard,
                )
                try:
                    side = ep.initial_observation()
                except Exception as exc:
                    final_eval = _eval_rotate_qrcode(task)
                    row = {
                        "episode": index, "seed": used_seed, "arm": None,
                        "task_success": False, "controller_complete": False,
                        "failure_stage": "initial_perception",
                        "failure_reason": f"{type(exc).__name__}:{exc}",
                        "final_evaluation": final_eval,
                        "elapsed_s": round(time.perf_counter() - started, 3),
                    }
                    rows.append(row)
                    (ep_dir / "report.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
                    continue

                active_plan = right_plan if (side == "right" and right_plan is not None) else plan
                runner = CompiledRuleRunner(active_plan, ep.ctx, stage_executor=ep.execute_stage)
                with ObjectTruthTerminationGuard(task):
                    run_result = runner.run()
                final_eval = _eval_rotate_qrcode(task)
                stages = run_result.get("stages", [])
                failed = next((o for o in stages if not o.get("success")), None)
                row = {
                    "episode": index,
                    "seed": used_seed,
                    "arm": side,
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
