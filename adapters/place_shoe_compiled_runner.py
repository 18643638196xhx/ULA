"""Live RoboTwin runner for compiled place_shoe rules (zero CAD, zero runtime truth)."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy import ndimage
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
from adapters.rule_compiler import CompiledRulePlan
from adapters.rule_runtime import CompiledRuleRunner, RoboTwinRobotBackend
from adapters.runtime_frame_calibration import FrameCalibration
from adapters.unified_perception import (
    PERCEPTION_SPEC,
    UnifiedPerceptionWorker,
    UnifiedVisionPerception,
    estimate_template_z_yaw_rotation,
)
from adapters.worldla import WorldLA

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_SHOE_INSTRUCTION = "Grab the shoe and place it on the blue mat."
DEFAULT_SHOE_TEMPLATE = ULA_ROOT / "derived/pointcloud_templates/place_shoe/template.npz"
MERGED_SHOE_TEMPLATE = ULA_ROOT / "results/demo_multiview_template_place_shoe_both_v1/merged_template.npz"


def _canonical_shoe_rotation(pts: np.ndarray) -> np.ndarray:
    """Pure 3D geometric canonical Z-rotation: 2D PCA major axis oriented toward the taller upper-30% end."""
    pts = np.asarray(pts, dtype=float)
    xy = pts[:, :2]
    lo, hi = np.quantile(xy, [0.02, 0.98], axis=0)
    c_xy = 0.5 * (lo + hi)
    d = xy - c_xy
    cov = np.cov(d.T)
    _, eigvecs = np.linalg.eigh(cov)
    u = eigvecs[:, 1]
    s = d @ u
    z = pts[:, 2]
    thr = float(np.quantile(z, 0.70))
    val = float(np.mean(s[z >= thr]))
    if abs(val) < 1e-6:
        z_rel = np.clip(z - float(np.quantile(z, 0.02)), 0.0, None)
        val = float(np.sum((z_rel ** 2) * s))
    if val < 0.0:
        u = -u
    yaw = float(np.arctan2(u[1], u[0]))
    c, sn = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _rgbd(task):
    cam = task.get_camera_observation("head_camera")
    rgb = np.asarray(cam["rgb"])
    depth = np.asarray(cam["depth"], dtype=float)
    if depth.size and float(np.nanmax(depth)) < 20.0:
        depth = depth * 1000.0
    intr = np.asarray(cam["intrinsic_cv"], dtype=float)
    extr = np.asarray(cam["extrinsic_cv"], dtype=float)
    grid, valid = world_points_image(depth, intr, extr)
    return rgb, depth, intr, extr, grid, valid


def refine_inhand_shoe_from_rgbd(task, cur_ee: np.ndarray, att: np.ndarray, table_z: float) -> np.ndarray:
    """Measure actual in-hand shoe XY bbox center after lift via head RGB-D."""
    cur = np.asarray(cur_ee, dtype=float)
    att = np.asarray(att, dtype=float)
    T_pred = cur @ att
    px, py, pz = float(T_pred[0, 3]), float(T_pred[1, 3]), float(T_pred[2, 3])
    _, _, _, _, grid, valid = _rgbd(task)
    z_lo = max(float(table_z) + 0.025, pz - 0.02)
    z_hi = min(pz + 0.14, float(cur[2, 3]) - 0.075)
    if z_hi <= z_lo + 0.01:
        return att
    roi = (
        valid
        & (((grid[:, :, 0] - px) ** 2 + (grid[:, :, 1] - py) ** 2) <= (0.16 ** 2))
        & (grid[:, :, 2] >= z_lo)
        & (grid[:, :, 2] <= z_hi)
    )
    pts = grid[roi]
    if len(pts) < 60:
        print(f"[place_shoe] inhand_reobs skipped n_pts={len(pts)}", flush=True)
        return att
    lo, hi = np.quantile(pts[:, :2], [0.02, 0.98], axis=0)
    ext = hi - lo
    if not (0.06 <= float(max(ext)) <= 0.30):
        print(f"[place_shoe] inhand_reobs skipped ext={np.round(ext, 3).tolist()}", flush=True)
        return att
    mx, my = float(0.5 * (lo[0] + hi[0])), float(0.5 * (lo[1] + hi[1]))
    dx, dy = mx - px, my - py
    if float(np.hypot(dx, dy)) > 0.06:
        print(f"[place_shoe] inhand_reobs skipped large dxy=({dx:+.3f},{dy:+.3f})", flush=True)
        return att
    T_meas = T_pred.copy()
    T_meas[0, 3] = mx
    T_meas[1, 3] = my
    print(f"[place_shoe] inhand_reobs n_pts={len(pts)} dxy=({dx:+.4f},{dy:+.4f})", flush=True)
    return np.linalg.inv(cur) @ T_meas


def _outcome(stage, success, reason="ok", **details):
    return StageExecutionOutcome(
        stage.stage_id, stage.primitive, stage.controller, stage.executor, success, reason, details,
    )


class PlaceShoeEpisode:
    def __init__(self, task, calibration, policy, worker, output, pickup_steps, policy_guard):
        self.task = task
        self.policy = policy
        self.worker = worker
        self.output = output
        self.pickup_steps = int(pickup_steps)
        self.policy_guard = policy_guard
        self.poses: dict[str, np.ndarray] = {}
        self.clouds: dict[str, np.ndarray] = {}
        self.ctx = RuntimeContext(
            robot_backend=RoboTwinRobotBackend(task),
            calibration=calibration,
            perception_fn=lambda name, _reason: self.poses.get(name),
            object_cloud_fn=self.clouds.get,
            vla_fn=None,
            enable_approach_yaw_symmetry=False,
            pos_tol_m=0.012,
            rot_tol_deg=10.0,
        )
        self.home_left = self.ctx.current_ee_matrix("left")
        self.home_right = self.ctx.current_ee_matrix("right")

    def _fallback_uvp(self, view, label):
        rgb, depth, intr, extr, _, _ = view
        prev = PERCEPTION_SPEC.copy()
        try:
            PERCEPTION_SPEC.update(
                object_prompt="shoe|sneaker|running shoe|footwear",
                support_prompt="blue mat|mat|pad|rectangle mat|target",
                object_template=f"{DEFAULT_SHOE_TEMPLATE}#shoe_points_world",
                support_template=f"{DEFAULT_SHOE_TEMPLATE}#target_points_world",
                object_cad=None, support_cad=None, object_hints=None, support_hints=None,
            )
            return UnifiedVisionPerception(ULA_ROOT, self.output / label, worker=self.worker).estimate(
                rgb, depth, intr, extr,
            )
        finally:
            PERCEPTION_SPEC.clear()
            PERCEPTION_SPEC.update(prev)

    def initial_observation(self) -> str:
        view = _rgbd(self.task)
        rgb, _, _, _, grid, valid = view
        table_z = visual_table_height(grid, valid)
        self.ctx.table_z = table_z

        l_ee = self.home_left[:3, 3]
        r_ee = self.home_right[:3, 3]
        ws = (
            valid
            & (np.abs(grid[:, :, 0]) <= 0.35)
            & (grid[:, :, 1] >= -0.22)
            & (grid[:, :, 1] <= 0.16)
            & (grid[:, :, 2] > table_z + 0.008)
            & (grid[:, :, 2] < table_z + 0.22)
        )
        for ep in (l_ee, r_ee):
            ws = ws & (np.linalg.norm(grid - ep[None, None, :], axis=-1) > 0.10)

        shoe_pts = None
        for conn_m in (0.020, 0.030):
            cands = []
            for cm in split_depth_masks(ws, grid, minimum=60, connection_m=conn_m):
                pts = grid[cm]
                ext = np.quantile(pts, 0.98, axis=0) - np.quantile(pts, 0.02, axis=0)
                if 0.06 <= max(ext[:2]) <= 0.30 and 0.025 <= ext[2] <= 0.18:
                    cands.append((len(pts), pts))
            if cands:
                cands.sort(key=lambda x: x[0], reverse=True)
                shoe_pts = cands[0][1]
                break

        est_fb = None
        if shoe_pts is None:
            est_fb = self._fallback_uvp(view, "initial_uvp")
            pts_fb = np.asarray(est_fb.cup_points_world, dtype=float)
            if len(pts_fb) >= 20:
                shoe_pts = pts_fb
        if shoe_pts is None or len(shoe_pts) < 20:
            raise ValueError("shoe_not_observed")

        s_lo, s_hi = np.quantile(shoe_pts[:, :2], [0.02, 0.98], axis=0)
        s_mid = 0.5 * (s_lo + s_hi)
        T_shoe = np.eye(4, dtype=float)
        T_shoe[:3, 3] = [float(s_mid[0]), float(s_mid[1]), float(table_z)]
        T_shoe[:3, :3] = _canonical_shoe_rotation(shoe_pts)
        self.poses["shoe"] = T_shoe
        self.clouds["shoe"] = shoe_pts

        # Blue mat on table (26cm x 10cm)
        pad_xy = None
        tbl = (
            valid
            & (np.abs(grid[:, :, 0]) <= 0.25)
            & (grid[:, :, 1] >= -0.22)
            & (grid[:, :, 1] <= 0.06)
            & (np.abs(grid[:, :, 2] - table_z) < 0.008)
        )
        r_ch, g_ch, b_ch = rgb[:, :, 0].astype(float), rgb[:, :, 1].astype(float), rgb[:, :, 2].astype(float)
        blue = tbl & ((b_ch - np.maximum(r_ch, g_ch)) > 40.0)
        lbl, n = ndimage.label(blue)
        if n > 0:
            best_sz, best_cm = max(((int((lbl == i).sum()), lbl == i) for i in range(1, n + 1)), key=lambda x: x[0])
            if best_sz >= 200:
                ppts = grid[best_cm]
                p_lo, p_hi = np.quantile(ppts[:, :2], [0.02, 0.98], axis=0)
                pad_xy = 0.5 * (p_lo + p_hi)
        if pad_xy is None:
            if est_fb is None:
                est_fb = self._fallback_uvp(view, "pad_uvp")
            pad_xy = np.asarray(est_fb.coaster_world_center[:2], dtype=float)

        T_pad = np.eye(4, dtype=float)
        T_pad[:3, 3] = [float(pad_xy[0]), float(pad_xy[1]), float(table_z)]
        self.poses["target_block"] = T_pad
        self.poses["target"] = T_pad
        self.poses["pad"] = T_pad
        mid_x = 0.5 * (float(self.home_left[0, 3]) + float(self.home_right[0, 3]))
        return "left" if float(s_mid[0]) < mid_x else "right"

    def _grasp_shoe(self, arm: str, start_pose: np.ndarray, att_rel: np.ndarray | None) -> dict:
        self.policy.load()
        self.task.set_instruction(DEFAULT_SHOE_INSTRUCTION)
        result = {}
        for attempt in range(2):
            if hasattr(self.policy, "reset"):
                self.policy.reset()
            self.task.step_lim = int(self.task.take_action_cnt) + max(500, self.pickup_steps + 250)
            with self.policy_guard(self.policy):
                result = _rollout_worldla_grasp(
                    self.task, self.policy, arm,
                    max_steps=self.pickup_steps,
                    minimum_blocked_opening=0.008,
                )
            if result.get("physical_grasp_confirmed"):
                break
            if attempt == 0:
                self.ctx.robot_backend.set_gripper(arm, 1.0)
                _move_arm_to_recorded_ee_goal(self.ctx, arm, start_pose, label="shoe_retry_reset")
        if not result.get("physical_grasp_confirmed"):
            return {**result, "success": False, "reason": "shoe_grasp_not_confirmed"}
        att, info = _closure_attachment_for_arm(self.poses["shoe"], result["commands"], arm)
        att = np.asarray(att, dtype=float).copy()
        return {**result, "success": True, "attachment": att, "attachment_info": info}

    def _refine_inhand_shoe(self, arm: str, att: np.ndarray) -> np.ndarray:
        """Measure actual in-hand shoe XY bbox center after lift via head RGB-D to remove grasp slip."""
        cur = self.ctx.current_ee_matrix(arm)
        return refine_inhand_shoe_from_rgbd(self.task, cur, att, float(self.ctx.table_z))

    def execute_stage(self, stage, _ctx):
        if stage.stage_id != "place_shoe":
            return execute_stage(stage, self.ctx)

        rel = {k: np.asarray(v.T_reference_controlled, dtype=float) for k, v in stage.relations.items()}
        T_shoe = self.poses["shoe"]
        T_pad = self.poses["target_block"]
        mid_x = 0.5 * (float(self.home_left[0, 3]) + float(self.home_right[0, 3]))
        arm = "left" if float(T_shoe[0, 3]) < mid_x else "right"

        self.ctx.robot_backend.set_gripper(arm, 1.0)
        T_app_base = T_shoe @ rel[f"{arm}_approach"]
        app_ok = False
        T_app = T_app_base
        for dz in (0.0, -0.02, -0.035):
            T_c = T_app_base.copy()
            T_c[2, 3] += dz
            if _move_arm_to_recorded_ee_goal(self.ctx, arm, T_c, label="shoe_approach")["reached"]:
                app_ok = True
                T_app = T_c
                print(f"[place_shoe] approach arm={arm} dz={dz:.3f} reached=True", flush=True)
                break
        if not app_ok:
            return _outcome(stage, False, "shoe_approach_failed", arm=arm)

        res = self._grasp_shoe(arm, T_app, rel.get(f"{arm}_attachment"))
        if not res.get("success"):
            return _outcome(stage, False, "shoe_grasp_failed", arm=arm)
        att = res["attachment"]

        cur = self.ctx.current_ee_matrix(arm)
        lifted = False
        for dz in (0.08, 0.065, 0.05):
            lift = cur.copy()
            lift[2, 3] = float(cur[2, 3]) + dz
            if _move_arm_to_recorded_ee_goal(self.ctx, arm, lift, label="shoe_lift")["reached"]:
                lifted = True
                break
        if not lifted:
            return _outcome(stage, False, "shoe_lift_failed", arm=arm)

        att = self._refine_inhand_shoe(arm, att)

        T_goal = T_pad @ rel[f"{arm}_goal"]
        place_ee = T_goal @ np.linalg.inv(att)
        def _rz_mat(rad: float) -> np.ndarray:
            c, s = float(np.cos(rad)), float(np.sin(rad))
            return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)

        def _reach_pre_place(pre_ee: np.ndarray) -> str | None:
            r0 = _move_arm_to_recorded_ee_goal(self.ctx, arm, pre_ee, label="shoe_pre_place")
            if r0["reached"]:
                return "direct"
            cur_ee = self.ctx.current_ee_matrix(arm)
            R_rel = pre_ee[:3, :3] @ cur_ee[:3, :3].T
            dyaw = float(np.arctan2(R_rel[1, 0], R_rel[0, 0]))
            dyaw_opp = dyaw - 2.0 * np.pi if dyaw >= 0.0 else dyaw + 2.0 * np.pi
            z_hi = max(float(cur_ee[2, 3]), float(pre_ee[2, 3]))
            for mode, fracs, ang in (
                ("short_mid", (0.5,), dyaw),
                ("opp_turn", (1.0 / 3.0, 2.0 / 3.0), dyaw_opp),
            ):
                ok_all = True
                for k, f in enumerate(fracs):
                    mid = np.eye(4, dtype=float)
                    mid[:3, 3] = (1.0 - f) * cur_ee[:3, 3] + f * pre_ee[:3, 3]
                    mid[2, 3] = z_hi
                    mid[:3, :3] = _rz_mat(f * ang) @ cur_ee[:3, :3]
                    if not _move_arm_to_recorded_ee_goal(self.ctx, arm, mid, label=f"shoe_pre_{mode}_{k}")["reached"]:
                        ok_all = False
                        break
                if ok_all and _move_arm_to_recorded_ee_goal(self.ctx, arm, pre_ee, label=f"shoe_pre_{mode}_final")["reached"]:
                    return mode
            return None

        placed = False
        for pre_dz in (0.12, 0.09, 0.065):
            pre_ee = place_ee.copy()
            pre_ee[2, 3] += pre_dz
            via = _reach_pre_place(pre_ee)
            if via is None:
                continue
            if _move_arm_to_recorded_ee_goal(self.ctx, arm, place_ee, label="shoe_place")["reached"]:
                placed = True
                print(f"[place_shoe] place arm={arm} pre_dz={pre_dz:.3f} via={via} reached=True", flush=True)
                break
        if not placed:
            return _outcome(stage, False, "shoe_place_failed", arm=arm)

        self.ctx.robot_backend.set_gripper(arm, 1.0)
        for dz in (0.09, 0.06):
            ret = place_ee.copy()
            ret[2, 3] += dz
            if _move_arm_to_recorded_ee_goal(self.ctx, arm, ret, label="shoe_retreat")["reached"]:
                break
        return _outcome(stage, True, "ok", arm=arm)


def _eval_place_shoe(task) -> dict[str, Any]:
    try:
        sp = np.asarray(task.shoe.get_pose().p, dtype=float)
        sq = np.asarray(task.shoe.get_pose().q, dtype=float)
        if sq[0] < 0:
            sq = -sq
        tp = np.asarray(task.target_block.get_pose().p, dtype=float)
        tq = np.array([0.5, 0.5, -0.5, -0.5], dtype=float)
        return {
            "official_success": bool(task.check_success()),
            "dx_mm": round(float((sp[0] - tp[0]) * 1000.0), 2),
            "dy_mm": round(float((sp[1] - tp[1]) * 1000.0), 2),
            "z_err_mm": round(float(abs(sp[2] - tp[2]) * 1000.0), 2),
            "quat_max_err": round(float(np.max(np.abs(sq - tq))), 4),
            "shoe_id": int(task.shoe_id),
            "left_open": bool(task.is_left_gripper_open()),
            "right_open": bool(task.is_right_gripper_open()),
        }
    except Exception as exc:
        return {"official_success": False, "error": f"{type(exc).__name__}:{exc}"}


def run_place_shoe_compiled_episodes(
    plan: CompiledRulePlan,
    calibration: FrameCalibration,
    *,
    output_dir: Path,
    task_config_name: str = "demo_clean",
    episodes: int = 5,
    seed: int = 0,
    pickup_steps: int = 120,
    worldla_model_dir: Path = DEFAULT_WORLDLA_MODEL_DIR,
    worldla_asset_checkpoint: Path = DEFAULT_WORLDLA_ASSET_CKPT,
    right_plan: CompiledRulePlan | None = None,
) -> dict[str, Any]:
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
        from envs.place_shoe import place_shoe
        from envs.utils.create_actor import UnStableError

        args = pb.parse_args(["--output", str(output_dir / "_pb_cfg_tmp")])
        args.task_config = task_config_name
        cfg = pb.task_config(args)
        cfg["task_name"] = "place_shoe"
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
                cand = place_shoe()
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
            task.step_lim = 2500
            try:
                ep = PlaceShoeEpisode(task, calibration, policy, worker, ep_dir, pickup_steps, policy_guard)
                with pb.ObjectTruthTerminationGuard(task):
                    arm = ep.initial_observation()
                    runner = CompiledRuleRunner(plan, ep.ctx, stage_executor=ep.execute_stage)
                    run_res = runner.run()
                ev = _eval_place_shoe(task)
                outcomes = run_res.get("stage_outcomes", []) if isinstance(run_res, dict) else getattr(run_res, "stage_outcomes", [])
                ctrl_ok = bool(run_res.get("success")) if isinstance(run_res, dict) else bool(getattr(run_res, "success", False))
                last_fail = next((s for s in outcomes if not (s.get("success") if isinstance(s, dict) else s.success)), None)
                f_stage = (last_fail.get("stage_id") if isinstance(last_fail, dict) else last_fail.stage_id) if last_fail else None
                f_reason = (last_fail.get("reason") if isinstance(last_fail, dict) else last_fail.reason) if last_fail else None
                rows.append({
                    "episode": index,
                    "seed": used_seed,
                    "arm": arm,
                    "task_success": bool(ev.get("official_success")),
                    "controller_complete": ctrl_ok,
                    "failure_stage": f_stage,
                    "failure_reason": f_reason,
                    "final_evaluation": ev,
                    "elapsed_s": round(time.perf_counter() - started, 3),
                })
            except Exception as exc:
                ev = _eval_place_shoe(task)
                rows.append({
                    "episode": index,
                    "seed": used_seed,
                    "task_success": bool(ev.get("official_success")),
                    "controller_complete": False,
                    "failure_stage": "exception",
                    "failure_reason": f"{type(exc).__name__}:{exc}",
                    "final_evaluation": ev,
                    "elapsed_s": round(time.perf_counter() - started, 3),
                })
            finally:
                try:
                    task.close_env(clear_cache=True)
                except Exception:
                    pass
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        succ = sum(1 for r in rows if r["task_success"])
        summary = {
            "task": "place_shoe",
            "episodes": len(rows),
            "task_success": succ,
            "success_rate": round(succ / max(1, len(rows)), 4),
            "rows": rows,
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary
    finally:
        if worker is not None:
            try:
                worker.close()
            except Exception:
                pass
        os.chdir(prev_cwd)
