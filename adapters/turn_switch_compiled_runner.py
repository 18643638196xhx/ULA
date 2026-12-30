"""Live RoboTwin runner for compiled turn_switch rules (zero CAD, zero runtime truth)."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as _R
import torch

from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.handover.initial_depth import split_depth_masks
from adapters.pillbottle_compiled_runner import _load_pillbottle_script
from adapters.primitive_executors import (
    RuntimeContext,
    StageExecutionOutcome,
    _move_arm_to_recorded_ee_goal,
    execute_stage,
)
from adapters.rule_compiler import CompiledRulePlan
from adapters.rule_runtime import CompiledRuleRunner, RoboTwinRobotBackend
from adapters.runtime_frame_calibration import FrameCalibration
from adapters.unified_perception import PERCEPTION_SPEC, UnifiedPerceptionWorker, UnifiedVisionPerception

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_SWITCH_TEMPLATE = ULA_ROOT / "derived/pointcloud_templates/turn_switch/template.npz"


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


def _obs_switch_front_frame(pts: np.ndarray) -> np.ndarray:
    """Canonical frame anchored on the FRONT panel surface (invariant to switch box thickness)."""
    xy = pts[:, :2]
    rng = np.random.default_rng(0)
    n_pts = len(xy)
    idx_a = rng.integers(0, n_pts, size=600)
    idx_b = rng.integers(0, n_pts, size=600)
    best_score = -1.0
    best_n = np.array([0.0, -1.0])
    for a, b in zip(idx_a, idx_b):
        d = xy[b] - xy[a]
        norm = float(np.hypot(d[0], d[1]))
        if norm < 0.015:
            continue
        n = np.array([-d[1] / norm, d[0] / norm])
        if n[1] > 0:
            n = -n
        if n[1] > -0.5:
            continue
        proj = (xy - xy[a]) @ n
        cnt = int((np.abs(proj) < 0.005).sum())
        if cnt > best_score:
            best_score = cnt
            best_n = n
    proj_all = xy @ best_n
    hist, edges = np.histogram(proj_all, bins=40)
    peak_idx = int(np.argmax(hist))
    peak_val = 0.5 * (edges[peak_idx] + edges[peak_idx + 1])
    inliers = np.abs(proj_all - peak_val) < 0.008
    if int(inliers.sum()) >= 30:
        sub = xy[inliers]
        _, _, vt = np.linalg.svd(sub - np.mean(sub, axis=0), full_matrices=False)
        n = vt[1].copy()
        if n[1] > 0:
            n = -n
        if n[1] <= -0.5:
            best_n = n / np.linalg.norm(n)
    best_n = best_n / np.linalg.norm(best_n)
    proj_all = xy @ best_n
    front_d = float(np.quantile(proj_all, 0.92))
    front_pts = pts[proj_all >= front_d - 0.012]
    use_pts = front_pts if len(front_pts) >= 40 else pts
    x_ax = np.array([-best_n[0], -best_n[1], 0.0], dtype=float)
    z_ax = np.array([0.0, 0.0, 1.0], dtype=float)
    y_ax = np.cross(z_ax, x_ax)
    y_proj = use_pts[:, :2] @ y_ax[:2]
    y_mid = 0.5 * (float(np.quantile(y_proj, 0.02)) + float(np.quantile(y_proj, 0.98)))
    z_mid = 0.5 * (float(np.quantile(use_pts[:, 2], 0.02)) + float(np.quantile(use_pts[:, 2], 0.98)))
    origin_xy = front_d * best_n + y_mid * y_ax[:2]
    T = np.eye(4, dtype=float)
    T[:3, 0] = x_ax
    T[:3, 1] = y_ax
    T[:3, 2] = z_ax
    T[:3, 3] = [float(origin_xy[0]), float(origin_xy[1]), float(z_mid)]
    return T


def _outcome(stage, success, reason="ok", **details):
    return StageExecutionOutcome(
        stage.stage_id, stage.primitive, stage.controller, stage.executor, success, reason, details,
    )


class TurnSwitchEpisode:
    def __init__(self, task, calibration, worker, output):
        self.task = task
        self.worker = worker
        self.output = output
        self.poses: dict[str, np.ndarray] = {}
        self.clouds: dict[str, np.ndarray] = {}
        self.ctx = RuntimeContext(
            robot_backend=RoboTwinRobotBackend(task),
            calibration=calibration,
            perception_fn=lambda name, _reason: self.poses.get(name),
            object_cloud_fn=self.clouds.get,
            vla_fn=None,
            enable_approach_yaw_symmetry=False,
            pos_tol_m=0.004,
            rot_tol_deg=10.0,
        )
        self.home_left = self.ctx.current_ee_matrix("left")
        self.home_right = self.ctx.current_ee_matrix("right")

    def initial_observation(self) -> str:
        rgb, depth, intr, extr, grid, valid = _rgbd(self.task)
        table_z = visual_table_height(grid, valid)
        self.ctx.table_z = table_z

        l_ee = self.home_left[:3, 3]
        r_ee = self.home_right[:3, 3]
        ws = (
            valid
            & (np.abs(grid[:, :, 0]) <= 0.35)
            & (grid[:, :, 1] >= -0.10)
            & (grid[:, :, 1] <= 0.25)
            & (grid[:, :, 2] > table_z + 0.015)
            & (grid[:, :, 2] < table_z + 0.28)
        )
        for ep in (l_ee, r_ee):
            ws = ws & (np.linalg.norm(grid - ep[None, None, :], axis=-1) > 0.10)

        pts = None
        for conn_m in (0.020, 0.030):
            cands = []
            for cm in split_depth_masks(ws, grid, minimum=80, connection_m=conn_m):
                p = grid[cm]
                ext = np.quantile(p, 0.98, axis=0) - np.quantile(p, 0.02, axis=0)
                if 0.04 <= max(ext[:2]) <= 0.22 and 0.04 <= ext[2] <= 0.22:
                    cands.append((len(p), p))
            if cands:
                cands.sort(key=lambda x: x[0], reverse=True)
                pts = cands[0][1]
                break

        if pts is None or len(pts) < 60:
            prev = PERCEPTION_SPEC.copy()
            try:
                PERCEPTION_SPEC.update(
                    object_prompt="switch|light switch|wall switch",
                    support_prompt=None,
                    object_template=f"{DEFAULT_SWITCH_TEMPLATE}#switch_points_world",
                    support_template=None,
                    object_cad=None, support_cad=None, object_hints=None, support_hints=None,
                )
                est = UnifiedVisionPerception(ULA_ROOT, self.output / "uvp", worker=self.worker).estimate(
                    rgb, depth, intr, extr,
                )
                pts = np.asarray(est.cup_points_world, dtype=float)
            finally:
                PERCEPTION_SPEC.clear()
                PERCEPTION_SPEC.update(prev)

        if pts is None or len(pts) < 40:
            raise ValueError("switch_not_observed")

        T_sw = _obs_switch_front_frame(pts)
        self.poses["switch"] = T_sw
        self.clouds["switch"] = pts
        face_dir = -T_sw[:3, 0]
        return "right" if float(face_dir[0]) > 0.0 else "left"

    def execute_stage(self, stage, _ctx):
        if stage.stage_id != "turn_switch":
            return execute_stage(stage, self.ctx)

        rel = {k: np.asarray(v.T_reference_controlled, dtype=float) for k, v in stage.relations.items()}
        T_sw = self.poses["switch"]
        face_dir = -T_sw[:3, 0]
        arm = "right" if float(face_dir[0]) > 0.0 else "left"

        self.ctx.robot_backend.set_gripper(arm, 0.0)
        rel_pre = rel[f"{arm}_pre_push"]
        rel_push = rel[f"{arm}_push"]
        ee_x_loc = rel_push[:3, 0] / max(1e-6, float(np.linalg.norm(rel_push[:3, 0])))
        pivot_loc = rel_push[:3, 3] + 0.13 * ee_x_loc
        r_pre = False
        T_push_sel = T_sw @ rel_push
        for dpitch in (0.0, 6.0, 12.0, 18.0, -6.0):
            if abs(dpitch) < 1e-3:
                rp_pre, rp_push = rel_pre, rel_push
            else:
                Ry = _R.from_euler("y", dpitch, degrees=True).as_matrix()
                rp_pre = rel_pre.copy()
                rp_push = rel_push.copy()
                rp_pre[:3, :3] = Ry @ rel_pre[:3, :3]
                rp_push[:3, :3] = Ry @ rel_push[:3, :3]
                rp_pre[:3, 3] = pivot_loc + Ry @ (rel_pre[:3, 3] - pivot_loc)
                rp_push[:3, 3] = pivot_loc + Ry @ (rel_push[:3, 3] - pivot_loc)
            T_pre_c = T_sw @ rp_pre
            m_pre = _move_arm_to_recorded_ee_goal(self.ctx, arm, T_pre_c, label="switch_pre_push")
            if m_pre.get("reached"):
                r_pre = True
                T_push_sel = T_sw @ rp_push
                print(f"[turn_switch] pre arm={arm} dpitch={dpitch:+.0f} reached=True", flush=True)
                break
        if not r_pre:
            print(f"[turn_switch] pre arm={arm} reached=False", flush=True)
            return _outcome(stage, False, "switch_pre_push_failed", arm=arm)

        m_push = _move_arm_to_recorded_ee_goal(self.ctx, arm, T_push_sel, label="switch_push")
        r_push = m_push.get("reached")
        print(f"[turn_switch] push arm={arm} reached={r_push}", flush=True)



        return _outcome(stage, True, "ok", arm=arm)


def _eval_turn_switch(task) -> dict[str, Any]:
    try:
        lim = task.switch.get_qlimits()[0]
        q = float(task.switch.get_qpos()[0])
        return {
            "official_success": bool(task.check_success()),
            "qpos": round(q, 4),
            "target_min": round(float(lim[1]) - 0.05, 4),
            "model_id": int(task.model_id),
        }
    except Exception as exc:
        return {"official_success": False, "error": f"{type(exc).__name__}:{exc}"}


def run_turn_switch_compiled_episodes(
    plan: CompiledRulePlan,
    calibration: FrameCalibration,
    *,
    output_dir: Path,
    task_config_name: str = "demo_clean",
    episodes: int = 5,
    seed: int = 0,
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
        from envs.turn_switch import turn_switch
        from envs.utils.create_actor import UnStableError

        args = pb.parse_args(["--output", str(output_dir / "_pb_cfg_tmp")])
        args.task_config = task_config_name
        cfg = pb.task_config(args)
        cfg["task_name"] = "turn_switch"
        cfg["eval_mode"] = True
        cfg["render_freq"] = 0
        cfg["save_data"] = False
        cfg["need_plan"] = True
        cfg["camera"].update(collect_head_camera=True, collect_wrist_camera=True)
        cfg["data_type"].update(
            rgb=True, depth=True, endpose=True, qpos=True,
            mesh_segmentation=False, actor_segmentation=False,
        )
        worker = UnifiedPerceptionWorker(ULA_ROOT, output_dir / "vision_worker")
        next_seed = seed

        for index in range(episodes):
            started = time.perf_counter()
            ep_dir = output_dir / f"episode_{index:04d}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            task = None
            used_seed = next_seed
            for _attempt in range(25):
                cand = turn_switch()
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
            task.step_lim = 1500
            try:
                ep = TurnSwitchEpisode(task, calibration, worker, ep_dir)
                with pb.ObjectTruthTerminationGuard(task):
                    arm = ep.initial_observation()
                    runner = CompiledRuleRunner(plan, ep.ctx, stage_executor=ep.execute_stage)
                    run_res = runner.run()
                ev = _eval_turn_switch(task)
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
                ev = _eval_turn_switch(task)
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
            "task": "turn_switch",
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
