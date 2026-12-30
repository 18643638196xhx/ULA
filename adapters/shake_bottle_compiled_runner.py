"""Live RoboTwin runner for compiled shake_bottle rules (RGB-D geometry + PCA top-down grasp, zero CAD, zero truth)."""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from adapters.gdino_worker import GDinoClient
from adapters.handover.take_rollout import measured_gripper_opening
from adapters.handover_compiled_runner import RoboTwinRobotBackend
from adapters.pillbottle_compiled_runner import (
    DEFAULT_WORLDLA_ASSET_CKPT,
    DEFAULT_WORLDLA_MODEL_DIR,
    _load_pillbottle_script,
)
from adapters.rule_compiler import CompiledRulePlan
from adapters.runtime_frame_calibration import FrameCalibration
from adapters.shake_bottle_horizontally_compiled_runner import (
    TIP_OFFSET_M,
    _detect_horizontal_bottle,
    _grasp_horizontal_bottle,
    _mat_to_pose,
    _move_and_settle,
    _pose_to_mat,
)

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_SHAKE_INSTRUCTION = "Grab the bottle and shake it three times."


def _lift_and_shake_bottle(
    backend: RoboTwinRobotBackend,
    task: Any,
    arm: str,
    ee_grasp_pose: list[float],
    table_z: float,
) -> tuple[bool, str]:
    """Lift the gripped bottle well above 0.8+table_z_bias and shake it 3 times."""
    T_grasp = _pose_to_mat(ee_grasp_pose)
    gx, gy, gz = float(T_grasp[0, 3]), float(T_grasp[1, 3]), float(T_grasp[2, 3])
    sign = 1.0 if arm == "right" else -1.0

    lift_cands: list[np.ndarray] = []
    for dz_abs in (0.18, 0.14):
        T_c = T_grasp.copy()
        T_c[2, 3] = max(gz + 0.11, table_z + dz_abs + TIP_OFFSET_M)
        lift_cands.append(T_c)
    for dx, dy, z_tgt, tilt_deg in (
        (0.06 * sign, -0.05, table_z + 0.16 + TIP_OFFSET_M, 0.0),
        (0.08 * sign, -0.08, table_z + 0.16 + TIP_OFFSET_M, 25.0),
        (0.08 * sign, -0.08, table_z + 0.16 + TIP_OFFSET_M, -25.0),
        (0.04 * sign, -0.06, table_z + 0.14 + TIP_OFFSET_M, 35.0),
        (0.04 * sign, -0.06, table_z + 0.14 + TIP_OFFSET_M, -35.0),
    ):
        T_c = T_grasp.copy()
        T_c[0, 3] = float(np.clip(gx + dx, -0.26, 0.26))
        T_c[1, 3] = float(np.clip(gy + dy, -0.20, 0.04))
        T_c[2, 3] = z_tgt
        if abs(tilt_deg) > 1e-3:
            T_c[:3, :3] = T_grasp[:3, :3] @ Rotation.from_euler("y", tilt_deg, degrees=True).as_matrix()
        lift_cands.append(T_c)
    R_side = Rotation.from_euler("z", -30.0 * sign, degrees=True).as_matrix()
    T_side = np.eye(4, dtype=float)
    T_side[:3, :3] = R_side @ np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    T_side[:3, 3] = [0.18 * sign, -0.10, table_z + 0.22]
    lift_cands.append(T_side)

    lifted = False
    for T_lift in lift_cands:
        if _move_and_settle(backend, arm, _mat_to_pose(T_lift), 0.024, 16.0, max_steps=50):
            lifted = True
            break
    if not lifted:
        return False, "lift_failed"

    if float(measured_gripper_opening(task.robot, arm)) <= 0.008:
        return False, "slipped_during_lift"

    T_base = _pose_to_mat(list(backend.get_arm_pose(arm)))
    # Vertical/oscillating shake: 3 cycles of up/down + pitch oscillation while holding firmly
    R_up = Rotation.from_euler("x", 24.0, degrees=True).as_matrix()
    R_dn = Rotation.from_euler("x", -24.0, degrees=True).as_matrix()

    T_up = T_base.copy()
    T_up[2, 3] = float(T_base[2, 3]) + 0.050
    T_up[:3, :3] = T_base[:3, :3] @ R_up

    T_dn = T_base.copy()
    T_dn[2, 3] = max(table_z + 0.13 + TIP_OFFSET_M, float(T_base[2, 3]) - 0.035)
    T_dn[:3, :3] = T_base[:3, :3] @ R_dn

    for _ in range(3):
        _move_and_settle(backend, arm, _mat_to_pose(T_up), 0.028, 20.0, max_steps=28)
        _move_and_settle(backend, arm, _mat_to_pose(T_dn), 0.028, 20.0, max_steps=28)
    _move_and_settle(backend, arm, _mat_to_pose(T_base), 0.025, 18.0, max_steps=30)

    if float(measured_gripper_opening(task.robot, arm)) <= 0.008:
        return False, "slipped_during_shake"
    return True, "ok"


def _eval_shake_bottle(task: Any) -> dict[str, Any]:
    try:
        bp = np.asarray(task.bottle.get_pose().p, dtype=float)
        return {
            "official_success": bool(task.check_success()),
            "bottle_z": round(float(bp[2]), 4),
            "target_z_min": round(float(0.8 + task.table_z_bias), 4),
            "bottle_id": int(task.bottle_id),
        }
    except Exception as exc:
        return {"official_success": False, "error": f"{type(exc).__name__}:{exc}"}


def run_shake_bottle_compiled_episodes(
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
) -> dict[str, Any]:
    del plan, calibration, worldla_model_dir, worldla_asset_checkpoint
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    old_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    mod = _load_pillbottle_script()
    from envs.shake_bottle import shake_bottle

    fake_args = SimpleNamespace(
        task_config=task_config_name,
        arm=None,
        camera_shader="default",
        render_freq=0,
        clear_cache_freq=1,
        eval_video_log=False,
        video=False,
        randomized=(task_config_name == "demo_randomized"),
        seed=seed,
        episodes=episodes,
        output=output_dir,
        instruction=DEFAULT_SHAKE_INSTRUCTION,
        object_prompt="bottle",
        target_prompt="",
        max_vla_steps=max(900, pickup_steps + 600),
    )
    cfg = mod.task_config(fake_args)
    cfg["need_plan"] = True
    cfg["render_freq"] = 0
    cfg["save_data"] = False

    gdino_box: dict[str, Any] = {"client": None}

    def _get_gdino() -> GDinoClient:
        if gdino_box["client"] is None:
            gdino_box["client"] = GDinoClient(ROBOTWIN_ROOT)
        return gdino_box["client"]

    rows: list[dict[str, Any]] = []
    next_seed = seed
    try:
        for ep_idx in range(episodes):
            t0 = time.perf_counter()
            ep_seed = next_seed
            while True:
                task = shake_bottle()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(
                        f"[shake_bottle] ep={ep_idx} seed={ep_seed} UnStableError ({exc}), skipping seed",
                        flush=True,
                    )
                    try:
                        task.close_env(clear_cache=True)
                    except Exception:
                        pass
                    ep_seed += 1
                    if ep_seed > seed + episodes + 120:
                        raise

            ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            perc_audit: dict[str, Any] = {}
            overall_ok = True
            fail_stage = ""
            fail_reason = ""
            used_arm = ""

            try:
                task.step_lim = max(1200, pickup_steps + 900)
                if not task.get_instruction():
                    task.set_instruction(DEFAULT_SHAKE_INSTRUCTION)

                with mod.ObjectTruthTerminationGuard(task):
                    mod.snapshot(task, ep_dir, "initial")
                    try:
                        backend = RoboTwinRobotBackend(task)
                        home_left = list(backend.get_arm_pose("left"))
                        home_right = list(backend.get_arm_pose("right"))

                        obs = task.get_obs()
                        cam = obs["observation"]["head_camera"]
                        rgb = np.asarray(cam["rgb"])
                        depth = np.asarray(cam["depth"], dtype=float)
                        if depth.size and float(np.nanmax(depth)) < 20.0:
                            depth = depth * 1000.0
                        intr = np.asarray(cam["intrinsic_cv"], dtype=float)
                        ext = np.asarray(cam["extrinsic_cv"], dtype=float)

                        bottle, table_z, audit = _detect_horizontal_bottle(
                            rgb, depth, intr, ext, home_left, home_right, gdino_fn=_get_gdino
                        )
                        perc_audit.update(audit)

                        if bottle is None:
                            overall_ok = False
                            fail_stage = "perception"
                            fail_reason = "bottle_not_observed"
                        else:
                            bx, by, bh, maj = bottle["cx"], bottle["cy"], bottle["H"], bottle["maj"]
                            primary_arm = "right" if bx >= 0.0 else "left"
                            alt_arm = "left" if primary_arm == "right" else "right"
                            arm_order = [primary_arm, alt_arm] if abs(bx) <= 0.14 else [primary_arm]

                            ok_g = False
                            ee_g: list[float] = []
                            for arm_try in arm_order:
                                used_arm = arm_try
                                ok_g, ee_g = _grasp_horizontal_bottle(
                                    backend, task, arm_try, bx, by, bh, maj, table_z
                                )
                                if ok_g:
                                    break
                                _move_and_settle(
                                    backend,
                                    arm_try,
                                    home_left if arm_try == "left" else home_right,
                                    0.030,
                                    20.0,
                                    max_steps=40,
                                )
                                obs2 = task.get_obs()
                                cam2 = obs2["observation"]["head_camera"]
                                d2 = np.asarray(cam2["depth"], dtype=float)
                                if d2.size and float(np.nanmax(d2)) < 20.0:
                                    d2 = d2 * 1000.0
                                b2, _, _ = _detect_horizontal_bottle(
                                    np.asarray(cam2["rgb"]),
                                    d2,
                                    np.asarray(cam2["intrinsic_cv"], dtype=float),
                                    np.asarray(cam2["extrinsic_cv"], dtype=float),
                                    home_left,
                                    home_right,
                                    gdino_fn=_get_gdino,
                                    ref_xy=(bx, by),
                                    search_radius=0.14,
                                )
                                if b2 is not None:
                                    bx, by, bh, maj = b2["cx"], b2["cy"], b2["H"], b2["maj"]

                            if not ok_g:
                                overall_ok = False
                                fail_stage = "grasp"
                                fail_reason = "bottle_grasp_failed"
                            else:
                                ok_sh, sh_reason = _lift_and_shake_bottle(
                                    backend, task, used_arm, ee_g, table_z
                                )
                                if not ok_sh:
                                    overall_ok = False
                                    fail_stage = "shake"
                                    fail_reason = sh_reason
                    except Exception as exc:
                        overall_ok = False
                        fail_stage = "runtime"
                        fail_reason = f"{type(exc).__name__}:{exc}"
                    mod.snapshot(task, ep_dir, "final")

                ev = _eval_shake_bottle(task)
                elapsed = round(time.perf_counter() - t0, 2)
                row = {
                    "episode": ep_idx,
                    "seed": ep_seed,
                    "arm": used_arm,
                    "official_success": bool(ev.get("official_success", False)),
                    "stage_success": overall_ok,
                    "fail_stage": fail_stage,
                    "fail_reason": fail_reason,
                    "eval": ev,
                    "perception": perc_audit,
                    "elapsed_s": elapsed,
                }
                rows.append(row)
                (ep_dir / "result.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
                print(
                    f"[shake_bottle] ep={ep_idx} seed={ep_seed} arm={used_arm} "
                    f"official={row['official_success']} stage_ok={overall_ok} "
                    f"fail={fail_stage}:{fail_reason} eval={ev} elapsed={elapsed}s",
                    flush=True,
                )
            finally:
                try:
                    task.close_env(clear_cache=True)
                except Exception:
                    pass
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        if gdino_box["client"] is not None:
            gdino_box["client"].close()
        os.chdir(old_cwd)

    summary = {
        "task": "shake_bottle",
        "task_config": task_config_name,
        "episodes": len(rows),
        "official_success_count": sum(1 for r in rows if r["official_success"]),
        "official_success_rate": round(sum(1 for r in rows if r["official_success"]) / max(1, len(rows)), 4),
        "results": rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
