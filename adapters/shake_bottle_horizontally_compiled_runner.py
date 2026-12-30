"""Live RoboTwin runner for compiled shake_bottle_horizontally rules (RGB-D geometry + PCA top-down grasp, zero CAD, zero truth)."""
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

from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.gdino_worker import GDinoClient
from adapters.handover.initial_depth import split_depth_masks
from adapters.handover.take_rollout import measured_gripper_opening
from adapters.handover_compiled_runner import RoboTwinRobotBackend
from adapters.pillbottle_compiled_runner import _load_pillbottle_script
from adapters.rule_compiler import CompiledRulePlan
from adapters.runtime_frame_calibration import FrameCalibration

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
INSTRUCTION = "Grab the bottle and shake it horizontally three times."
TIP_OFFSET_M = 0.142


def _mat_to_pose(T: np.ndarray) -> list[float]:
    q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [
        float(T[0, 3]), float(T[1, 3]), float(T[2, 3]),
        float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]),
    ]


def _pose_to_mat(pose: list[float]) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, 3] = [float(pose[0]), float(pose[1]), float(pose[2])]
    T[:3, :3] = Rotation.from_quat([float(pose[4]), float(pose[5]), float(pose[6]), float(pose[3])]).as_matrix()
    return T


def _move_and_settle(
    backend: RoboTwinRobotBackend,
    arm: str,
    pose: list[float],
    ptol: float = 0.018,
    rtol: float = 12.0,
    max_steps: int = 45,
) -> bool:
    if not bool(backend.move_to_pose(arm, pose)):
        return False
    backend.settle_to_pose(arm, pose, ptol, rtol, max_steps=max_steps)
    return True


def _box_iou(a: list[float], b: list[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _cluster_geometry(pts: np.ndarray, mask: np.ndarray, table_z: float) -> dict[str, Any] | None:
    if len(pts) < 120:
        return None
    lo, hi = np.percentile(pts, [2, 98], axis=0)
    hz = float(hi[2] - table_z)
    if hz < 0.022 or hz > 0.120:
        return None
    q = np.floor(pts[:, :2] / 0.003).astype(np.int64)
    _, uidx = np.unique(q, axis=0, return_index=True)
    vxy = pts[uidx, :2]
    if len(vxy) < 20:
        return None
    c0 = np.mean(vxy, axis=0)
    _, evecs = np.linalg.eigh(np.cov((vxy - c0).T))
    maj = evecs[:, 1].copy()
    if maj[1] < 0.0:
        maj = -maj
    mn = np.array([maj[1], -maj[0]], dtype=float)
    p_maj = (vxy - c0) @ maj
    p_min = (vxy - c0) @ mn
    maj_lo, maj_hi = float(np.percentile(p_maj, 2)), float(np.percentile(p_maj, 98))
    min_lo, min_hi = float(np.percentile(p_min, 2)), float(np.percentile(p_min, 98))
    len_maj = maj_hi - maj_lo
    len_min = min_hi - min_lo
    # Center along the widest body region: split into 5 bins along major axis and find weighted body center
    c_mid = c0 + 0.5 * (maj_lo + maj_hi) * maj + 0.5 * (min_lo + min_hi) * mn
    ys, xs = np.nonzero(mask)
    px_box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
    return {
        "cx": float(c_mid[0]),
        "cy": float(c_mid[1]),
        "H": hz,
        "len_maj": len_maj,
        "len_min": len_min,
        "aspect": len_maj / max(len_min, 0.015),
        "maj": maj,
        "n_pts": int(len(pts)),
        "px_box": px_box,
    }


def _detect_horizontal_bottle(
    rgb: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    home_left: list[float],
    home_right: list[float],
    *,
    gdino_fn: Any,
    ref_xy: tuple[float, float] | None = None,
    search_radius: float | None = None,
) -> tuple[dict[str, Any] | None, float, dict[str, Any]]:
    """Zero-CAD RGB-D detection of the horizontal bottle on the table (lazy GDINO disambiguation if clutter exists)."""
    world, valid = world_points_image(depth, intrinsic, extrinsic)
    table_z = float(visual_table_height(world, valid))

    ws = (
        valid
        & (world[..., 2] > table_z + 0.010)
        & (world[..., 2] < table_z + 0.140)
        & (world[..., 0] >= -0.32)
        & (world[..., 0] <= 0.32)
        & (world[..., 1] >= -0.26)
        & (world[..., 1] <= 0.14)
    )
    # Mask out parked robot arm links/wrists that can peek near (-0.23, -0.21) or (+0.23, -0.21)
    for ep in (np.asarray(home_left[:3], dtype=float), np.asarray(home_right[:3], dtype=float)):
        ws = ws & (np.linalg.norm(world - ep[None, None, :], axis=-1) > 0.13)
    ws = ws & ~((np.abs(world[..., 0]) > 0.19) & (world[..., 1] < -0.175))

    if ref_xy is not None and search_radius is not None:
        ws = ws & (np.hypot(world[..., 0] - ref_xy[0], world[..., 1] - ref_xy[1]) <= search_radius)

    masks = split_depth_masks(ws, world, minimum=60, connection_m=0.018)

    strict_cands: list[dict[str, Any]] = []
    loose_cands: list[dict[str, Any]] = []
    for m in masks:
        info = _cluster_geometry(world[m], m, table_z)
        if info is None:
            continue
        loose_cands.append(info)
        if (
            0.120 <= info["len_maj"] <= 0.260
            and 0.028 <= info["len_min"] <= 0.095
            and info["aspect"] >= 1.7
            and 0.030 <= info["H"] <= 0.085
            and info["n_pts"] >= 400
        ):
            strict_cands.append(info)

    cands = strict_cands if strict_cands else loose_cands
    used_gdino = False
    chosen: dict[str, Any] | None = None

    if len(cands) == 1:
        chosen = cands[0]
    elif len(cands) > 1:
        if ref_xy is not None:
            cands.sort(key=lambda c: float(np.hypot(c["cx"] - ref_xy[0], c["cy"] - ref_xy[1])))
            chosen = cands[0]
        else:
            try:
                gdino = gdino_fn()
                dets = gdino.detect(
                    rgb,
                    ["bottle . plastic bottle . water bottle . drink bottle ."],
                    box_threshold=0.14,
                    text_threshold=0.12,
                )[0]
                used_gdino = True
                for c in cands:
                    best = 0.0
                    for d in dets:
                        iou = _box_iou(d["box_xyxy"], c["px_box"])
                        sc = float(d["score"]) * iou
                        if sc > best:
                            best = sc
                    c["gdino_score"] = best
                cands.sort(key=lambda c: (c.get("gdino_score", 0.0), c["aspect"], c["n_pts"]), reverse=True)
                chosen = cands[0]
            except Exception:
                cands.sort(key=lambda c: (c["aspect"], c["n_pts"]), reverse=True)
                chosen = cands[0]

    audit: dict[str, Any] = {
        "table_z": round(table_z, 4),
        "n_strict": len(strict_cands),
        "n_loose": len(loose_cands),
        "used_gdino": used_gdino,
    }
    if chosen is not None:
        audit["chosen"] = {
            "xy": [round(chosen["cx"], 4), round(chosen["cy"], 4)],
            "H_mm": round(chosen["H"] * 1000.0, 1),
            "len_maj_mm": round(chosen["len_maj"] * 1000.0, 1),
            "len_min_mm": round(chosen["len_min"] * 1000.0, 1),
            "aspect": round(chosen["aspect"], 2),
            "n_pts": chosen["n_pts"],
            "gdino_score": round(float(chosen.get("gdino_score", 0.0)), 3),
        }
    return chosen, table_z, audit


def _topdown_ee_matrix(cx: float, cy: float, z_ee: float, major_2d: np.ndarray, flip_y: bool = False) -> np.ndarray:
    """Top-down pinch across the narrow diameter of a lying bottle (EE_X = -Z, EE_Z along bottle axis, EE_Y across)."""
    maj = np.asarray(major_2d, dtype=float)
    maj = maj / max(float(np.linalg.norm(maj)), 1e-6)
    if flip_y:
        maj = -maj
    ee_x = np.array([0.0, 0.0, -1.0], dtype=float)
    ee_z = np.array([maj[0], maj[1], 0.0], dtype=float)
    ee_y = np.cross(ee_z, ee_x)
    ee_y = ee_y / max(float(np.linalg.norm(ee_y)), 1e-6)
    T = np.eye(4, dtype=float)
    T[:3, 0] = ee_x
    T[:3, 1] = ee_y
    T[:3, 2] = ee_z
    T[:3, 3] = [cx, cy, z_ee]
    return T


def _grasp_horizontal_bottle(
    backend: RoboTwinRobotBackend,
    task: Any,
    arm: str,
    bx: float,
    by: float,
    bh: float,
    maj: np.ndarray,
    table_z: float,
) -> tuple[bool, list[float]]:
    """Top-down PCA pinch across the narrow diameter of the horizontal bottle."""
    grip_h = max(0.014, min(0.45 * bh, 0.032))
    z_grasp = table_z + grip_h + TIP_OFFSET_M
    for z_off in (0.0, -0.006):
        z_try = max(table_z + 0.148, z_grasp + z_off)
        for flip in (False, True):
            T_pre = _topdown_ee_matrix(bx, by, z_try + 0.09, maj, flip_y=flip)
            T_gr = _topdown_ee_matrix(bx, by, z_try, maj, flip_y=flip)
            backend.set_gripper(arm, 1.0)
            if not _move_and_settle(backend, arm, _mat_to_pose(T_pre), 0.018, 12.0, max_steps=45):
                continue
            if not _move_and_settle(backend, arm, _mat_to_pose(T_gr), 0.010, 8.0, max_steps=45):
                continue
            backend.set_gripper(arm, 0.0)
            for _ in range(12):
                task.scene.step()
            opening = float(measured_gripper_opening(task.robot, arm))
            if opening > 0.010:
                return True, list(backend.get_arm_pose(arm))
            backend.set_gripper(arm, 1.0)
            _move_and_settle(backend, arm, _mat_to_pose(T_pre), 0.022, 15.0, max_steps=30)
    return False, []


def _lift_and_shake_horizontally(
    backend: RoboTwinRobotBackend,
    task: Any,
    arm: str,
    ee_grasp_pose: list[float],
    table_z: float,
) -> tuple[bool, str]:
    """Lift the horizontally gripped bottle well above 0.8+table_z_bias and shake it 3 times."""
    T_grasp = _pose_to_mat(ee_grasp_pose)
    gx, gy, gz = float(T_grasp[0, 3]), float(T_grasp[1, 3]), float(T_grasp[2, 3])
    sign = 1.0 if arm == "right" else -1.0

    # Candidate lift poses: straight up first, then arm-side comfortable shift & slight wrist tilt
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
    # Final fallback: comfortable horizontal-facing mid-air pose on arm's side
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

    # Verify bottle is still gripped after lift
    if float(measured_gripper_opening(task.robot, arm)) <= 0.008:
        return False, "slipped_during_lift"

    T_base = _pose_to_mat(list(backend.get_arm_pose(arm)))
    # Horizontal shake: 3 cycles of gentle up/down + pitch oscillation keeping bottle horizontal & secure
    R_up = Rotation.from_euler("y", 22.0, degrees=True).as_matrix()
    R_dn = Rotation.from_euler("y", -22.0, degrees=True).as_matrix()

    T_up = T_base.copy()
    T_up[2, 3] = float(T_base[2, 3]) + 0.040
    T_up[:3, :3] = T_base[:3, :3] @ R_up

    T_dn = T_base.copy()
    T_dn[2, 3] = max(table_z + 0.13 + TIP_OFFSET_M, float(T_base[2, 3]) - 0.030)
    T_dn[:3, :3] = T_base[:3, :3] @ R_dn

    for _ in range(3):
        _move_and_settle(backend, arm, _mat_to_pose(T_up), 0.028, 20.0, max_steps=28)
        _move_and_settle(backend, arm, _mat_to_pose(T_dn), 0.028, 20.0, max_steps=28)
    _move_and_settle(backend, arm, _mat_to_pose(T_base), 0.025, 18.0, max_steps=30)

    if float(measured_gripper_opening(task.robot, arm)) <= 0.008:
        return False, "slipped_during_shake"
    return True, "ok"


def _eval_shake_bottle_horizontally(task: Any) -> dict[str, Any]:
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


def run_shake_bottle_horizontally_compiled_episodes(
    plan: CompiledRulePlan,
    calibration: FrameCalibration,
    *,
    output_dir: Path,
    task_config_name: str = "demo_clean",
    episodes: int = 5,
    seed: int = 0,
    pickup_steps: int = 120,
) -> dict[str, Any]:
    del plan, calibration
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    old_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    mod = _load_pillbottle_script()
    from envs.shake_bottle_horizontally import shake_bottle_horizontally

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
        instruction=INSTRUCTION,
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
                task = shake_bottle_horizontally()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(
                        f"[shake_bottle_horizontally] ep={ep_idx} seed={ep_seed} UnStableError ({exc}), skipping seed",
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
                    task.set_instruction(INSTRUCTION)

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
                                # Park arm back before re-observing or trying alternate arm
                                _move_and_settle(
                                    backend,
                                    arm_try,
                                    home_left if arm_try == "left" else home_right,
                                    0.030,
                                    20.0,
                                    max_steps=40,
                                )
                                # Re-observe in case the bottle rolled slightly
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
                                ok_sh, sh_reason = _lift_and_shake_horizontally(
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

                ev = _eval_shake_bottle_horizontally(task)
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
                    f"[shake_bottle_horizontally] ep={ep_idx} seed={ep_seed} arm={used_arm} "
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
        "task": "shake_bottle_horizontally",
        "task_config": task_config_name,
        "episodes": len(rows),
        "official_success_count": sum(1 for r in rows if r["official_success"]),
        "official_success_rate": round(sum(1 for r in rows if r["official_success"]) / max(1, len(rows)), 4),
        "results": rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
