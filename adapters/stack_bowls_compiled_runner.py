"""Live RoboTwin runner for compiled stack_bowls_two / stack_bowls_three rules (RGB-D hollow-ring detection + rim pinch, zero CAD, zero truth)."""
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
from adapters.handover.take_rollout import measured_gripper_opening
from adapters.handover_compiled_runner import RoboTwinRobotBackend
from adapters.pillbottle_compiled_runner import (
    DEFAULT_WORLDLA_ASSET_CKPT,
    DEFAULT_WORLDLA_MODEL_DIR,
    _load_pillbottle_script,
)
from adapters.rule_compiler import CompiledRulePlan
from adapters.runtime_frame_calibration import FrameCalibration

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
TIP_OFFSET_M = 0.142
BOWL_RIM_R = 0.062
BOWL_HEIGHT_M = 0.050
STACK_XY = (0.0, -0.10)


def _mat_to_pose(T: np.ndarray) -> list[float]:
    q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [
        float(T[0, 3]), float(T[1, 3]), float(T[2, 3]),
        float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]),
    ]


def _move_and_settle(
    backend: RoboTwinRobotBackend,
    arm: str,
    pose: list[float],
    ptol: float = 0.016,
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


def _project_circle_px_box(
    cx: float, cy: float, z: float, r: float, intrinsic: np.ndarray, extrinsic: np.ndarray, h: int, w: int
) -> list[float]:
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    pts_w = np.stack(
        [cx + r * np.cos(angles), cy + r * np.sin(angles), np.full_like(angles, z)],
        axis=1,
    )
    pts_c = (extrinsic[:3, :3] @ pts_w.T).T + extrinsic[:3, 3]
    zs = np.maximum(pts_c[:, 2], 1e-4)
    us = intrinsic[0, 0] * (pts_c[:, 0] / zs) + intrinsic[0, 2]
    vs = intrinsic[1, 1] * (pts_c[:, 1] / zs) + intrinsic[1, 2]
    return [
        float(np.clip(np.min(us), 0, w - 1)),
        float(np.clip(np.min(vs), 0, h - 1)),
        float(np.clip(np.max(us), 0, w - 1)),
        float(np.clip(np.max(vs), 0, h - 1)),
    ]


def _refine_circle_center(rim_xy: np.ndarray, cx0: float, cy0: float, radius: float = BOWL_RIM_R) -> tuple[float, float]:
    """Refine circle center via 2-stage local grid search minimizing radial error on rim points."""
    cx, cy = float(cx0), float(cy0)
    for half_span, step in ((0.016, 0.004), (0.006, 0.0015)):
        d0 = np.hypot(rim_xy[:, 0] - cx, rim_xy[:, 1] - cy)
        near = rim_xy[np.abs(d0 - radius) <= 0.022]
        if len(near) < 12:
            break
        xs = np.arange(cx - half_span, cx + half_span + 1e-6, step)
        ys = np.arange(cy - half_span, cy + half_span + 1e-6, step)
        gx, gy = np.meshgrid(xs, ys)
        gxy = np.stack([gx.ravel(), gy.ravel()], axis=1)
        dists = np.hypot(gxy[:, None, 0] - near[None, :, 0], gxy[:, None, 1] - near[None, :, 1])
        # Huber-like inlier score for ring at `radius`
        err = np.abs(dists - radius)
        score = np.sum(np.maximum(0.0, 0.010 - err), axis=1)
        best_i = int(np.argmax(score))
        cx, cy = float(gxy[best_i, 0]), float(gxy[best_i, 1])
    return cx, cy


def _detect_bowls_rgbd(
    rgb: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    home_left: list[float],
    home_right: list[float],
    *,
    n_bowls: int,
    gdino_fn: Any,
) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    """Detect upright hollow bowls via 2D Hough rim-ring voting at H~50mm, R~62mm (immune to touching bowls & occlusion)."""
    world, valid = world_points_image(depth, intrinsic, extrinsic)
    table_z = float(visual_table_height(world, valid))

    ws = (
        valid
        & (world[..., 0] >= -0.37)
        & (world[..., 0] <= 0.37)
        & (world[..., 1] >= -0.22)
        & (world[..., 1] <= 0.22)
    )
    # Exclude only the small robot-wrist pixels peeking at the very back-corner of the camera view
    for ep in (np.asarray(home_left[:3], dtype=float), np.asarray(home_right[:3], dtype=float)):
        ws = ws & (np.linalg.norm(world - ep[None, None, :], axis=-1) > 0.07)

    rim_mask = ws & (world[..., 2] >= table_z + 0.036) & (world[..., 2] <= table_z + 0.062)
    rim_pts = world[rim_mask, :2]
    if len(rim_pts) < 40:
        return [], table_z, {"table_z": round(table_z, 4), "n_rim_pts": int(len(rim_pts)), "n_detected": 0}

    # Voxelize rim points at 4mm
    q = np.floor(rim_pts / 0.004).astype(np.int64)
    _, uidx = np.unique(q, axis=0, return_index=True)
    rim_xy = rim_pts[uidx]

    # Also voxelize all high points (>= table_z + 0.036) for hollowness check
    high_mask = ws & (world[..., 2] >= table_z + 0.036) & (world[..., 2] <= table_z + 0.22)
    high_pts = world[high_mask, :2]
    if len(high_pts) > 0:
        qh = np.floor(high_pts / 0.004).astype(np.int64)
        _, uhidx = np.unique(qh, axis=0, return_index=True)
        high_xy = high_pts[uhidx]
    else:
        high_xy = np.zeros((0, 2), dtype=float)

    # 2D Hough voting for circles of radius BOWL_RIM_R
    x_min, x_max = -0.34, 0.34
    y_min, y_max = -0.20, 0.20
    res = 0.004
    nx = int(round((x_max - x_min) / res)) + 1
    ny = int(round((y_max - y_min) / res)) + 1
    acc = np.zeros((ny, nx), dtype=np.float32)

    thetas = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    cos_t = np.cos(thetas) * BOWL_RIM_R
    sin_t = np.sin(thetas) * BOWL_RIM_R
    vx = rim_xy[:, None, 0] + cos_t[None, :]
    vy = rim_xy[:, None, 1] + sin_t[None, :]
    ix = np.rint((vx - x_min) / res).astype(np.int32)
    iy = np.rint((vy - y_min) / res).astype(np.int32)
    inb = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    np.add.at(acc, (iy[inb], ix[inb]), 1.0)

    # 3x3 box smooth accumulator for robustness
    acc_sm = acc.copy()
    acc_sm[1:-1, 1:-1] = (
        acc[:-2, :-2] + acc[:-2, 1:-1] + acc[:-2, 2:]
        + acc[1:-1, :-2] + acc[1:-1, 1:-1] + acc[1:-1, 2:]
        + acc[2:, :-2] + acc[2:, 1:-1] + acc[2:, 2:]
    ) / 9.0

    # Non-maximum suppression (min center spacing 0.11m)
    nms_r = int(round(0.11 / res))
    work = acc_sm.copy()
    raw_peaks: list[tuple[float, float, float]] = []
    for _ in range(20):
        flat_i = int(np.argmax(work))
        val = float(work.ravel()[flat_i])
        if val < 5.0:
            break
        py, px = divmod(flat_i, nx)
        cx0 = x_min + px * res
        cy0 = y_min + py * res
        raw_peaks.append((val, cx0, cy0))
        y0, y1 = max(0, py - nms_r), min(ny, py + nms_r + 1)
        x0, x1 = max(0, px - nms_r), min(nx, px + nms_r + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        work[y0:y1, x0:x1][(yy - py) ** 2 + (xx - px) ** 2 <= nms_r ** 2] = 0.0

    h_img, w_img = rgb.shape[:2]
    cands: list[dict[str, Any]] = []
    for peak_val, cx0, cy0 in raw_peaks:
        cx, cy = _refine_circle_center(rim_xy, cx0, cy0, BOWL_RIM_R)
        # Check deduplication after refinement
        if any(np.hypot(cx - c["cx"], cy - c["cy"]) < 0.105 for c in cands):
            continue
        # Spawn constraints: bowls are at |x| >= 0.07 and y in [-0.18, 0.18]
        if abs(cx) < 0.065 or not (-0.185 <= cy <= 0.185):
            continue
        d_rim = np.hypot(rim_xy[:, 0] - cx, rim_xy[:, 1] - cy)
        in_ring = (d_rim >= 0.052) & (d_rim <= 0.072)
        n_ring = int(np.sum(in_ring))
        if n_ring < 18:
            continue
        ring_pts = rim_xy[in_ring]
        ang = np.arctan2(ring_pts[:, 1] - cy, ring_pts[:, 0] - cx)
        bins = np.floor((ang + np.pi) / (2.0 * np.pi) * 24.0).astype(np.int32) % 24
        ang_cov = float(len(np.unique(bins))) / 24.0
        if ang_cov < 0.25:
            continue
        # Hollowness: a bowl has very few points above table_z + 0.036 inside r < 0.042
        if len(high_xy) > 0:
            d_hi = np.hypot(high_xy[:, 0] - cx, high_xy[:, 1] - cy)
            n_inner = int(np.sum(d_hi < 0.042))
        else:
            n_inner = 0
        hollow_ratio = float(n_inner) / max(1.0, float(n_ring))
        if hollow_ratio > 0.25:
            continue
        px_box = _project_circle_px_box(cx, cy, table_z + BOWL_HEIGHT_M, BOWL_RIM_R, intrinsic, extrinsic, h_img, w_img)
        cands.append({
            "cx": cx,
            "cy": cy,
            "n_ring": n_ring,
            "ang_cov": round(ang_cov, 3),
            "hollow_ratio": round(hollow_ratio, 3),
            "peak_val": round(peak_val, 1),
            "px_box": px_box,
        })

    used_gdino = False
    if len(cands) > n_bowls:
        try:
            gdino = gdino_fn()
            dets = gdino.detect(
                rgb, ["bowl . ceramic bowl . plastic bowl ."], box_threshold=0.14, text_threshold=0.12
            )[0]
            used_gdino = True
            for c in cands:
                best = 0.0
                for d in dets:
                    sc = float(d["score"]) * _box_iou(d["box_xyxy"], c["px_box"])
                    if sc > best:
                        best = sc
                c["gdino_score"] = round(best, 3)
            cands.sort(key=lambda c: (c.get("gdino_score", 0.0), c["ang_cov"] - c["hollow_ratio"], c["n_ring"]), reverse=True)
            cands = cands[:n_bowls]
        except Exception:
            cands.sort(key=lambda c: (c["ang_cov"] - c["hollow_ratio"], c["n_ring"]), reverse=True)
            cands = cands[:n_bowls]

    # Sort front-to-back (smaller y first), matching RoboTwin demo order
    cands.sort(key=lambda c: c["cy"])
    audit = {
        "table_z": round(table_z, 4),
        "n_detected": len(cands),
        "used_gdino": used_gdino,
        "bowls": [
            {
                "xy": [round(c["cx"], 4), round(c["cy"], 4)],
                "n_ring": c["n_ring"],
                "ang_cov": c["ang_cov"],
                "hollow": c["hollow_ratio"],
            }
            for c in cands
        ],
    }
    return cands, table_z, audit


def _reobserve_stack_center(
    task: Any, table_z: float, ref_xy: tuple[float, float], expected_top_z: float
) -> tuple[float, float, float]:
    """Re-observe the top bowl of the stack near ref_xy via RGB-D rim circle fitting."""
    obs = task.get_obs()
    cam = obs["observation"]["head_camera"]
    depth = np.asarray(cam["depth"], dtype=float)
    if depth.size and float(np.nanmax(depth)) < 20.0:
        depth = depth * 1000.0
    intr = np.asarray(cam["intrinsic_cv"], dtype=float)
    ext = np.asarray(cam["extrinsic_cv"], dtype=float)
    world, valid = world_points_image(depth, intr, ext)

    mask = (
        valid
        & (np.hypot(world[..., 0] - ref_xy[0], world[..., 1] - ref_xy[1]) <= 0.11)
        & (world[..., 2] >= expected_top_z - 0.025)
        & (world[..., 2] <= expected_top_z + 0.025)
    )
    pts = world[mask]
    if len(pts) < 40:
        return ref_xy[0], ref_xy[1], expected_top_z
    top_z = float(np.percentile(pts[:, 2], 97))
    rim_pts = pts[pts[:, 2] >= top_z - 0.012, :2]
    if len(rim_pts) < 25:
        return ref_xy[0], ref_xy[1], top_z
    q = np.floor(rim_pts / 0.003).astype(np.int64)
    _, uidx = np.unique(q, axis=0, return_index=True)
    cx, cy = _refine_circle_center(rim_pts[uidx], ref_xy[0], ref_xy[1], BOWL_RIM_R)
    if np.hypot(cx - ref_xy[0], cy - ref_xy[1]) > 0.05:
        return ref_xy[0], ref_xy[1], top_z
    return cx, cy, top_z


def _rim_pinch_ee_matrix(
    px: float, py: float, z_tip: float, theta_rad: float, tilt_deg: float = 0.0, flip_z: bool = False
) -> np.ndarray:
    """Top-down or forward-tilted pinch across bowl rim at (px, py, z_tip).

    EE_Y stays horizontal & radial across the rim wall; EE_X tilts forward toward +Y by tilt_deg
    so far-back bowls (y ~ +0.14m) pull the wrist 6-8cm closer to the robot (-Y) for easy IK.
    """
    ee_y = np.array([float(np.cos(theta_rad)), float(np.sin(theta_rad)), 0.0], dtype=float)
    if flip_z:
        ee_y = -ee_y
    # Tangent vector pointing toward +Y so positive tilt pulls wrist toward -Y (closer to robot)
    t_fwd = np.array([-float(np.sin(theta_rad)), float(np.cos(theta_rad)), 0.0], dtype=float)
    if t_fwd[1] < 0.0:
        t_fwd = -t_fwd
    tr = float(np.radians(tilt_deg))
    ee_x = np.sin(tr) * t_fwd + np.cos(tr) * np.array([0.0, 0.0, -1.0], dtype=float)
    ee_x = ee_x / max(float(np.linalg.norm(ee_x)), 1e-6)
    ee_z = np.cross(ee_x, ee_y)
    ee_z = ee_z / max(float(np.linalg.norm(ee_z)), 1e-6)
    p_tip = np.array([px, py, z_tip], dtype=float)
    p_ee = p_tip - TIP_OFFSET_M * ee_x
    T = np.eye(4, dtype=float)
    T[:3, 0] = ee_x
    T[:3, 1] = ee_y
    T[:3, 2] = ee_z
    T[:3, 3] = p_ee
    return T


def _grasp_and_place_bowl(
    backend: RoboTwinRobotBackend,
    task: Any,
    arm: str,
    bowl_xy: tuple[float, float],
    target_xy: tuple[float, float],
    stack_idx: int,
    stack_top_z: float,
    table_z: float,
    other_bowls: list[tuple[float, float]],
    home_pose: list[float],
) -> tuple[bool, str]:
    """Top-down / forward-tilted rim pinch of one bowl and exact placement onto target_xy."""
    bx, by = bowl_xy
    tx, ty = target_xy
    r_pinch = 0.061

    # Always prefer outer side rim (180 deg left / 0 deg right) first, matching RoboTwin contact_point_id=[0, 2]
    base_degs = [180.0, 210.0, 150.0, 240.0, 120.0] if arm == "left" else [0.0, -30.0, 30.0, -60.0, 60.0]

    def _angle_clearance(deg: float) -> float:
        rad = np.radians(deg)
        px, py = bx + r_pinch * np.cos(rad), by + r_pinch * np.sin(rad)
        if not other_bowls:
            return 1.0
        return min(float(np.hypot(px - ox, py - oy)) for ox, oy in other_bowls)

    ordered_degs = sorted(base_degs, key=lambda d: (_angle_clearance(d) < 0.090, base_degs.index(d)))
    # For far-back bowls (y > 0.08), try forward tilt first so wrist stays well inside IK reach
    tilt_list = (24.0, 36.0, 0.0) if by > 0.08 else (0.0, 24.0, 36.0)

    z_tip_grasp = table_z + 0.026
    z_tip_lift = max(z_tip_grasp + 0.110, stack_top_z + 0.080)

    grasped = False
    used_theta = 0.0
    used_tilt = 0.0
    used_flip = False
    dx_rim = 0.0
    dy_rim = 0.0

    for tilt_deg in tilt_list:
        for deg in ordered_degs:
            rad = float(np.radians(deg))
            dx_rim = float(r_pinch * np.cos(rad))
            dy_rim = float(r_pinch * np.sin(rad))
            px, py = bx + dx_rim, by + dy_rim

            for flip_z in (False, True):
                T_gr = _rim_pinch_ee_matrix(px, py, z_tip_grasp, rad, tilt_deg=tilt_deg, flip_z=flip_z)
                ee_x = T_gr[:3, 0]
                T_pre = T_gr.copy()
                T_pre[:3, 3] = T_gr[:3, 3] - 0.075 * ee_x
                backend.set_gripper(arm, 1.0)
                if not _move_and_settle(backend, arm, _mat_to_pose(T_pre), 0.018, 12.0, max_steps=45):
                    continue
                if not _move_and_settle(backend, arm, _mat_to_pose(T_gr), 0.010, 8.0, max_steps=45):
                    continue
                backend.set_gripper(arm, 0.0)
                for _ in range(16):
                    task.scene.step()
                opening = float(measured_gripper_opening(task.robot, arm))
                if opening >= 0.0022:
                    grasped = True
                    used_theta = rad
                    used_tilt = tilt_deg
                    used_flip = flip_z
                    break
                backend.set_gripper(arm, 1.0)
                _move_and_settle(backend, arm, _mat_to_pose(T_pre), 0.022, 15.0, max_steps=30)
            if grasped:
                break
        if grasped:
            break

    if not grasped:
        _move_and_settle(backend, arm, home_pose, 0.030, 20.0, max_steps=40)
        return False, "rim_grasp_failed"

    # Lift straight up keeping exact grasp orientation (so bowl stays 100% level)
    T_lift = _rim_pinch_ee_matrix(bx + dx_rim, by + dy_rim, z_tip_lift, used_theta, tilt_deg=used_tilt, flip_z=used_flip)
    if not _move_and_settle(backend, arm, _mat_to_pose(T_lift), 0.022, 15.0, max_steps=45):
        T_lift = _rim_pinch_ee_matrix(bx + dx_rim, by + dy_rim, z_tip_grasp + 0.085, used_theta, tilt_deg=used_tilt, flip_z=used_flip)
        _move_and_settle(backend, arm, _mat_to_pose(T_lift), 0.025, 18.0, max_steps=45)

    # Compute exact placement height (fingertip z)
    if stack_idx == 0:
        z_tip_place = z_tip_grasp + 0.008
    else:
        nested_base_z = max(table_z + 0.033 * stack_idx, stack_top_z - BOWL_HEIGHT_M + 0.035)
        z_tip_place = nested_base_z + 0.026 + 0.012
    z_tip_over = max(z_tip_place + 0.080, z_tip_lift)

    px_tgt = tx + dx_rim
    py_tgt = ty + dy_rim

    T_over = _rim_pinch_ee_matrix(px_tgt, py_tgt, z_tip_over, used_theta, tilt_deg=used_tilt, flip_z=used_flip)
    T_pl = _rim_pinch_ee_matrix(px_tgt, py_tgt, z_tip_place, used_theta, tilt_deg=used_tilt, flip_z=used_flip)
    if not _move_and_settle(backend, arm, _mat_to_pose(T_over), 0.018, 12.0, max_steps=50):
        T_over = _rim_pinch_ee_matrix(px_tgt, py_tgt, z_tip_place + 0.055, used_theta, tilt_deg=used_tilt, flip_z=used_flip)
        if not _move_and_settle(backend, arm, _mat_to_pose(T_over), 0.022, 15.0, max_steps=50):
            return False, "place_over_failed"
    if not _move_and_settle(backend, arm, _mat_to_pose(T_pl), 0.010, 8.0, max_steps=45):
        return False, "place_descend_failed"

    # Release and settle
    backend.set_gripper(arm, 1.0)
    for _ in range(18):
        task.scene.step()

    # Retreat STRAIGHT UP (+Z only) so inner finger never hooks the rim when tilt_deg > 0
    T_ret = T_pl.copy()
    T_ret[2, 3] = float(T_pl[2, 3]) + 0.095
    _move_and_settle(backend, arm, _mat_to_pose(T_ret), 0.025, 18.0, max_steps=35)
    _move_and_settle(backend, arm, home_pose, 0.030, 20.0, max_steps=45)
    return True, "ok"


def _eval_stack_bowls(task: Any, n_bowls: int) -> dict[str, Any]:
    try:
        poses = [np.asarray(getattr(task, f"bowl{i + 1}").get_pose().p, dtype=float) for i in range(n_bowls)]
        poses_sorted = sorted(poses, key=lambda p: p[2])
        xy_diffs = [
            round(float(np.max(np.abs(poses_sorted[i][:2] - poses_sorted[i + 1][:2]))), 4)
            for i in range(n_bowls - 1)
        ]
        return {
            "official_success": bool(task.check_success()),
            "bowl_zs": [round(float(p[2]), 4) for p in poses_sorted],
            "xy_diffs": xy_diffs,
            "table_z_bias": round(float(task.table_z_bias), 4),
        }
    except Exception as exc:
        return {"official_success": False, "error": f"{type(exc).__name__}:{exc}"}


def run_stack_bowls_compiled_episodes(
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
    task_name: str = "stack_bowls_three",
) -> dict[str, Any]:
    del plan, calibration, worldla_model_dir, worldla_asset_checkpoint
    n_bowls = 2 if task_name == "stack_bowls_two" else 3
    instruction = f"Stack the {n_bowls} bowls together at the center of the table."
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    old_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    mod = _load_pillbottle_script()
    if task_name == "stack_bowls_two":
        from envs.stack_bowls_two import stack_bowls_two as EnvCls
    else:
        from envs.stack_bowls_three import stack_bowls_three as EnvCls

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
        instruction=instruction,
        object_prompt="bowl",
        target_prompt="bowl",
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
                task = EnvCls()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(
                        f"[{task_name}] ep={ep_idx} seed={ep_seed} UnStableError ({exc}), skipping seed",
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

            try:
                task.step_lim = max(1600, pickup_steps + 1200)
                if not task.get_instruction():
                    task.set_instruction(instruction)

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

                        bowls, table_z, audit = _detect_bowls_rgbd(
                            rgb, depth, intr, ext, home_left, home_right,
                            n_bowls=n_bowls, gdino_fn=_get_gdino,
                        )
                        perc_audit.update(audit)

                        if len(bowls) < n_bowls:
                            overall_ok = False
                            fail_stage = "perception"
                            fail_reason = f"detected_only_{len(bowls)}_bowls"
                        else:
                            stack_x, stack_y = STACK_XY
                            stack_top_z = table_z
                            remaining = [(b["cx"], b["cy"]) for b in bowls]

                            for bi in range(n_bowls):
                                bx, by = remaining[bi]
                                # Re-observe bowl center before grasping in case an earlier pick nudged it
                                if bi > 0:
                                    bx, by, _ = _reobserve_stack_center(
                                        task, table_z, (bx, by), table_z + BOWL_HEIGHT_M
                                    )
                                others = [remaining[j] for j in range(bi + 1, n_bowls)]
                                if bi > 0:
                                    others.append((stack_x, stack_y))
                                arm = "left" if bx < 0.0 else "right"
                                home_pose = home_left if arm == "left" else home_right

                                ok_b, reason_b = _grasp_and_place_bowl(
                                    backend, task, arm,
                                    bowl_xy=(bx, by),
                                    target_xy=(stack_x, stack_y),
                                    stack_idx=bi,
                                    stack_top_z=stack_top_z,
                                    table_z=table_z,
                                    other_bowls=others,
                                    home_pose=home_pose,
                                )
                                if not ok_b:
                                    overall_ok = False
                                    fail_stage = f"bowl_{bi + 1}"
                                    fail_reason = reason_b
                                    break

                                # Re-observe current stack top center for next bowl
                                if bi + 1 < n_bowls:
                                    exp_top = table_z + BOWL_HEIGHT_M + 0.034 * bi
                                    stack_x, stack_y, stack_top_z = _reobserve_stack_center(
                                        task, table_z, (stack_x, stack_y), exp_top
                                    )

                            # Ensure both grippers are open at the end (required by check_success)
                            backend.set_gripper("left", 1.0)
                            backend.set_gripper("right", 1.0)
                            for _ in range(10):
                                task.scene.step()
                    except Exception as exc:
                        overall_ok = False
                        fail_stage = "runtime"
                        fail_reason = f"{type(exc).__name__}:{exc}"
                    mod.snapshot(task, ep_dir, "final")

                ev = _eval_stack_bowls(task, n_bowls)
                elapsed = round(time.perf_counter() - t0, 2)
                row = {
                    "episode": ep_idx,
                    "seed": ep_seed,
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
                    f"[{task_name}] ep={ep_idx} seed={ep_seed} "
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
        "task": task_name,
        "task_config": task_config_name,
        "episodes": len(rows),
        "official_success_count": sum(1 for r in rows if r["official_success"]),
        "official_success_rate": round(sum(1 for r in rows if r["official_success"]) / max(1, len(rows)), 4),
        "results": rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
