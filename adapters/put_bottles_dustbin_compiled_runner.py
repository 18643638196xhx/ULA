"""Live RoboTwin runner for compiled put_bottles_dustbin rules (RGB-D geometry + side grasp + handover, zero CAD, zero truth)."""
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
from adapters.handover_compiled_runner import (
    DEFAULT_WORLDLA_ASSET_CKPT,
    DEFAULT_WORLDLA_MODEL_DIR,
    RoboTwinRobotBackend,
)
from adapters.pillbottle_compiled_runner import _load_pillbottle_script
from adapters.rule_compiler import CompiledRulePlan
from adapters.runtime_frame_calibration import FrameCalibration

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
INSTRUCTION = "Pick up all three bottles and put them into the dustbin."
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
    # pose quat is wxyz -> scipy xyzw
    T[:3, :3] = Rotation.from_quat([float(pose[4]), float(pose[5]), float(pose[6]), float(pose[3])]).as_matrix()
    return T


def _side_grasp_rot(az_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal side-grasp frame: EE_X points into bottle at angle -az_deg from +Y, EE_Z = +Z."""
    rad = float(np.radians(-az_deg))
    ee_x = np.array([float(np.sin(rad)), float(np.cos(rad)), 0.0], dtype=float)
    ee_z = np.array([0.0, 0.0, 1.0], dtype=float)
    ee_y = np.cross(ee_z, ee_x)
    ee_y = ee_y / max(float(np.linalg.norm(ee_y)), 1e-6)
    return np.column_stack([ee_x, ee_y, ee_z]), ee_x


def _move_and_settle(
    backend: RoboTwinRobotBackend, arm: str, pose: list[float], ptol: float = 0.018, rtol: float = 12.0, max_steps: int = 45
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


def _detect_bottles(
    rgb: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    *,
    gdino_fn: Any,
) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    """Zero-CAD RGB-D detection of the 3 upright bottles on the table (lazy GDINO disambiguation if clutter exists)."""
    world, valid = world_points_image(depth, intrinsic, extrinsic)
    table_z = float(visual_table_height(world, valid))

    # Camera position in world frame (for cylindrical front-surface radius compensation)
    cam_R = extrinsic[:3, :3]
    cam_t = extrinsic[:3, 3]
    cam_pos = -(cam_R.T @ cam_t)

    ws = (
        valid
        & (world[..., 2] > table_z + 0.015)
        & (world[..., 2] < table_z + 0.28)
        & (world[..., 0] >= -0.32)
        & (world[..., 0] <= 0.36)
        & (world[..., 1] >= -0.04)
        & (world[..., 1] <= 0.28)
    )
    masks = split_depth_masks(ws, world, minimum=40, connection_m=0.020)

    cands: list[dict[str, Any]] = []
    for m in masks:
        pts = world[m]
        if len(pts) < 120:
            continue
        lo, hi = np.percentile(pts, [2, 98], axis=0)
        wx, wy = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        hz = float(hi[2] - table_z)
        # Upright bottles: tall slim cylinders (H 155-265mm, width 22-85mm) inside spawn region
        if not (0.155 <= hz <= 0.265 and 0.020 <= wx <= 0.090 and 0.018 <= wy <= 0.080):
            continue
        c_front = np.array([0.5 * (float(lo[0]) + float(hi[0])), 0.5 * (float(lo[1]) + float(hi[1]))], dtype=float)
        # Compensate ~14mm front-hemisphere depth bias along horizontal viewing ray from camera
        ray = c_front - cam_pos[:2]
        ray_norm = float(np.linalg.norm(ray))
        if ray_norm > 1e-4:
            c_xy = c_front + 0.014 * (ray / ray_norm)
        else:
            c_xy = c_front
        if not (-0.28 <= c_xy[0] <= 0.33 and abs(c_xy[0]) >= 0.038 and 0.00 <= c_xy[1] <= 0.26):
            continue
        ys, xs = np.nonzero(m)
        px_box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        cands.append({
            "cx": float(c_xy[0]),
            "cy": float(c_xy[1]),
            "H": hz,
            "wx": wx,
            "wy": wy,
            "n_pts": len(pts),
            "px_box": px_box,
        })

    used_gdino = False
    if len(cands) > 3:
        # Disambiguate tall clutter via GroundingDINO
        try:
            gdino = gdino_fn()
            dets = gdino.detect(
                rgb, ["bottle . plastic bottle . water bottle . drink bottle ."],
                box_threshold=0.14, text_threshold=0.12,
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
            cands.sort(key=lambda c: c["gdino_score"], reverse=True)
            cands = cands[:3]
        except Exception:
            cands.sort(key=lambda c: c["H"] / max(max(c["wx"], c["wy"]), 0.04), reverse=True)
            cands = cands[:3]

    # Sort bottles just like put_bottles_dustbin.py: left side first, then front-to-back (smaller y first)
    cands.sort(key=lambda b: (b["cx"] >= 0.0, b["cy"]))
    audit = {
        "table_z": round(table_z, 4),
        "n_detected": len(cands),
        "used_gdino": used_gdino,
        "bottles": [
            {
                "xy": [round(b["cx"], 4), round(b["cy"], 4)],
                "H_mm": round(b["H"] * 1000.0, 1),
                "arm": "left" if b["cx"] < 0.0 else "right",
            }
            for b in cands
        ],
    }
    return cands, table_z, audit


def _topdown_ee_matrix(cx: float, cy: float, z_ee: float, major_2d: np.ndarray, flip_y: bool = False) -> np.ndarray:
    """Top-down pinch across the narrow diameter of a fallen bottle (EE_Y perp to major_2d)."""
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


def _standby_pose(arm: str, table_z: float) -> list[float]:
    """Comfortable mid-air standby pose inside CuRobo's fast planning region (avoids parked joint limits)."""
    az = -30.0 if arm == "left" else 30.0
    R, _ = _side_grasp_rot(az)
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = [-0.24 if arm == "left" else 0.24, -0.14, table_z + 0.24]
    return _mat_to_pose(T)


def _reobserve_bottle_near(task: Any, ref_xy: tuple[float, float], table_z: float, radius: float = 0.14) -> dict[str, Any] | None:
    """Take a fresh head_camera RGB-D frame and locate the bottle cluster closest to ref_xy (upright or fallen)."""
    obs = task.get_obs()
    cam = obs["observation"]["head_camera"]
    depth = np.asarray(cam["depth"], dtype=float)
    if depth.size and float(np.nanmax(depth)) < 20.0:
        depth = depth * 1000.0
    intr = np.asarray(cam["intrinsic_cv"], dtype=float)
    ext = np.asarray(cam["extrinsic_cv"], dtype=float)
    world, valid = world_points_image(depth, intr, ext)
    cam_pos = -(ext[:3, :3].T @ ext[:3, 3])

    ws = (
        valid
        & (world[..., 2] > table_z + 0.012)
        & (world[..., 2] < table_z + 0.28)
        & (np.hypot(world[..., 0] - ref_xy[0], world[..., 1] - ref_xy[1]) <= radius)
    )
    masks = split_depth_masks(ws, world, minimum=40, connection_m=0.020)
    best = None
    for m in masks:
        pts = world[m]
        if len(pts) < 80:
            continue
        lo, hi = np.percentile(pts, [2, 98], axis=0)
        hz = float(hi[2] - table_z)
        if hz < 0.025:
            continue
        q = np.floor(pts[:, :2] / 0.003).astype(np.int64)
        _, uidx = np.unique(q, axis=0, return_index=True)
        vxy = pts[uidx, :2]
        if len(vxy) < 15:
            continue
        c0 = np.mean(vxy, axis=0)
        _, evecs = np.linalg.eigh(np.cov((vxy - c0).T))
        maj = evecs[:, 1].copy()
        if maj[1] < 0.0:
            maj = -maj
        c_front = np.array([0.5 * (float(lo[0]) + float(hi[0])), 0.5 * (float(lo[1]) + float(hi[1]))], dtype=float)
        if hz >= 0.11:
            ray = c_front - cam_pos[:2]
            rn = float(np.linalg.norm(ray))
            c_xy = c_front + 0.014 * (ray / rn) if rn > 1e-4 else c_front
        else:
            p_maj = (vxy - c0) @ maj
            mn = np.array([maj[1], -maj[0]], dtype=float)
            p_min = (vxy - c0) @ mn
            c_xy = (
                c0
                + 0.5 * (float(np.percentile(p_maj, 2)) + float(np.percentile(p_maj, 98))) * maj
                + 0.5 * (float(np.percentile(p_min, 2)) + float(np.percentile(p_min, 98))) * mn
            )
        dist = float(np.hypot(c_xy[0] - ref_xy[0], c_xy[1] - ref_xy[1]))
        if best is None or dist < best[0]:
            best = (dist, {"cx": float(c_xy[0]), "cy": float(c_xy[1]), "H": hz, "maj": maj})
    return best[1] if best is not None else None


def _grasp_fallen_bottle(
    backend: RoboTwinRobotBackend,
    task: Any,
    arm: str,
    bx: float,
    by: float,
    bh: float,
    maj: np.ndarray,
    table_z: float,
) -> tuple[bool, list[float]]:
    """Top-down PCA pinch across the narrow diameter of a fallen bottle."""
    grip_h = max(0.012, min(0.42 * bh, 0.032))
    z_grasp = table_z + grip_h + TIP_OFFSET_M
    for z_off in (0.0, -0.006):
        z_try = max(table_z + 0.148, z_grasp + z_off)
        for flip in (False, True):
            T_pre = _topdown_ee_matrix(bx, by, z_try + 0.08, maj, flip_y=flip)
            T_gr = _topdown_ee_matrix(bx, by, z_try, maj, flip_y=flip)
            backend.set_gripper(arm, 1.0)
            if not _move_and_settle(backend, arm, _mat_to_pose(T_pre), 0.018, 12.0, max_steps=45):
                continue
            if not _move_and_settle(backend, arm, _mat_to_pose(T_gr), 0.010, 8.0, max_steps=45):
                continue
            backend.set_gripper(arm, 0.0)
            for _ in range(10):
                task.scene.step()
            opening = float(measured_gripper_opening(task.robot, arm))
            if opening > 0.010:
                return True, list(backend.get_arm_pose(arm))
            backend.set_gripper(arm, 1.0)
            _move_and_settle(backend, arm, _mat_to_pose(T_pre), 0.022, 15.0, max_steps=30)
    return False, []


def _grasp_upright_bottle(
    backend: RoboTwinRobotBackend,
    task: Any,
    arm: str,
    bx: float,
    by: float,
    z_grasp: float,
) -> tuple[bool, float, list[float]]:
    """Horizontal side grasp on upright bottle. Returns (ok, used_az_deg, ee_pose_at_grasp)."""
    az_list = (-30.0, -15.0, -45.0, 0.0) if arm == "left" else (30.0, 15.0, 45.0, 0.0)
    p_target = np.array([bx, by, z_grasp], dtype=float)
    for az_deg in az_list:
        R, ee_x = _side_grasp_rot(az_deg)
        T_base = np.eye(4, dtype=float)
        T_base[:3, :3] = R

        for extra_depth in (0.0, 0.014):
            p_pinch = p_target + extra_depth * ee_x
            p_ee_grasp = p_pinch - TIP_OFFSET_M * ee_x
            p_ee_pre = p_ee_grasp - 0.085 * ee_x

            T_pre = T_base.copy()
            T_pre[:3, 3] = p_ee_pre
            T_gr = T_base.copy()
            T_gr[:3, 3] = p_ee_grasp

            backend.set_gripper(arm, 1.0)
            pre_pose = _mat_to_pose(T_pre)
            if not _move_and_settle(backend, arm, pre_pose, 0.018, 12.0, max_steps=45):
                break
            gr_pose = _mat_to_pose(T_gr)
            if not _move_and_settle(backend, arm, gr_pose, 0.014, 10.0, max_steps=45):
                break
            backend.set_gripper(arm, 0.0)
            for _ in range(10):
                task.scene.step()
            opening = float(measured_gripper_opening(task.robot, arm))
            if opening > 0.010:
                return True, az_deg, list(backend.get_arm_pose(arm))
            # Missed: reopen and retreat to pre-grasp before deeper retry
            backend.set_gripper(arm, 1.0)
            _move_and_settle(backend, arm, pre_pose, 0.022, 15.0, max_steps=30)
    return False, 0.0, []


def _drop_left_into_dustbin(backend: RoboTwinRobotBackend, task: Any, home_left: list[float]) -> bool:
    """Move left arm over dustbin opening at x=-0.45, y=0 and release bottle."""
    # Canonical dustbin drop pose (normalized quat from put_bottles_dustbin demo: [0.65, -0.25, 0.25, 0.65])
    q_demo = np.array([0.65, -0.25, 0.25, 0.65], dtype=float)
    q_demo = q_demo / np.linalg.norm(q_demo)
    drop_candidates = [
        [-0.35, -0.10, 0.93, float(q_demo[0]), float(q_demo[1]), float(q_demo[2]), float(q_demo[3])],
        [-0.36, -0.06, 0.94, float(q_demo[0]), float(q_demo[1]), float(q_demo[2]), float(q_demo[3])],
        [-0.34, -0.12, 0.95, float(q_demo[0]), float(q_demo[1]), float(q_demo[2]), float(q_demo[3])],
    ]
    # Also add pure side-facing left drop pose as fallback
    R_left, _ = _side_grasp_rot(90.0)  # EE_X points -X
    T_left = np.eye(4, dtype=float)
    T_left[:3, :3] = R_left
    T_left[:3, 3] = [-0.30, -0.02, 0.94]
    drop_candidates.append(_mat_to_pose(T_left))

    moved = False
    for pose in drop_candidates:
        if _move_and_settle(backend, "left", pose, 0.025, 16.0, max_steps=50):
            moved = True
            break
    if not moved:
        return False

    backend.set_gripper("left", 1.0)
    for _ in range(22):
        task.scene.step()
    _move_and_settle(backend, "left", home_left, 0.030, 20.0, max_steps=45)
    return True


def _find_clear_relay_xy(task: Any, table_z: float) -> list[tuple[float, float]]:
    """Find clutter-free forward relay spots in dual-arm comfortable zone (y in [0.06, 0.14]) from RGB-D."""
    obs = task.get_obs()
    cam = obs["observation"]["head_camera"]
    depth = np.asarray(cam["depth"], dtype=float)
    if depth.size and float(np.nanmax(depth)) < 20.0:
        depth = depth * 1000.0
    intr = np.asarray(cam["intrinsic_cv"], dtype=float)
    ext = np.asarray(cam["extrinsic_cv"], dtype=float)
    world, valid = world_points_image(depth, intr, ext)

    obs_mask = (
        valid
        & (world[..., 2] > table_z + 0.015)
        & (world[..., 2] < table_z + 0.28)
        & (world[..., 0] >= -0.32)
        & (world[..., 0] <= 0.32)
        & (world[..., 1] >= -0.05)
        & (world[..., 1] <= 0.30)
    )
    obs_xy = world[obs_mask, :2]
    if len(obs_xy) > 2000:
        obs_xy = obs_xy[:: max(1, len(obs_xy) // 2000)]

    scored: list[tuple[float, tuple[float, float]]] = []
    for rx in (-0.08, -0.04, 0.0, -0.12, 0.04):
        for ry in (0.08, 0.12, 0.05, 0.15):
            if len(obs_xy) > 0:
                min_d = float(np.min(np.hypot(obs_xy[:, 0] - rx, obs_xy[:, 1] - ry)))
            else:
                min_d = 1.0
            # Prefer clearance >= 9cm, then comfortable center-left spot (-0.06, 0.09)
            clear_bonus = min(min_d, 0.14)
            dist_pref = float(np.hypot(rx + 0.06, ry - 0.09))
            scored.append((clear_bonus - 0.25 * dist_pref, (rx, ry)))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [xy for _, xy in scored[:6]]


def _relay_right_to_left_and_drop(
    backend: RoboTwinRobotBackend,
    task: Any,
    bx: float,
    by: float,
    z_grasp_r: float,
    az_u: float,
    ee_pose_r_at_grasp: list[float],
    table_z: float,
    home_left: list[float],
    home_right: list[float],
) -> tuple[bool, str]:
    """Carry bottle with right arm to a clutter-free forward relay spot, release gently, re-observe via RGB-D, then left arm grasps & drops."""
    T_ee_r0 = _pose_to_mat(ee_pose_r_at_grasp)
    # 1) Lift straight up +0.12m to clear remaining bottles
    T_lift = T_ee_r0.copy()
    T_lift[2, 3] += 0.12
    _move_and_settle(backend, "right", _mat_to_pose(T_lift), 0.025, 15.0, max_steps=45)

    # Record rigid attachment from right EE to bottle grasp point (bx, by, z_grasp_r)
    T_obj_init = np.eye(4, dtype=float)
    T_obj_init[:3, 3] = [bx, by, z_grasp_r]
    T_ee_obj = np.linalg.inv(T_ee_r0) @ T_obj_init

    # 2) Choose a clutter-free forward tabletop relay spot (avoids center clutter & left-arm self-collision)
    relay_cands = _find_clear_relay_xy(task, table_z)
    relay_placed = False
    relay_xy = relay_cands[0] if relay_cands else (-0.06, 0.08)
    z_place_obj = z_grasp_r + 0.001
    az_order = [az_u] + [a for a in (30.0, 15.0, 45.0, 0.0) if abs(a - az_u) > 1e-3]
    for rx, ry in relay_cands:
        for az_r in az_order:
            R_r, ee_x_r = _side_grasp_rot(az_r)
            p_pre_obj = np.array([rx, ry, z_place_obj + 0.08], dtype=float)
            p_pl_obj = np.array([rx, ry, z_place_obj], dtype=float)
            T_pre_r = np.eye(4, dtype=float)
            T_pre_r[:3, :3] = R_r
            T_pre_r[:3, 3] = p_pre_obj - TIP_OFFSET_M * ee_x_r
            T_pl_r = np.eye(4, dtype=float)
            T_pl_r[:3, :3] = R_r
            T_pl_r[:3, 3] = p_pl_obj - TIP_OFFSET_M * ee_x_r
            if not _move_and_settle(backend, "right", _mat_to_pose(T_pre_r), 0.020, 12.0, max_steps=45):
                continue
            if not _move_and_settle(backend, "right", _mat_to_pose(T_pl_r), 0.012, 8.0, max_steps=45):
                continue
            T_ee_now = _pose_to_mat(list(backend.get_arm_pose("right")))
            p_placed = (T_ee_now @ T_ee_obj)[:3, 3]
            relay_xy = (float(p_placed[0]), float(p_placed[1]))
            backend.set_gripper("right", 1.0)
            for _ in range(14):
                task.scene.step()
            # Retreat cleanly backward along -ee_x_r, then back to home_right (out of camera view!)
            T_ret_r = T_ee_now.copy()
            T_ret_r[:3, 3] = T_ee_now[:3, 3] - 0.10 * ee_x_r
            _move_and_settle(backend, "right", _mat_to_pose(T_ret_r), 0.025, 15.0, max_steps=40)
            _move_and_settle(backend, "right", home_right, 0.030, 20.0, max_steps=45)
            relay_placed = True
            break
        if relay_placed:
            break

    if not relay_placed:
        backend.set_gripper("right", 1.0)
        _move_and_settle(backend, "right", home_right, 0.030, 20.0, max_steps=45)
        return False, "right_relay_place_failed"

    # 3) Fresh RGB-D re-observation with both arms parked out of camera view (handles upright AND fallen bottles!)
    reobs = _reobserve_bottle_near(task, relay_xy, table_z, radius=0.22)
    if reobs is not None and reobs["H"] < 0.11:
        ok_l, ee_l = _grasp_fallen_bottle(
            backend, task, "left", reobs["cx"], reobs["cy"], reobs["H"], reobs["maj"], table_z
        )
    else:
        lx = reobs["cx"] if reobs is not None else relay_xy[0]
        ly = reobs["cy"] if reobs is not None else relay_xy[1]
        lh = reobs["H"] if reobs is not None else 0.20
        z_gr_l = table_z + max(0.075, min(0.45 * lh, 0.110))
        ok_l, _, ee_l = _grasp_upright_bottle(backend, task, "left", lx, ly, z_gr_l)

    if not ok_l:
        _move_and_settle(backend, "left", home_left, 0.030, 20.0, max_steps=45)
        return False, "left_relay_grasp_failed"

    T_l = _pose_to_mat(ee_l)
    T_l[2, 3] += 0.13
    _move_and_settle(backend, "left", _mat_to_pose(T_l), 0.025, 15.0, max_steps=40)
    if not _drop_left_into_dustbin(backend, task, home_left):
        return False, "left_drop_after_relay_failed"
    return True, "ok"


def run_put_bottles_dustbin_compiled_episodes(
    plan: CompiledRulePlan,
    calibration: FrameCalibration,
    *,
    output_dir: Path,
    task_config_name: str = "demo_clean",
    episodes: int = 1,
    seed: int = 0,
    pickup_steps: int = 160,
    worldla_model_dir: Path = DEFAULT_WORLDLA_MODEL_DIR,
    worldla_asset_checkpoint: Path = DEFAULT_WORLDLA_ASSET_CKPT,
    task_name: str = "put_bottles_dustbin",
) -> dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    old_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    mod = _load_pillbottle_script()
    from envs.put_bottles_dustbin import put_bottles_dustbin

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
        target_prompt="dustbin",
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
                task = put_bottles_dustbin()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(f"[put_bottles_dustbin] ep={ep_idx} seed={ep_seed} UnStableError ({exc}), skipping seed", flush=True)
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
            bottle_logs: list[dict[str, Any]] = []
            overall_ok = True
            fail_stage = None
            fail_reason = None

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

                        bottles, table_z, audit = _detect_bottles(
                            rgb, depth, intr, ext, gdino_fn=_get_gdino
                        )
                        perc_audit.update(audit)
                        if len(bottles) < 3:
                            overall_ok = False
                            fail_stage = "perception"
                            fail_reason = f"detected_only_{len(bottles)}_bottles"

                        for bi, b in enumerate(bottles):
                            # Re-observe bottle before grasping (both arms are parked at home, out of camera view)
                            if bi > 0:
                                re_b = _reobserve_bottle_near(task, (b["cx"], b["cy"]), table_z, radius=0.14)
                                if re_b is not None:
                                    bx, by, bh, b_maj = re_b["cx"], re_b["cy"], re_b["H"], re_b["maj"]
                                else:
                                    bx, by, bh, b_maj = b["cx"], b["cy"], b["H"], np.array([0.0, 1.0])
                            else:
                                bx, by, bh, b_maj = b["cx"], b["cy"], b["H"], np.array([0.0, 1.0])

                            arm = "left" if bx < 0.0 else "right"
                            if arm == "left":
                                if bh < 0.11:
                                    ok_g, ee_g = _grasp_fallen_bottle(backend, task, "left", bx, by, bh, b_maj, table_z)
                                    az_u = 0.0
                                else:
                                    z_grasp = table_z + max(0.075, min(0.45 * bh, 0.110))
                                    ok_g, az_u, ee_g = _grasp_upright_bottle(backend, task, "left", bx, by, z_grasp)
                                if not ok_g:
                                    bottle_logs.append({"idx": bi, "arm": "left", "ok": False, "reason": "left_grasp_failed"})
                                    overall_ok = False
                                    fail_stage = fail_stage or "bottle_grasp"
                                    fail_reason = fail_reason or f"bottle_{bi}_left_grasp_failed"
                                    _move_and_settle(backend, "left", home_left, 0.030, 20.0, max_steps=45)
                                    continue
                                T_l = _pose_to_mat(ee_g)
                                T_l[2, 3] += 0.13
                                _move_and_settle(backend, "left", _mat_to_pose(T_l), 0.025, 15.0, max_steps=40)
                                ok_d = _drop_left_into_dustbin(backend, task, home_left)
                                bottle_logs.append({"idx": bi, "arm": "left", "ok": ok_d, "az": az_u, "reason": "ok" if ok_d else "left_drop_failed"})
                                if not ok_d:
                                    overall_ok = False
                                    fail_stage = fail_stage or "bottle_drop"
                                    fail_reason = fail_reason or f"bottle_{bi}_left_drop_failed"
                            else:
                                if bh < 0.11:
                                    ok_g, ee_g = _grasp_fallen_bottle(backend, task, "right", bx, by, bh, b_maj, table_z)
                                    z_grasp_r = table_z + max(0.015, min(0.42 * bh, 0.032))
                                    az_u = 30.0
                                else:
                                    z_grasp_r = table_z + max(0.075, min(0.45 * bh, 0.110))
                                    ok_g, az_u, ee_g = _grasp_upright_bottle(backend, task, "right", bx, by, z_grasp_r)
                                if not ok_g:
                                    bottle_logs.append({"idx": bi, "arm": "right", "ok": False, "reason": "right_grasp_failed"})
                                    overall_ok = False
                                    fail_stage = fail_stage or "bottle_grasp"
                                    fail_reason = fail_reason or f"bottle_{bi}_right_grasp_failed"
                                    _move_and_settle(backend, "right", home_right, 0.030, 20.0, max_steps=45)
                                    continue
                                ok_ho, ho_reason = _relay_right_to_left_and_drop(
                                    backend, task, bx, by, z_grasp_r, az_u, ee_g, table_z, home_left, home_right
                                )
                                bottle_logs.append({"idx": bi, "arm": "right", "ok": ok_ho, "az": az_u, "reason": ho_reason})
                                if not ok_ho:
                                    overall_ok = False
                                    fail_stage = fail_stage or "bottle_relay"
                                    fail_reason = fail_reason or f"bottle_{bi}_{ho_reason}"
                    except Exception as exc:
                        overall_ok = False
                        fail_stage = fail_stage or "runtime"
                        fail_reason = f"{type(exc).__name__}:{exc}"
                    mod.snapshot(task, ep_dir, "final")

                task_success = bool(task.check_success())
                stage_rew = float(task.stage_reward())
                in_bin = int(round(stage_rew * 3.0))
                final_eval = {
                    "official_success": task_success,
                    "bottles_in_dustbin": in_bin,
                    "stage_reward": round(stage_rew, 4),
                    "bottle_logs": bottle_logs,
                }
                row = {
                    "episode": ep_idx,
                    "seed": ep_seed,
                    "task_success": task_success,
                    "bottles_in_dustbin": in_bin,
                    "controller_complete": overall_ok,
                    "failure_stage": fail_stage,
                    "failure_reason": fail_reason,
                    "perception_audit": perc_audit,
                    "final_evaluation": final_eval,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                }
                rows.append(row)
                (ep_dir / "result.json").write_text(json.dumps({"summary": row}, indent=2), encoding="utf-8")
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "live_summary.json").write_text(
                    json.dumps({
                        "task": task_name,
                        "task_config": task_config_name,
                        "episodes": len(rows),
                        "controller_complete_count": sum(1 for r in rows if r["controller_complete"]),
                        "task_success": sum(1 for r in rows if r["task_success"]),
                        "success_rate": sum(1 for r in rows if r["task_success"]) / max(len(rows), 1),
                        "rows": rows,
                    }, indent=2),
                    encoding="utf-8",
                )
                print(
                    f"[put_bottles_dustbin] ep={ep_idx} seed={ep_seed} ok={task_success} in_bin={in_bin}/3 "
                    f"det={perc_audit.get('n_detected')} gdino={perc_audit.get('used_gdino')} "
                    f"fail={fail_reason} ({row['elapsed_s']}s)",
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

    completed = sum(1 for r in rows if r["task_success"] is True)
    summary = {
        "task": task_name,
        "task_config": task_config_name,
        "episodes": len(rows),
        "controller_complete_count": sum(1 for r in rows if r["controller_complete"]),
        "task_success": completed,
        "success_rate": completed / len(rows) if rows else 0.0,
        "rows": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
