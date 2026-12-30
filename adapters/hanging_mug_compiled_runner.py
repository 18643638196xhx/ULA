"""Live RoboTwin runner for compiled hanging_mug rules (zero CAD, zero object truth).

Functional-feature hybrid architecture:
- Perception:
  - Mug: top-rim 2D circle fit -> cup center & radius -> outer handle points -> handle loop frame F_handle
    (origin at handle loop center, +X radial outward through handle, +Y handle hole axis, +Z cup up).
  - Rack: upper branch pointcloud -> hook tip p_hook_tip & hook rod axis u_hook -> hook frame F_hook
    (origin at hook tip, +Y along hook rod outward u_hook, +Z upward perp to rod, +X = Y x Z).
- Phase 1 (Left arm): CuRobo approach -> WorldLA grasp -> CuRobo place at middle_slot -> return to origin.
- Phase 2 (Right arm): CuRobo approach -> WorldLA grasp -> CuRobo prehang ->
  RGB-D aperture alignment and incremental insertion.
- Phase 3 (Verification): Confirm the released aperture stays on the rod.
"""
from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.handover.initial_depth import split_depth_masks
from adapters.handover.take_rollout import measured_gripper_opening
from adapters.handover_compiled_runner import (
    DEFAULT_WORLDLA_ASSET_CKPT,
    DEFAULT_WORLDLA_MODEL_DIR,
    RoboTwinRobotBackend,
)
from adapters.hanging_mug_servo import (
    alignment,
    capture_view,
    fit_peg,
    measure_aperture,
    servo_step,
)
from adapters.pillbottle_compiled_runner import (
    _closure_attachment_for_arm,
    _load_pillbottle_script,
    _rollout_worldla_grasp,
)
from adapters.primitive_executors import RuntimeContext, _move_arm_to_recorded_ee_goal
from adapters.rule_compiler import CompiledRulePlan, CompiledStage
from adapters.rule_runtime import CompiledRuleRunner
from adapters.runtime_frame_calibration import FrameCalibration, pose_wxyz_to_matrix
from adapters.worldla import WorldLA
from traditional_place_empty_cup.geometry import depth_to_metres

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_HANGING_MUG_INSTRUCTION = "Pick up the mug and hang it on the rack."
DEFAULT_TEMPLATE_PATH = ULA_ROOT / "derived/pointcloud_templates/hanging_mug/template.npz"
FRONT_TRANSIT_QUAT_WXYZ = [0.7071, 0.0, 0.0, 0.7071]
HANG_CAMERAS = ("head_camera", "observer_camera")


def _rot_z(yaw: float) -> np.ndarray:
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _subsample(pts: np.ndarray, n: int = 300) -> np.ndarray:
    if len(pts) <= n:
        return pts
    return pts[np.linspace(0, len(pts) - 1, n).astype(int)]


def _chamfer_distance(a: np.ndarray, b: np.ndarray) -> float:
    diff = a[:, None, :] - b[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    return 0.5 * (float(np.mean(np.sqrt(np.min(d2, axis=1)))) + float(np.mean(np.sqrt(np.min(d2, axis=0)))))


def _load_templates(template_path: Path = DEFAULT_TEMPLATE_PATH) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(template_path, allow_pickle=True)
    mug_pts = _subsample(np.asarray(d["mug_points_world"], dtype=float), 300)
    rack_pts = _subsample(np.asarray(d["rack_points_world"], dtype=float), 300)
    return mug_pts - np.median(mug_pts, axis=0), rack_pts - np.median(rack_pts, axis=0)


def _detect_mug_and_handle_frames(pts: np.ndarray, table_z: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Zero-CAD mug cup-center frame T_world_mug & handle-loop frame T_world_handle.

    Uses an angular radial profile around the fitted rim center so tapered/barrel-shaped
    mugs (wider belly than top rim) never confuse the cup belly with the handle.
    """
    z_top = float(np.percentile(pts[:, 2], 99))
    h = z_top - table_z
    rim = pts[pts[:, 2] >= (z_top - max(0.008, 0.12 * h))]
    xy = rim[:, :2] if len(rim) >= 12 else pts[:, :2]
    A = np.column_stack([xy[:, 0], xy[:, 1], np.ones(len(xy))])
    b = xy[:, 0] ** 2 + xy[:, 1] ** 2
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = float(0.5 * sol[0]), float(0.5 * sol[1])
    r_rim = float(np.sqrt(max(1e-6, float(sol[2]) + cx * cx + cy * cy)))
    d_rim = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
    inliers = np.abs(d_rim - r_rim) < 0.008
    if int(np.sum(inliers)) >= 15:
        xy2 = xy[inliers]
        A2 = np.column_stack([xy2[:, 0], xy2[:, 1], np.ones(len(xy2))])
        b2 = xy2[:, 0] ** 2 + xy2[:, 1] ** 2
        sol2, _, _, _ = np.linalg.lstsq(A2, b2, rcond=None)
        cx, cy = float(0.5 * sol2[0]), float(0.5 * sol2[1])
        r_rim = float(np.sqrt(max(1e-6, float(sol2[2]) + cx * cx + cy * cy)))
    # Clamp implausible rim radii (e.g. partial arc noise)
    if not (0.025 <= r_rim <= 0.068):
        cx, cy = float(np.median(xy[:, 0])), float(np.median(xy[:, 1]))
        r_rim = float(np.clip(np.median(np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)), 0.032, 0.055))

    mid = pts[(pts[:, 2] >= table_z + 0.18 * h) & (pts[:, 2] <= table_z + 0.88 * h)]
    if len(mid) < 20:
        mid = pts
    dx = mid[:, 0] - cx
    dy = mid[:, 1] - cy
    d_mid = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    # Angular radial profile (36 bins of 10 deg) to separate handle protrusion from cup belly
    n_bins = 36
    bin_idx = np.floor((ang + np.pi) / (2.0 * np.pi) * n_bins).astype(int) % n_bins
    bin_r = np.full(n_bins, np.nan, dtype=float)
    for bi in range(n_bins):
        sel = d_mid[bin_idx == bi]
        if len(sel) >= 3:
            bin_r[bi] = float(np.percentile(sel, 92))
    valid_bins = np.isfinite(bin_r)
    r_body = float(np.percentile(bin_r[valid_bins], 55)) if int(np.sum(valid_bins)) >= 4 else r_rim
    r_body = max(r_body, r_rim)

    # Circular 3-bin smoothed radial profile to find the handle peak angle robustly
    smooth_r = np.full(n_bins, -1.0, dtype=float)
    for bi in range(n_bins):
        nbrs = [bin_r[(bi + d) % n_bins] for d in (-1, 0, 1)]
        nbrs = [v for v in nbrs if np.isfinite(v)]
        if nbrs and np.isfinite(bin_r[bi]):
            smooth_r[bi] = float(np.mean(nbrs))
    peak_bin = int(np.argmax(smooth_r))
    peak_ang = -np.pi + (peak_bin + 0.5) * (2.0 * np.pi / n_bins)

    ang_diff = np.abs(np.arctan2(np.sin(ang - peak_ang), np.cos(ang - peak_ang)))
    h_pts = mid[(ang_diff <= np.deg2rad(28.0)) & (d_mid > (r_body + 0.005))]
    if len(h_pts) < 5:
        h_pts = mid[(ang_diff <= np.deg2rad(32.0)) & (d_mid >= np.percentile(d_mid[ang_diff <= np.deg2rad(32.0)], 75))]
    if len(h_pts) < 5:
        h_pts = mid[d_mid >= np.percentile(d_mid, 92)]

    p_outer = np.median(h_pts, axis=0)
    v2 = p_outer[:2] - np.array([cx, cy])
    r_outer = float(np.linalg.norm(v2))
    v_unit = v2 / max(r_outer, 1e-6)
    handle_yaw = float(np.arctan2(v_unit[1], v_unit[0]))

    # Handle loop center: radially halfway between cup wall (r_body) and handle outer edge (r_outer),
    # vertically at 70th percentile of handle points (matches upper arch of handle loop).
    r_loop = 0.5 * (r_body + r_outer)
    z_handle = float(np.percentile(h_pts[:, 2], 70))
    p_handle = np.array([cx + r_loop * v_unit[0], cy + r_loop * v_unit[1], z_handle], dtype=float)

    R_handle = _rot_z(handle_yaw)
    T_mug = np.eye(4, dtype=float)
    T_mug[:3, :3] = R_handle
    T_mug[:3, 3] = [cx, cy, float(table_z + 0.5 * h)]

    T_handle = np.eye(4, dtype=float)
    T_handle[:3, :3] = R_handle
    T_handle[:3, 3] = p_handle

    info = {
        "r_rim_mm": round(r_rim * 1000.0, 1),
        "r_body_mm": round(r_body * 1000.0, 1),
        "r_loop_mm": round(r_loop * 1000.0, 1),
        "handle_yaw_deg": round(float(np.degrees(handle_yaw)), 1),
        "handle_pts": int(len(h_pts)),
        "z_top": round(z_top, 4),
        "p_handle": [round(float(v), 4) for v in p_handle],
    }
    return T_mug, T_handle, info


def _detect_rack_hook_frame(rack_pts: np.ndarray, table_z: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Zero-CAD hook tip & rod-axis frame F_hook directly from upper rack pointcloud.

    F_hook axes:
      +Y_hook = u_hook (along hook rod pointing outward/upward toward tip)
      +Z_hook = world +Z projected perpendicular to u_hook (upward normal to peg)
      +X_hook = Y_hook x Z_hook (sideways)
    """
    z_top = float(np.percentile(rack_pts[:, 2], 99))
    h = z_top - table_z
    low = rack_pts[rack_pts[:, 2] <= (table_z + 0.35 * h)]
    base_xy = np.median(low[:, :2], axis=0) if len(low) >= 10 else np.median(rack_pts[:, :2], axis=0)

    upper = rack_pts[rack_pts[:, 2] >= (table_z + 0.65 * h)]
    if len(upper) < 15:
        upper = rack_pts
    d_pole = np.hypot(upper[:, 0] - base_xy[0], upper[:, 1] - base_xy[1])
    score = (upper[:, 2] - table_z) + 0.8 * d_pole
    tip_pts = upper[score >= np.percentile(score, 90)]
    p_tip = np.median(tip_pts, axis=0)

    p_pole_join = np.array([float(base_xy[0]), float(base_xy[1]), float(table_z + 0.55 * h)], dtype=float)
    u_hook = p_tip - p_pole_join
    u_hook = u_hook / max(float(np.linalg.norm(u_hook)), 1e-6)

    # Orthonormal frame F_hook: Y = u_hook, Z = perp(world +Z, u_hook), X = Y x Z
    w_z = np.array([0.0, 0.0, 1.0], dtype=float)
    z_hook = w_z - float(np.dot(w_z, u_hook)) * u_hook
    z_hook = z_hook / max(float(np.linalg.norm(z_hook)), 1e-6)
    x_hook = np.cross(u_hook, z_hook)
    x_hook = x_hook / max(float(np.linalg.norm(x_hook)), 1e-6)

    T_hook = np.eye(4, dtype=float)
    T_hook[:3, 0] = x_hook
    T_hook[:3, 1] = u_hook
    T_hook[:3, 2] = z_hook
    T_hook[:3, 3] = p_tip

    T_rack = np.eye(4, dtype=float)
    T_rack[:3, 3] = [float(base_xy[0]), float(base_xy[1]), float(table_z)]

    info = {
        "rack_base_xy": [round(float(base_xy[0]), 4), round(float(base_xy[1]), 4)],
        "rack_height_m": round(float(h), 4),
        "p_hook_tip": [round(float(v), 4) for v in p_tip],
        "u_hook": [round(float(v), 4) for v in u_hook],
    }
    return T_rack, T_hook, info


def _mug_fp0_from_handle(T_handle: np.ndarray) -> np.ndarray:
    """Build handle functional frame F_mug_fp0 from RGB-D T_handle.

    Axes: +X radial outward through handle, +Y cup up (+Z_world), +Z = X x Y (handle hole axis).
    """
    x_fp = np.asarray(T_handle[:3, 0], dtype=float)
    x_fp = x_fp / max(float(np.linalg.norm(x_fp)), 1e-6)
    y_fp = np.array([0.0, 0.0, 1.0], dtype=float)
    z_fp = np.cross(x_fp, y_fp)
    z_fp = z_fp / max(float(np.linalg.norm(z_fp)), 1e-6)
    T = np.eye(4, dtype=float)
    T[:3, 0] = x_fp
    T[:3, 1] = y_fp
    T[:3, 2] = z_fp
    T[:3, 3] = T_handle[:3, 3]
    return T


def _rack_fp0_from_hook(T_hook: np.ndarray) -> np.ndarray:
    """Build rack hook functional frame F_rack_fp0 from RGB-D T_hook.

    Axes: +Z inward/downward along hook rod (-u_hook),
          +Y horizontal perpendicular to rod (world_z x u_hook),
          +X = Y x Z (upward/inward perpendicular to rod).
    """
    u_hook = np.asarray(T_hook[:3, 1], dtype=float)
    u_hook = u_hook / max(float(np.linalg.norm(u_hook)), 1e-6)
    z_rfp = -u_hook
    y_rfp = np.cross(np.array([0.0, 0.0, 1.0], dtype=float), u_hook)
    y_rfp = y_rfp / max(float(np.linalg.norm(y_rfp)), 1e-6)
    x_rfp = np.cross(y_rfp, z_rfp)
    x_rfp = x_rfp / max(float(np.linalg.norm(x_rfp)), 1e-6)
    T = np.eye(4, dtype=float)
    T[:3, 0] = x_rfp
    T[:3, 1] = y_rfp
    T[:3, 2] = z_rfp
    T[:3, 3] = T_hook[:3, 3]
    return T


def _estimate_mug_and_rack(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    *,
    mug_x_range: tuple[float, float] = (-0.32, 0.12),
    mug_y_range: tuple[float, float] = (-0.30, 0.20),
    require_rack: bool = True,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
) -> tuple[dict[str, np.ndarray], float, dict[str, Any]]:
    """Locate mug (cup + handle loop frame) and rack (base + hook tip/axis frame) from RGB-D."""
    world, valid = world_points_image(depth, intrinsic, extrinsic)
    table_z = float(visual_table_height(world, valid))
    ws_mask = (
        valid
        & (world[..., 2] > table_z + 0.005)
        & (world[..., 2] < table_z + 0.35)
        & (world[..., 0] >= -0.42)
        & (world[..., 0] <= 0.42)
        & (world[..., 1] >= -0.32)
        & (world[..., 1] <= 0.30)
    )
    masks = split_depth_masks(ws_mask, world)

    mug_tpl, rack_tpl = _load_templates(template_path)
    mug_cands = []
    rack_cands = []
    for m in masks:
        pts = world[m]
        if len(pts) < 40:
            continue
        z_top = float(np.percentile(pts[:, 2], 98))
        h = z_top - table_z
        top_pts = pts[pts[:, 2] >= (z_top - max(0.015, 0.25 * h))]
        xy = np.median(top_pts[:, :2], axis=0) if len(top_pts) >= 5 else np.median(pts[:, :2], axis=0)
        ext = pts.max(axis=0) - pts.min(axis=0)
        if 0.04 <= xy[0] <= 0.38 and 0.02 <= xy[1] <= 0.28 and h >= 0.14:
            c_sub = _subsample(pts, 300)
            cost = _chamfer_distance(c_sub - np.median(c_sub, axis=0), rack_tpl)
            rack_cands.append((cost, pts, h))
        elif (
            mug_x_range[0] <= xy[0] <= mug_x_range[1]
            and mug_y_range[0] <= xy[1] <= mug_y_range[1]
            and 0.045 <= h <= 0.15
            and ext[0] <= 0.20
            and ext[1] <= 0.20
        ):
            c_sub = _subsample(pts, 300)
            cost = _chamfer_distance(c_sub - np.median(c_sub, axis=0), mug_tpl)
            mug_cands.append((cost, pts, h))

    if not mug_cands:
        raise RuntimeError("Could not locate mug depth component")
    if require_rack and not rack_cands:
        raise RuntimeError("Could not locate rack depth component")

    mug_cands.sort(key=lambda x: x[0])
    mug_cost, mug_pts, mug_h = mug_cands[0]
    T_mug, T_handle, handle_info = _detect_mug_and_handle_frames(mug_pts, table_z)
    T_mid = np.eye(4, dtype=float)
    T_mid[:3, 3] = [0.0, -0.15, float(table_z + 0.5 * mug_h)]

    poses: dict[str, np.ndarray] = {
        "mug": T_mug,
        "mug_handle": T_handle,
        "mug_fp0": _mug_fp0_from_handle(T_handle),
        "middle_slot": T_mid,
        "_mug_info": handle_info,
    }
    audit: dict[str, Any] = {
        "table_z": round(table_z, 4),
        "mug_center": [round(float(v), 4) for v in T_mug[:3, 3]],
        "mug_height_m": round(float(mug_h), 4),
        "mug_points": int(len(mug_pts)),
        "mug_template_cost": round(float(mug_cost), 4),
        "mug_handle": handle_info,
    }

    if rack_cands:
        rack_cands.sort(key=lambda x: x[0])
        rack_cost, rack_pts, rack_h = rack_cands[0]
        T_rack, T_hook, hook_info = _detect_rack_hook_frame(rack_pts, table_z)
        poses["rack"] = T_rack
        poses["rack_hook"] = T_hook
        poses["rack_fp0"] = _rack_fp0_from_hook(T_hook)
        poses["_rack_points"] = rack_pts
        audit.update({
            "rack_template_cost": round(float(rack_cost), 4),
            "rack_points": int(len(rack_pts)),
            "rack_init_elevated_pts": int(np.sum(rack_pts[:, 2] > (table_z + 0.07))),
            "rack_hook": hook_info,
        })

    return poses, table_z, audit


def _rim_grasp_ee_matrix(
    T_mug: np.ndarray,
    r_rim_m: float,
    z_top: float,
    arm: str,
    *,
    tip_offset_m: float = 0.142,
    pinch_depth_m: float = 0.025,
    extra_z_m: float = 0.0,
) -> np.ndarray:
    """Compute top-down rim-wall pinch EE pose opposite the mug handle."""
    cx, cy = float(T_mug[0, 3]), float(T_mug[1, 3])
    v_unit = np.asarray(T_mug[:2, 0], dtype=float)
    v_unit = v_unit / max(float(np.linalg.norm(v_unit)), 1e-6)
    p_rim = np.array([
        cx - r_rim_m * v_unit[0],
        cy - r_rim_m * v_unit[1],
        z_top - pinch_depth_m + tip_offset_m + extra_z_m,
    ], dtype=float)
    ee_x = np.array([0.0, 0.0, -1.0], dtype=float)
    if arm == "right":
        ee_y = np.array([-v_unit[0], -v_unit[1], 0.0], dtype=float)
    else:
        ee_y = np.array([-v_unit[0], -v_unit[1], 0.0], dtype=float)
        if np.cross(ee_x, ee_y)[1] < 0.0:
            ee_y = -ee_y
    ee_z = np.cross(ee_x, ee_y)
    ee_z = ee_z / max(float(np.linalg.norm(ee_z)), 1e-6)
    T_ee = np.eye(4, dtype=float)
    T_ee[:3, 0] = ee_x
    T_ee[:3, 1] = ee_y
    T_ee[:3, 2] = ee_z
    T_ee[:3, 3] = p_rim
    return T_ee


def _geometric_rim_grasp(
    ctx: RuntimeContext,
    task: Any,
    arm: str,
    T_mug: np.ndarray,
    mug_info: dict[str, Any],
) -> dict[str, Any]:
    """Execute calibrated geometric top-down rim-wall grasp opposite the handle."""
    r_rim_m = float(mug_info["r_rim_mm"]) / 1000.0
    z_top = float(mug_info["z_top"])
    T_pre = _rim_grasp_ee_matrix(T_mug, r_rim_m, z_top, arm, extra_z_m=0.08)
    T_grasp = _rim_grasp_ee_matrix(T_mug, r_rim_m, z_top, arm, extra_z_m=0.0)

    g_ctx = replace(ctx, pos_tol_m=0.010, rot_tol_deg=8.0)
    ctx.robot_backend.set_gripper(arm, 1.0)
    info_pre = _move_arm_to_recorded_ee_goal(g_ctx, arm, T_pre, label=f"{arm}_rim_pregrasp")
    if not info_pre["reached"]:
        return {"success": False, "reason": f"{arm}_rim_pregrasp_failed", "pre": info_pre}

    info_down = _move_arm_to_recorded_ee_goal(g_ctx, arm, T_grasp, label=f"{arm}_rim_grasp")
    if not info_down["reached"]:
        return {"success": False, "reason": f"{arm}_rim_descend_failed", "pre": info_pre, "down": info_down}

    ctx.robot_backend.set_gripper(arm, 0.0)
    for _ in range(10):
        task.scene.step()
    opening = float(measured_gripper_opening(task.robot, arm))
    ok = opening > 0.012
    return {
        "success": ok,
        "reason": "ok" if ok else f"{arm}_rim_grasp_empty_opening_{opening:.4f}",
        "opening": round(opening, 4),
        "pre": info_pre,
        "down": info_down,
    }


def _geometric_left_to_middle(
    ctx: RuntimeContext,
    task: Any,
    T_mug: np.ndarray,
    table_z: float,
    middle_xy: tuple[float, float] = (0.0, -0.15),
) -> dict[str, Any]:
    """Lift mug with left arm, place at middle_slot with canonical handle yaw, release & retreat."""
    arm = "left"
    T_ee_grasp = ctx.current_ee_matrix(arm)
    T_ee_mug = np.linalg.inv(T_ee_grasp) @ T_mug

    # Rotate handle yaw toward +20 deg (pointing right) or +170 deg (pointing left) so the handle
    # is never occluded behind the cup body (+55..+135 deg) from head_camera.
    cur_yaw = float(np.arctan2(T_mug[1, 0], T_mug[0, 0]))
    if np.deg2rad(-95.0) <= cur_yaw <= np.deg2rad(100.0):
        goal_yaw = np.deg2rad(20.0)
    else:
        goal_yaw = np.deg2rad(170.0)
    delta_yaw = float(np.arctan2(np.sin(goal_yaw - cur_yaw), np.cos(goal_yaw - cur_yaw)))
    delta_yaw = float(np.clip(delta_yaw, -np.deg2rad(95.0), np.deg2rad(95.0)))
    target_yaw = cur_yaw + delta_yaw

    T_mug_place = np.eye(4, dtype=float)
    T_mug_place[:3, :3] = _rot_z(target_yaw)
    T_mug_place[:3, 3] = [float(middle_xy[0]), float(middle_xy[1]), float(T_mug[2, 3]) + 0.005]

    T_ee_lift = T_ee_grasp.copy()
    T_ee_lift[2, 3] += 0.09
    T_ee_place = T_mug_place @ np.linalg.inv(T_ee_mug)
    T_ee_preplace = T_ee_place.copy()
    T_ee_preplace[2, 3] += 0.08
    T_ee_retreat = T_ee_place.copy()
    T_ee_retreat[2, 3] += 0.11

    m_ctx = replace(ctx, pos_tol_m=0.015, rot_tol_deg=10.0)
    steps = []
    for lbl, T_goal in [("left_lift", T_ee_lift), ("left_preplace", T_ee_preplace), ("left_place", T_ee_place)]:
        info = _move_arm_to_recorded_ee_goal(m_ctx, arm, T_goal, label=lbl)
        steps.append(info)
        if not info["reached"]:
            return {"success": False, "reason": f"{lbl}_not_reached", "steps": steps}

    ctx.robot_backend.set_gripper(arm, 1.0)
    for _ in range(10):
        task.scene.step()
    info_ret = _move_arm_to_recorded_ee_goal(m_ctx, arm, T_ee_retreat, label="left_retreat")
    steps.append(info_ret)
    return {"success": True, "reason": "ok", "target_yaw_deg": round(float(np.degrees(target_yaw)), 1), "steps": steps}


def _geometric_hang_on_hook(
    ctx: RuntimeContext,
    task: Any,
    T_mug_fp0: np.ndarray,
    T_rack_fp0: np.ndarray,
) -> dict[str, Any]:
    """Align RGB-D mug handle frame T_mug_fp0 to RGB-D rack hook frame T_rack_fp0 and slide onto hook."""
    arm = "right"
    T_ee_grasp = ctx.current_ee_matrix(arm)
    T_ee_mfp = np.linalg.inv(T_ee_grasp) @ T_mug_fp0

    # Lift & transit to front-facing orientation (mirrors official play_once)
    cur_pose = ctx.robot_backend.get_arm_pose(arm)
    T_lift = pose_wxyz_to_matrix([cur_pose[0], cur_pose[1], max(cur_pose[2] + 0.10, 1.02), *FRONT_TRANSIT_QUAT_WXYZ])

    def _slide_rfp(z_slide_m: float) -> np.ndarray:
        T_s = np.eye(4, dtype=float)
        T_s[2, 3] = z_slide_m  # +Z_rfp = -u_hook (inward along rod), -Z_rfp = +u_hook (outside tip)
        return (T_rack_fp0 @ T_s) @ np.linalg.inv(T_ee_mfp)

    waypoints = [
        ("lift_front", T_lift, 0.015, 12.0),
        ("prehang", _slide_rfp(-0.055), 0.008, 5.0),
        ("hook_entry", _slide_rfp(0.010), 0.006, 4.0),
        ("hook_seat", _slide_rfp(0.055), 0.006, 4.0),
    ]
    steps = []
    for lbl, T_goal, ptol, rtol in waypoints:
        w_ctx = replace(ctx, pos_tol_m=ptol, rot_tol_deg=rtol)
        info = _move_arm_to_recorded_ee_goal(w_ctx, arm, T_goal, label=lbl)
        steps.append(info)
        if not info["reached"]:
            # If handle already passed hook_entry and hook_seat stopped slightly early on contact, release anyway
            if lbl == "hook_seat" and float(info.get("pos_err_m", 1.0)) <= 0.040:
                break
            return {"success": False, "reason": f"hang_{lbl}_not_reached", "steps": steps}

    ctx.robot_backend.set_gripper(arm, 1.0)
    for _ in range(15):
        task.scene.step()

    # Retreat along -EE_X (arm axis) so gripper backs cleanly away from hung mug
    T_ee_rel = ctx.current_ee_matrix(arm)
    T_back = np.eye(4, dtype=float)
    T_back[0, 3] = -0.10
    T_retreat = T_ee_rel @ T_back
    r_ctx = replace(ctx, pos_tol_m=0.020, rot_tol_deg=15.0)
    info_ret = _move_arm_to_recorded_ee_goal(r_ctx, arm, T_retreat, label="hang_retreat")
    steps.append(info_ret)
    return {"success": True, "reason": "ok", "steps": steps}


def _replay_hang(
    ctx: RuntimeContext,
    stage: CompiledStage,
    task: Any,
    table_z: float,
    mug_to_handle: np.ndarray,
    backgrounds: dict[str, np.ndarray],
    rack_points: np.ndarray,
) -> dict[str, Any]:
    """Replay the demonstrated approach and close the loop on the aperture."""
    arm = "right"
    attachment = ctx.attachments[arm]
    if attachment is None:
        return {"success": False, "reason": "missing_mug_attachment"}
    T_mug_ee = np.linalg.inv(attachment)
    reference = stage.relations["prehang"].reference
    rack_frame = ctx.observe_entity(reference, "hang_replay")
    peg = fit_peg(rack_points, rack_frame)
    if peg is None:
        return {"success": False, "reason": "hook_cross_section_unobserved"}
    hook, rod_radius = peg
    ctx = replace(ctx, pos_tol_m=0.008, rot_tol_deg=5.0)
    cur_pose = ctx.robot_backend.get_arm_pose(arm)
    lift = pose_wxyz_to_matrix(
        [cur_pose[0], cur_pose[1], max(cur_pose[2] + 0.12, 1.04), *FRONT_TRANSIT_QUAT_WXYZ]
    )
    T_ref_mug = np.asarray(stage.relations["prehang"].T_reference_controlled)
    poses = [("lift_front", lift), ("prehang", rack_frame @ T_ref_mug @ T_mug_ee)]

    steps = []
    mug_track = []
    for name, target in poses:
        info = _move_arm_to_recorded_ee_goal(ctx, arm, target, label=name)
        steps.append(info)
        ee_now = ctx.robot_backend.get_arm_pose(arm)
        m = _measure_mug_in_ee(task, table_z, ee_now)
        m["step"] = name
        m["ee_xyz"] = [round(float(v), 4) for v in ee_now[:3]]
        mug_track.append(m)
        if not info["reached"]:
            return {"success": False, "reason": f"hang_{name}_not_reached", "steps": steps, "mug_track": mug_track}

    details = {
        "success": False,
        "steps": steps,
        "mug_track": mug_track,
        "aperture_track": [],
        "hook_frame": hook.tolist(),
        "hook_radius_m": rod_radius,
    }
    tracked = attachment @ mug_to_handle
    servo_ctx = replace(ctx, pos_tol_m=0.004, rot_tol_deg=3.0)
    for _ in range(30):
        ee = ctx.current_ee_matrix(arm)
        guess = ee @ tracked
        aperture = _observe_aperture(task, backgrounds, guess[:3, 3], guess[:3, 1])
        if aperture is None:
            return {**details, "reason": "mug_aperture_not_visible"}
        axial, lateral, normal, angle = alignment(aperture, hook)
        radial = float(np.linalg.norm(lateral))
        clearance = aperture.radius - rod_radius - max(0.002, 0.5 * aperture.plane_error)
        details["aperture_track"].append({
            "camera": aperture.camera,
            "center_world": aperture.center.tolist(),
            "normal_world": normal.tolist(),
            "axial_m": axial,
            "lateral_m": radial,
            "alignment_deg": float(np.rad2deg(angle)),
            "clearance_m": clearance,
        })
        if clearance < 0.002:
            return {**details, "reason": "insufficient_measured_aperture_clearance"}
        if axial < -aperture.half_thickness and radial > clearance:
            return {**details, "reason": "lost_alignment_inside_hook"}
        tracked[:3, 3] = np.linalg.solve(ee, np.r_[aperture.center, 1.0])[:3]
        tracked[:3, 1] = ee[:3, :3].T @ normal
        target, phase = servo_step(ee, aperture, hook, min(0.004, clearance))
        if target is None:
            released = ctx.robot_backend.set_gripper(arm, stage.gripper_open_value)
            return {**details, "success": released, "reason": "ok" if released else "hang_release_failed"}
        info = _move_arm_to_recorded_ee_goal(servo_ctx, arm, target, label=phase)
        steps.append(info)
        if not info["reached"]:
            return {**details, "reason": f"hang_{phase}_not_reached"}
    return {**details, "reason": "hang_servo_budget_exhausted"}


def _observe_aperture(task, backgrounds, center, normal):
    estimates = []
    for camera in HANG_CAMERAS:
        view = capture_view(task, camera)
        estimate = measure_aperture(camera, view, backgrounds[camera], center, normal)
        if estimate is not None:
            estimates.append(estimate)
    if not estimates:
        return None
    if len(estimates) == 2 and np.linalg.norm(estimates[0].center - estimates[1].center) > 0.012:
        return None
    return min(estimates, key=lambda result: result.plane_error)



def _measure_mug_in_ee(task: Any, table_z: float, ee_pose, max_dist: float = 0.22) -> dict:
    """在末端附近找杯子点云簇，返回其质心（世界系与末端系）。用于核对抓握后杯子相对夹爪的位姿。"""
    try:
        obs = task.get_obs()
        cam = obs["observation"]["head_camera"]
        depth = np.asarray(cam["depth"], dtype=float)
        if depth.size and float(np.nanmax(depth)) < 20.0:
            depth = depth * 1000.0
        intr = np.asarray(cam["intrinsic_cv"], dtype=float)
        ext = np.asarray(cam["extrinsic_cv"], dtype=float)
        world, valid = world_points_image(depth, intr, ext)
        fg = valid & (world[..., 2] > table_z + 0.008)
        masks = split_depth_masks(fg, world)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}:{exc}"}

    ee = np.asarray([float(ee_pose[0]), float(ee_pose[1]), float(ee_pose[2])])
    cands = []
    for m in masks:
        pts = world[m]
        if len(pts) < 120:
            continue
        ctr = np.median(pts, axis=0)
        d = float(np.linalg.norm(ctr - ee))
        if d < max_dist:
            cands.append((d, len(pts), ctr))
    if not cands:
        return {"ok": False, "reason": "no_blob_near_ee"}
    cands.sort(key=lambda x: x[0])
    d, n, ctr = cands[0]
    T_ee = pose_wxyz_to_matrix(list(ee_pose))
    local = np.linalg.solve(T_ee, np.array([ctr[0], ctr[1], ctr[2], 1.0]))[:3]
    return {
        "ok": True,
        "points": int(n),
        "dist_to_ee_m": round(d, 4),
        "centroid_world": [round(float(v), 4) for v in ctr],
        "centroid_in_ee": [round(float(v), 4) for v in local],
    }


def _verify_mug_hung_rgbd(
    task: Any,
    backgrounds: dict[str, np.ndarray],
    hook: np.ndarray,
    last: dict[str, Any],
    table_z: float,
    mug_height: float,
) -> dict[str, Any]:
    """Reobserve an elevated aperture on the rod twice after release and retreat."""
    center = np.asarray(last["center_world"])
    normal = np.asarray(last["normal_world"])
    samples = []
    for _ in range(2):
        for _ in range(12):
            task.scene.step()
        aperture = _observe_aperture(task, backgrounds, center, normal)
        if aperture is None:
            return {"hung_confirmed": False, "reason": "released_aperture_not_visible", "samples": samples}
        axial, lateral, _, _ = alignment(aperture, hook)
        radial = float(np.linalg.norm(lateral))
        samples.append(aperture.center.tolist())
        if axial >= -aperture.half_thickness or radial > aperture.radius or aperture.center[2] - table_z <= mug_height:
            return {"hung_confirmed": False, "reason": "released_aperture_off_hook", "samples": samples}
    stable = float(np.linalg.norm(np.subtract(*samples))) <= 0.006
    return {"hung_confirmed": stable, "reason": "ok" if stable else "released_aperture_moving", "samples": samples}


def run_hanging_mug_compiled_episodes(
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
    right_plan: CompiledRulePlan | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    worldla_model_dir = Path(worldla_model_dir).resolve()
    worldla_asset_checkpoint = Path(worldla_asset_checkpoint).resolve()
    old_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    mod = _load_pillbottle_script()
    from envs.hanging_mug import hanging_mug  # noqa: PLC0415
    from envs.utils.create_actor import UnStableError  # noqa: PLC0415

    left_stages = [s for s in plan.stages if (s.arm or "left") == "left"]
    right_pick_stages = [s for s in plan.stages if (s.arm or "") == "right" and s.primitive in ("move", "grasp")]
    right_place_stages = [s for s in plan.stages if (s.arm or "") == "right" and s.primitive == "place"]
    if not right_place_stages:
        raise RuntimeError("Compiled hanging_mug plan missing right-arm place stage")
    hang_stage = right_place_stages[0]
    prehang, goal = (hang_stage.relations.get(name) for name in ("prehang", "goal"))
    if (
        prehang is None or goal is None or prehang.reference != goal.reference
        or prehang.controlled != "mug" or goal.controlled != "mug"
    ):
        raise ValueError("Hanging mug rule needs prehang and goal mug poses in the same rack frame")

    phase1_plan = replace(plan, stages=tuple(left_stages)) if left_stages else plan
    phase2_pick_plan = replace(plan, stages=tuple(right_pick_stages)) if right_pick_stages else None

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
        instruction=DEFAULT_HANGING_MUG_INSTRUCTION,
        object_prompt="mug|cup",
        target_prompt="rack|mug rack",
        max_vla_steps=max(800, pickup_steps * 2 + 400),
    )
    cfg = mod.task_config(fake_args)
    cfg["need_plan"] = True
    cfg["render_freq"] = 0
    cfg["save_data"] = False

    policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)
    rows: list[dict[str, Any]] = []
    next_seed = seed
    try:
        for ep_idx in range(episodes):
            t0 = time.perf_counter()
            ep_seed = next_seed
            while True:
                task = hanging_mug()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:  # 按类名判定，跨模块类对象可能不一致
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(f"[hanging_mug] ep={ep_idx} seed={ep_seed} UnStableError ({exc})", flush=True)
                    try:
                        task.close_env()
                    except Exception:
                        pass
                    ep_seed += 1
                    if ep_seed > seed + episodes + 50:
                        raise
            ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            try:
                task.step_lim = max(1200, pickup_steps * 3 + 500)
                if not task.get_instruction():
                    task.set_instruction(fake_args.instruction)

                perception_cache: dict[str, Any] = {}
                perc_audit: dict[str, Any] = {}
                hang_backgrounds: dict[str, np.ndarray] = {}

                def _perceive_now(
                    tag: str = "initial",
                    mug_x_range: tuple[float, float] = (-0.32, 0.12),
                    mug_y_range: tuple[float, float] = (-0.30, 0.20),
                    require_rack: bool = True,
                ):
                    obs = task.get_obs()
                    cam = obs["observation"]["head_camera"]
                    rgb = np.asarray(cam["rgb"])
                    depth = np.asarray(cam["depth"], dtype=float)
                    if depth.size and float(np.nanmax(depth)) < 20.0:
                        depth = depth * 1000.0
                    intr = np.asarray(cam["intrinsic_cv"], dtype=float)
                    ext = np.asarray(cam["extrinsic_cv"], dtype=float)
                    (ep_dir / "perception").mkdir(parents=True, exist_ok=True)
                    if tag == "initial":
                        np.savez_compressed(
                            ep_dir / "perception" / "rgbd.npz",
                            rgb=rgb, depth=depth, intrinsic=intr, world_to_camera=ext,
                        )
                        hang_backgrounds["head_camera"] = depth_to_metres(depth)
                        hang_backgrounds["observer_camera"] = depth_to_metres(
                            capture_view(task, "observer_camera")["depth"]
                        )
                    poses, table_z, audit = _estimate_mug_and_rack(
                        depth, intr, ext,
                        mug_x_range=mug_x_range,
                        mug_y_range=mug_y_range,
                        require_rack=require_rack,
                    )
                    if not require_rack:
                        for key in ("rack", "rack_hook", "rack_fp0", "_rack_points"):
                            poses.pop(key, None)
                    perception_cache.update(poses)
                    perception_cache["_table_z"] = table_z
                    perc_audit[tag] = audit
                    (ep_dir / "perception" / f"hanging_mug_audit_{tag}.json").write_text(json.dumps(audit, indent=2))

                def perception_fn(entity_name: str, reason: str) -> np.ndarray | None:
                    if not perception_cache:
                        _perceive_now("initial")
                    return perception_cache.get(entity_name)

                def vla_fn(stage: CompiledStage, ctx: RuntimeContext) -> dict[str, Any]:
                    if stage.primitive != "grasp":
                        return {"success": False, "reason": f"unsupported_vla_primitive:{stage.primitive}"}
                    arm = stage.arm or "left"
                    policy.load()
                    start_pose = list(ctx.robot_backend.get_arm_pose(arm))
                    res: dict[str, Any] = {}
                    for grasp_try in range(2):
                        with mod.policy_without_truth(policy):
                            res = _rollout_worldla_grasp(
                                task, policy, arm, max_steps=pickup_steps,
                                minimum_blocked_opening=0.015,
                                maximum_blocked_opening=0.93,
                                abort_on_empty_close_steps=12,
                            )
                        res["grasp_attempt"] = grasp_try + 1
                        if res.get("physical_grasp_confirmed"):
                            break
                        if grasp_try == 0:
                            ctx.robot_backend.set_gripper(arm, 1.0)
                            if ctx.robot_backend.move_to_pose(arm, start_pose):
                                ctx.robot_backend.settle_to_pose(arm, start_pose, 0.015, 10.0, max_steps=40)
                            if hasattr(policy, "reset"):
                                policy.reset()
                            task.step_lim = int(task.take_action_cnt) + max(500, pickup_steps + 250)
                    att_mat = None
                    att_info = {}
                    if "mug" in perception_cache and res.get("commands") and res.get("physical_grasp_confirmed"):
                        try:
                            att_mat, att_info = _closure_attachment_for_arm(
                                perception_cache["mug"], res["commands"], arm
                            )
                        except Exception as exc:
                            att_info = {"closure_attachment_error": str(exc)}
                    res["attachment_info"] = att_info
                    if att_mat is not None:
                        res["attachment"] = np.asarray(att_mat, dtype=float).tolist()
                        res["attachment_source"] = "closure_attachment"
                    res["success"] = bool(res.get("physical_grasp_confirmed"))
                    if not res["success"]:
                        stop_r = res.get("stop_reason")
                        res["reason"] = f"mug_{arm}_grasp_not_confirmed:{stop_r}"
                    return res

                all_stages: list[dict[str, Any]] = []
                overall_ok = True
                failed_stage = None
                failure_reason = None

                with mod.ObjectTruthTerminationGuard(task):
                    mod.snapshot(task, ep_dir, "initial")
                    try:
                        _perceive_now("initial", mug_x_range=(-0.32, 0.05), mug_y_range=(-0.18, 0.18), require_rack=True)
                        backend = RoboTwinRobotBackend(task)
                        left_init = backend.get_arm_pose("left")
                        right_init = backend.get_arm_pose("right")
                        table_z = float(perception_cache["_table_z"])

                        ctx_geo = RuntimeContext(
                            robot_backend=backend,
                            calibration=calibration,
                            perception_fn=perception_fn,
                            vla_fn=vla_fn,
                            pos_tol_m=0.015,
                            rot_tol_deg=10.0,
                            preplace_lift_m=0.08,
                            retreat_lift_m=0.10,
                            place_release_clearance_m=0.006,
                            uses_object_truth=False,
                            object_init_z_min={"mug": table_z},
                            support_z_top={"middle_slot": table_z},
                        )

                        # Phase 1: Left arm geometric rim grasp -> place at middle_slot with canonical yaw -> return home
                        l_grasp = _geometric_rim_grasp(
                            ctx_geo, task, "left", perception_cache["mug"], perception_cache["_mug_info"]
                        )
                        all_stages.append({
                            "stage_id": "left_001_rim_grasp",
                            "primitive": "grasp",
                            "controller": "traditional",
                            "executor": "curobo",
                            "success": l_grasp["success"],
                            "reason": l_grasp["reason"],
                            "details": l_grasp,
                        })
                        if not l_grasp["success"]:
                            overall_ok = False
                            failed_stage = "left_001_rim_grasp"
                            failure_reason = l_grasp["reason"]
                        else:
                            l_place = _geometric_left_to_middle(
                                ctx_geo, task, perception_cache["mug"], table_z, middle_xy=(0.0, -0.15)
                            )
                            all_stages.append({
                                "stage_id": "left_002_middle_place",
                                "primitive": "place",
                                "controller": "traditional",
                                "executor": "curobo",
                                "success": l_place["success"],
                                "reason": l_place["reason"],
                                "details": l_place,
                            })
                            if not l_place["success"]:
                                overall_ok = False
                                failed_stage = "left_002_middle_place"
                                failure_reason = l_place["reason"]
                            else:
                                backend.move_to_pose("left", left_init)
                                backend.settle_to_pose("left", left_init, 0.02, 15.0, max_steps=40)

                                # Phase 2: Re-perceive mug at middle_slot -> right arm rim grasp -> geometric hang
                                try:
                                    _perceive_now(
                                        "after_handoff",
                                        mug_x_range=(-0.15, 0.15),
                                        mug_y_range=(-0.28, -0.02),
                                        require_rack=False,
                                    )
                                except RuntimeError as exc:
                                    overall_ok = False
                                    failed_stage = "after_handoff"
                                    failure_reason = str(exc)

                                if overall_ok:
                                    r_grasp = _geometric_rim_grasp(
                                        ctx_geo, task, "right", perception_cache["mug"], perception_cache["_mug_info"]
                                    )
                                    all_stages.append({
                                        "stage_id": "right_004_rim_grasp",
                                        "primitive": "grasp",
                                        "controller": "traditional",
                                        "executor": "curobo",
                                        "success": r_grasp["success"],
                                        "reason": r_grasp["reason"],
                                        "details": r_grasp,
                                    })
                                    if not r_grasp["success"]:
                                        overall_ok = False
                                        failed_stage = "right_004_rim_grasp"
                                        failure_reason = r_grasp["reason"]
                                    else:
                                        hang_res = _geometric_hang_on_hook(
                                            ctx_geo, task, perception_cache["mug_fp0"], perception_cache["rack_fp0"]
                                        )
                                        all_stages.append({
                                            "stage_id": "right_005_hang",
                                            "primitive": "place",
                                            "controller": "traditional",
                                            "executor": "curobo",
                                            "success": hang_res["success"],
                                            "reason": hang_res["reason"],
                                            "details": hang_res,
                                        })
                                        if not hang_res["success"]:
                                            overall_ok = False
                                            failed_stage = "right_005_hang"
                                            failure_reason = hang_res["reason"]
                                        else:
                                            backend.move_to_pose("right", right_init)
                                            backend.settle_to_pose("right", right_init, 0.03, 20.0, max_steps=35)
                    except Exception as exc:
                        overall_ok = False
                        failed_stage = failed_stage or "runtime_exception"
                        failure_reason = f"{type(exc).__name__}: {exc}"

                mod.snapshot(task, ep_dir, "final")
                task_success = bool(task.check_success())
                row = {
                    "episode": ep_idx,
                    "seed": ep_seed,
                    "task_success": task_success,
                    "controller_ok": overall_ok,
                    "failed_stage": failed_stage,
                    "failure_reason": failure_reason,
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    "perception_audit": perc_audit,
                    "stages": all_stages,
                }
                (ep_dir / "result.json").write_text(json.dumps(row, indent=2))
                rows.append(row)
                ok_so_far = sum(1 for r in rows if r["task_success"])
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "live_summary.json").write_text(json.dumps({
                    "task": "hanging_mug",
                    "task_config": task_config_name,
                    "episodes": len(rows),
                    "successes": ok_so_far,
                    "success_rate": ok_so_far / max(len(rows), 1),
                    "results": rows,
                }, indent=2))
                print(
                    f"[hanging_mug] ep={ep_idx} seed={ep_seed} success={task_success} "
                    f"controller_ok={overall_ok} fail={failure_reason} ({row['elapsed_sec']}s)",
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
        os.chdir(old_cwd)

    ok_cnt = sum(1 for r in rows if r["task_success"])
    summary = {
        "task": "hanging_mug",
        "task_config": task_config_name,
        "episodes": len(rows),
        "successes": ok_cnt,
        "success_rate": ok_cnt / max(len(rows), 1),
        "results": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
