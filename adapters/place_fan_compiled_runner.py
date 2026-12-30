"""Live RoboTwin runner for compiled place_fan rules (360-deg RGB-D template, zero CAD, zero truth)."""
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
from scipy.ndimage import label as cc_label
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from adapters.cup_target_focus import visual_table_height, world_points_image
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
from adapters.unified_perception import (
    PERCEPTION_SPEC,
    UnifiedPerceptionWorker,
    UnifiedVisionPerception,
)

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_FAN_INSTRUCTION = "Grab the fan and place it on the colored mat, ensuring it faces the robot."
DEFAULT_FAN_TEMPLATE = ULA_ROOT / "derived/pointcloud_templates/place_fan/template.npz"
DEFAULT_FAN_360_TEMPLATE = ULA_ROOT / "derived/pointcloud_templates/place_fan/template_360_rgbd.npz"


def _mat_to_pose(T: np.ndarray) -> list[float]:
    q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [
        float(T[0, 3]), float(T[1, 3]), float(T[2, 3]),
        float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]),
    ]


def _voxelize(pts: np.ndarray, voxel: float = 0.006) -> np.ndarray:
    if len(pts) == 0:
        return pts
    q = np.floor(pts / voxel).astype(np.int64)
    _, idx = np.unique(q, axis=0, return_index=True)
    return pts[idx]


def _load_fan_360_templates(path: Path = DEFAULT_FAN_360_TEMPLATE) -> list[tuple[int, np.ndarray, cKDTree]]:
    d = np.load(path)
    out = []
    for fid, key in ((4, "fan_id4"), (5, "fan_id5")):
        if key in d:
            pts = np.asarray(d[key], dtype=float)
            out.append((fid, pts, cKDTree(pts)))
    if not out and "fan_merged" in d:
        pts = np.asarray(d["fan_merged"], dtype=float)
        out.append((0, pts, cKDTree(pts)))
    return out


def _estimate_fan_pose_360(
    pts: np.ndarray,
    table_z: float,
    templates: list[tuple[int, np.ndarray, cKDTree]],
) -> dict[str, Any]:
    """Visibility-aware 360-deg voxelized Chamfer + XY ICP against RGB-D demo templates."""
    obs = _voxelize(pts, 0.006)
    cx0, cy0 = float(np.median(obs[:, 0])), float(np.median(obs[:, 1]))
    rel = obs - np.array([cx0, cy0, table_z], dtype=float)
    z_top = float(np.percentile(pts[:, 2], 99))

    def _vis_score(rot_obs: np.ndarray, tpl: np.ndarray, tree_tpl: cKDTree, deg: float) -> tuple[float, np.ndarray]:
        dist, idx = tree_tpl.query(rot_obs, workers=1)
        dsh = np.median(tpl[idx, :2] - rot_obs[:, :2], axis=0)
        rot2 = rot_obs.copy()
        rot2[:, :2] += dsh
        dist2, _ = tree_tpl.query(rot2, workers=1)
        d_fwd = float(np.mean(np.minimum(dist2, 0.020)))

        # Camera looks from -Y toward +Y in world frame -> in canonical frame rotated by -deg,
        # the world -Y direction (toward camera) is [-sin(deg), -cos(deg)].
        # The frontmost 45% of template points along world -Y MUST be visible to head_camera.
        rad_p = np.radians(deg)
        c_p, s_p = float(np.cos(rad_p)), float(np.sin(rad_p))
        tpl_world_y = s_p * tpl[:, 0] + c_p * tpl[:, 1]
        vis_mask = tpl_world_y <= float(np.percentile(tpl_world_y, 45))
        tpl_vis = tpl[vis_mask]
        tree_obs = cKDTree(rot2)
        d_rev_arr, _ = tree_obs.query(tpl_vis, workers=1)
        d_rev = float(np.mean(np.minimum(d_rev_arr, 0.025)))
        return d_fwd + 0.65 * d_rev, dsh

    best = (1e9, 0.0, cx0, cy0, -1)
    for tid, tpl, tree_tpl in templates:
        scores = []
        for deg in range(0, 360, 6):
            rad = np.radians(-deg)
            c, s = float(np.cos(rad)), float(np.sin(rad))
            rot = np.column_stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1], rel[:, 2]])
            cost, sh = _vis_score(rot, tpl, tree_tpl, float(deg))
            scores.append((cost, float(deg), sh))
        scores.sort(key=lambda x: x[0])

        # Refine top 3 plus opposite 180 deg of top 1
        cands = list(scores[:3])
        top_deg = scores[0][1]
        for sc in scores:
            if abs(((sc[1] - top_deg + 180.0) % 360.0) - 180.0) >= 168.0:
                cands.append(sc)
                break

        for _, deg0, sh0 in cands:
            yaw_deg = float(deg0)
            sh = sh0.copy()
            best_c = 1e9
            for step in (2.0, 1.0, 0.5):
                best_local = (1e9, yaw_deg, sh)
                for dd in (-2.0 * step, -step, 0.0, step, 2.0 * step):
                    yd = yaw_deg + dd
                    rad = np.radians(-yd)
                    c, s = float(np.cos(rad)), float(np.sin(rad))
                    rot = np.column_stack([
                        c * rel[:, 0] - s * rel[:, 1] + sh[0],
                        s * rel[:, 0] + c * rel[:, 1] + sh[1],
                        rel[:, 2],
                    ])
                    cost, dsh = _vis_score(rot, tpl, tree_tpl, yd)
                    if cost < best_local[0]:
                        best_local = (cost, yd, sh + dsh)
                best_c, yaw_deg, sh = best_local
            rad_p = np.radians(yaw_deg)
            c, s = float(np.cos(rad_p)), float(np.sin(rad_p))
            dxy_world = np.array([c * sh[0] - s * sh[1], s * sh[0] + c * sh[1]], dtype=float)
            cx, cy = cx0 - float(dxy_world[0]), cy0 - float(dxy_world[1])
            if best_c < best[0]:
                best = (best_c, ((yaw_deg + 180.0) % 360.0) - 180.0, cx, cy, tid)

    cost, yaw_deg, cx, cy, tid = best
    return {
        "fan_cx": cx,
        "fan_cy": cy,
        "fan_yaw_deg": yaw_deg,
        "z_top": z_top,
        "fan_id_est": tid,
        "match_cost_mm": round(cost * 1000.0, 2),
        "fan_points": int(len(pts)),
    }


def _detect_fan_and_pad(
    rgb: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    templates: list[tuple[int, np.ndarray, cKDTree]],
    *,
    worker_fn: Any,
    ep_dir: Path,
) -> tuple[dict[str, Any], np.ndarray, float]:
    """Locate fan (360-deg pose) and colored square pad from RGB-D (with VLM pad fallback)."""
    world, valid = world_points_image(depth, intrinsic, extrinsic)
    table_z = float(visual_table_height(world, valid))

    # 1) Fan depth cluster in spawn workspace
    fan_ws = (
        valid
        & (world[..., 2] > table_z + 0.010)
        & (world[..., 2] < table_z + 0.25)
        & (world[..., 0] >= -0.18)
        & (world[..., 0] <= 0.18)
        & (world[..., 1] >= -0.24)
        & (world[..., 1] <= 0.04)
    )
    masks = split_depth_masks(fan_ws, world)
    fan_cands = []
    for m in masks:
        pts = world[m]
        if len(pts) < 120:
            continue
        h = float(np.percentile(pts[:, 2], 99) - table_z)
        if not (0.10 <= h <= 0.20):
            continue
        cx, cy = float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))
        if -0.15 <= cx <= 0.15 and -0.22 <= cy <= 0.02:
            fan_cands.append((abs(h - 0.153), -len(pts), pts))
    if not fan_cands:
        raise RuntimeError("Could not locate fan depth component")
    fan_cands.sort(key=lambda x: (x[0], x[1]))
    fan_seed_pts = fan_cands[0][2]
    # Re-gather all foreground points within 9.5cm XY of the fan cluster so split_depth_masks
    # never drops the motor housing or stand base.
    fx0, fy0 = float(np.median(fan_seed_pts[:, 0])), float(np.median(fan_seed_pts[:, 1]))
    fan_box = (
        fan_ws
        & (np.hypot(world[..., 0] - fx0, world[..., 1] - fy0) <= 0.095)
    )
    fan_pts = world[fan_box]
    if len(fan_pts) < len(fan_seed_pts):
        fan_pts = fan_seed_pts
    fan_info = _estimate_fan_pose_360(fan_pts, table_z, templates)

    # 2) Flat colored pad on the opposite/outer side of the fan
    side_sign = 1.0 if fan_info["fan_cx"] > 0.0 else -1.0
    x_lo, x_hi = (0.09, 0.31) if side_sign > 0 else (-0.31, -0.09)
    pad_roi = (
        valid
        & (np.abs(world[..., 2] - table_z) <= 0.012)
        & (world[..., 0] >= x_lo)
        & (world[..., 0] <= x_hi)
        & (world[..., 1] >= -0.22)
        & (world[..., 1] <= 0.02)
    )
    table_ref = (
        valid
        & (np.abs(world[..., 2] - table_z) <= 0.008)
        & (world[..., 0] >= -0.35)
        & (world[..., 0] <= 0.35)
        & (world[..., 1] >= -0.25)
        & (world[..., 1] <= 0.15)
        & (~pad_roi)
        & (~fan_ws)
    )
    pad_xyz = None
    if int(np.sum(pad_roi)) >= 50 and int(np.sum(table_ref)) >= 100:
        rgb_f = rgb.astype(float)
        tbl_rgb = np.median(rgb_f[table_ref], axis=0)
        diff = np.linalg.norm(rgb_f - tbl_rgb[None, None, :], axis=-1)
        roi_vals = diff[pad_roi]
        thr = max(16.0, float(np.percentile(roi_vals, 78)))
        cand_mask = pad_roi & (diff >= thr)
        lbl, n_cc = cc_label(cand_mask)
        best_pad = None
        for ci in range(1, n_cc + 1):
            cm = lbl == ci
            pts_c = world[cm]
            if len(pts_c) < 60:
                continue
            wx = float(np.percentile(pts_c[:, 0], 98) - np.percentile(pts_c[:, 0], 2))
            wy = float(np.percentile(pts_c[:, 1], 98) - np.percentile(pts_c[:, 1], 2))
            px = float(np.median(pts_c[:, 0]))
            py = float(np.median(pts_c[:, 1]))
            if 0.045 <= wx <= 0.145 and 0.045 <= wy <= 0.145:
                in_box = (0.12 <= abs(px) <= 0.28) and (-0.18 <= py <= -0.02)
                score = abs(wx - 0.10) + abs(wy - 0.10) + (0.0 if in_box else 0.15)
                if best_pad is None or score < best_pad[0]:
                    best_pad = (score, np.array([px, py, table_z], dtype=float))
        if best_pad is not None:
            pad_xyz = best_pad[1]

    if pad_xyz is None:
        # VLM fallback for low-contrast pads (e.g. Silver/Beige on white table)
        try:
            worker = worker_fn()
            PERCEPTION_SPEC.update({
                "object_prompt": "colored mat|square pad|mat|pad|coaster|square",
                "support_prompt": None,
                "object_cad": None,
                "support_cad": None,
                "object_hints": None,
                "support_hints": None,
                "object_template": f"{DEFAULT_FAN_TEMPLATE}#pad_points_world",
                "support_template": None,
            })
            rgb_m = rgb.copy()
            depth_m = depth.copy()
            rgb_m[~pad_roi] = 0
            depth_m[~pad_roi] = 0
            perc = UnifiedVisionPerception(ULA_ROOT, ep_dir / "perception_pad", worker=worker)
            est = perc.estimate(rgb_m, depth_m, intrinsic, extrinsic)
            c = np.asarray(est.cup_world_center, dtype=float)
            if np.all(np.isfinite(c)) and (0.10 <= abs(c[0]) <= 0.30):
                pad_xyz = np.array([float(c[0]), float(c[1]), table_z], dtype=float)
        except Exception:
            pass

    if pad_xyz is None:
        raise RuntimeError("Could not locate colored pad on table")

    fan_info["pad_xyz"] = [round(float(v), 4) for v in pad_xyz]
    fan_info["table_z"] = round(table_z, 4)
    return fan_info, pad_xyz, table_z


def _topdown_fan_ee_matrix(
    cx: float,
    cy: float,
    z_ee: float,
    yaw_deg: float,
    flip_y: bool = False,
    pitch_y_deg: float = 0.0,
) -> np.ndarray:
    """Top-down pinch across the thin front-back axis of the fan head at fan yaw `yaw_deg`."""
    rad = float(np.radians(yaw_deg))
    u_thin = np.array([float(np.sin(rad)), -float(np.cos(rad)), 0.0], dtype=float)
    if flip_y:
        u_thin = -u_thin
    pr = float(np.radians(pitch_y_deg))
    ee_x = np.array([0.0, float(np.sin(pr)), -float(np.cos(pr))], dtype=float)
    ee_y = u_thin - float(np.dot(u_thin, ee_x)) * ee_x
    ee_y = ee_y / max(float(np.linalg.norm(ee_y)), 1e-6)
    ee_z = np.cross(ee_x, ee_y)
    ee_z = ee_z / max(float(np.linalg.norm(ee_z)), 1e-6)
    T = np.eye(4, dtype=float)
    T[:3, 0] = ee_x
    T[:3, 1] = ee_y
    T[:3, 2] = ee_z
    T[:3, 3] = [cx, cy, z_ee]
    return T


def _move_and_settle(backend: RoboTwinRobotBackend, arm: str, T: np.ndarray, ptol: float = 0.015, rtol: float = 10.0) -> bool:
    pose = _mat_to_pose(T)
    if not bool(backend.move_to_pose(arm, pose)):
        return False
    backend.settle_to_pose(arm, pose, ptol, rtol, max_steps=50)
    return True


def _pick_rotate_place_step(
    backend: RoboTwinRobotBackend,
    task: Any,
    arm: str,
    src_xy: tuple[float, float],
    dst_xy: tuple[float, float],
    z_grasp: float,
    z_place: float,
    start_yaw_deg: float,
    end_yaw_deg: float,
) -> dict[str, Any]:
    """Pick fan top-down at start_yaw_deg, rotate to end_yaw_deg, place at dst_xy, release & lift."""
    best_flip = False
    best_pitch = 0.0
    planned = False
    for pitch_deg in (0.0, 12.0):
        for flip in (False, True):
            T_pre = _topdown_fan_ee_matrix(src_xy[0], src_xy[1], z_grasp + 0.048, start_yaw_deg, flip_y=flip, pitch_y_deg=pitch_deg)
            T_gr = _topdown_fan_ee_matrix(src_xy[0], src_xy[1], z_grasp, start_yaw_deg, flip_y=flip, pitch_y_deg=pitch_deg)
            backend.set_gripper(arm, 1.0)
            if not _move_and_settle(backend, arm, T_pre, 0.018, 12.0):
                continue
            if not _move_and_settle(backend, arm, T_gr, 0.012, 8.0):
                continue
            best_flip = flip
            best_pitch = pitch_deg
            planned = True
            break
        if planned:
            break
    if not planned:
        return {"success": False, "reason": "fan_pregrasp_or_grasp_plan_failed"}

    backend.set_gripper(arm, 0.0)
    for _ in range(10):
        task.scene.step()
    opening = float(measured_gripper_opening(task.robot, arm))
    if opening <= 0.012:
        for dz in (-0.015, 0.008):
            T_gr2 = _topdown_fan_ee_matrix(src_xy[0], src_xy[1], z_grasp + dz, start_yaw_deg, flip_y=best_flip, pitch_y_deg=best_pitch)
            backend.set_gripper(arm, 1.0)
            if _move_and_settle(backend, arm, T_gr2, 0.012, 8.0):
                backend.set_gripper(arm, 0.0)
                for _ in range(10):
                    task.scene.step()
                opening = float(measured_gripper_opening(task.robot, arm))
                if opening > 0.012:
                    z_grasp = z_grasp + dz
                    z_place = z_grasp + 0.006
                    break
    if opening <= 0.012:
        return {"success": False, "reason": f"fan_grasp_empty_opening_{opening:.4f}"}

    T_lift = _topdown_fan_ee_matrix(src_xy[0], src_xy[1], z_grasp + 0.055, start_yaw_deg, flip_y=best_flip, pitch_y_deg=best_pitch)
    _move_and_settle(backend, arm, T_lift, 0.020, 12.0)

    T_pre_p = _topdown_fan_ee_matrix(dst_xy[0], dst_xy[1], z_place + 0.050, end_yaw_deg, flip_y=best_flip, pitch_y_deg=best_pitch)
    if not _move_and_settle(backend, arm, T_pre_p, 0.015, 8.0):
        return {"success": False, "reason": "fan_preplace_plan_failed"}

    T_place = _topdown_fan_ee_matrix(dst_xy[0], dst_xy[1], z_place, end_yaw_deg, flip_y=best_flip, pitch_y_deg=best_pitch)
    if not _move_and_settle(backend, arm, T_place, 0.010, 6.0):
        return {"success": False, "reason": "fan_place_plan_failed"}

    backend.set_gripper(arm, 1.0)
    for _ in range(12):
        task.scene.step()

    T_ret = _topdown_fan_ee_matrix(dst_xy[0], dst_xy[1], z_place + 0.065, end_yaw_deg, flip_y=best_flip, pitch_y_deg=best_pitch)
    _move_and_settle(backend, arm, T_ret, 0.025, 15.0)
    return {"success": True, "reason": "ok", "opening": round(opening, 4), "flip_y": best_flip, "pitch_deg": best_pitch}


def run_place_fan_compiled_episodes(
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
    old_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    mod = _load_pillbottle_script()
    from envs.place_fan import place_fan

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
        instruction=DEFAULT_FAN_INSTRUCTION,
        object_prompt="fan|small fan|electric fan|desk fan",
        target_prompt="colored mat|square pad|mat|pad|coaster",
        max_vla_steps=max(400, pickup_steps + 200),
    )
    cfg = mod.task_config(fake_args)
    cfg["need_plan"] = True
    cfg["render_freq"] = 0
    cfg["save_data"] = False

    templates = _load_fan_360_templates()
    worker_box: dict[str, Any] = {"worker": None}

    def _get_worker():
        if worker_box["worker"] is None:
            worker_box["worker"] = UnifiedPerceptionWorker(ULA_ROOT, output_dir / "vision_worker")
        return worker_box["worker"]

    rows: list[dict[str, Any]] = []
    next_seed = seed
    try:
        for ep_idx in range(episodes):
            t0 = time.perf_counter()
            ep_seed = next_seed
            while True:
                task = place_fan()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(f"[place_fan] ep={ep_idx} seed={ep_seed} UnStableError ({exc}), skipping seed", flush=True)
                    try:
                        task.close_env(clear_cache=True)
                    except Exception:
                        pass
                    ep_seed += 1
                    if ep_seed > seed + episodes + 120:
                        raise
            ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            try:
                task.step_lim = max(500, pickup_steps + 300)
                if not task.get_instruction():
                    task.set_instruction(fake_args.instruction)

                chosen_arm = "left"
                fan_audit: dict[str, Any] = {}
                stages_list: list[dict[str, Any]] = []
                overall_ok = True
                fail_stage = None
                fail_reason = None

                with mod.ObjectTruthTerminationGuard(task):
                    mod.snapshot(task, ep_dir, "initial")
                    try:
                        obs = task.get_obs()
                        cam = obs["observation"]["head_camera"]
                        rgb = np.asarray(cam["rgb"])
                        depth = np.asarray(cam["depth"], dtype=float)
                        if depth.size and float(np.nanmax(depth)) < 20.0:
                            depth = depth * 1000.0
                        intr = np.asarray(cam["intrinsic_cv"], dtype=float)
                        ext = np.asarray(cam["extrinsic_cv"], dtype=float)

                        fan_info, pad_xyz, table_z = _detect_fan_and_pad(
                            rgb, depth, intr, ext, templates, worker_fn=_get_worker, ep_dir=ep_dir
                        )
                        fan_audit.update(fan_info)
                        chosen_arm = "right" if fan_info["fan_cx"] > 0.0 else "left"
                        backend = RoboTwinRobotBackend(task)

                        z_grasp = float(fan_info["z_top"]) - 0.020 + 0.142
                        z_place = z_grasp + 0.006
                        fan_yaw = float(fan_info["fan_yaw_deg"])
                        src_xy = (float(fan_info["fan_cx"]), float(fan_info["fan_cy"]))
                        dst_xy = (float(pad_xyz[0]), float(pad_xyz[1]))

                        # Shortest delta_yaw to reach 0 deg (facing -Y)
                        delta_yaw = ((-fan_yaw + 180.0) % 360.0) - 180.0
                        if abs(delta_yaw) <= 100.0:
                            res = _pick_rotate_place_step(
                                backend, task, chosen_arm, src_xy, dst_xy, z_grasp, z_place, fan_yaw, 0.0
                            )
                            stages_list.append({"stage_id": "fan_pick_and_place", **res})
                            if not res["success"]:
                                overall_ok, fail_stage, fail_reason = False, "fan_pick_and_place", res["reason"]
                        else:
                            # Two-step re-grasp: rotate half in place, re-grasp, then rotate remaining half onto pad
                            mid_yaw = fan_yaw + 0.5 * delta_yaw
                            res1 = _pick_rotate_place_step(
                                backend, task, chosen_arm, src_xy, src_xy, z_grasp, z_place, fan_yaw, mid_yaw
                            )
                            stages_list.append({"stage_id": "fan_half_rotate", **res1})
                            if not res1["success"]:
                                overall_ok, fail_stage, fail_reason = False, "fan_half_rotate", res1["reason"]
                            else:
                                res2 = _pick_rotate_place_step(
                                    backend, task, chosen_arm, src_xy, dst_xy, z_grasp, z_place, mid_yaw, 0.0
                                )
                                stages_list.append({"stage_id": "fan_final_place", **res2})
                                if not res2["success"]:
                                    overall_ok, fail_stage, fail_reason = False, "fan_final_place", res2["reason"]
                    except Exception as exc:
                        overall_ok = False
                        fail_stage = fail_stage or "runtime"
                        fail_reason = f"{type(exc).__name__}:{exc}"
                    mod.snapshot(task, ep_dir, "final")

                task_success = bool(task.check_success())
                fan_p = np.asarray(task.fan.get_pose().p, dtype=float)
                fan_q = np.asarray(task.fan.get_pose().q, dtype=float)
                if fan_q[0] < 0:
                    fan_q = -fan_q
                target_p = np.asarray(task.target_pose[:3], dtype=float)
                target_q = np.array([0.707, 0.707, 0.0, 0.0], dtype=float)
                final_eval = {
                    "fan_xyz": fan_p.tolist(),
                    "fan_qpose": fan_q.tolist(),
                    "target_xyz": target_p.tolist(),
                    "xy_error_m": float(np.linalg.norm(fan_p[:2] - target_p[:2])),
                    "z_error_m": float(abs(fan_p[2] - target_p[2])),
                    "quat_max_err": float(np.max(np.abs(fan_q - target_q))),
                    "left_open": bool(task.robot.is_left_gripper_open()),
                    "right_open": bool(task.robot.is_right_gripper_open()),
                }
                row = {
                    "episode": ep_idx,
                    "seed": ep_seed,
                    "fan_id": int(getattr(task, "fan_id", -1)),
                    "color": str(getattr(task, "color_name", "")),
                    "selected_arm": chosen_arm,
                    "controller_complete": overall_ok,
                    "task_success": task_success,
                    "failure_stage": fail_stage,
                    "failure_reason": fail_reason,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "perception_audit": fan_audit,
                    "final_evaluation": final_eval,
                }
                rows.append(row)
                (ep_dir / "result.json").write_text(
                    json.dumps({"summary": row, "stages": stages_list}, indent=2, default=str),
                    encoding="utf-8",
                )
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "live_summary.json").write_text(
                    json.dumps({
                        "task": plan.task,
                        "task_config": task_config_name,
                        "episodes": len(rows),
                        "controller_complete_count": sum(1 for r in rows if r["controller_complete"]),
                        "official_success_count": sum(1 for r in rows if r["task_success"]),
                        "success_rate": sum(1 for r in rows if r["task_success"]) / max(len(rows), 1),
                        "rows": rows,
                    }, indent=2),
                    encoding="utf-8",
                )
                print(
                    f"[place_fan] ep={ep_idx} seed={ep_seed} id={row['fan_id']} arm={chosen_arm} "
                    f"ok={task_success} xy={final_eval['xy_error_m']*1000:.1f}mm "
                    f"qerr={final_eval['quat_max_err']:.3f} yaw_est={fan_audit.get('fan_yaw_deg', 0):.1f} "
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
        if worker_box["worker"] is not None:
            worker_box["worker"].close()
        os.chdir(old_cwd)

    summary = {
        "task": plan.task,
        "task_config": task_config_name,
        "episodes": len(rows),
        "controller_complete_count": sum(1 for r in rows if r["controller_complete"]),
        "official_success_count": sum(1 for r in rows if r["task_success"]),
        "success_rate": sum(1 for r in rows if r["task_success"]) / max(len(rows), 1),
        "rows": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
