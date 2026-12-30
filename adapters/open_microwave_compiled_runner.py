"""Live RoboTwin runner for compiled open_microwave rules (zero CAD, zero object truth)."""
from __future__ import annotations

import copy
import gc
import json
import yaml
import os
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.handover.initial_depth import split_depth_masks
from adapters.handover.take_rollout import measured_gripper_opening
from adapters.handover_compiled_runner import (
    DEFAULT_WORLDLA_ASSET_CKPT,
    DEFAULT_WORLDLA_MODEL_DIR,
    RoboTwinRobotBackend,
)
from adapters.pillbottle_compiled_runner import (
    _closure_attachment_for_arm,
    _load_pillbottle_script,
    _rollout_worldla_grasp,
)
from adapters.primitive_executors import RuntimeContext
from adapters.rule_compiler import CompiledRulePlan, CompiledStage
from adapters.rule_runtime import CompiledRuleRunner
from adapters.runtime_frame_calibration import FrameCalibration
from adapters.worldla import WorldLA
from adapters.unified_perception import PERCEPTION_SPEC, UnifiedPerceptionWorker, UnifiedVisionPerception

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_MICROWAVE_INSTRUCTION = "Open the microwave door."
DEFAULT_TEMPLATE_PATH = ULA_ROOT / "derived/pointcloud_templates/open_microwave/template_multi.npz"


def _mat_to_pose(T: np.ndarray) -> list[float]:
    q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [
        float(T[0, 3]), float(T[1, 3]), float(T[2, 3]),
        float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]),
    ]


def _subsample(pts: np.ndarray, n: int = 350) -> np.ndarray:
    if len(pts) <= n:
        return pts
    return pts[np.linspace(0, len(pts) - 1, n).astype(int)]


def _chamfer_distance(a: np.ndarray, b: np.ndarray) -> float:
    diff = a[:, None, :] - b[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    return 0.5 * (float(np.mean(np.sqrt(np.min(d2, axis=1)))) + float(np.mean(np.sqrt(np.min(d2, axis=0)))))


def _estimate_microwave_uvp(
    rgb: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    *,
    ep_dir: Path,
    worker: Any,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
) -> tuple[dict[str, np.ndarray], float, dict[str, Any]]:
    """Locate microwave via standard UVP semantic segmentation + multi-demo pointcloud templates."""
    world, valid = world_points_image(depth, intrinsic, extrinsic)
    table_z = float(visual_table_height(world, valid))
    pts = None
    uvp_used = False
    try:
        prev = PERCEPTION_SPEC.copy()
        try:
            tpl_spec = f"{template_path}#microwave_points_world_id0,{template_path}#microwave_points_world_id1"
            PERCEPTION_SPEC.update(
                object_prompt="microwave|microwave oven|oven",
                support_prompt=None,
                object_template=tpl_spec,
                support_template=None,
                object_cad=None,
                support_cad=None,
                object_hints=None,
                support_hints=None,
            )
            est = UnifiedVisionPerception(ULA_ROOT, ep_dir / "perception" / "uvp", worker=worker).estimate(
                rgb, depth, intrinsic, extrinsic
            )
            cand_pts = np.asarray(est.cup_points_world, dtype=float)
            if cand_pts.ndim == 2 and len(cand_pts) >= 200:
                pts = cand_pts
                uvp_used = True
        finally:
            PERCEPTION_SPEC.clear()
            PERCEPTION_SPEC.update(prev)
    except Exception as exc:
        print(f"[open_microwave] uvp fallback to depth template: {type(exc).__name__}: {exc}", flush=True)

    if pts is None:
        return _estimate_microwave(depth, intrinsic, extrinsic, template_path=template_path)

    p_mw = np.array([
        0.5 * (float(np.percentile(pts[:, 0], 5)) + float(np.percentile(pts[:, 0], 95))),
        float(np.percentile(pts[:, 1], 5)),
        table_z,
    ], dtype=float)
    width_x = float(np.percentile(pts[:, 0], 98) - np.percentile(pts[:, 0], 2))
    height_z = float(np.percentile(pts[:, 2], 98) - table_z)
    T_mw = np.eye(4, dtype=float)
    T_mw[:3, 3] = p_mw
    audit = {
        "uvp_used": uvp_used,
        "table_z": round(table_z, 4),
        "microwave_anchor": [round(float(v), 4) for v in p_mw],
        "microwave_width_x_m": round(width_x, 4),
        "microwave_height_m": round(height_z, 4),
        "microwave_points": int(len(pts)),
    }
    return {"microwave": T_mw}, table_z, audit


def _pose_to_mat(p: list[float]) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, 3] = p[:3]
    T[:3, :3] = Rotation.from_quat([p[4], p[5], p[6], p[3]]).as_matrix()
    return T


def _detect_microwave_handle_and_hinge(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    *,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
) -> tuple[dict[str, np.ndarray], float, dict[str, Any]]:
    """Zero-CAD RGB-D detection of microwave front face, protruding vertical handle, and left hinge axis."""
    world, valid = world_points_image(depth, intrinsic, extrinsic)
    table_z = float(visual_table_height(world, valid))
    ws = (
        valid
        & (world[..., 2] > table_z + 0.015)
        & (world[..., 2] < table_z + 0.35)
        & (world[..., 0] >= -0.32)
        & (world[..., 0] <= 0.22)
        & (world[..., 1] >= 0.02)
        & (world[..., 1] <= 0.48)
    )
    masks = split_depth_masks(ws, world)

    tpl_d = np.load(template_path, allow_pickle=True)
    tpl_list = []
    for k in ("microwave_points_world_id0", "microwave_points_world_id1", "microwave_points_world"):
        if k in tpl_d:
            tp = _subsample(np.asarray(tpl_d[k], dtype=float), 350)
            tpl_list.append(tp - np.median(tp, axis=0))

    cands = []
    for m in masks:
        pts = world[m]
        if len(pts) < 250:
            continue
        x_lo, x_hi = float(np.percentile(pts[:, 0], 2)), float(np.percentile(pts[:, 0], 98))
        h = float(np.percentile(pts[:, 2], 98) - table_z)
        w_x = x_hi - x_lo
        if h < 0.12 or w_x < 0.14 or w_x > 0.40:
            continue
        sub = _subsample(pts, 350)
        sub_c = sub - np.median(sub, axis=0)
        cost = min(_chamfer_distance(sub_c, tc) for tc in tpl_list) if tpl_list else -float(len(pts))
        cands.append((cost, pts, h, w_x))

    if not cands:
        raise RuntimeError("Could not locate microwave depth component")

    cands.sort(key=lambda x: x[0])
    cost, pts, h, w_x = cands[0]

    x_min = float(np.percentile(pts[:, 0], 2))
    x_max = float(np.percentile(pts[:, 0], 98))
    y_min = float(np.percentile(pts[:, 1], 1))
    z_top = float(np.percentile(pts[:, 2], 99))

    # Re-gather all foreground points in front of the microwave body so the protruding handle
    # is never dropped if split_depth_masks disconnected it from the door panel.
    front_box = (
        ws
        & (world[..., 0] >= x_min - 0.015)
        & (world[..., 0] <= x_max + 0.015)
        & (world[..., 1] >= y_min - 0.050)
        & (world[..., 1] <= y_min + 0.055)
        & (world[..., 2] >= table_z + 0.030)
        & (world[..., 2] <= z_top + 0.015)
    )
    front = world[front_box]
    if len(front) < 40:
        front = pts
    y_face = float(np.median(front[:, 1]))

    # Left vertical edge of the microwave front face is the door hinge axis for both model_id=0 and 1
    hx = x_min + 0.005
    hy = y_face + 0.005

    # Protruding vertical handle bar in front of the door plane (y < y_face - 7mm)
    h_pts = front[front[:, 1] < (y_face - 0.007)]
    handle_detected = False
    if len(h_pts) >= 15:
        hx_med = float(np.median(h_pts[:, 0]))
        h_pts = h_pts[np.abs(h_pts[:, 0] - hx_med) <= 0.035]
        if len(h_pts) >= 10:
            p_handle = np.array([
                float(np.median(h_pts[:, 0])),
                float(np.median(h_pts[:, 1])),
                float(np.median(h_pts[:, 2])),
            ], dtype=float)
            handle_detected = True

    if not handle_detected:
        p_handle = np.array([
            0.5 * (x_min + x_max) + 0.055,
            y_min,
            table_z + 0.65 * (z_top - table_z),
        ], dtype=float)

    p_mw = np.array([0.5 * (x_min + x_max), y_face, table_z], dtype=float)
    T_mw = np.eye(4, dtype=float)
    T_mw[:3, 3] = p_mw

    audit = {
        "table_z": round(table_z, 4),
        "microwave_anchor": [round(float(v), 4) for v in p_mw],
        "microwave_width_x_m": round(w_x, 4),
        "microwave_height_m": round(h, 4),
        "microwave_points": int(len(pts)),
        "template_cost": round(float(cost), 4),
        "hinge_world_xy": [round(hx, 4), round(hy, 4)],
        "handle_detected": handle_detected,
        "handle_points": int(len(h_pts)),
        "handle_xyz": [round(float(v), 4) for v in p_handle],
    }
    poses = {
        "microwave": T_mw,
        "_hinge_world_xy": np.array([hx, hy], dtype=float),
        "_handle_xyz": p_handle,
    }
    return poses, table_z, audit


def _geometric_grasp_microwave_handle(
    backend: RoboTwinRobotBackend,
    task: Any,
    handle_xyz: np.ndarray,
    *,
    tip_offset_m: float = 0.142,
    pitch_deg: float = 25.0,
) -> dict[str, Any]:
    """Approach protruding vertical microwave handle from -Y and pinch horizontally along X."""
    arm = "left"
    rad = float(np.radians(pitch_deg))
    ee_x = np.array([0.0, float(np.cos(rad)), -float(np.sin(rad))], dtype=float)
    ee_y = np.array([-1.0, 0.0, 0.0], dtype=float)
    ee_z = np.cross(ee_x, ee_y)
    ee_z = ee_z / max(float(np.linalg.norm(ee_z)), 1e-6)

    R = np.column_stack([ee_x, ee_y, ee_z])
    T_base = np.eye(4, dtype=float)
    T_base[:3, :3] = R

    for attempt, extra_depth in enumerate((0.006, 0.016)):
        p_pinch = handle_xyz + np.array([0.0, extra_depth, 0.0], dtype=float)
        p_grasp = p_pinch - tip_offset_m * ee_x
        p_pre = p_grasp - 0.08 * ee_x

        T_pre = T_base.copy()
        T_pre[:3, 3] = p_pre
        T_grasp = T_base.copy()
        T_grasp[:3, 3] = p_grasp

        backend.set_gripper(arm, 1.0)
        pre_pose = _mat_to_pose(T_pre)
        if not bool(backend.move_to_pose(arm, pre_pose)):
            return {"success": False, "reason": "handle_pregrasp_plan_failed", "attempt": attempt + 1}
        backend.settle_to_pose(arm, pre_pose, 0.015, 10.0, max_steps=45)

        grasp_pose = _mat_to_pose(T_grasp)
        if not bool(backend.move_to_pose(arm, grasp_pose)):
            return {"success": False, "reason": "handle_grasp_plan_failed", "attempt": attempt + 1}
        backend.settle_to_pose(arm, grasp_pose, 0.012, 10.0, max_steps=45)

        backend.set_gripper(arm, 0.0)
        for _ in range(10):
            task.scene.step()
        opening = float(measured_gripper_opening(task.robot, arm))
        if opening > 0.008:
            return {
                "success": True,
                "reason": "ok",
                "attempt": attempt + 1,
                "opening": round(opening, 4),
                "grasp_ee_xyz": [round(float(v), 4) for v in backend.get_arm_pose(arm)[:3]],
            }
        # Retreat before retry
        backend.set_gripper(arm, 1.0)
        backend.move_to_pose(arm, pre_pose)
        backend.settle_to_pose(arm, pre_pose, 0.02, 15.0, max_steps=30)

    return {"success": False, "reason": f"handle_grasp_empty_opening_{opening:.4f}", "attempt": 2}


def _execute_open_door_hinge_arc(
    backend: RoboTwinRobotBackend,
    hinge_world_xy: np.ndarray,
    rot_sign: float = -1.0,
) -> dict[str, Any]:
    """Pull microwave door open by rigidly rotating the actual grasped EE pose around the RGB-D hinge axis."""
    T_grasp = _pose_to_mat(list(backend.get_arm_pose("left")))
    hx, hy = float(hinge_world_xy[0]), float(hinge_world_xy[1])
    grasp_z = float(T_grasp[2, 3])
    r0 = T_grasp[:2, 3] - np.array([hx, hy], dtype=float)
    steps_log: list[dict[str, Any]] = []
    ok_any = False
    prev_deg = 0.0
    for deg in (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 88.0):
        ok = False
        for try_deg, dyaw in ((deg, 0.0), (deg, -8.0), (deg, 8.0), (0.5 * (prev_deg + deg), 0.0)):
            rad = np.radians(rot_sign * try_deg)
            c, s = float(np.cos(rad)), float(np.sin(rad))
            Rz2 = np.array([[c, -s], [s, c]], dtype=float)
            p_xy = np.array([hx, hy], dtype=float) + Rz2 @ r0
            Rz3 = Rotation.from_euler("z", np.radians(rot_sign * try_deg + dyaw)).as_matrix()
            T_tgt = np.eye(4, dtype=float)
            T_tgt[:3, :3] = Rz3 @ T_grasp[:3, :3]
            T_tgt[0, 3], T_tgt[1, 3], T_tgt[2, 3] = float(p_xy[0]), float(p_xy[1]), grasp_z
            pose = _mat_to_pose(T_tgt)
            if bool(backend.move_to_pose("left", pose)):
                backend.settle_to_pose("left", pose, 0.025, 18.0, max_steps=35)
                ok = True
                ok_any = True
                prev_deg = try_deg
                break
        ee = list(backend.get_arm_pose("left"))
        steps_log.append({"deg": deg, "ok": ok, "ee_xyz": [round(float(v), 4) for v in ee[:3]]})
    return {"success": ok_any, "hinge_world_xy": [round(hx, 4), round(hy, 4)], "steps": steps_log}


def _estimate_microwave(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    *,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
) -> tuple[dict[str, np.ndarray], float, dict[str, Any]]:
    """Locate microwave front-center anchor from head_camera RGB-D using demo_clean 3D template."""
    world, valid = world_points_image(depth, intrinsic, extrinsic)
    table_z = float(visual_table_height(world, valid))
    fg = valid & (world[..., 2] > table_z + 0.01)
    masks = split_depth_masks(fg, world)

    tpl_pts = _subsample(np.asarray((lambda _d: _d["microwave_points_world"] if "microwave_points_world" in _d else _d["microwave_points_world_id0"])(np.load(template_path, allow_pickle=True)), dtype=float), 350)
    tpl_c = tpl_pts - np.median(tpl_pts, axis=0)

    cands = []
    for m in masks:
        pts = world[m]
        if len(pts) < 250:
            continue
        h = float(np.percentile(pts[:, 2], 98) - table_z)
        if h < 0.10:
            continue
        sub = _subsample(pts, 350)
        cost = _chamfer_distance(sub - np.median(sub, axis=0), tpl_c)
        cands.append((cost, pts, h))

    if not cands:
        raise RuntimeError("Could not locate microwave depth component")

    cands.sort(key=lambda x: x[0])
    cost, pts, h = cands[0]
    p_mw = np.array([
        0.5 * (float(np.percentile(pts[:, 0], 5)) + float(np.percentile(pts[:, 0], 95))),
        float(np.percentile(pts[:, 1], 5)),
        table_z,
    ], dtype=float)
    T_mw = np.eye(4, dtype=float)
    T_mw[:3, 3] = p_mw
    audit = {
        "table_z": round(table_z, 4),
        "microwave_anchor": [round(float(v), 4) for v in p_mw],
        "microwave_height_m": round(h, 4),
        "microwave_points": int(len(pts)),
        "template_cost": round(float(cost), 4),
    }
    return {"microwave": T_mw}, table_z, audit


def _extract_door_arc_relations(stage: CompiledStage) -> dict[str, np.ndarray]:
    rels: dict[str, np.ndarray] = {}
    stage_rels = getattr(stage, "relations", None) or {}
    if isinstance(stage_rels, dict):
        for name, rel in stage_rels.items():
            mat = getattr(rel, "T_reference_controlled", None)
            if mat is not None:
                rels[str(name)] = np.asarray(mat, dtype=float)
    return rels


def _execute_open_door_arc(
    backend: RoboTwinRobotBackend,
    T_world_mw: np.ndarray,
    door_rels: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Pull microwave door open along compiled circular hinge arc with left arm."""
    arc_names = [k for k in ("open_20", "open_40", "open_60", "open_78") if k in door_rels]
    grasp_z = float(backend.get_arm_pose("left")[2])
    steps_log: list[dict[str, Any]] = []
    ok_any = False
    prev_mat = None
    for name in arc_names:
        M_rel = door_rels[name]
        pose = _mat_to_pose(T_world_mw @ M_rel)
        # Keep grasped handle height so horizontal hinge sweep works identically on both model_id=0 and model_id=1
        pose[2] = grasp_z
        ok = bool(backend.move_to_pose("left", pose))
        if not ok and prev_mat is not None:
            for frac, dyaw_deg in ((1.0, -10.0), (1.0, 10.0), (0.6, 0.0), (0.35, 0.0)):
                M_try = prev_mat.copy()
                M_try[:3, 3] = prev_mat[:3, 3] + frac * (M_rel[:3, 3] - prev_mat[:3, 3])
                if abs(dyaw_deg) > 1e-3:
                    M_try[:3, :3] = Rotation.from_euler("z", np.radians(dyaw_deg)).as_matrix() @ M_rel[:3, :3]
                p_try = _mat_to_pose(T_world_mw @ M_try); p_try[2] = grasp_z
                if bool(backend.move_to_pose("left", p_try)):
                    pose = p_try
                    ok = True
                    break
        if ok:
            ok_any = True
            backend.settle_to_pose("left", pose, 0.025, 20.0, max_steps=50)
            prev_mat = M_rel
        ee = list(backend.get_arm_pose("left"))
        steps_log.append({"name": name, "ok": ok, "ee_xyz": [round(float(v), 4) for v in ee[:3]]})
    return {"success": ok_any, "steps": steps_log}


def run_open_microwave_compiled_episodes(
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
    from envs.open_microwave import open_microwave  # noqa: PLC0415
    from envs.utils.create_actor import UnStableError

    pick_stages = [s for s in plan.stages if s.primitive in ("move", "grasp") and "open_door" not in str(s.stage_id)]
    door_stages = [s for s in plan.stages if "open_door" in str(s.stage_id)]
    pick_plan = replace(plan, stages=tuple(pick_stages)) if pick_stages else plan
    door_rels = _extract_door_arc_relations(door_stages[0]) if door_stages else {}

    fake_args = SimpleNamespace(
        task_config=task_config_name,
        arm="left",
        camera_shader="default",
        render_freq=0,
        clear_cache_freq=1,
        eval_video_log=False,
        video=False,
        randomized=(task_config_name == "demo_randomized"),
        seed=seed,
        episodes=episodes,
        output=output_dir,
        instruction=DEFAULT_MICROWAVE_INSTRUCTION,
        object_prompt="microwave",
        target_prompt=None,
        max_vla_steps=max(600, pickup_steps * 2 + 250),
    )
    cfg = mod.task_config(fake_args)
    cfg["need_plan"] = True
    cfg["render_freq"] = 0
    cfg["save_data"] = False

    demo_mw_variants: list[dict[str, Any]] = []
    _rsrc = getattr(plan, "rule_source", None) or getattr(plan, "source_path", None) or getattr(plan, "source_rule", None)
    if _rsrc:
        _rp = Path(str(_rsrc))
        if not _rp.is_absolute():
            _rp = ULA_ROOT / _rp
        if _rp.is_file():
            demo_mw_variants = list((yaml.safe_load(_rp.read_text()) or {}).get("demo_microwave_variants") or [])
    print(f"[open_microwave] loaded demo_mw_variants={len(demo_mw_variants)}", flush=True)
    policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)
    rows: list[dict[str, Any]] = []
    next_seed = seed
    try:
        for ep_idx in range(episodes):
            t0 = time.perf_counter()
            ep_seed = next_seed
            while True:
                task = open_microwave()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:  # 按类名判定，跨模块类对象可能不一致
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(f"[open_microwave] ep={ep_idx} seed={ep_seed} UnStableError ({exc}), skipping seed", flush=True)
                    try:
                        task.close_env()
                    except Exception:
                        pass
                    ep_seed += 1
                    if ep_seed > seed + episodes + 120:
                        raise
            ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            try:
                task.step_lim = max(800, pickup_steps * 2 + 350)
                if not task.get_instruction():
                    task.set_instruction(fake_args.instruction)

                perception_cache: dict[str, Any] = {}
                perc_audit: dict[str, Any] = {}

                def _ensure_perception():
                    if perception_cache:
                        return
                    obs = task.get_obs()
                    cam = obs["observation"]["head_camera"]
                    rgb = np.asarray(cam["rgb"])
                    depth = np.asarray(cam["depth"], dtype=float)
                    if depth.size and float(np.nanmax(depth)) < 20.0:
                        depth = depth * 1000.0
                    intr = np.asarray(cam["intrinsic_cv"], dtype=float)
                    ext = np.asarray(cam["extrinsic_cv"], dtype=float)
                    (ep_dir / "perception").mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        ep_dir / "perception" / "rgbd.npz",
                        rgb=rgb, depth=depth, intrinsic=intr, world_to_camera=ext,
                    )
                    poses, table_z, audit = _detect_microwave_handle_and_hinge(depth, intr, ext)
                    perception_cache.update(poses)
                    perception_cache["_table_z"] = table_z
                    perc_audit.update(audit)
                    (ep_dir / "perception" / "open_microwave_audit.json").write_text(json.dumps(audit, indent=2))

                def perception_fn(entity_name: str, reason: str) -> np.ndarray | None:
                    _ensure_perception()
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
                                minimum_blocked_opening=0.005,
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
                            task.step_lim = int(task.take_action_cnt) + max(400, pickup_steps + 200)
                    att_mat, att_info = None, {}
                    if "microwave" in perception_cache and res.get("commands") and res.get("physical_grasp_confirmed"):
                        try:
                            att_mat, att_info = _closure_attachment_for_arm(
                                perception_cache["microwave"], res["commands"], arm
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
                        res["reason"] = f"microwave_grasp_not_confirmed:{stop_r}"
                    return res

                all_stages: list[dict[str, Any]] = []
                overall_ok = True
                failed_stage = None
                failure_reason = None

                with mod.ObjectTruthTerminationGuard(task):
                    mod.snapshot(task, ep_dir, "initial")
                    _ensure_perception()
                    backend = RoboTwinRobotBackend(task)

                    grasp_res = _geometric_grasp_microwave_handle(
                        backend, task, perception_cache["_handle_xyz"]
                    )
                    all_stages.append({
                        "stage_id": "left_001_handle_grasp",
                        "primitive": "grasp",
                        "controller": "traditional",
                        "executor": "curobo",
                        "success": bool(grasp_res.get("success")),
                        "reason": grasp_res.get("reason"),
                        "details": grasp_res,
                    })
                    if not grasp_res.get("success"):
                        overall_ok = False
                        failed_stage = "left_001_handle_grasp"
                        failure_reason = grasp_res.get("reason")
                    else:
                        arc_res = _execute_open_door_hinge_arc(
                            backend, perception_cache["_hinge_world_xy"], rot_sign=-1.0
                        )
                        all_stages.append({
                            "stage_id": "left_002_open_door",
                            "primitive": "move",
                            "controller": "traditional",
                            "executor": "curobo",
                            "success": bool(arc_res.get("success")),
                            "reason": "ok" if arc_res.get("success") else "open_door_arc_failed",
                            "details": arc_res,
                        })
                        if not arc_res.get("success"):
                            overall_ok = False
                            failed_stage = "left_002_open_door"
                            failure_reason = "open_door_arc_failed"

                mod.snapshot(task, ep_dir, "final")
                lim = np.asarray(task.microwave.get_qlimits(), float)[0]
                qpos = float(np.asarray(task.microwave.get_qpos(), float)[0])
                thr = float(lim[1] * 0.6)
                task_success = bool(task.check_success())
                row = {
                    "episode": ep_idx,
                    "seed": ep_seed,
                    "model_id": int(task.model_id),
                    "task_success": task_success,
                    "controller_complete": overall_ok,
                    "qpos": round(qpos, 4),
                    "threshold": round(thr, 4),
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
                    "task": "open_microwave",
                    "task_config": task_config_name,
                    "episodes": len(rows),
                    "successes": ok_so_far,
                    "success_rate": ok_so_far / max(len(rows), 1),
                    "results": rows,
                }, indent=2))
                print(
                    f"[open_microwave] ep={ep_idx} seed={ep_seed} model={task.model_id} "
                    f"success={task_success} qpos={qpos:.3f}/{thr:.3f} fail={failure_reason} ({row['elapsed_sec']}s)",
                    flush=True,
                )
            except Exception as exc:
                row = {
                    "episode": ep_idx,
                    "seed": ep_seed,
                    "task_success": False,
                    "controller_complete": False,
                    "failed_stage": "runtime_exception",
                    "failure_reason": f"{type(exc).__name__}: {exc}",
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                }
                (ep_dir / "result.json").write_text(json.dumps(row, indent=2))
                rows.append(row)
                print(f"[open_microwave] ep={ep_idx} seed={ep_seed} ERROR: {type(exc).__name__}: {exc}", flush=True)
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
        "task": "open_microwave",
        "task_config": task_config_name,
        "episodes": len(rows),
        "successes": ok_cnt,
        "success_rate": ok_cnt / max(len(rows), 1),
        "results": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
