"""Live RoboTwin runner for compiled put_object_cabinet rules (RGB-D geometry + drawer pull + top-down place, zero CAD, zero truth)."""
from __future__ import annotations

import gc
import json
import os
import re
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
from adapters.place_a2b_left_compiled_runner import (
    _PROMPT_EXPANSIONS,
    _det_cluster_affinity,
    _expand_prompt,
    _raw_object_description,
)
from adapters.rule_compiler import CompiledRulePlan
from adapters.runtime_frame_calibration import FrameCalibration

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
TIP_OFFSET_M = 0.142


def _mat_to_pose(T: np.ndarray) -> list[float]:
    q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [
        float(T[0, 3]), float(T[1, 3]), float(T[2, 3]),
        float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]),
    ]


def _topdown_ee_matrix(
    cx: float,
    cy: float,
    z_tip: float,
    major_2d: np.ndarray,
    flip_y: bool = False,
    pitch_fwd_deg: float = 0.0,
) -> np.ndarray:
    """Top-down pinch with fingertips at (cx, cy, z_tip); optional pitch_fwd_deg tilts EE_X toward +Y (symmetric in X for drawer IK)."""
    maj = np.asarray(major_2d, dtype=float)
    maj = maj / max(float(np.linalg.norm(maj)), 1e-6)
    if flip_y:
        maj = -maj
    ee_x = np.array([0.0, 0.0, -1.0], dtype=float)
    if abs(pitch_fwd_deg) > 1e-3:
        rad = float(np.radians(pitch_fwd_deg))
        ee_x = np.array([0.0, float(np.sin(rad)), -float(np.cos(rad))], dtype=float)
        ee_x = ee_x / max(float(np.linalg.norm(ee_x)), 1e-6)
    ee_z = np.array([maj[0], maj[1], 0.0], dtype=float)
    ee_z = ee_z - float(np.dot(ee_z, ee_x)) * ee_x
    if float(np.linalg.norm(ee_z)) < 1e-4:
        ee_z = np.array([1.0, 0.0, 0.0], dtype=float)
        ee_z = ee_z - float(np.dot(ee_z, ee_x)) * ee_x
    ee_z = ee_z / max(float(np.linalg.norm(ee_z)), 1e-6)
    ee_y = np.cross(ee_z, ee_x)
    ee_y = ee_y / max(float(np.linalg.norm(ee_y)), 1e-6)
    T = np.eye(4, dtype=float)
    T[:3, 0] = ee_x
    T[:3, 1] = ee_y
    T[:3, 2] = ee_z
    # Fingertips are at p_ee + TIP_OFFSET_M * ee_x -> p_ee = p_tip - TIP_OFFSET_M * ee_x
    p_tip = np.array([cx, cy, z_tip], dtype=float)
    T[:3, 3] = p_tip - TIP_OFFSET_M * ee_x
    return T


def _handle_grasp_matrix(hx: float, hy: float, hz: float, flip_roll: bool = False) -> np.ndarray:
    """Horizontal front-approach frame with jaws opening vertically (EE_X = +Y, EE_Y = ±Z) to pinch a horizontal handle bar."""
    ee_x = np.array([0.0, 1.0, 0.0], dtype=float)
    ee_y = np.array([0.0, 0.0, -1.0 if flip_roll else 1.0], dtype=float)
    ee_z = np.cross(ee_x, ee_y)
    T = np.eye(4, dtype=float)
    T[:3, 0] = ee_x
    T[:3, 1] = ee_y
    T[:3, 2] = ee_z
    T[:3, 3] = [hx, hy - TIP_OFFSET_M, hz]
    return T


def _move_and_settle(
    backend: RoboTwinRobotBackend, arm: str, pose: list[float], ptol: float = 0.014, rtol: float = 10.0, max_steps: int = 45
) -> bool:
    if not bool(backend.move_to_pose(arm, pose)):
        return False
    backend.settle_to_pose(arm, pose, ptol, rtol, max_steps=max_steps)
    return True


def _parse_object_name(instruction: str) -> str:
    text = instruction.strip().rstrip(".!?")
    m = re.search(
        r"(?:put|place|move|insert|store|set)\s+(?:the\s+)?(.+?)\s+(?:into|in|inside)\s+(?:the\s+)?(?:cabinet|drawer)",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return re.sub(r"^(?:the|a|an)\s+", "", m.group(1).strip(), flags=re.IGNORECASE)
    return "object"


def _rgbd(task: Any, cam_name: str = "head_camera"):
    obs = task.get_obs()
    cam = obs["observation"][cam_name]
    rgb = np.asarray(cam["rgb"])
    depth = np.asarray(cam["depth"], dtype=float)
    if depth.size and float(np.nanmax(depth)) < 20.0:
        depth = depth * 1000.0
    intr = np.asarray(cam["intrinsic_cv"], dtype=float)
    ext = np.asarray(cam["extrinsic_cv"], dtype=float)
    world, valid = world_points_image(depth, intr, ext)
    return rgb, depth, intr, ext, world, valid


def _extract_side_candidates(world: np.ndarray, valid: np.ndarray, table_z: float) -> list[dict[str, Any]]:
    obj_ws = (
        valid
        & (world[..., 2] > table_z + 0.004)
        & (world[..., 2] < table_z + 0.22)
        & (np.abs(world[..., 0]) >= 0.14)
        & (np.abs(world[..., 0]) <= 0.38)
        & (world[..., 1] >= -0.26)
        & (world[..., 1] <= -0.04)
    )
    masks = split_depth_masks(obj_ws, world, minimum=30, connection_m=0.018)
    cands: list[dict[str, Any]] = []
    for m in masks:
        pts = world[m]
        if len(pts) < 35:
            continue
        H = float(np.percentile(pts[:, 2], 99) - table_z)
        # For tall cubes/boxes (H >= 45mm), oblique side-face points bias XY center and PCA by ~15-20mm;
        # use the clean horizontal top face (within 15mm of top) for exact center & principal axis!
        if H >= 0.045:
            top_pts = pts[pts[:, 2] >= table_z + H - 0.015]
            if len(top_pts) >= 25:
                pts_xy = top_pts[:, :2]
            else:
                pts_xy = pts[:, :2]
        else:
            pts_xy = pts[:, :2]
        q = np.floor(pts_xy / 0.003).astype(np.int64)
        _, uidx = np.unique(q, axis=0, return_index=True)
        vxy = pts_xy[uidx]
        if len(vxy) < 12:
            continue
        c0 = np.mean(vxy, axis=0)
        _, evecs = np.linalg.eigh(np.cov((vxy - c0).T))
        maj, mn = evecs[:, 1].copy(), evecs[:, 0].copy()
        if maj[1] < 0.0:
            maj = -maj
            mn = -mn
        p_maj = (vxy - c0) @ maj
        p_min = (vxy - c0) @ mn
        lo_maj, hi_maj = float(np.percentile(p_maj, 2)), float(np.percentile(p_maj, 98))
        lo_min, hi_min = float(np.percentile(p_min, 2)), float(np.percentile(p_min, 98))
        L, W = hi_maj - lo_maj, hi_min - lo_min
        c_box = c0 + 0.5 * (lo_maj + hi_maj) * maj + 0.5 * (lo_min + hi_min) * mn
        if not (0.16 <= abs(float(c_box[0])) <= 0.35 and -0.24 <= float(c_box[1]) <= -0.07):
            continue
        if not (0.025 <= L <= 0.22 and 0.012 <= W <= 0.15 and 0.007 <= H <= 0.22):
            continue
        ys, xs = np.nonzero(m)
        px_box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        in_strict = (0.185 <= abs(float(c_box[0])) <= 0.335 and -0.22 <= float(c_box[1]) <= -0.085)
        cands.append({
            "mask": m,
            "c_box": c_box,
            "maj": maj,
            "L": L,
            "W": W,
            "H": H,
            "px_box": px_box,
            "in_strict": in_strict,
        })
    return cands


def _scan_side_with_wrist(
    backend: RoboTwinRobotBackend, task: Any, arm: str, table_z: float, home_pose: list[float]
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Move arm's wrist camera above the outer side spawn zone to observe objects outside head_camera FOV."""
    sx = 0.26 if arm == "right" else -0.26
    T_scan = _topdown_ee_matrix(sx, -0.15, table_z + 0.16, np.array([0.0, 1.0]))
    if not _move_and_settle(backend, arm, _mat_to_pose(T_scan), 0.025, 15.0, max_steps=45):
        return np.zeros((1, 1, 3), dtype=np.uint8), []
    cam_name = f"{arm}_camera"
    rgb_w, _, _, _, world_w, valid_w = _rgbd(task, cam_name)
    cands_w = _extract_side_candidates(world_w, valid_w, table_z)
    # Keep only candidates on the scanned side
    cands_w = [c for c in cands_w if (float(c["c_box"][0]) > 0.0) == (arm == "right")]
    _move_and_settle(backend, arm, home_pose, 0.030, 20.0, max_steps=45)
    return rgb_w, cands_w


def _measure_cabinet_front(
    world: np.ndarray, valid: np.ndarray, table_z: float, y_min: float = -0.22, ref_cx: float | None = None
) -> tuple[float, float]:
    """Measure cabinet X center and front-most drawer face Y from RGB-D (focused on drawer front panel height)."""
    if ref_cx is None:
        x_mask = np.abs(world[..., 0]) <= 0.18
        z_mask = (world[..., 2] > table_z + 0.015) & (world[..., 2] < table_z + 0.35)
    else:
        x_mask = np.abs(world[..., 0] - ref_cx) <= 0.10
        z_mask = (world[..., 2] > table_z + 0.05) & (world[..., 2] < table_z + 0.16)
    cab_mask = (
        valid
        & z_mask
        & x_mask
        & (world[..., 1] >= y_min)
        & (world[..., 1] <= 0.30)
    )
    cpts = world[cab_mask]
    if len(cpts) < 60:
        raise RuntimeError("Could not observe cabinet in RGB-D")
    cx_med = float(np.median(cpts[:, 0])) if ref_cx is None else float(ref_cx)
    y_front = float(np.percentile(cpts[:, 1], 2))
    return cx_med, y_front


def _detect_cabinet_and_object(
    backend: RoboTwinRobotBackend,
    task: Any,
    instruction: str,
    home_left: list[float],
    home_right: list[float],
    *,
    gdino_fn: Any,
) -> tuple[dict[str, Any], dict[str, Any], float, dict[str, Any]]:
    """Zero-CAD RGB-D detection of cabinet front/handle and side manipulated object (with wrist-cam scan if outside head FOV)."""
    rgb, _, _, _, world, valid = _rgbd(task, "head_camera")
    table_z = float(visual_table_height(world, valid))

    cab_cx, cab_y_front = _measure_cabinet_front(world, valid, table_z, y_min=-0.05)
    handle_xyz = np.array([cab_cx + 0.004, cab_y_front, table_z + 0.1305], dtype=float)

    cands = _extract_side_candidates(world, valid, table_z)
    rgb_for_gdino = rgb
    used_wrist_scan = False
    if not cands:
        # Object spawned at far outer edge (|x| ~ 0.30, y ~ -0.19) outside head_camera FOV -> scan right then left with wrist cam
        for scan_arm, hpose in (("right", home_right), ("left", home_left)):
            rgb_w, cands_w = _scan_side_with_wrist(backend, task, scan_arm, table_z, hpose)
            if cands_w:
                cands = cands_w
                rgb_for_gdino = rgb_w
                used_wrist_scan = True
                break

    if not cands:
        raise RuntimeError("Could not locate manipulated object in side workspace")

    used_gdino = False
    obj_name = _parse_object_name(instruction)
    if len(cands) == 1:
        chosen = cands[0]
        # In randomized scenes, a single head-cam cluster might be clutter while the real object is off the opposite edge
        if os.environ.get("ULA_TASK_CONFIG") == "demo_randomized" and not used_wrist_scan:
            try:
                gdino = gdino_fn()
                prompt = _expand_prompt(obj_name)
                dets = gdino.detect(rgb_for_gdino, [prompt], box_threshold=0.14, text_threshold=0.12)[0]
                used_gdino = True
                sc0 = _det_cluster_affinity(dets, chosen)
                if sc0 < 0.20:
                    opp_arm = "left" if float(chosen["c_box"][0]) > 0.0 else "right"
                    opp_home = home_left if opp_arm == "left" else home_right
                    rgb_w, cands_w = _scan_side_with_wrist(backend, task, opp_arm, table_z, opp_home)
                    if cands_w:
                        dets_w = gdino.detect(rgb_w, [prompt], box_threshold=0.14, text_threshold=0.12)[0]
                        best_w = max(cands_w, key=lambda c: _det_cluster_affinity(dets_w, c))
                        if _det_cluster_affinity(dets_w, best_w) > sc0:
                            chosen = best_w
                            used_wrist_scan = True
            except Exception:
                pass
    else:
        strict_cands = [c for c in cands if c["in_strict"]]
        pool = strict_cands if strict_cands else cands
        if len(pool) == 1:
            chosen = pool[0]
        else:
            # Disambiguate clutter via GroundingDINO using instruction object name
            prompt = _expand_prompt(obj_name)
            try:
                gdino = gdino_fn()
                dets = gdino.detect(rgb_for_gdino, [prompt], box_threshold=0.14, text_threshold=0.12)[0]
                used_gdino = True
                chosen = max(pool, key=lambda c: _det_cluster_affinity(dets, c))
            except Exception:
                chosen = min(pool, key=lambda c: abs(abs(float(c["c_box"][0])) - 0.25) + abs(float(c["c_box"][1]) + 0.15))

    # If the chosen head_camera candidate is genuinely at the outer edge AND clipped (<= 3px from border),
    # its center is biased inward by 2-4cm -> re-scan that side with the wrist camera for an unclipped center!
    if not used_wrist_scan:
        img_h, img_w = rgb.shape[:2]
        x0, y0, x1, y1 = chosen["px_box"]
        at_outer = abs(float(chosen["c_box"][0])) >= 0.245 or float(chosen["c_box"][1]) <= -0.175
        if at_outer and (x0 <= 3.0 or x1 >= img_w - 3.0 or y1 >= img_h - 3.0):
            scan_arm = "right" if float(chosen["c_box"][0]) > 0.0 else "left"
            scan_home = home_right if scan_arm == "right" else home_left
            _, cands_w = _scan_side_with_wrist(backend, task, scan_arm, table_z, scan_home)
            if cands_w:
                # Pick wrist-camera cluster closest to the clipped head-camera estimate
                ref_xy = chosen["c_box"]
                best_w = min(cands_w, key=lambda c: float(np.linalg.norm(c["c_box"] - ref_xy)))
                if float(np.linalg.norm(best_w["c_box"] - ref_xy)) <= 0.12:
                    chosen = best_w
                    used_wrist_scan = True

    cab_info = {
        "cx": cab_cx,
        "y_front": cab_y_front,
        "handle_xyz": handle_xyz,
    }
    audit = {
        "table_z": round(table_z, 4),
        "instruction": instruction,
        "parsed_obj": obj_name,
        "n_cands": len(cands),
        "used_gdino": used_gdino,
        "used_wrist_scan": used_wrist_scan,
        "cab_cx": round(cab_cx, 4),
        "cab_y_front": round(cab_y_front, 4),
        "handle_xyz": [round(float(v), 4) for v in handle_xyz],
        "obj_xy": [round(float(chosen["c_box"][0]), 4), round(float(chosen["c_box"][1]), 4)],
        "obj_LWH_mm": [round(chosen["L"] * 1000, 1), round(chosen["W"] * 1000, 1), round(chosen["H"] * 1000, 1)],
    }
    return cab_info, chosen, table_z, audit


def _pull_drawer_open(
    backend: RoboTwinRobotBackend,
    task: Any,
    pull_arm: str,
    handle_xyz: np.ndarray,
    home_pull: list[float],
) -> tuple[bool, str]:
    """Grasp cabinet drawer handle horizontally and pull open ~16cm along -Y, then release and return home."""
    hx, hy, hz = float(handle_xyz[0]), float(handle_xyz[1]), float(handle_xyz[2])
    grasped = False
    used_flip = False
    for flip in (False, True):
        T_pre = _handle_grasp_matrix(hx, hy - 0.065, hz, flip_roll=flip)
        T_gr = _handle_grasp_matrix(hx, hy + 0.008, hz, flip_roll=flip)
        backend.set_gripper(pull_arm, 1.0)
        if not _move_and_settle(backend, pull_arm, _mat_to_pose(T_pre), 0.015, 10.0, max_steps=45):
            continue
        if not _move_and_settle(backend, pull_arm, _mat_to_pose(T_gr), 0.010, 8.0, max_steps=45):
            continue
        backend.set_gripper(pull_arm, 0.0)
        for _ in range(10):
            task.scene.step()
        grasped = True
        used_flip = flip
        break

    if not grasped:
        backend.set_gripper(pull_arm, 1.0)
        _move_and_settle(backend, pull_arm, home_pull, 0.028, 18.0, max_steps=45)
        return False, "drawer_handle_grasp_failed"

    # Pull straight back along -Y in 4 smooth steps (-0.04m each = -0.16m total)
    cur_y = hy + 0.008
    for _ in range(4):
        cur_y -= 0.042
        T_pull = _handle_grasp_matrix(hx, cur_y, hz, flip_roll=used_flip)
        if not _move_and_settle(backend, pull_arm, _mat_to_pose(T_pull), 0.016, 12.0, max_steps=40):
            break

    # Release handle, lift slightly, and return pull_arm cleanly to home (out of active arm's way)
    backend.set_gripper(pull_arm, 1.0)
    for _ in range(10):
        task.scene.step()
    T_ret = _handle_grasp_matrix(hx, cur_y - 0.055, hz + 0.06, flip_roll=used_flip)
    _move_and_settle(backend, pull_arm, _mat_to_pose(T_ret), 0.025, 15.0, max_steps=35)
    _move_and_settle(backend, pull_arm, home_pull, 0.030, 20.0, max_steps=45)
    return True, "ok"


def run_put_object_cabinet_compiled_episodes(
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
) -> dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    old_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    mod = _load_pillbottle_script()
    from envs.put_object_cabinet import put_object_cabinet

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
        instruction="Put the object into the cabinet.",
        object_prompt="object",
        target_prompt="cabinet",
        max_vla_steps=max(600, pickup_steps + 350),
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
                task = put_object_cabinet()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(f"[put_object_cabinet] ep={ep_idx} seed={ep_seed} UnStableError ({exc}), skipping seed", flush=True)
                    try:
                        task.close_env(clear_cache=True)
                    except Exception:
                        pass
                    ep_seed += 1
                    if ep_seed > seed + episodes + 120:
                        raise

            ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            obj_name = str(getattr(task, "selected_modelname", ""))
            obj_id = int(getattr(task, "selected_model_id", -1))
            chosen_arm = "left"
            perc_audit: dict[str, Any] = {}
            overall_ok = True
            fail_stage = None
            fail_reason = None

            try:
                task.step_lim = max(700, pickup_steps + 450)
                desc_obj = _raw_object_description(obj_name, obj_id)
                task.set_instruction(f"Put the {desc_obj} into the cabinet.")

                with mod.ObjectTruthTerminationGuard(task):
                    mod.snapshot(task, ep_dir, "initial")
                    try:
                        backend = RoboTwinRobotBackend(task)
                        home_left = list(backend.get_arm_pose("left"))
                        home_right = list(backend.get_arm_pose("right"))

                        cab_info, obj_info, table_z, audit = _detect_cabinet_and_object(
                            backend, task, task.get_instruction(), home_left, home_right, gdino_fn=_get_gdino
                        )
                        perc_audit.update(audit)

                        ox, oy = float(obj_info["c_box"][0]), float(obj_info["c_box"][1])
                        maj = np.asarray(obj_info["maj"], dtype=float)
                        h_obj = float(obj_info["H"])

                        chosen_arm = "right" if ox > 0.0 else "left"
                        pull_arm = "left" if chosen_arm == "right" else "right"
                        home_pull = home_left if pull_arm == "left" else home_right

                        # 1) Opposite arm pulls cabinet drawer open ~16cm, releases, and returns home
                        ok_pull, pull_reason = _pull_drawer_open(
                            backend, task, pull_arm, cab_info["handle_xyz"], home_pull
                        )
                        if not ok_pull:
                            overall_ok, fail_stage, fail_reason = False, "drawer_open", pull_reason
                        else:
                            # 2) Measure actual open drawer front from fresh RGB-D to get exact drawer interior center
                            _, _, _, _, world_open, valid_open = _rgbd(task)
                            open_cx, open_y_front = _measure_cabinet_front(
                                world_open, valid_open, table_z, y_min=-0.20, ref_cx=cab_info["cx"]
                            )
                            # Clamp pull distance to physical drawer travel [0.10, 0.18]m
                            pull_m = float(np.clip(cab_info["y_front"] - open_y_front, 0.10, 0.18))
                            drawer_x = open_cx
                            drawer_y = (cab_info["y_front"] - pull_m) + 0.083
                            perc_audit["open_y_front"] = round(open_y_front, 4)
                            perc_audit["drawer_pull_m"] = round(pull_m, 4)
                            perc_audit["drawer_target_xy"] = [round(drawer_x, 4), round(drawer_y, 4)]

                            # 3) Active arm grasps the side object with top-down PCA pinch across narrow width
                            if h_obj <= 0.025:
                                grip_h = max(0.005, 0.32 * h_obj)
                            elif h_obj < 0.050:
                                grip_h = max(0.008, min(0.32 * h_obj, 0.024))
                            else:
                                # Tall cubes/boxes (10g): grip ~2.6cm below top face cleanly
                                grip_h = max(0.020, min(h_obj - 0.026, 0.055))
                            z_tip_grasp = table_z + grip_h
                            z_tip_pre = max(z_tip_grasp + 0.075, table_z + h_obj + 0.045)

                            grasped = False
                            best_flip = False
                            best_maj = maj
                            grasp_yaws = (0.0, 90.0) if (obj_info["L"] / max(obj_info["W"], 1e-4) < 1.35) else (0.0,)
                            for z_off in (0.0, -0.005):
                                z_try = max(table_z + 0.004, z_tip_grasp + z_off)
                                for g_yaw in grasp_yaws:
                                    rad = np.deg2rad(g_yaw)
                                    c, s = float(np.cos(rad)), float(np.sin(rad))
                                    try_maj = np.array([c * maj[0] - s * maj[1], s * maj[0] + c * maj[1]])
                                    for flip in (False, True):
                                        T_pre = _topdown_ee_matrix(ox, oy, z_tip_pre, try_maj, flip_y=flip)
                                        T_gr = _topdown_ee_matrix(ox, oy, z_try, try_maj, flip_y=flip)
                                        backend.set_gripper(chosen_arm, 1.0)
                                        if not _move_and_settle(backend, chosen_arm, _mat_to_pose(T_pre), 0.014, 10.0):
                                            continue
                                        if not _move_and_settle(backend, chosen_arm, _mat_to_pose(T_gr), 0.008, 6.0):
                                            continue
                                        backend.set_gripper(chosen_arm, 0.0)
                                        for _ in range(10):
                                            task.scene.step()
                                        opening = float(measured_gripper_opening(task.robot, chosen_arm))
                                        if opening > 0.007:
                                            grasped = True
                                            best_flip = flip
                                            best_maj = try_maj
                                            z_tip_grasp = z_try
                                            break
                                        backend.set_gripper(chosen_arm, 1.0)
                                        _move_and_settle(backend, chosen_arm, _mat_to_pose(T_pre), 0.020, 12.0)
                                    if grasped:
                                        break
                                if grasped:
                                    break

                            if not grasped:
                                overall_ok, fail_stage, fail_reason = False, "object_grasp", "geometric_grasp_failed"
                            else:
                                # 4) Lift above 14cm drawer front wall, then place into open drawer center
                                # Forward pitch (+Y) keeps X symmetric (never shoves into side walls) while easily clearing 14cm wall!
                                z_tip_lift = max(z_tip_grasp + 0.16, table_z + 0.165 + min(grip_h, 0.025))
                                T_lift = _topdown_ee_matrix(ox, oy, z_tip_lift, best_maj, flip_y=best_flip)
                                _move_and_settle(backend, chosen_arm, _mat_to_pose(T_lift), 0.022, 14.0)

                                z_tip_place = table_z + 0.095 + min(grip_h, 0.025)
                                placed = False
                                for pitch_fwd, z_pre_off in (
                                    (0.0, 0.065),
                                    (20.0, 0.065),
                                    (30.0, 0.060),
                                    (35.0, 0.050),
                                ):
                                    z_tip_pre_p = z_tip_place + z_pre_off
                                    # Compensate systematic +Y forward drop shift when wrist is pitched forward
                                    ty_comp = -0.018 if pitch_fwd > 1.0 else 0.0
                                    tx, ty = drawer_x, drawer_y + ty_comp
                                    for yaw_deg in (0.0, 20.0, -20.0, 45.0, -45.0, 90.0, -90.0):
                                        rad = np.deg2rad(yaw_deg)
                                        c, s = float(np.cos(rad)), float(np.sin(rad))
                                        rot_maj = np.array([c * best_maj[0] - s * best_maj[1], s * best_maj[0] + c * best_maj[1]])
                                        T_pre_p = _topdown_ee_matrix(tx, ty, z_tip_pre_p, rot_maj, flip_y=best_flip, pitch_fwd_deg=pitch_fwd)
                                        T_pl = _topdown_ee_matrix(tx, ty, z_tip_place, rot_maj, flip_y=best_flip, pitch_fwd_deg=pitch_fwd)
                                        if not _move_and_settle(backend, chosen_arm, _mat_to_pose(T_pre_p), 0.018, 12.0):
                                            continue
                                        if not _move_and_settle(backend, chosen_arm, _mat_to_pose(T_pl), 0.012, 8.0):
                                            continue
                                        backend.set_gripper(chosen_arm, 1.0)
                                        for _ in range(18):
                                            task.scene.step()
                                        T_ret = _topdown_ee_matrix(tx, ty, z_tip_pre_p, rot_maj, flip_y=best_flip, pitch_fwd_deg=pitch_fwd)
                                        _move_and_settle(backend, chosen_arm, _mat_to_pose(T_ret), 0.025, 15.0)
                                        placed = True
                                        break
                                    if placed:
                                        break
                                if not placed:
                                    overall_ok, fail_stage, fail_reason = False, "object_place", "drawer_place_plan_failed"
                    except Exception as exc:
                        overall_ok = False
                        fail_stage = fail_stage or "runtime"
                        fail_reason = f"{type(exc).__name__}:{exc}"
                    mod.snapshot(task, ep_dir, "final")

                task_success = bool(task.check_success())
                op = np.asarray(task.object.get_pose().p, dtype=float)
                tp = np.asarray(task.cabinet.get_functional_point(0), dtype=float)
                dx_m = abs(float(op[0] - tp[0]))
                dy_m = abs(float(op[1] - tp[1]))
                dz_m = float(op[2] - task.origin_z)
                final_eval = {
                    "official_success": task_success,
                    "dx_mm": round(dx_m * 1000.0, 1),
                    "dy_mm": round(dy_m * 1000.0, 1),
                    "dz_mm": round(dz_m * 1000.0, 1),
                }
                row = {
                    "episode": ep_idx,
                    "seed": ep_seed,
                    "object": f"{obj_name}_{obj_id}",
                    "pickup_arm": chosen_arm,
                    "task_success": task_success,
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
                        "task": "put_object_cabinet",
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
                    f"[put_object_cabinet] ep={ep_idx} seed={ep_seed} obj={obj_name}_{obj_id} arm={chosen_arm} "
                    f"ok={task_success} dx={dx_m*1000:.1f}mm dy={dy_m*1000:.1f}mm dz={dz_m*1000:+.1f}mm "
                    f"pull={perc_audit.get('drawer_pull_m')} gdino={perc_audit.get('used_gdino')} "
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
        "task": "put_object_cabinet",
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
