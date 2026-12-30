"""Live RoboTwin runner for compiled place_object_scale rules (RGB-D geometry + pan plateau, zero CAD, zero truth)."""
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
TEMPLATE = ULA_ROOT / "derived/pointcloud_templates/place_object_scale/template.npz"
INSTRUCTION = "Pick up the object and place it on the electronic scale."


def _mat_to_pose(T: np.ndarray) -> list[float]:
    q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [
        float(T[0, 3]), float(T[1, 3]), float(T[2, 3]),
        float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]),
    ]


def _topdown_ee_matrix(cx: float, cy: float, z_ee: float, major_2d: np.ndarray, flip_y: bool = False) -> np.ndarray:
    """Top-down pinch across the narrow width (EE_Y perp to major_2d, EE_Z along major_2d)."""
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


def _move_and_settle(
    backend: RoboTwinRobotBackend, arm: str, T: np.ndarray, ptol: float = 0.012, rtol: float = 8.0
) -> bool:
    pose = _mat_to_pose(T)
    if not bool(backend.move_to_pose(arm, pose)):
        return False
    backend.settle_to_pose(arm, pose, ptol, rtol, max_steps=50)
    return True


def _scale_pan_from_cloud(pts: np.ndarray, table_z: float) -> tuple[np.ndarray, float, float]:
    """Measure the weighing-pan top plateau center (xy), height (z), and flat-3mm top area (cm^2)."""
    z = pts[:, 2]
    z_hi = float(np.quantile(z, 0.96))
    top_band = pts[z >= z_hi - 0.008]
    if len(top_band) < 30:
        top_band = pts[z >= float(np.quantile(z, 0.75))]
    lo, hi = np.quantile(top_band, [0.05, 0.95], axis=0)
    pan_xy = np.array([0.5 * (float(lo[0]) + float(hi[0])), 0.5 * (float(lo[1]) + float(hi[1]))], dtype=float)
    pan_z = max(float(np.median(top_band[:, 2])), float(table_z) + 0.012)
    # Tight 3mm horizontal slice at the top plateau: large for flat scale pans, small for curved mice/bells/staplers.
    flat_band = pts[z >= z_hi - 0.003]
    if len(flat_band) >= 10:
        tq = np.floor(flat_band[:, :2] / 0.003).astype(np.int64)
        top_area_cm2 = float(len(np.unique(tq, axis=0))) * 0.09
    else:
        top_area_cm2 = 0.0
    return pan_xy, pan_z, top_area_cm2


def _cluster_stats(pts: np.ndarray, table_z: float) -> dict[str, Any] | None:
    if len(pts) < 40:
        return None
    q = np.floor(pts[:, :2] / 0.003).astype(np.int64)
    _, uidx = np.unique(q, axis=0, return_index=True)
    vxy = pts[uidx, :2]
    if len(vxy) < 15:
        return None
    c0 = np.mean(vxy, axis=0)
    cov = np.cov((vxy - c0).T)
    _, evecs = np.linalg.eigh(cov)
    maj, mn = evecs[:, 1].copy(), evecs[:, 0].copy()
    if maj[1] < 0.0:
        maj = -maj
        mn = -mn
    p_maj = (vxy - c0) @ maj
    p_min = (vxy - c0) @ mn
    lo_maj, hi_maj = float(np.percentile(p_maj, 2)), float(np.percentile(p_maj, 98))
    lo_min, hi_min = float(np.percentile(p_min, 2)), float(np.percentile(p_min, 98))
    L = hi_maj - lo_maj
    W = hi_min - lo_min
    H = float(np.percentile(pts[:, 2], 99) - table_z)
    c_box = c0 + 0.5 * (lo_maj + hi_maj) * maj + 0.5 * (lo_min + hi_min) * mn
    pan_xy, pan_z, top_area_cm2 = _scale_pan_from_cloud(pts, table_z)
    x_lo, y_lo = float(np.percentile(pts[:, 0], 2)), float(np.percentile(pts[:, 1], 2))
    x_hi, y_hi = float(np.percentile(pts[:, 0], 98)), float(np.percentile(pts[:, 1], 98))
    return {
        "pts": pts,
        "c_box": c_box,
        "maj": maj,
        "mn": mn,
        "L": L,
        "W": W,
        "H": H,
        "area_cm2": float(len(vxy)) * 0.09,
        "top_area_cm2": top_area_cm2,
        "pan_xy": pan_xy,
        "pan_z": pan_z,
        "bbox_xy": (x_lo, y_lo, x_hi, y_hi),
    }


def _merge_overlapping_clusters(clusters: list[dict[str, Any]], table_z: float) -> list[dict[str, Any]]:
    """Merge clusters that are vertically stacked on the same XY footprint (e.g. raised pan of scale_6)."""
    if len(clusters) <= 1:
        return clusters
    # Union-find over cluster indices
    n = len(clusters)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        xi0, yi0, xi1, yi1 = clusters[i]["bbox_xy"]
        ci = clusters[i]["c_box"]
        for j in range(i + 1, n):
            xj0, yj0, xj1, yj1 = clusters[j]["bbox_xy"]
            cj = clusters[j]["c_box"]
            dist_c = float(np.linalg.norm(ci - cj))
            # Merge if centers are close OR one center lies inside the other's XY bbox (+1.5cm)
            i_in_j = (xj0 - 0.015 <= ci[0] <= xj1 + 0.015) and (yj0 - 0.015 <= ci[1] <= yj1 + 0.015)
            j_in_i = (xi0 - 0.015 <= cj[0] <= xi1 + 0.015) and (yi0 - 0.015 <= cj[1] <= yi1 + 0.015)
            if dist_c <= 0.045 or i_in_j or j_in_i:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[np.ndarray]] = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, []).append(clusters[i]["pts"])

    merged: list[dict[str, Any]] = []
    for pts_list in groups.values():
        pts_all = pts_list[0] if len(pts_list) == 1 else np.concatenate(pts_list, axis=0)
        st = _cluster_stats(pts_all, table_z)
        if st is not None:
            merged.append(st)
    return merged


def _query_vlm_points(
    worker_fn: Any,
    ep_dir: Path,
    label: str,
    prompt: str,
    template: str | None,
    rgb: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray | None:
    prev = PERCEPTION_SPEC.copy()
    try:
        worker = worker_fn()
        PERCEPTION_SPEC.update({
            "object_prompt": prompt,
            "support_prompt": None,
            "object_cad": None,
            "support_cad": None,
            "object_hints": None,
            "support_hints": None,
            "object_template": template,
            "support_template": None,
        })
        rgb_m = np.where(mask[..., None], rgb, 0) if mask is not None else rgb
        depth_m = np.where(mask, depth, 0.0) if mask is not None else depth
        est = UnifiedVisionPerception(ULA_ROOT, ep_dir / label, worker=worker).estimate(
            rgb_m, depth_m, intrinsic, extrinsic
        )
        pts = np.asarray(est.cup_points_world, dtype=float)
        if pts.ndim == 2 and len(pts) >= 30:
            return pts
    except Exception:
        return None
    finally:
        PERCEPTION_SPEC.clear()
        PERCEPTION_SPEC.update(prev)
    return None


def _detect_scale_and_object(
    rgb: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    *,
    worker_fn: Any,
    ep_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], float, dict[str, Any]]:
    """Zero-CAD RGB-D detection of electronic scale (pan plateau) and manipulated object (mouse/stapler/bell)."""
    world, valid = world_points_image(depth, intrinsic, extrinsic)
    table_z = float(visual_table_height(world, valid))

    # Both scale (max H ~62mm) and object (max H ~59mm) sit below table_z + 0.095m,
    # which cleanly excludes robot arms (~200mm) and tall background clutter.
    ws = (
        valid
        & (world[..., 2] > table_z + 0.005)
        & (world[..., 2] < table_z + 0.095)
        & (np.abs(world[..., 0]) <= 0.33)
        & (world[..., 1] >= -0.25)
        & (world[..., 1] <= 0.10)
    )
    raw_masks = split_depth_masks(ws, world, minimum=40, connection_m=0.018)
    raw_clusters = []
    for m in raw_masks:
        st = _cluster_stats(world[m], table_z)
        if st is not None:
            raw_clusters.append(st)
    clusters = _merge_overlapping_clusters(raw_clusters, table_z)

    def _in_spawn(c: dict[str, Any]) -> bool:
        cx, cy = float(c["c_box"][0]), float(c["c_box"][1])
        return 0.008 <= abs(cx) <= 0.295 and -0.235 <= cy <= 0.085

    def _is_scale_cand(c: dict[str, Any]) -> bool:
        return (
            _in_spawn(c)
            and 0.085 <= c["L"] <= 0.185
            and 0.050 <= c["W"] <= 0.145
            and 0.016 <= c["H"] <= 0.075
            and c["area_cm2"] >= 50.0
            and (c["top_area_cm2"] >= 16.0 or c["W"] >= 0.080 or (c["L"] >= 0.130 and c["W"] >= 0.055))
        )

    def _is_obj_cand(c: dict[str, Any]) -> bool:
        return (
            _in_spawn(c)
            and 0.045 <= c["L"] <= 0.140
            and 0.014 <= c["W"] <= 0.078
            and 0.015 <= c["H"] <= 0.075
            and c["area_cm2"] <= 95.0
        )

    scale_cands = [c for c in clusters if _is_scale_cand(c)]
    obj_cands = [c for c in clusters if _is_obj_cand(c)]

    # Build valid same-side pairs (scale, obj) separated by >= 0.11m
    valid_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for sc in scale_cands:
        sc_side = 1.0 if float(sc["pan_xy"][0]) >= 0.0 else -1.0
        for ob in obj_cands:
            if ob is sc:
                continue
            ob_side = 1.0 if float(ob["c_box"][0]) >= 0.0 else -1.0
            if sc_side != ob_side:
                continue
            dist = float(np.linalg.norm(sc["pan_xy"] - ob["c_box"]))
            if dist >= 0.11:
                valid_pairs.append((sc, ob))

    used_vlm_scale = False
    used_vlm_obj = False
    chosen_scale: dict[str, Any] | None = None
    chosen_obj: dict[str, Any] | None = None

    if len(valid_pairs) == 1:
        chosen_scale, chosen_obj = valid_pairs[0]
    else:
        # Disambiguate scale via VLM when multiple pairs or missing candidate
        vlm_sc_pts = _query_vlm_points(
            worker_fn, ep_dir, "perception_scale",
            "electronic scale|digital scale|kitchen scale|weighing scale",
            f"{TEMPLATE}#scale_points_world",
            rgb, depth, intrinsic, extrinsic, mask=ws,
        )
        if vlm_sc_pts is not None:
            used_vlm_scale = True
            vlm_sc_xy, _, _ = _scale_pan_from_cloud(vlm_sc_pts, table_z)
            pool = scale_cands if scale_cands else clusters
            if pool:
                best_sc = min(pool, key=lambda c: float(np.linalg.norm(c["pan_xy"] - vlm_sc_xy)))
                if float(np.linalg.norm(best_sc["pan_xy"] - vlm_sc_xy)) <= 0.08:
                    chosen_scale = best_sc
            if chosen_scale is None:
                chosen_scale = _cluster_stats(vlm_sc_pts, table_z)

        if chosen_scale is None and scale_cands:
            # Prefer scale candidate that forms a valid same-side pair and has largest flat pan / canonical size
            paired_scales = {id(sc) for sc, _ in valid_pairs}
            chosen_scale = min(
                scale_cands,
                key=lambda c: (
                    0 if id(c) in paired_scales else 1,
                    abs(c["L"] - 0.145) + abs(c["W"] - 0.110) - 0.0005 * c["top_area_cm2"],
                ),
            )
        if chosen_scale is None:
            raise RuntimeError("Could not locate electronic scale in workspace")

        # Now pick object on the same side as chosen_scale, separated by >= 0.10m
        sc_side = 1.0 if float(chosen_scale["pan_xy"][0]) >= 0.0 else -1.0
        side_objs = [
            ob for ob in obj_cands
            if ob is not chosen_scale
            and (1.0 if float(ob["c_box"][0]) >= 0.0 else -1.0) == sc_side
            and float(np.linalg.norm(ob["c_box"] - chosen_scale["pan_xy"])) >= 0.10
        ]
        if len(side_objs) == 1:
            chosen_obj = side_objs[0]
        else:
            # Mask out scale region and query VLM for object
            sx0, sy0, sx1, sy1 = chosen_scale["bbox_xy"]
            outside_scale = (
                (world[..., 0] < sx0 - 0.015) | (world[..., 0] > sx1 + 0.015)
                | (world[..., 1] < sy0 - 0.015) | (world[..., 1] > sy1 + 0.015)
            )
            same_side_mask = (world[..., 0] >= 0.0) if sc_side > 0 else (world[..., 0] < 0.0)
            vlm_ob_pts = _query_vlm_points(
                worker_fn, ep_dir, "perception_object",
                "computer mouse|stapler|service bell|desk bell|call bell",
                f"{TEMPLATE}#object_points_world",
                rgb, depth, intrinsic, extrinsic, mask=(ws & outside_scale & same_side_mask),
            )
            if vlm_ob_pts is not None:
                used_vlm_obj = True
                vlm_ob_xy = np.median(vlm_ob_pts[:, :2], axis=0)
                pool = side_objs if side_objs else [c for c in clusters if c is not chosen_scale]
                if pool:
                    best_ob = min(pool, key=lambda c: float(np.linalg.norm(c["c_box"] - vlm_ob_xy)))
                    if float(np.linalg.norm(best_ob["c_box"] - vlm_ob_xy)) <= 0.07:
                        chosen_obj = best_ob
                if chosen_obj is None:
                    chosen_obj = _cluster_stats(vlm_ob_pts, table_z)
            if chosen_obj is None and side_objs:
                chosen_obj = min(
                    side_objs,
                    key=lambda c: float(np.linalg.norm(c["c_box"] - chosen_scale["pan_xy"])),
                )
            if chosen_obj is None:
                raise RuntimeError("Could not locate manipulated object in workspace")

    audit = {
        "table_z": round(table_z, 4),
        "n_clusters": len(clusters),
        "n_valid_pairs": len(valid_pairs),
        "used_vlm_scale": used_vlm_scale,
        "used_vlm_obj": used_vlm_obj,
        "scale_pan_xyz": [
            round(float(chosen_scale["pan_xy"][0]), 4),
            round(float(chosen_scale["pan_xy"][1]), 4),
            round(float(chosen_scale["pan_z"]), 4),
        ],
        "scale_LWH_mm": [
            round(chosen_scale["L"] * 1000.0, 1),
            round(chosen_scale["W"] * 1000.0, 1),
            round(chosen_scale["H"] * 1000.0, 1),
        ],
        "obj_xy": [round(float(chosen_obj["c_box"][0]), 4), round(float(chosen_obj["c_box"][1]), 4)],
        "obj_LWH_mm": [
            round(chosen_obj["L"] * 1000.0, 1),
            round(chosen_obj["W"] * 1000.0, 1),
            round(chosen_obj["H"] * 1000.0, 1),
        ],
    }
    return chosen_scale, chosen_obj, table_z, audit


def run_place_object_scale_compiled_episodes(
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
    from envs.place_object_scale import place_object_scale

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
        object_prompt="computer mouse|stapler|service bell|desk bell|call bell",
        target_prompt="electronic scale|digital scale|kitchen scale|weighing scale",
        max_vla_steps=max(400, pickup_steps + 200),
    )
    cfg = mod.task_config(fake_args)
    cfg["need_plan"] = True
    cfg["render_freq"] = 0
    cfg["save_data"] = False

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
                task = place_object_scale()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(f"[place_object_scale] ep={ep_idx} seed={ep_seed} UnStableError ({exc}), skipping seed", flush=True)
                    try:
                        task.close_env(clear_cache=True)
                    except Exception:
                        pass
                    ep_seed += 1
                    if ep_seed > seed + episodes + 120:
                        raise

            ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            obj_name = getattr(task, "selected_modelname", None)
            obj_id = int(getattr(task, "selected_model_id", -1))
            scale_id = int(getattr(task, "scale_id", -1))
            chosen_arm = "left"
            perc_audit: dict[str, Any] = {}
            overall_ok = True
            fail_stage = None
            fail_reason = None
            try:
                task.step_lim = max(450, pickup_steps + 250)
                if not task.get_instruction():
                    task.set_instruction(INSTRUCTION)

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

                        scale_info, obj_info, table_z, audit = _detect_scale_and_object(
                            rgb, depth, intr, ext, worker_fn=_get_worker, ep_dir=ep_dir
                        )
                        perc_audit.update(audit)

                        ox, oy = float(obj_info["c_box"][0]), float(obj_info["c_box"][1])
                        maj = np.asarray(obj_info["maj"], dtype=float)
                        h_obj = float(obj_info["H"])
                        px, py = float(scale_info["pan_xy"][0]), float(scale_info["pan_xy"][1])
                        pan_z = float(scale_info["pan_z"])

                        chosen_arm = "right" if ox > 0.0 else "left"
                        backend = RoboTwinRobotBackend(task)

                        # Grip height above object bottom: ~42% of height, capped at 24mm so dome bells
                        # are gripped around their lower body rather than near the top button.
                        grip_h = max(0.010, min(0.42 * h_obj, 0.024))
                        z_grasp = table_z + grip_h + 0.142
                        z_lift = max(z_grasp + 0.11, pan_z + h_obj + 0.142 + 0.05)
                        z_place = pan_z + grip_h + 0.142 + 0.008

                        # 1) Geometric top-down grasp across narrow width (try flip=False then flip=True)
                        grasped = False
                        best_flip = False
                        used_maj = maj
                        for z_offset in (0.0, -0.005):
                            z_try = z_grasp + z_offset
                            for flip in (False, True):
                                T_pre = _topdown_ee_matrix(ox, oy, z_try + 0.075, maj, flip_y=flip)
                                T_gr = _topdown_ee_matrix(ox, oy, z_try, maj, flip_y=flip)
                                backend.set_gripper(chosen_arm, 1.0)
                                if not _move_and_settle(backend, chosen_arm, T_pre, 0.015, 10.0):
                                    continue
                                if not _move_and_settle(backend, chosen_arm, T_gr, 0.008, 6.0):
                                    continue
                                backend.set_gripper(chosen_arm, 0.0)
                                for _ in range(10):
                                    task.scene.step()
                                opening = float(measured_gripper_opening(task.robot, chosen_arm))
                                if opening > 0.010:
                                    grasped = True
                                    best_flip = flip
                                    used_maj = maj
                                    z_grasp = z_try
                                    break
                                # Re-open and lift slightly before retry
                                backend.set_gripper(chosen_arm, 1.0)
                                _move_and_settle(backend, chosen_arm, T_pre, 0.020, 12.0)
                            if grasped:
                                break

                        if not grasped:
                            overall_ok, fail_stage, fail_reason = False, "object_grasp", "geometric_grasp_failed"
                        else:
                            # 2) Lift cleanly above scale
                            T_lift = _topdown_ee_matrix(ox, oy, z_lift, used_maj, flip_y=best_flip)
                            _move_and_settle(backend, chosen_arm, T_lift, 0.020, 12.0)

                            # 3) Place on scale weighing pan center (orientation is free; try yaw offsets if IK needs)
                            placed = False
                            for yaw_deg in (0.0, 45.0, -45.0, 90.0, -90.0, 180.0):
                                rad = np.deg2rad(yaw_deg)
                                c, s = float(np.cos(rad)), float(np.sin(rad))
                                rot_maj = np.array([c * used_maj[0] - s * used_maj[1], s * used_maj[0] + c * used_maj[1]])
                                T_pre_p = _topdown_ee_matrix(px, py, max(z_place + 0.065, z_lift - 0.02), rot_maj, flip_y=best_flip)
                                T_place = _topdown_ee_matrix(px, py, z_place, rot_maj, flip_y=best_flip)
                                if not _move_and_settle(backend, chosen_arm, T_pre_p, 0.015, 10.0):
                                    continue
                                if not _move_and_settle(backend, chosen_arm, T_place, 0.008, 6.0):
                                    continue
                                backend.set_gripper(chosen_arm, 1.0)
                                for _ in range(14):
                                    task.scene.step()
                                T_ret = _topdown_ee_matrix(px, py, z_place + 0.085, rot_maj, flip_y=best_flip)
                                _move_and_settle(backend, chosen_arm, T_ret, 0.025, 15.0)
                                placed = True
                                break
                            if not placed:
                                overall_ok, fail_stage, fail_reason = False, "object_place", "scale_place_plan_failed"
                    except Exception as exc:
                        overall_ok = False
                        fail_stage = fail_stage or "runtime"
                        fail_reason = f"{type(exc).__name__}:{exc}"
                    mod.snapshot(task, ep_dir, "final")

                task_success = bool(task.check_success())
                op = np.asarray(task.object.get_pose().p, dtype=float)
                sp = np.asarray(task.scale.get_functional_point(0), dtype=float)
                xy_dist_m = float(np.linalg.norm(op[:2] - sp[:2]))
                final_eval = {
                    "official_success": task_success,
                    "xy_dist_m": round(xy_dist_m, 4),
                    "obj_z": round(float(op[2]), 4),
                    "scale_fp0_z": round(float(sp[2]), 4),
                }
                row = {
                    "episode": ep_idx,
                    "seed": ep_seed,
                    "object_name": obj_name,
                    "object_id": obj_id,
                    "scale_id": scale_id,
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
                        "task": plan.task,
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
                    f"[place_object_scale] ep={ep_idx} seed={ep_seed} obj={obj_name}_{obj_id} scale={scale_id} "
                    f"arm={chosen_arm} ok={task_success} xy={xy_dist_m*1000:.1f}mm "
                    f"oz={op[2]:.3f} sz={sp[2]:.3f} vlm=({perc_audit.get('used_vlm_scale')},{perc_audit.get('used_vlm_obj')}) "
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

    completed = sum(1 for r in rows if r["task_success"] is True)
    summary = {
        "task": "place_object_scale",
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
