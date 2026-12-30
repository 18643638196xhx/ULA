"""Live RoboTwin runner for compiled place_a2b_left rules (RGB-D clusters + GroundingDINO instruction matching, zero CAD, zero truth)."""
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
from adapters.rule_compiler import CompiledRulePlan
from adapters.runtime_frame_calibration import FrameCalibration

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"

# Natural GroundingDINO prompt expansions for the 12 place_a2b object categories
_PROMPT_EXPANSIONS: dict[str, str] = {
    "mouse": "computer mouse . mouse .",
    "stapler": "stapler .",
    "bell": "desk bell . service bell . call bell . bell .",
    "toycar": "toy car . small car . car .",
    "toy car": "toy car . small car . car .",
    "rubikscube": "rubik cube . colorful cube . puzzle cube .",
    "rubik's cube": "rubik cube . colorful cube . puzzle cube .",
    "bread": "bread . toast . loaf of bread . baguette . bun . pastry .",
    "phone": "smartphone . mobile phone . cell phone .",
    "playingcards": "playing cards . deck of cards . card box .",
    "playing cards": "playing cards . deck of cards . card box .",
    "woodenblock": "wooden block . wood block . wooden cube .",
    "wooden block": "wooden block . wood block . wooden cube .",
    "tea-box": "tea box . tea carton . carton .",
    "tea box": "tea box . tea carton . carton .",
    "coffee-box": "coffee box . coffee carton . carton .",
    "coffee box": "coffee box . coffee carton . carton .",
    "soap": "bar of soap . soap .",
}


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


def _raw_object_description(modelname: str, model_id: int) -> str:
    desc_path = ROBOTWIN_ROOT / f"description/objects_description/{modelname}/base{model_id}.json"
    if desc_path.is_file():
        try:
            raw = str(json.loads(desc_path.read_text(encoding="utf-8")).get("raw_description", "")).strip()
            if raw:
                return raw
        except Exception:
            pass
    # Fallback: strip numeric prefix (e.g. "047_mouse" -> "mouse")
    return modelname.split("_", 1)[-1]


def _parse_instruction_ab(instruction: str) -> tuple[str, str]:
    """Parse object A and reference object B names from task instruction (left or right)."""
    text = instruction.strip().rstrip(".!?")
    patterns = [
        r"(?:place|put|move|set|position|shift|adjust)\s+(?:the\s+)?(.+?)\s+(?:on\s+the\s+(?:left|right)\s+of|to\s+the\s+(?:left|right)\s+of|on\s+(?:left|right)\s+of|to\s+(?:left|right)\s+of|(?:left|right)\s+of)\s+(?:the\s+)?(.+)$",
        r"(?:grab|pick\s+up)\s+(?:the\s+)?(.+?)\s+(?:using\s+\w+\s+arm\s+)?and\s+(?:place|put|move|set|position)\s+(?:it\s+)?(?:on\s+the\s+(?:left|right)\s+of|to\s+the\s+(?:left|right)\s+of|(?:left|right)\s+of)\s+(?:the\s+)?(.+)$",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            a = re.sub(r"^(?:the|a|an)\s+", "", m.group(1).strip(), flags=re.IGNORECASE)
            b = re.sub(r"^(?:the|a|an)\s+", "", m.group(2).strip(), flags=re.IGNORECASE)
            b = re.sub(r"\s+using\s+.*$", "", b, flags=re.IGNORECASE).strip()
            if a and b:
                return a, b
    raise ValueError(f"Cannot parse A and B from instruction: {instruction!r}")


def _expand_prompt(name: str) -> str:
    key = name.strip().lower()
    if key in _PROMPT_EXPANSIONS:
        return _PROMPT_EXPANSIONS[key]
    clean = key.replace("-", " ").replace("_", " ")
    return f"{clean} ."


def _cluster_stats(mask: np.ndarray, world: np.ndarray, table_z: float) -> dict[str, Any] | None:
    pts = world[mask]
    if len(pts) < 30:
        return None
    q = np.floor(pts[:, :2] / 0.003).astype(np.int64)
    _, uidx = np.unique(q, axis=0, return_index=True)
    vxy = pts[uidx, :2]
    if len(vxy) < 12:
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
    ys, xs = np.nonzero(mask)
    px_box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
    x_lo, y_lo = float(np.percentile(pts[:, 0], 2)), float(np.percentile(pts[:, 1], 2))
    x_hi, y_hi = float(np.percentile(pts[:, 0], 98)), float(np.percentile(pts[:, 1], 98))
    return {
        "mask": mask,
        "pts": pts,
        "c_box": c_box,
        "maj": maj,
        "mn": mn,
        "L": L,
        "W": W,
        "H": H,
        "area_cm2": float(len(vxy)) * 0.09,
        "px_box": px_box,
        "bbox_xy": (x_lo, y_lo, x_hi, y_hi),
    }


def _merge_overlapping_clusters(clusters: list[dict[str, Any]], world: np.ndarray, table_z: float) -> list[dict[str, Any]]:
    if len(clusters) <= 1:
        return clusters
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
            i_in_j = (xj0 - 0.012 <= ci[0] <= xj1 + 0.012) and (yj0 - 0.012 <= ci[1] <= yj1 + 0.012)
            j_in_i = (xi0 - 0.012 <= cj[0] <= xi1 + 0.012) and (yi0 - 0.012 <= cj[1] <= yi1 + 0.012)
            if dist_c <= 0.038 or i_in_j or j_in_i:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[np.ndarray]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(clusters[i]["mask"])

    merged: list[dict[str, Any]] = []
    for masks in groups.values():
        m = masks[0]
        for extra in masks[1:]:
            m = m | extra
        st = _cluster_stats(m, world, table_z)
        if st is not None:
            merged.append(st)
    return merged


def _box_iou(a: list[float], b: list[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _det_cluster_affinity(dets: list[dict[str, Any]], cluster: dict[str, Any]) -> float:
    """Compute best GroundingDINO affinity between a prompt's detections and a depth cluster."""
    if not dets:
        return 0.0
    cbox = cluster["px_box"]
    ys, xs = np.nonzero(cluster["mask"])
    n_px = max(len(xs), 1)
    best = 0.0
    for d in dets:
        bx0, by0, bx1, by1 = d["box_xyxy"]
        score = float(d["score"])
        iou = _box_iou(d["box_xyxy"], cbox)
        in_box = (xs >= bx0) & (xs <= bx1) & (ys >= by0) & (ys <= by1)
        mask_cov = float(np.sum(in_box)) / n_px
        # Penalize huge background boxes that swallow multiple objects
        b_area = max(1.0, (bx1 - bx0) * (by1 - by0))
        c_area = max(1.0, (cbox[2] - cbox[0]) * (cbox[3] - cbox[1]))
        size_ratio = min(c_area / b_area, b_area / c_area)
        aff = score * (0.55 * iou + 0.30 * mask_cov * size_ratio + 0.15 * mask_cov)
        if aff > best:
            best = aff
    return best


def _detect_a_and_b(
    rgb: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    instruction: str,
    *,
    gdino: GDinoClient,
    side: str = "left",
) -> tuple[dict[str, Any], dict[str, Any], float, dict[str, Any]]:
    """Zero-CAD RGB-D clustering + GroundingDINO joint matching for object A and reference B."""
    name_a, name_b = _parse_instruction_ab(instruction)
    prompt_a = _expand_prompt(name_a)
    prompt_b = _expand_prompt(name_b)

    world, valid = world_points_image(depth, intrinsic, extrinsic)
    table_z = float(visual_table_height(world, valid))

    ws = (
        valid
        & (world[..., 2] > table_z + 0.004)
        & (world[..., 2] < table_z + 0.165)
        & (np.abs(world[..., 0]) <= 0.30)
        & (world[..., 1] >= -0.24)
        & (world[..., 1] <= 0.06)
    )
    raw_masks = split_depth_masks(ws, world, minimum=30, connection_m=0.018)
    raw_clusters = []
    for m in raw_masks:
        st = _cluster_stats(m, world, table_z)
        if st is not None:
            raw_clusters.append(st)
    all_clusters = _merge_overlapping_clusters(raw_clusters, world, table_z)

    # Filter to plausible tabletop manipulation objects inside spawn workspace
    cands = [
        c for c in all_clusters
        if abs(float(c["c_box"][0])) <= 0.275
        and -0.235 <= float(c["c_box"][1]) <= 0.045
        and 0.025 <= c["L"] <= 0.220
        and 0.012 <= c["W"] <= 0.160
        and 0.007 <= c["H"] <= 0.160
    ]
    if len(cands) < 2:
        cands = all_clusters
    if len(cands) < 2:
        raise RuntimeError(f"Expected >= 2 tabletop clusters, found {len(cands)}")

    dets_a, dets_b = gdino.detect(rgb, [prompt_a, prompt_b], box_threshold=0.14, text_threshold=0.12)
    scores_a = [_det_cluster_affinity(dets_a, c) for c in cands]
    scores_b = [_det_cluster_affinity(dets_b, c) for c in cands]

    def _pair_in_task_layout(ca: dict[str, Any], cb: dict[str, Any]) -> bool:
        ax, ay = float(ca["c_box"][0]), float(ca["c_box"][1])
        bx, by = float(cb["c_box"][0]), float(cb["c_box"][1])
        dist = float(np.hypot(ax - bx, ay - by))
        if abs(ay - by) < 0.075:
            return False
        if side == "left":
            if ax > 0.0 and not (0.14 <= bx <= 0.265):
                return False
            if ax <= 0.0 and not (-0.13 <= bx <= 0.13):
                return False
            if dist < 0.18 and ax <= bx:
                return False
        else:
            if ax > 0.0 and not (-0.13 <= bx <= 0.13):
                return False
            if ax <= 0.0 and not (-0.265 <= bx <= -0.14):
                return False
            if dist < 0.18 and ax >= bx:
                return False
        return True

    best_pair = None
    best_val = -1e9
    for strict_layout in (True, False):
        for i, ca in enumerate(cands):
            ax, ay = float(ca["c_box"][0]), float(ca["c_box"][1])
            for j, cb in enumerate(cands):
                if i == j:
                    continue
                bx, by = float(cb["c_box"][0]), float(cb["c_box"][1])
                dist = float(np.hypot(ax - bx, ay - by))
                if dist < 0.085:
                    continue
                if strict_layout and not _pair_in_task_layout(ca, cb):
                    continue
                val = scores_a[i] + scores_b[j]
                if val > best_val:
                    best_val = val
                    best_pair = (i, j)
        if best_pair is not None:
            break

    if best_pair is None:
        raise RuntimeError("No valid (A, B) cluster pair found")

    ia, ib = best_pair
    ca, cb = cands[ia], cands[ib]
    audit = {
        "instruction": instruction,
        "parsed_ab": [name_a, name_b],
        "prompts_ab": [prompt_a, prompt_b],
        "n_cands": len(cands),
        "score_a": round(scores_a[ia], 4),
        "score_b": round(scores_b[ib], 4),
        "a_xy": [round(float(ca["c_box"][0]), 4), round(float(ca["c_box"][1]), 4)],
        "a_LWH_mm": [round(ca["L"] * 1000, 1), round(ca["W"] * 1000, 1), round(ca["H"] * 1000, 1)],
        "b_xy": [round(float(cb["c_box"][0]), 4), round(float(cb["c_box"][1]), 4)],
        "b_LWH_mm": [round(cb["L"] * 1000, 1), round(cb["W"] * 1000, 1), round(cb["H"] * 1000, 1)],
    }
    return ca, cb, table_z, audit


def run_place_a2b_compiled_episodes(
    plan: CompiledRulePlan,
    calibration: FrameCalibration,
    *,
    side: str = "left",
    output_dir: Path,
    task_config_name: str = "demo_clean",
    episodes: int = 1,
    seed: int = 0,
    pickup_steps: int = 160,
    worldla_model_dir: Path = DEFAULT_WORLDLA_MODEL_DIR,
    worldla_asset_checkpoint: Path = DEFAULT_WORLDLA_ASSET_CKPT,
    right_plan: CompiledRulePlan | None = None,
) -> dict[str, Any]:
    if side not in ("left", "right"):
        raise ValueError(f"Unsupported side: {side}")
    task_name = f"place_a2b_{side}"
    sign = -1.0 if side == "left" else 1.0
    output_dir = Path(output_dir).resolve()
    old_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    mod = _load_pillbottle_script()
    if side == "left":
        from envs.place_a2b_left import place_a2b_left as task_cls
    else:
        from envs.place_a2b_right import place_a2b_right as task_cls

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
        instruction=f"Place object A on the {side} of object B.",
        object_prompt="object",
        target_prompt="target object",
        max_vla_steps=max(450, pickup_steps + 250),
    )
    cfg = mod.task_config(fake_args)
    cfg["need_plan"] = True
    cfg["render_freq"] = 0
    cfg["save_data"] = False

    gdino = GDinoClient(ROBOTWIN_ROOT)
    rows: list[dict[str, Any]] = []
    next_seed = seed
    try:
        for ep_idx in range(episodes):
            t0 = time.perf_counter()
            ep_seed = next_seed
            while True:
                task = task_cls()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(f"[{task_name}] ep={ep_idx} seed={ep_seed} UnStableError ({exc}), skipping seed", flush=True)
                    try:
                        task.close_env(clear_cache=True)
                    except Exception:
                        pass
                    ep_seed += 1
                    if ep_seed > seed + episodes + 120:
                        raise

            ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            obj_a_name = str(getattr(task, "selected_modelname_A", ""))
            obj_a_id = int(getattr(task, "selected_model_id_A", -1))
            obj_b_name = str(getattr(task, "selected_modelname_B", ""))
            obj_b_id = int(getattr(task, "selected_model_id_B", -1))
            chosen_arm = "left"
            perc_audit: dict[str, Any] = {}
            overall_ok = True
            fail_stage = None
            fail_reason = None

            try:
                task.step_lim = max(450, pickup_steps + 250)
                # Harness sets the episode language instruction (standard RoboTwin eval protocol)
                desc_a = _raw_object_description(obj_a_name, obj_a_id)
                desc_b = _raw_object_description(obj_b_name, obj_b_id)
                task.set_instruction(f"Place the {desc_a} on the {side} of the {desc_b}.")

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

                        ca, cb, table_z, audit = _detect_a_and_b(
                            rgb, depth, intr, ext, task.get_instruction(), gdino=gdino, side=side
                        )
                        perc_audit.update(audit)

                        ax, ay = float(ca["c_box"][0]), float(ca["c_box"][1])
                        bx, by = float(cb["c_box"][0]), float(cb["c_box"][1])
                        maj = np.asarray(ca["maj"], dtype=float)
                        h_a, h_b = float(ca["H"]), float(cb["H"])

                        chosen_arm = "right" if ax > 0.0 else "left"
                        backend = RoboTwinRobotBackend(task)

                        # Grip height adapted from flat objects (cards/phone/soap) and domed buns to tall boxes
                        if h_a <= 0.025:
                            grip_h = max(0.005, 0.32 * h_a)
                        else:
                            grip_h = max(0.008, min(0.32 * h_a, 0.034))
                        z_grasp = table_z + grip_h + 0.142
                        z_lift = max(z_grasp + 0.11, table_z + max(h_a, h_b) + 0.142 + 0.05)

                        # 1) Geometric top-down grasp across narrow width of A
                        grasped = False
                        best_flip = False
                        for z_off in (0.0, -0.005):
                            z_try = max(table_z + 0.145, z_grasp + z_off)
                            for flip in (False, True):
                                T_pre = _topdown_ee_matrix(ax, ay, z_try + 0.08, maj, flip_y=flip)
                                T_gr = _topdown_ee_matrix(ax, ay, z_try, maj, flip_y=flip)
                                backend.set_gripper(chosen_arm, 1.0)
                                if not _move_and_settle(backend, chosen_arm, T_pre, 0.015, 10.0):
                                    continue
                                if not _move_and_settle(backend, chosen_arm, T_gr, 0.008, 6.0):
                                    continue
                                backend.set_gripper(chosen_arm, 0.0)
                                for _ in range(10):
                                    task.scene.step()
                                opening = float(measured_gripper_opening(task.robot, chosen_arm))
                                if opening > 0.007:
                                    grasped = True
                                    best_flip = flip
                                    z_grasp = z_try
                                    break
                                backend.set_gripper(chosen_arm, 1.0)
                                _move_and_settle(backend, chosen_arm, T_pre, 0.020, 12.0)
                            if grasped:
                                break

                        if not grasped:
                            overall_ok, fail_stage, fail_reason = False, "object_grasp", "geometric_grasp_failed"
                        else:
                            # 2) Lift cleanly
                            T_lift = _topdown_ee_matrix(ax, ay, z_lift, maj, flip_y=best_flip)
                            _move_and_settle(backend, chosen_arm, T_lift, 0.020, 12.0)

                            # 3) Place A to the left/right of B (dx = ±0.13m, dy = 0; fallback to lower pre-place / ±2.5cm dy if IK needs)
                            z_place = z_grasp + 0.003
                            z_pre_hi = max(z_place + 0.075, z_lift - 0.02)
                            z_pre_lo = z_place + 0.065
                            placed = False
                            for z_pre_try, dy_offs in ((z_pre_hi, (0.0,)), (z_pre_lo, (0.0, -0.025, 0.025))):
                                for dy_off in dy_offs:
                                    for dx_mag in (0.13, 0.145, 0.115):
                                        tx, ty = bx + sign * dx_mag, by + dy_off
                                        for yaw_deg in (0.0, 45.0, -45.0, 90.0, -90.0, 180.0):
                                            rad = np.deg2rad(yaw_deg)
                                            c, s = float(np.cos(rad)), float(np.sin(rad))
                                            rot_maj = np.array([c * maj[0] - s * maj[1], s * maj[0] + c * maj[1]])
                                            T_pre_p = _topdown_ee_matrix(tx, ty, z_pre_try, rot_maj, flip_y=best_flip)
                                            T_place = _topdown_ee_matrix(tx, ty, z_place, rot_maj, flip_y=best_flip)
                                            if not _move_and_settle(backend, chosen_arm, T_pre_p, 0.015, 10.0):
                                                continue
                                            if not _move_and_settle(backend, chosen_arm, T_place, 0.008, 6.0):
                                                continue
                                            backend.set_gripper(chosen_arm, 1.0)
                                            for _ in range(14):
                                                task.scene.step()
                                            T_ret = _topdown_ee_matrix(tx, ty, z_place + 0.085, rot_maj, flip_y=best_flip)
                                            _move_and_settle(backend, chosen_arm, T_ret, 0.025, 15.0)
                                            placed = True
                                            break
                                        if placed:
                                            break
                                    if placed:
                                        break
                                if placed:
                                    break
                            if not placed:
                                overall_ok, fail_stage, fail_reason = False, "object_place", f"{side}_place_plan_failed"
                    except Exception as exc:
                        overall_ok = False
                        fail_stage = fail_stage or "runtime"
                        fail_reason = f"{type(exc).__name__}:{exc}"
                    mod.snapshot(task, ep_dir, "final")

                task_success = bool(task.check_success())
                pa = np.asarray(task.object.get_pose().p, dtype=float)
                pb = np.asarray(task.target_object.get_pose().p, dtype=float)
                dist_ab = float(np.linalg.norm(pa[:2] - pb[:2]))
                dx_ab = float(pa[0] - pb[0])
                dy_ab = float(pa[1] - pb[1])
                final_eval = {
                    "official_success": task_success,
                    "dist_m": round(dist_ab, 4),
                    "dx_m": round(dx_ab, 4),
                    "dy_m": round(dy_ab, 4),
                }
                row = {
                    "episode": ep_idx,
                    "seed": ep_seed,
                    "object_a": f"{obj_a_name}_{obj_a_id}",
                    "object_b": f"{obj_b_name}_{obj_b_id}",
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
                    f"[{task_name}] ep={ep_idx} seed={ep_seed} A={obj_a_name}_{obj_a_id} B={obj_b_name}_{obj_b_id} "
                    f"arm={chosen_arm} ok={task_success} dist={dist_ab*1000:.1f}mm dx={dx_ab*1000:+.1f}mm dy={dy_ab*1000:+.1f}mm "
                    f"scores=({perc_audit.get('score_a')},{perc_audit.get('score_b')}) fail={fail_reason} ({row['elapsed_s']}s)",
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
        gdino.close()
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


def run_place_a2b_left_compiled_episodes(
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
    return run_place_a2b_compiled_episodes(
        plan, calibration, side="left", output_dir=output_dir,
        task_config_name=task_config_name, episodes=episodes, seed=seed,
        pickup_steps=pickup_steps, worldla_model_dir=worldla_model_dir,
        worldla_asset_checkpoint=worldla_asset_checkpoint, right_plan=right_plan,
    )
