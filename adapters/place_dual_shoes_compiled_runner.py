"""Live RoboTwin runner for compiled place_dual_shoes rules (zero CAD, zero runtime truth)."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import torch

from adapters.cup_target_focus import visual_table_height
from adapters.handover.initial_depth import split_depth_masks
from adapters.pillbottle_compiled_runner import (
    DEFAULT_WORLDLA_ASSET_CKPT,
    DEFAULT_WORLDLA_MODEL_DIR,
    _closure_attachment_for_arm,
    _load_pillbottle_script,
    _rollout_worldla_grasp,
)
from adapters.place_shoe_compiled_runner import (
    _canonical_shoe_rotation,
    _outcome,
    _rgbd,
    refine_inhand_shoe_from_rgbd,
)
from adapters.primitive_executors import (
    RuntimeContext,
    _move_arm_to_recorded_ee_goal,
    execute_stage,
)
from adapters.rule_compiler import CompiledRulePlan
from adapters.rule_runtime import CompiledRuleRunner, RoboTwinRobotBackend
from adapters.runtime_frame_calibration import FrameCalibration
from adapters.unified_perception import (
    PERCEPTION_SPEC,
    UnifiedPerceptionWorker,
    UnifiedVisionPerception,
)
from adapters.worldla import WorldLA

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_DUAL_SHOES_INSTRUCTION = "Put two shoes, tips to the left, into the shoebox."
DEFAULT_DUAL_SHOES_TEMPLATE = ULA_ROOT / "derived/pointcloud_templates/place_dual_shoes/template.npz"


_TEMPLATE_SHOE_CACHE: dict[str, Any] = {}


def _shape_norm_shoe(pts: np.ndarray) -> np.ndarray:
    q = np.asarray(pts, dtype=float).copy()
    sx = max(float(np.quantile(q[:, 0], 0.98) - np.quantile(q[:, 0], 0.02)), 0.05)
    sy = max(float(np.quantile(q[:, 1], 0.98) - np.quantile(q[:, 1], 0.02)), 0.03)
    sz = max(float(np.quantile(q[:, 2], 0.98)), 0.02)
    q[:, 0] /= sx
    q[:, 1] /= sy
    q[:, 2] /= sz
    return q


def _vox_pca_axis(xy: np.ndarray, vox: float = 0.006) -> np.ndarray:
    """XY-voxelized PCA major axis to eliminate camera-viewpoint point-density bias."""
    keys = np.round(xy / vox).astype(int)
    _, idx = np.unique(keys, axis=0, return_index=True)
    uxy = xy[idx] if len(idx) >= 12 else xy
    d = uxy - np.mean(uxy, axis=0)
    _, eigvecs = np.linalg.eigh(np.cov(d.T))
    return eigvecs[:, 1]


def _get_shoe_template_tree():
    if "tree" in _TEMPLATE_SHOE_CACHE:
        return _TEMPLATE_SHOE_CACHE["pts"], _TEMPLATE_SHOE_CACHE["tree"]
    if not DEFAULT_DUAL_SHOES_TEMPLATE.exists():
        return None, None
    data = np.load(DEFAULT_DUAL_SHOES_TEMPLATE)
    tpl = np.asarray(data["left_shoe_points_world"], dtype=float)
    xy = tpl[:, :2]
    lo, hi = np.quantile(xy, [0.02, 0.98], axis=0)
    p = tpl.copy()
    p[:, :2] -= 0.5 * (lo + hi)
    p[:, 2] -= float(np.quantile(p[:, 2], 0.02))
    u = _vox_pca_axis(p[:, :2])
    yaw = float(np.arctan2(u[1], u[0]))
    c, s = float(np.cos(-yaw)), float(np.sin(-yaw))
    p = p @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float).T
    if float(np.mean(p[p[:, 2] >= float(np.quantile(p[:, 2], 0.70)), 0])) < 0.0:
        p[:, :2] = -p[:, :2]
    keys = np.round(p[:, :2] / 0.006).astype(int)
    uk, inv = np.unique(keys, axis=0, return_inverse=True)
    vp = np.empty((len(uk), 3), dtype=float)
    for i in range(len(uk)):
        sub = p[inv == i]
        vp[i, 0] = float(np.mean(sub[:, 0]))
        vp[i, 1] = float(np.mean(sub[:, 1]))
        vp[i, 2] = float(np.max(sub[:, 2]))
    p_norm = _shape_norm_shoe(vp)
    tree = cKDTree(p_norm)
    _TEMPLATE_SHOE_CACHE["pts"] = p_norm
    _TEMPLATE_SHOE_CACHE["tree"] = tree
    return p_norm, tree


def _canonical_shoe_rotation_dual(pts: np.ndarray) -> np.ndarray:
    """3D geometric canonical Z-rotation using 6mm XY-voxelized PCA + top-surface height-map half-difference."""
    pts = np.asarray(pts, dtype=float)
    xy = pts[:, :2]
    lo, hi = np.quantile(xy, [0.02, 0.98], axis=0)
    c_xy = 0.5 * (lo + hi)
    u = _vox_pca_axis(xy)
    yaw0 = float(np.arctan2(u[1], u[0]))
    c0, s0 = float(np.cos(-yaw0)), float(np.sin(-yaw0))
    R0 = np.array([[c0, -s0, 0.0], [s0, c0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    p = pts.copy()
    p[:, :2] -= c_xy
    p[:, 2] -= float(np.quantile(p[:, 2], 0.02))
    p = p @ R0.T

    # Build uniform 6mm XY top-surface height map (max Z per cell) to eliminate camera density bias.
    keys = np.round(p[:, :2] / 0.006).astype(int)
    uk, inv = np.unique(keys, axis=0, return_inverse=True)
    if len(uk) >= 12:
        vp = np.empty((len(uk), 3), dtype=float)
        for i in range(len(uk)):
            sub = p[inv == i]
            vp[i, 0] = float(np.mean(sub[:, 0]))
            vp[i, 1] = float(np.mean(sub[:, 1]))
            vp[i, 2] = float(np.max(sub[:, 2]))
        s = vp[:, 0]
        z = vp[:, 2]
    else:
        s = p[:, 0]
        z = p[:, 2]

    L = max(float(np.quantile(s, 0.98) - np.quantile(s, 0.02)), 0.05)
    pos = s > 0.10 * L
    neg = s < -0.10 * L
    if np.any(pos) and np.any(neg):
        val = float(np.mean(z[pos]) - np.mean(z[neg]))
        if abs(val) < 0.003:
            val = float(np.mean(s * (z - float(np.mean(z)))))
    else:
        val = float(np.mean(s[z >= float(np.quantile(z, 0.70))]))
    if val < 0.0:
        u = -u
        if len(uk) >= 12:
            vp[:, :2] = -vp[:, :2]

    # High-confidence 0-vs-180 voxelized template Chamfer check (avoids density-induced false flips)
    tpl_pts, tpl_tree = _get_shoe_template_tree()
    if tpl_tree is not None and len(uk) >= 20:
        p0_n = _shape_norm_shoe(vp)
        p180_n = p0_n.copy()
        p180_n[:, :2] = -p180_n[:, :2]
        d0 = float(np.mean(tpl_tree.query(p0_n, k=1)[0]) + np.mean(cKDTree(p0_n).query(tpl_pts, k=1)[0]))
        d180 = float(np.mean(tpl_tree.query(p180_n, k=1)[0]) + np.mean(cKDTree(p180_n).query(tpl_pts, k=1)[0]))
        if d0 - d180 > 0.08:
            print(f"[place_dual_shoes] vox template 180-deg flip applied (c0={d0:.4f}, c180={d180:.4f})", flush=True)
            u = -u

    yaw = float(np.arctan2(u[1], u[0]))
    c, sn = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


class PlaceDualShoesEpisode:
    def __init__(self, task, calibration, policy, worker, output, pickup_steps, policy_guard):
        self.task = task
        self.policy = policy
        self.worker = worker
        self.output = output
        self.pickup_steps = int(pickup_steps)
        self.policy_guard = policy_guard
        self.poses: dict[str, np.ndarray] = {}
        self.clouds: dict[str, np.ndarray] = {}
        self.ctx = RuntimeContext(
            robot_backend=RoboTwinRobotBackend(task),
            calibration=calibration,
            perception_fn=lambda name, _reason: self.poses.get(name),
            object_cloud_fn=self.clouds.get,
            vla_fn=None,
            enable_approach_yaw_symmetry=False,
            pos_tol_m=0.015,
            rot_tol_deg=12.0,
        )
        self.home_left = self.ctx.current_ee_matrix("left")
        self.home_right = self.ctx.current_ee_matrix("right")

    def _query_uvp(self, view, label: str, prompt: str, template_key: str, mask: np.ndarray | None = None) -> np.ndarray:
        rgb, depth, intr, extr, _, _ = view
        if mask is not None:
            rgb = np.where(mask[..., None], rgb, 0)
            depth = np.where(mask, depth, 0.0)
        prev = PERCEPTION_SPEC.copy()
        try:
            PERCEPTION_SPEC.update(
                object_prompt=prompt,
                support_prompt=None,
                object_template=f"{DEFAULT_DUAL_SHOES_TEMPLATE}#{template_key}",
                support_template=None,
                object_cad=None,
                support_cad=None,
                object_hints=None,
                support_hints=None,
            )
            est = UnifiedVisionPerception(ULA_ROOT, self.output / label, worker=self.worker).estimate(
                rgb, depth, intr, extr,
            )
            return np.asarray(est.cup_points_world, dtype=float)
        finally:
            PERCEPTION_SPEC.clear()
            PERCEPTION_SPEC.update(prev)

    def _find_shoe_cluster(self, mask: np.ndarray, grid: np.ndarray, view, label: str, tpl_key: str) -> np.ndarray:
        # Use VLM + template first so demo_randomized table clutter is not mistaken for a shoe.
        try:
            pts_uvp = self._query_uvp(
                view, label, "shoe|sneaker|running shoe|footwear", tpl_key, mask=mask
            )
            if len(pts_uvp) >= 40:
                ext = np.quantile(pts_uvp, 0.98, axis=0) - np.quantile(pts_uvp, 0.02, axis=0)
                if 0.06 <= max(float(ext[0]), float(ext[1])) <= 0.32 and 0.020 <= float(ext[2]) <= 0.20:
                    return pts_uvp
        except Exception:
            pass
        for conn_m in (0.020, 0.030):
            cands = []
            for cm in split_depth_masks(mask, grid, minimum=60, connection_m=conn_m):
                pts = grid[cm]
                ext = np.quantile(pts, 0.98, axis=0) - np.quantile(pts, 0.02, axis=0)
                if 0.06 <= max(float(ext[0]), float(ext[1])) <= 0.30 and 0.025 <= float(ext[2]) <= 0.18:
                    cands.append((len(pts), pts))
            if cands:
                cands.sort(key=lambda x: x[0], reverse=True)
                return cands[0][1]
        raise ValueError(f"{label}_not_observed")

    def initial_observation(self) -> None:
        view = _rgbd(self.task)
        _, _, _, _, grid, valid = view
        table_z = visual_table_height(grid, valid)
        self.ctx.table_z = table_z

        l_ee = self.home_left[:3, 3]
        r_ee = self.home_right[:3, 3]
        not_arm = valid.copy()
        for ep in (l_ee, r_ee):
            not_arm &= np.linalg.norm(grid - ep[None, None, :], axis=-1) > 0.10

        # 1. Shoe box in center region (~25cm x 17cm x 10cm)
        box_roi = (
            not_arm
            & (np.abs(grid[:, :, 0]) <= 0.18)
            & (grid[:, :, 1] >= -0.25)
            & (grid[:, :, 1] <= 0.01)
            & (grid[:, :, 2] > table_z + 0.012)
            & (grid[:, :, 2] < table_z + 0.18)
        )
        box_pts = None
        for conn_m in (0.022, 0.035):
            cands = []
            for cm in split_depth_masks(box_roi, grid, minimum=200, connection_m=conn_m):
                pts = grid[cm]
                ext = np.quantile(pts, 0.98, axis=0) - np.quantile(pts, 0.02, axis=0)
                if 0.15 <= max(float(ext[0]), float(ext[1])) <= 0.38 and 0.04 <= float(ext[2]) <= 0.16:
                    cands.append((len(pts), pts))
            if cands:
                cands.sort(key=lambda x: x[0], reverse=True)
                box_pts = cands[0][1]
                break
        if box_pts is None:
            box_pts = self._query_uvp(
                view, "shoe_box_uvp", "shoe box|cardboard box|box", "shoe_box_points_world", mask=box_roi
            )
        if box_pts is None or len(box_pts) < 40:
            raise ValueError("shoe_box_not_observed")

        b_lo, b_hi = np.quantile(box_pts[:, :2], [0.02, 0.98], axis=0)
        b_mid = 0.5 * (b_lo + b_hi)
        T_box = np.eye(4, dtype=float)
        T_box[:3, 3] = [float(b_mid[0]), float(b_mid[1]), float(table_z)]
        self.poses["shoe_box"] = T_box
        self.clouds["shoe_box"] = box_pts

        # 2. Left and right shoes outside the shoe box footprint
        outside_box = (
            (grid[:, :, 0] < float(b_lo[0]) - 0.015)
            | (grid[:, :, 0] > float(b_hi[0]) + 0.015)
            | (grid[:, :, 1] < float(b_lo[1]) - 0.015)
            | (grid[:, :, 1] > float(b_hi[1]) + 0.015)
        )
        shoe_ws = (
            not_arm
            & outside_box
            & (grid[:, :, 1] >= -0.22)
            & (grid[:, :, 1] <= 0.18)
            & (grid[:, :, 2] > table_z + 0.008)
            & (grid[:, :, 2] < table_z + 0.22)
        )
        left_mask = shoe_ws & (grid[:, :, 0] >= -0.40) & (grid[:, :, 0] < float(b_mid[0]) - 0.05)
        right_mask = shoe_ws & (grid[:, :, 0] <= 0.40) & (grid[:, :, 0] > float(b_mid[0]) + 0.05)

        for key, side_mask, tpl_key in (
            ("left_shoe", left_mask, "left_shoe_points_world"),
            ("right_shoe", right_mask, "right_shoe_points_world"),
        ):
            pts = self._find_shoe_cluster(side_mask, grid, view, key, tpl_key)
            s_lo, s_hi = np.quantile(pts[:, :2], [0.02, 0.98], axis=0)
            s_mid = 0.5 * (s_lo + s_hi)
            T_shoe = np.eye(4, dtype=float)
            T_shoe[:3, 3] = [float(s_mid[0]), float(s_mid[1]), float(table_z)]
            T_shoe[:3, :3] = _canonical_shoe_rotation_dual(pts)
            self.poses[key] = T_shoe
            self.clouds[key] = pts

    def _grasp_shoe(self, arm: str, shoe_key: str, start_pose: np.ndarray) -> dict:
        self.policy.load()
        self.task.set_instruction(DEFAULT_DUAL_SHOES_INSTRUCTION)
        result = {}
        for attempt in range(2):
            if hasattr(self.policy, "reset"):
                self.policy.reset()
            self.task.step_lim = int(self.task.take_action_cnt) + max(500, self.pickup_steps + 250)
            with self.policy_guard(self.policy):
                result = _rollout_worldla_grasp(
                    self.task,
                    self.policy,
                    arm,
                    max_steps=self.pickup_steps,
                    minimum_blocked_opening=0.008,
                )
            if result.get("physical_grasp_confirmed"):
                break
            if attempt == 0:
                self.ctx.robot_backend.set_gripper(arm, 1.0)
                _move_arm_to_recorded_ee_goal(self.ctx, arm, start_pose, label=f"{shoe_key}_retry_reset")
        if not result.get("physical_grasp_confirmed"):
            return {**result, "success": False, "reason": f"{shoe_key}_grasp_not_confirmed"}
        att, info = _closure_attachment_for_arm(self.poses[shoe_key], result["commands"], arm)
        return {**result, "success": True, "attachment": np.asarray(att, dtype=float).copy(), "attachment_info": info}

    def _inhand_shoe_point_count(self, arm: str, att: np.ndarray) -> int:
        cur = self.ctx.current_ee_matrix(arm)
        T_pred = cur @ np.asarray(att, dtype=float)
        px, py, pz = float(T_pred[0, 3]), float(T_pred[1, 3]), float(T_pred[2, 3])
        _, _, _, _, grid, valid = _rgbd(self.task)
        table_z = float(self.ctx.table_z)
        z_lo = max(table_z + 0.035, pz - 0.03)
        z_hi = min(pz + 0.14, float(cur[2, 3]) - 0.075)
        if z_hi <= z_lo + 0.01:
            return 0
        roi = (
            valid
            & (((grid[:, :, 0] - px) ** 2 + (grid[:, :, 1] - py) ** 2) <= (0.16 ** 2))
            & (grid[:, :, 2] >= z_lo)
            & (grid[:, :, 2] <= z_hi)
        )
        return int(np.count_nonzero(roi))

    def _geometric_grasp_shoe(self, arm: str, shoe_key: str, rel: dict[str, np.ndarray]) -> np.ndarray | None:
        """Calibrated geometric top-down grasp fallback using measured RGB-D shoe pose and rule attachment."""
        att_rule = rel.get(f"{arm}_attachment")
        if att_rule is None:
            return None
        # Re-observe shoe on table in case the previous attempt nudged it.
        view = _rgbd(self.task)
        _, _, _, _, grid, valid = view
        table_z = float(self.ctx.table_z)
        T_box = self.poses["shoe_box"]
        b_pts = self.clouds["shoe_box"]
        b_lo, b_hi = np.quantile(b_pts[:, :2], [0.02, 0.98], axis=0)
        b_mid = T_box[:2, 3]
        not_arm = valid.copy()
        for a in ("left", "right"):
            ep = self.ctx.current_ee_matrix(a)[:3, 3]
            not_arm &= np.linalg.norm(grid - ep[None, None, :], axis=-1) > 0.10
        outside_box = (
            (grid[:, :, 0] < float(b_lo[0]) - 0.015)
            | (grid[:, :, 0] > float(b_hi[0]) + 0.015)
            | (grid[:, :, 1] < float(b_lo[1]) - 0.015)
            | (grid[:, :, 1] > float(b_hi[1]) + 0.015)
        )
        shoe_ws = (
            not_arm
            & outside_box
            & (grid[:, :, 1] >= -0.22)
            & (grid[:, :, 1] <= 0.18)
            & (grid[:, :, 2] > table_z + 0.008)
            & (grid[:, :, 2] < table_z + 0.22)
        )
        if arm == "left":
            side_mask = shoe_ws & (grid[:, :, 0] >= -0.40) & (grid[:, :, 0] < float(b_mid[0]) - 0.05)
            tpl_key = "left_shoe_points_world"
        else:
            side_mask = shoe_ws & (grid[:, :, 0] <= 0.40) & (grid[:, :, 0] > float(b_mid[0]) + 0.05)
            tpl_key = "right_shoe_points_world"
        try:
            pts = self._find_shoe_cluster(side_mask, grid, view, f"{shoe_key}_reobs", tpl_key)
            s_lo, s_hi = np.quantile(pts[:, :2], [0.02, 0.98], axis=0)
            s_mid = 0.5 * (s_lo + s_hi)
            T_shoe = np.eye(4, dtype=float)
            T_shoe[:3, 3] = [float(s_mid[0]), float(s_mid[1]), float(table_z)]
            T_shoe[:3, :3] = _canonical_shoe_rotation_dual(pts)
            self.poses[shoe_key] = T_shoe
            self.clouds[shoe_key] = pts
        except Exception:
            T_shoe = self.poses[shoe_key]

        att_geo = np.asarray(att_rule, dtype=float).copy()
        # Center the top-down pinch on the shoe's measured XY midpoint (remove demo longitudinal offset).
        att_geo[1, 3] = 0.0
        att_geo[2, 3] = 0.0
        self.ctx.robot_backend.set_gripper(arm, 1.0)
        Rz180 = np.diag([-1.0, -1.0, 1.0, 1.0])
        reached_close = False
        for flip in (np.eye(4, dtype=float), Rz180):
            closure_ee = T_shoe @ flip @ np.linalg.inv(att_geo)
            hover = closure_ee.copy()
            hover[2, 3] += 0.11
            if not _move_arm_to_recorded_ee_goal(self.ctx, arm, hover, label=f"{shoe_key}_geo_hover")["reached"]:
                continue
            for dz in (0.0, -0.012, 0.010):
                target = closure_ee.copy()
                target[2, 3] += dz
                if _move_arm_to_recorded_ee_goal(self.ctx, arm, target, label=f"{shoe_key}_geo_descend")["reached"]:
                    reached_close = True
                    break
            if reached_close:
                break
        if not reached_close:
            return None
        if not self.ctx.robot_backend.set_gripper(arm, 0.0):
            return None
        cur_close = self.ctx.current_ee_matrix(arm)
        return np.linalg.inv(cur_close) @ T_shoe

    def _place_one_shoe(self, arm: str, shoe_key: str, rel: dict[str, np.ndarray]) -> tuple[bool, str]:
        T_box = self.poses["shoe_box"]
        self.ctx.robot_backend.set_gripper(arm, 1.0)

        def _try_lift() -> bool:
            cur = self.ctx.current_ee_matrix(arm)
            for dz in (0.14, 0.12, 0.10, 0.08):
                lift = cur.copy()
                lift[2, 3] = float(cur[2, 3]) + dz
                if _move_arm_to_recorded_ee_goal(self.ctx, arm, lift, label=f"{shoe_key}_lift")["reached"]:
                    return True
            return False

        # 1. Try calibrated geometric top-down grasp first (centered on measured shoe waist, zero domain shift).
        att = self._geometric_grasp_shoe(arm, shoe_key, rel)
        lifted = _try_lift() if att is not None else False
        inhand_pts = self._inhand_shoe_point_count(arm, att) if (att is not None and lifted) else 0
        print(f"[place_dual_shoes] {shoe_key} geo inhand_pts={inhand_pts}", flush=True)

        # 2. If geometric grasp missed or slipped (inhand_pts < 700), fall back to WorldLA closed-loop grasp.
        used_worldla = False
        if att is None or not lifted or inhand_pts < 700:
            used_worldla = True
            print(f"[place_dual_shoes] {shoe_key} triggering WorldLA grasp fallback (inhand_pts={inhand_pts})", flush=True)
            T_shoe = self.poses[shoe_key]
            self.ctx.robot_backend.set_gripper(arm, 1.0)
            T_app_base = T_shoe @ rel[f"{arm}_approach"]
            app_ok = False
            T_app = T_app_base
            for dz in (0.0, -0.02, -0.035):
                T_c = T_app_base.copy()
                T_c[2, 3] += dz
                if _move_arm_to_recorded_ee_goal(self.ctx, arm, T_c, label=f"{shoe_key}_approach")["reached"]:
                    app_ok = True
                    T_app = T_c
                    break
            if not app_ok:
                return False, f"{shoe_key}_approach_failed"
            res = self._grasp_shoe(arm, shoe_key, T_app)
            if not res.get("success"):
                return False, f"{shoe_key}_grasp_failed"
            att = res["attachment"]
            lifted = _try_lift()
            if not lifted:
                return False, f"{shoe_key}_lift_failed"
            inhand_pts = self._inhand_shoe_point_count(arm, att)
            print(f"[place_dual_shoes] {shoe_key} worldla inhand_pts={inhand_pts}", flush=True)

        # Only run blind-cylinder in-hand RGB-D XY re-observation for WorldLA fallback;
        # geometric grasp already has accurate VLM-segmented shoe XY and avoids clutter pull.
        if used_worldla:
            att = refine_inhand_shoe_from_rgbd(
                self.task, self.ctx.current_ee_matrix(arm), att, float(self.ctx.table_z)
            )

        T_goal = T_box @ rel[f"{arm}_goal"]
        place_ee = T_goal @ np.linalg.inv(att)

        def _rz_mat(rad: float) -> np.ndarray:
            c, s = float(np.cos(rad)), float(np.sin(rad))
            return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)

        def _reach_pre_place(pre_ee: np.ndarray) -> str | None:
            cur_ee = self.ctx.current_ee_matrix(arm)
            R_rel = pre_ee[:3, :3] @ cur_ee[:3, :3].T
            dyaw = float(np.arctan2(R_rel[1, 0], R_rel[0, 0]))
            dyaw_opp = dyaw - 2.0 * np.pi if dyaw >= 0.0 else dyaw + 2.0 * np.pi
            z_hi = max(float(cur_ee[2, 3]), float(pre_ee[2, 3]))
            # When yaw change > 95 deg, split the turn first so CuRobo avoids FINETUNE_TRAJOPT_FAIL / mplib wild swings.
            if abs(dyaw) <= np.deg2rad(95.0):
                if _move_arm_to_recorded_ee_goal(self.ctx, arm, pre_ee, label=f"{shoe_key}_pre_place")["reached"]:
                    return "direct"
            for mode, fracs, ang in (
                ("short_mid", (0.5,), dyaw),
                ("opp_turn", (1.0 / 3.0, 2.0 / 3.0), dyaw_opp),
            ):
                cur_ee = self.ctx.current_ee_matrix(arm)
                ok_all = True
                for k, f in enumerate(fracs):
                    mid = np.eye(4, dtype=float)
                    mid[:3, 3] = (1.0 - f) * cur_ee[:3, 3] + f * pre_ee[:3, 3]
                    mid[2, 3] = z_hi
                    mid[:3, :3] = _rz_mat(f * ang) @ cur_ee[:3, :3]
                    if not _move_arm_to_recorded_ee_goal(self.ctx, arm, mid, label=f"{shoe_key}_pre_{mode}_{k}")["reached"]:
                        ok_all = False
                        break
                if ok_all and _move_arm_to_recorded_ee_goal(self.ctx, arm, pre_ee, label=f"{shoe_key}_pre_{mode}_final")["reached"]:
                    return mode
            if abs(dyaw) > np.deg2rad(95.0):
                if _move_arm_to_recorded_ee_goal(self.ctx, arm, pre_ee, label=f"{shoe_key}_pre_place_fb")["reached"]:
                    return "direct_fb"
            return None

        placed = False
        for pre_dz in (0.11, 0.09, 0.07):
            pre_ee = place_ee.copy()
            pre_ee[2, 3] += pre_dz
            via = _reach_pre_place(pre_ee)
            if via is None:
                continue
            # Descend straight vertically via a mid-height waypoint so CuRobo/mplib does not arc into the box wall.
            mid_ee = place_ee.copy()
            mid_ee[2, 3] += 0.05
            _move_arm_to_recorded_ee_goal(self.ctx, arm, mid_ee, label=f"{shoe_key}_descend_mid")
            for rel_dz in (0.0, 0.012):
                target_place = place_ee.copy()
                target_place[2, 3] += rel_dz
                mv = _move_arm_to_recorded_ee_goal(self.ctx, arm, target_place, label=f"{shoe_key}_place")
                if mv["reached"] or (
                    mv.get("moved")
                    and float(mv.get("pos_err_m", 9.0)) <= 0.025
                    and float(mv.get("rot_err_deg", 99.0)) <= 16.0
                ):
                    placed = True
                    break
            if placed:
                break
        if not placed:
            return False, f"{shoe_key}_place_failed"

        self.ctx.robot_backend.set_gripper(arm, 1.0)
        for dz in (0.10, 0.07, 0.05):
            ret = place_ee.copy()
            ret[2, 3] += dz
            if _move_arm_to_recorded_ee_goal(self.ctx, arm, ret, label=f"{shoe_key}_retreat")["reached"]:
                break
        home = self.home_left if arm == "left" else self.home_right
        _move_arm_to_recorded_ee_goal(self.ctx, arm, home, label=f"{shoe_key}_home")
        return True, "ok"

    def execute_stage(self, stage, _ctx):
        if stage.stage_id != "place_dual_shoes":
            return execute_stage(stage, self.ctx)
        rel = {k: np.asarray(v.T_reference_controlled, dtype=float) for k, v in stage.relations.items()}
        # Place the back-slot right shoe first into the empty box, then the front-slot left shoe.
        for arm, shoe_key in (("right", "right_shoe"), ("left", "left_shoe")):
            ok, reason = self._place_one_shoe(arm, shoe_key, rel)
            if not ok:
                return _outcome(stage, False, reason, arm=arm)
        return _outcome(stage, True, "ok")


def _eval_place_dual_shoes(task) -> dict[str, Any]:
    try:
        lp = np.asarray(task.left_shoe.get_pose().p, dtype=float)
        lq = np.asarray(task.left_shoe.get_pose().q, dtype=float)
        rp = np.asarray(task.right_shoe.get_pose().p, dtype=float)
        rq = np.asarray(task.right_shoe.get_pose().q, dtype=float)
        if lq[0] < 0:
            lq = -lq
        if rq[0] < 0:
            rq = -rq
        bp = np.asarray(task.shoe_box.get_pose().p, dtype=float)
        tq = np.array([0.5, 0.5, -0.5, -0.5], dtype=float)
        return {
            "official_success": bool(task.check_success()),
            "left_dxy_mm": [round(float((lp[0] - 0.0) * 1000.0), 1), round(float((lp[1] - (-0.17)) * 1000.0), 1)],
            "left_dz_mm": round(float((lp[2] - (bp[2] + 0.01)) * 1000.0), 1),
            "left_q_err": round(float(np.max(np.abs(lq - tq))), 4),
            "right_dxy_mm": [round(float((rp[0] - 0.0) * 1000.0), 1), round(float((rp[1] - (-0.09)) * 1000.0), 1)],
            "right_dz_mm": round(float((rp[2] - (bp[2] + 0.01)) * 1000.0), 1),
            "right_q_err": round(float(np.max(np.abs(rq - tq))), 4),
            "shoe_id": int(task.shoe_id),
            "left_open": bool(task.is_left_gripper_open()),
            "right_open": bool(task.is_right_gripper_open()),
        }
    except Exception as exc:
        return {"official_success": False, "error": f"{type(exc).__name__}:{exc}"}


def run_place_dual_shoes_compiled_episodes(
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
    right_plan: CompiledRulePlan | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pb = _load_pillbottle_script()
    prev_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    rows = []
    worker = None
    try:
        import sys

        if str(ROBOTWIN_ROOT) not in sys.path:
            sys.path.insert(0, str(ROBOTWIN_ROOT))
        from envs.place_dual_shoes import place_dual_shoes
        from envs.utils.create_actor import UnStableError

        args = pb.parse_args(["--output", str(output_dir / "_pb_cfg_tmp")])
        args.task_config = task_config_name
        cfg = pb.task_config(args)
        cfg["task_name"] = "place_dual_shoes"
        cfg["eval_mode"] = True
        cfg["render_freq"] = 0
        cfg["save_data"] = False
        cfg["need_plan"] = True
        cfg["camera"].update(collect_head_camera=True, collect_wrist_camera=True)
        cfg["data_type"].update(
            rgb=True, depth=True, endpose=True, qpos=True,
            mesh_segmentation=False, actor_segmentation=False,
        )
        policy_guard = pb.policy_without_truth
        worker = UnifiedPerceptionWorker(ULA_ROOT, output_dir / "vision_worker")
        policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)
        next_seed = seed

        for index in range(episodes):
            started = time.perf_counter()
            ep_dir = output_dir / f"episode_{index:04d}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            task = None
            used_seed = next_seed
            for _attempt in range(25):
                cand = place_dual_shoes()
                try:
                    cand.setup_demo(now_ep_num=index, seed=next_seed, is_test=True, **cfg)
                    task = cand
                    used_seed = next_seed
                    next_seed += 1
                    break
                except UnStableError:
                    try:
                        cand.close_env(clear_cache=True)
                    except Exception:
                        pass
                    next_seed += 1
                except Exception:
                    try:
                        cand.close_env(clear_cache=True)
                    except Exception:
                        pass
                    raise
            if task is None:
                raise RuntimeError("too_many_unstable_seeds")
            task.step_lim = 3000
            try:
                ep = PlaceDualShoesEpisode(task, calibration, policy, worker, ep_dir, pickup_steps, policy_guard)
                with pb.ObjectTruthTerminationGuard(task):
                    ep.initial_observation()
                    runner = CompiledRuleRunner(plan, ep.ctx, stage_executor=ep.execute_stage)
                    run_res = runner.run()
                ev = _eval_place_dual_shoes(task)
                outcomes = run_res.get("stage_outcomes", []) if isinstance(run_res, dict) else getattr(run_res, "stage_outcomes", [])
                ctrl_ok = bool(run_res.get("controller_complete", run_res.get("success"))) if isinstance(run_res, dict) else bool(getattr(run_res, "success", False))
                last_fail = next((s for s in outcomes if not (s.get("success") if isinstance(s, dict) else s.success)), None)
                f_stage = (last_fail.get("stage_id") if isinstance(last_fail, dict) else last_fail.stage_id) if last_fail else run_res.get("failure_stage")
                f_reason = (last_fail.get("reason") if isinstance(last_fail, dict) else last_fail.reason) if last_fail else run_res.get("failure_reason")
                row = {
                    "episode": index,
                    "seed": used_seed,
                    "task_success": bool(ev.get("official_success")),
                    "controller_complete": ctrl_ok,
                    "failure_stage": f_stage,
                    "failure_reason": f_reason,
                    "final_evaluation": ev,
                    "elapsed_s": round(time.perf_counter() - started, 3),
                }
                rows.append(row)
                (ep_dir / "result.json").write_text(json.dumps(row, indent=2))
                print(f"[place_dual_shoes ep={index} seed={used_seed}] {row}", flush=True)
            except Exception as exc:
                ev = _eval_place_dual_shoes(task)
                row = {
                    "episode": index,
                    "seed": used_seed,
                    "task_success": bool(ev.get("official_success")),
                    "controller_complete": False,
                    "failure_stage": "exception",
                    "failure_reason": f"{type(exc).__name__}:{exc}",
                    "final_evaluation": ev,
                    "elapsed_s": round(time.perf_counter() - started, 3),
                }
                rows.append(row)
                (ep_dir / "result.json").write_text(json.dumps(row, indent=2))
                print(f"[place_dual_shoes ep={index} seed={used_seed}] {row}", flush=True)
            finally:
                try:
                    task.close_env(clear_cache=True)
                except Exception:
                    pass
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        succ = sum(1 for r in rows if r["task_success"])
        summary = {
            "task": "place_dual_shoes",
            "episodes": len(rows),
            "task_success": succ,
            "controller_complete": sum(1 for r in rows if r["controller_complete"]),
            "success_rate": round(succ / max(1, len(rows)), 4),
            "rows": rows,
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary
    finally:
        if worker is not None:
            try:
                worker.close()
            except Exception:
                pass
        os.chdir(prev_cwd)
