"""Live RoboTwin runner for compiled scan_object rules (zero CAD, zero runtime truth)."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation as _R
import torch

from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.handover.initial_depth import split_depth_masks
from adapters.pillbottle_compiled_runner import (
    DEFAULT_WORLDLA_ASSET_CKPT,
    DEFAULT_WORLDLA_MODEL_DIR,
    _closure_attachment_for_arm,
    _load_pillbottle_script,
    _rollout_worldla_grasp,
)
from adapters.primitive_executors import (
    RuntimeContext,
    StageExecutionOutcome,
    _move_arm_to_recorded_ee_goal,
    _principal_axis_short_yaw,
    execute_stage,
)
from adapters.rule_runtime import CompiledRuleRunner, RoboTwinRobotBackend
from adapters.unified_perception import PERCEPTION_SPEC, UnifiedPerceptionWorker, UnifiedVisionPerception
from adapters.handover.take_rollout import measured_gripper_opening
from adapters.visual_grasp import ObjectTruthTerminationGuard
from adapters.worldla import WorldLA

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
TEMPLATE = ULA_ROOT / "derived/pointcloud_templates/scan_object/template.npz"
INSTRUCTION = "Pick up the scanner and the object with both arms, and scan the object with the scanner."


def _rgbd(task):
    camera = task.get_camera_observation("head_camera")
    rgb, depth = np.asarray(camera["rgb"]), np.asarray(camera["depth"], dtype=float)
    if float(np.nanmax(depth)) < 20.0:
        depth = depth * 1000.0
    intr = np.asarray(camera["intrinsic_cv"], dtype=float)
    extr = np.asarray(camera["extrinsic_cv"], dtype=float)
    grid, valid = world_points_image(depth, intr, extr)
    return rgb, depth, intr, extr, grid, valid


def _vox_xy_points(cloud: np.ndarray, vox: float = 0.006) -> np.ndarray:
    """6mm XY-voxelized top-surface points to remove camera point-density bias."""
    keys = np.round(cloud[:, :2] / vox).astype(int)
    uk, inv = np.unique(keys, axis=0, return_inverse=True)
    if len(uk) < 12:
        return cloud
    vp = np.empty((len(uk), 3), dtype=float)
    for i in range(len(uk)):
        sub = cloud[inv == i]
        vp[i, 0] = float(np.mean(sub[:, 0]))
        vp[i, 1] = float(np.mean(sub[:, 1]))
        vp[i, 2] = float(np.max(sub[:, 2]))
    return vp


def _scanner_frame_from_cloud(cloud: np.ndarray, table_z: float) -> np.ndarray:
    """Canonical RGB-D frame anchored at the scanner head (+u tip, v_mid, z_mid)."""
    if len(cloud) < 40:
        raise ValueError("scanner_surface_unobserved")
    vp = _vox_xy_points(cloud)
    xy = vp[:, :2]
    c_med = np.mean(xy, axis=0)
    cov = np.cov((xy - c_med).T)
    _, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, 1]
    if major[1] < 0:
        major = -major
    minor = np.array([-major[1], major[0]], dtype=float)
    R2 = np.column_stack([major, minor])
    uv = (xy - c_med) @ R2
    u_hi = float(np.quantile(uv[:, 0], 0.95))
    head_uv = uv[uv[:, 0] >= u_hi - 0.05]
    if len(head_uv) >= 5:
        v_lo, v_hi = np.quantile(head_uv[:, 1], [0.05, 0.95])
    else:
        v_lo, v_hi = np.quantile(uv[:, 1], [0.05, 0.95])
    c_tip = c_med + R2 @ np.array([u_hi, 0.5 * (v_lo + v_hi)], dtype=float)
    z_hi = float(np.quantile(cloud[:, 2], 0.98))
    pose = np.eye(4, dtype=float)
    pose[:3, 0] = [float(major[0]), float(major[1]), 0.0]
    pose[:3, 1] = [float(minor[0]), float(minor[1]), 0.0]
    pose[:3, 2] = [0.0, 0.0, 1.0]
    pose[:3, 3] = [float(c_tip[0]), float(c_tip[1]), float(0.5 * (float(table_z) + z_hi))]
    return pose


def _pca_frame_from_cloud(cloud: np.ndarray, table_z: float) -> np.ndarray:
    """Canonical RGB-D frame for tabletop tea-box object (6mm XY-voxelized PCA)."""
    if len(cloud) < 40:
        raise ValueError("surface_unobserved")
    vp = _vox_xy_points(cloud)
    xy = vp[:, :2]
    lo, hi = np.quantile(xy, [0.02, 0.98], axis=0)
    cxy = 0.5 * (lo + hi)
    cov = np.cov((xy - np.mean(xy, axis=0)).T)
    _, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, 1]
    if major[1] < 0:
        major = -major
    minor = np.array([-major[1], major[0]], dtype=float)
    z_hi = float(np.quantile(cloud[:, 2], 0.98))
    pose = np.eye(4, dtype=float)
    pose[:3, 0] = [float(major[0]), float(major[1]), 0.0]
    pose[:3, 1] = [float(minor[0]), float(minor[1]), 0.0]
    pose[:3, 2] = [0.0, 0.0, 1.0]
    pose[:3, 3] = [float(cxy[0]), float(cxy[1]), float(table_z)]
    return pose


def _outcome(stage, success, reason="ok", **details):
    return StageExecutionOutcome(
        stage.stage_id, stage.primitive, stage.controller, stage.executor, success, reason, details,
    )


class ScanObjectEpisode:
    def __init__(self, task, calibration, policy, worker, output, pickup_steps, policy_guard):
        self.task = task
        self.policy = policy
        self.worker = worker
        self.output = output
        self.pickup_steps = pickup_steps
        self.policy_guard = policy_guard
        self.poses = {}
        self.clouds = {}
        self.scanner_arm = "left"
        self.object_arm = "right"
        self.demo_object_attach = None
        self.ctx = RuntimeContext(
            robot_backend=RoboTwinRobotBackend(task),
            calibration=calibration,
            perception_fn=lambda name, _reason: self.poses.get(name),
            object_cloud_fn=self.clouds.get,
            vla_fn=None,
            enable_approach_yaw_symmetry=False,
            pos_tol_m=0.018,
            rot_tol_deg=12.0,
        )

    def _query(self, view, label, prompt, *, mask=None, template=None):
        rgb, depth, intr, extr, _, _ = view
        if mask is not None:
            rgb = np.where(mask[..., None], rgb, 0)
            depth = np.where(mask, depth, 0.0)
        prev = PERCEPTION_SPEC.copy()
        try:
            PERCEPTION_SPEC.update(
                object_prompt=prompt, support_prompt=None,
                object_template=template, support_template=None,
                object_cad=None, support_cad=None, object_hints=None, support_hints=None,
            )
            return UnifiedVisionPerception(ULA_ROOT, self.output / label, worker=self.worker).estimate(
                rgb, depth, intr, extr,
            ).cup_points_world
        finally:
            PERCEPTION_SPEC.clear()
            PERCEPTION_SPEC.update(prev)

    def _largest_side_cluster(self, grid, valid, table_z, side, l_ee, r_ee):
        ws = (
            valid
            & (grid[:, :, 1] >= -0.27)
            & (grid[:, :, 1] <= 0.06)
            & (grid[:, :, 2] > table_z + 0.008)
            & (grid[:, :, 2] < table_z + 0.16)
        )
        if side == "left":
            ws = ws & (grid[:, :, 0] >= -0.34) & (grid[:, :, 0] <= -0.01)
        else:
            ws = ws & (grid[:, :, 0] >= 0.01) & (grid[:, :, 0] <= 0.34)
        for ep in (l_ee, r_ee):
            d = np.linalg.norm(grid - ep[None, None, :], axis=-1)
            ws = ws & (d > 0.10)
        cands = []
        for cm in split_depth_masks(ws, grid, minimum=60, connection_m=0.018):
            pts = grid[cm]
            cands.append((len(pts), pts))
        if not cands:
            raise ValueError(f"side_{side}_unobserved")
        cands.sort(key=lambda x: x[0], reverse=True)
        return cands[0][1]

    def _expand_with_depth_cluster(self, vlm_pts: np.ndarray, side_mask: np.ndarray, grid: np.ndarray) -> np.ndarray:
        """Use VLM points to select the full 3D depth-connected component (eliminates VLM edge clipping)."""
        if vlm_pts is None or len(vlm_pts) < 20:
            return vlm_pts
        c_vlm = np.median(vlm_pts[:, :2], axis=0)
        best_pts = None
        best_dist = 1e9
        for cm in split_depth_masks(side_mask, grid, minimum=60, connection_m=0.015):
            pts = grid[cm]
            ext = np.quantile(pts, 0.98, axis=0) - np.quantile(pts, 0.02, axis=0)
            # Reject merged table/clutter blobs larger than 28cm
            if max(float(ext[0]), float(ext[1])) > 0.28:
                continue
            d = float(np.linalg.norm(np.median(pts[:, :2], axis=0) - c_vlm))
            if d < 0.06 and d < best_dist:
                best_dist = d
                best_pts = pts
        return best_pts if (best_pts is not None and len(best_pts) >= len(vlm_pts)) else vlm_pts

    def initial_observation(self) -> str:
        view = _rgbd(self.task)
        _, _, _, _, grid, valid = view
        table_z = visual_table_height(grid, valid)
        self.ctx.table_z = table_z
        T_table = np.eye(4, dtype=float)
        T_table[2, 3] = table_z
        self.poses["table"] = T_table

        l_ee = self.ctx.current_ee_matrix("left")[:3, 3]
        r_ee = self.ctx.current_ee_matrix("right")[:3, 3]
        mid_x = 0.5 * (float(l_ee[0]) + float(r_ee[0]))

        # Identify which side holds the barcode scanner via UnifiedVisionPerception
        ws_all = (
            valid
            & (np.abs(grid[:, :, 0]) <= 0.34)
            & (grid[:, :, 1] >= -0.27)
            & (grid[:, :, 1] <= 0.06)
            & (grid[:, :, 2] > table_z + 0.008)
            & (grid[:, :, 2] < table_z + 0.16)
        )
        for ep in (l_ee, r_ee):
            d = np.linalg.norm(grid - ep[None, None, :], axis=-1)
            ws_all = ws_all & (d > 0.10)

        sc_side = None
        sc_cand = None
        try:
            sc_cand = self._query(
                view, "initial_scanner", "barcode scanner|handheld scanner|scanner",
                mask=ws_all,
                template=f"{TEMPLATE}#scanner_points_world",
            )
            if sc_cand is not None and len(sc_cand) >= 50:
                sc_x = float(np.median(sc_cand[:, 0]))
                sc_side = "left" if sc_x < mid_x else "right"
        except Exception:
            sc_cand = None

        ob_cand = None
        if sc_side is None:
            try:
                ob_cand = self._query(
                    view, "initial_object", "tea box|cardboard box|box|carton",
                    mask=ws_all,
                    template=f"{TEMPLATE}#object_points_world",
                )
                if ob_cand is not None and len(ob_cand) >= 50:
                    ob_x = float(np.median(ob_cand[:, 0]))
                    sc_side = "right" if ob_x < mid_x else "left"
            except Exception:
                ob_cand = None

        if sc_side is None:
            left_pts = self._largest_side_cluster(grid, valid, table_z, "left", l_ee, r_ee)
            right_pts = self._largest_side_cluster(grid, valid, table_z, "right", l_ee, r_ee)
            sc_side = "left" if len(left_pts) <= len(right_pts) else "right"

        self.scanner_arm = sc_side
        self.object_arm = "right" if sc_side == "left" else "left"

        # Use VLM-segmented clouds on each respective side first (eliminates demo_randomized clutter)
        sc_side_mask = ws_all & ((grid[:, :, 0] < mid_x) if sc_side == "left" else (grid[:, :, 0] >= mid_x))
        ob_side_mask = ws_all & ((grid[:, :, 0] < mid_x) if self.object_arm == "left" else (grid[:, :, 0] >= mid_x))

        if sc_cand is not None and len(sc_cand) >= 50:
            sc_pts = self._expand_with_depth_cluster(sc_cand, sc_side_mask, grid)
        else:
            try:
                sc_pts = self._query(
                    view, "scanner_side", "barcode scanner|handheld scanner|scanner",
                    mask=sc_side_mask,
                    template=f"{TEMPLATE}#scanner_points_world",
                )
            except Exception:
                sc_pts = None
            if sc_pts is None or len(sc_pts) < 50:
                sc_pts = self._largest_side_cluster(grid, valid, table_z, sc_side, l_ee, r_ee)
            else:
                sc_pts = self._expand_with_depth_cluster(sc_pts, sc_side_mask, grid)

        if ob_cand is not None and len(ob_cand) >= 50:
            ob_pts = self._expand_with_depth_cluster(ob_cand, ob_side_mask, grid)
        else:
            try:
                ob_pts = self._query(
                    view, "object_side", "tea box|cardboard box|box|carton",
                    mask=ob_side_mask,
                    template=f"{TEMPLATE}#object_points_world",
                )
            except Exception:
                ob_pts = None
            if ob_pts is None or len(ob_pts) < 50:
                ob_pts = self._largest_side_cluster(grid, valid, table_z, self.object_arm, l_ee, r_ee)
            else:
                ob_pts = self._expand_with_depth_cluster(ob_pts, ob_side_mask, grid)

        self.poses["scanner"] = _scanner_frame_from_cloud(sc_pts, table_z)
        self.clouds["scanner"] = sc_pts
        self.poses["object"] = _pca_frame_from_cloud(ob_pts, table_z)
        self.clouds["object"] = ob_pts
        return sc_side

    def _measured_opening(self, arm: str) -> float:
        try:
            return float(measured_gripper_opening(self.task.robot, arm))
        except Exception:
            return 0.0

    def _reobserve_table_object(self, arm: str, obj_name: str) -> None:
        """Re-localize tabletop object from head RGB-D after a missed grasp attempt."""
        try:
            view = _rgbd(self.task)
            _, _, _, _, grid, valid = view
            table_z = float(self.ctx.table_z)
            l_ee = self.ctx.current_ee_matrix("left")[:3, 3]
            r_ee = self.ctx.current_ee_matrix("right")[:3, 3]
            old_xy = self.poses[obj_name][:2, 3]
            ws = (
                valid
                & (np.hypot(grid[:, :, 0] - old_xy[0], grid[:, :, 1] - old_xy[1]) <= 0.16)
                & (grid[:, :, 2] > table_z + 0.008)
                & (grid[:, :, 2] < table_z + 0.16)
            )
            for ep in (l_ee, r_ee):
                ws &= np.linalg.norm(grid - ep[None, None, :], axis=-1) > 0.10
            best_pts = None
            best_dist = 1e9
            for cm in split_depth_masks(ws, grid, minimum=60, connection_m=0.015):
                pts = grid[cm]
                ext = np.quantile(pts, 0.98, axis=0) - np.quantile(pts, 0.02, axis=0)
                if max(float(ext[0]), float(ext[1])) > 0.25:
                    continue
                d = float(np.linalg.norm(np.median(pts[:, :2], axis=0) - old_xy))
                if d < best_dist:
                    best_dist = d
                    best_pts = pts
            if best_pts is not None and len(best_pts) >= 50:
                self.clouds[obj_name] = best_pts
                self.poses[obj_name] = (
                    _scanner_frame_from_cloud(best_pts, table_z)
                    if obj_name == "scanner"
                    else _pca_frame_from_cloud(best_pts, table_z)
                )
        except Exception:
            pass

    def _geometric_grasp_arm(self, arm: str, obj_name: str, att_demo: np.ndarray | None) -> dict | None:
        if att_demo is None:
            return None
        att_geo = np.asarray(att_demo, dtype=float).copy()
        if obj_name == "object":
            ob_cloud = self.clouds.get("object")
            z_mid_rel = 0.035
            if ob_cloud is not None and len(ob_cloud) >= 20:
                z_mid_rel = 0.5 * max(0.03, float(np.quantile(ob_cloud[:, 2], 0.98)) - float(self.ctx.table_z))
            att_geo[0, 3] = 0.132 + z_mid_rel
            att_geo[1, 3] = 0.0
            att_geo[2, 3] = 0.0
            # Align EE local +Y (jaw closing direction) with object minor axis (+Y) first
            att_geo[:3, :3] = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
            angles_deg = (0.0, 90.0, 180.0, -90.0)
        else:
            # Center the parallel-jaw pinch symmetrically on the scanner handle midline (eliminates off-center torque/slip)
            att_geo[1, 3] = 0.0
            angles_deg = (0.0, 180.0)

        def _rx(deg: float) -> np.ndarray:
            r = np.deg2rad(deg)
            c, s = float(np.cos(r)), float(np.sin(r))
            return np.array([[1.0, 0.0, 0.0, 0.0], [0.0, c, -s, 0.0], [0.0, s, c, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=float)

        for idx_a, deg in enumerate(angles_deg):
            if idx_a > 0:
                self._reobserve_table_object(arm, obj_name)
            T_obj = self.poses[obj_name]
            self.ctx.robot_backend.set_gripper(arm, 1.0)
            closure_ee = T_obj @ np.linalg.inv(att_geo) @ _rx(deg)
            hover = closure_ee.copy()
            hover[2, 3] += 0.10
            if not _move_arm_to_recorded_ee_goal(self.ctx, arm, hover, label=f"{obj_name}_geo_hover")["reached"]:
                continue
            reached_close = False
            for dz in (0.0, -0.015, 0.010):
                target = closure_ee.copy()
                target[2, 3] += dz
                if _move_arm_to_recorded_ee_goal(self.ctx, arm, target, label=f"{obj_name}_geo_descend")["reached"]:
                    reached_close = True
                    break
            if not reached_close:
                continue
            if not self.ctx.robot_backend.set_gripper(arm, 0.0):
                continue
            opening_pre = self._measured_opening(arm)
            if opening_pre < 0.008:
                print(f"[scan_object] {obj_name} geo deg={deg:.0f} empty close opening={opening_pre:.4f}", flush=True)
                self.ctx.robot_backend.set_gripper(arm, 1.0)
                _move_arm_to_recorded_ee_goal(self.ctx, arm, hover, label=f"{obj_name}_geo_retry_up")
                continue
            cur_close = self.ctx.current_ee_matrix(arm)
            att_meas = np.linalg.inv(cur_close) @ T_obj
            lift = cur_close.copy()
            lift[0, 3] += 0.05 if arm == "right" else -0.05
            lift[2, 3] += 0.13
            _move_arm_to_recorded_ee_goal(self.ctx, arm, lift, label=f"{obj_name}_geo_lift")
            opening = self._measured_opening(arm)
            print(f"[scan_object] {obj_name} geo deg={deg:.0f} opening={opening:.4f}", flush=True)
            if opening < 0.008:
                return None
            self.ctx.attachments[arm] = np.asarray(att_meas, dtype=float)
            return {
                "success": True,
                "physical_grasp_confirmed": True,
                "final_measured_opening": opening,
                "attachment": att_meas.tolist(),
                "attachment_source": "calibrated_geometric_grasp",
            }
        return None

    def _grasp_arm(self, arm: str, obj_name: str, instr: str, att_demo: np.ndarray | None = None) -> dict:
        geo = self._geometric_grasp_arm(arm, obj_name, att_demo)
        if geo is not None:
            return geo
        self.ctx.robot_backend.set_gripper(arm, 1.0)
        self.policy.load()
        self.task.set_instruction(instr)
        start_pose = self.ctx.current_ee_matrix(arm)
        result = {}
        for attempt in range(2):
            if hasattr(self.policy, "reset"):
                self.policy.reset()
            self.task.step_lim = int(self.task.take_action_cnt) + max(600, int(self.pickup_steps) + 300)
            with self.policy_guard(self.policy):
                result = _rollout_worldla_grasp(
                    self.task, self.policy, arm, max_steps=int(self.pickup_steps),
                )
            if result.get("physical_grasp_confirmed"):
                break
            if attempt == 0:
                self.ctx.robot_backend.set_gripper(arm, 1.0)
                _move_arm_to_recorded_ee_goal(self.ctx, arm, start_pose, label=f"{obj_name}_grasp_retry_reset")
        if not result.get("physical_grasp_confirmed"):
            return {**result, "success": False, "reason": f"{obj_name}_grasp_not_confirmed"}
        attachment, info = _closure_attachment_for_arm(self.poses[obj_name], result["commands"], arm)
        self.ctx.attachments[arm] = np.asarray(attachment, dtype=float)
        # Lift slightly outward & up to clear the table cleanly (matching demo)
        cur = self.ctx.current_ee_matrix(arm)
        lift = cur.copy()
        lift[0, 3] += 0.05 if arm == "right" else -0.05
        lift[2, 3] += 0.12
        _move_arm_to_recorded_ee_goal(self.ctx, arm, lift, label=f"{obj_name}_lift")
        return {
            **result, "success": True, "attachment": attachment.tolist(),
            "attachment_info": info, "attachment_source": "initial_RGBD_and_measured_closure",
        }

    def align_and_scan(self, stage):
        sc_arm = self.scanner_arm
        ob_arm = self.object_arm
        sc_att = self.ctx.attachments[sc_arm]
        ob_att = self.ctx.attachments[ob_arm]
        if sc_att is None or ob_att is None:
            return _outcome(stage, False, "missing_runtime_attachment")

        rel = {k: np.asarray(v.T_reference_controlled, dtype=float) for k, v in stage.relations.items()}
        T_table = self.poses["table"]

        # 1. Move object arm to demo-learned presentation hold pose
        T_ob_hold_goal = T_table @ rel["object_hold_goal"]
        ob_ee_goal = T_ob_hold_goal @ np.linalg.inv(ob_att)
        m_ob = _move_arm_to_recorded_ee_goal(self.ctx, ob_arm, ob_ee_goal, label="object_hold_from_goal")
        if not m_ob["reached"]:
            # Fallback to demo object_hold_ee with runtime grasp translation compensation
            ob_ee_fb = T_table @ rel["object_hold_ee"]
            if self.demo_object_attach is not None:
                dp = np.clip(ob_att[:3, 3] - self.demo_object_attach[:3, 3], -0.04, 0.04)
                ob_ee_fb[:3, 3] = ob_ee_fb[:3, 3] - ob_ee_fb[:3, :3] @ dp
            m_ob = _move_arm_to_recorded_ee_goal(self.ctx, ob_arm, ob_ee_fb, label="object_hold_fallback")
            if not m_ob["reached"]:
                return _outcome(stage, False, "object_hold_not_reached", move=m_ob)

        # 2. Compute live 3D center of held object and derive exact scanner target strictly from demo relation
        cur_ob_ee = self.ctx.current_ee_matrix(ob_arm)
        T_ob_live = cur_ob_ee @ ob_att
        T_ob_pos_live = np.eye(4, dtype=float)
        T_ob_pos_live[:3, 3] = T_ob_live[:3, 3]

        T_sc_target = T_ob_pos_live @ rel["scanner_to_object"]
        sc_ee_target = T_sc_target @ np.linalg.inv(sc_att)

        # Pre-scan standoff 6 cm outward along X so scanner turns without hitting the tea-box
        sc_pre = sc_ee_target.copy()
        sc_pre[0, 3] += 0.06 if sc_arm == "right" else -0.06
        _move_arm_to_recorded_ee_goal(self.ctx, sc_arm, sc_pre, label="scanner_pre_scan")

        m_sc = _move_arm_to_recorded_ee_goal(self.ctx, sc_arm, sc_ee_target, label="scanner_scan")
        if not m_sc["reached"]:
            return _outcome(stage, False, "scanner_scan_not_reached", move=m_sc)
        return _outcome(stage, True, "ok", move=m_sc)

    def execute_stage(self, stage, _ctx):
        if stage.stage_id == "scanner_approach":
            target = self.poses["scanner"] @ np.asarray(stage.relations["approach"].T_reference_controlled, dtype=float)
            m = _move_arm_to_recorded_ee_goal(self.ctx, stage.arm, target, label="scanner_approach")
            return _outcome(stage, m["reached"], "ok" if m["reached"] else "scanner_approach_not_reached", move=m)
        if stage.stage_id == "scanner_grasp":
            att_demo = (
                np.asarray(stage.relations["attachment"].T_reference_controlled, dtype=float)
                if "attachment" in stage.relations
                else None
            )
            res = self._grasp_arm(stage.arm, "scanner", INSTRUCTION, att_demo=att_demo)
            return _outcome(
                stage, bool(res.get("success")), str(res.get("reason", "ok")),
                **{k: v for k, v in res.items() if k not in ("commands", "success", "reason")},
            )
        if stage.stage_id == "object_approach":
            target = self.poses["object"] @ np.asarray(stage.relations["approach"].T_reference_controlled, dtype=float)
            m = _move_arm_to_recorded_ee_goal(self.ctx, stage.arm, target, label="object_approach")
            return _outcome(stage, m["reached"], "ok" if m["reached"] else "object_approach_not_reached", move=m)
        if stage.stage_id == "object_grasp":
            att_demo = None
            if "attachment" in stage.relations:
                att_demo = np.asarray(stage.relations["attachment"].T_reference_controlled, dtype=float)
                self.demo_object_attach = att_demo
            res = self._grasp_arm(stage.arm, "object", INSTRUCTION, att_demo=att_demo)
            return _outcome(
                stage, bool(res.get("success")), str(res.get("reason", "ok")),
                **{k: v for k, v in res.items() if k not in ("commands", "success", "reason")},
            )
        if stage.stage_id == "align_and_scan":
            return self.align_and_scan(stage)
        return execute_stage(stage, self.ctx)


def _eval_scan_object(task) -> dict:
    try:
        import transforms3d as t3d
        obj_p = np.asarray(task.object.get_pose().p, dtype=float)
        fp = np.asarray(task.scanner.get_functional_point(0), dtype=float)
        tvec = t3d.quaternions.quat2mat(fp[-4:]) @ np.array([0.0, 0.0, -1.0])
        o2s = fp[:3] - obj_p
        dis = float(np.sum(tvec * o2s))
        lat_err = np.abs(obj_p + dis * tvec - fp[:3])
        return {
            "official_success": bool(task.check_success()),
            "scan_dis_m": round(dis, 4),
            "lateral_err_m": [round(float(v), 4) for v in lat_err],
            "left_closed": bool(task.is_left_gripper_close()),
            "right_closed": bool(task.is_right_gripper_close()),
        }
    except Exception as exc:
        return {"official_success": False, "error": f"{type(exc).__name__}:{exc}"}


def run_scan_object_compiled_episodes(
    plan,
    calibration,
    *,
    output_dir: Path,
    task_config_name: str = "demo_clean",
    episodes: int = 5,
    seed: int = 0,
    pickup_steps: int = 120,
    worldla_model_dir: Path = DEFAULT_WORLDLA_MODEL_DIR,
    worldla_asset_checkpoint: Path = DEFAULT_WORLDLA_ASSET_CKPT,
    right_plan=None,
    task_name: str = "scan_object",
) -> dict:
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
        from envs.scan_object import scan_object
        from envs.utils.create_actor import UnStableError

        args = pb.parse_args(["--output", str(output_dir / "_pb_cfg_tmp")])
        args.task_config = task_config_name
        cfg = pb.task_config(args)
        cfg["task_name"] = task_name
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
                cand = scan_object()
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
            task.step_lim = 2500
            task.set_instruction(INSTRUCTION)
            try:
                ep = ScanObjectEpisode(
                    task, calibration, policy, worker, ep_dir, pickup_steps, policy_guard,
                )
                try:
                    sc_side = ep.initial_observation()
                except Exception as exc:
                    final_eval = _eval_scan_object(task)
                    row = {
                        "episode": index, "seed": used_seed, "scanner_arm": None,
                        "task_success": False, "controller_complete": False,
                        "failure_stage": "initial_perception",
                        "failure_reason": f"{type(exc).__name__}:{exc}",
                        "final_evaluation": final_eval,
                        "elapsed_s": round(time.perf_counter() - started, 3),
                    }
                    rows.append(row)
                    (ep_dir / "report.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
                    continue

                active_plan = right_plan if (sc_side == "right" and right_plan is not None) else plan
                runner = CompiledRuleRunner(active_plan, ep.ctx, stage_executor=ep.execute_stage)
                with ObjectTruthTerminationGuard(task):
                    run_result = runner.run()
                final_eval = _eval_scan_object(task)
                stages = run_result.get("stages", [])
                failed = next((o for o in stages if not o.get("success")), None)
                row = {
                    "episode": index,
                    "seed": used_seed,
                    "scanner_arm": sc_side,
                    "task_success": bool(final_eval.get("official_success")),
                    "controller_complete": bool(run_result.get("ok", run_result.get("success", failed is None))),
                    "failure_stage": failed.get("stage_id") if failed else None,
                    "failure_reason": failed.get("reason") if failed else None,
                    "final_evaluation": final_eval,
                    "elapsed_s": round(time.perf_counter() - started, 3),
                }
                rows.append(row)
                (ep_dir / "report.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
                print(f"[scan_object ep={index} seed={used_seed} sc={sc_side}] ok={row['task_success']} ctrl={row['controller_complete']} reason={row['failure_reason']} eval={final_eval}", flush=True)
            finally:
                try:
                    task.close_env(clear_cache=True)
                except Exception:
                    pass
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        if worker is not None:
            try:
                worker.close()
            except Exception:
                pass
        os.chdir(prev_cwd)

    successes = sum(1 for r in rows if r["task_success"])
    summary = {
        "task": task_name,
        "episodes": len(rows),
        "task_success": successes,
        "success_rate": round(successes / len(rows), 4) if rows else 0.0,
        "rows": rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
