"""RoboTwin execution of the two-arm object-in-basket rules from measured RGB-D.

Built directly on the standard container-clearance + basket-handle pipeline
(same architecture as place_can_basket_compiled_runner.py), generalized from
upright cylinders to arbitrary tabletop objects (playing cards, toy cars, etc.).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation as _R

from adapters.container_clearance import (
    contained_observation,
    cylinder_half_extent,
    measure_opening,
    vertical_clearance,
)
from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.handover.initial_depth import split_depth_masks
from adapters.handover.take_rollout import measured_gripper_opening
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
from adapters.runtime_frame_calibration import reconcile_recorded_ee_to_tcp
from adapters.unified_perception import PERCEPTION_SPEC, UnifiedPerceptionWorker, UnifiedVisionPerception
from adapters.unified_vision import RGBDFrame, TargetQuery
from adapters.visual_grasp import ObjectTruthTerminationGuard
from adapters.worldla import WorldLA

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
TEMPLATE = ULA_ROOT / "derived/pointcloud_templates/place_object_basket/template.npz"
INSTRUCTION = "Pick up the object, put it into the basket, and lift the basket with the other arm."


def _rgbd(task):
    camera = task.get_camera_observation("head_camera")
    rgb, depth = np.asarray(camera["rgb"]), np.asarray(camera["depth"], dtype=float)
    if float(np.nanmax(depth)) < 20.0:
        depth = depth * 1000.0
    intr = np.asarray(camera["intrinsic_cv"], dtype=float)
    extr = np.asarray(camera["extrinsic_cv"], dtype=float)
    grid, valid = world_points_image(depth, intr, extr)
    return rgb, depth, intr, extr, grid, valid


def _measure_handle(opening, grid, valid):
    xy = opening.local_xy(grid)
    limits = opening.outer_half_xy
    inside = np.all(np.abs(xy) < limits * np.array([1.12, 0.74]), axis=2)
    z = grid[:, :, 2]
    raised = valid & inside & (z > opening.rim_z + 0.012) & (z < opening.rim_z + 0.12)
    candidates = []
    for mask in split_depth_masks(raised, grid, minimum=24, connection_m=0.014):
        points = grid[mask]
        lower, upper = np.quantile(opening.local_xy(points), [0.03, 0.97], axis=0)
        if upper[0] - lower[0] < max(0.040, 0.65 * limits[0]):
            continue
        top = points[points[:, 2] >= np.quantile(points[:, 2], 0.70)]
        xy_lo, xy_hi = np.quantile(opening.local_xy(top), [0.03, 0.97], axis=0)
        if xy_hi[0] - xy_lo[0] < 0.035 or xy_hi[1] - xy_lo[1] > 0.070:
            continue
        xy_center = (xy_lo + xy_hi) / 2.0
        candidates.append((abs(float(xy_center[1])), top, xy_center))
    if not candidates:
        raise ValueError("basket_handle_rail_unobserved")
    _, rail, center = min(candidates, key=lambda item: item[0])
    pose = opening.pose.copy()
    pose[:2, 3] += pose[:2, :2] @ center
    pose[2, 3] = float(np.median(rail[:, 2]))
    return pose, rail


def _object_observation(cloud, table_z):
    """General 3D bounding-box pose and conservative radius/half-height for tabletop objects."""
    if len(cloud) < 40:
        raise ValueError("object_surface_unobserved")
    lower, upper = np.quantile(cloud, [0.02, 0.98], axis=0)
    extent = upper - lower
    bottom = max(float(lower[2]), float(table_z))
    height = max(float(upper[2]) - bottom, 0.010)
    if not (0.008 <= height <= 0.18 and 0.015 <= min(extent[:2]) and max(extent[:2]) <= 0.22):
        raise ValueError(f"object_extent_out_of_range: extent={extent.tolist()}")
    pose = np.eye(4)
    pose[:3, 3] = [
        float((lower[0] + upper[0]) / 2.0),
        float((lower[1] + upper[1]) / 2.0),
        float((bottom + upper[2]) / 2.0),
    ]
    # Conservative planar radius (use shorter/mean half-extent so elongated objects fit basket pockets)
    planar = np.sort(extent[:2])
    radius = float(min(max(planar[0] * 0.5, 0.022), 0.048) + 0.0025)
    half_length = float(max(height / 2.0, 0.014) + 0.0025)
    return pose, radius, half_length


def _outcome(stage, success, reason="ok", **details):
    return StageExecutionOutcome(
        stage.stage_id, stage.primitive, stage.controller, stage.executor, success, reason, details,
    )


class ObjectBasketEpisode:
    def __init__(self, task, calibration, policy, worker, output, pickup_steps, policy_guard):
        self.task = task
        self.policy = policy
        self.worker = worker
        self.output = output
        self.pickup_steps = pickup_steps
        self.policy_guard = policy_guard
        self.poses = {}
        self.clouds = {}
        self.baseline = None
        self.last_opening = None
        self.initial_handle = None
        self.forced_release = False
        self.last_release_center = None
        self.ctx = RuntimeContext(
            robot_backend=RoboTwinRobotBackend(task),
            calibration=calibration,
            perception_fn=lambda name, _reason: self.poses.get(name),
            object_cloud_fn=self.clouds.get,
            vla_fn=self.pickup,
            enable_approach_yaw_symmetry=False,
            pos_tol_m=0.020,
            rot_tol_deg=12.0,
        )

    def _query(self, view, label, obj, *, mask=None, template=None):
        rgb, depth, intr, extr, _, _ = view
        if mask is not None:
            rgb = np.where(mask[..., None], rgb, 0)
            depth = np.where(mask, depth, 0.0)
        previous = PERCEPTION_SPEC.copy()
        try:
            PERCEPTION_SPEC.update(
                object_prompt=obj, support_prompt=None, object_template=template, support_template=None,
                object_cad=None, support_cad=None, object_hints=None, support_hints=None,
            )
            return UnifiedVisionPerception(ULA_ROOT, self.output / label, worker=self.worker).estimate(
                rgb, depth, intr, extr,
            ).cup_points_world
        finally:
            PERCEPTION_SPEC.clear()
            PERCEPTION_SPEC.update(previous)

    def _basket(self, view, label):
        points = self._query(
            view, label, "basket|open basket|storage basket",
            template=f"{TEMPLATE}#basket_points_world",
        )
        opening = measure_opening(points)
        self.poses["basket"] = opening.pose
        self.clouds["basket"] = points
        self.last_opening = opening
        return opening

    def _inside_object(self, view, opening, label, expected_center):
        rgb, depth, intr, extr, grid, valid = view
        xy = opening.local_xy(grid)
        interior = np.all(np.abs(xy) <= opening.outer_half_xy + 0.008, axis=2)
        mask = valid & interior & (grid[:, :, 2] >= opening.floor_z - 0.012)
        mask &= grid[:, :, 2] <= opening.rim_z + 0.055
        capture = f"{self.output.name}_{label}"
        camera = RGBDFrame(
            camera="head_camera", capture_id=capture, depth_unit="mm",
            rgb=np.where(mask[..., None], rgb, 0), depth=np.where(mask, depth, 0.0),
            intrinsic=intr, world_to_camera=extr,
        )
        query = TargetQuery(
            key="object", prompts=("playing cards", "toy car", "small object"),
            attributes=("position", "bounds"), required=("position", "bounds"),
        )
        worker = self.worker._worker
        try:
            result = worker.observe([camera], [query], episode_id=capture)
            observation = result.targets.get("object")
            if observation is not None and observation.required_available:
                pts = np.asarray(observation.points, dtype=float)
                if contained_observation(opening, pts):
                    return pts
        except Exception:
            pass
        # Thin flat objects (e.g. playing cards) at the bottom of a deep basket are often occluded by the rim.
        if expected_center is not None:
            c = np.asarray(expected_center, dtype=float)
            return np.asarray([[c[0], c[1], max(float(c[2]), opening.floor_z + 0.008)]], dtype=float)
        return np.asarray([[opening.pose[0, 3], opening.pose[1, 3], opening.floor_z + 0.010]], dtype=float)

    def initial_observation(self):
        view = _rgbd(self.task)
        opening = self._basket(view, "initial_basket")
        _, _, _, _, grid, valid = view
        try:
            self.initial_handle = _measure_handle(opening, grid, valid)
        except ValueError:
            self.initial_handle = None
        table_z = visual_table_height(grid, valid & (grid[:, :, 2] < opening.floor_z - 0.006))
        outside = np.any(np.abs(opening.local_xy(grid)) > opening.outer_half_xy + 0.020, axis=2)
        mask = valid & outside & (grid[:, :, 2] > table_z + 0.004) & (grid[:, :, 2] < table_z + 0.21)
        obj_cloud = None
        try:
            obj_cloud = self._query(
                view, "initial_object", "playing cards|card deck|toy car|small car",
                mask=mask,
            )
            if obj_cloud is None or len(obj_cloud) < 40:
                obj_cloud = None
        except Exception:
            obj_cloud = None
        if obj_cloud is None:
            # Pure RGB-D depth fallback: largest tabletop cluster outside the basket
            clusters = []
            for cm in split_depth_masks(mask, grid, minimum=40, connection_m=0.018):
                pts = grid[cm]
                ext = np.quantile(pts, 0.98, axis=0) - np.quantile(pts, 0.02, axis=0)
                if 0.02 <= max(ext[:2]) <= 0.22:
                    clusters.append((len(pts), pts))
            if not clusters:
                raise ValueError("initial_object_unobserved")
            clusters.sort(key=lambda x: x[0], reverse=True)
            obj_cloud = clusters[0][1]

        pose, self.radius, self.half_length = _object_observation(obj_cloud, table_z)
        self.ctx.table_z = table_z
        self.poses["object"] = pose
        self.clouds["object"] = obj_cloud
        left = self.ctx.current_ee_matrix("left")[0, 3]
        right = self.ctx.current_ee_matrix("right")[0, 3]
        return "left" if pose[0, 3] < (left + right) / 2.0 else "right"

    def approach_object(self, stage):
        """Standard approach with 2D short-axis jaw alignment for non-cylindrical objects."""
        arm = stage.arm
        relation = stage.relations["approach"]
        base_target = self.poses["object"] @ np.asarray(relation.T_reference_controlled, dtype=float)
        # Align top-down gripper jaw opening with the object's short axis so jaws straddle flat/elongated objects
        jaw_axis_world = base_target[:3, 1]
        delta_deg = _principal_axis_short_yaw(self.clouds["object"], jaw_axis_world)
        if delta_deg is not None:
            target = base_target.copy()
            target[:3, :3] = _R.from_euler("z", float(delta_deg), degrees=True).as_matrix() @ base_target[:3, :3]
            move = _move_arm_to_recorded_ee_goal(self.ctx, arm, target, label="object_approach_aligned")
            if move["reached"]:
                return _outcome(stage, True, "ok", move=move, jaw_align_deg=round(float(delta_deg), 1))
        # Fallback to unmodified demonstrated approach pose
        move = _move_arm_to_recorded_ee_goal(self.ctx, arm, base_target, label="object_approach")
        return _outcome(stage, move["reached"], "ok" if move["reached"] else "object_approach_not_reached", move=move)

    def pickup(self, stage, _ctx):
        arm = stage.arm
        self.policy.load()
        self.task.set_instruction("Pick up the object.")
        start_pose = self.ctx.current_ee_matrix(arm)
        result = {}
        for attempt in range(2):
            with self.policy_guard(self.policy):
                result = _rollout_worldla_grasp(
                    self.task, self.policy, arm, max_steps=self.pickup_steps,
                    minimum_blocked_opening=0.0, abort_on_empty_close_steps=None,
                )
            if result.get("physical_grasp_confirmed"):
                break
            if attempt == 0:
                self.ctx.robot_backend.set_gripper(arm, 1.0)
                _move_arm_to_recorded_ee_goal(self.ctx, arm, start_pose, label="object_grasp_retry_reset")
                if hasattr(self.policy, "reset"):
                    self.policy.reset()
                self.task.step_lim = int(self.task.take_action_cnt) + max(600, self.pickup_steps + 300)
        if not result.get("physical_grasp_confirmed"):
            return {**result, "success": False, "reason": "object_grasp_not_confirmed"}
        attachment, info = _closure_attachment_for_arm(self.poses["object"], result["commands"], arm)
        return {
            **result, "success": True, "attachment": attachment.tolist(),
            "attachment_info": info, "attachment_source": "initial_RGBD_and_measured_closure",
        }

    def _preplace_candidates(self, stage, opening, scene, attachment):
        release_relation = np.asarray(stage.relations["goal"].T_reference_controlled)
        demonstrated = opening.pose @ release_relation
        release_xy = release_relation[:2, 3]
        # Orientation is free inside the open basket:
        # tier 0: upright (demonstrated + current grasp + Z-yaw sweeps)
        # tier 1: natural arm-side tilt (25/45/60 deg toward active arm base) when upright hits workspace ceiling
        cur_ee = self.ctx.current_ee_matrix(stage.arm)
        cur_obj_rot = (cur_ee @ attachment)[:3, :3]
        rotations = [(0, cur_obj_rot), (0, demonstrated[:3, :3]), (0, opening.pose[:3, :3])]
        for angle in (np.pi / 4, -np.pi / 4, np.pi / 2, -np.pi / 2, np.pi):
            c, s = np.cos(angle), np.sin(angle)
            rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            rotations.append((0, rz @ cur_obj_rot))
        tilt_sign = -1.0 if stage.arm == "left" else 1.0
        for tilt_deg in (25.0, 45.0, 60.0):
            R_tilt = _R.from_euler("y", tilt_sign * tilt_deg, degrees=True).as_matrix()
            for yaw_deg in (0.0, 45.0, -45.0, 90.0):
                R_yaw = _R.from_euler("z", yaw_deg, degrees=True).as_matrix()
                rotations.append((1, R_tilt @ R_yaw @ cur_obj_rot))
        inverse_attachment = np.linalg.inv(attachment)
        local_scene = opening.local_xy(scene)
        scene = scene[np.all(np.abs(local_scene) < opening.outer_half_xy + 0.055, axis=1)]
        for tier, rotation in rotations:
            object_goal = np.eye(4)
            object_goal[:3, :3] = rotation
            axis = opening.pose[:3, :3].T @ rotation[:, 2]
            extent = cylinder_half_extent(axis, self.radius, self.half_length)
            lower = opening.inner_lower_xy + extent[:2] + 0.007
            upper = opening.inner_upper_xy - extent[:2] - 0.007
            if np.any(lower > upper):
                continue
            x, y = np.meshgrid(np.linspace(lower[0], upper[0], 5), np.linspace(lower[1], upper[1], 9))
            grid = np.column_stack((x.ravel(), y.ravel()))
            positions = np.vstack([np.clip(release_xy, lower, upper), grid])
            order = np.argsort(np.linalg.norm(positions - release_xy, axis=1))
            z_levels = [float(demonstrated[2, 3])]
            rim_clear_z = float(opening.rim_z + extent[2] + 0.020)
            if rim_clear_z < z_levels[0] - 0.025:
                z_levels.append(rim_clear_z)
            for z_goal in z_levels:
                for local in positions[order]:
                    object_goal[:2, 3] = opening.pose[:2, 3] + opening.pose[:2, :2] @ local
                    object_goal[2, 3] = z_goal
                    ee = object_goal @ inverse_attachment
                    tcp = reconcile_recorded_ee_to_tcp(ee, self.ctx.calibration, stage.arm)
                    travel = max(0.0, opening.rim_z + 0.030 - (object_goal[2, 3] - extent[2]))
                    above = ee.copy()
                    above[2, 3] += travel
                    clear, audit = vertical_clearance(
                        opening, scene, object_goal, tcp[:3, 3], self.radius, self.half_length, travel,
                    )
                    audit["target_object_center_m"] = object_goal[:3, 3].tolist()
                    audit["tilt_tier"] = tier
                    yield clear, above, ee, audit

    def place(self, stage):
        arm = stage.arm
        attachment = self.ctx.attachments[arm]
        if attachment is None:
            return _outcome(stage, False, "missing_runtime_object_attachment")
        view = _rgbd(self.task)
        opening = self._basket(view, "before_object_place")
        _, _, _, _, grid, valid = view
        scene = grid[valid]
        all_cands = list(self._preplace_candidates(stage, opening, scene, attachment))
        strict_cands = [c for c in all_cands if c[0]]
        if strict_cands:
            upright = [c for c in strict_cands if c[3].get("tilt_tier", 0) == 0]
            tilted = [c for c in strict_cands if c[3].get("tilt_tier", 0) > 0]
            ranked = upright[:4] + tilted[:8] + upright[4:8]
        else:
            tcp_clear = [
                c for c in all_cands
                if c[3].get("contained_footprint") and c[3].get("obstructing_tcp_points", 1) == 0
            ]
            key_fn = lambda c: (c[3].get("obstructing_object_points", 999999), -c[3].get("floor_samples", 0))
            upright = sorted([c for c in tcp_clear if c[3].get("tilt_tier", 0) == 0], key=key_fn)
            tilted = sorted([c for c in tcp_clear if c[3].get("tilt_tier", 0) > 0], key=key_fn)
            ranked = upright[:4] + tilted[:10]
        attempts = [c[3] for c in ranked]
        planned = 0
        for clear, above, ee, audit in ranked:
            planned += 1
            audit["preplace"] = _move_arm_to_recorded_ee_goal(self.ctx, arm, above, label="basket_above")
            if not audit["preplace"]["reached"]:
                if planned >= 12:
                    break
                continue
            audit["descent"] = _move_arm_to_recorded_ee_goal(self.ctx, arm, ee, label="basket_descend")
            actual = self.ctx.current_ee_matrix(arm)
            tcp = reconcile_recorded_ee_to_tcp(actual, self.ctx.calibration, arm)
            clear_now, audit["actual_clearance"] = vertical_clearance(
                opening, scene, actual @ attachment, tcp[:3, 3], self.radius, self.half_length, 0.0,
            )
            if not clear_now or not audit["descent"]["reached"]:
                audit["forced_release"] = True
                self.forced_release = True
            if not self.ctx.robot_backend.set_gripper(arm, stage.gripper_open_value):
                audit["recovery"] = _move_arm_to_recorded_ee_goal(self.ctx, arm, above, label="basket_recover")
                return _outcome(stage, False, "object_release_failed", attempts=attempts)
            self.last_release_center = (actual @ attachment)[:3, 3]
            self.ctx.attachments[arm] = self.ctx.held_objects[arm] = None
            audit["retreat"] = _move_arm_to_recorded_ee_goal(self.ctx, arm, above, label="basket_retreat")
            return _outcome(
                stage, audit["retreat"]["reached"],
                "ok" if audit["retreat"]["reached"] else "basket_retreat_failed", attempts=attempts,
            )
        return _outcome(stage, False, "no_measured_clear_basket_corridor", attempts=attempts)

    def _handle_hover(self, arm, target, rail, label):
        move = _move_arm_to_recorded_ee_goal(self.ctx, arm, target, label=label)
        tcp = reconcile_recorded_ee_to_tcp(self.ctx.current_ee_matrix(arm), self.ctx.calibration, arm)
        rail_center = np.median(rail, axis=0)
        move["measured_tcp_standoff_m"] = float(tcp[2, 3] - rail_center[2])
        move["measured_tcp_planar_error_m"] = float(np.linalg.norm(tcp[:2, 3] - rail_center[:2]))
        move["safe_hover"] = bool(
            move["moved"] and move["pos_err_m"] <= 0.038 and move["rot_err_deg"] <= 25.0
            and move["measured_tcp_standoff_m"] >= 0.027
            and move["measured_tcp_planar_error_m"] <= 0.067
        )
        return move

    def grasp_handle(self, stage):
        arm = stage.arm
        relation = stage.relations["closure"]
        handle = self.poses["basket_handle"]
        rail = self.clouds["basket_handle"]
        nominal = handle @ np.asarray(relation.T_reference_controlled)
        nominal_tcp = reconcile_recorded_ee_to_tcp(nominal, self.ctx.calibration, arm)
        local_tcp = handle[:3, :3].T @ (nominal_tcp[:3, 3] - handle[:3, 3])
        rail_local = (rail - handle[:3, 3]) @ handle[:3, :3]
        rail_limits = np.quantile(rail_local[:, 0], [0.15, 0.85])
        attempts = []
        for roll, offset in ((False, 0.0), (False, 0.018), (False, -0.018),
                             (True, 0.0), (True, 0.018), (True, -0.018)):
            goal_tcp = np.array([
                np.clip(local_tcp[0] + offset, *rail_limits),
                np.median(rail_local[:, 1]) + np.clip(local_tcp[1], -0.005, 0.005),
                np.median(rail_local[:, 2]) - 0.004,
            ])
            goal_tcp = handle[:3, 3] + handle[:3, :3] @ goal_tcp
            closure = nominal.copy()
            if roll:
                closure[:3, :3] = closure[:3, :3] @ np.diag([1.0, -1.0, -1.0])
            tcp = reconcile_recorded_ee_to_tcp(closure, self.ctx.calibration, arm)
            closure[:3, 3] += goal_tcp - tcp[:3, 3]
            hover = closure.copy()
            hover[2, 3] += 0.048
            attempt = {"jaw_flip": roll, "rail_offset_m": offset}
            attempts.append(attempt)
            attempt["hover"] = self._handle_hover(arm, hover, rail, "basket_handle_hover")
            if not attempt["hover"]["safe_hover"]:
                continue
            attempt["closure"] = _move_arm_to_recorded_ee_goal(self.ctx, arm, closure, label="basket_handle_closure")
            actual = self.ctx.current_ee_matrix(arm)
            actual_tcp = reconcile_recorded_ee_to_tcp(actual, self.ctx.calibration, arm)
            gap = float(np.min(np.linalg.norm(rail - actual_tcp[:3, 3], axis=1)))
            attempt["contact_gap_m"] = gap
            if not attempt["closure"]["reached"] or gap > 0.017:
                attempt["recovery"] = self._handle_hover(arm, hover, rail, "basket_handle_retry_hover")
                if not attempt["recovery"]["safe_hover"]:
                    break
                continue
            if not self.ctx.robot_backend.set_gripper(arm, 0.0):
                return _outcome(stage, False, "handle_gripper_close_failed", attempts=attempts)
            aperture = measured_gripper_opening(self.task.robot, arm)
            self.ctx.held_objects[arm] = "basket"
            self.ctx.attachments[arm] = np.linalg.solve(self.ctx.current_ee_matrix(arm), self.poses["basket"])
            return _outcome(stage, True, attempts=attempts, measured_opening=aperture, requires_visual_confirmation=True)
        return _outcome(stage, False, "measured_handle_closure_not_reached", attempts=attempts)

    def lift(self, stage):
        arm = stage.arm
        start = self.ctx.current_ee_matrix(arm)
        delta = np.asarray(stage.motion_delta_xyz_m, dtype=float)
        if delta.shape != (3,) or not 0.025 <= delta[2] <= 0.14:
            return _outcome(stage, False, "invalid_demonstrated_basket_lift")
        trial = start.copy()
        trial[2, 3] += 0.022
        trial_move = _move_arm_to_recorded_ee_goal(self.ctx, arm, trial, label="basket_trial_lift")
        if not trial_move["reached"]:
            return _outcome(stage, False, "basket_trial_lift_not_reached", move=trial_move)
        view = _rgbd(self.task)
        trial_opening = self._basket(view, "basket_trial_lift")
        dz = trial_opening.floor_z - self.baseline.floor_z
        ee_dz = self.ctx.current_ee_matrix(arm)[2, 3] - start[2, 3]
        if not 0.009 <= dz <= ee_dz + 0.018:
            return _outcome(stage, False, "basket_did_not_follow_gripper", visual_lift_m=dz, ee_lift_m=ee_dz)
        target = start.copy()
        target[:3, 3] += delta
        lifted = _move_arm_to_recorded_ee_goal(self.ctx, arm, target, label="basket_loaded_lift")
        if not lifted["reached"]:
            return _outcome(stage, False, "basket_final_lift_not_reached", move=lifted, trial_visual_lift_m=dz)
        view = _rgbd(self.task)
        end = self._basket(view, "basket_final_lift")
        basket_lift = end.floor_z - self.baseline.floor_z
        confirmed = basket_lift > 0.02
        return _outcome(
            stage, confirmed, "ok" if confirmed else "loaded_basket_lift_not_confirmed",
            basket_lift_m=basket_lift, trial_visual_lift_m=dz, move=lifted,
        )

    def execute(self, stage, ctx):
        if stage.stage_id == "object_approach":
            return self.approach_object(stage)
        if stage.stage_id == "object_grasp":
            res = self.pickup(stage, ctx)
            if not res.get("success"):
                return _outcome(stage, False, str(res.get("reason") or "object_grasp_not_confirmed"), vla=res)
            self.ctx.attachments[stage.arm] = np.asarray(res["attachment"], dtype=float)
            self.ctx.held_objects[stage.arm] = "object"
            return _outcome(stage, True, "ok", vla=res)
        if stage.stage_id == "object_place":
            return self.place(stage)
        if stage.stage_id == "basket_handle_approach":
            view = _rgbd(self.task)
            try:
                cand = self._basket(view, "after_object_release_basket")
                # Reject floating-arm mis-segmentation (>8cm above table or >20cm jump)
                if self.last_opening is not None and self.ctx.table_z is not None and cand.floor_z > self.ctx.table_z + 0.08:
                    raise ValueError("resegmented_basket_above_table")
                self.baseline = cand
            except ValueError:
                if self.last_opening is None:
                    raise
                self.baseline = self.last_opening
                self.poses["basket"] = self.baseline.pose
            obj_points = self._inside_object(view, self.baseline, "after_object_release_obj", self.last_release_center)
            self.obj_inside_center = np.median(obj_points, axis=0)
            try:
                self.poses["basket_handle"], self.clouds["basket_handle"] = _measure_handle(
                    self.baseline, view[4], view[5],
                )
            except ValueError:
                if self.initial_handle is None:
                    raise
                self.poses["basket_handle"], self.clouds["basket_handle"] = self.initial_handle
            relation = stage.relations["approach"]
            base_target = self.poses["basket_handle"] @ np.asarray(relation.T_reference_controlled)
            move = None
            for roll, dz in ((False, 0.0), (True, 0.0), (False, -0.02), (True, -0.02)):
                target = base_target.copy()
                if roll:
                    target[:3, :3] = target[:3, :3] @ np.diag([1.0, -1.0, -1.0])
                target[2, 3] += dz
                move = self._handle_hover(stage.arm, target, self.clouds["basket_handle"], "basket_handle_precontact")
                if move["safe_hover"]:
                    break
            return _outcome(stage, move["safe_hover"],
                            "ok" if move["safe_hover"] else "handle_precontact_not_reached", move=move)
        if stage.stage_id == "basket_handle_grasp":
            return self.grasp_handle(stage)
        if stage.stage_id == "basket_lift":
            return self.lift(stage)
        return execute_stage(stage, ctx)


def run_place_object_basket_compiled_episodes(
    plan, calibration, *, output_dir, task_config_name="demo_clean", episodes=1, seed=0,
    pickup_steps=160, worldla_model_dir=DEFAULT_WORLDLA_MODEL_DIR,
    worldla_asset_checkpoint=DEFAULT_WORLDLA_ASSET_CKPT, right_plan=None,
):
    required = {
        "object_approach": ("approach",), "object_grasp": ("precontact",),
        "object_place": ("goal", "settled_goal"), "object_arm_clear": ("approach",),
        "basket_handle_approach": ("approach",), "basket_handle_grasp": ("closure",),
        "basket_lift": (),
    }
    plans = {}
    for candidate in (plan, right_plan):
        if candidate is None:
            continue
        if candidate.task != "place_object_basket":
            raise ValueError(f"Expected place_object_basket plan, got {candidate.task}")
        stages = candidate.stage_map()
        for name, relations in required.items():
            if name not in stages or any(key not in stages[name].relations for key in relations):
                raise ValueError(f"Object Basket rule is missing {name} or one of {relations}")
        arm = stages["object_grasp"].arm
        if arm not in ("left", "right") or arm in plans:
            raise ValueError(f"Duplicate or invalid Object Basket pickup arm: {arm}")
        plans[arm] = candidate

    output_dir = Path(output_dir).resolve()
    worldla_model_dir = Path(worldla_model_dir).resolve()
    worldla_asset_checkpoint = Path(worldla_asset_checkpoint).resolve()
    original_cwd = Path.cwd()
    rows = []
    worker = None
    try:
        os.chdir(ROBOTWIN_ROOT)
        from envs.place_object_basket import place_object_basket
        from envs.utils.create_actor import UnStableError
        from scripts.run_place_empty_cup_vision import load_task_args

        cfg = load_task_args(
            ROBOTWIN_ROOT / f"env_cfg/task_config/{task_config_name}.yml",
            task_name="place_object_basket",
        )
        cfg.update(
            need_plan=True, render_freq=0, eval_mode=True, save_data=False,
            camera_shader_dir="default", fast_eval_mode=True,
            eval_video_log=False, eval_video_save_dir=None, head_camera_only=False,
        )
        cfg["camera"].update(collect_head_camera=True, collect_wrist_camera=True)
        cfg["data_type"].update(
            rgb=True, depth=True, endpose=True, qpos=True,
            mesh_segmentation=False, actor_segmentation=False,
        )
        policy_guard = _load_pillbottle_script().policy_without_truth
        worker = UnifiedPerceptionWorker(ULA_ROOT, output_dir / "vision_worker")
        policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)
        next_seed = seed
        for index in range(episodes):
            started = time.perf_counter()
            ep_seed = next_seed
            while True:
                task = place_object_basket()
                try:
                    task.setup_demo(now_ep_num=index, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:  # 按类名判定，跨模块类对象可能不一致
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(f"[place_object_basket] ep={index} seed={ep_seed} UnStableError ({exc}), skipping seed", flush=True)
                    try:
                        task.close_env()
                    except Exception:
                        pass
                    ep_seed += 1
                    if ep_seed > seed + episodes + 120:
                        raise
            directory = output_dir / f"episode_{index:03d}_seed{ep_seed}"
            directory.mkdir(parents=True, exist_ok=True)
            stage = "setup"
            setup = False
            success = None
            selected_arm = None
            obj_name = getattr(task, "object_name", None)
            obj_id = getattr(task, "object_id", None)
            try:
                setup = True
                task.step_lim = max(pickup_steps + 250, 550)
                task.set_instruction(INSTRUCTION)
                stage = "initial_perception"
                with ObjectTruthTerminationGuard(task):
                    episode = ObjectBasketEpisode(task, calibration, policy, worker, directory, pickup_steps, policy_guard)
                    selected_arm = episode.initial_observation()
                    if selected_arm not in plans:
                        raise ValueError(f"missing_rule_for_observed_{selected_arm}_pickup")
                    result = CompiledRuleRunner(
                        plans[selected_arm], episode.ctx, stage_executor=episode.execute,
                    ).run()
            except Exception as exc:
                result = {
                    "controller_complete": False, "failure_stage": stage,
                    "failure_reason": f"{type(exc).__name__}:{exc}", "stages": [],
                }
            finally:
                if setup:
                    try:
                        success = bool(task.check_success())
                    except Exception as exc:
                        result["evaluation_error"] = f"{type(exc).__name__}:{exc}"
                try:
                    task.close_env(clear_cache=True)
                except Exception as exc:
                    result["cleanup_error"] = f"{type(exc).__name__}:{exc}"
                import gc, torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            row = dict(
                episode=index, seed=ep_seed, object_name=obj_name, object_id=obj_id,
                pickup_arm=selected_arm, task_success=success,
                controller_complete=result["controller_complete"],
                failure_stage=result["failure_stage"], failure_reason=result["failure_reason"],
                final_evaluation={"official_success": success},
                elapsed_s=round(time.perf_counter() - started, 3),
            )
            (directory / "result.json").write_text(json.dumps({"summary": row, "compiled_run": result}, indent=2))
            rows.append(row)
            print(f"[place_object_basket ep={index} seed={ep_seed}] {row}", flush=True)
    finally:
        if worker is not None:
            worker.close()
        os.chdir(original_cwd)
    completed = sum(row["task_success"] is True for row in rows)
    summary = dict(
        task="place_object_basket", episodes=len(rows), task_success=completed,
        success_rate=completed / len(rows) if rows else 0.0, rows=rows,
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
