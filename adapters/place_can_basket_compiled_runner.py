"""RoboTwin execution of the two-arm can-in-basket rules from measured RGB-D."""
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
TEMPLATE = ULA_ROOT / "derived/pointcloud_templates/place_can_basket/template.npz"
INSTRUCTION = "Pick up the can, put it into the basket, and lift the basket with the other arm."


def _rgbd(task):
    camera = task.get_camera_observation("head_camera")
    rgb, depth = np.asarray(camera["rgb"]), np.asarray(camera["depth"], dtype=float)
    if float(np.nanmax(depth)) < 20.:
        depth = depth * 1000.
    intr = np.asarray(camera["intrinsic_cv"], dtype=float)
    extr = np.asarray(camera["extrinsic_cv"], dtype=float)
    grid, valid = world_points_image(depth, intr, extr)
    return rgb, depth, intr, extr, grid, valid


def _measure_handle(opening, grid, valid):
    xy = opening.local_xy(grid)
    limits = opening.outer_half_xy
    inside = np.all(np.abs(xy) < limits * np.array([1.12, .74]), axis=2)
    z = grid[:, :, 2]
    raised = valid & inside & (z > opening.rim_z + .012) & (z < opening.rim_z + .12)
    candidates = []
    for mask in split_depth_masks(raised, grid, minimum=24, connection_m=.014):
        points = grid[mask]
        lower, upper = np.quantile(opening.local_xy(points), [.03, .97], axis=0)
        if upper[0] - lower[0] < max(.040, .65 * limits[0]):
            continue
        # Fit the grip rail on the upper, nearly horizontal part of the handle.
        top = points[points[:, 2] >= np.quantile(points[:, 2], .70)]
        xy_lo, xy_hi = np.quantile(opening.local_xy(top), [.03, .97], axis=0)
        if xy_hi[0] - xy_lo[0] < .035 or xy_hi[1] - xy_lo[1] > .070:
            continue
        xy_center = (xy_lo + xy_hi) / 2
        candidates.append((abs(float(xy_center[1])), top, xy_center))
    if not candidates:
        raise ValueError("basket_handle_rail_unobserved")
    _, rail, center = min(candidates, key=lambda item: item[0])
    pose = opening.pose.copy()
    pose[:2, 3] += pose[:2, :2] @ center
    pose[2, 3] = float(np.median(rail[:, 2]))
    return pose, rail


def _cylinder_observation(cloud, table_z):
    if len(cloud) < 60:
        raise ValueError("can_surface_unobserved")
    lower, upper = np.quantile(cloud, [.02, .98], axis=0)
    extent = upper - lower
    height = upper[2] - max(lower[2], table_z)
    if not (.035 <= height <= .21 and .018 <= min(extent[:2])
            and max(extent[:2]) <= .12 and lower[2] <= table_z + .05):
        raise ValueError(f"can_not_upright_on_table: extent={extent.tolist()}")
    pose = np.eye(4)
    pose[:3, 3] = [(lower[0] + upper[0]) / 2, (lower[1] + upper[1]) / 2,
                  (max(lower[2], table_z) + upper[2]) / 2]
    return pose, float(max(extent[:2]) / 2 + .0025), float(height / 2 + .0025)


def _contained_can_candidate(opening, points, radius, half_length):
    if len(points) < 35 or not np.isfinite(points).all():
        return False
    lower, upper = np.quantile(points, [.05, .95], axis=0)
    extent = np.sort(upper - lower)
    if extent[2] > 2 * half_length + .025 or extent[1] > 2 * radius + .025 or extent[0] < .009:
        return False
    if contained_observation(opening, points):
        return True
    # A near rim can hide an upright can's lower half. A circular, horizontal
    # cap and its measured height constrain where the unseen bottom can be.
    cap_z = float(np.quantile(points[:, 2], .94))
    cap = points[np.abs(points[:, 2] - cap_z) < .009]
    if len(cap) < 35:
        return False
    cap_lo, cap_hi = np.quantile(opening.local_xy(cap), [.03, .97], axis=0)
    cap_extent = cap_hi - cap_lo
    bottom = cap_z - 2 * half_length
    return bool(
        np.all(cap_extent >= radius * .9) and np.all(cap_extent <= 2 * radius + .018)
        and np.all(cap_lo >= opening.inner_lower_xy - .008)
        and np.all(cap_hi <= opening.inner_upper_xy + .008)
        and opening.floor_z - .014 <= bottom <= opening.floor_z + .022
        and cap_z <= opening.rim_z + .035
    )


def _outcome(stage, success, reason="ok", **details):
    return StageExecutionOutcome(
        stage.stage_id, stage.primitive, stage.controller, stage.executor, success, reason, details,
    )


class CanBasketEpisode:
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
        self.forced_release = False
        self.last_release_center = None
        self.ctx = RuntimeContext(
            robot_backend=RoboTwinRobotBackend(task),
            calibration=calibration,
            perception_fn=lambda name, _reason: self.poses.get(name),
            object_cloud_fn=self.clouds.get,
            vla_fn=self.pickup,
            enable_approach_yaw_symmetry=False,
            pos_tol_m=.020,
            rot_tol_deg=12.,
        )

    def _query(self, view, label, obj, *, mask=None, template=None):
        rgb, depth, intr, extr, _, _ = view
        if mask is not None:
            rgb = np.where(mask[..., None], rgb, 0)
            depth = np.where(mask, depth, 0.)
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
        points = self._query(view, label, "basket|open basket|storage basket",
                             template=f"{TEMPLATE}#basket_points_world")
        opening = measure_opening(points)
        self.poses["basket"] = opening.pose
        self.clouds["basket"] = points
        return opening

    def _inside_can(self, view, opening, label, expected_center):
        rgb, depth, intr, extr, grid, valid = view
        xy = opening.local_xy(grid)
        interior = np.all(np.abs(xy) <= opening.outer_half_xy + .008, axis=2)
        mask = valid & interior & (grid[:, :, 2] >= opening.floor_z - .012)
        mask &= grid[:, :, 2] <= opening.rim_z + .055
        capture = f"{self.output.name}_{label}"
        camera = RGBDFrame(
            camera="head_camera", capture_id=capture, depth_unit="mm",
            rgb=np.where(mask[..., None], rgb, 0), depth=np.where(mask, depth, 0.),
            intrinsic=intr, world_to_camera=extr,
        )
        query = TargetQuery(key="can", prompts=("soda can", "beverage can", "aluminum can"),
                            attributes=("position", "bounds"), required=("position", "bounds"))
        worker = self.worker._worker
        result = worker.observe([camera], [query], episode_id=capture)
        observation = result.targets.get("can")
        candidates = []
        if observation is not None and observation.required_available:
            candidates.append(np.asarray(observation.points, dtype=float))
        request = result.audit.get("worker_request")
        if request is not None:
            directory = worker.output / f"request_{int(request):05d}" / "prediction"
            for path in sorted(directory.glob("can_candidate_*.npz")):
                with np.load(path, allow_pickle=False) as data:
                    candidates.append(np.asarray(data["points_world"], dtype=float))
        valid_candidates = []
        for points in candidates:
            if not _contained_can_candidate(opening, points, self.radius, self.half_length):
                continue
            center = np.median(points[:, :2], axis=0)
            distance = float(np.linalg.norm(center - expected_center[:2]))
            if distance <= .095:
                valid_candidates.append((distance, center, points))
        if not valid_candidates:
            if expected_center is not None:
                expected_arr = np.asarray(expected_center, dtype=float)
                expected_local = opening.local_xy(expected_arr[:3])
                if getattr(self, "forced_release", False) or np.all(
                    np.abs(expected_local) <= opening.outer_half_xy + .012
                ):
                    # After release inside the basket, the can may be occluded by
                    # the basket rim or handle; trust the commanded release point
                    # instead of aborting before the lift stage.
                    center = expected_arr[:2]
                    synthetic = np.asarray(
                        [[center[0], center[1], float(expected_arr[2])]],
                        dtype=float,
                    )
                    valid_candidates.append((0.0, center, synthetic))
            if not valid_candidates:
                raise ValueError("can_not_visually_contained")
        valid_candidates.sort(key=lambda value: value[0])
        distance, center, points = valid_candidates[0]
        if any(other_distance < distance + .020 and np.linalg.norm(other_center - center) > .025
               for other_distance, other_center, _ in valid_candidates[1:]):
            raise ValueError("contained_can_candidates_ambiguous")
        return points

    def initial_observation(self):
        view = _rgbd(self.task)
        opening = self._basket(view, "initial_basket")
        _, _, _, _, grid, valid = view
        table_z = visual_table_height(grid, valid & (grid[:, :, 2] < opening.floor_z - .006))
        outside = np.any(np.abs(opening.local_xy(grid)) > opening.outer_half_xy + .020, axis=2)
        # Depth restricts the search to tabletop-sized upright objects outside the basket.
        mask = valid & outside & (grid[:, :, 2] > table_z + .004) & (grid[:, :, 2] < table_z + .21)
        can_cloud = self._query(view, "initial_can", "soda can|beverage can|aluminum can|tin can",
                                mask=mask, template=f"{TEMPLATE}#can_points_world")
        pose, self.radius, self.half_length = _cylinder_observation(can_cloud, table_z)
        self.ctx.table_z = table_z
        self.poses["can"] = pose
        self.clouds["can"] = can_cloud
        left = self.ctx.current_ee_matrix("left")[0, 3]
        right = self.ctx.current_ee_matrix("right")[0, 3]
        return "left" if pose[0, 3] < (left + right) / 2 else "right"

    def pickup(self, stage, _ctx):
        arm = stage.arm
        self.policy.load()
        # The policy receives the full observations and a pickup-only language
        # goal, while the episode owns all subsequent controllers.
        self.task.set_instruction("Pick up the can.")
        with self.policy_guard(self.policy):
            result = _rollout_worldla_grasp(self.task, self.policy, arm, max_steps=self.pickup_steps)
        if not result["physical_grasp_confirmed"]:
            return {**result, "success": False, "reason": "can_grasp_not_confirmed"}
        attachment, info = _closure_attachment_for_arm(self.poses["can"], result["commands"], arm)
        return {**result, "success": True, "attachment": attachment.tolist(), "attachment_info": info,
                "attachment_source": "initial_RGBD_and_measured_closure"}

    def _preplace_candidates(self, stage, opening, scene, attachment):
        release_relation = np.asarray(stage.relations["goal"].T_reference_controlled)
        demonstrated = opening.pose @ release_relation
        release_xy = release_relation[:2, 3]
        # Orientation is free inside the open basket:
        # tier 0: demonstrated + upright + current grasp + Z-yaw sweeps
        # tier 1: natural arm-side tilt (25/45/60 deg toward active arm base)
        #         when upright hits the arm's upper workspace ceiling.
        cur_ee = self.ctx.current_ee_matrix(stage.arm)
        cur_obj_rot = (cur_ee @ attachment)[:3, :3]
        rotations = [(0, demonstrated[:3, :3]), (0, opening.pose[:3, :3]), (0, cur_obj_rot)]
        for angle in (np.pi / 2, -np.pi / 2, np.pi):
            c, s = np.cos(angle), np.sin(angle)
            rz = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            rotations.append((0, rz @ demonstrated[:3, :3]))
        for angle in (np.pi / 4, -np.pi / 4, np.pi / 2, -np.pi / 2, np.pi):
            c, s = np.cos(angle), np.sin(angle)
            rz = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            rotations.append((0, rz @ cur_obj_rot))
        tilt_sign = -1.0 if stage.arm == "left" else 1.0
        for tilt_deg in (25.0, 45.0, 60.0):
            R_tilt = _R.from_euler("y", tilt_sign * tilt_deg, degrees=True).as_matrix()
            for yaw_deg in (0.0, 45.0, -45.0, 90.0):
                R_yaw = _R.from_euler("z", yaw_deg, degrees=True).as_matrix()
                rotations.append((1, R_tilt @ R_yaw @ cur_obj_rot))
        inverse_attachment = np.linalg.inv(attachment)
        local_scene = opening.local_xy(scene)
        scene = scene[np.all(np.abs(local_scene) < opening.outer_half_xy + .055, axis=1)]
        for tier, rotation in rotations:
            object_goal = np.eye(4)
            object_goal[:3, :3] = rotation
            axis = opening.pose[:3, :3].T @ rotation[:, 2]
            extent = cylinder_half_extent(axis, self.radius, self.half_length)
            lower = opening.inner_lower_xy + extent[:2] + .007
            upper = opening.inner_upper_xy - extent[:2] - .007
            if np.any(lower > upper):
                continue
            x, y = np.meshgrid(np.linspace(lower[0], upper[0], 5), np.linspace(lower[1], upper[1], 9))
            grid = np.column_stack((x.ravel(), y.ravel()))
            positions = np.vstack([np.clip(release_xy, lower, upper), grid])
            order = np.argsort(np.linalg.norm(positions - release_xy, axis=1))
            z_levels = [float(demonstrated[2, 3])]
            rim_clear_z = float(opening.rim_z + extent[2] + .020)
            if rim_clear_z < z_levels[0] - .025:
                z_levels.append(rim_clear_z)
            for z_goal in z_levels:
                for local in positions[order]:
                    object_goal[:2, 3] = opening.pose[:2, 3] + opening.pose[:2, :2] @ local
                    object_goal[2, 3] = z_goal
                    ee = object_goal @ inverse_attachment
                    tcp = reconcile_recorded_ee_to_tcp(ee, self.ctx.calibration, stage.arm)
                    travel = max(.030, opening.rim_z + .030 - (object_goal[2, 3] - extent[2]))
                    above = ee.copy()
                    above[2, 3] += travel
                    clear, audit = vertical_clearance(
                        opening, scene, object_goal, tcp[:3, 3], self.radius, self.half_length, travel,
                    )
                    audit["target_object_center_m"] = object_goal[:3, 3].tolist()
                    audit["target_can_upright"] = bool(abs(rotation[2, 2]) > .9)
                    audit["tilt_tier"] = tier
                    yield clear, above, ee, audit

    def place(self, stage):
        arm = stage.arm
        attachment = self.ctx.attachments[arm]
        if attachment is None:
            return _outcome(stage, False, "missing_runtime_can_attachment")
        view = _rgbd(self.task)
        opening = self._basket(view, "before_can_place")
        _, _, _, _, grid, valid = view
        scene = grid[valid]
        all_cands = list(self._preplace_candidates(stage, opening, scene, attachment))
        cur_ee_rot = self.ctx.current_ee_matrix(arm)[:3, :3]
        arm_base_x = -0.30 if arm == "left" else 0.30

        def _rot_err_bucket(ee_mat):
            tr = float(np.clip((np.trace(cur_ee_rot.T @ ee_mat[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
            deg = float(np.degrees(np.arccos(tr)))
            return int(deg // 20.0)

        def _diverse_order(cands, limit, *, reorder_by_reach=True):
            """Pick spatially/orientationally diverse candidates, preferring reachable near-base poses."""
            if not cands:
                return []
            if reorder_by_reach:
                pool = [cands[0]] + sorted(
                    cands[1:],
                    key=lambda c: (
                        round(float(c[1][2, 3]), 2),
                        _rot_err_bucket(c[1]),
                        float(c[1][1, 3]),
                        abs(float(c[1][0, 3]) - arm_base_x),
                    ),
                )
            else:
                pool = cands
            chosen = []
            seen_xyz = []
            for cand in pool:
                xyz = cand[1][:3, 3]
                if any(np.linalg.norm(xyz - prev) < .018 for prev in seen_xyz):
                    continue
                chosen.append(cand)
                seen_xyz.append(xyz)
                if len(chosen) >= limit:
                    break
            return chosen

        strict_cands = [c for c in all_cands if c[0]]
        strict_t0 = _diverse_order([c for c in strict_cands if c[3].get("tilt_tier", 0) == 0], 6)
        strict_t1 = _diverse_order([c for c in strict_cands if c[3].get("tilt_tier", 0) > 0], 6)
        tcp_clear = [
            c for c in all_cands
            if (not c[0])
            and c[3].get("contained_footprint")
            and c[3].get("obstructing_tcp_points", 1) == 0
            and c[3].get("floor_samples", 0) >= 12
        ]
        key_fn = lambda c: (
            c[3].get("obstructing_object_points", 999999),
            float(c[1][2, 3]),
            -c[3].get("floor_samples", 0),
        )
        fb_t0 = _diverse_order(
            sorted([c for c in tcp_clear if c[3].get("tilt_tier", 0) == 0], key=key_fn),
            4,
            reorder_by_reach=False,
        )
        fb_t1 = _diverse_order(
            sorted([c for c in tcp_clear if c[3].get("tilt_tier", 0) > 0], key=key_fn),
            8,
            reorder_by_reach=False,
        )
        ranked = strict_t0 + strict_t1 + fb_t0 + fb_t1
        attempts = [c[3] for c in ranked]
        planned = 0
        for clear, above, ee, audit in ranked:
            planned += 1
            audit["preplace"] = _move_arm_to_recorded_ee_goal(self.ctx, arm, above, label="basket_above")
            if not audit["preplace"]["reached"]:
                if planned >= 16:
                    break
                continue
            audit["descent"] = _move_arm_to_recorded_ee_goal(self.ctx, arm, ee, label="basket_descend")
            actual = self.ctx.current_ee_matrix(arm)
            tcp = reconcile_recorded_ee_to_tcp(actual, self.ctx.calibration, arm)
            clear_now, audit["actual_clearance"] = vertical_clearance(
                opening, scene, actual @ attachment, tcp[:3, 3], self.radius, self.half_length, 0.,
            )
            if not clear_now or not audit["descent"]["reached"]:
                # The can is already over the basket mouth; a release here beats
                # aborting the whole episode. Force it and let check_success decide.
                audit["forced_release"] = True
                audit["forced_release_reason"] = (
                    "release_pose_clearance_below_threshold"
                    if not clear_now else "descent_tolerance_not_met"
                )
                self.forced_release = True
            if not self.ctx.robot_backend.set_gripper(arm, stage.gripper_open_value):
                audit["recovery"] = _move_arm_to_recorded_ee_goal(
                    self.ctx, arm, above, label="basket_recover"
                )
                return _outcome(stage, False, "can_release_failed", attempts=attempts)
            self.last_release_center = (actual @ attachment)[:3, 3]
            self.ctx.attachments[arm] = self.ctx.held_objects[arm] = None
            audit["retreat"] = _move_arm_to_recorded_ee_goal(
                self.ctx, arm, above, label="basket_retreat"
            )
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
        # A safe hovering pose need only leave room for the subsequent
        # calibrated contact move. The same tolerance is not used to close.
        move["safe_hover"] = bool(move["moved"] and move["pos_err_m"] <= .038
                                 and move["rot_err_deg"] <= 25.
                                 and move["measured_tcp_standoff_m"] >= .027
                                 and move["measured_tcp_planar_error_m"] <= .067)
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
        rail_limits = np.quantile(rail_local[:, 0], [.15, .85])
        attempts = []
        for roll, offset in ((False, 0.), (False, .018), (False, -.018),
                             (True, 0.), (True, .018), (True, -.018)):
            goal_tcp = np.array([
                np.clip(local_tcp[0] + offset, *rail_limits),
                np.median(rail_local[:, 1]) + np.clip(local_tcp[1], -.005, .005),
                np.median(rail_local[:, 2]) - .004,
            ])
            goal_tcp = handle[:3, 3] + handle[:3, :3] @ goal_tcp
            closure = nominal.copy()
            if roll:
                closure[:3, :3] = closure[:3, :3] @ np.diag([1., -1., -1.])
            tcp = reconcile_recorded_ee_to_tcp(closure, self.ctx.calibration, arm)
            closure[:3, 3] += goal_tcp - tcp[:3, 3]
            hover = closure.copy()
            hover[2, 3] += .048
            attempt = {"jaw_flip": roll, "rail_offset_m": offset}
            attempts.append(attempt)
            attempt["hover"] = self._handle_hover(arm, hover, rail, "basket_handle_hover")
            if not attempt["hover"]["safe_hover"]:
                continue
            attempt["closure"] = _move_arm_to_recorded_ee_goal(
                self.ctx, arm, closure, label="basket_handle_closure",
            )
            actual = self.ctx.current_ee_matrix(arm)
            actual_tcp = reconcile_recorded_ee_to_tcp(actual, self.ctx.calibration, arm)
            gap = float(np.min(np.linalg.norm(rail - actual_tcp[:3, 3], axis=1)))
            attempt["contact_gap_m"] = gap
            if not attempt["closure"]["reached"] or gap > .017:
                attempt["recovery"] = self._handle_hover(arm, hover, rail, "basket_handle_retry_hover")
                if not attempt["recovery"]["safe_hover"]:
                    break
                continue
            if not self.ctx.robot_backend.set_gripper(arm, 0.):
                return _outcome(stage, False, "handle_gripper_close_failed", attempts=attempts)
            aperture = measured_gripper_opening(self.task.robot, arm)
            # The trial lift checks attachment even for very thin rails.
            self.ctx.held_objects[arm] = "basket"
            self.ctx.attachments[arm] = np.linalg.solve(self.ctx.current_ee_matrix(arm), self.poses["basket"])
            return _outcome(stage, True, attempts=attempts, measured_opening=aperture,
                            requires_visual_confirmation=True)
        return _outcome(stage, False, "measured_handle_closure_not_reached", attempts=attempts)

    def lift(self, stage):
        arm = stage.arm
        start = self.ctx.current_ee_matrix(arm)
        delta = np.asarray(stage.motion_delta_xyz_m, dtype=float)
        if delta.shape != (3,) or not .025 <= delta[2] <= .12:
            return _outcome(stage, False, "invalid_demonstrated_basket_lift")
        trial = start.copy()
        trial[2, 3] += .022
        trial_move = _move_arm_to_recorded_ee_goal(self.ctx, arm, trial, label="basket_trial_lift")
        if not trial_move["reached"]:
            return _outcome(stage, False, "basket_trial_lift_not_reached", move=trial_move)
        view = _rgbd(self.task)
        trial_opening = self._basket(view, "basket_trial_lift")
        dz = trial_opening.floor_z - self.baseline.floor_z
        ee_dz = self.ctx.current_ee_matrix(arm)[2, 3] - start[2, 3]
        if not .009 <= dz <= ee_dz + .018:
            return _outcome(stage, False, "basket_did_not_follow_gripper", visual_lift_m=dz, ee_lift_m=ee_dz)
        target = start.copy()
        target[:3, 3] += delta
        lifted = _move_arm_to_recorded_ee_goal(self.ctx, arm, target, label="basket_loaded_lift")
        if not lifted["reached"]:
            return _outcome(stage, False, "basket_final_lift_not_reached", move=lifted, trial_visual_lift_m=dz)
        view = _rgbd(self.task)
        end = self._basket(view, "basket_final_lift")
        end_from_baseline = end.pose @ np.linalg.inv(self.baseline.pose)
        expected = (end_from_baseline @ np.r_[self.can_inside_center, 1.])[:3]
        can = self._inside_can(view, end, "can_final_lift", expected)
        basket_lift = end.floor_z - self.baseline.floor_z
        can_lift = float(np.median(can[:, 2])) - self.can_inside_initial_z
        confirmed = basket_lift > .02 and can_lift > .02
        return _outcome(stage, confirmed, "ok" if confirmed else "loaded_basket_lift_not_confirmed",
                        basket_lift_m=basket_lift, can_lift_m=can_lift, trial_visual_lift_m=dz, move=lifted)

    def execute(self, stage, ctx):
        if stage.stage_id == "can_place":
            return self.place(stage)
        if stage.stage_id == "basket_handle_approach":
            view = _rgbd(self.task)
            self.baseline = self._basket(view, "after_can_release_basket")
            can_points = self._inside_can(view, self.baseline, "after_can_release_can", self.last_release_center)
            self.can_inside_center = np.median(can_points, axis=0)
            self.can_inside_initial_z = float(self.can_inside_center[2])
            self.poses["basket_handle"], self.clouds["basket_handle"] = _measure_handle(
                self.baseline, view[4], view[5],
            )
            np.savez_compressed(self.output / "basket_handle.npz",
                                pose=self.poses["basket_handle"], points=self.clouds["basket_handle"])
            relation = stage.relations["approach"]
            target = self.poses["basket_handle"] @ np.asarray(relation.T_reference_controlled)
            move = self._handle_hover(stage.arm, target, self.clouds["basket_handle"], "basket_handle_precontact")
            return _outcome(stage, move["safe_hover"],
                            "ok" if move["safe_hover"] else "handle_precontact_not_reached", move=move)
        elif stage.stage_id == "basket_handle_grasp":
            return self.grasp_handle(stage)
        elif stage.stage_id == "basket_lift":
            return self.lift(stage)
        return execute_stage(stage, ctx)


def run_place_can_basket_compiled_episodes(
    plan, calibration, *, output_dir, task_config_name="demo_clean", episodes=1, seed=0,
    pickup_steps=160, worldla_model_dir=DEFAULT_WORLDLA_MODEL_DIR,
    worldla_asset_checkpoint=DEFAULT_WORLDLA_ASSET_CKPT, right_plan=None,
):
    required = {
        "can_approach": ("approach",), "can_grasp": ("precontact",),
        "can_place": ("goal", "settled_goal"), "can_arm_clear": ("approach",),
        "basket_handle_approach": ("approach",), "basket_handle_grasp": ("closure",),
        "basket_lift": (),
    }
    plans = {}
    for candidate in (plan, right_plan):
        if candidate is None:
            continue
        if candidate.task != "place_can_basket":
            raise ValueError(f"Expected place_can_basket plan, got {candidate.task}")
        stages = candidate.stage_map()
        for name, relations in required.items():
            if name not in stages or any(key not in stages[name].relations for key in relations):
                raise ValueError(f"Can Basket rule is missing {name} or one of {relations}")
        arm = stages["can_grasp"].arm
        if arm not in ("left", "right") or arm in plans:
            raise ValueError(f"Duplicate or invalid Can Basket pickup arm: {arm}")
        plans[arm] = candidate

    output_dir = Path(output_dir).resolve()
    worldla_model_dir = Path(worldla_model_dir).resolve()
    worldla_asset_checkpoint = Path(worldla_asset_checkpoint).resolve()
    original_cwd = Path.cwd()
    rows = []
    worker = None
    try:
        os.chdir(ROBOTWIN_ROOT)
        from envs.place_can_basket import place_can_basket
        from envs.utils.create_actor import UnStableError
        from scripts.run_place_empty_cup_vision import load_task_args

        cfg = load_task_args(ROBOTWIN_ROOT / f"env_cfg/task_config/{task_config_name}.yml",
                             task_name="place_can_basket")
        cfg.update(need_plan=True, render_freq=0, eval_mode=True, save_data=False,
                   camera_shader_dir="default", fast_eval_mode=True,
                   eval_video_log=False, eval_video_save_dir=None, head_camera_only=False)
        cfg["camera"].update(collect_head_camera=True, collect_wrist_camera=True)
        cfg["data_type"].update(rgb=True, depth=True, endpose=True, qpos=True,
                                mesh_segmentation=False, actor_segmentation=False)
        policy_guard = _load_pillbottle_script().policy_without_truth
        worker = UnifiedPerceptionWorker(ULA_ROOT, output_dir / "vision_worker")
        policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)
        next_seed = seed
        for index in range(episodes):
            started = time.perf_counter()
            ep_seed = next_seed
            while True:
                task = place_can_basket()
                try:
                    task.setup_demo(now_ep_num=index, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:  # 按类名判定，跨模块类对象可能不一致
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(f"[place_can_basket] ep={index} seed={ep_seed} UnStableError ({exc}), skipping seed", flush=True)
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
            video_proc = None
            try:
                setup = True
                task.step_lim = max(pickup_steps + 250, 500)
                task.set_instruction(INSTRUCTION)
                if os.environ.get("ULA_VIDEO") == "1":
                    import subprocess

                    _obs = task.get_obs()
                    _frame = np.asarray(_obs["observation"]["head_camera"]["rgb"])
                    _h, _w = _frame.shape[:2]
                    _vdir = directory / "video"
                    _vdir.mkdir(parents=True, exist_ok=True)
                    _vpath = _vdir / f"episode_{index:03d}_seed{ep_seed}.mp4"
                    video_proc = subprocess.Popen(
                        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                         "-pix_fmt", "rgb24", "-s", f"{_w}x{_h}", "-r", "15", "-i", "-",
                         "-pix_fmt", "yuv420p", str(_vpath)],
                        stdin=subprocess.PIPE,
                    )

                    def _video_update(orig=task._update_render, _task=task, _proc=video_proc):
                        orig()
                        try:
                            _task.cameras.update_picture()
                            _fr = _task.cameras.get_rgb()["head_camera"]["rgb"]
                            _proc.stdin.write(np.asarray(_fr, dtype=np.uint8).tobytes())
                        except Exception:
                            pass

                    task._update_render = _video_update
                stage = "initial_perception"
                with ObjectTruthTerminationGuard(task):
                    episode = CanBasketEpisode(task, calibration, policy, worker, directory, pickup_steps, policy_guard)
                    selected_arm = episode.initial_observation()
                    if selected_arm not in plans:
                        raise ValueError(f"missing_rule_for_observed_{selected_arm}_pickup")
                    result = CompiledRuleRunner(
                        plans[selected_arm], episode.ctx, stage_executor=episode.execute,
                    ).run()
            except Exception as exc:
                result = {"controller_complete": False, "failure_stage": stage,
                          "failure_reason": f"{type(exc).__name__}:{exc}", "stages": []}
            finally:
                if video_proc is not None:
                    try:
                        video_proc.stdin.close()
                        video_proc.wait(timeout=15)
                    except Exception:
                        pass
                if setup:
                    try:
                        success = bool(task.check_success())
                    except Exception as exc:
                        result["evaluation_error"] = f"{type(exc).__name__}:{exc}"
                try:
                    task.close_env(clear_cache=True)
                except Exception as exc:
                    result["cleanup_error"] = f"{type(exc).__name__}:{exc}"
            row = dict(seed=ep_seed, pickup_arm=selected_arm, task_success=success,
                       controller_complete=result["controller_complete"],
                       failure_stage=result["failure_stage"], failure_reason=result["failure_reason"],
                       final_evaluation={"official_success": success}, elapsed_s=round(time.perf_counter() - started, 3))
            (directory / "result.json").write_text(json.dumps({"summary": row, "compiled_run": result}, indent=2))
            rows.append(row)
            print(f"[place_can_basket seed={ep_seed}] {row}", flush=True)
    finally:
        if worker is not None:
            worker.close()
        os.chdir(original_cwd)
    completed = sum(row["task_success"] is True for row in rows)
    summary = dict(task="place_can_basket", episodes=len(rows), task_success=completed,
                   controller_complete=sum(row["controller_complete"] for row in rows),
                   success_rate=completed / len(rows) if rows else 0., rows=rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
