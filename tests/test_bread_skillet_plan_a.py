"""Regression checks for bread-frame transfer and paired approach geometry."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from adapters.primitive_executors import (
    RuntimeContext, _move_approach_candidates, _prepare_grasp,
)
from adapters.rule_compiler import CompiledRelation, CompiledRulePlan, CompiledStage
from adapters.runtime_frame_calibration import FrameCalibration, matrix_to_pose_wxyz
from adapters.unified_plan_a.pilot_runners import (
    _bread_skillet_approach_plan, _hold_other_arm, _retry_bread_grasp,
    _preserve_orientation_about_anchor,
    _correct_held_translation,
)
from adapters.unified_plan_a.task_configs import get_task_perception_config


def _stage(name, obj, arm, *, primitive="move"):
    relative = np.eye(4)
    # Top-down wrist: local X points down and the jaw axis is local Y.
    relative[:3, :3] = [[0, 1, 0], [0, 0, -1], [-1, 0, 0]]
    relative[:3, 3] = [0.010, 0.013, 0.180]
    relation = CompiledRelation(
        "approach", obj, "recorded_ee", 35, relative.tolist(),
    )
    return CompiledStage(
        name, primitive, "traditional", "curobo", "approach", arm,
        None, None, obj, obj, (0, 35), (), {"approach": relation},
    )


def _plan():
    return CompiledRulePlan(
        "ula_demo_primitives_v1", "place_bread_skillet", "test",
        ("left", "right"), {},
        (_stage("bread_approach", "bread", "right"),
         _stage("skillet_approach", "skillet", "left")),
    )


def _cloud(angle_deg, aspect):
    # Symmetric sampling gives an exact principal axis, including rotated cases.
    x, y = np.meshgrid(np.linspace(-0.015 * aspect, 0.015 * aspect, 21),
                       np.linspace(-0.015, 0.015, 17))
    a = np.radians(angle_deg)
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    xy = np.column_stack((x.ravel(), y.ravel())) @ rotation.T
    return np.column_stack((xy + [0.22, -0.08], np.full(len(xy), 0.77)))


def test_bread_frame_keeps_v2_demo_world_axes():
    config = get_task_perception_config("place_bread_skillet")
    assert next(s for s in config.targets if s.key == "bread").yaw_mode == "none"
    original = _plan()
    prepared = _bread_skillet_approach_plan(original)
    assert prepared.stages[0].principal_axis_alignment == "short_xy"
    assert original.stages[0].principal_axis_alignment is None
    assert prepared.stages[1] is original.stages[1]
    assert prepared.stages[0].relations == original.stages[0].relations


@pytest.mark.parametrize("angle_deg", [-74.0, -25.0, 50.0, 79.0])
def test_elongated_bread_rotates_jaws_without_rotating_demo_offset(angle_deg):
    stage = _bread_skillet_approach_plan(_plan()).stages[0]
    reference = np.eye(4)
    reference[:3, 3] = [0.22, -0.08, 0.77]
    backend = SimpleNamespace(get_arm_pose=lambda arm: [0.2, 0, 1.0, 1, 0, 0, 0])
    ctx = RuntimeContext(
        backend, FrameCalibration.identity(), lambda *args: reference,
        lambda *args: {}, object_cloud_fn=lambda name: _cloud(angle_deg, 2.5),
        enable_approach_yaw_symmetry=False,
    )
    _, goal, _ = next(iter(_move_approach_candidates(stage, ctx)))
    np.testing.assert_allclose(goal[:3, 3], [0.230, -0.067, 0.950], atol=1e-12)
    major = np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])
    assert abs(float(goal[:2, 1] @ major)) < 1e-12

    # The grasp precontact gate must accept the aligned wrist, instead of
    # recovering to the unaligned demonstration orientation and undoing it.
    backend.get_arm_pose = lambda arm: matrix_to_pose_wxyz(goal)
    grasp = replace(stage, primitive="grasp", relations={
        "precontact": replace(stage.relations["approach"], name="precontact"),
    })
    failure, details = _prepare_grasp(grasp, ctx)
    assert failure is None
    assert details["precontact_check"]["reached"]
    assert "precontact_recovery" not in details


def test_round_bread_does_not_invent_a_principal_heading():
    stage = _bread_skillet_approach_plan(_plan()).stages[0]
    reference = np.eye(4)
    reference[:3, 3] = [0.22, -0.08, 0.77]
    backend = SimpleNamespace(get_arm_pose=lambda arm: [0.2, 0, 1.0, 1, 0, 0, 0])
    ctx = RuntimeContext(
        backend, FrameCalibration.identity(), lambda *args: reference,
        lambda *args: {}, object_cloud_fn=lambda name: _cloud(47.0, 1.0),
        enable_approach_yaw_symmetry=False,
    )
    _, goal, _ = next(iter(_move_approach_candidates(stage, ctx)))
    np.testing.assert_allclose(goal, reference @ np.array(stage.relations["approach"].T_reference_controlled))
    assert "bread" not in ctx.axis_alignment_deg


@pytest.mark.parametrize("active", ["left", "right"])
def test_regrasp_holds_peer_joints_and_closed_gripper_even_on_exception(active):
    sent = []
    original = lambda values, mode: sent.append(np.asarray(values).copy())
    task = SimpleNamespace(take_action=original, robot=SimpleNamespace(
        get_left_arm_real_jointState=lambda: [0.1, 0.2, 0.4],
        get_right_arm_real_jointState=lambda: [0.5, 0.6, 0.3],
        get_left_gripper_val=lambda: 0.0,
        get_right_gripper_val=lambda: 0.01,
    ))
    policy_action = np.ones(6)
    with pytest.raises(RuntimeError, match="policy failure"):
        with _hold_other_arm(task, active):
            task.take_action(policy_action)
            raise RuntimeError("policy failure")
    assert task.take_action is original
    np.testing.assert_array_equal(policy_action, np.ones(6))
    if active == "left":
        np.testing.assert_allclose(sent[0], [1, 1, 1, 0.5, 0.6, 0.01])
    else:
        np.testing.assert_allclose(sent[0], [0.1, 0.2, 0, 1, 1, 1])


def test_regrasp_uses_fresh_bread_location_and_never_moves_peer():
    approach = _bread_skillet_approach_plan(_plan()).stages[0]
    stage = replace(approach, primitive="grasp")
    poses = {"bread": np.eye(4)}
    poses["bread"][:3, 3] = [0.22, -0.08, 0.77]
    current = [0.23, -0.067, 0.95, 1, 0, 0, 0]
    events = []

    def move(arm, pose):
        assert arm == "right"
        current[:] = pose
        events.append("move")
        return True

    def reopen(arm, value):
        assert arm == "right" and value == 1.0
        events.append("reopen")
        return True

    backend = SimpleNamespace(get_arm_pose=lambda arm: current[:], move_to_pose=move, set_gripper=reopen)
    ctx = RuntimeContext(
        backend, FrameCalibration.identity(), lambda name, reason: poses[name],
        lambda *args: {}, enable_approach_yaw_symmetry=False,
    )
    shifts_before = ctx.approach_contact_shift_by_arm

    def refresh():
        assert events == ["reopen", "move"]
        poses["bread"] = poses["bread"].copy()
        poses["bread"][:3, 3] = [0.25, -0.10, 0.77]
        events.append("refresh")

    def regrasp(stage, context):
        np.testing.assert_allclose(current[:3], [0.25, -0.10, 0.95])
        events.append("regrasp")
        return {"physical_grasp_confirmed": True, "success": True}

    initial = {"physical_grasp_confirmed": False, "stop_reason": "empty_close_aborted"}
    result = _retry_bread_grasp(stage, approach, ctx, refresh, regrasp, initial)
    assert result["physical_grasp_confirmed"]
    assert result["initial_dual_attempt"] is initial
    assert result["recovery"]["reason"] == "confirmed"
    assert events == ["reopen", "move", "refresh", "move", "regrasp"]
    assert ctx.approach_contact_shift_by_arm is shifts_before


@pytest.mark.parametrize("nominal_yaw", [-90.0, 90.0, 180.0])
def test_free_handle_rotation_preserves_demonstrated_bowl_destination(nominal_yaw):
    a = np.radians(nominal_yaw)
    nominal = np.eye(4)
    nominal[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    nominal[:3, 3] = [-0.1, -0.05, 0.84]
    anchor = np.array([0.0, 0.14, 0.002])
    current_rotation = np.eye(3)
    adapted = _preserve_orientation_about_anchor(nominal, current_rotation, anchor)
    np.testing.assert_allclose(adapted[:3, :3], current_rotation)
    np.testing.assert_allclose(
        adapted[:3, :3] @ anchor + adapted[:3, 3],
        nominal[:3, :3] @ anchor + nominal[:3, 3], atol=1e-14,
    )
    assert not np.allclose(adapted[:3, 3], nominal[:3, 3])


def test_transport_goal_callback_keeps_common_executor_pose_checks():
    current = [0.2, -0.1, 0.95, 1, 0, 0, 0]
    targets = []

    def move(arm, pose):
        current[:] = pose
        targets.append(pose)
        return True

    relation = replace(_stage("transport", "skillet", "left").relations["approach"],
                       name="held_transport", reference="workspace_origin")
    stage = replace(_stage("transport", "skillet", "left"), role="held_transport",
                    relations={"held_transport": relation})
    backend = SimpleNamespace(get_arm_pose=lambda arm: current[:], move_to_pose=move)
    ctx = RuntimeContext(backend, FrameCalibration.identity(), lambda *args: np.eye(4), lambda *args: {})
    ctx.attachments["left"] = np.eye(4)
    resolved = np.eye(4)
    resolved[:3, 3] = [0.12, -0.16, 1.01]
    ctx.object_goal_fn = lambda stage, context, goal: resolved
    from adapters.primitive_executors import execute_move
    result = execute_move(stage, ctx)
    assert result.success and result.details["reached"]
    np.testing.assert_allclose(targets[0][:3], resolved[:3, 3])


def test_place_tilt_keeps_resolved_object_center_with_offset_support():
    from adapters.primitive_executors import execute_place
    from adapters.runtime_frame_calibration import pose_wxyz_to_matrix

    current = [0.2, -0.1, 0.95, 1, 0, 0, 0]

    def move(arm, pose):
        # Force the upright candidate to fail, exercising wrist relaxation.
        if np.allclose(pose_wxyz_to_matrix(pose)[:3, :3], np.eye(3)):
            return False
        current[:] = pose
        return True

    backend = SimpleNamespace(get_arm_pose=lambda arm: current[:],
                              move_to_pose=move, set_gripper=lambda *args: True)
    support = np.eye(4)
    support[:3, 3] = [-0.14, -0.05, 0.83]  # handle, not bowl center
    desired = np.eye(4)
    desired[:3, 3] = [0.0, -0.05, 0.86]
    attachment = np.eye(4)
    attachment[:3, 3] = [0.015, 0.0, -0.13]
    stage = _stage("place", "bread", "right", primitive="place")
    rel = replace(stage.relations["approach"], name="goal", reference="skillet")
    stage = replace(stage, role="place", relations={"goal": rel})
    def resolve(stage, context, goal):
        corrected = attachment.copy()
        corrected[0, 3] += .02
        context.attachments["right"] = corrected
        return desired

    ctx = RuntimeContext(backend, FrameCalibration.identity(), lambda *args: support,
                         lambda *args: {}, enable_approach_yaw_symmetry=False,
                         object_goal_fn=resolve, preplace_lift_m=.025)
    ctx.attachments["right"] = attachment
    result = execute_place(stage, ctx)
    assert result.success
    assert result.details["selected_tilt_deg"] == 12.0
    hand = pose_wxyz_to_matrix(result.details["place_descend"]["target_pose_wxyz"])
    corrected = attachment.copy()
    corrected[0, 3] += .02
    np.testing.assert_allclose((hand @ corrected)[:3, 3], desired[:3, 3], atol=1e-12)


@pytest.mark.parametrize("shift,accepted", [([.014, -.02, .004], True),
                                          ([.12, 0, 0], False),
                                          ([float('nan'), 0, 0], False)])
def test_in_hand_center_correction_is_bounded_and_preserves_rotation(shift, accepted):
    from adapters.runtime_frame_calibration import pose_wxyz_to_matrix
    pose = [.20, -.10, .95, .70710678, 0, 0, .70710678]
    ctx = RuntimeContext(SimpleNamespace(get_arm_pose=lambda arm: pose),
                         FrameCalibration.identity(), lambda *args: None, lambda *args: {})
    attachment = np.eye(4)
    attachment[:3, 3] = [.01, 0, -.12]
    ctx.attachments["right"] = attachment.copy()
    before = pose_wxyz_to_matrix(pose) @ attachment
    observed = before[:3, 3] + shift
    audit = _correct_held_translation(ctx, "right", observed)
    assert audit["accepted"] is accepted
    after = pose_wxyz_to_matrix(pose) @ ctx.attachments["right"]
    np.testing.assert_allclose(after[:3, :3], before[:3, :3])
    np.testing.assert_allclose(after[:3, 3], observed if accepted else before[:3, 3])
