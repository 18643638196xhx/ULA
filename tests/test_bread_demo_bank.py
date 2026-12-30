from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from adapters.rule_compiler import CompiledRelation, CompiledRulePlan, CompiledStage
from adapters.unified_plan_a.bread_demo_bank import (
    BreadSkilletDemoBank, compose_model_plan, evaluation_scene_models, shape_descriptor,
    match_upright_surface,
)


def _plan(prefix, place_y):
    stages = []
    for name, primitive, role, arm, obj in [
        ("sk_approach", "move", "approach", "left", "skillet"),
        ("br_approach", "move", "approach", "right", "bread"),
        ("br_grasp", "grasp", "grasp", "right", "bread"),
        ("transport", "move", "held_transport", "left", "skillet"),
        ("place", "place", "place", "right", "bread"),
    ]:
        matrix = np.eye(4)
        matrix[:3, 3] = [.01, place_y, .03]
        key = "goal" if primitive == "place" else role
        relation = CompiledRelation(key, "skillet" if key == "goal" else obj,
                                    obj, 42, matrix.tolist())
        stages.append(CompiledStage(prefix + name, primitive, "traditional", "curobo", role,
                                    arm, None, None, obj, relation.reference, (0, 42),
                                    (prefix + "transport",) if name == "place" else (),
                                    relations={key: relation}))
    return CompiledRulePlan("ula_demo_primitives_v1", "place_bread_skillet", "test",
                            ("left", "right"), {}, tuple(stages), source_path=prefix)


def test_composition_keeps_dependencies_and_transfers_about_current_bowl():
    skillet, bread = _plan("sk_", .13), _plan("br_", .16)
    demo_bowl, current_bowl = np.eye(4), np.eye(4)
    demo_bowl[1, 3], current_bowl[1, 3] = .14, .18
    combined = compose_model_plan(skillet, bread, demo_bowl, current_bowl)
    assert [s.stage_id for s in combined.stages] == [s.stage_id for s in skillet.stages]
    for old, new in zip(skillet.stages, combined.stages):
        assert old.depends_on == new.depends_on
        if old.object_name == "skillet":
            assert old is new
    goal = np.array(combined.stages[-1].relations["goal"].T_reference_controlled)
    np.testing.assert_allclose(goal[:3, 3], [.01, .20, .03])
    np.testing.assert_allclose(np.linalg.solve(current_bowl, goal),
                               np.linalg.solve(demo_bowl, np.array(bread.stages[-1].relations["goal"].T_reference_controlled)))


def test_composition_rejects_opposite_arm_donor():
    skillet, bread = _plan("sk_", .13), _plan("br_", .16)
    bread = replace(bread, stages=tuple(replace(s, arm="left") if s.object_name == "bread" else s
                                       for s in bread.stages))
    with pytest.raises(ValueError, match="same arm"):
        compose_model_plan(skillet, bread, np.eye(4), np.eye(4))


def test_model_choice_uses_measured_geometry_under_translation_and_yaw():
    rng = np.random.default_rng(9)
    elongated = rng.uniform(-1, 1, (500, 3)) * [.035, .012, .007]
    round_cloud = rng.uniform(-1, 1, (500, 3)) * [.018, .018, .012]
    bank = BreadSkilletDemoBank.__new__(BreadSkilletDemoBank)
    bank.entries = [dict(name="long", bread_model=5, skillet_arm="left"),
                    dict(name="round", bread_model=0, skillet_arm="left")]
    bank.templates = {"long": {"bread": elongated}, "round": {"bread": round_cloud}}
    angle = .65
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    observed = elongated @ rotation.T + [.22, -.10, .78]
    entry, motion, audit = bank.match("bread", observed, "left")
    assert entry["name"] == "long"
    assert audit["selection_uses_object_truth"] is False
    np.testing.assert_allclose(motion[:3, 3], [.22, -.10, .78], atol=.002)
    # Labels annotate donors; changing their numbers does not change selection.
    bank.entries[0]["bread_model"], bank.entries[1]["bread_model"] = 0, 5
    assert bank.match("bread", observed, "left")[0]["name"] == "long"


def test_controlled_scene_override_is_scoped_to_setup_and_restores_on_error():
    original = np.random.choice
    with pytest.raises(RuntimeError, match="setup"):
        with evaluation_scene_models((6, 3)):
            assert np.random.choice([0, 1, 3, 5, 6]) == 6
            assert np.random.choice([0, 1, 2, 3]) == 3
            assert np.random.choice([99]) == 99
            raise RuntimeError("setup")
    assert np.random.choice is original


def test_model_size_descriptor_does_not_change_with_scene_position_or_yaw():
    rng = np.random.default_rng(7)
    cloud = rng.uniform(-1, 1, (1000, 3)) * [.04, .012, .009]
    for angle in [.3, 1.2, -2.7]:
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        moved = cloud @ rotation.T + [.2, -.15, .8]
        np.testing.assert_allclose(shape_descriptor(moved), shape_descriptor(cloud), atol=1e-12)


def test_initial_surface_matching_preserves_upright_axis_with_depth_noise():
    rng = np.random.default_rng(12)
    reference = rng.uniform(-1, 1, (600, 3)) * [.04, .012, .006]
    angle = .4
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1.]])
    observed = reference @ rotation.T + [.2, -.13, .78]
    observed[:, 2] += rng.normal(0, .0005, len(observed))
    motion, quality = match_upright_surface(reference, observed)
    assert quality["accepted"]
    np.testing.assert_allclose(motion[:3, 2], [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(motion[2, :3], [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(motion[:3, 3], [.2, -.13, .78], atol=.002)
