"""Unit tests for non-invasive Plan A unified perception package."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from adapters.unified_plan_a import (
    DEFAULT_PILOT_RULES,
    PILOT_RUNNERS,
    PILOT_TASK_CONFIGS,
    TargetSpec,
    TaskPerceptionConfig,
    UnifiedPlanAPerception,
    get_task_perception_config,
)
from adapters.unified_plan_a.pipeline import (
    _color_affinity,
    _compute_center,
    _is_disjoint,
    _validate_candidate,
)


def test_pilot_configs_and_rules_consistent() -> None:
    expected = {
        "blocks_ranking_rgb",
        "click_bell",
        "place_bread_skillet",
        "place_container_plate",
        "place_object_scale",
    }
    assert set(PILOT_TASK_CONFIGS.keys()) == expected
    assert set(PILOT_RUNNERS.keys()) == expected
    assert set(DEFAULT_PILOT_RULES.keys()) == expected
    for name in expected:
        cfg = get_task_perception_config(name)
        assert cfg.task == name
        assert len(cfg.targets) >= 1
        assert DEFAULT_PILOT_RULES[name]["rule"].exists(), f"Missing rule for {name}"
        if DEFAULT_PILOT_RULES[name]["right_rule"] is not None:
            assert DEFAULT_PILOT_RULES[name]["right_rule"].exists()


def test_color_affinity_distinguishes_rgb() -> None:
    red_px = np.tile(np.array([220, 30, 30], dtype=np.uint8), (50, 1))
    green_px = np.tile(np.array([30, 210, 40], dtype=np.uint8), (50, 1))
    blue_px = np.tile(np.array([30, 40, 220], dtype=np.uint8), (50, 1))
    assert _color_affinity(red_px, "red") > 0.3
    assert _color_affinity(red_px, "green") < 0.0
    assert _color_affinity(green_px, "green") > 0.3
    assert _color_affinity(blue_px, "blue") > 0.3


def test_validate_candidate_rejects_ee_and_out_of_bounds() -> None:
    spec = TargetSpec(
        key="obj",
        prompts=("block",),
        workspace_bounds=(-0.3, 0.3, -0.3, 0.2, 0.005, 0.2),
        min_points=10,
    )
    rng = np.random.default_rng(0)
    table_z = 0.74
    pts_ok = rng.uniform([-0.03, -0.03, table_z + 0.01], [0.03, 0.03, table_z + 0.06], size=(60, 3))
    ok, info = _validate_candidate(pts_ok, spec, table_z, ee_positions_world=[np.array([0.25, 0.0, 0.9])])
    assert ok, info

    # Reject if on top of EE
    ok_ee, info_ee = _validate_candidate(pts_ok, spec, table_z, ee_positions_world=[np.array([0.0, 0.0, table_z + 0.03])])
    assert not ok_ee and "near_robot_ee" in str(info_ee.get("reason"))

    # Reject if too few points
    ok_small, info_small = _validate_candidate(pts_ok[:5], spec, table_z, ee_positions_world=None)
    assert not ok_small and "too_few" in str(info_small.get("reason"))


def test_compute_center_modes_and_disjoint() -> None:
    table_z = 0.74
    pts = np.array([
        [0.0, 0.0, 0.75],
        [0.04, 0.0, 0.75],
        [0.02, 0.02, 0.80],
        [0.02, 0.02, 0.80],
    ])
    c_med = _compute_center(pts, table_z, "median")
    c_mid = _compute_center(pts, table_z, "bbox_mid")
    c_top = _compute_center(pts, table_z, "top_plateau")
    assert c_med.shape == (3,)
    assert c_mid.shape == (3,)
    assert c_top[2] >= c_med[2]

    prior = {"a": SimpleNamespace(center=np.array([0.0, 0.0, 0.76]), points=pts)}
    assert not _is_disjoint(pts, prior)
    assert _is_disjoint(pts + np.array([0.15, 0.0, 0.0]), prior)


def test_estimate_scene_mocked_vlm(tmp_path: Path) -> None:
    H, W = 60, 80
    rgb = np.full((H, W, 3), 128, dtype=np.uint8)
    depth = np.full((H, W), 800.0, dtype=float)
    intr = np.array([[100.0, 0.0, W / 2.0], [0.0, 100.0, H / 2.0], [0.0, 0.0, 1.0]])
    extr = np.eye(4, dtype=float)

    world_grid = np.zeros((H, W, 3), dtype=float)
    world_grid[:, :, 2] = 0.74
    valid = np.ones((H, W), dtype=bool)

    rng = np.random.default_rng(42)
    obj_pts = rng.uniform([-0.02, -0.02, 0.75], [0.02, 0.02, 0.79], size=(80, 3))
    cfg = TaskPerceptionConfig(
        task="mock_task",
        targets=(TargetSpec(key="bell", prompts=("service bell",), min_points=20),),
        allow_depth_fallback=False,
    )
    perc = UnifiedPlanAPerception(SimpleNamespace(), tmp_path / "out")
    fake_obs = SimpleNamespace(status="ok", points_world=obj_pts)

    with (
        patch("adapters.unified_plan_a.pipeline.world_points_image", return_value=(world_grid, valid)),
        patch("adapters.unified_plan_a.pipeline.visual_table_height", return_value=0.74),
        patch.object(UnifiedPlanAPerception, "_query_dino_sam", return_value=(fake_obs, 1)),
        patch.object(UnifiedPlanAPerception, "_collect_vlm_candidates", return_value=([], obj_pts)),
    ):
        res = perc.estimate_scene(rgb, depth, intr, extr, cfg, save=True)

    assert "bell" in res.targets
    assert res.targets["bell"].source == "dino_sam_size_verified"
    assert (tmp_path / "out" / "plan_a_audit.json").exists()
