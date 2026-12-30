"""Declarative Plan A perception configurations for tasks (pure data, zero task-specific geometry hacks)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ULA_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_ROOT = ULA_ROOT / "derived" / "pointcloud_templates"

_CONTAINER_BANK_PATH = TEMPLATE_ROOT / "place_container_plate" / "container_bank.npz"
_CONTAINER_BANK_KEYS = (
    "bowl_1_points_world",
    "bowl_2_points_world",
    "bowl_3_points_world",
    "bowl_5_points_world",
    "cup_1_points_world",
    "cup_2_points_world",
    "cup_3_points_world",
    "cup_4_points_world",
    "cup_5_points_world",
    "cup_6_points_world",
    "cup_7_points_world",
)


@dataclass(frozen=True)
class TargetSpec:
    """Declarative specification for a single physical target in a scene."""

    key: str
    prompts: tuple[str, ...]
    template_spec: str | None = None
    hints: dict[str, Any] | None = None
    yaw_mode: str = "none"  # "none" | "template_z_yaw" | "adaptive_180" | "adaptive_360"
    center_mode: str = "median"  # "median" | "bbox_mid" | "top_plateau"
    planar: bool = False
    low: bool = False
    exclude_prior_targets: tuple[str, ...] = ()
    workspace_bounds: tuple[float, float, float, float, float, float] | None = None
    min_points: int = 20
    # When True, require strict template match or color-verified depth fallback rather than loose VLM-only
    prefer_template_strict: bool = False


@dataclass(frozen=True)
class TaskPerceptionConfig:
    """Declarative Plan A perception config for a task."""

    task: str
    targets: tuple[TargetSpec, ...]
    allow_depth_fallback: bool = True
    disjoint_targets: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


def _container_template_spec() -> str:
    if _CONTAINER_BANK_PATH.is_file():
        return ",".join(f"{_CONTAINER_BANK_PATH}#{k}" for k in _CONTAINER_BANK_KEYS)
    return f"{TEMPLATE_ROOT / 'place_container_plate' / 'template.npz'}#container_points_world"


def _blocks_rgb_template_spec() -> str:
    p = TEMPLATE_ROOT / "blocks_ranking_rgb" / "template.npz"
    return ",".join(f"{p}#{k}" for k in ("block1_points_world", "block2_points_world", "block3_points_world"))


def _bread_skillet_template_spec(key: str) -> str:
    merged = ULA_ROOT / "results/demo_multiview_template_place_bread_skillet_both_v1/merged_template.npz"
    if merged.is_file():
        return f"{merged}#{key}"
    return f"{TEMPLATE_ROOT / 'place_bread_skillet' / 'template.npz'}#{key}"


PILOT_TASK_CONFIGS: dict[str, TaskPerceptionConfig] = {
    # Category 1 (pure depth + color heuristic -> unified DINO+SAM + block template verify)
    "blocks_ranking_rgb": TaskPerceptionConfig(
        task="blocks_ranking_rgb",
        targets=(
            TargetSpec(
                key="red_block",
                prompts=("red block", "red cube"),
                template_spec=_blocks_rgb_template_spec(),
                hints={"colors": ("red",), "appearance_required": True},
                yaw_mode="none",
                center_mode="median",
                min_points=15,
            ),
            TargetSpec(
                key="green_block",
                prompts=("green block", "green cube"),
                template_spec=_blocks_rgb_template_spec(),
                hints={"colors": ("green",), "appearance_required": True},
                yaw_mode="none",
                center_mode="median",
                exclude_prior_targets=("red_block",),
                min_points=15,
            ),
            TargetSpec(
                key="blue_block",
                prompts=("blue block", "blue cube"),
                template_spec=_blocks_rgb_template_spec(),
                hints={"colors": ("blue",), "appearance_required": True},
                yaw_mode="none",
                center_mode="median",
                exclude_prior_targets=("red_block", "green_block"),
                min_points=15,
            ),
        ),
        allow_depth_fallback=True,
        disjoint_targets=True,
    ),
    # Category 1 (pure depth + template -> unified DINO+SAM + bell template verify & yaw)
    "click_bell": TaskPerceptionConfig(
        task="click_bell",
        targets=(
            TargetSpec(
                key="bell",
                prompts=("service bell", "desk bell", "call bell", "bell"),
                template_spec=f"{TEMPLATE_ROOT / 'click_bell' / 'template.npz'}#bell_points_world",
                yaw_mode="template_z_yaw",
                center_mode="median",
                min_points=30,
                prefer_template_strict=True,
            ),
        ),
        allow_depth_fallback=True,
        disjoint_targets=True,
    ),
    # Category 3 (template-first shortcut + outboard_of hack -> unified DINO+SAM + template bank verify)
    "place_container_plate": TaskPerceptionConfig(
        task="place_container_plate",
        targets=(
            TargetSpec(
                key="plate",
                prompts=("plate", "dish", "dinner plate", "tray"),
                template_spec=f"{TEMPLATE_ROOT / 'place_container_plate' / 'template.npz'}#plate_points_world",
                yaw_mode="none",
                center_mode="median",
                low=True,
                workspace_bounds=(-0.36, 0.36, -0.26, 0.12, 0.001, 0.28),
                min_points=30,
                prefer_template_strict=True,
            ),
            TargetSpec(
                key="container",
                prompts=("bowl", "cup", "container", "mixing bowl", "mug"),
                template_spec=_container_template_spec(),
                yaw_mode="none",
                center_mode="median",
                exclude_prior_targets=("plate",),
                workspace_bounds=(-0.36, 0.36, -0.26, 0.12, 0.004, 0.28),
                min_points=30,
                prefer_template_strict=True,
            ),
        ),
        allow_depth_fallback=True,
        disjoint_targets=True,
    ),
    # Category 4 (custom UnifiedVisionPerception + _query -> unified DINO+SAM + template verify)
    "place_object_scale": TaskPerceptionConfig(
        task="place_object_scale",
        targets=(
            TargetSpec(
                key="scale",
                prompts=("electronic scale", "digital scale", "kitchen scale", "weighing scale"),
                template_spec=f"{TEMPLATE_ROOT / 'place_object_scale' / 'template.npz'}#scale_points_world",
                yaw_mode="none",
                center_mode="top_plateau",
                workspace_bounds=(-0.34, 0.34, -0.26, 0.10, 0.004, 0.22),
                min_points=60,
            ),
            TargetSpec(
                key="object",
                prompts=("computer mouse", "stapler", "service bell", "desk bell", "call bell"),
                template_spec=f"{TEMPLATE_ROOT / 'place_object_scale' / 'template.npz'}#object_points_world",
                yaw_mode="none",
                center_mode="bbox_mid",
                exclude_prior_targets=("scale",),
                workspace_bounds=(-0.34, 0.34, -0.26, 0.10, 0.004, 0.22),
                min_points=35,
            ),
        ),
        allow_depth_fallback=True,
        disjoint_targets=True,
    ),
    # Dual-arm task: unified DINO+SAM + multiview template verify & z-yaw
    "place_bread_skillet": TaskPerceptionConfig(
        task="place_bread_skillet",
        targets=(
            TargetSpec(
                key="skillet",
                prompts=("skillet", "frying pan", "pan"),
                template_spec=_bread_skillet_template_spec("skillet_points_world"),
                yaw_mode="template_z_yaw",
                center_mode="median",
                workspace_bounds=(-0.42, 0.42, -0.34, 0.26, 0.002, 0.25),
                min_points=30,
                prefer_template_strict=True,
            ),
            TargetSpec(
                key="bread",
                prompts=("bread", "toast", "baguette", "bun"),
                template_spec=_bread_skillet_template_spec("bread_points_world"),
                # The v2 demonstration tracks use a world-aligned bread frame.
                # A rotation relative to the unrelated multiview template is
                # not an object frame in that convention.  Gripper alignment
                # for elongated bread is handled from its observed short axis.
                yaw_mode="none",
                center_mode="median",
                exclude_prior_targets=("skillet",),
                workspace_bounds=(-0.42, 0.42, -0.34, 0.26, 0.002, 0.25),
                min_points=20,
                prefer_template_strict=True,
            ),
        ),
        allow_depth_fallback=True,
        disjoint_targets=True,
    ),
}


def get_task_perception_config(task: str) -> TaskPerceptionConfig:
    if task not in PILOT_TASK_CONFIGS:
        supported = ", ".join(sorted(PILOT_TASK_CONFIGS))
        raise KeyError(f"Task '{task}' is not yet configured in unified_plan_a (pilot tasks: {supported})")
    return PILOT_TASK_CONFIGS[task]
