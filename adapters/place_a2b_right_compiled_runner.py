"""Live RoboTwin runner for compiled place_a2b_right rules (mirrors place_a2b_left)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from adapters.handover_compiled_runner import (
    DEFAULT_WORLDLA_ASSET_CKPT,
    DEFAULT_WORLDLA_MODEL_DIR,
)
from adapters.place_a2b_left_compiled_runner import run_place_a2b_compiled_episodes
from adapters.rule_compiler import CompiledRulePlan
from adapters.runtime_frame_calibration import FrameCalibration


def run_place_a2b_right_compiled_episodes(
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
        plan,
        calibration,
        side="right",
        output_dir=output_dir,
        task_config_name=task_config_name,
        episodes=episodes,
        seed=seed,
        pickup_steps=pickup_steps,
        worldla_model_dir=worldla_model_dir,
        worldla_asset_checkpoint=worldla_asset_checkpoint,
        right_plan=right_plan,
    )
