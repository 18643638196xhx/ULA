"""Non-invasive Plan A unified perception package (DINO+SAM -> 3D template verify/align -> depth fallback)."""

from .pilot_runners import DEFAULT_PILOT_RULES, PILOT_RUNNERS, run_plan_a_pilot_episodes
from .pipeline import PlanASceneResult, PlanATargetResult, UnifiedPlanAPerception
from .task_configs import PILOT_TASK_CONFIGS, TargetSpec, TaskPerceptionConfig, get_task_perception_config

__all__ = [
    "DEFAULT_PILOT_RULES",
    "PILOT_RUNNERS",
    "PILOT_TASK_CONFIGS",
    "PlanASceneResult",
    "PlanATargetResult",
    "TargetSpec",
    "TaskPerceptionConfig",
    "UnifiedPlanAPerception",
    "get_task_perception_config",
    "run_plan_a_pilot_episodes",
]
