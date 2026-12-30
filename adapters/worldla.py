"""Reuse the WorldLA adapter while keeping runtime writes inside ULA.

Adapted to the public WorldLA package, whose RoboTwin plug-in exposes the same
get_model / reset_model / eval interface the ULA runtime expects.
"""

import importlib
import os
import sys
from pathlib import Path


class WorldLA:
    def __init__(self, ula_root, model_dir, asset_checkpoint, *, blend=0.25,
                 replan_mode="tail_blend", inference_seed=20260901, chunk_steps=10,
                 native_pi05_checkpoint=None, native_pi05_config=None):
        self.root = Path(ula_root)
        self.chunk_steps = int(chunk_steps)
        self.args = dict(
            model_dir=str(model_dir), asset_checkpoint=str(asset_checkpoint),
            native_pi05_checkpoint=(str(native_pi05_checkpoint)
                                    if native_pi05_checkpoint else ""),
            native_pi05_config=(str(native_pi05_config) if native_pi05_config
                                else "multi_task_4"),
            condition="wam_stage_dynamic", message_stage_mode="normal",
            inference_seed=inference_seed, pi0_step=chunk_steps,
            diagnostic_replan_mode=replan_mode,
            tail_blend_start=blend, tail_blend_end=blend,
            tail_blend_gripper_mode="switch", tail_blend_gripper_threshold=0.5,
            trajectory_diagnostic_path="", diagnostic_visual_feature=False,
        )
        self.module = self.model = None

    def load(self):
        if self.model is not None:
            return
        cache = self.root / ".runtime_cache"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("OPENPI_RUNTIME_CACHE_DIR", str(cache))
        from worldla.integrations import robotwin as integration

        args = dict(
            model_dir=str(self.args["model_dir"]),
            inference_seed=int(self.args.get("inference_seed", 20260901)),
            old_plan_weight=float(self.args.get("tail_blend_start", 0.75)),
        )
        self.module = integration
        self.model = integration.get_model(args)

    def reset(self):
        self.module.reset_model(self.model)

    def step(self, task, observation):
        self.module.eval(task, self.model, observation)
