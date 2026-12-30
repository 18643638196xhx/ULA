#!/usr/bin/env python3
"""Non-invasive CLI entrypoint for running Plan A unified perception pilot evaluations."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe" / "RoboTwin"
for p in (str(ULA_ROOT), str(ROBOTWIN_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from adapters.rule_compiler import load_and_compile_rule
from adapters.runtime_frame_calibration import FrameCalibration, load_calibration
from adapters.unified_plan_a import DEFAULT_PILOT_RULES, PILOT_RUNNERS, run_plan_a_pilot_episodes

DEFAULT_CAL = ULA_ROOT / "results/p1_compiled_cup_rand50_20261122_v1/calibration_used.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True, choices=sorted(PILOT_RUNNERS.keys()))
    ap.add_argument("--task-config", default="demo_clean", choices=("demo_clean", "demo_randomized"))
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pickup-steps", type=int, default=160)
    ap.add_argument("--rule", default=None)
    ap.add_argument("--right-rule", default=None)
    demo_choice = ap.add_mutually_exclusive_group()
    demo_choice.add_argument("--model-demo-bank", type=Path, help="Visual model-specific bread/skillet demo bank")
    demo_choice.add_argument("--shared-demo", action="store_true", help="Use the original shared demonstration baseline")
    ap.add_argument("--scene-models", type=int, nargs=2, metavar=("BREAD", "SKILLET"),
                    help="Fix collection/evaluation scene identities; not an input to rule selection")
    ap.add_argument("--repeat-scene-seed", action="store_true",
                    help="Repeat the same initial scene for a controlled handoff check")
    ap.add_argument("--calibration", default=str(DEFAULT_CAL) if DEFAULT_CAL.exists() else None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    defaults = DEFAULT_PILOT_RULES[args.task]
    rule_path = Path(args.rule) if args.rule else defaults["rule"]
    right_rule_path = Path(args.right_rule) if args.right_rule else defaults["right_rule"]
    allow_missing = bool(defaults["allow_missing_geometry"])
    model_demo_bank = args.model_demo_bank
    if model_demo_bank is None and not args.shared_demo and not (args.rule or args.right_rule):
        model_demo_bank = defaults.get("model_demo_bank")

    out_dir = Path(args.output).expanduser().resolve()
    if out_dir.exists():
        raise SystemExit(f"Refusing to overwrite existing output directory: {out_dir}")

    plan = load_and_compile_rule(rule_path, allow_missing_geometry=allow_missing)
    right_plan = (
        load_and_compile_rule(right_rule_path, allow_missing_geometry=allow_missing)
        if right_rule_path is not None
        else None
    )
    cal = load_calibration(args.calibration) if args.calibration else FrameCalibration.identity()

    summary = run_plan_a_pilot_episodes(
        args.task,
        plan,
        cal,
        output_dir=out_dir,
        task_config_name=args.task_config,
        episodes=args.episodes,
        seed=args.seed,
        pickup_steps=args.pickup_steps,
        right_plan=right_plan,
        model_demo_bank=model_demo_bank,
        scene_models=tuple(args.scene_models) if args.scene_models else None,
        repeat_scene_seed=args.repeat_scene_seed,
    )
    print(json.dumps({
        "task": summary["task"],
        "task_config": summary["task_config"],
        "episodes": summary["episodes"],
        "controller_complete": summary["controller_complete"],
        "task_success": summary["task_success"],
        "success_rate": summary["success_rate"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
