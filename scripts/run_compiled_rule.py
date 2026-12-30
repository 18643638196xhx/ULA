#!/usr/bin/env python3
"""CLI entrypoint for compiling and executing ``ula_demo_primitives_v1`` rules."""
from __future__ import annotations

import argparse
import os
import json
from pathlib import Path
import sys

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe" / "RoboTwin"
for p in (str(ULA_ROOT), str(ROBOTWIN_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from adapters.rule_compiler import load_and_compile_rule
from adapters.runtime_frame_calibration import FrameCalibration, load_calibration


def _install_hang_probe() -> None:
    """卡死诊断：设置 ULA_DUMP_STACKS=1 后，每 N 秒打印一次所有线程调用栈。"""
    if os.environ.get("ULA_DUMP_STACKS", "0") != "1":
        return
    import faulthandler  # noqa: PLC0415
    import sys  # noqa: PLC0415
    period = float(os.environ.get("ULA_DUMP_EVERY_S", "300"))
    faulthandler.dump_traceback_later(period, repeat=True, file=sys.stderr)
    print(f"[hang-probe] 已启用：每 {period:.0f}s 打印调用栈（若卡死，最后一次栈即为卡点）", flush=True)


def main() -> int:
    _install_hang_probe()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rule", required=True, help="Path to generated ula_demo_primitives_v1 rule.yaml")
    ap.add_argument("--right-rule", default=None, help="Optional right-arm rule.yaml for dual-side single-arm tasks")
    ap.add_argument("--allow-missing-geometry", action="store_true")
    ap.add_argument("--calibration", default=None, help="Path to calibrated robot EE frame JSON")
    ap.add_argument("--output", required=True, help="New output directory (refuses to overwrite existing)")
    ap.add_argument("--dry-run", action="store_true", help="Compile, validate, and emit compiled_plan.json without running RoboTwin")
    ap.add_argument("--task-config", default="demo_clean", choices=("demo_clean", "demo_randomized"))
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pickup-steps", type=int, default=200)
    ap.add_argument("--take-steps", type=int, default=200)
    ap.add_argument("--left-checkpoint", type=Path, default=None)
    ap.add_argument("--right-checkpoint", type=Path, default=None)
    ap.add_argument("--policy-backend", default="pi05", choices=("pi05", "worldla"))
    ap.add_argument("--worldla-model-dir", type=Path, default=None)
    ap.add_argument("--worldla-asset-checkpoint", type=Path, default=None)
    ap.add_argument("--receiver-standoff-m", type=float, default=0.095)
    args = ap.parse_args()
    import os as _os
    _os.environ["ULA_TASK_CONFIG"] = str(args.task_config)

    # The live runner changes into RoboTwin before constructing episode paths.
    # Resolve once here so all artifacts stay under the requested directory.
    out_dir = Path(args.output).expanduser().resolve()
    if out_dir.exists():
        raise SystemExit(f"Refusing to overwrite existing output directory: {out_dir}")

    plan = load_and_compile_rule(args.rule, allow_missing_geometry=args.allow_missing_geometry)
    cal = load_calibration(args.calibration) if args.calibration else FrameCalibration.identity()

    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "compiled_plan.json").write_text(
        json.dumps(plan.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "calibration_used.json").write_text(
        json.dumps(cal.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    summary = {
        "task": plan.task,
        "stages": [
            {
                "stage_id": s.stage_id,
                "primitive": s.primitive,
                "arm": s.arm,
                "controller": s.controller,
                "executor": s.executor,
                "role": s.role,
                "depends_on": list(s.depends_on),
                "relations": sorted(s.relations.keys()),
            }
            for s in plan.stages
        ],
        "warnings": list(plan.warnings),
        "calibration_robot": cal.robot_name,
        "dry_run": bool(args.dry_run),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.dry_run:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if plan.task == "move_pillbottle_pad":
        from adapters.pillbottle_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _PB_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _PB_WL_MODEL,
            run_pillbottle_compiled_episodes,
        )
        live_summary = run_pillbottle_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _PB_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _PB_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return
    if plan.task == "place_empty_cup":
        from adapters.place_empty_cup_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _CUP_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _CUP_WL_MODEL,
            run_place_empty_cup_compiled_episodes,
        )
        live_summary = run_place_empty_cup_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _CUP_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _CUP_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "place_mouse_pad":
        from adapters.place_mouse_pad_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _MOUSE_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _MOUSE_WL_MODEL,
            run_place_mouse_pad_compiled_episodes,
        )
        live_summary = run_place_mouse_pad_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _MOUSE_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _MOUSE_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "place_fan":
        from adapters.place_fan_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _FAN_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _FAN_WL_MODEL,
            run_place_fan_compiled_episodes,
        )
        live_summary = run_place_fan_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _FAN_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _FAN_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "place_shoe":
        from adapters.place_shoe_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _SHOE_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _SHOE_WL_MODEL,
            run_place_shoe_compiled_episodes,
        )
        live_summary = run_place_shoe_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _SHOE_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _SHOE_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "place_dual_shoes":
        from adapters.place_dual_shoes_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _DSHOE_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _DSHOE_WL_MODEL,
            run_place_dual_shoes_compiled_episodes,
        )
        live_summary = run_place_dual_shoes_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _DSHOE_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _DSHOE_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "move_stapler_pad":
        from adapters.move_stapler_pad_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _STP_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _STP_WL_MODEL,
            run_move_stapler_pad_compiled_episodes,
        )
        live_summary = run_move_stapler_pad_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _STP_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _STP_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "click_bell":
        from adapters.click_bell_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _CB_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _CB_WL_MODEL,
            run_click_bell_compiled_episodes,
        )
        live_summary = run_click_bell_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _CB_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _CB_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "click_alarmclock":
        from adapters.click_alarmclock_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _CA_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _CA_WL_MODEL,
            run_click_alarmclock_compiled_episodes,
        )
        live_summary = run_click_alarmclock_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _CA_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _CA_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "press_stapler":
        from adapters.press_stapler_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _PS_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _PS_WL_MODEL,
            run_press_stapler_compiled_episodes,
        )
        live_summary = run_press_stapler_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _PS_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _PS_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "lift_pot":
        from adapters.lift_pot_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _LP_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _LP_WL_MODEL,
            run_lift_pot_compiled_episodes,
        )
        live_summary = run_lift_pot_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _LP_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _LP_WL_ASSET,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "grab_roller":
        from adapters.grab_roller_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _GR_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _GR_WL_MODEL,
            run_grab_roller_compiled_episodes,
        )
        live_summary = run_grab_roller_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _GR_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _GR_WL_ASSET,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "beat_block_hammer":
        from adapters.beat_block_hammer_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _BBH_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _BBH_WL_MODEL,
            run_beat_block_hammer_compiled_episodes,
        )
        live_summary = run_beat_block_hammer_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _BBH_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _BBH_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "open_microwave":
        from adapters.open_microwave_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _OM_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _OM_WL_MODEL,
            run_open_microwave_compiled_episodes,
        )
        live_summary = run_open_microwave_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _OM_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _OM_WL_ASSET,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "open_laptop":
        from adapters.open_laptop_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _OL_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _OL_WL_MODEL,
            run_open_laptop_compiled_episodes,
        )
        live_summary = run_open_laptop_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _OL_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _OL_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "move_playingcard_away":
        from adapters.move_playingcard_away_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _PC_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _PC_WL_MODEL,
            run_move_playingcard_away_compiled_episodes,
        )
        live_summary = run_move_playingcard_away_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _PC_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _PC_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "move_can_pot":
        from adapters.move_can_pot_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _CP_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _CP_WL_MODEL,
            run_move_can_pot_compiled_episodes,
        )
        live_summary = run_move_can_pot_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _CP_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _CP_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "shake_bottle":
        from adapters.shake_bottle_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _SHB_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _SHB_WL_MODEL,
            run_shake_bottle_compiled_episodes,
        )
        live_summary = run_shake_bottle_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _SHB_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _SHB_WL_ASSET,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "shake_bottle_horizontally":
        from adapters.shake_bottle_horizontally_compiled_runner import (
            run_shake_bottle_horizontally_compiled_episodes,
        )
        live_summary = run_shake_bottle_horizontally_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "turn_switch":
        from adapters.turn_switch_compiled_runner import run_turn_switch_compiled_episodes
        live_summary = run_turn_switch_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "stamp_seal":
        from adapters.stamp_seal_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _SS_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _SS_WL_MODEL,
            run_stamp_seal_compiled_episodes,
        )
        live_summary = run_stamp_seal_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _SS_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _SS_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "place_container_plate":
        from adapters.place_container_plate_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _PCON_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _PCON_WL_MODEL,
            run_place_container_plate_compiled_episodes,
        )
        live_summary = run_place_container_plate_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _PCON_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _PCON_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0

    if plan.task == "adjust_bottle":
        from adapters.adjust_bottle_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _BOT_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _BOT_WL_MODEL,
            run_adjust_bottle_compiled_episodes,
        )
        live_summary = run_adjust_bottle_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _BOT_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _BOT_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task in ("pick_dual_bottles", "pick_diverse_bottles"):
        from adapters.pick_dual_bottles_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _PDB_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _PDB_WL_MODEL,
            run_pick_dual_bottles_compiled_episodes,
        )
        live_summary = run_pick_dual_bottles_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _PDB_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _PDB_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
            task_name=plan.task,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "put_bottles_dustbin":
        from adapters.put_bottles_dustbin_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _PBD_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _PBD_WL_MODEL,
            run_put_bottles_dustbin_compiled_episodes,
        )
        live_summary = run_put_bottles_dustbin_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _PBD_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _PBD_WL_ASSET,
            task_name=plan.task,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "place_object_stand":
        from adapters.place_object_stand_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _POSTD_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _POSTD_WL_MODEL,
            run_place_object_stand_compiled_episodes,
        )
        live_summary = run_place_object_stand_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _POSTD_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _POSTD_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
            task_name=plan.task,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task in ("stack_bowls_two", "stack_bowls_three"):
        from adapters.stack_bowls_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _SBWL_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _SBWL_WL_MODEL,
            run_stack_bowls_compiled_episodes,
        )
        live_summary = run_stack_bowls_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _SBWL_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _SBWL_WL_ASSET,
            task_name=plan.task,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "stack_blocks_three":
        from adapters.stack_blocks_three_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _SB3_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _SB3_WL_MODEL,
            run_stack_blocks_three_compiled_episodes,
        )
        live_summary = run_stack_blocks_three_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _SB3_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _SB3_WL_ASSET,
            task_name=plan.task,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "stack_blocks_two":
        from adapters.stack_blocks_two_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _SB2_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _SB2_WL_MODEL,
            run_stack_blocks_two_compiled_episodes,
        )
        live_summary = run_stack_blocks_two_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _SB2_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _SB2_WL_ASSET,
            task_name=plan.task,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "scan_object":
        from adapters.scan_object_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _SO_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _SO_WL_MODEL,
            run_scan_object_compiled_episodes,
        )
        live_summary = run_scan_object_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _SO_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _SO_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
            task_name=plan.task,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "rotate_qrcode":
        from adapters.rotate_qrcode_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _RQR_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _RQR_WL_MODEL,
            run_rotate_qrcode_compiled_episodes,
        )
        live_summary = run_rotate_qrcode_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _RQR_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _RQR_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
            task_name=plan.task,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "place_phone_stand":
        from adapters.place_phone_stand_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _PPS_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _PPS_WL_MODEL,
            run_place_phone_stand_compiled_episodes,
        )
        live_summary = run_place_phone_stand_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _PPS_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _PPS_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
            task_name=plan.task,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "place_object_scale":
        from adapters.place_object_scale_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _POS_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _POS_WL_MODEL,
            run_place_object_scale_compiled_episodes,
        )
        live_summary = run_place_object_scale_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _POS_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _POS_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "place_a2b_left":
        from adapters.place_a2b_left_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _PA2BL_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _PA2BL_WL_MODEL,
            run_place_a2b_left_compiled_episodes,
        )
        live_summary = run_place_a2b_left_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _PA2BL_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _PA2BL_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "place_a2b_right":
        from adapters.place_a2b_right_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _PA2BR_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _PA2BR_WL_MODEL,
            run_place_a2b_right_compiled_episodes,
        )
        live_summary = run_place_a2b_right_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _PA2BR_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _PA2BR_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "put_object_cabinet":
        from adapters.put_object_cabinet_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _POC_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _POC_WL_MODEL,
            run_put_object_cabinet_compiled_episodes,
        )
        live_summary = run_put_object_cabinet_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _POC_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _POC_WL_ASSET,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "place_object_basket":
        from adapters.place_object_basket_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _POB_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _POB_WL_MODEL,
            run_place_object_basket_compiled_episodes,
        )
        live_summary = run_place_object_basket_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _POB_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _POB_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "place_can_basket":
        from adapters.place_can_basket_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT,
            DEFAULT_WORLDLA_MODEL_DIR,
            run_place_can_basket_compiled_episodes,
        )

        live_summary = run_place_can_basket_compiled_episodes(
            plan, cal, output_dir=out_dir, task_config_name=args.task_config,
            episodes=args.episodes, seed=args.seed, pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or DEFAULT_WORLDLA_MODEL_DIR,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or DEFAULT_WORLDLA_ASSET_CKPT,
            right_plan=load_and_compile_rule(args.right_rule) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "place_bread_skillet":
        from adapters.place_bread_skillet_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _BSK_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _BSK_WL_MODEL,
            run_place_bread_skillet_compiled_episodes,
        )
        live_summary = run_place_bread_skillet_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _BSK_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _BSK_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "place_burger_fries":
        from adapters.place_burger_fries_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _PBF_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _PBF_WL_MODEL,
            run_place_burger_fries_compiled_episodes,
        )
        live_summary = run_place_burger_fries_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _PBF_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _PBF_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "place_cans_plasticbox":
        from adapters.place_cans_plasticbox_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _PCP_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _PCP_WL_MODEL,
            run_place_cans_plasticbox_compiled_episodes,
        )
        live_summary = run_place_cans_plasticbox_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _PCP_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _PCP_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "place_bread_basket":
        from adapters.place_bread_basket_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _PBB_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _PBB_WL_MODEL,
            run_place_bread_basket_compiled_episodes,
        )
        live_summary = run_place_bread_basket_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _PBB_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _PBB_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "dump_bin_bigbin":
        from adapters.dump_bin_bigbin_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _DBB_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _DBB_WL_MODEL,
            run_dump_bin_bigbin_compiled_episodes,
        )

        return run_dump_bin_bigbin_compiled_episodes(
            plan,
            cal,
            output_dir=args.output,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _DBB_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _DBB_WL_ASSET,
        )

    if plan.task == "hanging_mug":
        from adapters.hanging_mug_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _HM_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _HM_WL_MODEL,
            run_hanging_mug_compiled_episodes,
        )
        live_summary = run_hanging_mug_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _HM_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _HM_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "blocks_ranking_size":
        from adapters.blocks_ranking_size_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _BS_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _BS_WL_MODEL,
            run_blocks_ranking_size_compiled_episodes,
        )
        live_summary = run_blocks_ranking_size_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _BS_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _BS_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "blocks_ranking_rgb":
        from adapters.blocks_ranking_rgb_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _BR_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _BR_WL_MODEL,
            run_blocks_ranking_rgb_compiled_episodes,
        )
        live_summary = run_blocks_ranking_rgb_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            worldla_model_dir=args.worldla_model_dir or _BR_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _BR_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "handover_mic":
        from adapters.handover_mic_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _HM_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _HM_WL_MODEL,
            run_handover_mic_compiled_episodes,
        )
        live_summary = run_handover_mic_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            take_steps=args.take_steps,
            worldla_model_dir=args.worldla_model_dir or _HM_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _HM_WL_ASSET,
            right_plan=load_and_compile_rule(args.right_rule, allow_missing_geometry=args.allow_missing_geometry) if args.right_rule else None,
        )
        print(json.dumps(live_summary, indent=2))
        return 0
    if plan.task == "handover_block" and not args.allow_missing_geometry and args.policy_backend == "worldla":
        from adapters.handover_block_v2_compiled_runner import (
            DEFAULT_WORLDLA_ASSET_CKPT as _HB2_WL_ASSET,
            DEFAULT_WORLDLA_MODEL_DIR as _HB2_WL_MODEL,
            run_handover_block_v2_compiled_episodes,
        )
        live_summary = run_handover_block_v2_compiled_episodes(
            plan,
            cal,
            output_dir=out_dir,
            task_config_name=args.task_config,
            episodes=args.episodes,
            seed=args.seed,
            pickup_steps=args.pickup_steps,
            take_steps=args.take_steps,
            worldla_model_dir=args.worldla_model_dir or _HB2_WL_MODEL,
            worldla_asset_checkpoint=args.worldla_asset_checkpoint or _HB2_WL_ASSET,
        )
        print(json.dumps(live_summary, indent=2, ensure_ascii=False))
        return 0
    if plan.task != "handover_block":
        raise SystemExit(f"Live perception/VLA adapter currently wired for handover_block; got {plan.task!r}")

    from adapters.handover_compiled_runner import (
        DEFAULT_LEFT_CKPT,
        DEFAULT_RIGHT_CKPT,
        DEFAULT_WORLDLA_MODEL_DIR,
        DEFAULT_WORLDLA_ASSET_CKPT,
        run_handover_compiled_episodes,
    )
    live_summary = run_handover_compiled_episodes(
        plan,
        cal,
        output_dir=out_dir,
        task_config_name=args.task_config,
        episodes=args.episodes,
        seed=args.seed,
        left_checkpoint=args.left_checkpoint or DEFAULT_LEFT_CKPT,
        right_checkpoint=args.right_checkpoint or DEFAULT_RIGHT_CKPT,
        policy_backend=args.policy_backend,
        worldla_model_dir=args.worldla_model_dir or DEFAULT_WORLDLA_MODEL_DIR,
        worldla_asset_checkpoint=args.worldla_asset_checkpoint or DEFAULT_WORLDLA_ASSET_CKPT,
        receiver_preapproach_standoff_m=args.receiver_standoff_m,
        pickup_steps=args.pickup_steps,
        take_steps=args.take_steps,
    )
    print(json.dumps(live_summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
