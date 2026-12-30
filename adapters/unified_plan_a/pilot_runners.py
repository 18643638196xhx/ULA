"""Non-invasive Plan A pilot runners for the 4 pilot tasks (zero edits to existing runners)."""
from __future__ import annotations

import gc
import json
import os
import time
from contextlib import contextmanager
from dataclasses import replace as _dc_replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from adapters.blocks_ranking_rgb_compiled_runner import (
    DEFAULT_BLOCKS_RANKING_INSTRUCTION,
    _bind_block_plan,
)
from adapters.click_bell_compiled_runner import DEFAULT_BELL_INSTRUCTION
from adapters.pillbottle_compiled_runner import (
    DEFAULT_WORLDLA_ASSET_CKPT,
    DEFAULT_WORLDLA_MODEL_DIR,
    _closure_attachment_for_arm,
    _load_pillbottle_script,
    _rollout_worldla_grasp,
)
from adapters.place_bread_skillet_compiled_runner import (
    DEFAULT_BREAD_SKILLET_INSTRUCTION,
    _fit_circle_center_xy,
)
from adapters.place_container_plate_compiled_runner import DEFAULT_CONTAINER_INSTRUCTION
from adapters.place_object_scale_compiled_runner import (
    INSTRUCTION as OBJECT_SCALE_INSTRUCTION,
    ObjectScaleEpisode,
    _object_pose_and_half_h,
    _scale_pan_pose,
)
from adapters.primitive_executors import RuntimeContext, execute_move
from adapters.rule_compiler import CompiledRulePlan, CompiledStage, remap_single_arm_plan
from adapters.rule_runtime import CompiledRuleRunner, RoboTwinRobotBackend
from adapters.runtime_frame_calibration import FrameCalibration, matrix_to_pose_wxyz, pose_wxyz_to_matrix
from adapters.unified_perception import UnifiedPerceptionWorker
from adapters.visual_grasp import ObjectTruthTerminationGuard
from adapters.worldla import WorldLA

from .pipeline import PlanASceneResult, UnifiedPlanAPerception
from .task_configs import get_task_perception_config

ULA_ROOT = Path(__file__).resolve().parents[2]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe" / "RoboTwin"

DEFAULT_PILOT_RULES: dict[str, dict[str, Any]] = {
    "blocks_ranking_rgb": {
        "rule": ULA_ROOT / "rule_snapshots/blocks_ranking_rgb/blocks_ranking_rgb_rgbd_left_v1.yaml",
        "right_rule": None,
        "allow_missing_geometry": False,
    },
    "click_bell": {
        "rule": ULA_ROOT / "rule_snapshots/click_bell/click_bell_rgbd_left_v1.yaml",
        "right_rule": None,
        "allow_missing_geometry": True,
    },
    "place_container_plate": {
        "rule": ULA_ROOT / "rule_snapshots/place_container_plate/place_container_plate_rgbd_left_v1.yaml",
        "right_rule": ULA_ROOT / "rule_snapshots/place_container_plate/place_container_plate_rgbd_right_v1.yaml",
        "allow_missing_geometry": False,
    },
    "place_object_scale": {
        "rule": ULA_ROOT / "rule_snapshots/place_object_scale/place_object_scale_rgbd_left_v1.yaml",
        "right_rule": ULA_ROOT / "rule_snapshots/place_object_scale/place_object_scale_rgbd_right_v1.yaml",
        "allow_missing_geometry": False,
    },
    "place_bread_skillet": {
        "rule": ULA_ROOT / "results/demo_primitives_place_bread_skillet_skillet_left_v2/tasks/place_bread_skillet/rule.yaml",
        "right_rule": ULA_ROOT / "results/demo_primitives_place_bread_skillet_skillet_right_v2/tasks/place_bread_skillet/rule.yaml",
        "allow_missing_geometry": False,
        "model_demo_bank": ULA_ROOT / "results/bread_skillet_model_bank_complete_v4_20261212/bank.json",
    },
}


def _extract_head_rgbd(task: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if hasattr(task, "get_obs"):
        cam = task.get_obs()["observation"]["head_camera"]
    else:
        cam = task.get_camera_observation("head_camera")
    rgb = np.asarray(cam["rgb"])
    depth = np.asarray(cam["depth"], dtype=float)
    if depth.size and float(np.nanmax(depth)) < 20.0:
        depth = depth * 1000.0
    intr = np.asarray(cam["intrinsic_cv"], dtype=float)
    ext = np.asarray(cam["extrinsic_cv"], dtype=float)
    return rgb, depth, intr, ext


def _ee_positions_world(task: Any) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for arm in ("left", "right"):
        try:
            pose = task.get_arm_pose(arm)
            if pose is not None and len(pose) >= 3:
                out.append(np.asarray(pose[:3], dtype=float))
        except Exception:
            continue
    return out


def _summarize_plan_a(scene: PlanASceneResult) -> dict[str, Any]:
    return {
        "table_z_m": round(float(scene.table_z), 5),
        "timings_s": dict(scene.timings_s),
        "targets": {
            k: {
                "source": t.source,
                "n_points": int(len(t.points)),
                "center": [round(float(v), 4) for v in t.center],
            }
            for k, t in scene.targets.items()
        },
    }


def _make_cfg(mod: Any, task_config_name: str, instruction: str, output_dir: Path, max_steps: int) -> dict[str, Any]:
    fake_args = SimpleNamespace(
        task_config=task_config_name,
        arm=None,
        camera_shader="default",
        render_freq=0,
        clear_cache_freq=1,
        eval_video_log=False,
        video=False,
        randomized=(task_config_name == "demo_randomized"),
        seed=0,
        episodes=1,
        output=output_dir,
        instruction=instruction,
        object_prompt="",
        target_prompt=None,
        max_vla_steps=max_steps,
    )
    cfg = mod.task_config(fake_args)
    cfg["need_plan"] = True
    cfg["render_freq"] = 0
    cfg["save_data"] = False
    return cfg


def _is_run_ok(rr: dict[str, Any]) -> bool:
    stages = rr.get("stages", [])
    return bool(
        rr.get("ok")
        or rr.get("success")
        or rr.get("controller_complete")
        or (len(stages) > 0 and all(bool(s.get("success")) for s in stages))
    )


def run_blocks_ranking_rgb_plan_a(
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
    output_dir = Path(output_dir).resolve()
    worldla_model_dir = Path(worldla_model_dir).resolve()
    worldla_asset_checkpoint = Path(worldla_asset_checkpoint).resolve()
    old_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    mod = _load_pillbottle_script()
    from envs.blocks_ranking_rgb import blocks_ranking_rgb  # noqa: PLC0415
    from envs.utils.create_actor import UnStableError  # noqa: PLC0415

    cfg = _make_cfg(mod, task_config_name, DEFAULT_BLOCKS_RANKING_INSTRUCTION, output_dir, max(600, pickup_steps * 3 + 200))
    policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)
    worker = UnifiedPerceptionWorker(ULA_ROOT, output_dir / "perception_worker")
    plan_a_cfg = get_task_perception_config("blocks_ranking_rgb")
    rows: list[dict[str, Any]] = []
    ep_seed = seed
    try:
        for ep_idx in range(episodes):
            t0 = time.perf_counter()
            while True:
                task = blocks_ranking_rgb()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    break
                except UnStableError:
                    try:
                        task.close_env()
                    except Exception:
                        pass
                    ep_seed += 1
                    if ep_seed > seed + episodes + 50:
                        raise
            ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            try:
                task.step_lim = max(800, pickup_steps * 3 + 300)
                if not task.get_instruction():
                    task.set_instruction(DEFAULT_BLOCKS_RANKING_INSTRUCTION)
                perception_cache: dict[str, Any] = {}
                perc_summary: dict[str, Any] = {}

                def _ensure_initial_perception():
                    if perception_cache:
                        return
                    rgb, depth, intr, ext = _extract_head_rgbd(task)
                    perc = UnifiedPlanAPerception(worker, ep_dir / "perception")
                    scene = perc.estimate_scene(
                        rgb, depth, intr, ext, plan_a_cfg,
                        ee_positions_world=_ee_positions_world(task),
                    )
                    half_heights = []
                    for name in ("red_block", "green_block", "blue_block"):
                        t_res = scene.targets[name]
                        perception_cache[name] = t_res.pose
                        half_heights.append(0.5 * max(0.02, float(t_res.points[:, 2].max() - scene.table_z)))
                    half_h = float(np.median(half_heights))
                    slot_y = float(os.environ.get("ULA_BLOCKS_SLOT_Y", "-0.15"))
                    for slot_name, slot_x in (("red_slot", -0.085), ("green_slot", 0.0), ("blue_slot", 0.085)):
                        T_slot = np.eye(4, dtype=float)
                        T_slot[:3, 3] = [slot_x, slot_y, scene.table_z + half_h]
                        perception_cache[slot_name] = T_slot
                    perception_cache["_table_z"] = scene.table_z
                    perc_summary.update(_summarize_plan_a(scene))

                def perception_fn(entity_name: str, reason: str) -> np.ndarray | None:
                    _ensure_initial_perception()
                    return perception_cache.get(entity_name)

                def vla_fn(stage: CompiledStage, ctx: RuntimeContext) -> dict[str, Any]:
                    if stage.primitive != "grasp":
                        return {"success": False, "reason": f"unsupported_vla_primitive:{stage.primitive}"}
                    arm = stage.arm or "left"
                    obj_name = stage.object_name or "block"
                    policy.load()
                    start_pose = list(ctx.robot_backend.get_arm_pose(arm))
                    res: dict[str, Any] = {}
                    for grasp_try in range(2):
                        with mod.policy_without_truth(policy):
                            res = _rollout_worldla_grasp(
                                task, policy, arm, max_steps=pickup_steps,
                                minimum_blocked_opening=0.015, abort_on_empty_close_steps=10,
                            )
                        res["grasp_attempt"] = grasp_try + 1
                        if res.get("physical_grasp_confirmed"):
                            break
                        if grasp_try == 0:
                            ctx.robot_backend.set_gripper(arm, 1.0)
                            if ctx.robot_backend.move_to_pose(arm, start_pose):
                                ctx.robot_backend.settle_to_pose(arm, start_pose, 0.015, 10.0, max_steps=40)
                            if hasattr(policy, "reset"):
                                policy.reset()
                            task.step_lim = int(task.take_action_cnt) + max(400, pickup_steps + 200)
                    att_mat, att_info = None, {}
                    if obj_name in perception_cache and res.get("commands") and res.get("physical_grasp_confirmed"):
                        try:
                            att_mat, att_info = _closure_attachment_for_arm(perception_cache[obj_name], res["commands"], arm)
                        except Exception as exc:
                            att_info = {"closure_attachment_error": str(exc)}
                    res["attachment_info"] = att_info
                    if att_mat is not None:
                        res["attachment"] = np.asarray(att_mat, dtype=float).tolist()
                        res["attachment_source"] = "closure_attachment"
                    res["success"] = bool(res.get("physical_grasp_confirmed"))
                    if not res["success"]:
                        res["reason"] = f"{obj_name}_grasp_not_confirmed:{res.get('stop_reason')}"
                    return res

                all_stages: list[dict[str, Any]] = []
                overall_ok = True
                failed_stage, failure_reason = None, None
                with mod.ObjectTruthTerminationGuard(task):
                    mod.snapshot(task, ep_dir, "initial")
                    try:
                        _ensure_initial_perception()
                        backend = RoboTwinRobotBackend(task)
                        init_poses = {"left": backend.get_arm_pose("left"), "right": backend.get_arm_pose("right")}
                        last_arm: str | None = None
                        for block_name, slot_name in (("red_block", "red_slot"), ("green_block", "green_slot"), ("blue_block", "blue_slot")):
                            arm = "left" if float(perception_cache[block_name][0, 3]) < 0.0 else "right"
                            if last_arm is not None and last_arm != arm:
                                backend.move_to_pose(last_arm, init_poses[last_arm])
                                backend.settle_to_pose(last_arm, init_poses[last_arm], 0.02, 15.0, max_steps=40)
                            base_p = right_plan if (arm == "right" and right_plan is not None) else plan
                            ep_plan = _bind_block_plan(base_p, arm, block_name, slot_name)
                            tz = float(perception_cache["_table_z"])
                            ctx = RuntimeContext(
                                robot_backend=backend, calibration=calibration,
                                perception_fn=perception_fn, vla_fn=vla_fn,
                                pos_tol_m=0.03, rot_tol_deg=20.0,
                                preplace_lift_m=0.08, retreat_lift_m=0.08, place_release_clearance_m=0.006,
                                uses_object_truth=False,
                                object_init_z_min={block_name: tz}, support_z_top={slot_name: tz},
                            )
                            rr = CompiledRuleRunner(ep_plan, ctx).run()
                            all_stages.extend(rr.get("stages", []))
                            last_arm = arm
                            if not _is_run_ok(rr):
                                overall_ok = False
                                failed_stage = rr.get("failed_stage")
                                failure_reason = rr.get("failure_reason")
                                break
                    except Exception as exc:
                        overall_ok = False
                        failed_stage = "runtime"
                        failure_reason = f"{type(exc).__name__}:{exc}"
                    mod.snapshot(task, ep_dir, "final")

                task_success = bool(task.check_success())
                row = {
                    "episode": ep_idx, "seed": ep_seed,
                    "controller_complete": overall_ok, "task_success": task_success,
                    "failed_stage": failed_stage, "failure_reason": failure_reason,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "plan_a": perc_summary,
                }
                (ep_dir / "result.json").write_text(json.dumps({**row, "stages": all_stages}, indent=2, default=str))
                rows.append(row)
                print(f"[plan_a:blocks_ranking_rgb] ep={ep_idx} seed={ep_seed} ctrl={overall_ok} ok={task_success} t={row['elapsed_s']}s reason={failure_reason}", flush=True)
            finally:
                try:
                    task.close_env()
                except Exception:
                    pass
                ep_seed += 1
    finally:
        worker.close()
        os.chdir(old_cwd)

    summary = {
        "task": "blocks_ranking_rgb", "pipeline": "unified_plan_a", "task_config": task_config_name,
        "episodes": len(rows),
        "controller_complete": sum(1 for r in rows if r["controller_complete"]),
        "task_success": sum(1 for r in rows if r["task_success"]),
        "success_rate": (sum(1 for r in rows if r["task_success"]) / len(rows)) if rows else 0.0,
        "rows": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def run_click_bell_plan_a(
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
    output_dir = Path(output_dir).resolve()
    worldla_model_dir = Path(worldla_model_dir).resolve()
    worldla_asset_checkpoint = Path(worldla_asset_checkpoint).resolve()
    old_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    mod = _load_pillbottle_script()
    from envs.click_bell import click_bell  # noqa: PLC0415
    from envs.utils.create_actor import UnStableError  # noqa: PLC0415

    cfg = _make_cfg(mod, task_config_name, DEFAULT_BELL_INSTRUCTION, output_dir, max(400, pickup_steps + 200))
    policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)
    worker = UnifiedPerceptionWorker(ULA_ROOT, output_dir / "perception_worker")
    plan_a_cfg = get_task_perception_config("click_bell")
    os.environ.setdefault("ULA_PRESS_EXTRA_DESCENT_M", "0.06")
    os.environ.setdefault("ULA_PRESS_CLOSE_GRIPPER", "1")
    os.environ.setdefault("ULA_PRESS_KEEP_CONTACT", "1")
    rows: list[dict[str, Any]] = []
    next_seed = seed
    try:
        for ep_idx in range(episodes):
            ep_seed = next_seed
            next_seed += 1
            t0 = time.perf_counter()
            task = click_bell()
            try:
                while True:
                    try:
                        task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                        break
                    except UnStableError:
                        try:
                            task.close_env()
                        except Exception:
                            pass
                        ep_seed = next_seed
                        next_seed += 1
                        task = click_bell()
                ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
                ep_dir.mkdir(parents=True, exist_ok=True)
                task.step_lim = max(400, pickup_steps + 200)
                if not task.get_instruction():
                    task.set_instruction(DEFAULT_BELL_INSTRUCTION)
                perception_cache: dict[str, np.ndarray] = {}
                perc_summary: dict[str, Any] = {}

                def _ensure_initial_perception():
                    if perception_cache:
                        return
                    rgb, depth, intr, ext = _extract_head_rgbd(task)
                    perc = UnifiedPlanAPerception(worker, ep_dir / "perception")
                    scene = perc.estimate_scene(
                        rgb, depth, intr, ext, plan_a_cfg,
                        ee_positions_world=_ee_positions_world(task),
                    )
                    perception_cache["bell"] = scene.targets["bell"].pose
                    perc_summary.update(_summarize_plan_a(scene))

                def perception_fn(entity_name: str, reason: str) -> np.ndarray | None:
                    _ensure_initial_perception()
                    return perception_cache.get(entity_name)

                def vla_fn(stage: CompiledStage, ctx: RuntimeContext) -> dict[str, Any]:
                    if stage.primitive != "grasp":
                        return {"success": False, "reason": f"unsupported_vla_primitive:{stage.primitive}"}
                    arm = stage.arm or "left"
                    policy.load()
                    res = _rollout_worldla_grasp(task, policy, arm, max_steps=pickup_steps)
                    res["success"] = float(res.get("final_gripper_cmd", 1.0)) <= 0.05
                    res["confirmation_source"] = "gripper_closed_command"
                    return res

                chosen_arm = plan.active_arms[0] if plan.active_arms else "left"
                try:
                    _ensure_initial_perception()
                    chosen_arm = "right" if float(perception_cache["bell"][0, 3]) >= 0.0 else "left"
                    if chosen_arm == "right" and right_plan is not None:
                        ep_plan = right_plan
                    elif chosen_arm == "left" and plan.active_arms == ("left",):
                        ep_plan = plan
                    else:
                        ep_plan = remap_single_arm_plan(plan, chosen_arm)
                    press_idx = next((i for i, s in enumerate(ep_plan.stages) if s.primitive == "press"), None)
                    if press_idx is not None and len(ep_plan.stages) > press_idx + 1:
                        ep_plan = _dc_replace(ep_plan, stages=tuple(ep_plan.stages[: press_idx + 1]))
                    ctx = RuntimeContext(
                        robot_backend=RoboTwinRobotBackend(task), calibration=calibration,
                        perception_fn=perception_fn, vla_fn=vla_fn,
                        pos_tol_m=0.03, rot_tol_deg=20.0, uses_object_truth=False,
                    )
                    run_result = CompiledRuleRunner(ep_plan, ctx).run()
                except Exception as exc:
                    run_result = {"success": False, "failed_stage": "runtime", "failure_reason": f"{type(exc).__name__}:{exc}", "stages": []}

                task_success = bool(task.check_success())
                controller_complete = _is_run_ok(run_result)
                row = {
                    "episode": ep_idx, "seed": ep_seed, "selected_arm": chosen_arm,
                    "controller_complete": controller_complete, "task_success": task_success,
                    "failure_stage": run_result.get("failed_stage") or run_result.get("failure_stage"),
                    "failure_reason": run_result.get("failure_reason") or run_result.get("reason"),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "plan_a": perc_summary,
                }
                rows.append(row)
                (ep_dir / "result.json").write_text(json.dumps({"summary": row, "compiled_run": run_result}, indent=2, default=str))
                print(f"[plan_a:click_bell] ep={ep_idx} seed={ep_seed} ctrl={controller_complete} ok={task_success} t={row['elapsed_s']}s reason={row['failure_reason']}", flush=True)
            finally:
                try:
                    task.close_env()
                except Exception:
                    pass
    finally:
        worker.close()
        os.chdir(old_cwd)

    summary = {
        "task": "click_bell", "pipeline": "unified_plan_a", "task_config": task_config_name,
        "episodes": len(rows),
        "controller_complete": sum(1 for r in rows if r["controller_complete"]),
        "task_success": sum(1 for r in rows if r["task_success"]),
        "success_rate": (sum(1 for r in rows if r["task_success"]) / len(rows)) if rows else 0.0,
        "rows": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def run_place_container_plate_plan_a(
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
    output_dir = Path(output_dir).resolve()
    worldla_model_dir = Path(worldla_model_dir).resolve()
    worldla_asset_checkpoint = Path(worldla_asset_checkpoint).resolve()
    old_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    mod = _load_pillbottle_script()
    from envs.place_container_plate import place_container_plate  # noqa: PLC0415

    cfg = _make_cfg(mod, task_config_name, DEFAULT_CONTAINER_INSTRUCTION, output_dir, max(400, pickup_steps + 200))
    policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)
    worker = UnifiedPerceptionWorker(ULA_ROOT, output_dir / "perception_worker")
    plan_a_cfg = get_task_perception_config("place_container_plate")
    rows: list[dict[str, Any]] = []
    try:
        ep_idx, seed_cursor, unstable_retries = 0, seed, 0
        while ep_idx < episodes:
            ep_seed = seed_cursor
            seed_cursor += 1
            t0 = time.perf_counter()
            task = place_container_plate()
            try:
                task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
                ep_dir.mkdir(parents=True, exist_ok=True)
                task.step_lim = max(400, pickup_steps + 200)
                if not task.get_instruction():
                    task.set_instruction(DEFAULT_CONTAINER_INSTRUCTION)
                perception_cache: dict[str, np.ndarray] = {}
                perc_summary: dict[str, Any] = {}

                def _ensure_initial_perception():
                    if perception_cache:
                        return
                    rgb, depth, intr, ext = _extract_head_rgbd(task)
                    perc = UnifiedPlanAPerception(worker, ep_dir / "perception")
                    scene = perc.estimate_scene(
                        rgb, depth, intr, ext, plan_a_cfg,
                        ee_positions_world=_ee_positions_world(task),
                    )
                    c_res = scene.targets["container"]
                    p_res = scene.targets["plate"]
                    perception_cache["container"] = c_res.pose
                    perception_cache["plate"] = p_res.pose
                    if len(c_res.points) >= 10:
                        perception_cache["_obj_zmin"] = np.array([float(np.percentile(c_res.points[:, 2], 5))])
                    if len(p_res.points) >= 10:
                        perception_cache["_sup_ztop"] = np.array([float(np.percentile(p_res.points[:, 2], 90))])
                    perc_summary.update(_summarize_plan_a(scene))

                def perception_fn(entity_name: str, reason: str) -> np.ndarray | None:
                    _ensure_initial_perception()
                    return perception_cache.get(entity_name)

                def vla_fn(stage: CompiledStage, ctx: RuntimeContext) -> dict[str, Any]:
                    if stage.primitive != "grasp":
                        return {"success": False, "reason": f"unsupported_vla_primitive:{stage.primitive}"}
                    arm = stage.arm or "left"
                    policy.load()
                    start_pose = list(ctx.robot_backend.get_arm_pose(arm))
                    res: dict[str, Any] = {}
                    for grasp_try in range(2):
                        with mod.policy_without_truth(policy):
                            res = _rollout_worldla_grasp(
                                task, policy, arm, max_steps=pickup_steps, abort_on_empty_close_steps=12,
                            )
                        res["grasp_attempt"] = grasp_try + 1
                        if res.get("physical_grasp_confirmed"):
                            break
                        if grasp_try == 0:
                            ctx.robot_backend.set_gripper(arm, 1.0)
                            if ctx.robot_backend.move_to_pose(arm, start_pose):
                                ctx.robot_backend.settle_to_pose(arm, start_pose, 0.015, 10.0, max_steps=40)
                            if hasattr(policy, "reset"):
                                policy.reset()
                            task.step_lim = int(task.take_action_cnt) + max(400, pickup_steps + 200)
                    att_mat, att_info = None, {}
                    if "container" in perception_cache and res.get("commands"):
                        try:
                            att_mat, att_info = _closure_attachment_for_arm(perception_cache["container"], res["commands"], arm)
                        except Exception as exc:
                            att_info = {"closure_attachment_error": str(exc)}
                    res["attachment_info"] = att_info
                    if att_mat is not None:
                        res["attachment"] = np.asarray(att_mat, dtype=float).tolist()
                        res["attachment_source"] = "closure_attachment"
                    res["success"] = bool(res.get("physical_grasp_confirmed"))
                    if not res["success"]:
                        res["reason"] = f"container_grasp_not_confirmed:cmd={res.get('final_gripper_cmd', -1):.3f}"
                    return res

                chosen_arm = plan.active_arms[0] if plan.active_arms else "left"
                with mod.ObjectTruthTerminationGuard(task):
                    mod.snapshot(task, ep_dir, "initial")
                    try:
                        _ensure_initial_perception()
                        chosen_arm = "right" if float(perception_cache["container"][0, 3]) >= 0.0 else "left"
                        if chosen_arm == "right" and right_plan is not None:
                            ep_plan = right_plan
                        elif chosen_arm == "left" and plan.active_arms == ("left",):
                            ep_plan = plan
                        else:
                            ep_plan = remap_single_arm_plan(plan, chosen_arm)
                        ctx = RuntimeContext(
                            robot_backend=RoboTwinRobotBackend(task), calibration=calibration,
                            perception_fn=perception_fn, vla_fn=vla_fn,
                            pos_tol_m=0.03, rot_tol_deg=20.0, uses_object_truth=False,
                            object_init_z_min=({"container": float(perception_cache["_obj_zmin"][0])} if "_obj_zmin" in perception_cache else {}),
                            support_z_top=({"plate": float(perception_cache["_sup_ztop"][0])} if "_sup_ztop" in perception_cache else {}),
                        )
                        run_result = CompiledRuleRunner(ep_plan, ctx).run()
                    except Exception as exc:
                        run_result = {"success": False, "failed_stage": "initial_perception", "failure_reason": f"{type(exc).__name__}:{exc}", "stages": []}
                    mod.snapshot(task, ep_dir, "final")

                controller_complete = _is_run_ok(run_result)
                task_success = bool(task.check_success())
                row = {
                    "episode": ep_idx, "seed": ep_seed, "selected_arm": chosen_arm,
                    "controller_complete": controller_complete, "task_success": task_success,
                    "failure_stage": run_result.get("failed_stage") or run_result.get("failure_stage"),
                    "failure_reason": run_result.get("failure_reason") or run_result.get("reason"),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "plan_a": perc_summary,
                }
                rows.append(row)
                ep_idx += 1
                (ep_dir / "result.json").write_text(json.dumps({"summary": row, "compiled_run": run_result}, indent=2, default=str))
                print(f"[plan_a:place_container_plate] ep={ep_idx-1} seed={ep_seed} ctrl={controller_complete} ok={task_success} t={row['elapsed_s']}s reason={row['failure_reason']}", flush=True)
            except Exception as exc:
                if type(exc).__name__ == "UnStableError" and unstable_retries < 20:
                    unstable_retries += 1
                    continue
                ep_idx += 1
                rows.append({
                    "episode": ep_idx - 1, "seed": ep_seed, "selected_arm": None,
                    "controller_complete": False, "task_success": False,
                    "failure_stage": "scene_or_runtime_error", "failure_reason": f"{type(exc).__name__}:{exc}",
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                })
            finally:
                try:
                    task.close_env()
                except Exception:
                    pass
    finally:
        worker.close()
        os.chdir(old_cwd)

    summary = {
        "task": "place_container_plate", "pipeline": "unified_plan_a", "task_config": task_config_name,
        "episodes": len(rows),
        "controller_complete": sum(1 for r in rows if r["controller_complete"]),
        "task_success": sum(1 for r in rows if r["task_success"]),
        "success_rate": (sum(1 for r in rows if r["task_success"]) / len(rows)) if rows else 0.0,
        "rows": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


class _PlanAObjectScaleEpisode(ObjectScaleEpisode):
    """Subclass of ObjectScaleEpisode replacing only initial_observation with UnifiedPlanAPerception."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.plan_a_summary: dict[str, Any] = {}

    def initial_observation(self) -> str:
        rgb, depth, intr, ext = _extract_head_rgbd(self.task)
        cfg = get_task_perception_config("place_object_scale")
        perc = UnifiedPlanAPerception(self.worker, self.output / "perception")
        scene = perc.estimate_scene(
            rgb, depth, intr, ext, cfg,
            ee_positions_world=_ee_positions_world(self.task),
        )
        self.ctx.table_z = scene.table_z
        scale_pts = scene.targets["scale"].points
        obj_pts = scene.targets["object"].points
        scale_pose, self.pan_z = _scale_pan_pose(scale_pts, scene.table_z)
        obj_pose, self.obj_half_h = _object_pose_and_half_h(obj_pts, scene.table_z)
        self.poses["scale"] = scale_pose
        self.clouds["scale"] = scale_pts
        self.poses["object"] = obj_pose
        self.clouds["object"] = obj_pts
        self.plan_a_summary = _summarize_plan_a(scene)
        mid_x = 0.5 * (self.ctx.current_ee_matrix("left")[0, 3] + self.ctx.current_ee_matrix("right")[0, 3])
        return "left" if obj_pose[0, 3] < mid_x else "right"


def run_place_object_scale_plan_a(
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
    plans: dict[str, CompiledRulePlan] = {}
    for candidate in (plan, right_plan):
        if candidate is None:
            continue
        arm = candidate.stage_map()["object_grasp"].arm
        plans[arm] = candidate

    output_dir = Path(output_dir).resolve()
    worldla_model_dir = Path(worldla_model_dir).resolve()
    worldla_asset_checkpoint = Path(worldla_asset_checkpoint).resolve()
    old_cwd = os.getcwd()
    rows: list[dict[str, Any]] = []
    worker = None
    try:
        os.chdir(ROBOTWIN_ROOT)
        from envs.place_object_scale import place_object_scale  # noqa: PLC0415
        from envs.utils.create_actor import UnStableError  # noqa: PLC0415
        from scripts.run_place_empty_cup_vision import load_task_args  # noqa: PLC0415

        cfg = load_task_args(
            ROBOTWIN_ROOT / f"env_cfg/task_config/{task_config_name}.yml",
            task_name="place_object_scale",
        )
        cfg.update(
            need_plan=True, render_freq=0, eval_mode=True, save_data=False,
            camera_shader_dir="default", fast_eval_mode=True,
            eval_video_log=False, eval_video_save_dir=None, head_camera_only=False,
        )
        cfg["camera"].update(collect_head_camera=True, collect_wrist_camera=True)
        cfg["data_type"].update(
            rgb=True, depth=True, endpose=True, qpos=True,
            mesh_segmentation=False, actor_segmentation=False,
        )
        policy_guard = _load_pillbottle_script().policy_without_truth
        policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)
        worker = UnifiedPerceptionWorker(ULA_ROOT, output_dir / "perception_worker")
        next_seed = seed
        for ep_idx in range(episodes):
            t0 = time.perf_counter()
            ep_seed = next_seed
            next_seed += 1
            task = place_object_scale()
            setup = False
            while True:
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    setup = True
                    break
                except UnStableError:
                    try:
                        task.close_env()
                    except Exception:
                        pass
                    ep_seed = next_seed
                    next_seed += 1
                    task = place_object_scale()
            ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            selected_arm = None
            plan_a_summary: dict[str, Any] = {}
            try:
                task.step_lim = max(pickup_steps + 250, 550)
                task.set_instruction(OBJECT_SCALE_INSTRUCTION)
                with ObjectTruthTerminationGuard(task):
                    episode = _PlanAObjectScaleEpisode(
                        task, calibration, policy, worker, ep_dir, pickup_steps, policy_guard,
                    )
                    selected_arm = episode.initial_observation()
                    plan_a_summary = episode.plan_a_summary
                    if selected_arm not in plans:
                        raise ValueError(f"missing_rule_for_observed_{selected_arm}_pickup")
                    result = CompiledRuleRunner(
                        plans[selected_arm], episode.ctx, stage_executor=episode.execute,
                    ).run()
            except Exception as exc:
                result = {
                    "controller_complete": False, "failure_stage": "runtime",
                    "failure_reason": f"{type(exc).__name__}:{exc}", "stages": [],
                }
            finally:
                task_success = False
                if setup:
                    try:
                        task_success = bool(task.check_success())
                    except Exception:
                        task_success = False
                    try:
                        task.close_env()
                    except Exception:
                        pass
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            controller_complete = _is_run_ok(result)
            row = {
                "episode": ep_idx, "seed": ep_seed, "selected_arm": selected_arm,
                "controller_complete": controller_complete, "task_success": task_success,
                "failure_stage": result.get("failed_stage") or result.get("failure_stage"),
                "failure_reason": result.get("failure_reason") or result.get("reason"),
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "plan_a": plan_a_summary,
            }
            rows.append(row)
            (ep_dir / "result.json").write_text(json.dumps({"summary": row, "compiled_run": result}, indent=2, default=str))
            print(f"[plan_a:place_object_scale] ep={ep_idx} seed={ep_seed} ctrl={controller_complete} ok={task_success} t={row['elapsed_s']}s reason={row['failure_reason']}", flush=True)
    finally:
        if worker is not None:
            worker.close()
        os.chdir(old_cwd)

    summary = {
        "task": "place_object_scale", "pipeline": "unified_plan_a", "task_config": task_config_name,
        "episodes": len(rows),
        "controller_complete": sum(1 for r in rows if r["controller_complete"]),
        "task_success": sum(1 for r in rows if r["task_success"]),
        "success_rate": (sum(1 for r in rows if r["task_success"]) / len(rows)) if rows else 0.0,
        "rows": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def _bread_skillet_approach_plan(plan: CompiledRulePlan) -> CompiledRulePlan:
    """Keep v2 world-aligned references and orient jaws across elongated bread.

    Only the wrist orientation is adapted by the common primitive executor;
    the demonstrated approach translation and the skillet stages stay intact.
    Round and square bread retain the demonstrated wrist orientation.
    """
    return _dc_replace(plan, stages=tuple(
        _dc_replace(stage, principal_axis_alignment="short_xy")
        if stage.object_name == "bread" and stage.primitive == "move" and stage.role == "approach"
        else stage
        for stage in plan.stages
    ))


def _preserve_orientation_about_anchor(nominal_goal, current_rotation, object_anchor):
    """Keep an observed functional anchor's demonstrated destination fixed.

    A shallow pan need not turn its handle to carry its bowl to that position.
    Removing this free rotation avoids twisting a thin handle inside the jaws.
    """
    goal = np.asarray(nominal_goal, dtype=float).copy()
    anchor = np.asarray(object_anchor, dtype=float)
    destination = goal[:3, :3] @ anchor + goal[:3, 3]
    goal[:3, :3] = current_rotation
    goal[:3, 3] = destination - goal[:3, :3] @ anchor
    return goal


def _correct_held_translation(context, arm, observed_xyz, max_shift_m=0.06):
    """Update a held object's center from vision without inventing its rotation."""
    hand = context.current_ee_matrix(arm)
    held = hand @ context.attachments[arm]
    observed = np.asarray(observed_xyz, dtype=float)
    if observed.shape != (3,) or not np.all(np.isfinite(observed)):
        return {"accepted": False, "reason": "invalid_observed_center"}
    shift = observed - held[:3, 3]
    distance = float(np.linalg.norm(shift))
    audit = {"accepted": distance <= max_shift_m, "shift_m": shift.tolist(),
             "distance_m": distance, "uses_object_truth": False}
    if audit["accepted"]:
        held[:3, 3] = observed
        context.attachments[arm] = np.linalg.solve(hand, held)
    return audit


@contextmanager
def _hold_other_arm(task, active_arm: str):
    """Mask all policy commands to the other arm, including its gripper."""
    if active_arm not in ("left", "right"):
        raise ValueError("An individual active arm is required")
    joints = {
        arm: list(getattr(task.robot, f"get_{arm}_arm_real_jointState")())
        for arm in ("left", "right")
    }
    other = "right" if active_arm == "left" else "left"
    split = len(joints["left"])
    other_slice = slice(0, split) if other == "left" else slice(split, split + len(joints["right"]))
    held = np.asarray(joints[other], dtype=float)
    held[-1] = float(getattr(task.robot, f"get_{other}_gripper_val")())
    original = task.take_action

    def protected_action(values, action_type="qpos"):
        if action_type != "qpos":
            raise ValueError("Protected local grasp requires joint-space actions")
        command = np.asarray(values).copy()
        if command.ndim != 1 or len(command) != len(joints["left"]) + len(joints["right"]):
            raise ValueError("Unexpected dual-arm action shape")
        command[other_slice] = held
        return original(command, action_type)

    task.take_action = protected_action
    try:
        yield
    finally:
        task.take_action = original


def _retry_bread_grasp(stage, approach, ctx, refresh_bread, regrasp, initial_result):
    """One fresh visual approach after an empty grasp, without moving its peer."""
    audit: dict[str, Any] = {}
    failed = dict(initial_result)
    failed["recovery"] = audit
    arm = stage.arm
    old_shifts = ctx.approach_contact_shift_by_arm
    try:
        if not ctx.robot_backend.set_gripper(arm, 1.0):
            audit["reason"] = "reopen_failed"
            return failed
        retreat = ctx.current_ee_matrix(arm)
        retreat[2, 3] += ctx.retreat_lift_m
        retreat_pose = matrix_to_pose_wxyz(retreat)
        if not ctx.robot_backend.move_to_pose(arm, retreat_pose):
            audit["reason"] = "retreat_failed"
            return failed
        settle = getattr(ctx.robot_backend, "settle_to_pose", None)
        if callable(settle):
            audit["retreat"] = settle(arm, retreat_pose, ctx.pos_tol_m, ctx.rot_tol_deg)
            if not audit["retreat"].get("reached", False):
                audit["reason"] = "retreat_not_reached"
                return failed
        # An empty close can push the bread; never replay the stale approach.
        refresh_bread()
        rel = approach.relations["approach"]
        reference = ctx.observe_entity(rel.reference, "bread_grasp_recovery")
        offset = np.asarray(reference)[:3, :3] @ np.asarray(rel.T_reference_controlled)[:3, 3]
        centered_shift = np.array([-offset[0], -offset[1], 0.0])
        ctx.approach_contact_shift_by_arm = {**old_shifts, arm: centered_shift}
        audit["centering_shift_m"] = centered_shift.tolist()
        outcome = execute_move(approach, ctx)
        audit["approach"] = {"success": outcome.success, "reason": outcome.reason, "details": outcome.details}
        if not outcome.success:
            audit["reason"] = "fresh_approach_failed"
            return failed
        result = dict(regrasp(stage, ctx))
        result["initial_dual_attempt"] = initial_result
        result["recovery"] = audit
        audit["reason"] = "confirmed" if result.get("physical_grasp_confirmed") else "regrasp_not_confirmed"
        return result
    except Exception as exc:
        audit["reason"] = f"{type(exc).__name__}:{exc}"
        return failed
    finally:
        ctx.approach_contact_shift_by_arm = old_shifts


def run_place_bread_skillet_plan_a(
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
    model_demo_bank: Path | None = None,
    scene_models: tuple[int, int] | None = None,
    repeat_scene_seed: bool = False,
) -> dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    worldla_model_dir = Path(worldla_model_dir).resolve()
    worldla_asset_checkpoint = Path(worldla_asset_checkpoint).resolve()
    from .bread_demo_bank import (BreadSkilletDemoBank, component_near,
                                 evaluation_scene_models, scene_components)
    demo_bank = BreadSkilletDemoBank(model_demo_bank) if model_demo_bank else None
    old_cwd = os.getcwd()
    os.chdir(ROBOTWIN_ROOT)
    mod = _load_pillbottle_script()
    from envs.place_bread_skillet import place_bread_skillet  # noqa: PLC0415
    from envs.utils.create_actor import UnStableError  # noqa: PLC0415

    cfg = _make_cfg(mod, task_config_name, DEFAULT_BREAD_SKILLET_INSTRUCTION, output_dir, max(450, pickup_steps + 240))
    policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)
    worker = UnifiedPerceptionWorker(ULA_ROOT, output_dir / "perception_worker")
    plan_a_cfg = get_task_perception_config("place_bread_skillet")
    rows: list[dict[str, Any]] = []
    try:
        ep_idx, seed_cursor, unstable_retries = 0, seed, 0
        while ep_idx < episodes:
            ep_seed = seed if repeat_scene_seed else seed_cursor
            seed_cursor += 1
            t0 = time.perf_counter()
            task = place_bread_skillet()
            try:
                try:
                    with evaluation_scene_models(scene_models):
                        task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                except UnStableError:
                    unstable_retries += 1
                    if unstable_retries > 20:
                        raise
                    continue
                ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
                ep_dir.mkdir(parents=True, exist_ok=True)
                task.step_lim = max(450, pickup_steps + 240)
                if not task.get_instruction():
                    task.set_instruction(DEFAULT_BREAD_SKILLET_INSTRUCTION)

                perception_cache: dict[str, np.ndarray] = {}
                perc_summary: dict[str, Any] = {}
                runtime_state: dict[str, Any] = {"skillet_arm": "left", "bread_arm": "right"}
                cloud_cache: dict[str, np.ndarray] = {}
                robot_backend = RoboTwinRobotBackend(task)

                def _ensure_initial_perception():
                    if perception_cache:
                        return
                    rgb, depth, intr, ext = _extract_head_rgbd(task)
                    perc = UnifiedPlanAPerception(worker, ep_dir / "perception")
                    scene = perc.estimate_scene(
                        rgb, depth, intr, ext, plan_a_cfg,
                        ee_positions_world=_ee_positions_world(task),
                    )
                    sk_res = scene.targets["skillet"]
                    br_res = scene.targets["bread"]
                    T_skillet = np.asarray(sk_res.pose, dtype=float).copy()
                    T_bread = np.asarray(br_res.pose, dtype=float).copy()

                    # Match the world-aligned bread frame used to compile v2
                    # rules.  Template registration yaw has a different origin.
                    T_bread[:3, :3] = np.eye(3, dtype=float)
                    cloud_cache["bread"] = np.asarray(br_res.points, dtype=float)

                    # Estimate canonical skillet frame (bowl -> handle) using the exact same
                    # RANSAC bowl-rim + depth-connected handle estimator used in demo track extraction.
                    sk_pts = np.asarray(sk_res.points, dtype=float)
                    circle_info: dict[str, Any] = {}
                    handle_info: dict[str, Any] = {}
                    T_skillet_bowl = T_skillet.copy()
                    try:
                        from adapters.unified_plan_a.skillet_geometry import extract_skillet_frame_from_depth  # noqa: PLC0415

                        _T_handle, _T_bowl, _sk_info = extract_skillet_frame_from_depth(
                            depth, intr, ext, float(scene.table_z), bowl_pts=sk_pts,
                        )
                        if _T_bowl is not None:
                            T_skillet_bowl = _T_bowl.copy()
                            circle_info = {
                                "radius_m": _sk_info.get("radius_m"),
                                "residual_m": _sk_info.get("residual_m"),
                                "source": "ransac_circle_fit",
                            }
                        if _T_handle is not None:
                            T_skillet = _T_handle.copy()
                            handle_info = _sk_info
                        else:
                            if _T_bowl is not None:
                                T_skillet = _T_bowl.copy()
                            handle_info = _sk_info
                    except Exception as _exc:
                        handle_info = {"error": str(_exc)}

                    perception_cache["skillet"] = T_skillet
                    perception_cache["skillet_bowl_init"] = T_skillet_bowl
                    perception_cache["bread"] = T_bread
                    runtime_state["table_z"] = float(scene.table_z)
                    runtime_state["skillet_radius_m"] = float(circle_info.get("radius_m") or 0.072)
                    perc_summary.update(_summarize_plan_a(scene))
                    perc_summary["skillet_circle"] = circle_info
                    perc_summary["skillet_handle"] = handle_info
                    perc_summary["skillet_center_used"] = [round(float(v), 4) for v in T_skillet[:3, 3]]
                    if demo_bank is not None:
                        components = scene_components(depth, intr, ext, float(scene.table_z))
                        cloud_cache["bread"] = component_near(components, br_res.points)
                        cloud_cache["skillet"] = component_near(components, sk_res.points)
                        np.savez_compressed(ep_dir / "model_selection_inputs.npz",
                                            bread=cloud_cache["bread"], skillet=cloud_cache["skillet"],
                                            skillet_pose=T_skillet, bowl_pose=T_skillet_bowl)

                def perception_fn(entity_name: str, reason: str) -> np.ndarray | None:
                    if entity_name == "workspace_origin":
                        return np.eye(4, dtype=float)
                    _ensure_initial_perception()
                    if entity_name == "skillet" and (
                        "place" in reason
                        or "support" in reason
                        or "goal" in reason
                    ):
                        ctx_ref = runtime_state.get("ctx")
                        sk_arm = runtime_state["skillet_arm"]
                        bowl_att = perception_cache.get("skillet_bowl_attachment")
                        if ctx_ref is not None and ctx_ref.attachments.get(sk_arm) is not None:
                            T_ee_now = pose_wxyz_to_matrix(robot_backend.get_arm_pose(sk_arm))
                            T_sk_att = np.asarray(ctx_ref.attachments[sk_arm], dtype=float)
                            T_sk_now = T_ee_now @ T_sk_att
                            if bowl_att is None and "skillet_bowl_init" in perception_cache:
                                bowl_att = T_sk_att @ np.linalg.solve(
                                    perception_cache["skillet"], perception_cache["skillet_bowl_init"]
                                )
                            T_bowl_pred = (
                                T_ee_now @ np.asarray(bowl_att, dtype=float)
                                if bowl_att is not None
                                else T_sk_now.copy()
                            )
                            perc_summary["skillet_bowl_pred"] = [round(float(v), 4) for v in T_bowl_pred[:3, 3]]

                            # Live closed-loop visual relocalization & lifted verification from head depth.
                            try:
                                from adapters.unified_plan_a.skillet_geometry import (  # noqa: PLC0415
                                    detect_lifted_skillet_bowl_from_depth,
                                )
                                _, depth_live, intr_live, ext_live = _extract_head_rgbd(task)
                                bowl_live_xyz, live_info = detect_lifted_skillet_bowl_from_depth(
                                    depth_live,
                                    intr_live,
                                    ext_live,
                                    float(runtime_state.get("table_z", 0.74)),
                                    T_bowl_pred[:3, 3],
                                    pred_handle_xyz=T_sk_now[:3, 3],
                                    exclude_ee_positions=_ee_positions_world(task),
                                    expected_radius_m=float(runtime_state.get("skillet_radius_m", 0.072)),
                                    init_bowl_z=float(perception_cache["skillet_bowl_init"][2, 3]),
                                )
                            except Exception as _exc:
                                bowl_live_xyz = None
                                live_info = {"lifted_verified": True, "error": str(_exc)}

                            perc_summary["skillet_live_check"] = live_info
                            if not live_info.get("lifted_verified", False):
                                perc_summary["skillet_live_source"] = "lifted_verification_failed"
                                raise RuntimeError(
                                    f"skillet_not_lifted:{live_info.get('reason', 'unknown')}"
                                )
                            if bowl_live_xyz is not None:
                                delta_xyz = np.asarray(bowl_live_xyz, dtype=float) - T_bowl_pred[:3, 3]
                                T_sk_now = T_sk_now.copy()
                                T_sk_now[:3, 3] = T_sk_now[:3, 3] + delta_xyz
                                perc_summary["skillet_live_source"] = "live_depth_circle_fit"
                                perc_summary["skillet_bowl_live"] = [round(float(v), 4) for v in bowl_live_xyz]
                                perc_summary["skillet_live_delta_m"] = [round(float(v), 4) for v in delta_xyz]
                            else:
                                perc_summary["skillet_live_source"] = "ee_handle_attachment_fallback"
                                perc_summary["skillet_bowl_live"] = [round(float(v), 4) for v in T_bowl_pred[:3, 3]]
                        else:
                            T_sk_now = perception_cache["skillet"].copy()
                            perc_summary["skillet_live_source"] = "initial_fallback"
                        perc_summary["skillet_handle_live"] = [round(float(v), 4) for v in T_sk_now[:3, 3]]
                        return T_sk_now
                    return perception_cache.get(entity_name)

                def vla_fn(stage: CompiledStage, ctx: RuntimeContext) -> dict[str, Any]:
                    if stage.primitive != "grasp":
                        return {"success": False, "reason": f"unsupported_vla_primitive:{stage.primitive}"}
                    arm = stage.arm or "left"
                    policy.load()
                    start_pose = list(ctx.robot_backend.get_arm_pose(arm))
                    res: dict[str, Any] = {}
                    for grasp_try in range(2):
                        with _hold_other_arm(task, arm), mod.policy_without_truth(policy):
                            res = _rollout_worldla_grasp(
                                task, policy, arm, max_steps=pickup_steps,
                                maximum_blocked_opening=0.85,
                                abort_on_empty_close_steps=16,
                            )
                        res["grasp_attempt"] = grasp_try + 1
                        if res.get("physical_grasp_confirmed"):
                            break
                        if grasp_try == 0:
                            ctx.robot_backend.set_gripper(arm, 1.0)
                            if ctx.robot_backend.move_to_pose(arm, start_pose):
                                ctx.robot_backend.settle_to_pose(arm, start_pose, 0.015, 10.0, max_steps=40)
                            if hasattr(policy, "reset"):
                                policy.reset()
                            task.step_lim = int(task.take_action_cnt) + max(450, pickup_steps + 240)
                    att_mat, att_info = None, {}
                    obj_name = stage.object_name or ("skillet" if arm == runtime_state["skillet_arm"] else "bread")
                    if obj_name in perception_cache and res.get("commands"):
                        try:
                            att_mat, att_info = _closure_attachment_for_arm(
                                perception_cache[obj_name], res["commands"], arm
                            )
                        except Exception as exc:
                            att_info = {"closure_attachment_error": str(exc)}
                    res["attachment_info"] = att_info
                    if att_mat is not None:
                        res["attachment"] = np.asarray(att_mat, dtype=float).tolist()
                        res["attachment_source"] = "closure_attachment"
                    res["success"] = bool(res.get("physical_grasp_confirmed"))
                    if not res["success"]:
                        res["reason"] = (
                            f"{obj_name}_grasp_not_confirmed:cmd={res.get('final_gripper_cmd', 0.0):.3f};"
                            f"open={res.get('final_measured_opening', 0.0):.3f}"
                        )
                    return res

                def dual_vla_fn(left: CompiledStage, right: CompiledStage, ctx: RuntimeContext) -> dict[str, Any]:
                    stages = {"left": left, "right": right}
                    visual_poses = {
                        arm: ctx.observe_entity(
                            stage.object_name or ("skillet" if arm == runtime_state["skillet_arm"] else "bread"),
                            "dual_grasp_attachment",
                            allow_cached=True,
                        )
                        for arm, stage in stages.items()
                    }
                    policy.load()
                    with mod.policy_without_truth(policy):
                        results = _rollout_worldla_grasp(
                            task,
                            policy,
                            "both",
                            max_steps=pickup_steps,
                            maximum_blocked_opening=0.85,
                            abort_on_empty_close_steps=16,
                            dual_independent=True,
                            initial_object_poses=visual_poses,
                        )
                    bread_arm = runtime_state["bread_arm"]
                    skillet_arm = runtime_state["skillet_arm"]
                    if (not results[bread_arm].get("physical_grasp_confirmed")
                            and results[skillet_arm].get("physical_grasp_confirmed")):
                        def refresh_bread():
                            rgb, depth, intr, ext = _extract_head_rgbd(task)
                            bread_config = _dc_replace(plan_a_cfg, targets=tuple(
                                target for target in plan_a_cfg.targets if target.key == "bread"
                            ))
                            fresh = UnifiedPlanAPerception(worker, ep_dir / "bread_recovery").estimate_scene(
                                rgb, depth, intr, ext, bread_config,
                                ee_positions_world=_ee_positions_world(task),
                            )
                            observed = fresh.targets["bread"]
                            T_bread = np.asarray(observed.pose, dtype=float).copy()
                            T_bread[:3, :3] = (perception_cache["bread"][:3, :3]
                                               if demo_bank is not None else np.eye(3))
                            perception_cache["bread"] = T_bread
                            cloud_cache["bread"] = np.asarray(observed.points, dtype=float)
                            perc_summary["bread_recovery"] = _summarize_plan_a(fresh)

                        approach = next(item for item in active_plan.stages
                                        if item.object_name == "bread" and item.role == "approach"
                                        and item.primitive == "move")
                        results[bread_arm] = _retry_bread_grasp(
                            stages[bread_arm], approach, ctx, refresh_bread, vla_fn,
                            results[bread_arm],
                        )
                    for arm, result in results.items():
                        confirmed = bool(result.get("physical_grasp_confirmed"))
                        result["success"] = confirmed
                        obj_name = stages[arm].object_name or (
                            "skillet" if arm == runtime_state["skillet_arm"] else "bread"
                        )
                        if confirmed and result.get("closure_attachment") is not None:
                            result["attachment"] = result["closure_attachment"]
                            result["attachment_source"] = "closure_attachment"
                            result["attachment_info"] = {
                                "closure_ee_pose": result["closure_sample"][f"{arm}_ee_pose"],
                            }
                            if arm == runtime_state["skillet_arm"] and "skillet_bowl_init" in perception_cache:
                                _T_ee_cl = pose_wxyz_to_matrix(result["closure_sample"][f"{arm}_ee_pose"])
                                perception_cache["skillet_bowl_attachment"] = np.linalg.solve(
                                    _T_ee_cl, perception_cache["skillet_bowl_init"]
                                )
                        elif not confirmed:
                            result["reason"] = (
                                f"{obj_name}_grasp_not_confirmed:{result.get('stop_reason')};"
                                f"cmd={result.get('final_gripper_cmd', 0.0):.3f};"
                                f"open={result.get('final_measured_opening', 0.0):.3f}"
                            )
                    return results

                _ensure_initial_perception()
                skillet_x = float(perception_cache["skillet"][0, 3])
                if skillet_x > 0.0:
                    active_plan = right_plan if right_plan is not None else plan
                    runtime_state["skillet_arm"] = "right"
                    runtime_state["bread_arm"] = "left"
                else:
                    active_plan = plan
                    runtime_state["skillet_arm"] = "left"
                    runtime_state["bread_arm"] = "right"

                if demo_bank is not None:
                    try:
                        active_plan, bread_pose, selection = demo_bank.select(
                            cloud_cache["bread"], cloud_cache["skillet"],
                            runtime_state["skillet_arm"], perception_cache["skillet"],
                            perception_cache["skillet_bowl_init"],
                        )
                    except RuntimeError as exc:
                        row = dict(episode=ep_idx, seed=int(ep_seed),
                                   skillet_arm=runtime_state["skillet_arm"], bread_arm=runtime_state["bread_arm"],
                                   controller_complete=False, task_success=bool(task.check_success()),
                                   failure_stage="model_demo_selection", failure_reason=str(exc),
                                   elapsed_s=round(time.perf_counter() - t0, 3), plan_a=perc_summary,
                                   final_evaluation=dict(bread_model=int(task.bread_id), skillet_model=int(task.skillet_id)))
                        rows.append(row)
                        (ep_dir / "result.json").write_text(json.dumps({"summary": row, "compiled_run": {
                            "controller_complete": False, "stages": [], "failure_reason": str(exc),
                        }}, indent=2))
                        print(f"[model-demo-selection] seed={ep_seed} failed: {exc}", flush=True)
                        ep_idx += 1
                        continue
                    perception_cache["bread"] = bread_pose
                    perc_summary["demo_selection"] = selection
                    (ep_dir / "selected_plan.json").write_text(json.dumps(active_plan.to_dict(), indent=2))
                else:
                    active_plan = _bread_skillet_approach_plan(active_plan)

                def object_goal_fn(stage, context, nominal_goal):
                    arm = stage.arm
                    attachment = context.attachments.get(arm)
                    if attachment is None:
                        return nominal_goal
                    held_pose = context.current_ee_matrix(arm) @ attachment
                    if (stage.object_name == "skillet" and stage.role == "held_transport"
                            and os.environ.get("ULA_BREAD_SKILLET_PRESERVE_GRASP", "0") == "1"):
                        handle_to_bowl = np.linalg.solve(
                            perception_cache["skillet"], perception_cache["skillet_bowl_init"],
                        )
                        goal = _preserve_orientation_about_anchor(
                            nominal_goal, held_pose[:3, :3], handle_to_bowl[:3, 3],
                        )
                        perc_summary.setdefault("skillet_transport_goals", []).append({
                            "stage": stage.stage_id,
                            "bowl_goal": (nominal_goal @ handle_to_bowl)[:3, 3].tolist(),
                            "orientation": "preserve_grasp",
                        })
                        return goal
                    if stage.object_name == "bread" and stage.primitive == "place":
                        # Initial-RGBD closure estimates miss any bread motion
                        # during grasp establishment. Reobserve its center
                        # before transporting it, retaining the inferred rotation.
                        try:
                            rgb, depth, intr, ext = _extract_head_rgbd(task)
                            center = held_pose[:3, 3]
                            bread_spec = next(t for t in plan_a_cfg.targets if t.key == "bread")
                            bounds = bread_spec.workspace_bounds
                            bread_spec = _dc_replace(bread_spec, workspace_bounds=(
                                max(bounds[0], center[0] - .09), min(bounds[1], center[0] + .09),
                                max(bounds[2], center[1] - .09), min(bounds[3], center[1] + .09),
                                bounds[4], bounds[5],
                            ))
                            fresh = UnifiedPlanAPerception(worker, ep_dir / "bread_in_hand").estimate_scene(
                                rgb, depth, intr, ext,
                                _dc_replace(plan_a_cfg, targets=(bread_spec,)),
                                # A held object is necessarily near its own
                                # gripper. Keep the peer exclusion, semantic
                                # and template checks, ROI and shift bound.
                                ee_positions_world=[np.asarray(robot_backend.get_arm_pose(
                                    "right" if arm == "left" else "left",
                                )[:3], dtype=float)],
                            )
                            perc_summary["bread_in_hand"] = _correct_held_translation(
                                context, arm, fresh.targets["bread"].pose[:3, 3],
                            )
                            held_pose = context.current_ee_matrix(arm) @ context.attachments[arm]
                        except Exception as exc:
                            perc_summary["bread_in_hand"] = {
                                "accepted": False, "reason": f"{type(exc).__name__}:{exc}",
                            }
                        bowl = perc_summary.get("skillet_bowl_live")
                        if bowl is None:
                            raise RuntimeError("No visually verified bowl destination")
                        goal = np.asarray(nominal_goal, dtype=float).copy()
                        goal[:3, :3] = held_pose[:3, :3]
                        goal[:3, 3] = np.asarray(bowl, dtype=float)
                        points = cloud_cache["bread"]
                        half_height = .5 * float(np.quantile(points[:, 2], .98) - np.quantile(points[:, 2], .02))
                        goal[2, 3] += half_height + context.place_release_clearance_m
                        perc_summary["bread_placement_goal"] = {
                            "object_xyz": goal[:3, 3].tolist(),
                            "source": "observed_bowl_center_and_bread_height",
                            "orientation": "preserve_grasp",
                        }
                        return goal
                    return nominal_goal

                visual_place_trial = os.environ.get("ULA_BREAD_SKILLET_VISUAL_PLACE", "0") == "1"
                ctx = RuntimeContext(
                    enable_approach_yaw_symmetry=False,
                    robot_backend=robot_backend,
                    calibration=calibration,
                    perception_fn=perception_fn,
                    object_cloud_fn=cloud_cache.get,
                    vla_fn=vla_fn,
                    dual_vla_fn=dual_vla_fn,
                    object_goal_fn=object_goal_fn if visual_place_trial else None,
                    preplace_lift_m=0.025 if visual_place_trial else 0.06,
                    pos_tol_m=0.008,
                    rot_tol_deg=6.0,
                    uses_object_truth=False,
                )
                runtime_state["ctx"] = ctx

                def record_stage(stage, outcome):
                    # Sensor-only snapshots make grasp loss and moving supports
                    # inspectable without feeding simulator object poses back
                    # into the controller.
                    from PIL import Image  # noqa: PLC0415
                    rgb, depth, intr, ext = _extract_head_rgbd(task)
                    snapshots = ep_dir / "stages"
                    snapshots.mkdir(exist_ok=True)
                    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(snapshots / f"{stage.stage_id}.png")
                    if stage.primitive == "move" and stage.role == "held_transport":
                        np.savez_compressed(snapshots / f"{stage.stage_id}.npz",
                                            rgb=rgb, depth=depth, intrinsic=intr, world_to_camera=ext)
                    (snapshots / f"{stage.stage_id}.json").write_text(json.dumps({
                        "stage": stage.stage_id, "success": bool(outcome.success),
                        "robot_ee": {arm: robot_backend.get_arm_pose(arm) for arm in ("left", "right")},
                        "visual_objects": {k: np.asarray(v).tolist() for k, v in perception_cache.items()},
                    }, indent=2))

                runner = CompiledRuleRunner(active_plan, ctx, on_stage_end=record_stage)
                with ObjectTruthTerminationGuard(task), mod.policy_without_truth(policy):
                    compiled_res = runner.run()

                task.get_obs()
                eval_success = bool(task.check_success())
                controller_complete = bool(compiled_res.get("controller_complete"))
                try:
                    _bread_p = np.asarray(task.bread.get_pose().p, dtype=float)
                    _sk_fp = np.asarray(task.skillet.get_functional_point(0), dtype=float)
                    final_eval = {
                        "bread_xyz": [round(float(v), 4) for v in _bread_p],
                        "skillet_fp_xyz": [round(float(v), 4) for v in _sk_fp],
                        "xy_error_m": round(float(np.linalg.norm(_bread_p[:2] - _sk_fp[:2])), 4),
                        "x_error_m": round(float(abs(_bread_p[0] - _sk_fp[0])), 4),
                        "y_error_m": round(float(abs(_bread_p[1] - _sk_fp[1])), 4),
                        "minimum_success_z_m": 0.76 + float(getattr(task, "table_z_bias", 0.0)),
                        "table_z_bias": round(float(getattr(task, "table_z_bias", 0.0)), 4),
                        "bread_model": int(task.bread_id),
                        "skillet_model": int(task.skillet_id),
                    }
                except Exception as _exc:
                    final_eval = {"eval_error": str(_exc)}
                row = {
                    "episode": ep_idx,
                    "seed": int(ep_seed),
                    "skillet_arm": runtime_state["skillet_arm"],
                    "bread_arm": runtime_state["bread_arm"],
                    "execution_config": {
                        "visual_place_trial": visual_place_trial,
                        "preserve_skillet_grasp": os.environ.get("ULA_BREAD_SKILLET_PRESERVE_GRASP", "0") == "1",
                        "bread_frame": "world_aligned_short_axis_wrist",
                        "preplace_lift_m": ctx.preplace_lift_m,
                        "pos_tol_m": ctx.pos_tol_m,
                        "rot_tol_deg": ctx.rot_tol_deg,
                        "model_demo_bank": str(demo_bank.path) if demo_bank else None,
                        "controlled_scene_models": scene_models,
                        "repeat_scene_seed": repeat_scene_seed,
                    },
                    "controller_complete": controller_complete,
                    "task_success": eval_success,
                    "failure_stage": compiled_res.get("failure_stage"),
                    "failure_reason": compiled_res.get("failure_reason"),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "plan_a": perc_summary,
                    "final_evaluation": final_eval,
                }
                rows.append(row)
                (ep_dir / "result.json").write_text(
                    json.dumps({"summary": row, "compiled_run": compiled_res}, indent=2, default=str)
                )
                print(
                    f"[plan_a:place_bread_skillet] ep={ep_idx} seed={ep_seed} "
                    f"ctrl={controller_complete} ok={eval_success} t={row['elapsed_s']}s "
                    f"fail={row['failure_stage']} reason={row['failure_reason']}",
                    flush=True,
                )
                ep_idx += 1
            finally:
                try:
                    task.close_env(clear_cache=True)
                except Exception:
                    pass
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        worker.close()
        os.chdir(old_cwd)

    summary = {
        "task": "place_bread_skillet",
        "pipeline": "unified_plan_a",
        "task_config": task_config_name,
        "episodes": len(rows),
        "controller_complete": sum(1 for r in rows if r["controller_complete"]),
        "task_success": sum(1 for r in rows if r["task_success"]),
        "success_rate": (sum(1 for r in rows if r["task_success"]) / len(rows)) if rows else 0.0,
        "rows": rows,
    }
    if demo_bank is not None:
        summary["demo_selection_accuracy"] = {
            role: dict(correct=sum(
                r.get("plan_a", {}).get("demo_selection", {}).get(role, {}).get("model_label")
                == r.get("final_evaluation", {}).get(f"{role}_model")
                for r in rows if "demo_selection" in r.get("plan_a", {})),
                selected=sum("demo_selection" in r.get("plan_a", {}) for r in rows))
            for role in ("bread", "skillet")
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


PILOT_RUNNERS = {
    "blocks_ranking_rgb": run_blocks_ranking_rgb_plan_a,
    "click_bell": run_click_bell_plan_a,
    "place_container_plate": run_place_container_plate_plan_a,
    "place_object_scale": run_place_object_scale_plan_a,
    "place_bread_skillet": run_place_bread_skillet_plan_a,
}


def run_plan_a_pilot_episodes(
    task_name: str,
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
    model_demo_bank: Path | None = None,
    scene_models: tuple[int, int] | None = None,
    repeat_scene_seed: bool = False,
) -> dict[str, Any]:
    if task_name not in PILOT_RUNNERS:
        supported = ", ".join(sorted(PILOT_RUNNERS))
        raise KeyError(f"Task '{task_name}' has no Plan A pilot runner (supported: {supported})")
    model_options = {}
    if model_demo_bank is not None or scene_models is not None or repeat_scene_seed:
        if task_name != "place_bread_skillet":
            raise ValueError("Model demonstration options are currently supported for place_bread_skillet")
        model_options = dict(model_demo_bank=model_demo_bank, scene_models=scene_models,
                             repeat_scene_seed=repeat_scene_seed)
    return PILOT_RUNNERS[task_name](
        plan,
        calibration,
        output_dir=output_dir,
        task_config_name=task_config_name,
        episodes=episodes,
        seed=seed,
        pickup_steps=pickup_steps,
        worldla_model_dir=worldla_model_dir,
        worldla_asset_checkpoint=worldla_asset_checkpoint,
        right_plan=right_plan,
        **model_options,
    )
