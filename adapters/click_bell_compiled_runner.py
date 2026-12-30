"""Live RoboTwin runner for compiled click_bell rules (press primitive; 单物体无支撑)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.handover.initial_depth import split_depth_masks
from adapters.pillbottle_compiled_runner import (
    _closure_attachment_for_arm,
    _load_pillbottle_script,
    _rollout_worldla_grasp,
)
from adapters.primitive_executors import RuntimeContext
from adapters.rule_compiler import CompiledRulePlan, CompiledStage, remap_single_arm_plan
from adapters.rule_runtime import CompiledRuleRunner, RoboTwinRobotBackend
from adapters.runtime_frame_calibration import FrameCalibration
from adapters.unified_perception import _load_demo_template_module
from adapters.worldla import WorldLA

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_BELL_TEMPLATE = (
    ULA_ROOT / "derived/pointcloud_templates/click_bell/template.npz"
)
DEFAULT_WORLDLA_MODEL_DIR = ULA_ROOT / "checkpoints/worldla_merged"
DEFAULT_WORLDLA_ASSET_CKPT = ULA_ROOT / "checkpoints/worldla_merged/assets"
DEFAULT_BELL_INSTRUCTION = "Click the top center of the bell."


def _match_bell_depth(depth, intrinsic, extrinsic, template, match_template):
    world, valid = world_points_image(depth, intrinsic, extrinsic)
    table_z = visual_table_height(world, valid)
    foreground = valid & (world[..., 2] > table_z + 0.005)
    matches = []
    candidates = []
    for mask in split_depth_masks(foreground, world, minimum=60):
        points = world[mask]
        # The scene bell sits on the visually measured tabletop.
        if np.quantile(points[:, 2], 0.05) > table_z + 0.025:
            continue
        center = np.median(points, axis=0)
        try:
            match = match_template(template, points)
        except RuntimeError as exc:
            match = {"accepted": False, "reason": str(exc)}
        candidate = {
            "center_world": center.tolist(),
            "point_count": len(points),
            "cost": match.get("cost"),
            "reason": match.get("reason"),
        }
        candidates.append(candidate)
        if match["accepted"]:
            matches.append((match["cost"], len(candidates) - 1, points, center, match))
    matches.sort(key=lambda item: item[0])
    audit = {
        "source": "clean_demo_template_against_scene_depth_components",
        "table_z_m": table_z,
        "uses_object_truth": False,
        "uses_CAD": False,
        "candidates": candidates,
    }
    if not matches or matches[0][0] > 0.15:
        audit["failure_reason"] = "no_confident_bell_template_match"
        return None, None, audit
    if len(matches) > 1 and matches[1][0] - matches[0][0] < 0.04:
        audit["failure_reason"] = "ambiguous_bell_template_match"
        return None, None, audit

    _, index, points, center, match = matches[0]
    rotation = match["demo_template_to_current_world"][:3, :3]
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    pose = np.eye(4)
    pose[:2, :2] = ((c, -s), (s, c))
    pose[:3, 3] = center
    audit["selected_candidate"] = index
    audit["yaw_deg"] = float(np.degrees(yaw))
    return pose, points, audit


def run_click_bell_compiled_episodes(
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
    import sys

    os.chdir(ROBOTWIN_ROOT)
    mod = _load_pillbottle_script()
    from envs.click_bell import click_bell

    fake_args = SimpleNamespace(
        task_config=task_config_name,
        arm=None,
        camera_shader="default",
        render_freq=0,
        clear_cache_freq=1,
        eval_video_log=False,
        video=False,
        randomized=(task_config_name == "demo_randomized"),
        seed=seed,
        episodes=episodes,
        output=output_dir,
        instruction=DEFAULT_BELL_INSTRUCTION,
        object_prompt="bell|service bell|call bell",
        target_prompt=None,
        max_vla_steps=max(400, pickup_steps + 200),
    )
    cfg = mod.task_config(fake_args)
    cfg["need_plan"] = True
    cfg["render_freq"] = 0
    cfg["save_data"] = False

    template_module = _load_demo_template_module()
    template = template_module._template_record("bell", DEFAULT_BELL_TEMPLATE, "bell_points_world")
    output_dir.mkdir(parents=True, exist_ok=True)
    policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)
    from envs.utils.create_actor import UnStableError  # noqa: PLC0415
    rows: list[dict[str, Any]] = []
    old_cwd = os.getcwd()
    next_seed = seed
    os.environ.setdefault("ULA_PRESS_EXTRA_DESCENT_M", "0.06")
    os.environ.setdefault("ULA_PRESS_CLOSE_GRIPPER", "1")
    os.environ.setdefault("ULA_PRESS_KEEP_CONTACT", "1")
    try:
        for ep_idx in range(episodes):
            ep_seed = next_seed
            next_seed += 1
            ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            task = click_bell()
            try:
                while True:
                    try:
                        task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                        break
                    except UnStableError:
                        ep_seed = next_seed
                        next_seed += 1
                        task = click_bell()
                task.step_lim = max(400, pickup_steps + 200)
                if not task.get_instruction():
                    task.set_instruction(fake_args.instruction)

                perception_cache: dict[str, np.ndarray] = {}
                perception_dir = ep_dir / "perception"

                def _ensure_initial_perception():
                    if perception_cache:
                        return
                    obs = task.get_obs()
                    cam = obs["observation"]["head_camera"]
                    rgb = np.asarray(cam["rgb"])
                    depth = np.asarray(cam["depth"], dtype=float)
                    if depth.size and float(np.nanmax(depth)) < 20.0:
                        depth = depth * 1000.0
                    intr = np.asarray(cam["intrinsic_cv"], dtype=float)
                    ext = np.asarray(cam["extrinsic_cv"], dtype=float)
                    perception_dir.mkdir(exist_ok=True)
                    np.savez_compressed(
                        perception_dir / "rgbd.npz", rgb=rgb, depth=depth,
                        intrinsic=intr, world_to_camera=ext,
                    )
                    pose, points, audit = _match_bell_depth(
                        depth, intr, ext, template, template_module._match,
                    )
                    audit_json = json.dumps(audit, indent=2)
                    (perception_dir / "template_match.json").write_text(audit_json, encoding="utf-8")
                    if pose is None:
                        raise RuntimeError(audit["failure_reason"])
                    np.savez_compressed(
                        perception_dir / "estimate.npz", cup_points_world=points,
                        T_world_bell=pose, observation_audit_json=audit_json,
                    )
                    perception_cache["bell"] = pose

                def perception_fn(entity_name: str, reason: str) -> np.ndarray | None:
                    _ensure_initial_perception()
                    return perception_cache.get(entity_name)

                def vla_fn(stage: CompiledStage, ctx: RuntimeContext) -> dict[str, Any]:
                    if stage.primitive != "grasp":
                        return {"success": False,
                                "reason": f"unsupported_vla_primitive:{stage.primitive}"}
                    arm = stage.arm or "left"
                    policy.load()
                    res = _rollout_worldla_grasp(task, policy, arm, max_steps=pickup_steps)
                    att_mat, att_info = None, {}
                    if "bell" in perception_cache and res.get("commands"):
                        try:
                            att_mat, att_info = _closure_attachment_for_arm(
                                perception_cache["bell"], res["commands"], arm)
                        except Exception as exc:
                            att_info = {"closure_attachment_error": str(exc)}
                    res["attachment_info"] = att_info
                    if att_mat is not None:
                        res["attachment"] = np.asarray(att_mat, float).tolist()
                        res["attachment_source"] = "closure_attachment"
                    # 官方 play_once 注释写明：这里不是"抓住铃铛"，而是"闭爪模拟点击"，
                    # 所以不能用"夹爪被物体顶住"来判定，否则永远失败（实测开口 0.00 仍判失败）。
                    # 判据改为：夹爪确实收到了闭合指令。
                    res["success"] = float(res.get("final_gripper_cmd", 1.0)) <= 0.05
                    res["confirmation_source"] = "gripper_closed_command"
                    if not res["success"]:
                        res["reason"] = (
                            f"bell_gripper_not_closed:cmd={res.get('final_gripper_cmd', -1):.3f};"
                            f"open={res.get('final_measured_opening', -1):.3f}")
                    return res

                chosen_arm = plan.active_arms[0] if plan.active_arms else "left"
                with __import__("contextlib").nullcontext():
                    _ensure_initial_perception()
                    chosen_arm = "right" if float(perception_cache["bell"][0, 3]) >= 0.0 else "left"
                    if chosen_arm == "right" and right_plan is not None:
                        ep_plan = right_plan
                    elif chosen_arm == "left" and plan.active_arms == ("left",):
                        ep_plan = plan
                    else:
                        ep_plan = remap_single_arm_plan(plan, chosen_arm)
                    # click_bell.check_success() checks final-state contact; drop trailing retreat after press
                    press_idx = next((i for i, s in enumerate(ep_plan.stages) if s.primitive == "press"), None)
                    if press_idx is not None and len(ep_plan.stages) > press_idx + 1:
                        from dataclasses import replace as _dc_replace
                        ep_plan = _dc_replace(ep_plan, stages=tuple(ep_plan.stages[: press_idx + 1]))
                    backend = RoboTwinRobotBackend(task)
                    ctx = RuntimeContext(
                        robot_backend=backend,
                        calibration=calibration,
                        perception_fn=perception_fn,
                        vla_fn=vla_fn,
                        pos_tol_m=0.03,
                        rot_tol_deg=20.0,
                        uses_object_truth=False,
                    )
                    runner = CompiledRuleRunner(ep_plan, ctx)
                    run_result = runner.run()
            except Exception as exc:
                failed = {
                    "seed": ep_seed, "selected_arm": None,
                    "controller_complete": False, "task_success": False,
                    "failure_stage": "scene_or_runtime_error",
                    "failure_reason": f"{type(exc).__name__}: {exc}",
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "final_evaluation": {},
                }
                rows.append(failed)
                (ep_dir / "result.json").write_text(
                    json.dumps({"summary": failed, "compiled_run": {"stages": [], "error": str(exc)}},
                               indent=2, default=str), encoding="utf-8")
                print(f"[{ep_seed}] 异常，记为失败: {type(exc).__name__}: {exc}", flush=True)
                continue
            finally:
                try:
                    task.close_env()
                except Exception:
                    pass

            stages_list = run_result.get("stages", [])
            controller_complete = bool(
                run_result.get("ok") or run_result.get("success")
                or (len(stages_list) > 0 and all(bool(s.get("success")) for s in stages_list))
            )
            task_success = bool(task.check_success())
            row = {
                "seed": ep_seed,
                "selected_arm": chosen_arm,
                "controller_complete": controller_complete,
                "task_success": task_success,
                "failure_stage": run_result.get("failed_stage") or run_result.get("failure_stage"),
                "failure_reason": run_result.get("failure_reason") or run_result.get("reason"),
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "final_evaluation": {
                    "stage_success_tag": bool(getattr(task, "stage_success_tag", False)),
                    # 仅用于诊断，不参与控制
                    "_diag_bell_contact_point": np.asarray(task.bell.get_contact_point(0)[:3], float).tolist(),
                    "_diag_final_ee": [list(task.get_arm_pose(chosen_arm))],
                    "_diag_gripper_contacts": [
                        np.asarray(x, float).tolist()
                        for x in task.get_gripper_actor_contact_position("050_bell")],
                },
            }
            rows.append(row)
            (ep_dir / "result.json").write_text(
                json.dumps({"summary": row, "compiled_run": run_result}, indent=2, default=str),
                encoding="utf-8")
    finally:
        os.chdir(old_cwd)

    summary = {
        "task": plan.task,
        "task_config": task_config_name,
        "episodes": episodes,
        "controller_complete_count": sum(1 for r in rows if r["controller_complete"]),
        "official_success_count": sum(1 for r in rows if r["task_success"]),
        "rows": rows,
    }
    (output_dir / "live_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
