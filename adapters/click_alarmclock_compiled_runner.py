"""Live RoboTwin runner for compiled click_alarmclock rules (press primitive; 单物体无支撑)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from adapters.pillbottle_compiled_runner import (
    _closure_attachment_for_arm,
    _load_pillbottle_script,
    _rollout_worldla_grasp,
)
from adapters.primitive_executors import RuntimeContext
from adapters.rule_compiler import CompiledRulePlan, CompiledStage, remap_single_arm_plan
from adapters.rule_runtime import CompiledRuleRunner, RoboTwinRobotBackend
from adapters.runtime_frame_calibration import FrameCalibration
from adapters.unified_perception import (
    PERCEPTION_SPEC,
    UnifiedPerceptionWorker,
    UnifiedVisionPerception,
    estimate_template_z_yaw_rotation,
)
from adapters.worldla import WorldLA

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_ALARM_TEMPLATE = (
    ULA_ROOT / "derived/pointcloud_templates/click_alarmclock/template.npz"
)
DEFAULT_WORLDLA_MODEL_DIR = ULA_ROOT / "checkpoints/worldla_merged"
DEFAULT_WORLDLA_ASSET_CKPT = ULA_ROOT / "checkpoints/worldla_merged/assets"
DEFAULT_ALARM_INSTRUCTION = "Click the alarm clock."


def _detect_template_key(tpl_path: Path, *needles: str) -> str:
    with np.load(tpl_path, allow_pickle=False) as z:
        for needle in needles:
            for k in z.files:
                if needle in k and "points" in k:
                    return k
    raise KeyError(f"template {tpl_path} 里找不到 {needles}")


def run_click_alarmclock_compiled_episodes(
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
    from envs.click_alarmclock import click_alarmclock
    from envs.utils.create_actor import UnStableError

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
        instruction=DEFAULT_ALARM_INSTRUCTION,
        object_prompt="alarm clock|alarmclock|clock",
        target_prompt=None,
        max_vla_steps=max(400, pickup_steps + 200),
    )
    cfg = mod.task_config(fake_args)
    cfg["need_plan"] = True
    cfg["render_freq"] = 0
    cfg["save_data"] = False

    PERCEPTION_SPEC.update({
        "object_prompt": "alarm clock|alarmclock|clock",
        "support_prompt": None,
        "object_cad": None, "support_cad": None,
        "object_hints": None, "support_hints": None,
        "object_template": f"{DEFAULT_ALARM_TEMPLATE}#alarm_points_world",
        "support_template": None,
    })

    output_dir.mkdir(parents=True, exist_ok=True)
    worker = UnifiedPerceptionWorker(ULA_ROOT, output_dir / "vision_worker")
    policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)
    rows: list[dict[str, Any]] = []
    next_seed = seed
    old_cwd = os.getcwd()
    try:
        for ep_idx in range(episodes):
            t0 = time.perf_counter()
            ep_seed = next_seed
            while True:
                task = click_alarmclock()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:  # 按类名判定，跨模块类对象可能不一致
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(f"[click_alarmclock] ep={ep_idx} seed={ep_seed} UnStableError ({exc}), skipping seed", flush=True)
                    try:
                        task.close_env()
                    except Exception:
                        pass
                    ep_seed += 1
                    if ep_seed > seed + episodes + 120:
                        raise
            ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            try:
                task.step_lim = max(400, pickup_steps + 200)
                if not task.get_instruction():
                    task.set_instruction(fake_args.instruction)

                perception_cache: dict[str, np.ndarray] = {}
                perception = UnifiedVisionPerception(ULA_ROOT, ep_dir / "perception", worker=worker)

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
                    est = perception.estimate(rgb, depth, intr, ext)
                    pts = np.asarray(est.cup_points_world, dtype=float)
                    # 用顶部薄层中心作为物体参考点（任务语义：click the top center）
                    if len(pts) >= 10:
                        zmax = float(pts[:, 2].max())
                        topm = pts[:, 2] >= (zmax - 0.005)
                        alarm_xyz = (np.concatenate([pts[topm][:, :2].mean(axis=0), [zmax]])
                                     if topm.sum() >= 10 else np.median(pts, axis=0))
                    else:
                        alarm_xyz = np.median(pts, axis=0)
                    T_alarm = np.eye(4, dtype=float)
                    T_alarm[:3, 3] = alarm_xyz
                    if len(pts) >= 20:
                        yaw_tpl = ULA_ROOT / "results/demo_multiview_template_click_alarmclock_v1/merged_template.npz"
                        yaw_spec = (f"{yaw_tpl}#alarm_points_world" if yaw_tpl.is_file()
                                    else f"{DEFAULT_ALARM_TEMPLATE}#alarm_points_world")
                        Rz, _audit = estimate_template_z_yaw_rotation(pts, yaw_spec)
                        perception_cache["_yaw_audit"] = _audit
                        if Rz is not None:
                            T_alarm[:3, :3] = Rz
                    perception_cache["alarm"] = T_alarm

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
                    if "alarm" in perception_cache and res.get("commands"):
                        try:
                            att_mat, att_info = _closure_attachment_for_arm(
                                perception_cache["alarm"], res["commands"], arm)
                        except Exception as exc:
                            att_info = {"closure_attachment_error": str(exc)}
                    res["attachment_info"] = att_info
                    if att_mat is not None:
                        res["attachment"] = np.asarray(att_mat, float).tolist()
                        res["attachment_source"] = "closure_attachment"
                    res["success"] = bool(res.get("physical_grasp_confirmed"))
                    if not res["success"]:
                        res["reason"] = (
                            f"alarm_grasp_not_confirmed:cmd={res.get('final_gripper_cmd', -1):.3f};"
                            f"open={res.get('final_measured_opening', -1):.3f}")
                    return res

                chosen_arm = plan.active_arms[0] if plan.active_arms else "left"
                with __import__("contextlib").nullcontext():
                    mod.snapshot(task, ep_dir, "initial")
                    _ensure_initial_perception()
                    chosen_arm = "right" if float(perception_cache["alarm"][0, 3]) >= 0.0 else "left"
                    if chosen_arm == "right" and right_plan is not None:
                        ep_plan = right_plan
                    elif chosen_arm == "left" and plan.active_arms == ("left",):
                        ep_plan = plan
                    else:
                        ep_plan = remap_single_arm_plan(plan, chosen_arm)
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
                    mod.snapshot(task, ep_dir, "final")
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
                    "_diag_alarm_contact_point": np.asarray(task.alarm.get_contact_point(0)[:3], float).tolist(),
                    "_diag_perceived_alarm": (perception_cache["alarm"][:3, 3].tolist()
                                              if "alarm" in perception_cache else None),
                    "_diag_yaw_audit": (perception_cache.get("_yaw_audit") or {}),
                    "_diag_alarm_truth_pose": [float(v) for v in np.asarray(task.alarm.get_pose().p)],
                    "_diag_alarm_truth_quat": [float(v) for v in np.asarray(task.alarm.get_pose().q)],
                    "_diag_final_ee": [list(task.get_arm_pose(chosen_arm))],
                    "_diag_gripper_contacts": [
                        np.asarray(x, float).tolist()
                        for x in task.get_gripper_actor_contact_position("046_alarm-clock")],
                },
            }
            rows.append(row)
            (ep_dir / "result.json").write_text(
                json.dumps({"summary": row, "compiled_run": run_result}, indent=2, default=str),
                encoding="utf-8")
    finally:
        try:
            worker.close()
        except Exception:
            pass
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
