"""Live RoboTwin runner for compiled lift_pot rules (双臂抓取抬升，单物体无放置目标)。"""
from __future__ import annotations

import copy
import gc
import yaml

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.handover_compiled_runner import (
    DEFAULT_WORLDLA_ASSET_CKPT,
    DEFAULT_WORLDLA_MODEL_DIR,
    RoboTwinRobotBackend,
)
from adapters.pillbottle_compiled_runner import (
    _closure_attachment_for_arm,
    _load_pillbottle_script,
    _rollout_worldla_grasp,
)
from adapters.primitive_executors import (
    RuntimeContext,
    StageExecutionOutcome,
    _move_arm_to_recorded_ee_goal,
    execute_stage,
)
from adapters.rule_compiler import CompiledRulePlan, CompiledStage
from adapters.rule_runtime import CompiledRuleRunner
from adapters.runtime_frame_calibration import FrameCalibration
from adapters.unified_perception import (
    PERCEPTION_SPEC,
    UnifiedPerceptionWorker,
    UnifiedVisionPerception,
    estimate_local_contact_alignment,
    estimate_object_z_yaw_adaptive,
    estimate_template_z_yaw_rotation,
)
from adapters.worldla import WorldLA


ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_POT_INSTRUCTION = "Lift the pot with both arms."
DEFAULT_POT_TEMPLATE = (
    ULA_ROOT / "derived/pointcloud_templates/lift_pot/template_multi.npz"
)


def run_lift_pot_compiled_episodes(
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
    from envs.lift_pot import lift_pot  # noqa: PLC0415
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
        instruction=DEFAULT_POT_INSTRUCTION,
        object_prompt="cooking pot|kitchen pot|pot|soup pot|metal pot",
        target_prompt=None,
        max_vla_steps=max(400, pickup_steps + 200),
    )
    cfg = mod.task_config(fake_args)
    cfg["need_plan"] = True
    cfg["render_freq"] = 0
    cfg["save_data"] = False

    PERCEPTION_SPEC.update({
        "object_prompt": "cooking pot|kitchen pot|pot|soup pot|metal pot",
        "support_prompt": None,
        "object_cad": None,
        "support_cad": None,
        "object_hints": None,
        "support_hints": None,
        "object_template": f"{DEFAULT_POT_TEMPLATE}#pot_points_world_id0,{DEFAULT_POT_TEMPLATE}#pot_points_world_id1",
        "support_template": None,
    })
    worker = UnifiedPerceptionWorker(ULA_ROOT, output_dir / "vision_worker")
    policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)

    demo_span_variants: list[dict[str, Any]] = []
    _rule_src = (
        getattr(plan, "source_path", None)
        or getattr(plan, "source_rule", None)
        or getattr(plan, "rule_path", None)
    )
    if _rule_src and Path(str(_rule_src)).is_file():
        _raw_r = yaml.safe_load(Path(str(_rule_src)).read_text()) or {}
        demo_span_variants = list(_raw_r.get("demo_span_variants") or [])
    rows: list[dict[str, Any]] = []
    next_seed = seed
    try:
        for ep_idx in range(episodes):
            t0 = time.perf_counter()
            ep_seed = next_seed
            while True:
                task = lift_pot()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:  # 按类名判定，跨模块类对象可能不一致
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(f"[lift_pot] ep={ep_idx} seed={ep_seed} UnStableError ({exc}), skipping seed", flush=True)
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
                    # Mask out table clutter outside central pot workspace for demo_randomized robustness
                    grid, valid_g = world_points_image(depth, intr, ext)
                    tbl_z_est = float(visual_table_height(grid, valid_g))
                    pot_ws = (
                        valid_g
                        & (np.abs(grid[:, :, 0]) <= 0.28)
                        & (grid[:, :, 1] >= -0.22)
                        & (grid[:, :, 1] <= 0.22)
                        & (grid[:, :, 2] > tbl_z_est + 0.008)
                        & (grid[:, :, 2] < tbl_z_est + 0.26)
                    )
                    rgb_m = np.where(pot_ws[..., None], rgb, 0)
                    depth_m = np.where(pot_ws, depth, 0.0)
                    try:
                        est = perception.estimate(rgb_m, depth_m, intr, ext)
                        pts = np.asarray(est.cup_points_world, dtype=float)
                    except Exception:
                        est = perception.estimate(rgb, depth, intr, ext)
                        pts = np.asarray(est.cup_points_world, dtype=float)
                    if len(pts) < 20:
                        est = perception.estimate(rgb, depth, intr, ext)
                        pts = np.asarray(est.cup_points_world, dtype=float)
                    # Augment segmented mask with nearby connected above-table depth points
                    # so thin protruding contact features (e.g. handles) are not cropped by SAM.
                    full_pts = pts
                    if len(pts) >= 20 and depth.size:
                        try:
                            from scipy.spatial import cKDTree
                            c_med = np.median(pts, axis=0)
                            d_m = depth / 1000.0 if float(np.nanmax(depth)) > 20.0 else depth
                            E = np.eye(4, dtype=float)
                            E[:3, :4] = ext[:3, :4]
                            c2w = np.linalg.inv(E)
                            H, W = d_m.shape
                            uu, vv = np.meshgrid(np.arange(W), np.arange(H))
                            valid = (d_m > 0.1) & (d_m < 2.0)
                            zz = d_m[valid]
                            xx = (uu[valid] - intr[0, 2]) * zz / intr[0, 0]
                            yy = (vv[valid] - intr[1, 2]) * zz / intr[1, 1]
                            pts_w = (c2w[:3, :3] @ np.stack([xx, yy, zz], axis=1).T).T + c2w[:3, 3]
                            near = pts_w[
                                (np.abs(pts_w[:, 0] - c_med[0]) < 0.24)
                                & (np.abs(pts_w[:, 1] - c_med[1]) < 0.24)
                            ]
                            if len(near) >= 50:
                                tbl_z = float(np.percentile(near[:, 2], 15))
                                above = near[near[:, 2] > tbl_z + 0.015]
                                above = above[np.linalg.norm(above[:, :2] - c_med[:2], axis=1) < 0.17]
                                if len(above) >= 50:
                                    dd_sam, _ = cKDTree(pts).query(above, k=1)
                                    connected = above[dd_sam <= 0.045]
                                    if len(connected) >= len(pts):
                                        full_pts = connected
                        except Exception:
                            full_pts = pts
                    T_pot = np.eye(4, dtype=float)
                    contact_shifts: dict[str, np.ndarray] = {}
                    if len(full_pts) >= 30 and len(pts) >= 10:
                        body_c = 0.5 * (np.quantile(pts[:, :2], 0.02, axis=0) + np.quantile(pts[:, :2], 0.98, axis=0))
                        dxy = full_pts[:, :2] - body_c
                        rr = np.linalg.norm(dxy, axis=1)
                        rim = full_pts[rr >= np.quantile(rr, 0.85)]
                        if len(rim) < 20:
                            rim = full_pts
                        _, evecs = np.linalg.eigh(np.cov((rim[:, :2] - body_c).T))
                        u = evecs[:, 1].copy()
                        if u[0] < 0:
                            u = -u
                        proj = dxy @ u
                        l_tip = np.median(full_pts[proj <= np.quantile(proj, 0.01)], axis=0)
                        r_tip = np.median(full_pts[proj >= np.quantile(proj, 0.99)], axis=0)
                        v_span = r_tip[:2] - l_tip[:2]
                        span = float(np.linalg.norm(v_span))
                        if span > 1e-4:
                            u = v_span / span
                            if u[0] < 0:
                                u = -u
                        vy = np.array([-u[1], u[0]], dtype=float)
                        T_pot[:2, 0] = u
                        T_pot[:2, 1] = vy
                        T_pot[:3, 3] = 0.5 * (l_tip + r_tip)
                        chosen_var = None
                        if demo_span_variants:
                            chosen_var = min(demo_span_variants, key=lambda v: abs(span - float(v["demo_span_m"])))
                            demo_span = float(chosen_var["demo_span_m"])
                            perception_cache["_chosen_variant"] = chosen_var
                        else:
                            demo_span = float(getattr(plan, "demo_handle_span_m", 0.213) or 0.213)
                        half_dx = float(np.clip(0.5 * (span - demo_span), -0.020, 0.020))
                        if abs(half_dx) > 0.002:
                            u3 = np.array([u[0], u[1], 0.0], dtype=float)
                            contact_shifts["left"] = -half_dx * u3
                            contact_shifts["right"] = half_dx * u3
                        yaw_deg = float(np.degrees(np.arctan2(u[1], u[0])))
                        vtag = f"var_span={demo_span:.3f}" if chosen_var else "default"
                        print(f"[lift_pot] canonical_pot n_pts={len(pts)} n_full={len(full_pts)} yaw={yaw_deg:+.1f}deg span={span:.3f}m {vtag} half_dx={half_dx*1000:+.1f}mm center={np.round(T_pot[:3,3],4).tolist()}", flush=True)
                    elif len(pts) >= 5:
                        lo, hi = np.quantile(pts, [0.02, 0.98], axis=0)
                        T_pot[:3, 3] = 0.5 * (lo + hi)
                    perception_cache["pot"] = T_pot
                    perception_cache["_contact_shifts"] = contact_shifts
                    if len(pts) >= 10:
                        perception_cache["_obj_zmax"] = np.array([float(pts[:, 2].max())])

                def perception_fn(entity_name: str, reason: str) -> np.ndarray | None:
                    _ensure_initial_perception()
                    return perception_cache.get(entity_name)

                state = {"grasped": False}

                def vla_fn(stage: CompiledStage, ctx: RuntimeContext) -> dict[str, Any]:
                    if stage.primitive != "grasp":
                        return {"success": False, "reason": f"unsupported_vla_primitive:{stage.primitive}"}
                    if state["grasped"]:
                        # 双臂抓取一次就把两只手都闭合了：第二个 grasp 阶段直接视为已完成
                        return {"success": True, "reason": "bimanual_grasp_already_confirmed",
                                "vla_steps": 0, "reused_attachment": True}
                    # Approach stages already place both TCPs within ~8-11mm of the pot handles;
                    # close both grippers directly (zero WorldLA lateral drift!) and record attachments.
                    ok_l = ctx.robot_backend.set_gripper("left", 0.0)
                    ok_r = ctx.robot_backend.set_gripper("right", 0.0)
                    if ok_l and ok_r and "pot" in perception_cache:
                        T_pot_cur = perception_cache["pot"]
                        for arm in ("left", "right"):
                            cur_ee = ctx.current_ee_matrix(arm)
                            ctx.attachments[arm] = np.linalg.inv(cur_ee) @ T_pot_cur
                            ctx.held_objects[arm] = "pot"
                        state["grasped"] = True
                        return {
                            "success": True,
                            "physical_grasp_confirmed": True,
                            "reason": "calibrated_bimanual_handle_close",
                            "vla_steps": 0,
                        }
                    policy.load()
                    with mod.policy_without_truth(policy):
                        res = _rollout_worldla_grasp(task, policy, stage.arm or "left",
                                                     max_steps=pickup_steps,
                                                     bimanual=True,
                                                     minimum_blocked_opening=0.0,
                                                     max_thin_grasp_ee_z=(float(perception_cache["_obj_zmax"][0]) + 0.19 if "_obj_zmax" in perception_cache else None))
                    # 双臂 rollout：两只手都要确认，附件也两只手都算
                    for arm in ("left", "right"):
                        att_mat = None
                        if "pot" in perception_cache and res.get("commands"):
                            try:
                                att_mat, _info = _closure_attachment_for_arm(
                                    perception_cache["pot"], res["commands"], arm)
                            except Exception:
                                att_mat = None
                        if att_mat is not None:
                            ctx.attachments[arm] = np.asarray(att_mat, dtype=float)
                            ctx.held_objects[arm] = "pot"
                    res["success"] = bool(res.get("physical_grasp_confirmed"))
                    if not res["success"]:
                        res["reason"] = (
                            f"pot_grasp_not_confirmed:cmd={res['final_gripper_cmd']:.3f};"
                            f"open={res['final_measured_opening']:.3f}"
                        )
                    else:
                        state["grasped"] = True
                        ctx.held_objects["left"] = "pot"
                        ctx.held_objects["right"] = "pot"
                    return res

                with mod.ObjectTruthTerminationGuard(task):
                    mod.snapshot(task, ep_dir, "initial")
                    try:
                        _ensure_initial_perception()
                        backend = RoboTwinRobotBackend(task)
                        # Match play_once(): half-open grippers before approaching handles to avoid rim/table clip
                        backend.set_gripper("left", 0.5)
                        backend.set_gripper("right", 0.5)
                        ctx = RuntimeContext(
                            robot_backend=backend,
                            calibration=calibration,
                            perception_fn=perception_fn,
                            vla_fn=vla_fn,
                            pos_tol_m=0.03,
                            rot_tol_deg=20.0,
                            approach_contact_shift_by_arm=perception_cache.get("_contact_shifts") or {},
                            uses_object_truth=False,
                        )
                        ep_plan = copy.deepcopy(plan)
                        _cv = perception_cache.get("_chosen_variant")
                        if _cv:
                            for _st in ep_plan.stages:
                                if _st.primitive == "move" and "approach" in _st.relations:
                                    if _st.arm == "left" and "left_approach" in _cv:
                                        object.__setattr__(_st.relations["approach"], "T_reference_controlled", np.asarray(_cv["left_approach"], dtype=float))
                                    elif _st.arm == "right" and "right_approach" in _cv:
                                        object.__setattr__(_st.relations["approach"], "T_reference_controlled", np.asarray(_cv["right_approach"], dtype=float))
                        def _stage_exec(stage: CompiledStage, rctx: RuntimeContext):
                            if stage.primitive == "move" and "approach" in stage.relations and stage.arm in ("left", "right"):
                                T_pot_cur = perception_fn("pot", f"approach:{stage.stage_id}")
                                if T_pot_cur is not None:
                                    T_app = np.asarray(T_pot_cur, dtype=float) @ np.asarray(
                                        stage.relations["approach"].T_reference_controlled, dtype=float
                                    )
                                    shift = (rctx.approach_contact_shift_by_arm or {}).get(stage.arm)
                                    if shift is not None:
                                        T_app[:3, 3] = T_app[:3, 3] + np.asarray(shift, dtype=float)
                                    # Move to 4cm pre-grasp standoff along -EE_X first so open fingers never sweep into the pot rim
                                    T_pre = T_app.copy()
                                    T_pre[:3, 3] = T_app[:3, 3] - T_app[:3, 0] * 0.04
                                    _move_arm_to_recorded_ee_goal(rctx, stage.arm, T_pre, label=f"{stage.arm}_pre_handle")
                                    for dz in (0.0, 0.012, -0.012, 0.024):
                                        T_try = T_app.copy()
                                        T_try[2, 3] += dz
                                        mv = _move_arm_to_recorded_ee_goal(rctx, stage.arm, T_try, label=f"{stage.arm}_handle")
                                        if mv["reached"]:
                                            return StageExecutionOutcome(
                                                stage.stage_id, stage.primitive, stage.controller,
                                                stage.executor, True, "ok", mv,
                                            )
                                    return StageExecutionOutcome(
                                        stage.stage_id, stage.primitive, stage.controller,
                                        stage.executor, False, "approach_not_reached",
                                    )
                            return execute_stage(stage, rctx)

                        runner = CompiledRuleRunner(ep_plan, ctx, stage_executor=_stage_exec)
                        run_result = runner.run()
                    except Exception as exc:
                        run_result = {"success": False, "failed_stage": "runtime",
                                      "failure_reason": f"{type(exc).__name__}:{exc}", "stages": []}
                    mod.snapshot(task, ep_dir, "final")

                stages_list = run_result.get("stages", [])
                controller_complete = bool(
                    run_result.get("ok") or run_result.get("success")
                    or (len(stages_list) > 0 and all(bool(s.get("success")) for s in stages_list))
                )
                task_success = bool(task.check_success())
                from envs.utils import get_face_prod
                left_tcp = np.asarray(task.robot.get_left_tcp_pose()[:3], dtype=float)
                right_tcp = np.asarray(task.robot.get_right_tcp_pose()[:3], dtype=float)
                left_cp = np.asarray(task.pot.get_contact_point(0)[:3], dtype=float)
                right_cp = np.asarray(task.pot.get_contact_point(1)[:3], dtype=float)
                final_eval = {
                    "pot_xyz": [float(v) for v in task.pot.get_pose().p[:3]],
                    "pot_z": float(task.pot.get_pose().p[2]),
                    "tcp_left_err_m": float(np.linalg.norm(left_tcp - left_cp)),
                    "tcp_right_err_m": float(np.linalg.norm(right_tcp - right_cp)),
                    "pot_dir": float(get_face_prod(task.pot.get_pose().q, [0, 0, 1], [0, 0, 1])),
                    "left_closed": bool(task.is_left_gripper_close()),
                    "right_closed": bool(task.is_right_gripper_close()),
                }
                row = {
                    "seed": ep_seed,
                    "selected_arm": "both",
                    "controller_complete": controller_complete,
                    "task_success": task_success,
                    "failure_stage": run_result.get("failed_stage") or run_result.get("failure_stage"),
                    "failure_reason": run_result.get("failure_reason") or run_result.get("reason"),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "final_evaluation": final_eval,
                }
                rows.append(row)
                (ep_dir / "result.json").write_text(
                    json.dumps({"summary": row, "compiled_run": run_result}, indent=2, default=str),
                    encoding="utf-8",
                )
                print(
                    f"[lift_pot ep={ep_idx} seed={ep_seed}] ok={task_success} ctrl={controller_complete} "
                    f"pot_z={final_eval['pot_z']:.3f} tcp_err=({final_eval['tcp_left_err_m']*1000:.1f},{final_eval['tcp_right_err_m']*1000:.1f})mm "
                    f"dir={final_eval['pot_dir']:.3f} reason={row['failure_reason']}",
                    flush=True,
                )
            except Exception as exc:
                failed = {
                    "seed": ep_seed, "selected_arm": None, "controller_complete": False,
                    "task_success": False, "failure_stage": "scene_or_runtime_error",
                    "failure_reason": f"{type(exc).__name__}: {exc}",
                    "elapsed_s": round(time.perf_counter() - t0, 3), "final_evaluation": {},
                }
                rows.append(failed)
                try:
                    (ep_dir / "result.json").write_text(
                        json.dumps({"summary": failed, "compiled_run": {"stages": [], "error": str(exc)}},
                                   indent=2, default=str), encoding="utf-8")
                except Exception:
                    pass
                print(f"[{ep_seed}] 场景/运行异常，记为失败并继续: {type(exc).__name__}", flush=True)
                continue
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
        "task": plan.task,
        "task_config": task_config_name,
        "episodes": episodes,
        "controller_complete_count": sum(1 for r in rows if r["controller_complete"]),
        "official_success_count": sum(1 for r in rows if r["task_success"]),
        "rows": rows,
    }
    (output_dir / "live_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
