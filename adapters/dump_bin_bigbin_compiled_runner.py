"""Live RoboTwin runner for compiled dump_bin_bigbin rules (zero CAD, zero object truth)."""
from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.handover.initial_depth import split_depth_masks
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
from adapters.primitive_executors import RuntimeContext
from adapters.rule_compiler import CompiledRulePlan, CompiledStage
from adapters.rule_runtime import CompiledRuleRunner
from adapters.runtime_frame_calibration import FrameCalibration
from adapters.worldla import WorldLA

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_DUMP_BIN_INSTRUCTION = "Dump the garbage from the small desktop trash bin into the big dustbin on the left."
DEFAULT_TEMPLATE_PATH = ULA_ROOT / "derived/pointcloud_templates/dump_bin_bigbin/template.npz"

# Exact left-arm pour orientations along the canonical dump_bin_bigbin pouring axis
# Base: ~118 deg bin-mouth tilt; Deep (+25 deg): ~141 deg (stays accurately inside left-arm IK limits)
POUR_QUAT_WXYZ = [-0.694654, -0.178228, 0.165979, -0.676862]
POUR_DEEP_QUAT_WXYZ = [-0.674839, -0.34785, 0.270889, -0.591787]
POUR_BASE_XYZ = [-0.46, -0.04, 1.05]
POUR_DEEP_XYZ = [-0.46, -0.03, 1.06]
POUR_SHAKE_DOWN_XYZ = [-0.46, -0.05, 1.03]
POUR_SHAKE_UP_XYZ = [-0.46, -0.03, 1.08]


def _load_deskbin_template(template_path: Path = DEFAULT_TEMPLATE_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Load centered demo_clean deskbin pointcloud template (zero CAD, zero runtime truth)."""
    d = np.load(template_path, allow_pickle=True)
    pts = np.asarray(d["deskbin_points_world"], dtype=float)
    if len(pts) > 400:
        idx = np.linspace(0, len(pts) - 1, 400).astype(int)
        pts = pts[idx]
    ext = pts.max(axis=0) - pts.min(axis=0)
    centered = pts - np.median(pts, axis=0)
    return centered, ext


def _chamfer_2d_3d_cost(cand_pts: np.ndarray, tpl_centered: np.ndarray) -> float:
    """Fast symmetric Chamfer distance between centered candidate and template point clouds."""
    if len(cand_pts) > 400:
        idx = np.linspace(0, len(cand_pts) - 1, 400).astype(int)
        cand_sub = cand_pts[idx]
    else:
        cand_sub = cand_pts
    c_cent = cand_sub - np.median(cand_sub, axis=0)
    # Pairwise squared distances
    diff = c_cent[:, None, :] - tpl_centered[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    d_c2t = float(np.mean(np.sqrt(np.min(d2, axis=1))))
    d_t2c = float(np.mean(np.sqrt(np.min(d2, axis=0))))
    return 0.5 * (d_c2t + d_t2c)


def _estimate_deskbin(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    *,
    x_range: tuple[float, float] = (-0.28, 0.28),
    y_range: tuple[float, float] = (-0.30, 0.08),
    template_path: Path = DEFAULT_TEMPLATE_PATH,
) -> tuple[dict[str, np.ndarray], float, dict[str, Any]]:
    """Locate desktop trash bin from head_camera RGB-D using demo_clean 3D template matching."""
    world, valid = world_points_image(depth, intrinsic, extrinsic)
    table_z = float(visual_table_height(world, valid))
    fg = valid & (world[..., 2] > table_z + 0.006)
    masks = split_depth_masks(fg, world)

    tpl_centered, tpl_ext = _load_deskbin_template(template_path)
    cands = []
    for m in masks:
        pts = world[m]
        if len(pts) < 60:
            continue
        z_top = float(np.percentile(pts[:, 2], 98))
        h = z_top - table_z
        if not (0.045 <= h <= 0.20):
            continue
        top_mask = pts[:, 2] >= (z_top - max(0.015, 0.25 * h))
        top_pts = pts[top_mask]
        xy = np.median(top_pts[:, :2], axis=0) if len(top_pts) >= 5 else np.median(pts[:, :2], axis=0)
        if not (x_range[0] <= xy[0] <= x_range[1] and y_range[0] <= xy[1] <= y_range[1]):
            continue
        ext = pts.max(axis=0) - pts.min(axis=0)
        if ext[0] > 0.24 or ext[1] > 0.24 or ext[0] < 0.04 or ext[1] < 0.04:
            continue
        cost = _chamfer_2d_3d_cost(pts, tpl_centered)
        cands.append({
            "cost": cost,
            "pts": pts,
            "center": np.array([float(xy[0]), float(xy[1]), float(table_z + 0.5 * h)], dtype=float),
            "h": h,
            "ext": ext,
            "n_pts": int(len(pts)),
        })

    if not cands:
        raise RuntimeError("Could not locate deskbin depth component in tabletop workspace")

    cands.sort(key=lambda c: c["cost"])
    best = cands[0]

    T_deskbin = np.eye(4, dtype=float)
    T_deskbin[:3, 3] = best["center"]

    T_mid = np.eye(4, dtype=float)
    T_mid[:3, 3] = [0.0, -0.10, float(table_z + 0.5 * best["h"])]

    T_dustbin = np.eye(4, dtype=float)
    T_dustbin[:3, 3] = [-0.45, 0.0, 0.35]

    poses = {
        "deskbin": T_deskbin,
        "middle_slot": T_mid,
        "dustbin": T_dustbin,
    }
    audit = {
        "table_z": round(table_z, 4),
        "deskbin_center": [round(float(v), 4) for v in best["center"]],
        "deskbin_height_m": round(float(best["h"]), 4),
        "deskbin_ext": [round(float(v), 4) for v in best["ext"]],
        "deskbin_points": int(best["n_pts"]),
        "template_cost": round(float(best["cost"]), 4),
        "num_candidates": len(cands),
        "template_ext": [round(float(v), 4) for v in tpl_ext],
    }
    return poses, table_z, audit


def _execute_left_pour_and_shake(
    task: Any,
    backend: RoboTwinRobotBackend,
    *,
    num_shakes: int = 3,
    delay_sec: float = 6.0,
) -> dict[str, Any]:
    """Lift deskbin with left arm, move over dustbin, shake 3x, and hold without releasing."""
    cur = list(backend.get_arm_pose("left"))
    lift_pose = [cur[0], cur[1], max(cur[2] + 0.12, 0.96)] + cur[3:]
    # Keep bin UPRIGHT (cur[3:]) while carrying it off the table to directly above the big dustbin (x=-0.45),
    # and only tilt to POUR_QUAT_WXYZ once over the dustbin so balls do not spill onto the table!
    transit_pose = [-0.45, -0.05, 1.08] + cur[3:]
    pour_pose = list(POUR_BASE_XYZ) + list(POUR_QUAT_WXYZ)
    pour_deep_pose = list(POUR_DEEP_XYZ) + list(POUR_DEEP_QUAT_WXYZ)

    log: dict[str, Any] = {"steps": []}

    def _move_step(name: str, target_pose: list[float], pos_tol: float = 0.03, rot_tol: float = 20.0, max_steps: int = 60) -> bool:
        ok = bool(backend.move_to_pose("left", target_pose))
        if ok:
            backend.settle_to_pose("left", target_pose, pos_tol, rot_tol, max_steps=max_steps)
        ee = list(backend.get_arm_pose("left"))
        log["steps"].append({"name": name, "ok": ok, "ee_xyz": [round(float(v), 4) for v in ee[:3]]})
        return ok

    # 1. Lift straight up keeping gripper closed
    _move_step("lift", lift_pose, pos_tol=0.03, rot_tol=25.0, max_steps=45)

    # 2. Transit waypoint to clear table/dustbin rim (best-effort)
    _move_step("transit", transit_pose, pos_tol=0.04, rot_tol=25.0, max_steps=50)

    # 3. Move to pour pose above dustbin, then tilt deeper so mouth points steeply downward
    pour_ok = _move_step("pour_base", pour_pose, pos_tol=0.03, rot_tol=20.0, max_steps=60)
    if not pour_ok:
        high_pour = [POUR_BASE_XYZ[0], POUR_BASE_XYZ[1], 1.12] + list(POUR_QUAT_WXYZ)
        _move_step("pour_high_fallback", high_pour, pos_tol=0.04, rot_tol=25.0, max_steps=50)
        pour_ok = _move_step("pour_base_retry", pour_pose, pos_tol=0.03, rot_tol=20.0, max_steps=60)

    # Tilt deeper (+25 deg, ~141 deg mouth tilt) while staying centered directly over dustbin
    active_deep_quat = list(POUR_QUAT_WXYZ)
    if _move_step("pour_deep", pour_deep_pose, pos_tol=0.035, rot_tol=22.0, max_steps=45):
        active_deep_quat = list(POUR_DEEP_QUAT_WXYZ)

    shake_down_pose = list(POUR_SHAKE_DOWN_XYZ) + active_deep_quat
    shake_up_pose = list(POUR_SHAKE_UP_XYZ) + list(POUR_QUAT_WXYZ)
    hold_pose = list(POUR_DEEP_XYZ) + active_deep_quat

    # 4. Shake with larger vertical travel (7cm) + angular wrist snap (25-35 deg) to dislodge stuck balls
    for idx in range(num_shakes):
        _move_step(f"shake_{idx}_down", shake_down_pose, pos_tol=0.03, rot_tol=22.0, max_steps=35)
        _move_step(f"shake_{idx}_up", shake_up_pose, pos_tol=0.03, rot_tol=22.0, max_steps=35)

    # End at steepest inverted pose above dustbin before holding
    _move_step("pour_hold", hold_pose, pos_tol=0.03, rot_tol=22.0, max_steps=40)

    # 5. Hold for delay_sec so all 5 garbage spheres fall into dustbin while deskbin stays >= 1.0m
    try:
        task.delay(delay_sec)
    except Exception:
        backend.settle_to_pose("left", hold_pose, 0.02, 15.0, max_steps=60)

    final_ee = list(backend.get_arm_pose("left"))
    log["final_ee_xyz"] = [round(float(v), 4) for v in final_ee[:3]]
    log["success"] = bool(final_ee[2] >= 0.95 and final_ee[0] <= -0.35)
    return log


def run_dump_bin_bigbin_compiled_episodes(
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
    from envs.dump_bin_bigbin import dump_bin_bigbin  # noqa: PLC0415
    from envs.utils.create_actor import UnStableError  # noqa: PLC0415

    # Partition stages into right-arm handoff subplan and left-arm pick subplan
    right_stages = [s for s in plan.stages if (s.arm or "") == "right"]
    left_stages = [s for s in plan.stages if (s.arm or "") == "left"]
    right_handoff_plan = replace(plan, stages=tuple(right_stages)) if right_stages else None
    left_pick_plan = replace(plan, stages=tuple(left_stages)) if left_stages else plan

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
        instruction=DEFAULT_DUMP_BIN_INSTRUCTION,
        object_prompt="trash bin|small bin",
        target_prompt="big dustbin|trash can",
        max_vla_steps=max(800, pickup_steps * 2 + 400),
    )
    cfg = mod.task_config(fake_args)
    cfg["need_plan"] = True
    cfg["render_freq"] = 0
    cfg["save_data"] = False

    policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)
    rows: list[dict[str, Any]] = []
    next_seed = seed
    try:
        for ep_idx in range(episodes):
            t0 = time.perf_counter()
            ep_seed = next_seed
            while True:
                task = dump_bin_bigbin()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:  # 按类名判定，跨模块类对象可能不一致
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(f"[dump_bin_bigbin] ep={ep_idx} seed={ep_seed} UnStableError ({exc})", flush=True)
                    try:
                        task.close_env()
                    except Exception:
                        pass
                    ep_seed += 1
                    if ep_seed > seed + episodes + 80:
                        raise

            ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            try:
                task.step_lim = max(1200, pickup_steps * 2 + 600)
                if not task.get_instruction():
                    task.set_instruction(fake_args.instruction)

                perception_cache: dict[str, Any] = {}
                perc_audit: dict[str, Any] = {}

                def _perceive_now(tag: str = "initial", x_range: tuple[float, float] = (-0.28, 0.28)):
                    obs = task.get_obs()
                    cam = obs["observation"]["head_camera"]
                    rgb = np.asarray(cam["rgb"])
                    depth = np.asarray(cam["depth"], dtype=float)
                    if depth.size and float(np.nanmax(depth)) < 20.0:
                        depth = depth * 1000.0
                    intr = np.asarray(cam["intrinsic_cv"], dtype=float)
                    ext = np.asarray(cam["extrinsic_cv"], dtype=float)
                    (ep_dir / "perception").mkdir(parents=True, exist_ok=True)
                    if tag == "initial":
                        np.savez_compressed(
                            ep_dir / "perception" / "rgbd.npz",
                            rgb=rgb, depth=depth, intrinsic=intr, world_to_camera=ext,
                        )
                    poses, table_z, audit = _estimate_deskbin(depth, intr, ext, x_range=x_range)
                    perception_cache.update(poses)
                    perception_cache["_table_z"] = table_z
                    perc_audit[tag] = audit
                    (ep_dir / "perception" / f"dump_bin_audit_{tag}.json").write_text(json.dumps(audit, indent=2))

                def perception_fn(entity_name: str, reason: str) -> np.ndarray | None:
                    if not perception_cache:
                        _perceive_now("initial")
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
                                task, policy, arm, max_steps=pickup_steps,
                                minimum_blocked_opening=0.015,
                                maximum_blocked_opening=0.93,
                                abort_on_empty_close_steps=12,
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
                            task.step_lim = int(task.take_action_cnt) + max(600, pickup_steps + 300)
                    att_mat = None
                    att_info = {}
                    if "deskbin" in perception_cache and res.get("commands") and res.get("physical_grasp_confirmed"):
                        try:
                            att_mat, att_info = _closure_attachment_for_arm(
                                perception_cache["deskbin"], res["commands"], arm
                            )
                        except Exception as exc:
                            att_info = {"closure_attachment_error": str(exc)}
                    res["attachment_info"] = att_info
                    if att_mat is not None:
                        res["attachment"] = np.asarray(att_mat, dtype=float).tolist()
                        res["attachment_source"] = "closure_attachment"
                    res["success"] = bool(res.get("physical_grasp_confirmed"))
                    if not res["success"]:
                        stop_r = res.get("stop_reason")
                        res["reason"] = f"deskbin_{arm}_grasp_not_confirmed:{stop_r}"
                    return res

                all_stages: list[dict[str, Any]] = []
                overall_ok = True
                failed_stage = None
                failure_reason = None
                used_handoff = False

                with mod.ObjectTruthTerminationGuard(task):
                    mod.snapshot(task, ep_dir, "initial")
                    try:
                        _perceive_now("initial")
                        backend = RoboTwinRobotBackend(task)
                        right_init = backend.get_arm_pose("right")
                        table_z = float(perception_cache["_table_z"])
                        deskbin_x = float(perception_cache["deskbin"][0, 3])

                        # Branch 1: deskbin starts on right -> right arm hands off to middle_slot
                        if deskbin_x >= 0.0 and right_handoff_plan is not None:
                            used_handoff = True
                            ctx_r = RuntimeContext(
                                robot_backend=backend,
                                calibration=calibration,
                                perception_fn=perception_fn,
                                vla_fn=vla_fn,
                                pos_tol_m=0.03,
                                rot_tol_deg=20.0,
                                preplace_lift_m=0.08,
                                retreat_lift_m=0.10,
                                place_release_clearance_m=0.01,
                                uses_object_truth=False,
                                object_init_z_min={"deskbin": table_z},
                                support_z_top={"middle_slot": table_z},
                            )
                            rr_r = CompiledRuleRunner(right_handoff_plan, ctx_r).run()
                            all_stages.extend(rr_r.get("stages", []))
                            rr_r_stages = rr_r.get("stages", [])
                            r_ok = bool(
                                rr_r.get("ok")
                                or rr_r.get("success")
                                or rr_r.get("controller_complete")
                                or (len(rr_r_stages) > 0 and all(bool(s.get("success")) for s in rr_r_stages))
                            )
                            if not r_ok:
                                overall_ok = False
                                failed_stage = rr_r.get("failed_stage") or rr_r.get("failure_stage")
                                failure_reason = rr_r.get("failure_reason")
                            else:
                                # Return right arm to origin so left arm has clear access
                                backend.move_to_pose("right", right_init)
                                backend.settle_to_pose("right", right_init, 0.02, 15.0, max_steps=40)
                                # Re-perceive deskbin near middle_slot
                                try:
                                    _perceive_now("after_handoff", x_range=(-0.15, 0.15))
                                except Exception:
                                    perception_cache["deskbin"] = perception_cache["middle_slot"].copy()

                        # Branch 2: left arm grasps deskbin and dumps into big dustbin
                        if overall_ok:
                            ctx_l = RuntimeContext(
                                robot_backend=backend,
                                calibration=calibration,
                                perception_fn=perception_fn,
                                vla_fn=vla_fn,
                                pos_tol_m=0.03,
                                rot_tol_deg=20.0,
                                preplace_lift_m=0.08,
                                retreat_lift_m=0.10,
                                place_release_clearance_m=0.01,
                                uses_object_truth=False,
                                object_init_z_min={"deskbin": table_z},
                            )
                            rr_l = CompiledRuleRunner(left_pick_plan, ctx_l).run()
                            all_stages.extend(rr_l.get("stages", []))
                            rr_l_stages = rr_l.get("stages", [])
                            l_ok = bool(
                                rr_l.get("ok")
                                or rr_l.get("success")
                                or rr_l.get("controller_complete")
                                or (len(rr_l_stages) > 0 and all(bool(s.get("success")) for s in rr_l_stages))
                            )
                            if not l_ok:
                                overall_ok = False
                                failed_stage = rr_l.get("failed_stage") or rr_l.get("failure_stage")
                                failure_reason = rr_l.get("failure_reason")
                            else:
                                pour_log = _execute_left_pour_and_shake(task, backend, num_shakes=3, delay_sec=6.0)
                                all_stages.append({
                                    "stage_id": "left_002_pour_and_shake",
                                    "primitive": "pour",
                                    "controller": "traditional",
                                    "executor": "curobo",
                                    "success": bool(pour_log.get("success")),
                                    "reason": "ok" if pour_log.get("success") else "pour_pose_not_reached",
                                    "details": pour_log,
                                })
                                if not pour_log.get("success"):
                                    overall_ok = False
                                    failed_stage = "left_002_pour_and_shake"
                                    failure_reason = "pour_pose_not_reached"
                    except Exception as exc:
                        overall_ok = False
                        failed_stage = failed_stage or "runtime_exception"
                        failure_reason = f"{type(exc).__name__}: {exc}"

                mod.snapshot(task, ep_dir, "final")
                task_success = bool(task.check_success())
                deskbin_final_p = [round(float(v), 4) for v in task.deskbin.get_pose().p]
                spheres_final_z = [round(float(s.get_pose().p[2]), 4) for s in task.sphere_lst]
                row = {
                    "episode": ep_idx,
                    "seed": ep_seed,
                    "used_handoff": used_handoff,
                    "task_success": task_success,
                    "controller_ok": overall_ok,
                    "failed_stage": failed_stage,
                    "failure_reason": failure_reason,
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    "perception_audit": perc_audit,
                    "deskbin_final_xyz": deskbin_final_p,
                    "spheres_final_z": spheres_final_z,
                    "stages": all_stages,
                }
                (ep_dir / "result.json").write_text(json.dumps(row, indent=2))
                rows.append(row)
                print(
                    f"[dump_bin_bigbin] ep={ep_idx} seed={ep_seed} handoff={used_handoff} "
                    f"success={task_success} fail={failure_reason} deskbin_z={deskbin_final_p[2]}",
                    flush=True,
                )
            finally:
                try:
                    task.close_env()
                except Exception:
                    pass
    finally:
        os.chdir(old_cwd)

    ok_cnt = sum(1 for r in rows if r["task_success"])
    summary = {
        "task": "dump_bin_bigbin",
        "task_config": task_config_name,
        "episodes": len(rows),
        "successes": ok_cnt,
        "success_rate": ok_cnt / max(len(rows), 1),
        "results": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
