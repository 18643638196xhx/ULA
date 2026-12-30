"""Live RoboTwin runner for compiled place_bread_skillet rules (zero CAD, zero object truth)."""
from __future__ import annotations

from dataclasses import replace
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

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


def _swap_arm_name(s: str) -> str:
    if "left" in s:
        return s.replace("left", "right")
    if "right" in s:
        return s.replace("right", "left")
    return s


def _mirror_x_transform(mat):
    arr = np.asarray(mat, dtype=float).copy()
    M = np.diag([-1.0, 1.0, 1.0])
    S = np.diag([1.0, -1.0, 1.0])
    arr[:3, :3] = M @ arr[:3, :3] @ S
    arr[0, 3] = -arr[0, 3]
    return arr.tolist()
from adapters.rule_runtime import CompiledRuleRunner
from adapters.runtime_frame_calibration import FrameCalibration, pose_wxyz_to_matrix
from adapters.unified_perception import (
    PERCEPTION_SPEC,
    UnifiedPerceptionWorker,
    UnifiedVisionPerception,
    estimate_template_z_yaw_rotation,
)
from adapters.worldla import WorldLA

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_BREAD_SKILLET_INSTRUCTION = "Use one arm to lift and hold the skillet while the other arm places the bread into it."

def _fit_circle_center_xy(points: np.ndarray) -> tuple[np.ndarray | None, float, float]:
    """对锅沿点做最小二乘圆拟合，返回 (圆心xy, 半径, 残差)。"""
    p = np.asarray(points, dtype=float)
    if len(p) < 30:
        return None, 0.0, 0.0
    x, y = p[:, 0], p[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    b = x * x + y * y
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:
        return None, 0.0, 0.0
    cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
    r = float(np.sqrt(max(c + cx * cx + cy * cy, 0.0)))
    resid = float(np.mean(np.abs(np.hypot(x - cx, y - cy) - r)))
    return np.array([cx, cy]), r, resid

DEFAULT_BREAD_SKILLET_TEMPLATE = (
    ULA_ROOT / "derived/pointcloud_templates/place_bread_skillet/template.npz"
)



def _skillet_bowl_center_from_points(pts: np.ndarray) -> np.ndarray:
    """Estimate skillet bowl center from 3D surface points (rejects long handle via local XY density)."""
    arr = np.asarray(pts, dtype=float)
    if len(arr) < 15:
        return np.median(arr, axis=0)
    xy = arr[:, :2]
    sub = xy[::max(1, len(xy) // 400)]
    dists = np.linalg.norm(xy[:, None, :] - sub[None, :, :], axis=2)
    counts = (dists < 0.075).sum(axis=1)
    best_idx = int(np.argmax(counts))
    core = arr[dists[:, np.argmin(np.linalg.norm(sub - xy[best_idx], axis=1))] < 0.085] if len(sub) else arr
    if len(core) >= 15:
        return np.median(core, axis=0)
    return np.median(arr, axis=0)

def _mirror_dual_arm_plan(plan: CompiledRulePlan) -> CompiledRulePlan:
    """Mirror a dual-arm plan across X=0 (swap left/right arms and mirror transforms)."""
    mirrored_stages: list[CompiledStage] = []
    id_map = {st.stage_id: _swap_arm_name(st.stage_id) for st in plan.stages}
    for st in plan.stages:
        new_delta = None
        if st.motion_delta_xyz_m is not None:
            dx, dy, dz = st.motion_delta_xyz_m
            new_delta = (-float(dx), float(dy), float(dz))
        new_rels = {}
        for rel_k, rel in st.relations.items():
            if hasattr(rel, "T_reference_controlled") and rel.T_reference_controlled is not None:
                new_rels[rel_k] = replace(rel, reference=_swap_arm_name(rel.reference), controlled=_swap_arm_name(rel.controlled), T_reference_controlled=tuple(tuple(float(v) for v in row) for row in _mirror_x_transform(rel.T_reference_controlled)))
            else:
                new_rels[rel_k] = rel
        new_o2h = None
        if getattr(st, "T_object_to_hand", None) is not None:
            new_o2h = tuple(tuple(float(v) for v in row) for row in _mirror_x_transform(st.T_object_to_hand))
        new_st = replace(
            st,
            stage_id=id_map[st.stage_id],
            arm=_swap_arm_name(st.arm or ""),
            depends_on=tuple(id_map.get(dep, dep) for dep in st.depends_on),
            motion_delta_xyz_m=new_delta,
            relations=new_rels,
        )
        mirrored_stages.append(new_st)
    return replace(
        plan,
        active_arms=tuple(_swap_arm_name(a) for a in plan.active_arms),
        stages=tuple(mirrored_stages),
    )


def run_place_bread_skillet_compiled_episodes(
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
    from envs.place_bread_skillet import place_bread_skillet  # noqa: PLC0415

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
        instruction=DEFAULT_BREAD_SKILLET_INSTRUCTION,
        object_prompt="bread|toast|baguette|bun",
        target_prompt="skillet|frying pan|pan",
        max_vla_steps=max(400, pickup_steps + 200),
    )
    cfg = mod.task_config(fake_args)
    cfg["need_plan"] = True
    cfg["render_freq"] = 0
    cfg["save_data"] = False

    PERCEPTION_SPEC.update({
        "object_prompt": "bread|toast|baguette|bun",
        "support_prompt": "skillet|frying pan|pan",
        "object_cad": None,
        "support_cad": None,
        "object_hints": None,
        "support_hints": None,
        "object_template": f"{DEFAULT_BREAD_SKILLET_TEMPLATE}#bread_points_world",
        "support_template": f"{DEFAULT_BREAD_SKILLET_TEMPLATE}#skillet_points_world",
    })
    worker = UnifiedPerceptionWorker(ULA_ROOT, output_dir / "vision_worker")
    policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)

    from envs.utils.create_actor import UnStableError  # noqa: PLC0415

    rows: list[dict[str, Any]] = []
    next_seed = seed
    try:
        for ep_idx in range(episodes):
            ep_seed = next_seed
            next_seed += 1
            ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            task = place_bread_skillet()
            while True:
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    break
                except UnStableError:
                    ep_seed = next_seed
                    next_seed += 1
            try:
                task.step_lim = max(450, pickup_steps + 240)
                if not task.get_instruction():
                    task.set_instruction(fake_args.instruction)

                PERCEPTION_SPEC.update({
                    "object_prompt": "bread|toast|baguette|bun",
                    "support_prompt": "skillet|frying pan|pan",
                    "object_cad": None,
                    "support_cad": None,
                    "object_hints": None,
                    "support_hints": None,
                    "object_template": f"{DEFAULT_BREAD_SKILLET_TEMPLATE}#bread_points_world",
                    "support_template": f"{DEFAULT_BREAD_SKILLET_TEMPLATE}#skillet_points_world",
                })
                perception_cache: dict[str, np.ndarray] = {}
                perception_meta: dict[str, Any] = {}
                perception = UnifiedVisionPerception(ULA_ROOT, ep_dir / "perception", worker=worker)
                runtime_state: dict[str, Any] = {"skillet_arm": "left", "bread_arm": "right"}
                robot_backend = RoboTwinRobotBackend(task)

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

                    bread_pts = np.asarray(est.cup_points_world, dtype=float)
                    skillet_pts = np.asarray(est.coaster_points_world, dtype=float)
                    bread_xyz = np.median(bread_pts, axis=0) if len(bread_pts) else np.asarray(est.cup_world_center, dtype=float)
                    skillet_xyz = np.median(skillet_pts, axis=0) if len(skillet_pts) else np.asarray(est.coaster_world_center, dtype=float)
                    # 锅是空心的：中位数会偏向可见侧。改用锅沿圆拟合求圆心。
                    circle_info = {}
                    if len(skillet_pts) >= 60:
                        _zmax = float(skillet_pts[:, 2].max())
                        _rim = skillet_pts[skillet_pts[:, 2] >= _zmax - 0.02]
                        _c, _r, _res = _fit_circle_center_xy(_rim)
                        if _c is not None and _res < 0.015 and 0.04 <= _r <= 0.15:
                            skillet_xyz = np.array([_c[0], _c[1], _zmax])
                            circle_info = {"radius_m": _r, "residual_m": _res, "source": "circle_fit"}
                        else:
                            circle_info = {"radius_m": _r, "residual_m": _res, "source": "median_fallback"}

                    T_bread = np.eye(4, dtype=float)
                    T_bread[:3, 3] = bread_xyz
                    # 示范端用的是多视角合并模板估的面包朝向，运行端必须用同一个模板估，
                    # 否则规则里的相对位姿会被按错误朝向套用。
                    bread_yaw_audit = {}
                    if len(bread_pts) >= 20:
                        _tpl_merged = (ULA_ROOT / "results/demo_multiview_template_place_bread_skillet_both_v1/merged_template.npz")
                        _spec = (f"{_tpl_merged}#bread_points_world" if _tpl_merged.is_file()
                                 else f"{DEFAULT_BREAD_SKILLET_TEMPLATE}#bread_points_world")
                        Rz_bread, bread_yaw_audit = estimate_template_z_yaw_rotation(bread_pts, _spec)
                        if Rz_bread is not None:
                            T_bread[:3, :3] = Rz_bread
                    T_skillet = np.eye(4, dtype=float)
                    T_skillet[:3, 3] = skillet_xyz
                    # 锅有把手，接近点离锅心 41cm，必须随锅的朝向旋转，
                    # 否则偏移会甩到错误方向（实测差 24cm 导致空抓）。
                    skillet_yaw_audit = {}
                    if len(skillet_pts) >= 20:
                        _tpl_sk = (ULA_ROOT / "results/demo_multiview_template_place_bread_skillet_both_v1/merged_template.npz")
                        _spec_sk = (f"{_tpl_sk}#skillet_points_world" if _tpl_sk.is_file()
                                    else f"{DEFAULT_BREAD_SKILLET_TEMPLATE}#skillet_points_world")
                        Rz_sk, skillet_yaw_audit = estimate_template_z_yaw_rotation(skillet_pts, _spec_sk)
                        if Rz_sk is not None:
                            T_skillet[:3, :3] = Rz_sk
                    perception_meta["bread_yaw"] = bread_yaw_audit
                    perception_meta["skillet_yaw"] = skillet_yaw_audit

                    perception_cache["bread"] = T_bread
                    perception_cache["skillet"] = T_skillet
                    perception_meta["skillet_init_z"] = float(skillet_xyz[2])
                    perception_meta["skillet_circle"] = circle_info

                def perception_fn(entity_name: str, reason: str) -> np.ndarray | None:
                    if entity_name == "workspace_origin":
                        return np.eye(4, dtype=float)
                    _ensure_initial_perception()
                    # When placing bread onto the lifted/held skillet, re-observe live skillet
                    # via UnifiedVisionPerception (fallback to EE attachment) and keep I_3 orientation
                    # so placement stays naturally vertical without IK distortion.
                    if entity_name == "skillet" and ("place" in reason or "support" in reason or "goal" in reason or (runtime_state.get("ctx") is not None and runtime_state["ctx"].attachments.get(runtime_state["skillet_arm"]) is not None and "postgrasp" not in reason and "held_transport" not in reason)):
                        if "skillet_live" in perception_cache:
                            return perception_cache["skillet_live"]
                        T_sk_now = np.eye(4, dtype=float)
                        live_ok = False
                        try:
                            obs_live = task.get_obs()
                            cam_live = obs_live["observation"]["head_camera"]
                            rgb_l = np.asarray(cam_live["rgb"])
                            depth_l = np.asarray(cam_live["depth"], dtype=float)
                            if depth_l.size and float(np.nanmax(depth_l)) < 20.0:
                                depth_l = depth_l * 1000.0
                            intr_l = np.asarray(cam_live["intrinsic_cv"], dtype=float)
                            ext_l = np.asarray(cam_live["extrinsic_cv"], dtype=float)
                            PERCEPTION_SPEC.update({
                                "object_prompt": "skillet",
                                "support_prompt": None,
                                "object_template": f"{DEFAULT_BREAD_SKILLET_TEMPLATE}#skillet_points_world",
                                "support_template": None,
                            })
                            live_perc = UnifiedVisionPerception(ULA_ROOT, ep_dir / "perception_skillet_live", worker=worker)
                            est_live = live_perc.estimate(rgb_l, depth_l, intr_l, ext_l)
                            sk_pts_live = np.asarray(est_live.cup_points_world, dtype=float)
                            if len(sk_pts_live) >= 15:
                                T_sk_now[:3, 3] = _skillet_bowl_center_from_points(sk_pts_live)
                                live_ok = True
                                perception_meta["skillet_live_source"] = f"vision:{len(sk_pts_live)}pts"
                        except Exception as exc:
                            perception_meta["skillet_live_vision_err"] = str(exc)
                        if not live_ok:
                            ctx_ref = runtime_state.get("ctx")
                            sk_arm = runtime_state["skillet_arm"]
                            if ctx_ref is not None and ctx_ref.attachments.get(sk_arm) is not None:
                                T_ee_now = pose_wxyz_to_matrix(robot_backend.get_arm_pose(sk_arm))
                                T_sk_att = T_ee_now @ np.asarray(ctx_ref.attachments[sk_arm], dtype=float)
                                T_sk_now[:3, 3] = T_sk_att[:3, 3]
                                perception_meta["skillet_live_source"] = "ee_attachment"
                        perception_cache["skillet_live"] = T_sk_now
                        return T_sk_now
                    return perception_cache.get(entity_name)

                def vla_fn(stage: CompiledStage, ctx: RuntimeContext) -> dict[str, Any]:
                    if stage.primitive == "grasp":
                        arm = stage.arm or "left"
                        policy.load()
                        with mod.policy_without_truth(policy):
                            # 夹爪"受阻"判据：开口必须已经收小才可能是真抓住。
                            # 默认上限 0.90 会把"全开卡住"误判为抓取成功（实测 0.405 被误判）。
                            res = _rollout_worldla_grasp(
                                task, policy, arm, max_steps=pickup_steps,
                                maximum_blocked_opening=0.20,
                            )
                        att_mat = None
                        att_info = {}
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
                                f"{obj_name}_grasp_not_confirmed:cmd={res['final_gripper_cmd']:.3f};"
                                f"open={res['final_measured_opening']:.3f}"
                            )
                        return res
                    return {"success": False, "reason": f"unsupported_vla_primitive:{stage.primitive}"}

                # 标准双规则范式：锅在哪一侧，就用哪一侧示范提取出的规则。
                # 不再做矩阵镜像——镜像会把"锅在右"的抓取位姿算歪。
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
                runtime_state["rule_source"] = ("right_rule" if skillet_x > 0.0 and right_plan is not None
                                                else "main_rule")

                ctx = RuntimeContext(
                    # 关掉接近阶段的 yaw 对称搜索：它会挑 0/90/180/270 里"可达"的一个，
                    # 抓到锅沿时朝向会翻转 180°，手指落在锅沿外侧导致空合。
                    enable_approach_yaw_symmetry=False,
                    robot_backend=robot_backend,
                    calibration=calibration,
                    perception_fn=perception_fn,
                    vla_fn=vla_fn,
                    pos_tol_m=0.03,
                    rot_tol_deg=20.0,
                    uses_object_truth=False,
                )
                runtime_state["ctx"] = ctx
                runner = CompiledRuleRunner(active_plan, ctx)
                with mod.policy_without_truth(policy):
                    compiled_res = runner.run()

                task.get_obs()
                eval_success = bool(task.check_success())
                try:
                    bread_pose = np.asarray(task.bread.get_pose().p, dtype=float)
                    skillet_fp = np.asarray(task.skillet.get_functional_point(0), dtype=float)
                    xy_err = float(np.linalg.norm(bread_pose[:2] - skillet_fp[:2]))
                    final_eval = {
                        "bread_xyz": bread_pose.tolist(),
                        "skillet_fp_xyz": skillet_fp.tolist(),
                        "xy_error_m": xy_err,
                        "table_z_bias": float(getattr(task, "table_z_bias", 0.0)),
                        # 诊断：三种锅心估计 vs 真实值（不参与控制）
                        "_diag_skillet_truth": [float(v) for v in np.asarray(task.skillet.get_pose().p)],
                        "_diag_skillet_median": np.median(skillet_pts, axis=0).tolist(),
                        "_diag_skillet_bbox": ((skillet_pts.min(0) + skillet_pts.max(0)) / 2).tolist(),
                        "_diag_skillet_top": skillet_pts[skillet_pts[:, 2] >= skillet_pts[:, 2].max() - 0.02][:, :3].mean(0).tolist(),
                    }
                except Exception as exc:
                    final_eval = {"eval_error": str(exc)}

                row = {
                    "seed": int(ep_seed),
                    "skillet_arm": runtime_state["skillet_arm"],
                    "bread_arm": runtime_state["bread_arm"],
                    "controller_complete": bool(compiled_res.get("success")),
                    "task_success": eval_success,
                    "failure_stage": compiled_res.get("failed_stage"),
                    "failure_reason": compiled_res.get("failure_reason"),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "perception_meta": perception_meta,
                    "final_evaluation": final_eval,
                }
                (ep_dir / "result.json").write_text(
                    json.dumps({"summary": row, "compiled_run": compiled_res}, indent=2)
                )
                rows.append(row)
                print(
                    f"[place_bread_skillet ep={ep_idx} seed={ep_seed}] "
                    f"success={eval_success} ctrl={row['controller_complete']} "
                    f"fail={row['failure_stage']} reason={row['failure_reason']}"
                )
            finally:
                try:
                    task.close_env(clear_cache=True)
                except Exception:
                    pass
    finally:
        worker.close()
        os.chdir(old_cwd)

    n = len(rows)
    succ = sum(1 for r in rows if r["task_success"])
    ctrl = sum(1 for r in rows if r["controller_complete"])
    summary = {
        "task": "place_bread_skillet",
        "episodes": n,
        "task_success": succ,
        "controller_complete": ctrl,
        "success_rate": (succ / n) if n else 0.0,
        "rows": rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
