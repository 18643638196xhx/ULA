"""Live RoboTwin runner for compiled place_cans_plasticbox rules (zero CAD, zero object truth)."""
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
from adapters.primitive_executors import RuntimeContext, _move_arm_to_recorded_ee_goal
from adapters.rule_compiler import CompiledRulePlan, CompiledStage
from adapters.rule_runtime import CompiledRuleRunner
from adapters.runtime_frame_calibration import FrameCalibration
from adapters.unified_perception import (
    PERCEPTION_SPEC,
    UnifiedPerceptionWorker,
    UnifiedVisionPerception,
)
from adapters.visual_grasp import ObjectTruthTerminationGuard
from adapters.worldla import WorldLA

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_CANS_PLASTICBOX_INSTRUCTION = "Place the two cans into the plastic box."
DEFAULT_CANS_PLASTICBOX_TEMPLATE = (
    ULA_ROOT / "derived/pointcloud_templates/place_cans_plasticbox/template.npz"
)


def run_place_cans_plasticbox_compiled_episodes(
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
    from envs.place_cans_plasticbox import place_cans_plasticbox  # noqa: PLC0415
    from envs.utils.create_actor import UnStableError  # noqa: PLC0415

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
        instruction=DEFAULT_CANS_PLASTICBOX_INSTRUCTION,
        object_prompt="can|soda can|tin can|beverage can",
        target_prompt="plastic box|plasticbox|storage box|container",
        max_vla_steps=max(450, pickup_steps + 240),
    )
    cfg = mod.task_config(fake_args)
    cfg["need_plan"] = True
    cfg["render_freq"] = 0
    cfg["save_data"] = False

    worker = UnifiedPerceptionWorker(ULA_ROOT, output_dir / "vision_worker")
    policy = WorldLA(ULA_ROOT, worldla_model_dir, worldla_asset_checkpoint, chunk_steps=10)

    rows: list[dict[str, Any]] = []
    next_seed = seed
    try:
        for ep_idx in range(episodes):
            ep_seed = next_seed
            next_seed += 1
            ep_dir = output_dir / f"episode_{ep_idx:03d}_seed{ep_seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            while True:
                task = place_cans_plasticbox()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    break
                except Exception as exc:
                    if type(exc).__name__ != "UnStableError":
                        raise
                    try:
                        task.close_env()
                    except Exception:
                        pass
                    ep_seed = next_seed
                    next_seed += 1
            try:
                task.step_lim = max(500, pickup_steps * 2 + 200)
                if not task.get_instruction():
                    task.set_instruction(fake_args.instruction)

                video_proc = None
                if os.environ.get("ULA_VIDEO") == "1":
                    import subprocess

                    obs0 = task.get_obs()
                    frame = np.asarray(obs0["observation"]["head_camera"]["rgb"])
                    h, w = frame.shape[:2]
                    vid_dir = ep_dir / "video"
                    vid_dir.mkdir(parents=True, exist_ok=True)
                    vid_path = vid_dir / f"episode_{ep_idx:03d}_seed{ep_seed}.mp4"
                    video_proc = subprocess.Popen(
                        [
                            "ffmpeg", "-y", "-loglevel", "error",
                            "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{w}x{h}", "-r", "15", "-i", "-",
                            "-pix_fmt", "yuv420p", str(vid_path),
                        ],
                        stdin=subprocess.PIPE,
                    )
                    task.eval_video_path = None  # frames come from the render hook below
                    task._set_eval_video_ffmpeg(video_proc)

                    # Capture the whole episode (CuRobo moves included): every render
                    # pass writes one head-camera frame, throttled to ~15 fps.
                    orig_update = task._update_render
                    state = {"t": 0.0}

                    def _video_update(orig=orig_update, state=state):
                        orig()
                        try:
                            state["t"] = time.perf_counter()
                            task.cameras.update_picture()
                            frame_now = task.cameras.get_rgb()["head_camera"]["rgb"]
                            video_proc.stdin.write(np.asarray(frame_now, dtype=np.uint8).tobytes())
                        except Exception as exc:
                            if not state.get("warned"):
                                state["warned"] = True
                                print("[video] capture error:", exc, flush=True)

                    task._update_render = _video_update

                perception_cache: dict[str, np.ndarray] = {}
                cloud_cache: dict[str, np.ndarray] = {}
                table_z_cache: dict[str, float | None] = {"z": None}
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

                    world, valid = world_points_image(depth, intr, ext)
                    table_z_cache["z"] = visual_table_height(world, valid)
                    _h, w = rgb.shape[:2]

                    # 1. Full-frame plasticbox localization
                    PERCEPTION_SPEC.update({
                        "object_prompt": "plastic box|plasticbox|storage box|container",
                        "support_prompt": None,
                        "object_cad": None,
                        "support_cad": None,
                        "object_hints": None,
                        "support_hints": None,
                        "object_template": f"{DEFAULT_CANS_PLASTICBOX_TEMPLATE}#plasticbox_points_world",
                        "support_template": None,
                    })
                    p_tr = UnifiedVisionPerception(ULA_ROOT, ep_dir / "perception_plasticbox", worker=worker)
                    est_tr = p_tr.estimate(rgb, depth, intr, ext)
                    tr_pts = np.asarray(est_tr.cup_points_world, dtype=float)
                    tr_xyz = np.median(tr_pts, axis=0) if len(tr_pts) else np.asarray(est_tr.cup_world_center, dtype=float)
                    if len(tr_pts) >= 40:
                        tr_lo, tr_hi = np.quantile(tr_pts, [0.02, 0.98], axis=0)
                        box_lo = tr_lo[:2] - 0.018
                        box_hi = tr_hi[:2] + 0.018
                    else:
                        box_lo = tr_xyz[:2] - np.array([0.085, 0.105])
                        box_hi = tr_xyz[:2] + np.array([0.085, 0.105])

                    table_z = float(table_z_cache["z"]) if table_z_cache["z"] is not None else float(tr_xyz[2] - 0.02)
                    above_table = valid & (world[:, :, 2] > table_z + 0.005) & (world[:, :, 2] < table_z + 0.22)
                    outside_box = (
                        (world[:, :, 0] < box_lo[0])
                        | (world[:, :, 0] > box_hi[0])
                        | (world[:, :, 1] < box_lo[1])
                        | (world[:, :, 1] > box_hi[1])
                    )

                    def _localize_side_can(side_mask: np.ndarray, label: str, tpl_key: str) -> tuple[np.ndarray, np.ndarray]:
                        rgb_m = np.where(side_mask[..., None], rgb, 0)
                        depth_m = np.where(side_mask, depth, 0.0)
                        pts = np.empty((0, 3), dtype=float)
                        try:
                            PERCEPTION_SPEC.update({
                                "object_prompt": "can|soda can|tin can|beverage can",
                                "support_prompt": None,
                                "object_template": f"{DEFAULT_CANS_PLASTICBOX_TEMPLATE}#{tpl_key}",
                                "support_template": None,
                            })
                            est = UnifiedVisionPerception(ULA_ROOT, ep_dir / label, worker=worker).estimate(
                                rgb_m, depth_m, intr, ext
                            )
                            pts = np.asarray(est.cup_points_world, dtype=float)
                        except Exception:
                            pts = np.empty((0, 3), dtype=float)
                        valid_can = False
                        if len(pts) >= 40:
                            ext_can = np.quantile(pts, 0.98, axis=0) - np.quantile(pts, 0.02, axis=0)
                            if max(float(ext_can[0]), float(ext_can[1])) <= 0.10 and float(ext_can[2]) >= 0.035:
                                valid_can = True
                        if not valid_can:
                            clusters = []
                            for cm in split_depth_masks(side_mask, world, minimum=40, connection_m=0.016):
                                cpts = world[cm]
                                cext = np.quantile(cpts, 0.98, axis=0) - np.quantile(cpts, 0.02, axis=0)
                                if 0.018 <= min(float(cext[0]), float(cext[1])) and max(float(cext[0]), float(cext[1])) <= 0.105:
                                    clusters.append((len(cpts), cpts))
                            if clusters:
                                clusters.sort(key=lambda item: item[0], reverse=True)
                                pts = clusters[0][1]
                        xyz = np.median(pts, axis=0) if len(pts) else np.zeros(3, dtype=float)
                        return pts, np.asarray(xyz, dtype=float)

                    # 2. Left-side tabletop ROI outside plasticbox for object1
                    left_mask = above_table & outside_box & (world[:, :, 0] < tr_xyz[0] - 0.02)
                    hb_pts, hb_xyz = _localize_side_can(left_mask, "perception_object1", "object1_points_world")

                    # 3. Right-side tabletop ROI outside plasticbox for object2
                    right_mask = above_table & outside_box & (world[:, :, 0] > tr_xyz[0] + 0.02)
                    ff_pts, ff_xyz = _localize_side_can(right_mask, "perception_can", "object2_points_world")

                    T_hb = np.eye(4, dtype=float); T_hb[:3, 3] = hb_xyz
                    T_ff = np.eye(4, dtype=float); T_ff[:3, 3] = ff_xyz
                    T_tr = np.eye(4, dtype=float); T_tr[:3, 3] = tr_xyz
                    cloud_cache["object1"] = np.asarray(hb_pts, dtype=float)
                    cloud_cache["object2"] = np.asarray(ff_pts, dtype=float)
                    cloud_cache["plasticbox"] = np.asarray(tr_pts, dtype=float)
                    perception_cache["object1"] = T_hb
                    perception_cache["object2"] = T_ff
                    perception_cache["plasticbox"] = T_tr

                def perception_fn(entity_name: str, reason: str) -> np.ndarray | None:
                    _ensure_initial_perception()
                    if table_z_cache["z"] is not None:
                        ctx.table_z = table_z_cache["z"]
                        ctx.object_init_z_min["object1"] = table_z_cache["z"]
                        ctx.object_init_z_min["object2"] = table_z_cache["z"]
                    if "plasticbox" in cloud_cache and len(cloud_cache["plasticbox"]) >= 40:
                        # Interior floor height of the plastic box so place_descend never drives
                        # the can into the box floor/rim.
                        ctx.support_z_top["plasticbox"] = float(np.quantile(cloud_cache["plasticbox"][:, 2], 0.15))
                    return perception_cache.get(entity_name)

                def vla_fn(stage: CompiledStage, ctx: RuntimeContext) -> dict[str, Any]:
                    if stage.primitive == "grasp":
                        arm = stage.arm or "left"
                        policy.load()
                        with mod.policy_without_truth(policy):
                            res = _rollout_worldla_grasp(
                                task, policy, arm, max_steps=pickup_steps,
                                # 罐子直径约 5cm：夹住时开口本就在 0.4~0.6，
                                # 阈值保持默认 0.90（实测夹罐开口 0.49，收不到 0.25 以下）
                            )
                        att_mat = None
                        att_info = {}
                        obj_name = stage.object_name or ("object1" if arm == "left" else "object2")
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

                def dual_vla_fn(left: CompiledStage, right: CompiledStage, ctx: RuntimeContext):
                    stages = {"left": left, "right": right}
                    visual_poses = {
                        arm: ctx.observe_entity(stage.object_name, "dual_grasp_attachment", allow_cached=True)
                        for arm, stage in stages.items()
                    }
                    start_ee = {
                        arm: ctx.current_ee_matrix(arm).copy()
                        for arm in ("left", "right")
                    }
                    policy.load()
                    with mod.policy_without_truth(policy):
                        results = _rollout_worldla_grasp(
                            task, policy, "both", max_steps=pickup_steps, dual_independent=True,
                            initial_object_poses=visual_poses,
                        )
                    # If one arm succeeded and the other timed out, retry only the failed arm once.
                    for arm in ("left", "right"):
                        if results[arm].get("physical_grasp_confirmed"):
                            continue
                        ctx.robot_backend.set_gripper(arm, 1.0)
                        _move_arm_to_recorded_ee_goal(ctx, arm, start_ee[arm], label=f"{arm}_grasp_retry_reset")
                        if hasattr(policy, "reset"):
                            policy.reset()
                        task.step_lim = int(task.take_action_cnt) + max(400, pickup_steps + 200)
                        with mod.policy_without_truth(policy):
                            retry = _rollout_worldla_grasp(
                                task, policy, arm, max_steps=pickup_steps,
                            )
                        if retry.get("physical_grasp_confirmed"):
                            att_mat, att_info = _closure_attachment_for_arm(
                                visual_poses[arm], retry["commands"], arm
                            )
                            retry["closure_attachment"] = np.asarray(att_mat, dtype=float).tolist()
                            retry["closure_sample"] = {f"{arm}_ee_pose": att_info.get("closure_ee_pose")}
                            retry["retried_single_arm"] = True
                            results[arm] = retry
                    for arm, result in results.items():
                        confirmed = result["physical_grasp_confirmed"]
                        result["success"] = confirmed
                        if confirmed:
                            result["attachment"] = result["closure_attachment"]
                            result["attachment_source"] = "closure_attachment"
                            result["attachment_info"] = {
                                "closure_ee_pose": result["closure_sample"][f"{arm}_ee_pose"],
                            }
                        else:
                            result["reason"] = f"{stages[arm].object_name}_grasp_not_confirmed:{result['stop_reason']}"
                    return results

                try:
                    ctx = RuntimeContext(
                        robot_backend=robot_backend,
                        calibration=calibration,
                        perception_fn=perception_fn,
                        vla_fn=vla_fn,
                        dual_vla_fn=dual_vla_fn,
                        pos_tol_m=0.03,
                        rot_tol_deg=20.0,
                        preplace_lift_m=0.10,
                        place_release_clearance_m=0.020,
                        uses_object_truth=False,
                        object_cloud_fn=lambda name: cloud_cache.get(name),
                    )
                    runner = CompiledRuleRunner(plan, ctx)
                    with ObjectTruthTerminationGuard(task), mod.policy_without_truth(policy):
                        compiled_res = runner.run()
                except Exception as exc:
                    compiled_res = {
                        "success": False,
                        "failed_stage": "initial_perception",
                        "failure_reason": f"{type(exc).__name__}:{exc}",
                        "stages": [],
                    }

                task.get_obs()
                eval_success = bool(task.check_success())
                final_eval = {"official_task_success": eval_success}

                

                # 诊断：最终位置 vs 判定点（不参与控制）
                try:
                    _fp = [np.asarray(task.plasticbox.get_functional_point(i, "pose").p, float) for i in (0, 1)]
                    _o1 = np.asarray(task.object1.get_pose().p, float)
                    _o2 = np.asarray(task.object2.get_pose().p, float)
                    _diag = {"_diag_cans": {
                        "object1": _o1.tolist(), "object2": _o2.tolist(),
                        "fp0": _fp[0].tolist(), "fp1": _fp[1].tolist(),
                        "d1": [float(np.linalg.norm(_o1[:2] - f[:2])) for f in _fp],
                        "d2": [float(np.linalg.norm(_o2[:2] - f[:2])) for f in _fp],
                        "grippers": [bool(task.is_left_gripper_open()), bool(task.is_right_gripper_open())],
                    }}
                except Exception as _e:
                    _diag = {"_diag_cans": {"error": str(_e)[:80]}}
                row = {
                    "seed": int(ep_seed),
                    "controller_complete": bool(compiled_res.get("controller_complete")),
                    "task_success": eval_success,
                    "failure_stage": compiled_res.get("failure_stage", compiled_res.get("failed_stage")),
                    "failure_reason": compiled_res.get("failure_reason"),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "final_evaluation": final_eval,
                    **_diag,
                }
                (ep_dir / "result.json").write_text(
                    json.dumps({"summary": row, "compiled_run": compiled_res}, indent=2)
                )
                rows.append(row)
                print(
                    f"[place_cans_plasticbox ep={ep_idx} seed={ep_seed}] "
                    f"success={eval_success} ctrl={row['controller_complete']} "
                    f"fail={row['failure_stage']} eval={final_eval}"
                )
            finally:
                if video_proc is not None:
                    try:
                        task._del_eval_video_ffmpeg()
                    except Exception:
                        pass
                    video_proc = None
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
        "task": "place_cans_plasticbox",
        "episodes": n,
        "task_success": succ,
        "controller_complete": ctrl,
        "success_rate": (succ / n) if n else 0.0,
        "rows": rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
