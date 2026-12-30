"""Live RoboTwin runner for compiled place_burger_fries rules (zero CAD, zero object truth)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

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
from adapters.primitive_executors import RuntimeContext
from adapters.rule_compiler import CompiledRulePlan, CompiledStage
from adapters.rule_runtime import CompiledRuleRunner
from adapters.runtime_frame_calibration import FrameCalibration
from adapters.tabletop_template_matching import match_placement_scene
from adapters.unified_perception import (
    PERCEPTION_SPEC,
    UnifiedPerceptionWorker,
    UnifiedVisionPerception,
)
from adapters.visual_grasp import ObjectTruthTerminationGuard
from adapters.worldla import WorldLA

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_BURGER_FRIES_INSTRUCTION = "Place the hamburger and french fries on the tray."
DEFAULT_BURGER_FRIES_TEMPLATE = (
    ULA_ROOT / "derived/pointcloud_templates/place_burger_fries/template.npz"
)


def run_place_burger_fries_compiled_episodes(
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
    from envs.place_burger_fries import place_burger_fries  # noqa: PLC0415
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
        instruction=DEFAULT_BURGER_FRIES_INSTRUCTION,
        object_prompt="hamburger|burger",
        target_prompt="tray|plate|platter",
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
            task = place_burger_fries()
            while True:
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    break
                except UnStableError:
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
                    ctx.table_z = visual_table_height(world, valid)
                    matches = match_placement_scene("place_burger_fries", depth, intr, ext)
                    _h, w = rgb.shape[:2]

                    def estimate_target(key, perception, fallback_rgb, fallback_depth):
                        match = matches.get(key)
                        if match is None:
                            return perception.estimate(fallback_rgb, fallback_depth, intr, ext)
                        return perception.estimate(
                            rgb, depth, intr, ext, initial_targets={"object": match.as_observation("object")},
                        )

                    # 1. Full-frame tray localization
                    PERCEPTION_SPEC.update({
                        "object_prompt": "tray|plate|platter",
                        "support_prompt": None,
                        "object_cad": None,
                        "support_cad": None,
                        "object_hints": None,
                        "support_hints": None,
                        "object_template": f"{DEFAULT_BURGER_FRIES_TEMPLATE}#tray_points_world",
                        "support_template": None,
                    })
                    p_tr = UnifiedVisionPerception(ULA_ROOT, ep_dir / "perception_tray", worker=worker)
                    est_tr = estimate_target("tray", p_tr, rgb, depth)
                    tr_pts = np.asarray(est_tr.cup_points_world, dtype=float)
                    tr_xyz = np.median(tr_pts, axis=0) if len(tr_pts) else np.asarray(est_tr.cup_world_center, dtype=float)

                    # 2. Left-half ROI for hamburg (prevents cross-side confusion with right-side fries)
                    rgb_l, depth_l = rgb.copy(), depth.copy()
                    rgb_l[:, w // 2 :] = 0
                    depth_l[:, w // 2 :] = 0.0
                    PERCEPTION_SPEC.update({
                        "object_prompt": "hamburger|burger",
                        "support_prompt": None,
                        "object_template": f"{DEFAULT_BURGER_FRIES_TEMPLATE}#hamburg_points_world",
                        "support_template": None,
                    })
                    p1 = UnifiedVisionPerception(ULA_ROOT, ep_dir / "perception_hamburg", worker=worker)
                    est1 = estimate_target("hamburg", p1, rgb_l, depth_l)
                    hb_pts = np.asarray(est1.cup_points_world, dtype=float)
                    hb_xyz = np.median(hb_pts, axis=0) if len(hb_pts) else np.asarray(est1.cup_world_center, dtype=float)

                    # 3. Right-half ROI for frenchfries (prevents cross-side confusion with left-side hamburg)
                    rgb_r, depth_r = rgb.copy(), depth.copy()
                    rgb_r[:, : w // 2] = 0
                    depth_r[:, : w // 2] = 0.0
                    PERCEPTION_SPEC.update({
                        "object_prompt": "french fries|fries",
                        "support_prompt": None,
                        "object_template": f"{DEFAULT_BURGER_FRIES_TEMPLATE}#frenchfries_points_world",
                        "support_template": None,
                    })
                    p2 = UnifiedVisionPerception(ULA_ROOT, ep_dir / "perception_fries", worker=worker)
                    est2 = estimate_target("frenchfries", p2, rgb_r, depth_r)
                    ff_pts = np.asarray(est2.cup_points_world, dtype=float)
                    ff_xyz = np.median(ff_pts, axis=0) if len(ff_pts) else np.asarray(est2.cup_world_center, dtype=float)

                    T_hb = np.eye(4, dtype=float); T_hb[:3, 3] = hb_xyz
                    T_ff = np.eye(4, dtype=float); T_ff[:3, 3] = ff_xyz
                    T_tr = np.eye(4, dtype=float); T_tr[:3, 3] = tr_xyz
                    cloud_cache["hamburg"] = np.asarray(hb_pts, dtype=float)
                    cloud_cache["frenchfries"] = np.asarray(ff_pts, dtype=float)
                    cloud_cache["tray"] = np.asarray(tr_pts, dtype=float)
                    perception_cache["hamburg"] = T_hb
                    perception_cache["frenchfries"] = T_ff
                    perception_cache["tray"] = T_tr

                def perception_fn(entity_name: str, reason: str) -> np.ndarray | None:
                    _ensure_initial_perception()
                    return perception_cache.get(entity_name)

                def vla_fn(stage: CompiledStage, ctx: RuntimeContext) -> dict[str, Any]:
                    if stage.primitive == "grasp":
                        arm = stage.arm or "left"
                        policy.load()
                        with mod.policy_without_truth(policy):
                            res = _rollout_worldla_grasp(task, policy, arm, max_steps=pickup_steps)
                        att_mat = None
                        att_info = {}
                        obj_name = stage.object_name or ("hamburg" if arm == "left" else "frenchfries")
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
                    policy.load()
                    with mod.policy_without_truth(policy):
                        results = _rollout_worldla_grasp(
                            task, policy, "both", max_steps=pickup_steps, dual_independent=True,
                            initial_object_poses=visual_poses,
                        )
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

                row = {
                    "seed": int(ep_seed),
                    "controller_complete": bool(compiled_res.get("controller_complete")),
                    "task_success": eval_success,
                    "failure_stage": compiled_res.get("failure_stage", compiled_res.get("failed_stage")),
                    "failure_reason": compiled_res.get("failure_reason"),
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "final_evaluation": final_eval,
                }
                (ep_dir / "result.json").write_text(
                    json.dumps({"summary": row, "compiled_run": compiled_res}, indent=2)
                )
                rows.append(row)
                print(
                    f"[place_burger_fries ep={ep_idx} seed={ep_seed}] "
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
        "task": "place_burger_fries",
        "episodes": n,
        "task_success": succ,
        "controller_complete": ctrl,
        "success_rate": (succ / n) if n else 0.0,
        "rows": rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
