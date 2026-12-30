"""Live RoboTwin runner for compiled blocks_ranking_rgb rules (zero CAD, zero object truth)."""
from __future__ import annotations

import itertools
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
from adapters.rule_compiler import CompiledRulePlan, CompiledStage, remap_single_arm_plan
from adapters.rule_runtime import CompiledRuleRunner
from adapters.runtime_frame_calibration import FrameCalibration
from adapters.worldla import WorldLA

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
DEFAULT_BLOCKS_RANKING_INSTRUCTION = "Place the red, green, and blue blocks in order from left to right."


def _estimate_rgb_blocks(
    rgb: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
) -> tuple[dict[str, np.ndarray], float, dict[str, Any]]:
    """Locate red_block, green_block, blue_block from head_camera RGB-D without CAD or truth."""
    world, valid = world_points_image(depth, intrinsic, extrinsic)
    table_z = float(visual_table_height(world, valid))
    fg = valid & (world[..., 2] > table_z + 0.005)
    masks = split_depth_masks(fg, world)

    cands = []
    for m in masks:
        pts = world[m]
        if len(pts) < 15:
            continue
        ext_xyz = pts.max(axis=0) - pts.min(axis=0)
        if not (0.015 <= max(ext_xyz[0], ext_xyz[1]) <= 0.12 and 0.010 <= ext_xyz[2] <= 0.09):
            continue
        col = np.asarray(rgb[m], dtype=float)
        if col.max() > 1.5:
            col = col / 255.0
        mean_rgb = col.mean(axis=0)
        r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
        scores = (
            r - max(g, b),
            g - max(r, b),
            b - max(r, g),
        )
        cands.append({
            "points": pts,
            "center": np.median(pts, axis=0),
            "extent": ext_xyz,
            "mean_rgb": mean_rgb.tolist(),
            "scores": scores,
        })

    if len(cands) < 3:
        raise RuntimeError(f"Expected >= 3 block depth components, found {len(cands)}")

    best_perm = None
    best_total = -float("inf")
    for perm in itertools.permutations(range(len(cands)), 3):
        total = cands[perm[0]]["scores"][0] + cands[perm[1]]["scores"][1] + cands[perm[2]]["scores"][2]
        if total > best_total:
            best_total = total
            best_perm = perm

    assert best_perm is not None
    names = ("red_block", "green_block", "blue_block")
    poses: dict[str, np.ndarray] = {}
    audit: dict[str, Any] = {"table_z": table_z, "candidate_count": len(cands), "blocks": {}}
    half_heights = []
    for idx, name in zip(best_perm, names):
        c = cands[idx]
        T = np.eye(4, dtype=float)
        T[:3, 3] = c["center"]
        poses[name] = T
        half_heights.append(0.5 * max(0.02, float(c["points"][:, 2].max() - table_z)))
        audit["blocks"][name] = {
            "center": [round(float(v), 4) for v in c["center"]],
            "extent": [round(float(v), 4) for v in c["extent"]],
            "mean_rgb": [round(float(v), 3) for v in c["mean_rgb"]],
            "point_count": int(len(c["points"])),
        }

    half_h = float(np.median(half_heights))
    slot_y = float(os.environ.get("ULA_BLOCKS_SLOT_Y", "-0.15"))
    for slot_name, slot_x in (("red_slot", -0.085), ("green_slot", 0.0), ("blue_slot", 0.085)):
        T_slot = np.eye(4, dtype=float)
        T_slot[:3, 3] = [slot_x, slot_y, table_z + half_h]
        poses[slot_name] = T_slot
    audit["half_h"] = round(half_h, 4)
    audit["slot_y"] = slot_y
    return poses, table_z, audit


def _bind_block_plan(base_plan: CompiledRulePlan, arm: str, block_name: str, slot_name: str) -> CompiledRulePlan:
    arm_plan = base_plan if base_plan.active_arms == (arm,) else remap_single_arm_plan(base_plan, arm)
    new_stages = []
    for st in arm_plan.stages:
        new_rels = {}
        for rname, rel in (st.relations or {}).items():
            ref = rel.reference
            if ref == "block":
                ref = block_name
            elif ref == "slot":
                ref = slot_name
            new_rels[rname] = replace(rel, reference=ref)
        obj_n = block_name if st.object_name == "block" else st.object_name
        ref_n = slot_name if st.reference_name == "slot" else st.reference_name
        new_stages.append(replace(
            st,
            stage_id=f"{block_name}_{st.stage_id}",
            depends_on=tuple(f"{block_name}_{d}" for d in (st.depends_on or ())),
            object_name=obj_n,
            reference_name=ref_n,
            relations=new_rels,
        ))
    return replace(arm_plan, stages=tuple(new_stages))


def run_blocks_ranking_rgb_compiled_episodes(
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
        instruction=DEFAULT_BLOCKS_RANKING_INSTRUCTION,
        object_prompt="red block|green block|blue block",
        target_prompt=None,
        max_vla_steps=max(600, pickup_steps * 3 + 200),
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
                task = blocks_ranking_rgb()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:  # 按类名判定，避免跨模块类对象不一致
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(f"[blocks_ranking_rgb] ep={ep_idx} seed={ep_seed} UnStableError ({exc})", flush=True)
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
                    task.set_instruction(fake_args.instruction)

                perception_cache: dict[str, Any] = {}
                perc_audit: dict[str, Any] = {}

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
                    (ep_dir / "perception").mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(ep_dir / "perception" / "rgbd.npz", rgb=rgb, depth=depth, intrinsic=intr, world_to_camera=ext)
                    poses, table_z, audit = _estimate_rgb_blocks(rgb, depth, intr, ext)
                    perception_cache.update(poses)
                    perception_cache["_table_z"] = table_z
                    perc_audit.update(audit)
                    (ep_dir / "perception" / "blocks_audit.json").write_text(json.dumps(audit, indent=2))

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
                                minimum_blocked_opening=0.015,
                                abort_on_empty_close_steps=10,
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
                    att_mat = None
                    att_info = {}
                    if obj_name in perception_cache and res.get("commands") and res.get("physical_grasp_confirmed"):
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
                        res["reason"] = f"{obj_name}_grasp_not_confirmed:{res.get('stop_reason')}"
                    return res

                all_stages: list[dict[str, Any]] = []
                overall_ok = True
                failed_stage = None
                failure_reason = None

                with mod.ObjectTruthTerminationGuard(task):
                    mod.snapshot(task, ep_dir, "initial")
                    try:
                        _ensure_initial_perception()
                        backend = RoboTwinRobotBackend(task)
                        init_poses = {
                            "left": backend.get_arm_pose("left"),
                            "right": backend.get_arm_pose("right"),
                        }
                        last_arm: str | None = None
                        for block_name, slot_name in (
                            ("red_block", "red_slot"),
                            ("green_block", "green_slot"),
                            ("blue_block", "blue_slot"),
                        ):
                            bx = float(perception_cache[block_name][0, 3])
                            arm = "left" if bx < 0.0 else "right"
                            if last_arm is not None and last_arm != arm:
                                backend.move_to_pose(last_arm, init_poses[last_arm])
                                backend.settle_to_pose(last_arm, init_poses[last_arm], 0.02, 15.0, max_steps=40)
                            base_p = right_plan if (arm == "right" and right_plan is not None) else plan
                            ep_plan = _bind_block_plan(base_p, arm, block_name, slot_name)
                            table_z = float(perception_cache["_table_z"])
                            ctx = RuntimeContext(
                                robot_backend=backend,
                                calibration=calibration,
                                perception_fn=perception_fn,
                                vla_fn=vla_fn,
                                pos_tol_m=0.03,
                                rot_tol_deg=20.0,
                                preplace_lift_m=0.08,
                                retreat_lift_m=0.08,
                                place_release_clearance_m=0.006,
                                uses_object_truth=False,
                                object_init_z_min={block_name: table_z},
                                support_z_top={slot_name: table_z},
                            )
                            runner = CompiledRuleRunner(ep_plan, ctx)
                            rr = runner.run()
                            all_stages.extend(rr.get("stages", []))
                            last_arm = arm
                            rr_stages = rr.get("stages", [])
                            rr_ok = bool(
                                rr.get("ok")
                                or rr.get("success")
                                or rr.get("controller_complete")
                                or (len(rr_stages) > 0 and all(bool(s.get("success")) for s in rr_stages))
                            )
                            if not rr_ok:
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
                b1 = np.asarray(task.block1.get_pose().p, dtype=float)
                b2 = np.asarray(task.block2.get_pose().p, dtype=float)
                b3 = np.asarray(task.block3.get_pose().p, dtype=float)
                row = {
                    "episode": ep_idx,
                    "seed": ep_seed,
                    "controller_complete": overall_ok,
                    "task_success": task_success,
                    "failed_stage": failed_stage,
                    "failure_reason": failure_reason,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "perception_audit": perc_audit,
                    "final_blocks_xyz": {
                        "red": [round(float(v), 4) for v in b1],
                        "green": [round(float(v), 4) for v in b2],
                        "blue": [round(float(v), 4) for v in b3],
                    },
                    "stages": all_stages,
                }
                (ep_dir / "result.json").write_text(json.dumps(row, indent=2, ensure_ascii=False))
                rows.append(row)
                elapsed_s_val = row["elapsed_s"]
                print(f"[blocks_ranking_rgb] ep={ep_idx} seed={ep_seed} ctrl={overall_ok} ok={task_success} t={row['elapsed_s']}s reason={failure_reason}", flush=True)
            finally:
                try:
                    task.close_env()
                except Exception:
                    pass
    finally:
        os.chdir(old_cwd)

    summary = {
        "task": "blocks_ranking_rgb",
        "task_config": task_config_name,
        "episodes": len(rows),
        "controller_complete": sum(1 for r in rows if r["controller_complete"]),
        "task_success": sum(1 for r in rows if r["task_success"]),
        "success_rate": (sum(1 for r in rows if r["task_success"]) / len(rows)) if rows else 0.0,
        "rows": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
