"""Live RoboTwin runner for compiled blocks_ranking_size rules (zero CAD, zero object truth)."""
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
from adapters.tabletop_template_matching import TEMPLATE_ROOT, _template_record
from adapters.unified_perception import _load_demo_template_module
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
DEFAULT_BLOCKS_SIZE_INSTRUCTION = "Place the three blocks in order from largest to smallest from left to right."


def _estimate_size_blocks(
    rgb: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
) -> tuple[dict[str, np.ndarray], float, dict[str, Any]]:
    """Locate large_block, medium_block, small_block using demo_clean 3D pointcloud templates (zero CAD, zero truth)."""
    world, valid = world_points_image(depth, intrinsic, extrinsic)
    table_z = float(visual_table_height(world, valid))
    fg = valid & (world[..., 2] > table_z + 0.005)
    masks = split_depth_masks(fg, world)

    tpl_path = TEMPLATE_ROOT / "blocks_ranking_size" / "template.npz"
    matcher = _load_demo_template_module() if tpl_path.is_file() else None
    templates = (
        {
            "large_block": _template_record(tpl_path, "block1"),
            "medium_block": _template_record(tpl_path, "block2"),
            "small_block": _template_record(tpl_path, "block3"),
        }
        if matcher is not None
        else {}
    )

    cands = []
    for m in masks:
        pts = world[m]
        if len(pts) < 20:
            continue
        mn, mx = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
        ex, ey = float(mx[0] - mn[0]), float(mx[1] - mn[1])
        h = float(mx[2] - table_z)
        xy_max, xy_min = max(ex, ey), min(ex, ey)
        if not (0.025 <= h <= 0.085 and 0.025 <= xy_max <= 0.125):
            continue
        if xy_min / max(xy_max, 1e-6) < 0.45:
            continue
        if not (0.55 <= xy_max / max(h, 1e-6) <= 1.90):
            continue
        top_z = float(mx[2])
        top_mask_pts = pts[:, 2] >= top_z - 0.008
        top_frac = float(np.mean(top_mask_pts))
        if top_frac < 0.30:
            continue
        col = np.asarray(rgb[m], dtype=float)
        if col.max() > 1.5:
            col = col / 255.0
        col_std = float(np.mean(np.std(col[top_mask_pts], axis=0)))
        tpl_costs: dict[str, float] = {}
        for role, tpl in templates.items():
            # Coarse height gate before ICP so registration stays fast
            t_h = float(tpl["extent_m"][2])
            if abs(h - t_h) > 0.022:
                continue
            try:
                res = matcher._match(tpl, pts)
                if res.get("accepted"):
                    tpl_costs[role] = float(res["cost"])
            except Exception:
                pass
        top_pts = pts[top_mask_pts]
        top_xy = np.median(top_pts[:, :2], axis=0) if len(top_pts) >= 5 else np.median(pts[:, :2], axis=0)
        cands.append({
            "points": pts,
            "center": np.array([float(top_xy[0]), float(top_xy[1]), float(np.median(pts[:, 2]))], dtype=float),
            "extent": np.array([ex, ey, h], dtype=float),
            "height_m": h,
            "top_frac": top_frac,
            "col_std": col_std,
            "tpl_costs": tpl_costs,
        })

    if len(cands) < 3:
        raise RuntimeError(f"Expected >= 3 cube-like depth components, found {len(cands)}")

    roles = ("large_block", "medium_block", "small_block")
    # Keep top 8 candidates (preferring those with template matches & low color variance)
    cands.sort(key=lambda c: (0 if c["tpl_costs"] else 1, min(c["tpl_costs"].values(), default=1.0) + 2.0 * c["col_std"]))
    pool = cands[:8]

    # Optimal 1-to-1 assignment of (large_block, medium_block, small_block) to 3 distinct candidates
    best_perm = None
    best_score = float("inf")
    for perm in itertools.permutations(range(len(pool)), 3):
        c_l, c_m, c_s = pool[perm[0]], pool[perm[1]], pool[perm[2]]
        # Enforce descending height order
        if not (c_l["height_m"] > c_m["height_m"] > c_s["height_m"]):
            continue
        score = 0.0
        for role, c in zip(roles, (c_l, c_m, c_s)):
            icp_c = c["tpl_costs"].get(role, 0.35)
            score += icp_c + 2.5 * c["col_std"] + 0.6 * (1.0 - c["top_frac"])
        gap1 = c_l["height_m"] - c_m["height_m"]
        gap2 = c_m["height_m"] - c_s["height_m"]
        score += max(0.0, 0.006 - gap1) * 30.0 + max(0.0, 0.006 - gap2) * 30.0
        if score < best_score:
            best_score = score
            best_perm = perm

    if best_perm is None:
        pool.sort(key=lambda c: c["height_m"], reverse=True)
        selected = pool[:3]
    else:
        selected = [pool[i] for i in best_perm]

    slots = (("large_slot", -0.085), ("medium_slot", 0.0), ("small_slot", 0.085))
    slot_y = float(os.environ.get("ULA_BLOCKS_SLOT_Y", "-0.15"))
    poses: dict[str, np.ndarray] = {}
    audit: dict[str, Any] = {"table_z": table_z, "candidate_count": len(cands), "template_matching": bool(templates), "blocks": {}}

    for c, name, (slot_name, slot_x) in zip(selected, roles, slots):
        half_h = 0.5 * max(0.025, float(c["height_m"]))
        T = np.eye(4, dtype=float)
        T[:3, 3] = [float(c["center"][0]), float(c["center"][1]), table_z + half_h]
        poses[name] = T
        T_slot = np.eye(4, dtype=float)
        T_slot[:3, 3] = [slot_x, slot_y, table_z + half_h]
        poses[slot_name] = T_slot
        audit["blocks"][name] = {
            "center": [round(float(v), 4) for v in c["center"]],
            "extent": [round(float(v), 4) for v in c["extent"]],
            "height_m": round(float(c["height_m"]), 4),
            "top_frac": round(float(c["top_frac"]), 3),
            "col_std": round(float(c["col_std"]), 4),
            "tpl_cost": round(float(c["tpl_costs"][name]), 4) if name in c["tpl_costs"] else None,
            "point_count": int(len(c["points"])),
            "slot_xyz": [round(float(v), 4) for v in T_slot[:3, 3]],
        }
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


def run_blocks_ranking_size_compiled_episodes(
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
    from envs.blocks_ranking_size import blocks_ranking_size  # noqa: PLC0415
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
        instruction=DEFAULT_BLOCKS_SIZE_INSTRUCTION,
        object_prompt="large block|medium block|small block",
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
                task = blocks_ranking_size()
                try:
                    task.setup_demo(now_ep_num=ep_idx, seed=ep_seed, **cfg)
                    next_seed = ep_seed + 1
                    break
                except Exception as exc:  # 按类名判定，跨模块类对象可能不一致
                    if type(exc).__name__ != "UnStableError":
                        raise
                    print(f"[blocks_ranking_size] ep={ep_idx} seed={ep_seed} UnStableError ({exc})", flush=True)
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
                    poses, table_z, audit = _estimate_size_blocks(rgb, depth, intr, ext)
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
                                maximum_blocked_opening=0.93,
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
                        stop_r = res.get("stop_reason")
                        res["reason"] = f"{obj_name}_grasp_not_confirmed:{stop_r}"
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
                        # Follow demo order: small -> medium -> large
                        for block_name, slot_name in (
                            ("small_block", "small_slot"),
                            ("medium_block", "medium_slot"),
                            ("large_block", "large_slot"),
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
                                failed_stage = rr.get("failed_stage") or rr.get("failure_stage")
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
                elapsed_s = round(time.perf_counter() - t0, 2)
                row = {
                    "episode": ep_idx,
                    "seed": ep_seed,
                    "controller_complete": overall_ok,
                    "task_success": task_success,
                    "failed_stage": failed_stage,
                    "failure_reason": failure_reason,
                    "elapsed_s": elapsed_s,
                    "perception_audit": perc_audit,
                    "final_blocks_xyz": {
                        "large": [round(float(v), 4) for v in b1],
                        "medium": [round(float(v), 4) for v in b2],
                        "small": [round(float(v), 4) for v in b3],
                    },
                    "stages": all_stages,
                }
                (ep_dir / "result.json").write_text(json.dumps(row, indent=2, ensure_ascii=False))
                rows.append(row)
                print(f"[blocks_ranking_size] ep={ep_idx} seed={ep_seed} ctrl={overall_ok} ok={task_success} t={elapsed_s}s reason={failure_reason}", flush=True)
            finally:
                try:
                    task.close_env()
                except Exception:
                    pass
    finally:
        os.chdir(old_cwd)

    summary = {
        "task": "blocks_ranking_size",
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
