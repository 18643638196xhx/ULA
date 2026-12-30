"""Compiled rule runtime scheduler, RoboTwin backend adapter, and stage audit."""
from __future__ import annotations

from dataclasses import asdict
import time
from typing import Any

import numpy as np

from adapters.primitive_executors import RuntimeContext, StageExecutionOutcome, execute_grasp_pair, execute_move_pair, execute_stage
from adapters.rule_compiler import CompiledRulePlan
from adapters.runtime_frame_calibration import pose_wxyz_to_matrix, rotation_error_deg


class RoboTwinRobotBackend:
    """Thin adapter exposing ``get_arm_pose``, ``move_to_pose``, and ``set_gripper``."""

    def __init__(self, task: Any):
        self.task = task

    def get_arm_pose(self, arm: str) -> list[float]:
        return [float(v) for v in self.task.get_arm_pose(arm)]

    def _move_with_mplib(self, arm: str, target_pose_wxyz: list[float]) -> bool:
        robot = getattr(self.task, "robot", None)
        if robot is None:
            return False
        planner = getattr(robot, f"{arm}_mplib_planner", None)
        entity = getattr(robot, f"{arm}_entity", None)
        if planner is None or entity is None:
            return False
        try:
            now_qpos = entity.get_qpos()
            trans_pose = robot._trans_from_gripper_to_endlink(list(target_pose_wxyz), arm_tag=arm)
            res = planner.plan_pose(now_qpos, trans_pose, arms_tag=arm, try_times=5, log=False)
            if not isinstance(res, dict) or res.get("status") != "Success":
                print(f"[backend] mplib plan_pose failed arm={arm} status={res.get('status') if isinstance(res, dict) else type(res).__name__}", flush=True)
                return False
            pos_traj = res.get("position")
            if pos_traj is None or len(pos_traj) == 0:
                return False
            vel_traj = res.get("velocity")
            n_j = len(robot.left_arm_joints if arm == "left" else robot.right_arm_joints)
            for idx, q in enumerate(pos_traj):
                v = vel_traj[idx] if (vel_traj is not None and idx < len(vel_traj)) else np.zeros(n_j, dtype=float)
                robot.set_arm_joints(q[:n_j], v[:n_j], arm_tag=arm)
                self.task.scene.step()
            print(f"[backend] mplib fallback succeeded arm={arm} steps={len(pos_traj)}", flush=True)
            return True
        except Exception as exc:
            print(f"[backend] mplib fallback err arm={arm}: {type(exc).__name__}: {exc}", flush=True)
            return False

    def move_to_pose(self, arm: str, target_pose_wxyz: list[float]) -> bool:
        from envs.utils import Action, ArmTag
        if hasattr(self.task, "plan_success"):
            self.task.plan_success = True
        arm_tag = ArmTag(arm)
        action = Action(arm_tag, "move", target_pose=list(target_pose_wxyz))
        moved = bool(self.task.move((arm_tag, [action])))
        if bool(moved and getattr(self.task, "plan_success", True)):
            return True
        return self._move_with_mplib(arm, target_pose_wxyz)

    def move_both_to_poses(
        self,
        left_pose_wxyz: list[float],
        right_pose_wxyz: list[float],
    ) -> bool:
        from envs.utils import Action, ArmTag
        if hasattr(self.task, "plan_success"):
            self.task.plan_success = True
        l_tag, r_tag = ArmTag("left"), ArmTag("right")
        l_act = Action(l_tag, "move", target_pose=list(left_pose_wxyz))
        r_act = Action(r_tag, "move", target_pose=list(right_pose_wxyz))
        moved = bool(self.task.move((l_tag, [l_act]), (r_tag, [r_act])))
        return bool(moved and getattr(self.task, "plan_success", True))

    def set_gripper(self, arm: str, open_value: float) -> bool:
        from envs.utils import ArmTag
        if hasattr(self.task, "plan_success"):
            self.task.plan_success = True
        arm_tag = ArmTag(arm)
        if float(open_value) >= 0.5:
            return bool(self.task.move(self.task.open_gripper(arm_tag, pos=float(open_value))))
        return bool(self.task.move(self.task.close_gripper(arm_tag, pos=float(open_value))))

    def settle_to_pose(
        self,
        arm: str,
        target_pose_wxyz: list[float],
        pos_tol_m: float,
        rot_tol_deg: float,
        *,
        max_steps: int = 60,
    ) -> dict[str, Any]:
        """Wait for simulated joint drives to converge after trajectory playback.

        RoboTwin's dense executor advances physics once per planned waypoint
        and returns immediately after the final drive target is written. The
        articulation can therefore still lag behind a valid planned endpoint.
        Real robots require the same measured-state arrival check.
        """
        target = pose_wxyz_to_matrix(target_pose_wxyz)
        last_pos_err = float("inf")
        last_rot_err = float("inf")
        for step in range(max_steps + 1):
            actual = pose_wxyz_to_matrix(self.get_arm_pose(arm))
            last_pos_err = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
            last_rot_err = float(rotation_error_deg(actual[:3, :3], target[:3, :3]))
            if last_pos_err <= pos_tol_m and last_rot_err <= rot_tol_deg:
                return {
                    "reached": True,
                    "steps": step,
                    "pos_err_m": last_pos_err,
                    "rot_err_deg": last_rot_err,
                }
            if step < max_steps:
                self.task.scene.step()
        return {
            "reached": False,
            "steps": max_steps,
            "pos_err_m": last_pos_err,
            "rot_err_deg": last_rot_err,
        }


class CompiledRuleRunner:
    """Executes a ``CompiledRulePlan`` stage-by-stage with structured auditing."""

    def __init__(self, plan: CompiledRulePlan, ctx: RuntimeContext, *, on_stage_end=None, stage_executor=execute_stage):
        self.plan = plan
        self.ctx = ctx
        self.on_stage_end = on_stage_end
        self.stage_executor = stage_executor

    def run(self) -> dict[str, Any]:
        started = time.perf_counter()
        completed: set[str] = set()
        stage_records: list[dict[str, Any]] = []
        failure_stage: str | None = None
        failure_reason: str | None = None

        for stage in self.plan.stages:
            if stage.stage_id in completed:
                continue
            unmet = [d for d in stage.depends_on if d not in completed]
            if unmet:
                failure_stage = stage.stage_id
                failure_reason = f"unmet_dependencies:{unmet}"
                stage_records.append({
                    "stage_id": stage.stage_id,
                    "primitive": stage.primitive,
                    "controller": stage.controller,
                    "executor": stage.executor,
                    "success": False,
                    "reason": failure_reason,
                    "duration_s": 0.0,
                    "details": {"unmet_dependencies": unmet},
                })
                break

            batch = (stage,)
            execute_pair = None
            # move 配对是纯传统控制，不依赖 VLA，所以不能因为缺 dual_vla_fn 就禁用；
            # grasp 配对才需要 dual_vla_fn。
            if self.stage_executor is execute_stage:
                ready = [candidate for candidate in self.plan.stages
                         if candidate.stage_id not in completed
                         and set(candidate.depends_on) <= completed]
                if len(ready) == 2 and {candidate.arm for candidate in ready} == {"left", "right"}:
                    left, right = sorted(ready, key=lambda candidate: candidate.arm)
                    # 双臂配对执行：两臂各自就绪时应同时运动。
                    # 同一物体的两端协作（如 grab_roller 左手抓 contacto_point0、右手抓 1）
                    # 也属于必须并行的情形，所以不再要求两侧物体名不同。
                    if left.object_name and right.object_name:
                        if all(c.primitive == "move" and c.role == "approach"
                               and c.controller == "traditional" and "approach" in c.relations for c in ready):
                            execute_pair = execute_move_pair
                        elif (self.ctx.dual_vla_fn is not None
                              and all(c.primitive == "grasp" and c.controller == "vla" for c in ready)):
                            execute_pair = execute_grasp_pair
                    if execute_pair is not None:
                        batch = (left, right)
            t0 = time.perf_counter()
            try:
                outcomes = (execute_pair(*batch, self.ctx) if execute_pair is not None
                            else (self.stage_executor(stage, self.ctx),))
            except Exception as exc:
                outcomes = tuple(StageExecutionOutcome(
                    item.stage_id, item.primitive, item.controller, item.executor,
                    False, f"exception:{type(exc).__name__}:{exc}",
                ) for item in batch)
            elapsed = time.perf_counter() - t0
            for item, outcome in zip(batch, outcomes):
                rec = asdict(outcome)
                rec["duration_s"] = round(elapsed, 4)
                stage_records.append(rec)
                if self.on_stage_end is not None:
                    try:
                        self.on_stage_end(item, outcome)
                    except Exception:
                        pass
                if outcome.success:
                    completed.add(item.stage_id)
                elif failure_stage is None:
                    failure_stage, failure_reason = item.stage_id, outcome.reason
            if failure_stage is not None:
                break

        return {
            "task": self.plan.task,
            "schema": self.plan.schema,
            "rule_source": self.plan.source_path,
            "control_uses_object_truth": self.ctx.uses_object_truth,
            "controller_complete": failure_stage is None,
            "failure_stage": failure_stage,
            "failure_reason": failure_reason,
            "completed_stages": len(completed),
            "total_stages": len(self.plan.stages),
            "duration_s": round(time.perf_counter() - started, 4),
            "stages": stage_records,
        }
