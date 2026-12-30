"""Unified Plan A perception pipeline: DINO+SAM -> 3D template verify/align -> generic depth fallback.

Non-invasive: reuses existing FrustumSelectionWorker, template matcher, and validators
without modifying any original files or touching global PERCEPTION_SPEC.
"""
from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.handover.initial_depth import split_depth_masks
from adapters.unified_perception import (
    _TEMPLATE_REC_CACHE,
    _load_demo_template_module,
    _parse_template_specs,
    estimate_object_z_yaw_adaptive,
    estimate_template_z_yaw_rotation,
    validate_pointcloud_against_template,
)
from adapters.unified_vision import RGBDFrame, TargetQuery, VisualHints

from .task_configs import TargetSpec, TaskPerceptionConfig

_CAPTURE_COUNTER = itertools.count(1)


@dataclass
class PlanATargetResult:
    """Localized 3D target returned by UnifiedPlanAPerception."""

    key: str
    points: np.ndarray
    center: np.ndarray
    bounds: np.ndarray
    pose: np.ndarray  # 4x4 world pose
    source: str  # dino_sam_template_verified | dino_sam_size_verified | depth_template_fallback | ...
    audit: dict[str, Any] = field(default_factory=dict)

    @property
    def half_height_m(self) -> float:
        if len(self.points) < 2:
            return 0.02
        lo_z, hi_z = np.quantile(self.points[:, 2], (0.02, 0.98))
        return float(max(0.5 * (hi_z - lo_z), 0.012))


@dataclass
class PlanASceneResult:
    """Complete scene perception result for a task."""

    task: str
    table_z: float
    targets: dict[str, PlanATargetResult]
    timings_s: dict[str, float]
    audit: dict[str, Any]


def _color_affinity(rgb_pixels: np.ndarray, color_name: str) -> float:
    """Simple general RGB channel-dominance score for common color hints."""
    if rgb_pixels.size == 0:
        return -1.0
    col = np.asarray(rgb_pixels, dtype=float)
    if col.max() > 1.5:
        col = col / 255.0
    mean = col.mean(axis=0)
    r, g, b = float(mean[0]), float(mean[1]), float(mean[2])
    c = color_name.lower().strip()
    if c == "red":
        return r - max(g, b)
    if c == "green":
        return g - max(r, b)
    if c == "blue":
        return b - max(r, g)
    if c == "yellow":
        return min(r, g) - b
    if c == "orange":
        return (0.7 * r + 0.3 * g) - b
    return 0.0


def _sample_rgb_for_world_points(
    pts_world: np.ndarray,
    rgb: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
) -> np.ndarray:
    """Project 3D world points into the RGB image and return sampled RGB pixels."""
    if pts_world.ndim != 2 or pts_world.shape[1] != 3 or len(pts_world) == 0:
        return np.empty((0, 3), dtype=float)
    ext = np.asarray(extrinsic, dtype=float)
    cam = pts_world @ ext[:3, :3].T + ext[:3, 3]
    valid_z = cam[:, 2] > 1e-4
    if not np.any(valid_z):
        return np.empty((0, 3), dtype=float)
    cam = cam[valid_z]
    proj = cam @ np.asarray(intrinsic, dtype=float).T
    u = np.round(proj[:, 0] / proj[:, 2]).astype(np.int64)
    v = np.round(proj[:, 1] / proj[:, 2]).astype(np.int64)
    h, w = rgb.shape[:2]
    in_bounds = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if not np.any(in_bounds):
        return np.empty((0, 3), dtype=float)
    return np.asarray(rgb[v[in_bounds], u[in_bounds], :3], dtype=float)


def _load_templates(template_spec: str | None, role_name: str, planar: bool = False) -> list[tuple[str, dict[str, Any]]]:
    if not template_spec:
        return []
    specs = _parse_template_specs(template_spec)
    if not specs:
        return []
    mod = _load_demo_template_module()
    tpls: list[tuple[str, dict[str, Any]]] = []
    for tpl_path, array_name in specs:
        cache_key = (str(tpl_path), array_name, bool(planar))
        if cache_key not in _TEMPLATE_REC_CACHE:
            rec = mod._template_record(role_name, tpl_path, array_name)
            if planar:
                rec = dict(rec)
                pts = np.asarray(rec["points"], dtype=float).copy()
                pts[:, 2] = 0.0
                ext = np.asarray(rec["extent_m"], dtype=float).copy()
                ext[2] = 1e-6
                rec["points"] = pts
                rec["extent_m"] = ext
            _TEMPLATE_REC_CACHE[cache_key] = rec
        tpls.append((array_name, _TEMPLATE_REC_CACHE[cache_key]))
    return tpls


def _match_against_templates(
    pts: np.ndarray,
    tpls: list[tuple[str, dict[str, Any]]],
    planar: bool = False,
) -> tuple[bool, float | None, str | None, str | None]:
    """Match a candidate point cloud against one or more demo templates.

    Returns (accepted, best_cost, best_template_name, last_reject_reason).
    """
    if not tpls or len(pts) < 15:
        return False, None, None, "no_templates_or_too_few_points"
    mod = _load_demo_template_module()
    match_pts = pts.copy() if planar else pts
    if planar:
        match_pts[:, 2] = 0.0

    shortlist = tpls
    if len(tpls) > 4:
        cand_ext = np.ptp(match_pts, axis=0)
        scored = []
        for arr_name, tpl in tpls:
            t_ext = np.asarray(tpl["extent_m"], dtype=float)
            pen = float(mod._shape_penalty(t_ext, cand_ext)) + 2.0 * abs(float(t_ext[2]) - float(cand_ext[2]))
            scored.append((pen, arr_name, tpl))
        scored.sort(key=lambda x: x[0])
        shortlist = [(a, t) for _, a, t in scored[:4]]

    best_cost: float | None = None
    best_name: str | None = None
    last_reason: str | None = None
    for arr_name, tpl in shortlist:
        try:
            res = mod._match(tpl, match_pts)
        except Exception as exc:
            last_reason = str(exc)
            continue
        if res.get("accepted"):
            c = float(res["cost"])
            if best_cost is None or c < best_cost:
                best_cost = c
                best_name = arr_name
        else:
            last_reason = str(res.get("reason"))
    return (best_cost is not None), best_cost, best_name, last_reason


def _compute_center(pts: np.ndarray, table_z: float, center_mode: str) -> np.ndarray:
    if center_mode == "top_plateau":
        z = pts[:, 2]
        z_hi = float(np.quantile(z, 0.96))
        top_band = pts[z >= z_hi - 0.008]
        if len(top_band) < 20:
            top_band = pts[z >= float(np.quantile(z, 0.75))]
        lo, hi = np.quantile(top_band, [0.05, 0.95], axis=0)
        pan_z = max(float(np.median(top_band[:, 2])), float(table_z) + 0.012)
        return np.array([0.5 * float(lo[0] + hi[0]), 0.5 * float(lo[1] + hi[1]), pan_z], dtype=float)
    if center_mode == "bbox_mid":
        lo, hi = np.quantile(pts, [0.02, 0.98], axis=0)
        bottom = max(float(lo[2]), float(table_z))
        top = max(float(hi[2]), bottom + 0.015)
        return np.array(
            [0.5 * float(lo[0] + hi[0]), 0.5 * float(lo[1] + hi[1]), 0.5 * (bottom + top)],
            dtype=float,
        )
    return np.median(pts, axis=0).astype(float)


def _compute_rotation(pts: np.ndarray, spec: TargetSpec) -> tuple[np.ndarray, dict[str, Any]]:
    mode = spec.yaw_mode
    if mode == "none" or not spec.template_spec:
        return np.eye(3, dtype=float), {"yaw_mode": mode, "yaw_deg": 0.0}
    if mode == "template_z_yaw":
        R, info = estimate_template_z_yaw_rotation(pts, spec.template_spec)
        if R is not None:
            return R, {"yaw_mode": mode, **info}
        return np.eye(3, dtype=float), {"yaw_mode": mode, "fallback_identity": True, **info}
    if mode == "adaptive_180":
        R, info = estimate_object_z_yaw_adaptive(pts, spec.template_spec, symmetric_180=True)
        return (R if R is not None else np.eye(3, dtype=float)), {"yaw_mode": mode, **info}
    if mode == "adaptive_360":
        R, info = estimate_object_z_yaw_adaptive(pts, spec.template_spec, symmetric_180=False)
        return (R if R is not None else np.eye(3, dtype=float)), {"yaw_mode": mode, **info}
    raise ValueError(f"Unknown yaw_mode: {mode}")


def _is_disjoint(pts: np.ndarray, existing: dict[str, PlanATargetResult], min_xy_sep_m: float = 0.03) -> bool:
    if not existing or len(pts) == 0:
        return True
    c_xy = np.median(pts[:, :2], axis=0)
    for other in existing.values():
        o_xy = np.median(other.points[:, :2], axis=0)
        if float(np.linalg.norm(c_xy - o_xy)) < min_xy_sep_m:
            return False
    return True


def _validate_candidate(
    pts: np.ndarray,
    spec: TargetSpec,
    table_z: float,
    ee_positions_world: list[np.ndarray] | None,
) -> tuple[bool, dict[str, Any]]:
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < spec.min_points:
        return False, {"reason": "too_few_points", "n_points": int(len(pts)) if pts.ndim >= 1 else 0}
    # Use the first template in template_spec for general size/extent sanity check
    first_tpl = spec.template_spec.split(",")[0].strip() if spec.template_spec else ""
    ok, info = validate_pointcloud_against_template(
        pts,
        first_tpl,
        ee_positions_world=ee_positions_world,
        table_height_m=table_z,
        min_points=spec.min_points,
    )
    # Planar/low targets (plates, pads, coasters) legitimately have small Z extent
    if not ok and (spec.planar or spec.low) and info.get("reason") == "flat_planar_patch":
        return True, {"reason": "ok_low_target", **info}
    return ok, info


class UnifiedPlanAPerception:
    """Single perception pipeline for all tasks: DINO+SAM -> 3D template verify -> depth fallback."""

    def __init__(self, worker: Any, output_dir: Path):
        self.worker = worker
        self.output = Path(output_dir).resolve()

    def _build_pixel_mask(
        self,
        spec: TargetSpec,
        world: np.ndarray,
        valid: np.ndarray,
        table_z: float,
        localized: dict[str, PlanATargetResult],
    ) -> np.ndarray | None:
        mask: np.ndarray | None = None
        if spec.workspace_bounds is not None:
            x0, x1, y0, y1, dz0, dz1 = spec.workspace_bounds
            mask = (
                valid
                & (world[:, :, 0] >= x0)
                & (world[:, :, 0] <= x1)
                & (world[:, :, 1] >= y0)
                & (world[:, :, 1] <= y1)
                & (world[:, :, 2] > table_z + dz0)
                & (world[:, :, 2] < table_z + dz1)
            )
        for prior_key in spec.exclude_prior_targets:
            if prior_key not in localized:
                continue
            p_pts = localized[prior_key].points
            if len(p_pts) < 5:
                continue
            lo, hi = np.quantile(p_pts[:, :2], [0.01, 0.99], axis=0)
            outside = (
                (world[:, :, 0] < lo[0] - 0.015)
                | (world[:, :, 0] > hi[0] + 0.015)
                | (world[:, :, 1] < lo[1] - 0.015)
                | (world[:, :, 1] > hi[1] + 0.015)
            )
            mask = outside if mask is None else (mask & outside)
        return mask

    def _query_dino_sam(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        intrinsic: np.ndarray,
        extrinsic: np.ndarray,
        spec: TargetSpec,
        pixel_mask: np.ndarray | None,
    ) -> tuple[Any, int | None]:
        q_rgb = np.asarray(rgb)[..., :3].astype(np.uint8)
        q_depth = np.asarray(depth, dtype=float)
        if pixel_mask is not None:
            q_rgb = np.where(pixel_mask[..., None], q_rgb, 0)
            q_depth = np.where(pixel_mask, q_depth, 0.0)
        index = next(_CAPTURE_COUNTER)
        frame = RGBDFrame(
            camera="head_camera",
            capture_id=f"plan_a_{index}_{spec.key}",
            rgb=q_rgb,
            depth=q_depth,
            intrinsic=np.asarray(intrinsic, dtype=float),
            world_to_camera=np.asarray(extrinsic, dtype=float),
            depth_unit="mm",
        )
        hints = VisualHints(**spec.hints) if spec.hints else None
        query = TargetQuery(
            key=spec.key,
            prompts=spec.prompts,
            attributes=("position", "bounds"),
            required=("position", "bounds"),
            hints=hints,
            cad=None,
        )
        scene = self.worker._worker.observe([frame], [query], episode_id=f"plan_a:{index}:{spec.key}")
        req_num = scene.audit.get("worker_request")
        return scene.targets.get(spec.key), req_num

    def _collect_vlm_candidates(
        self,
        target_obs: Any,
        req_num: int | None,
        spec: TargetSpec,
    ) -> tuple[list[tuple[str, np.ndarray]], np.ndarray | None]:
        """Return (list of (cand_name, points), primary_vlm_points_or_None)."""
        candidates: list[tuple[str, np.ndarray]] = []
        primary_pts: np.ndarray | None = None
        if target_obs is not None and getattr(target_obs, "required_available", False):
            p = np.asarray(target_obs.points, dtype=float)
            if p.ndim == 2 and p.shape[1] == 3 and len(p) >= spec.min_points:
                primary_pts = p
        if req_num is not None:
            pred_dir = Path(self.worker._worker.output) / f"request_{int(req_num):05d}" / "prediction"
            for cf in sorted(pred_dir.glob(f"{spec.key}_candidate_*.npz")):
                try:
                    with np.load(cf, allow_pickle=False) as raw:
                        if "points_world" in raw:
                            pts = np.asarray(raw["points_world"], dtype=float)
                            if pts.ndim == 2 and pts.shape[1] == 3 and len(pts) >= spec.min_points:
                                candidates.append((cf.name, pts))
                except Exception:
                    continue
        if primary_pts is not None and not candidates:
            candidates.append(("primary", primary_pts))
        return candidates, primary_pts

    def _depth_template_fallback(
        self,
        rgb: np.ndarray,
        world: np.ndarray,
        valid: np.ndarray,
        table_z: float,
        spec: TargetSpec,
        pixel_mask: np.ndarray | None,
        tpls: list[tuple[str, dict[str, Any]]],
        localized: dict[str, PlanATargetResult],
        disjoint: bool,
        ee_positions_world: list[np.ndarray] | None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Stage 3: generic depth-clustering + template (and optional color hint) fallback."""
        min_h = 0.001 if (spec.planar or spec.low) else 0.005
        fg = valid & (world[..., 2] > table_z + min_h)
        if pixel_mask is not None:
            fg = fg & pixel_mask
        masks = split_depth_masks(fg, world, minimum=max(15, spec.min_points))

        # Merge overlapping/very close masks
        merged: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for m in masks:
            pts = world[m]
            if len(pts) < spec.min_points:
                continue
            ctr = np.median(pts, axis=0)
            did_merge = False
            for idx, (mm, mpts, mctr) in enumerate(merged):
                ov = float(np.sum(m & mm)) / max(1, min(int(np.sum(m)), int(np.sum(mm))))
                if ov > 0.35 or float(np.linalg.norm(ctr[:2] - mctr[:2])) < 0.025:
                    cm = mm | m
                    cpts = world[cm]
                    merged[idx] = (cm, cpts, np.median(cpts, axis=0))
                    did_merge = True
                    break
            if not did_merge:
                merged.append((m, pts, ctr))

        colors = tuple((spec.hints or {}).get("colors") or ())
        scored_tpl: list[tuple[float, str, np.ndarray, float]] = []
        scored_color_only: list[tuple[float, np.ndarray]] = []
        rejected = 0

        for m, pts, _ in merged:
            if disjoint and not _is_disjoint(pts, localized):
                rejected += 1
                continue
            ok_val, _ = _validate_candidate(pts, spec, table_z, ee_positions_world)
            if not ok_val:
                rejected += 1
                continue
            color_score = 0.0
            if colors:
                color_score = max(_color_affinity(rgb[m], c) for c in colors)
                if color_score <= 0.02:
                    rejected += 1
                    continue
                scored_color_only.append((color_score, pts))
            if tpls:
                acc, cost, tname, _ = _match_against_templates(pts, tpls, planar=spec.planar)
                if acc and cost is not None:
                    # Combine template cost (lower is better) with color bonus if color-sensitive
                    eff_cost = float(cost) - 0.5 * color_score if colors else float(cost)
                    scored_tpl.append((eff_cost, str(tname), pts, float(cost)))

        if scored_tpl:
            scored_tpl.sort(key=lambda x: x[0])
            _, tname, best_pts, raw_cost = scored_tpl[0]
            return best_pts, {
                "fallback_used": True,
                "fallback_mode": "depth_template",
                "template": tname,
                "cost": round(raw_cost, 4),
                "depth_components": len(merged),
                "rejected": rejected,
            }
        if scored_color_only:
            scored_color_only.sort(key=lambda x: x[0], reverse=True)
            best_c, best_pts = scored_color_only[0]
            return best_pts, {
                "fallback_used": True,
                "fallback_mode": "depth_color_size",
                "color_score": round(best_c, 4),
                "depth_components": len(merged),
                "rejected": rejected,
            }
        return None, {
            "fallback_used": True,
            "fallback_mode": "failed",
            "depth_components": len(merged),
            "rejected": rejected,
        }

    def estimate_scene(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        intrinsic: np.ndarray,
        extrinsic: np.ndarray,
        config: TaskPerceptionConfig,
        *,
        ee_positions_world: list[np.ndarray] | None = None,
        save: bool = True,
    ) -> PlanASceneResult:
        """Run unified Plan A perception for all targets in ``config``."""
        t_start = time.perf_counter()
        rgb_arr = np.asarray(rgb)
        depth_arr = np.asarray(depth, dtype=float)
        if depth_arr.size and float(np.nanmax(depth_arr)) < 20.0:
            depth_arr = depth_arr * 1000.0
        intr = np.asarray(intrinsic, dtype=float)
        extr = np.asarray(extrinsic, dtype=float)

        world, valid = world_points_image(depth_arr, intr, extr)
        table_z = float(visual_table_height(world, valid))

        localized: dict[str, PlanATargetResult] = {}
        timings_s: dict[str, float] = {}
        scene_audit: dict[str, Any] = {
            "pipeline": "unified_plan_a",
            "task": config.task,
            "table_z_m": round(table_z, 5),
            "targets": {},
        }

        for spec in config.targets:
            t0 = time.perf_counter()
            pixel_mask = self._build_pixel_mask(spec, world, valid, table_z, localized)
            tpls = _load_templates(spec.template_spec, spec.key, planar=spec.planar)

            # Stage 1: DINO+SAM semantic/color segmentation
            target_obs, req_num = self._query_dino_sam(rgb_arr, depth_arr, intr, extr, spec, pixel_mask)
            vlm_cands, primary_pts = self._collect_vlm_candidates(target_obs, req_num, spec)

            # Stage 2: 3D physical validation + optional color check + template disambiguation
            colors = tuple((spec.hints or {}).get("colors") or ())
            tpl_accepted: list[tuple[float, float, str, str, np.ndarray]] = []
            primary_valid = False
            primary_val_info: dict[str, Any] = {}
            cand_logs: list[dict[str, Any]] = []

            if primary_pts is not None:
                p_disjoint = (not config.disjoint_targets) or _is_disjoint(primary_pts, localized)
                p_ok, primary_val_info = _validate_candidate(primary_pts, spec, table_z, ee_positions_world)
                p_color_ok = True
                if p_ok and colors:
                    p_pix = _sample_rgb_for_world_points(primary_pts, rgb_arr, intr, extr)
                    p_cscore = max(_color_affinity(p_pix, c) for c in colors)
                    primary_val_info["color_score"] = round(float(p_cscore), 4)
                    p_color_ok = p_cscore > 0.02
                primary_valid = bool(p_disjoint and p_ok and p_color_ok)

            for cand_idx, (cname, cpts) in enumerate(vlm_cands):
                if config.disjoint_targets and not _is_disjoint(cpts, localized):
                    cand_logs.append({"candidate": cname, "rejected": "overlaps_prior_target"})
                    continue
                ok_val, val_info = _validate_candidate(cpts, spec, table_z, ee_positions_world)
                if not ok_val:
                    cand_logs.append({"candidate": cname, "rejected": val_info.get("reason")})
                    continue
                color_score = 0.0
                if colors:
                    c_pix = _sample_rgb_for_world_points(cpts, rgb_arr, intr, extr)
                    color_score = max(_color_affinity(c_pix, c) for c in colors)
                    if color_score <= 0.02:
                        cand_logs.append({
                            "candidate": cname,
                            "rejected": "color_mismatch",
                            "color_score": round(float(color_score), 4),
                        })
                        continue
                if tpls:
                    acc, cost, tname, reason = _match_against_templates(cpts, tpls, planar=spec.planar)
                    entry: dict[str, Any] = {
                        "candidate": cname,
                        "template_accepted": acc,
                        "cost": (round(cost, 4) if cost is not None else None),
                        "template": tname,
                        "reason": reason,
                    }
                    if colors:
                        entry["color_score"] = round(float(color_score), 4)
                    cand_logs.append(entry)
                    if acc and cost is not None:
                        # Fuse 3D template cost with mild VLM semantic rank prior (0.015 per rank)
                        rank_penalty = 0.015 * float(cand_idx)
                        eff_cost = float(cost) + rank_penalty - (0.5 * color_score if colors else 0.0)
                        tpl_accepted.append((eff_cost, float(cost), cname, str(tname), cpts))
                else:
                    cand_logs.append({"candidate": cname, "validated": True})

            chosen_pts: np.ndarray | None = None
            source = ""
            t_audit: dict[str, Any] = {
                "vlm_status": (getattr(target_obs, "status", "none") if target_obs is not None else "none"),
                "vlm_candidates": len(vlm_cands),
                "candidate_logs": cand_logs,
            }

            if tpl_accepted:
                tpl_accepted.sort(key=lambda x: x[0])
                _, raw_cost, best_cname, best_tname, chosen_pts = tpl_accepted[0]
                source = "dino_sam_template_verified"
                t_audit.update(selected_candidate=best_cname, selected_template=best_tname, cost=round(raw_cost, 4))
            elif primary_valid and not spec.prefer_template_strict:
                chosen_pts = primary_pts
                source = "dino_sam_size_verified"
                t_audit["validation"] = primary_val_info
            elif config.allow_depth_fallback:
                # Stage 3: generic depth clustering + template fallback
                fb_pts, fb_info = self._depth_template_fallback(
                    rgb_arr, world, valid, table_z, spec, pixel_mask, tpls,
                    localized, config.disjoint_targets, ee_positions_world,
                )
                t_audit["fallback"] = fb_info
                if fb_pts is not None:
                    chosen_pts = fb_pts
                    source = "depth_template_fallback"
                elif primary_valid:
                    chosen_pts = primary_pts
                    source = "dino_sam_size_verified_after_fb"
                    t_audit["validation"] = primary_val_info

            if chosen_pts is None:
                scene_audit["targets"][spec.key] = {**t_audit, "source": "failed"}
                if save:
                    self._save_audit(rgb_arr, depth_arr, intr, extr, scene_audit)
                raise RuntimeError(f"UnifiedPlanA failed to localize '{spec.key}': {t_audit}")

            center = _compute_center(chosen_pts, table_z, spec.center_mode)
            rot, yaw_info = _compute_rotation(chosen_pts, spec)
            pose = np.eye(4, dtype=float)
            pose[:3, :3] = rot
            pose[:3, 3] = center
            bounds = np.quantile(chosen_pts, (0.01, 0.99), axis=0)

            t_audit.update(
                source=source,
                n_points=int(len(chosen_pts)),
                center_world=[round(float(v), 4) for v in center],
                yaw=yaw_info,
                elapsed_s=round(time.perf_counter() - t0, 3),
            )
            timings_s[spec.key] = round(time.perf_counter() - t0, 3)
            scene_audit["targets"][spec.key] = t_audit
            localized[spec.key] = PlanATargetResult(
                key=spec.key,
                points=chosen_pts,
                center=center,
                bounds=bounds,
                pose=pose,
                source=source,
                audit=t_audit,
            )

        timings_s["total"] = round(time.perf_counter() - t_start, 3)
        scene_audit["timings_s"] = timings_s
        if save:
            self._save_audit(rgb_arr, depth_arr, intr, extr, scene_audit)
        return PlanASceneResult(
            task=config.task,
            table_z=table_z,
            targets=localized,
            timings_s=timings_s,
            audit=scene_audit,
        )

    def _save_audit(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        intrinsic: np.ndarray,
        extrinsic: np.ndarray,
        audit: dict[str, Any],
    ) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.output / "rgbd.npz",
            rgb=rgb,
            depth=depth,
            intrinsic=intrinsic,
            world_to_camera=extrinsic,
        )
        (self.output / "plan_a_audit.json").write_text(
            json.dumps(audit, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
