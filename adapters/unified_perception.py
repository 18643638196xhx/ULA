"""Unified-vision-backed perception for the generic support-placement entry.

It presents the same small interface the adaptive placement already consumes
(``estimate`` -> object/support points and centres, ``reference_path`` ->
pre-grasp reference npz) but resolves the object and support through the
shared GroundingDINO + SAM + RGB-D pipeline using the task's own prompts.

``PERCEPTION_SPEC`` is set once by the unified entry before the base runner
constructs its perception objects.
"""

from dataclasses import dataclass
from pathlib import Path
import itertools
import json
import os

import numpy as np

from adapters.unified_vision import (
    CadLimits,
    RGBDFrame,
    TargetQuery,
    VisionConfig,
    VisualHints,
)
from adapters.frustum_selection_v1 import FrustumSelectionWorker


_CAPTURE_COUNTER = itertools.count(1)



_TEMPLATE_MOD_CACHE = {}
_TEMPLATE_REC_CACHE = {}


def _load_demo_template_module():
    if "mod" not in _TEMPLATE_MOD_CACHE:
        import importlib.util
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            "ula_demo_template_loc", root / "scripts/evaluate_demo_template_localization.py"
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        _TEMPLATE_MOD_CACHE["mod"] = mod
    return _TEMPLATE_MOD_CACHE["mod"]


def _parse_template_specs(template_spec: str) -> list[tuple[Path, str]]:
    specs: list[tuple[Path, str]] = []
    for item in str(template_spec).split(","):
        item = item.strip()
        if not item:
            continue
        path_text, sep, array_name = item.partition("#")
        array_name = array_name if sep else "points_world"
        tpl_path = Path(path_text).resolve()
        if tpl_path.is_file():
            specs.append((tpl_path, array_name))
    return specs


def _resolve_with_demo_template(worker_output: Path, request_num: int, target_key: str, template_spec: str):
    """Disambiguate multi-candidate unified vision output using clean-demo pointcloud template(s) (zero CAD)."""
    specs = _parse_template_specs(template_spec)
    if not specs:
        return None, {"template_error": f"missing_template:{template_spec}"}
    mod = _load_demo_template_module()
    tpls = []
    for tpl_path, array_name in specs:
        cache_key = (str(tpl_path), array_name)
        if cache_key not in _TEMPLATE_REC_CACHE:
            _TEMPLATE_REC_CACHE[cache_key] = mod._template_record(target_key, tpl_path, array_name)
        tpls.append((array_name, _TEMPLATE_REC_CACHE[cache_key]))

    pred_dir = Path(worker_output) / f"request_{int(request_num):05d}" / "prediction"
    cand_files = sorted(pred_dir.glob(f"{target_key}_candidate_*.npz"))
    if not cand_files:
        return None, {"template_error": f"no_candidates_in_{pred_dir}"}

    best = None
    scores = []
    for cf in cand_files:
        with np.load(cf, allow_pickle=False) as raw:
            if "points_world" not in raw:
                continue
            pts = np.asarray(raw["points_world"], dtype=float)
        cand_best = None
        last_reason = None
        shortlist = tpls
        if len(tpls) > 4:
            cand_ext = np.ptp(pts, axis=0)
            scored = []
            for arr_name, tpl in tpls:
                t_ext = np.asarray(tpl["extent_m"], dtype=float)
                pen = float(mod._shape_penalty(t_ext, cand_ext)) + 2.0 * abs(float(t_ext[2]) - float(cand_ext[2]))
                scored.append((pen, arr_name, tpl))
            scored.sort(key=lambda x: x[0])
            shortlist = [(a, t) for _, a, t in scored[:4]]
        for arr_name, tpl in shortlist:
            match = mod._match(tpl, pts)
            if match.get("accepted"):
                c = float(match["cost"])
                if cand_best is None or c < cand_best[0]:
                    cand_best = (c, arr_name, match)
            else:
                last_reason = match.get("reason")
        if cand_best is not None:
            cost, arr_name, match = cand_best
            scores.append({"candidate": cf.name, "accepted": True, "cost": cost, "template": arr_name, "reason": None})
            if best is None or cost < best[0]:
                best = (cost, cf.name, pts, match)
        else:
            scores.append({"candidate": cf.name, "accepted": False, "cost": None, "reason": last_reason})

    if best is None:
        return None, {"template_error": "no_accepted_candidate", "candidate_scores": scores}
    cost, name, pts, match = best
    return {
        "points": pts,
        "bounds_world": np.asarray(match["bounds_world"], dtype=float),
        "position_world": np.asarray(match["position_world"], dtype=float),
    }, {
        "template_disambiguated": True,
        "selected_candidate": name,
        "selected_cost": float(cost),
        "candidate_scores": scores,
        "uses_CAD": False,
    }



def estimate_template_pose(points_world: np.ndarray, template_spec: str) -> tuple[np.ndarray | None, dict]:
    """把示范点云模板配准到观测点云，返回完整 6-DoF 变换（模板→当前世界）。

    与 estimate_template_z_yaw_rotation 共用同一套配准与质量门控，
    区别是这里保留完整的旋转与平移，用于把整条示范轨迹映射到当前场景。
    """
    path_text, sep, array_name = str(template_spec).partition("#")
    array_name = array_name if sep else "points_world"
    tpl_path = Path(path_text).resolve()
    if not tpl_path.is_file():
        return None, {"pose_error": f"missing_template:{tpl_path}"}
    pts = np.asarray(points_world, dtype=float)
    if len(pts) < 20:
        return None, {"pose_error": "too_few_points"}
    mod = _load_demo_template_module()
    cache_key = (str(tpl_path), array_name)
    if cache_key not in _TEMPLATE_REC_CACHE:
        _TEMPLATE_REC_CACHE[cache_key] = mod._template_record("object", tpl_path, array_name)
    match = mod._match(_TEMPLATE_REC_CACHE[cache_key], pts)
    if not match.get("accepted") or "demo_template_to_current_world" not in match:
        return None, {"pose_accepted": False, "pose_reason": match.get("reason", "match_failed")}
    M = np.asarray(match["demo_template_to_current_world"], dtype=float)
    return M, {
        "pose_accepted": True,
        "match_cost": float(match.get("cost", 0.0)),
        "yaw_deg": round(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), 2),
        "translation": M[:3, 3].tolist(),
        "uses_CAD": False,
    }


def estimate_template_z_yaw_rotation(points_world: np.ndarray, template_spec: str) -> tuple[np.ndarray | None, dict]:
    """Estimate pure Z-axis rotation R_z(yaw) aligning a single clean-demo pointcloud template to observed points (zero CAD)."""
    specs = _parse_template_specs(template_spec)
    if not specs:
        return None, {"yaw_error": f"missing_template:{template_spec}"}
    pts = np.asarray(points_world, dtype=float)
    if len(pts) < 20:
        return None, {"yaw_error": "too_few_points"}
    mod = _load_demo_template_module()
    tpl, match = None, None
    for tpl_path, array_name in specs:
        cache_key = (str(tpl_path), array_name)
        if cache_key not in _TEMPLATE_REC_CACHE:
            _TEMPLATE_REC_CACHE[cache_key] = mod._template_record("object", tpl_path, array_name)
        t_cur = _TEMPLATE_REC_CACHE[cache_key]
        m_cur = mod._match(t_cur, pts)
        if m_cur.get("accepted") and "demo_template_to_current_world" in m_cur:
            if match is None or float(m_cur["cost"]) < float(match["cost"]):
                tpl, match = t_cur, m_cur
    if match is None:
        return None, {"yaw_accepted": False, "yaw_reason": "match_failed"}
    M = np.asarray(match["demo_template_to_current_world"], dtype=float)
    yaw_rad = float(np.arctan2(M[1, 0], M[0, 0]))

    def _oriented_major_axis_xy(p3d: np.ndarray) -> np.ndarray | None:
        arr = np.asarray(p3d, dtype=float)
        if len(arr) < 20:
            return None
        xy = arr[:, :2] - np.mean(arr[:, :2], axis=0)
        eigvals, eigvecs = np.linalg.eigh(np.cov(xy.T))
        if float(eigvals[1]) / max(float(eigvals[0]), 1e-9) < 1.8:
            return None
        axis = eigvecs[:, 1]
        perp = np.array([-axis[1], axis[0]], dtype=float)
        proj = xy @ axis
        qh, ql = np.quantile(proj, 0.7), np.quantile(proj, 0.3)
        hi_mask = proj >= qh
        lo_mask = proj <= ql
        if np.sum(hi_mask) < 5 or np.sum(lo_mask) < 5:
            return None
        spread_hi = float(np.std((xy @ perp)[hi_mask]) + np.std(arr[hi_mask, 2]))
        spread_lo = float(np.std((xy @ perp)[lo_mask]) + np.std(arr[lo_mask, 2]))
        if abs(spread_hi - spread_lo) < 0.0008:
            return None
        # Point major axis toward the thinner (neck/cap) end
        return axis if spread_hi < spread_lo else -axis

    disambiguated = False
    tpl_pts = tpl.get("points")
    if tpl_pts is not None:
        ax_tpl = _oriented_major_axis_xy(np.asarray(tpl_pts, dtype=float))
        ax_obs = _oriented_major_axis_xy(pts)
        if ax_tpl is not None and ax_obs is not None:
            c0, s0 = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
            rot_ax = np.array([c0 * ax_tpl[0] - s0 * ax_tpl[1], s0 * ax_tpl[0] + c0 * ax_tpl[1]], dtype=float)
            if float(np.dot(rot_ax, ax_obs)) < 0.0:
                yaw_rad = float((yaw_rad + np.pi + np.pi) % (2.0 * np.pi) - np.pi)
                disambiguated = True

    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return Rz, {
        "yaw_accepted": True,
        "yaw_deg": round(float(np.degrees(yaw_rad)), 2),
        "match_cost": float(match.get("cost", 0.0)),
        "yaw_disambiguated_by_asymmetry": disambiguated,
        "uses_CAD": False,
    }


PERCEPTION_SPEC = {
    "object_prompt": "cup",
    "support_prompt": "coaster",
    "object_cad": None,
    "support_cad": None,
}


@dataclass
class SupportPlacementEstimate:
    cup_points_world: np.ndarray
    cup_bounds_world: np.ndarray
    coaster_world_center: np.ndarray
    coaster_points_world: np.ndarray
    observation_audit: dict
    timings_s: dict
    object_pose_world: np.ndarray | None = None


class UnifiedPerceptionWorker:
    """Runtime wrapper for the original 50-scene frustum vision evaluator.

    Keep this configuration identical to ``replay_frustum_vision50.py``.  The
    runtime and replay then differ only in where the RGB-D frame comes from, not
    in candidate generation, CAD verification, or candidate selection.
    """

    def __init__(self, ula_root, output_dir, fp_iterations=5, *, backend=None, timeout_s=300, **kwargs):
        self.fp_iterations = fp_iterations
        # run_ula_task.sh has already selected the physical card through
        # CUDA_VISIBLE_DEVICES.  Passing gpu=0 here would overwrite GPU=1/2 in
        # parallel runs and send every worker back to physical card 0.
        requested_gpu = os.environ.get("ULA_GPU")
        self._worker = FrustumSelectionWorker(
            ula_root, output_dir,
            gpu=(int(requested_gpu) if requested_gpu not in (None, "") else None),
            config=VisionConfig(cad=CadLimits(max_models=256)), timeout_s=timeout_s,
        )

    def close(self):
        self._worker.close()

    def summary(self):
        return self._worker.summary()


class UnifiedVisionPerception:
    """``ExternalPerception``-compatible object/support perception."""

    def __init__(self, ula_root, output_dir, fp_iterations=5, *, worker):
        self.output = Path(output_dir).resolve()
        self.worker = worker
        self.reference_path = self.output / "estimate.npz"
        spec = PERCEPTION_SPEC

        def _hints(value):
            return VisualHints(**value) if value else None

        # Prompts may list alternatives separated by "|" — the archived 50-scene
        # evaluator used exactly these alternatives (e.g. "kitchen scale" and
        # "digital scale" for the electronic scale) and scored 72-82% on them.
        def _prompts(value):
            parts = [p.strip() for p in str(value).split("|") if p.strip()]
            return tuple(parts) or (str(value),)

        self.queries = [
            TargetQuery(key="object", prompts=_prompts(spec["object_prompt"]),
                        attributes=("position", "bounds"), required=("position", "bounds"),
                        hints=_hints(spec.get("object_hints")), cad=spec.get("object_cad")),
        ]
        if spec.get("support_prompt"):
            self.queries.append(
                TargetQuery(key="support", prompts=_prompts(spec["support_prompt"]),
                            attributes=("position", "bounds"), required=("position", "bounds"),
                            hints=_hints(spec.get("support_hints")), cad=spec.get("support_cad")))
        self._episode = 0

    def _observe(self, rgb, depth, intrinsic, world_to_camera, queries, label):
        """Run a bounded query set on one real RGB-D frame."""
        index = next(_CAPTURE_COUNTER)
        frame = RGBDFrame(
            camera=str(label), capture_id=f"perception_{index}",
            rgb=np.asarray(rgb)[..., :3].astype(np.uint8),
            depth=np.asarray(depth), intrinsic=np.asarray(intrinsic, float),
            world_to_camera=np.asarray(world_to_camera, float), depth_unit="mm",
        )
        return self.worker._worker.observe(
            [frame], queries, episode_id=f"perception:{index}:{label}")

    @staticmethod
    def _trim_surface(points):
        points = np.asarray(points, float)
        if len(points):
            z = points[:, 2]
            lo, hi = np.quantile(z, 0.02), np.quantile(z, 0.98)
            points = points[(z >= lo) & (z <= hi)]
        return points

    def estimate(self, rgb, depth, intrinsic, world_to_camera, *, initial_targets=None):
        self.output.mkdir(parents=True, exist_ok=True)
        initial_targets = initial_targets or {}
        queries = [query for query in self.queries if query.key not in initial_targets]
        targets = dict(initial_targets)
        req_num = None
        if queries:
            scene = self._observe(rgb, depth, intrinsic, world_to_camera, queries, "head_camera")
            targets.update({key: value for key, value in scene.targets.items() if key not in initial_targets})
            req_num = scene.audit.get("worker_request")
        obj = targets.get("object")
        sup = targets.get("support")
        if obj is None:
            raise RuntimeError("Unified vision returned no object target")
        tpl_audit = {}
        obj_tpl_res = None
        sup_tpl_res = None
        def _try_template_override(target_obj, role_name: str, spec_key: str):
            spec = PERCEPTION_SPEC.get(spec_key)
            if not spec or req_num is None or role_name in initial_targets:
                return None, None
            if not target_obj.required_available:
                res_t, info_t = _resolve_with_demo_template(
                    self.worker._worker.output, req_num, role_name, spec
                )
                return res_t, info_t
            # Even when VLM returned ok, check 3D extent/diameter & template match cost against all candidates
            if len(target_obj.points) < 10:
                return None, None
            try:
                _specs = _parse_template_specs(spec)
                if not _specs:
                    return None, None
                _mod = _load_demo_template_module()
                _pts = np.asarray(target_obj.points, dtype=float)
                _obs_ext = np.sort(_pts.max(axis=0) - _pts.min(axis=0))
                _obs_d = float(np.linalg.norm(_obs_ext))
                _size_bad = True
                _cur_ok = False
                _cur_cost = float("inf")
                for _tpl_p, _arr in _specs:
                    _ck = (str(_tpl_p), _arr)
                    if _ck not in _TEMPLATE_REC_CACHE:
                        _TEMPLATE_REC_CACHE[_ck] = _mod._template_record(role_name, _tpl_p, _arr)
                    _tpl = _TEMPLATE_REC_CACHE[_ck]
                    _raw_ext = _tpl.get("extent_m")
                    _tpl_ext = np.sort(np.asarray([0.0, 0.0, 0.0] if _raw_ext is None else _raw_ext, dtype=float))
                    _tpl_d = float(_tpl.get("diameter_m") or 0.0)
                    _sb = bool(_tpl_d > 0.02 and (_obs_d > 1.65 * _tpl_d or _obs_d < 0.45 * _tpl_d))
                    if not _sb and _tpl_ext.size == 3 and float(_tpl_ext[2]) > 0.02:
                        _ratios = _obs_ext / np.maximum(_tpl_ext, 0.012)
                        if float(_ratios.max()) > 1.85 or float(_ratios.min()) < 0.35:
                            _sb = True
                    if not _sb:
                        _size_bad = False
                    _cm = _mod._match(_tpl, _pts)
                    if bool(_cm.get("accepted")):
                        _cur_ok = True
                        _cur_cost = min(_cur_cost, float(_cm["cost"]))
                res_t, info_t = _resolve_with_demo_template(
                    self.worker._worker.output, req_num, role_name, spec
                )
                if res_t is not None:
                    _cand_cost = float(info_t.get("selected_cost", float("inf")))
                    if _size_bad or not _cur_ok or _cand_cost < 0.85 * _cur_cost:
                        info_t["override_reason"] = (
                            "size_mismatch" if _size_bad else ("cur_rejected" if not _cur_ok else "better_template_cost")
                        )
                        info_t["cur_accepted"] = _cur_ok
                        if _cur_ok:
                            info_t["cur_cost"] = _cur_cost
                        return res_t, info_t
            except Exception:
                pass
            return None, None

        obj_tpl_res, obj_tpl_info = _try_template_override(obj, "object", "object_template")
        if obj_tpl_info is not None:
            tpl_audit["object"] = obj_tpl_info
        if obj_tpl_res is None and not obj.required_available:
            raise RuntimeError(
                f"Unified vision could not localize the object: {obj.status}")

        if sup is not None:
            sup_tpl_res, sup_tpl_info = _try_template_override(sup, "support", "support_template")
            if sup_tpl_info is not None:
                tpl_audit["support"] = sup_tpl_info
            if sup_tpl_res is None and not sup.required_available:
                raise RuntimeError(
                    f"Unified vision could not localize the support: {sup.status}")

        if obj_tpl_res is not None:
            obj_points = np.asarray(obj_tpl_res["points"], float)
            obj_bounds = np.asarray(obj_tpl_res["bounds_world"], float)
            obj_pose = None
        else:
            obj_points = np.asarray(obj.points, float)
            obj_bounds = np.asarray(obj.geometry.get("bounds_world"), float)
            obj_pose_value = obj.geometry.get("full_object_pose_world")
            obj_pose = (None if obj_pose_value is None else np.asarray(obj_pose_value, float))

        if sup_tpl_res is not None:
            sup_points = np.asarray(sup_tpl_res["points"], float)
            sup_center = np.asarray(sup_tpl_res["position_world"], float)
        else:
            sup_points = (np.asarray(sup.points, float) if sup is not None else np.empty((0, 3)))
            sup_center = (np.asarray(sup.geometry.get("position_world"), float)
                          if sup is not None else np.zeros(3))
        # Geometry contract: the support point set is its measured top surface,
        # and the anchor height is the table (the support's lower edge), not its
        # mid-surface, so the object seats on the same plane the old perception used.
        if len(sup_points):
            sup_points = self._trim_surface(sup_points)
            table_height = float(np.quantile(sup_points[:, 2], 0.02))
            # Thick supports (scale ~4 cm, display stand more) must be addressed at
            # their TOP surface; the bounds centre sits inside them, which made every
            # placement plan infeasible or landed the object 18-76 cm away.
            top_z = float(np.quantile(sup_points[:, 2], 0.98))
            top = sup_points[sup_points[:, 2] >= top_z - 0.005]
            if len(top) >= 20:
                sup_center = np.array([float(np.median(top[:, 0])),
                                       float(np.median(top[:, 1])), top_z])
        else:
            table_height = float(np.min(obj_points[:, 2]))
        estimate = SupportPlacementEstimate(
            cup_points_world=obj_points,
            cup_bounds_world=obj_bounds,
            coaster_world_center=sup_center,
            coaster_points_world=sup_points,
            observation_audit=dict(
                table_height_m=table_height, source="unified_vision",
                object_status=obj.status,
                support_status=(sup.status if sup is not None else "not_requested"),
                template_disambiguation=tpl_audit,
                object_pose_source=("CAD_verified_RGBD" if obj_pose is not None
                                    else "visible_bounds_only")),
            timings_s=dict(),
            object_pose_world=obj_pose,
        )
        if initial_targets:
            estimate.observation_audit["initial_template_matches"] = {
                key: target.assignment["template_match"] for key, target in initial_targets.items()
            }
        self._save_head_estimate(estimate, rgb, depth, intrinsic, world_to_camera)
        return estimate

    def _save_head_estimate(self, estimate, rgb, depth, intrinsic, world_to_camera):
        self.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.output / "rgbd.npz", rgb=np.asarray(rgb), depth=np.asarray(depth),
            intrinsic=np.asarray(intrinsic), world_to_camera=np.asarray(world_to_camera))
        saved = dict(
            cup_points_world=estimate.cup_points_world,
            cup_bounds_world=estimate.cup_bounds_world,
            coaster_world_center=estimate.coaster_world_center,
            coaster_points_world=estimate.coaster_points_world,
            observation_audit_json=np.asarray(json.dumps(estimate.observation_audit)),
            timings_json=np.asarray(json.dumps(estimate.timings_s)))
        if estimate.object_pose_world is not None:
            saved["object_pose_world"] = estimate.object_pose_world
        np.savez(self.reference_path, **saved)

    def supplementary(self, camera, label, *, cup_only=True, refine_cup=False):
        """Wrist/close view used by the trial lift and reobservation.

        cup_only=True (wrist cameras, trial lift) must localize ONLY the held
        object: the wrist is close enough that the distant support is not in
        frame, and demanding it would abort the verification.  cup_only=False
        (head pre-approach reobservation) still asks for the full estimate.
        """
        if cup_only:
            return self.object_only(camera, label)
        return self.estimate(camera["rgb"], camera["depth"],
                             camera["intrinsic_cv"], camera["extrinsic_cv"])

    def object_only(self, camera, label="object_only"):
        """Localize only the manipulated object when its support is occluded."""
        scene = self._observe(
            camera["rgb"], camera["depth"], camera["intrinsic_cv"],
            camera["extrinsic_cv"], [self.queries[0]], label)
        obj = scene.targets.get("object")
        if obj is None or not obj.required_available:
            status = "not_returned" if obj is None else obj.status
            raise RuntimeError(f"Unified vision could not localize the object: {status}")
        points = np.asarray(obj.points, float)
        bounds = np.asarray(obj.geometry.get("bounds_world"), float)
        pose_value = obj.geometry.get("full_object_pose_world")
        pose = None if pose_value is None else np.asarray(pose_value, float)
        return SupportPlacementEstimate(
            cup_points_world=points,
            cup_bounds_world=bounds,
            coaster_world_center=np.full(3, np.nan),
            coaster_points_world=np.empty((0, 3)),
            observation_audit=dict(
                table_height_m=float(np.min(points[:, 2])), source="unified_vision_object_only",
                object_status=obj.status, support_status="not_requested", camera=str(label),
                object_pose_source=("CAD_verified_RGBD" if pose is not None
                                    else "visible_bounds_only")),
            timings_s=dict(),
            object_pose_world=pose,
        )

    def support_only(self, camera, label="support_only", *, initial_target=None, save=False):
        """Localize the support independently of the grasped object."""
        if len(self.queries) < 2:
            raise RuntimeError("This task has no support query")
        rgb, depth, intrinsic, extrinsic = (
            camera[key] for key in ("rgb", "depth", "intrinsic_cv", "extrinsic_cv")
        )
        if initial_target is None:
            scene = self._observe(rgb, depth, intrinsic, extrinsic, [self.queries[1]], label)
            sup = scene.targets.get("support")
        else:
            sup = initial_target
        if sup is None or not sup.required_available:
            status = "not_returned" if sup is None else sup.status
            raise RuntimeError(f"Unified vision could not localize the support: {status}")
        points = self._trim_surface(np.asarray(sup.points, float))
        estimate = SupportPlacementEstimate(
            cup_points_world=np.empty((0, 3)),
            cup_bounds_world=np.full((2, 3), np.nan),
            coaster_world_center=np.asarray(sup.geometry.get("position_world"), float),
            coaster_points_world=points,
            observation_audit=dict(
                table_height_m=float(np.quantile(points[:, 2], 0.02)),
                source="unified_vision_support_only", object_status="not_requested",
                support_status=sup.status, camera=str(label)),
            timings_s=dict(),
        )
        if initial_target is not None:
            estimate.observation_audit["initial_template_matches"] = {
                "support": sup.assignment["template_match"],
            }
        if save:
            self._save_head_estimate(estimate, rgb, depth, intrinsic, extrinsic)
        return estimate

    def placement_observation(self, task, arm):
        """Independently recover object and support from bounded real views.

        A failed joint object+support query no longer erases a valid target.  No
        camera motion is introduced; head, active wrist and peer wrist are the
        only finite candidates.
        """
        head = task.get_camera_observation("head_camera")
        attempts = []
        try:
            value = self.estimate(
                head["rgb"], head["depth"], head["intrinsic_cv"], head["extrinsic_cv"])
            value.observation_audit["placement_observation"] = dict(
                mode="joint_head_query", attempts=attempts)
            return value
        except (RuntimeError, ValueError) as error:
            attempts.append(dict(camera="head_camera", query="joint", error=str(error)))

        names = ("head_camera", f"{arm}_camera",
                 "right_camera" if str(arm) == "left" else "left_camera")
        obj = sup = None
        for name in names:
            camera = task.get_camera_observation(name)
            if obj is None:
                try:
                    obj = self.object_only(camera, f"placement_object_{name}")
                    attempts.append(dict(camera=name, query="object", accepted=True))
                except (RuntimeError, ValueError) as error:
                    attempts.append(dict(camera=name, query="object", error=str(error)))
            if sup is None:
                try:
                    sup = self.support_only(camera, f"placement_support_{name}")
                    attempts.append(dict(camera=name, query="support", accepted=True))
                except (RuntimeError, ValueError) as error:
                    attempts.append(dict(camera=name, query="support", error=str(error)))
            if obj is not None and sup is not None:
                break
        if obj is None:
            raise RuntimeError(f"No camera localized the manipulated object: {attempts}")
        if sup is None:
            raise RuntimeError(f"No camera localized the support target: {attempts}")
        audit = dict(obj.observation_audit)
        audit.update(
            table_height_m=sup.observation_audit["table_height_m"],
            support_status=sup.observation_audit["support_status"],
            placement_observation=dict(mode="independent_multicamera_queries", attempts=attempts),
        )
        return SupportPlacementEstimate(
            cup_points_world=obj.cup_points_world,
            cup_bounds_world=obj.cup_bounds_world,
            coaster_world_center=sup.coaster_world_center,
            coaster_points_world=sup.coaster_points_world,
            observation_audit=audit,
            timings_s=dict(),
            object_pose_world=obj.object_pose_world,
        )

    def capture_reference_view(self, camera, camera_name):
        directory = self.output / "reference_views"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{camera_name}.npz"
        np.savez_compressed(path, rgb=camera["rgb"], depth=camera["depth"],
                            intrinsic=camera["intrinsic_cv"], world_to_camera=camera["extrinsic_cv"])
        return path

    def select_reference(self, estimate):
        self.output.mkdir(parents=True, exist_ok=True)
        self.reference_path = self.output / "selected_reference.npz"
        saved = dict(
            cup_points_world=estimate.cup_points_world,
            cup_bounds_world=estimate.cup_bounds_world,
            coaster_world_center=estimate.coaster_world_center,
            coaster_points_world=getattr(estimate, "coaster_points_world", np.empty((0, 3))),
            observation_audit_json=np.asarray(json.dumps(estimate.observation_audit)),
            timings_json=np.asarray(json.dumps(estimate.timings_s)))
        if getattr(estimate, "object_pose_world", None) is not None:
            saved["object_pose_world"] = estimate.object_pose_world
        np.savez(self.reference_path, **saved)


def _pca_major_axis_angle_xy(points_world: np.ndarray) -> tuple[float, float]:
    """Return (major_axis_angle_rad, aspect_ratio) of a 3D pointcloud projected onto XY."""
    xy = np.asarray(points_world, dtype=float)[:, :2]
    xy = xy - xy.mean(axis=0, keepdims=True)
    cov = (xy.T @ xy) / max(len(xy), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # eigh returns ascending order: eigvals[1] >= eigvals[0]
    lam_max = max(float(eigvals[1]), 1e-12)
    lam_min = max(float(eigvals[0]), 1e-12)
    aspect = float(np.sqrt(lam_max / lam_min))
    v = eigvecs[:, 1]
    angle = float(np.arctan2(v[1], v[0]))
    return angle, aspect


def estimate_object_z_yaw_adaptive(
    points_world: np.ndarray,
    template_spec: str | None = None,
    *,
    symmetric_180: bool = False,
    aspect_ratio_thresh: float = 1.15,
) -> tuple[np.ndarray | None, dict]:
    """Symmetry-aware pure Z-yaw estimation (zero CAD, zero truth).

    - Radially symmetric objects (XY aspect_ratio < aspect_ratio_thresh, e.g. cups/cans):
      return identity I_3 to avoid random 360-deg wrist twisting.
    - 180-deg symmetric elongated / two-handled objects (symmetric_180=True, e.g. pots/rollers):
      align 2D PCA major axis directly to the template's 2D PCA major axis (wrapped to [-90, +90] deg).
    - Asymmetric elongated objects: fall back to full 360-deg template matching.
    """
    pts = np.asarray(points_world, dtype=float)
    if len(pts) < 20:
        return None, {"yaw_error": "too_few_points", "uses_CAD": False}
    cur_angle, aspect = _pca_major_axis_angle_xy(pts)
    if aspect < float(aspect_ratio_thresh):
        return np.eye(3, dtype=float), {
            "method": "radially_symmetric_skip",
            "yaw_accepted": True,
            "yaw_deg": 0.0,
            "aspect_ratio": round(aspect, 3),
            "uses_CAD": False,
        }
    if symmetric_180:
        tpl_angle = 0.0
        if template_spec:
            path_text, sep, array_name = str(template_spec).partition("#")
            array_name = array_name if sep else "points_world"
            tpl_path = Path(path_text).resolve()
            if tpl_path.is_file():
                with np.load(tpl_path, allow_pickle=False) as z:
                    if array_name in z.files:
                        tpl_angle, _ = _pca_major_axis_angle_xy(np.asarray(z[array_name], dtype=float))
        # Wrap delta yaw into [-pi/2, +pi/2] (shortest 180-deg-symmetric alignment)
        dyaw = float((cur_angle - tpl_angle + 0.5 * np.pi) % np.pi - 0.5 * np.pi)
        c, s = float(np.cos(dyaw)), float(np.sin(dyaw))
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        return Rz, {
            "method": "pca_axis_180",
            "yaw_accepted": True,
            "yaw_deg": round(float(np.degrees(dyaw)), 2),
            "aspect_ratio": round(aspect, 3),
            "uses_CAD": False,
        }
    if not template_spec:
        return np.eye(3, dtype=float), {
            "method": "no_template_identity",
            "yaw_accepted": True,
            "yaw_deg": 0.0,
            "aspect_ratio": round(aspect, 3),
            "uses_CAD": False,
        }
    return estimate_template_z_yaw_rotation(pts, template_spec)


def validate_pointcloud_against_template(
    points_world: np.ndarray,
    template_spec: str,
    *,
    ee_positions_world: list[np.ndarray] | None = None,
    min_ee_clearance_m: float = 0.09,
    table_height_m: float | None = None,
    min_points: int = 20,
) -> tuple[bool, dict]:
    """General, environment-independent candidate validation (zero hardcoded world heights, zero truth).

    Rejects:
      1) Sparse noise (< min_points)
      2) Robot self-detections near current proprioceptive EE positions
      3) Flat planar patches (e.g. bare table) or oversized background masks via 3D template extent ratio
      4) Floating detections far above the scene's auto-estimated support plane (if provided)
    """
    pts = np.asarray(points_world, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < min_points:
        return False, {"reason": "too_few_points", "n_points": int(len(pts)) if pts.ndim >= 1 else 0}
    med = np.median(pts, axis=0)
    if ee_positions_world:
        for ee_xyz in ee_positions_world:
            ee_arr = np.asarray(ee_xyz, dtype=float)[:3]
            dist = float(np.linalg.norm(med - ee_arr))
            if dist < min_ee_clearance_m:
                return False, {"reason": "near_robot_ee", "ee_dist_m": round(dist, 4)}
    cand_ext = np.percentile(pts, 95, axis=0) - np.percentile(pts, 5, axis=0)
    tpl_pts = None
    if template_spec and "#" in str(template_spec):
        tpl_file, tpl_key = str(template_spec).split("#", 1)
        if Path(tpl_file).is_file():
            with np.load(tpl_file, allow_pickle=True) as _td:
                if tpl_key in _td:
                    tpl_pts = np.asarray(_td[tpl_key], dtype=float)
    if tpl_pts is not None and len(tpl_pts) >= 20:
        tpl_ext = np.percentile(tpl_pts, 95, axis=0) - np.percentile(tpl_pts, 5, axis=0)
        min_z_ext = max(0.005, 0.25 * float(tpl_ext[2]))
        max_xy_ext = max(0.22, 3.8 * float(max(tpl_ext[0], tpl_ext[1])))
        max_z_ext = max(0.15, 4.0 * float(tpl_ext[2]))
        if float(cand_ext[2]) < min_z_ext:
            return False, {"reason": "flat_planar_patch", "cand_z_ext": round(float(cand_ext[2]), 4), "min_z_ext": round(min_z_ext, 4)}
        if float(max(cand_ext[0], cand_ext[1])) > max_xy_ext:
            return False, {"reason": "oversized_xy_mask", "cand_xy_max": round(float(max(cand_ext[0], cand_ext[1])), 4), "max_xy_ext": round(max_xy_ext, 4)}
        if float(cand_ext[2]) > max_z_ext:
            return False, {"reason": "oversized_z_mask", "cand_z_ext": round(float(cand_ext[2]), 4), "max_z_ext": round(max_z_ext, 4)}
        if table_height_m is not None:
            z_lo = float(np.percentile(pts[:, 2], 5))
            max_float_above = max(0.10, 4.0 * float(tpl_ext[2]))
            if z_lo > float(table_height_m) + max_float_above:
                return False, {"reason": "floating_above_support_plane", "z_lo": round(z_lo, 4), "table_height_m": round(float(table_height_m), 4)}
    return True, {"reason": "ok", "n_points": int(len(pts)), "cand_ext": [round(float(v), 4) for v in cand_ext]}


def estimate_vertical_cylinder_center(points_world: np.ndarray) -> np.ndarray:
    """Estimate the true XY axis center and median Z of a standing symmetric object from front-view points.

    A front (-Y) camera sees both left/right edges of a vertical cylinder (full X diameter)
    but only the front half-surface in Y, which biases np.median(points) ~2-3 cm toward -Y.
    Uses trimmed 2%-98% bounds to recover radius rad_x = 0.5 * (q98_x - q02_x) and places
    the axis center at [0.5 * (q02_x + q98_x), max(q02_y + rad_x, 0.5 * (q02_y + q98_y)), median_z].
    """
    pts = np.asarray(points_world, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 10:
        return np.median(pts, axis=0) if len(pts) > 0 else np.zeros(3, dtype=float)
    q02, q98 = np.quantile(pts, (0.02, 0.98), axis=0)
    x_mid = 0.5 * float(q02[0] + q98[0])
    rad_x = 0.5 * float(q98[0] - q02[0])
    y_mid = 0.5 * float(q02[1] + q98[1])
    y_cyl = max(float(q02[1]) + rad_x, y_mid)
    z_med = float(np.median(pts[:, 2]))
    return np.array([x_mid, y_cyl, z_med], dtype=float)


def estimate_local_contact_alignment(
    points_world: np.ndarray,
    template_spec: str,
    demo_approach_relations: list[tuple[str, np.ndarray]],
    *,
    symmetric_180: bool = False,
    tcp_offset_m: float = 0.13,
    patch_radius_m: float = 0.035,
    max_local_shift_m: float = 0.045,
    obs_origin: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    """General local contact-surface feature alignment (zero CAD, zero runtime truth).

    Given an observed object pointcloud, a demonstration pointcloud template, and the
    demonstrated approach EE poses (in object frame) from the compiled rule:
      1) Extracts tight local contact patches around each demonstrated TCP in the template.
      2) Aligns Z-yaw via scale-normalized 2D XY bidirectional Chamfer on the local contact
         patches (with a contrast gate so truly radially-symmetric objects stay at I_3).
      3) Computes per-arm 3D local contact-surface translation refinement to absorb cross-model
         width/height differences without task-specific geometry.
    """
    from scipy.spatial import cKDTree

    pts = np.asarray(points_world, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 30 or not demo_approach_relations:
        return np.eye(3, dtype=float), {}, {"method": "local_contact_skip_inputs", "uses_CAD": False}

    path_text, sep, array_name = str(template_spec).partition("#")
    array_name = array_name if sep else "points_world"
    tpl_path = Path(path_text).resolve()
    if not tpl_path.is_file():
        return np.eye(3, dtype=float), {}, {"method": "local_contact_missing_template", "uses_CAD": False}
    with np.load(tpl_path, allow_pickle=True) as z:
        if array_name not in z.files:
            return np.eye(3, dtype=float), {}, {"method": "local_contact_missing_key", "uses_CAD": False}
        tpl_raw = np.asarray(z[array_name], dtype=float)
    if tpl_raw.ndim != 2 or tpl_raw.shape[1] != 3 or len(tpl_raw) < 30:
        return np.eye(3, dtype=float), {}, {"method": "local_contact_small_template", "uses_CAD": False}

    tpl_c = tpl_raw - np.median(tpl_raw, axis=0)
    _orig = np.asarray(obs_origin, dtype=float)[:3] if obs_origin is not None else np.median(pts, axis=0)
    obs_c = pts - _orig

    # 1. Extract local contact patches around each demonstrated TCP in template frame
    patches: list[tuple[str, np.ndarray, np.ndarray]] = []
    for arm, T_rel in demo_approach_relations:
        T_arr = np.asarray(T_rel, dtype=float)
        if T_arr.shape != (4, 4):
            continue
        p_ee = T_arr[:3, 3]
        p_tcp = p_ee + float(tcp_offset_m) * T_arr[:3, 0]
        dists = np.linalg.norm(tpl_c - p_tcp, axis=1)
        mask = dists <= float(patch_radius_m)
        patch = tpl_c[mask] if int(mask.sum()) >= 20 else tpl_c[np.argsort(dists)[:40]]
        patches.append((str(arm), p_tcp, patch))
    if not patches:
        return np.eye(3, dtype=float), {}, {"method": "local_contact_no_patches", "uses_CAD": False}

    C_tpl = np.vstack([p for _, _, p in patches])
    if len(C_tpl) > 200:
        rng = np.random.default_rng(0)
        C_tpl = C_tpl[rng.choice(len(C_tpl), 200, replace=False)]

    # 2. Scale-normalized 2D XY contact-patch yaw alignment
    tpl_r98 = float(np.percentile(np.linalg.norm(tpl_c[:, :2], axis=1), 98))
    obs_r98 = float(np.percentile(np.linalg.norm(obs_c[:, :2], axis=1), 98))
    scale_ratio = float(np.clip(obs_r98 / max(tpl_r98, 1e-4), 0.70, 1.45))

    obs_xy_norm = obs_c[:, :2] / scale_ratio
    C_xy = C_tpl[:, :2]
    r_obs = np.linalg.norm(obs_xy_norm, axis=1)
    outer_obs_xy = obs_xy_norm[r_obs >= np.percentile(r_obs, 95)]
    tree_obs_xy = cKDTree(obs_xy_norm)

    angles = np.arange(-90.0, 90.0, 2.0) if symmetric_180 else np.arange(-180.0, 180.0, 3.0)
    costs = np.empty(len(angles), dtype=float)
    for idx, deg in enumerate(angles):
        rad = float(np.radians(deg))
        c, sn = float(np.cos(rad)), float(np.sin(rad))
        R2 = np.array([[c, -sn], [sn, c]], dtype=float)
        rot_xy = C_xy @ R2.T
        d_fwd, _ = tree_obs_xy.query(rot_xy, k=1)
        d_bwd, _ = cKDTree(rot_xy).query(outer_obs_xy, k=1)
        costs[idx] = float(np.mean(d_fwd) + np.mean(d_bwd))

    best_i = int(np.argmin(costs))
    best_deg = float(angles[best_i])
    min_cost = float(costs[best_i])
    med_cost = float(np.median(costs))
    contrast_ratio = min_cost / max(med_cost, 1e-6)

    # Contrast gate: if rotating contact patches barely changes cost, object is radially symmetric
    if (med_cost - min_cost) < 0.005 or contrast_ratio > 0.85:
        Rz = np.eye(3, dtype=float)
        best_deg = 0.0
        yaw_accepted = False
    else:
        rad = float(np.radians(best_deg))
        c, sn = float(np.cos(rad)), float(np.sin(rad))
        Rz = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        yaw_accepted = True

    # 3. Per-arm 3D local contact-surface translation refinement
    per_arm_shift: dict[str, np.ndarray] = {}
    for arm, p_tcp, patch in patches:
        p_rot = Rz @ p_tcp
        p_exp_xy = p_rot[:2] * scale_ratio
        d_xy = np.linalg.norm(obs_c[:, :2] - p_exp_xy, axis=1)
        near = obs_c[d_xy <= 0.05]
        if len(near) >= 15:
            rn = np.linalg.norm(near[:, :2], axis=1)
            obs_surf = near[rn >= np.percentile(rn, 60)]
            rt = np.linalg.norm(patch[:, :2], axis=1)
            tpl_surf = patch[rt >= np.percentile(rt, 60)]
            tpl_anchor = Rz @ np.median(tpl_surf, axis=0)
            obs_anchor = np.median(obs_surf, axis=0)
            shift = np.clip(obs_anchor - tpl_anchor, -float(max_local_shift_m), float(max_local_shift_m))
            per_arm_shift[arm] = shift.astype(float)
        else:
            per_arm_shift[arm] = np.zeros(3, dtype=float)

    audit = {
        "method": "local_contact_patch_alignment",
        "yaw_accepted": yaw_accepted,
        "yaw_deg": round(best_deg, 2),
        "scale_ratio": round(scale_ratio, 3),
        "min_cost_m": round(min_cost, 4),
        "med_cost_m": round(med_cost, 4),
        "per_arm_shift_m": {k: [round(float(v), 4) for v in arr] for k, arr in per_arm_shift.items()},
        "uses_CAD": False,
    }
    return Rz, per_arm_shift, audit
