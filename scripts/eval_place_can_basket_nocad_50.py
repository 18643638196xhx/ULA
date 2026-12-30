#!/usr/bin/env python3
"""Evaluate the CAD-free localization pipeline from place_can_basket_compiled_runner.py
on the 50 archived demo_randomized scenes of place_can_basket.

Pipeline evaluated (exact match to CanBasketEpisode.initial_observation):
  1. Basket query: "basket|open basket|storage basket" + template#basket_points_world
     -> measure_opening(basket_points)
  2. Table height & depth mask excluding basket footprint and non-tabletop heights:
     table_z = visual_table_height(grid, valid & (grid[:, :, 2] < opening.floor_z - 0.006))
     outside = np.any(np.abs(opening.local_xy(grid)) > opening.outer_half_xy + 0.020, axis=2)
     mask = valid & outside & (grid[:, :, 2] > table_z + 0.004) & (grid[:, :, 2] < table_z + 0.21)
  3. Can query: "soda can|beverage can|aluminum can|tin can" + mask + template#can_points_world
     -> _cylinder_observation(can_cloud, table_z)

Ground-truth evaluation_only_masks.npz is opened ONLY after predictions are produced,
scored with the same identity & <= 2 cm visible-surface center rules as
diagnostics/unified_vision_evaluation.py.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

ULA_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = ULA_ROOT / "tra_pipe/RoboTwin"
for p in (str(ULA_ROOT), str(ROBOTWIN_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from adapters.container_clearance import measure_opening
from adapters.cup_initial_audit import mask_metrics
from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.place_can_basket_compiled_runner import TEMPLATE, _cylinder_observation
from adapters.unified_perception import (
    PERCEPTION_SPEC,
    UnifiedPerceptionWorker,
    UnifiedVisionPerception,
)
from adapters.unified_vision import RGBDFrame
from adapters.unified_vision.geometry import voxelize
from diagnostics.unified_vision_evaluation import visible_reference

DEFAULT_ARCHIVE = (
    ULA_ROOT
    / "results/vision50_place_can_basket_20261212_v1/tasks/place_can_basket"
)


def _load_rgbd_view(npz_path: Path):
    with np.load(npz_path, allow_pickle=False) as d:
        rgb = np.asarray(d["rgb"])
        depth = np.asarray(d["depth"], dtype=float)
        if float(np.nanmax(depth)) < 20.0:
            depth = depth * 1000.0
        intr = np.asarray(d["intrinsic"], dtype=float)
        extr = np.asarray(d["world_to_camera"], dtype=float)
    grid, valid = world_points_image(depth, intr, extr)
    return rgb, depth, intr, extr, grid, valid


def _run_query(worker, out_dir: Path, view, label: str, prompt: str, *, mask=None, template=None):
    rgb, depth, intr, extr, _, _ = view
    if mask is not None:
        rgb = np.where(mask[..., None], rgb, 0)
        depth = np.where(mask, depth, 0.0)
    req_before = worker._worker._stats["requests"]
    previous = PERCEPTION_SPEC.copy()
    try:
        PERCEPTION_SPEC.update(
            object_prompt=prompt,
            support_prompt=None,
            object_template=template,
            support_template=None,
            object_cad=None,
            support_cad=None,
            object_hints=None,
            support_hints=None,
        )
        est = UnifiedVisionPerception(ULA_ROOT, out_dir / label, worker=worker).estimate(
            rgb, depth, intr, extr
        )
        req_num = worker._worker._stats["requests"]
        return est, req_num, None
    except Exception as exc:
        req_num = worker._worker._stats["requests"]
        if req_num == req_before:
            req_num = None
        return None, req_num, f"{type(exc).__name__}: {exc}"
    finally:
        PERCEPTION_SPEC.clear()
        PERCEPTION_SPEC.update(previous)


def _extract_selected_mask(worker_output: Path, req_num: int | None, est) -> np.ndarray | None:
    if req_num is None or est is None:
        return None
    pred_dir = worker_output / f"request_{int(req_num):05d}" / "prediction"
    tpl_obj = (est.observation_audit.get("template_disambiguation") or {}).get("object") or {}
    selected = tpl_obj.get("selected_candidate")
    candidates_to_try = []
    if selected:
        candidates_to_try.append(pred_dir / selected)
    candidates_to_try.append(pred_dir / "object_view_00.npz")
    for path in candidates_to_try:
        if path.is_file():
            with np.load(path, allow_pickle=False) as d:
                if "mask" in d:
                    return np.asarray(d["mask"], dtype=bool)
    return None


def _inspect_raw_candidates(worker_output: Path, req_num: int | None, gt_mask: np.ndarray) -> dict:
    if req_num is None:
        return {"num_candidates": 0, "any_identity_match": False, "best_iou": 0.0, "best_precision": 0.0}
    pred_dir = worker_output / f"request_{int(req_num):05d}" / "prediction"
    cand_files = sorted(pred_dir.glob("object_candidate_*.npz"))
    any_id = False
    best_iou = 0.0
    best_prec = 0.0
    for cf in cand_files:
        with np.load(cf, allow_pickle=False) as d:
            if "mask" not in d:
                continue
            cmask = np.asarray(d["mask"], dtype=bool)
        m = mask_metrics(cmask, gt_mask)
        is_id = bool(m["target_visible"] and m["intersection_pixels"] >= 20 and m["target_precision"] >= 0.8)
        if is_id:
            any_id = True
        best_iou = max(best_iou, float(m["iou"]))
        best_prec = max(best_prec, float(m["target_precision"]))
    return {
        "num_candidates": len(cand_files),
        "any_identity_match": any_id,
        "best_iou": round(best_iou, 4),
        "best_precision": round(best_prec, 4),
    }


def _score_prediction(
    points: np.ndarray | None,
    pred_mask: np.ndarray | None,
    gt_mask: np.ndarray,
    frame: RGBDFrame,
    *,
    pos_tol_m: float = 0.02,
    extra_center: np.ndarray | None = None,
) -> dict:
    ref_pos, ref_count = visible_reference(frame, gt_mask)
    gt_pixels = int(gt_mask.sum())
    if points is None or len(points) == 0:
        return {
            "output": False,
            "identity_match": False,
            "strict_mask_match": False,
            "localization_verified": False,
            "visible_surface_center_error_m": None,
            "extra_center_error_m": None,
            "reference_position_world": None if ref_pos is None else ref_pos.tolist(),
            "reference_points": int(ref_count),
            "gt_pixels": gt_pixels,
            "mask_metrics": None,
        }
    vox = voxelize(np.asarray(points, dtype=float), 0.003)
    if len(vox) > 0:
        pred_center = np.quantile(vox, [0.01, 0.99], axis=0).mean(0)
    else:
        pred_center = np.quantile(np.asarray(points, dtype=float), [0.01, 0.99], axis=0).mean(0)
    err = None if ref_pos is None else float(np.linalg.norm(pred_center - ref_pos))
    extra_err = None
    if ref_pos is not None and extra_center is not None:
        extra_err = float(np.linalg.norm(np.asarray(extra_center, dtype=float) - ref_pos))
    if pred_mask is not None:
        m = mask_metrics(pred_mask, gt_mask)
        strict = bool(m.pop("identity_match"))
        identity = bool(m["target_visible"] and m["intersection_pixels"] >= 20 and m["target_precision"] >= 0.8)
    else:
        m = None
        strict = False
        identity = False
    loc_ok = bool(identity and err is not None and err <= pos_tol_m)
    return {
        "output": True,
        "identity_match": identity,
        "strict_mask_match": strict,
        "localization_verified": loc_ok,
        "visible_surface_center_error_m": None if err is None else round(err, 5),
        "extra_center_error_m": None if extra_err is None else round(extra_err, 5),
        "pred_center_world": pred_center.tolist(),
        "reference_position_world": None if ref_pos is None else ref_pos.tolist(),
        "reference_points": int(ref_count),
        "gt_pixels": gt_pixels,
        "mask_metrics": m,
    }


def _classify_basket_failure(score: dict, raw_cand: dict, query_err: str | None, opening_err: str | None) -> str:
    if score["localization_verified"] and opening_err is None:
        return "ok"
    if query_err is not None:
        if raw_cand["num_candidates"] == 0:
            return "no_candidate"
        if raw_cand["any_identity_match"]:
            return "template_rejected_good_candidate"
        return "template_rejected_bad_candidates"
    if not score["identity_match"]:
        if raw_cand["any_identity_match"]:
            return "wrong_region_good_cand_existed"
        return "wrong_region_no_good_cand"
    if score["visible_surface_center_error_m"] is None or score["visible_surface_center_error_m"] > 0.02:
        return "center_error_gt_2cm"
    if opening_err is not None:
        return "measure_opening_failed"
    return "other"


def _classify_can_failure(
    score: dict,
    raw_cand: dict,
    query_err: str | None,
    cyl_err: str | None,
    basket_opening_ok: bool,
    gt_mask_retention: float | None,
) -> str:
    if not basket_opening_ok:
        return "basket_failed_upstream"
    if score["localization_verified"] and cyl_err is None:
        return "ok"
    if query_err is not None:
        if gt_mask_retention is not None and gt_mask_retention < 0.25:
            return "depth_mask_clipped_can"
        if raw_cand["num_candidates"] == 0:
            return "no_candidate"
        if raw_cand["any_identity_match"]:
            return "template_rejected_good_candidate"
        return "template_rejected_bad_candidates"
    if not score["identity_match"]:
        if raw_cand["any_identity_match"]:
            return "wrong_region_good_cand_existed"
        return "wrong_region_no_good_cand"
    if score["visible_surface_center_error_m"] is None or score["visible_surface_center_error_m"] > 0.02:
        return "center_error_gt_2cm"
    if cyl_err is not None:
        return "cylinder_check_failed"
    return "other"


def _load_provenance_models(case_dir: Path) -> dict:
    prov_path = case_dir / "known_model_provenance.json"
    out = {}
    if not prov_path.is_file():
        return out
    for item in json.loads(prov_path.read_text()):
        cp = (item.get("audit") or {}).get("creation_parameters") or {}
        out[item["key"]] = f"{cp.get('modelname')}/{cp.get('model_id')}"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=50)
    args = ap.parse_args()

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = sorted(p for p in args.archive.glob("case_*") if (p / "rgbd.npz").is_file())[: args.limit]
    if not cases:
        raise SystemExit(f"No valid cases found in {args.archive}")

    worker = UnifiedPerceptionWorker(ULA_ROOT, out_dir / "vision_worker")
    rows = []
    t0 = time.perf_counter()
    try:
        for idx, case_dir in enumerate(cases):
            ep_t0 = time.perf_counter()
            seed = int(case_dir.name.split("_seed")[-1])
            ep_out = out_dir / case_dir.name
            ep_out.mkdir(parents=True, exist_ok=True)
            view = _load_rgbd_view(case_dir / "rgbd.npz")
            rgb, depth, intr, extr, grid, valid = view

            # --- Step 1: Basket localization ---
            basket_est, basket_req, basket_q_err = _run_query(
                worker,
                ep_out,
                view,
                "initial_basket",
                "basket|open basket|storage basket",
                template=f"{TEMPLATE}#basket_points_world",
            )
            opening = None
            opening_err = None
            if basket_est is not None:
                try:
                    opening = measure_opening(basket_est.cup_points_world)
                except Exception as exc:
                    opening_err = f"{type(exc).__name__}: {exc}"

            # --- Step 2 & 3: Depth mask + Can localization ---
            can_est = None
            can_req = None
            can_q_err = None
            cyl_pose = None
            cyl_err = None
            table_z = None
            can_search_mask = None
            if opening is not None:
                try:
                    table_z = visual_table_height(grid, valid & (grid[:, :, 2] < opening.floor_z - 0.006))
                    outside = np.any(
                        np.abs(opening.local_xy(grid)) > opening.outer_half_xy + 0.020, axis=2
                    )
                    can_search_mask = (
                        valid
                        & outside
                        & (grid[:, :, 2] > table_z + 0.004)
                        & (grid[:, :, 2] < table_z + 0.21)
                    )
                    can_est, can_req, can_q_err = _run_query(
                        worker,
                        ep_out,
                        view,
                        "initial_can",
                        "soda can|beverage can|aluminum can|tin can",
                        mask=can_search_mask,
                        template=f"{TEMPLATE}#can_points_world",
                    )
                    if can_est is not None:
                        try:
                            cyl_pose, _, _ = _cylinder_observation(can_est.cup_points_world, table_z)
                        except Exception as exc:
                            cyl_err = f"{type(exc).__name__}: {exc}"
                except Exception as exc:
                    can_q_err = f"mask_setup_error:{type(exc).__name__}: {exc}"

            # --- Offline Ground-Truth Scoring (opened ONLY after inference) ---
            with np.load(case_dir / "evaluation_only_masks.npz", allow_pickle=False) as gt_npz:
                gt_can = np.asarray(gt_npz["can"], dtype=bool)
                gt_basket = np.asarray(gt_npz["basket"], dtype=bool)

            frame = RGBDFrame(
                camera="head_camera",
                capture_id=case_dir.name,
                depth_unit="mm",
                rgb=rgb,
                depth=depth,
                intrinsic=intr,
                world_to_camera=extr,
            )

            basket_mask = _extract_selected_mask(worker._worker.output, basket_req, basket_est)
            basket_score = _score_prediction(
                None if basket_est is None else basket_est.cup_points_world,
                basket_mask,
                gt_basket,
                frame,
                extra_center=None if opening is None else opening.pose[:3, 3],
            )
            basket_raw = _inspect_raw_candidates(worker._worker.output, basket_req, gt_basket)
            basket_class = _classify_basket_failure(basket_score, basket_raw, basket_q_err, opening_err)

            can_mask = _extract_selected_mask(worker._worker.output, can_req, can_est)
            can_score = _score_prediction(
                None if can_est is None else can_est.cup_points_world,
                can_mask,
                gt_can,
                frame,
                extra_center=None if cyl_pose is None else cyl_pose[:3, 3],
            )
            can_raw = _inspect_raw_candidates(worker._worker.output, can_req, gt_can)
            gt_retention = None
            if can_search_mask is not None and int(gt_can.sum()) > 0:
                gt_retention = round(float((can_search_mask & gt_can).sum()) / float(gt_can.sum()), 4)
            can_class = _classify_can_failure(
                can_score, can_raw, can_q_err, cyl_err, opening is not None, gt_retention
            )

            models = _load_provenance_models(case_dir)
            both_loc_ok = bool(basket_score["localization_verified"] and can_score["localization_verified"])
            both_pipeline_ok = bool(basket_class == "ok" and can_class == "ok")

            row = {
                "index": idx,
                "case": case_dir.name,
                "seed": seed,
                "models": models,
                "table_z": None if table_z is None else round(float(table_z), 5),
                "gt_can_mask_retention": gt_retention,
                "both_localized_le_2cm": both_loc_ok,
                "both_pipeline_ok": both_pipeline_ok,
                "basket": {
                    "class": basket_class,
                    "query_error": basket_q_err,
                    "opening_error": opening_err,
                    "raw_candidates": basket_raw,
                    **basket_score,
                },
                "can": {
                    "class": can_class,
                    "query_error": can_q_err,
                    "cylinder_error": cyl_err,
                    "raw_candidates": can_raw,
                    **can_score,
                },
                "elapsed_s": round(time.perf_counter() - ep_t0, 2),
            }
            rows.append(row)
            b_err = basket_score["visible_surface_center_error_m"]
            c_err = can_score["visible_surface_center_error_m"]
            print(
                f"[{idx+1:02d}/{len(cases)}] seed={seed:02d} ({models.get('can','?')}) "
                f"basket={basket_class}(err={b_err}) can={can_class}(err={c_err}, ret={gt_retention}) "
                f"both_2cm={both_loc_ok} ({row['elapsed_s']}s)",
                flush=True,
            )
    finally:
        worker.close()

    n = len(rows)
    basket_loc = sum(r["basket"]["localization_verified"] for r in rows)
    basket_id = sum(r["basket"]["identity_match"] for r in rows)
    basket_pipe = sum(r["basket"]["class"] == "ok" for r in rows)
    can_loc = sum(r["can"]["localization_verified"] for r in rows)
    can_id = sum(r["can"]["identity_match"] for r in rows)
    can_pipe = sum(r["can"]["class"] == "ok" for r in rows)
    both_loc = sum(r["both_localized_le_2cm"] for r in rows)
    both_pipe = sum(r["both_pipeline_ok"] for r in rows)

    def _err_stats(vals):
        arr = [v for v in vals if v is not None]
        if not arr:
            return None
        return {
            "n": len(arr),
            "mean_cm": round(100.0 * float(np.mean(arr)), 3),
            "median_cm": round(100.0 * float(np.median(arr)), 3),
            "p90_cm": round(100.0 * float(np.quantile(arr, 0.90)), 3),
            "max_cm": round(100.0 * float(np.max(arr)), 3),
        }

    can_by_model = {}
    for r in rows:
        m = r["models"].get("can", "unknown")
        bucket = can_by_model.setdefault(m, {"total": 0, "localized_2cm": 0, "pipeline_ok": 0, "classes": Counter()})
        bucket["total"] += 1
        bucket["localized_2cm"] += int(r["can"]["localization_verified"])
        bucket["pipeline_ok"] += int(r["can"]["class"] == "ok")
        bucket["classes"][r["can"]["class"]] += 1
    for m, b in can_by_model.items():
        b["classes"] = dict(b["classes"])

    summary = {
        "task": "place_can_basket",
        "config": "demo_randomized",
        "archive": str(args.archive),
        "episodes": n,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "joint_localized_le_2cm": f"{both_loc}/{n} ({100.0 * both_loc / n:.1f}%)",
        "joint_pipeline_ok": f"{both_pipe}/{n} ({100.0 * both_pipe / n:.1f}%)",
        "basket": {
            "localized_le_2cm": f"{basket_loc}/{n} ({100.0 * basket_loc / n:.1f}%)",
            "identity_match": f"{basket_id}/{n} ({100.0 * basket_id / n:.1f}%)",
            "pipeline_ok": f"{basket_pipe}/{n} ({100.0 * basket_pipe / n:.1f}%)",
            "classes": dict(Counter(r["basket"]["class"] for r in rows)),
            "error_stats_id_matched": _err_stats(
                [r["basket"]["visible_surface_center_error_m"] for r in rows if r["basket"]["identity_match"]]
            ),
        },
        "can": {
            "localized_le_2cm": f"{can_loc}/{n} ({100.0 * can_loc / n:.1f}%)",
            "identity_match": f"{can_id}/{n} ({100.0 * can_id / n:.1f}%)",
            "pipeline_ok": f"{can_pipe}/{n} ({100.0 * can_pipe / n:.1f}%)",
            "classes": dict(Counter(r["can"]["class"] for r in rows)),
            "error_stats_id_matched": _err_stats(
                [r["can"]["visible_surface_center_error_m"] for r in rows if r["can"]["identity_match"]]
            ),
            "cyl_pose_error_stats_id_matched": _err_stats(
                [r["can"]["extra_center_error_m"] for r in rows if r["can"]["identity_match"]]
            ),
            "by_model": can_by_model,
        },
        "rows": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
