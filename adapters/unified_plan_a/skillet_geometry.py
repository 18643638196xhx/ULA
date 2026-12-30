"""Unified canonical coordinate frame estimation for skillet (bowl + handle).

Shared between offline demonstration visual-track extraction and runtime Plan A
perception so that both use the exact same ``bowl_center -> handle_center``
canonical frame without CAD models or simulator ground truth.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from adapters.cup_target_focus import world_points_image


def fit_circle_center_xy(pts: np.ndarray) -> tuple[np.ndarray | None, float, float]:
    """Fit a 2D circle in XY using algebraic Kåsa least squares."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 12:
        return None, 0.0, float("inf")
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None, 0.0, float("inf")
    cx, cy, c0 = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = c0 + cx * cx + cy * cy
    if r2 <= 1e-8:
        return None, 0.0, float("inf")
    r = float(np.sqrt(r2))
    dists = np.hypot(x - cx, y - cy)
    res = float(np.median(np.abs(dists - r)))
    return np.array([cx, cy], dtype=float), r, res


def fit_circle_ransac_xy(
    pts: np.ndarray,
    *,
    min_radius_m: float = 0.045,
    max_radius_m: float = 0.13,
    inlier_tol_m: float = 0.006,
    n_iters: int = 300,
    seed: int = 0,
) -> tuple[np.ndarray | None, float, float, int]:
    """Robust 2D circle fit in XY using deterministic RANSAC + least-squares refinement.

    Handles point clouds that include both the circular pan rim and the protruding
    handle without letting handle points bias the fitted circle center or radius.
    """
    pts = np.asarray(pts, dtype=float)
    if len(pts) < 12:
        return None, 0.0, float("inf"), 0
    xy = pts[:, :2]
    rng = np.random.default_rng(seed)
    n = len(xy)
    best_inliers: np.ndarray | None = None
    best_count = 0
    for _ in range(n_iters):
        idx = rng.choice(n, 3, replace=False)
        p1, p2, p3 = xy[idx]
        A = np.array(
            [
                [2.0 * (p2[0] - p1[0]), 2.0 * (p2[1] - p1[1])],
                [2.0 * (p3[0] - p1[0]), 2.0 * (p3[1] - p1[1])],
            ],
            dtype=float,
        )
        if abs(float(np.linalg.det(A))) < 1e-7:
            continue
        b = np.array(
            [
                p2[0] ** 2 - p1[0] ** 2 + p2[1] ** 2 - p1[1] ** 2,
                p3[0] ** 2 - p1[0] ** 2 + p3[1] ** 2 - p1[1] ** 2,
            ],
            dtype=float,
        )
        c = np.linalg.solve(A, b)
        r = float(np.linalg.norm(p1 - c))
        if not (min_radius_m <= r <= max_radius_m):
            continue
        err = np.abs(np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1]) - r)
        inliers = err < inlier_tol_m
        cnt = int(inliers.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers
    if best_inliers is None or best_count < 12:
        c, r, res = fit_circle_center_xy(pts)
        return c, r, res, len(pts) if c is not None else 0
    c, r, res = fit_circle_center_xy(pts[best_inliers])
    if c is None or not (min_radius_m <= r <= max_radius_m):
        return None, 0.0, float("inf"), 0
    return c, r, res, best_count


def fit_skillet_canonical_frame(
    full_pts: np.ndarray,
    *,
    bowl_pts: np.ndarray | None = None,
    rim_band_m: float = 0.025,
    handle_margin_m: float = 0.015,
    min_handle_points: int = 15,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    """Compute canonical skillet handle and bowl frames from depth points.

    Convention:
      - ``R_sk``: pure Z-yaw rotation with ``-Y`` pointing from bowl center to
        handle center (``+Y`` from handle toward bowl), ``+Z`` world up.
      - ``T_handle``: origin at median of handle points, rotation ``R_sk``.
      - ``T_bowl``: origin at ``[cx, cy, zmax]`` of bowl rim, rotation ``R_sk``.
    """
    full_pts = np.asarray(full_pts, dtype=float)
    if len(full_pts) < 40:
        return None, None, {"error": "insufficient_skillet_points", "n_points": int(len(full_pts))}
    rim_src = np.asarray(bowl_pts, dtype=float) if bowl_pts is not None and len(bowl_pts) >= 40 else full_pts
    zmax = float(rim_src[:, 2].max())
    rim = rim_src[rim_src[:, 2] >= zmax - rim_band_m]
    c, r, res, n_inl = fit_circle_ransac_xy(rim)
    if c is None or res >= 0.015:
        return None, None, {
            "error": "circle_fit_failed",
            "radius_m": round(float(r), 4),
            "residual_m": round(float(res), 4),
            "n_inliers": int(n_inl),
        }

    bowl_xyz = np.array([float(c[0]), float(c[1]), zmax], dtype=float)
    T_bowl = np.eye(4, dtype=float)
    T_bowl[:3, 3] = bowl_xyz

    d_xy = np.hypot(full_pts[:, 0] - c[0], full_pts[:, 1] - c[1])
    handle_pts = full_pts[d_xy > r + handle_margin_m]
    if len(handle_pts) < min_handle_points:
        return None, T_bowl, {
            "error": "insufficient_handle_points",
            "radius_m": round(float(r), 4),
            "residual_m": round(float(res), 4),
            "n_inliers": int(n_inl),
            "n_handle_points": int(len(handle_pts)),
            "bowl_center": [round(float(v), 4) for v in bowl_xyz],
        }

    h_med = np.median(handle_pts, axis=0)
    vec = h_med[:2] - c
    yaw_rad = float(np.arctan2(vec[0], -vec[1]))
    cy, sy = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    R_sk = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)

    T_handle = np.eye(4, dtype=float)
    T_handle[:3, :3] = R_sk
    T_handle[:3, 3] = h_med.astype(float)
    T_bowl[:3, :3] = R_sk

    info = {
        "radius_m": round(float(r), 4),
        "residual_m": round(float(res), 4),
        "n_inliers": int(n_inl),
        "n_handle_points": int(len(handle_pts)),
        "handle_center": [round(float(v), 4) for v in h_med],
        "bowl_center": [round(float(v), 4) for v in bowl_xyz],
        "handle_length_m": round(float(np.linalg.norm(vec)), 4),
        "yaw_deg": round(float(np.degrees(yaw_rad)), 2),
        "source": "ransac_bowl_depth_handle",
    }
    return T_handle, T_bowl, info


def extract_skillet_frame_from_depth(
    depth: np.ndarray,
    intr: np.ndarray,
    ext: np.ndarray,
    table_z: float,
    *,
    bowl_pts: np.ndarray | None = None,
    seed_center_xy: np.ndarray | None = None,
    search_radius_m: float = 0.26,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    """Recover the connected skillet point cloud (bowl + handle) from head depth
    and compute its canonical handle and bowl frames.
    """
    world, valid = world_points_image(depth, intr, ext)
    if seed_center_xy is None and bowl_pts is not None and len(bowl_pts) >= 40:
        zmax_b = float(bowl_pts[:, 2].max())
        rim_b = bowl_pts[bowl_pts[:, 2] >= zmax_b - 0.025]
        c_b, _, _, _ = fit_circle_ransac_xy(rim_b)
        if c_b is not None:
            seed_center_xy = c_b
        else:
            seed_center_xy = np.median(bowl_pts[:, :2], axis=0)

    fg = (
        valid
        & (world[:, :, 2] > float(table_z) + 0.004)
        & (world[:, :, 2] < float(table_z) + 0.20)
    )
    if seed_center_xy is not None:
        fg = fg & (np.hypot(world[:, :, 0] - seed_center_xy[0], world[:, :, 1] - seed_center_xy[1]) < search_radius_m)
    else:
        fg = fg & (np.abs(world[:, :, 0]) < 0.35) & (world[:, :, 1] > -0.25) & (world[:, :, 1] < 0.15)

    lbl, n_comp = ndimage.label(fg)
    if n_comp == 0:
        return None, None, {"error": "no_foreground_components"}

    if seed_center_xy is not None:
        in_seed = fg & (np.hypot(world[:, :, 0] - seed_center_xy[0], world[:, :, 1] - seed_center_xy[1]) < 0.08)
        labs, cnts = np.unique(lbl[in_seed], return_counts=True)
        if not len(labs):
            return None, None, {"error": "no_component_near_seed"}
        best_lab = int(labs[int(np.argmax(cnts))])
    else:
        best_lab = max(range(1, n_comp + 1), key=lambda l: int((lbl == l).sum()))

    full_pts = world[lbl == best_lab]
    return fit_skillet_canonical_frame(full_pts, bowl_pts=bowl_pts)


def detect_lifted_skillet_bowl_from_depth(
    depth: np.ndarray,
    intr: np.ndarray,
    ext: np.ndarray,
    table_z: float,
    pred_bowl_xyz: np.ndarray,
    *,
    pred_handle_xyz: np.ndarray | None = None,
    exclude_ee_positions: list[np.ndarray] | None = None,
    expected_radius_m: float = 0.072,
    init_bowl_z: float | None = None,
    search_radius_xy: float = 0.135,
    max_center_shift_xy: float = 0.08,
    min_lift_above_table_m: float = 0.045,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Locate the lifted skillet bowl center ``[cx, cy, z_rim]`` from live head depth
    and verify that the skillet is physically lifted above the table.

    Returns ``(bowl_xyz_or_none, info)`` where ``info["lifted_verified"]`` indicates
    whether a lifted skillet was observed in the air near ``pred_bowl_xyz``.
    """
    pred = np.asarray(pred_bowl_xyz, dtype=float).reshape(3)
    world, valid = world_points_image(depth, intr, ext)
    r_exp = float(expected_radius_m) if (0.045 <= float(expected_radius_m) <= 0.11) else 0.072

    # Tight Z band around predicted bowl rim: a lifted skillet can sag below pred[2],
    # but never rises >2.5 cm above it; capping z_max prevents the wrist/arm (~+7-10 cm)
    # from hijacking the rim percentile.
    z_min = max(float(table_z) + 0.025, float(pred[2]) - 0.075)
    z_max = float(pred[2]) + 0.025
    d_pred_xy = np.hypot(world[:, :, 0] - pred[0], world[:, :, 1] - pred[1])
    mask = valid & (world[:, :, 2] > z_min) & (world[:, :, 2] < z_max) & (d_pred_xy < search_radius_xy)

    if pred_handle_xyz is not None:
        h_xyz = np.asarray(pred_handle_xyz, dtype=float).reshape(3)
        # Cut off the entire handle + skillet-arm half-plane beyond the bowl rim toward the handle.
        h_vec = h_xyz[:2] - pred[:2]
        h_norm = float(np.linalg.norm(h_vec))
        if h_norm > 0.04:
            u = h_vec / h_norm
            proj = (world[:, :, 0] - pred[0]) * u[0] + (world[:, :, 1] - pred[1]) * u[1]
            mask = mask & (proj < r_exp + 0.012)
        d_handle_xy = np.hypot(world[:, :, 0] - h_xyz[0], world[:, :, 1] - h_xyz[1])
        mask = mask & (d_handle_xy > 0.065)

    if exclude_ee_positions:
        for ee in exclude_ee_positions:
            ee_arr = np.asarray(ee, dtype=float).reshape(3)
            # Exclude robot gripper / arm points near either EE.
            if float(np.linalg.norm(ee_arr[:2] - pred[:2])) > 0.055:
                d_ee_xy = np.hypot(world[:, :, 0] - ee_arr[0], world[:, :, 1] - ee_arr[1])
                mask = mask & (d_ee_xy > 0.065)

    pts = world[mask]
    n_roi = int(len(pts))
    min_z_lifted = float(table_z) + float(min_lift_above_table_m)
    if init_bowl_z is not None:
        min_z_lifted = max(min_z_lifted, min(float(init_bowl_z) + 0.015, float(table_z) + 0.058))

    if n_roi < 40:
        return None, {
            "lifted_verified": False,
            "reason": "no_lifted_skillet_points",
            "n_roi_points": n_roi,
            "pred_bowl_xyz": [round(float(v), 4) for v in pred],
        }

    z_p95 = float(np.percentile(pts[:, 2], 95))
    if z_p95 < min_z_lifted:
        return None, {
            "lifted_verified": False,
            "reason": "skillet_points_not_lifted",
            "n_roi_points": n_roi,
            "z_p95": round(z_p95, 4),
            "min_z_lifted": round(min_z_lifted, 4),
            "pred_bowl_xyz": [round(float(v), 4) for v in pred],
        }

    z_top = float(np.percentile(pts[:, 2], 96))
    rim = pts[(pts[:, 2] >= z_top - 0.022) & (pts[:, 2] <= z_top + 0.008)]
    if len(rim) < 25:
        rim = pts[pts[:, 2] >= z_top - 0.032]

    r_min = max(0.050, r_exp - 0.015)
    r_max = min(0.100, r_exp + 0.015)
    c, r, res, n_inl = fit_circle_ransac_xy(
        rim,
        min_radius_m=r_min,
        max_radius_m=r_max,
        inlier_tol_m=0.007,
        n_iters=400,
        seed=0,
    )

    if c is None or res >= 0.012 or n_inl < 25:
        return None, {
            "lifted_verified": n_roi >= 120,
            "reason": "circle_fit_low_confidence",
            "n_roi_points": n_roi,
            "n_rim_points": int(len(rim)),
            "radius_m": round(float(r), 4),
            "residual_m": round(float(res), 4),
            "n_inliers": int(n_inl),
            "z_top": round(z_top, 4),
        }

    shift_xy = float(np.hypot(c[0] - pred[0], c[1] - pred[1]))
    if shift_xy > max_center_shift_xy:
        return None, {
            "lifted_verified": n_roi >= 120,
            "reason": "circle_center_too_far_from_pred",
            "n_roi_points": n_roi,
            "shift_xy_m": round(shift_xy, 4),
            "fitted_xy": [round(float(c[0]), 4), round(float(c[1]), 4)],
            "pred_bowl_xyz": [round(float(v), 4) for v in pred],
            "radius_m": round(float(r), 4),
            "residual_m": round(float(res), 4),
            "n_inliers": int(n_inl),
        }

    bowl_live = np.array([float(c[0]), float(c[1]), z_top], dtype=float)
    delta = bowl_live - pred
    return bowl_live, {
        "lifted_verified": True,
        "source": "live_depth_circle_fit",
        "n_roi_points": n_roi,
        "n_rim_points": int(len(rim)),
        "radius_m": round(float(r), 4),
        "residual_m": round(float(res), 4),
        "n_inliers": int(n_inl),
        "bowl_live_xyz": [round(float(v), 4) for v in bowl_live],
        "pred_bowl_xyz": [round(float(v), 4) for v in pred],
        "delta_xyz_m": [round(float(v), 4) for v in delta],
    }
