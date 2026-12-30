"""Geometry helpers reconstructed for the new machine.

Original module lived outside the ULA repo on the old server. These are
straightforward SE(3)/camera utilities; pose_wxyz<->matrix is re-exported
from ULA's own runtime_frame_calibration to stay consistent.
"""
from __future__ import annotations

import numpy as np

from adapters.runtime_frame_calibration import (
    matrix_to_pose_wxyz,
    pose_wxyz_to_matrix,
)

__all__ = [
    "pose_wxyz_to_matrix", "matrix_to_pose_wxyz", "homogeneous_transform",
    "depth_to_metres", "backproject_mask_to_world", "robust_mask_center_world",
]


def homogeneous_transform(transform) -> np.ndarray:
    """Accept 4x4, 3x4, 3x3 (rotation only) or wxyz pose -> 4x4 matrix."""
    a = np.asarray(transform, dtype=float)
    if a.shape == (4, 4):
        return a
    if a.shape == (3, 4):
        out = np.eye(4)
        out[:3, :4] = a
        return out
    if a.shape == (3, 3):
        out = np.eye(4)
        out[:3, :3] = a
        return out
    flat = a.reshape(-1)
    if flat.size == 7:
        return pose_wxyz_to_matrix(flat)
    if flat.size == 16:
        return flat.reshape(4, 4)
    if flat.size == 12:
        out = np.eye(4)
        out[:3, :4] = flat.reshape(3, 4)
        return out
    raise ValueError(f"Unsupported transform shape {a.shape}")


def depth_to_metres(depth) -> np.ndarray:
    """Convert raw depth to metres. uint16 is millimetres; float is metres."""
    d = np.asarray(depth)
    if np.issubdtype(d.dtype, np.integer):
        return d.astype(np.float32) / 1000.0
    d = d.astype(np.float32)
    finite = d[np.isfinite(d)]
    if finite.size and float(np.nanmax(np.abs(finite))) > 100.0:
        return d / 1000.0
    return d


def _unproject(mask, depth_m, intrinsic, world_to_camera):
    mask = np.asarray(mask, dtype=bool)
    depth_m = np.asarray(depth_m, dtype=np.float32)
    rows, cols = np.nonzero(mask)
    d = depth_m[rows, cols]
    valid = np.isfinite(d) & (d > 0)
    rows, cols, d = rows[valid], cols[valid], d[valid]
    if rows.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    k = np.asarray(intrinsic, dtype=float)
    rays = np.linalg.solve(k, np.stack([cols, rows, np.ones(rows.size)]))
    camera_points = (rays * d).T
    inverse = np.linalg.inv(homogeneous_transform(world_to_camera))
    return (camera_points @ inverse[:3, :3].T + inverse[:3, 3]).astype(np.float32)


def backproject_mask_to_world(mask, depth_m, intrinsic, world_to_camera) -> np.ndarray:
    """Mask + metric depth -> Nx3 world points."""
    return _unproject(mask, depth_m, intrinsic, world_to_camera)


def robust_mask_center_world(mask, depth_m, intrinsic, world_to_camera) -> np.ndarray:
    """Median world point of the unprojected mask (robust to stray pixels)."""
    points = _unproject(mask, depth_m, intrinsic, world_to_camera)
    if points.shape[0] == 0:
        return np.full(3, np.nan, dtype=np.float32)
    return np.median(points, axis=0).astype(np.float32)
