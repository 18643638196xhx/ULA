"""Conservative RGB-D clearance checks for a measured open container."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ContainerOpening:
    pose: np.ndarray
    outer_half_xy: np.ndarray
    inner_lower_xy: np.ndarray
    inner_upper_xy: np.ndarray
    floor_z: float
    rim_z: float

    def local_xy(self, points):
        return (np.asarray(points)[..., :2] - self.pose[:2, 3]) @ self.pose[:2, :2]


def measure_opening(points: np.ndarray) -> ContainerOpening:
    if len(points) < 100 or not np.isfinite(points).all():
        raise ValueError("insufficient_container_surface")
    lo, hi = np.quantile(points, [.02, .98], axis=0)
    body = points[points[:, 2] <= np.quantile(points[:, 2], .85)]
    center_xy = (lo[:2] + hi[:2]) / 2
    centered = body[:, :2] - center_xy
    _, _, axes = np.linalg.svd(centered - np.median(centered, axis=0), full_matrices=False)
    long_axis = axes[0]
    if long_axis[1] < 0:
        long_axis = -long_axis
    rotation = np.column_stack(([long_axis[1], -long_axis[0]], long_axis))
    planar = centered @ rotation
    lower, upper = np.quantile(planar, [.015, .985], axis=0)
    center_xy = center_xy + rotation @ ((lower + upper) / 2)
    outer_half = (upper - lower) / 2
    if min(outer_half) < .035 or max(outer_half) > .24:
        raise ValueError("invalid_container_extent")

    pose = np.eye(4)
    pose[:2, :2], pose[:2, 3] = rotation, center_xy
    pose[2, 3] = (lo[2] + hi[2]) / 2
    local = (points[:, :2] - center_xy) @ rotation
    normalized = np.max(np.abs(local) / outer_half, axis=1)
    wall = points[(normalized >= .68) & (normalized <= 1.12), 2]
    center = normalized < .65
    if len(wall) < 40 or np.count_nonzero(center) < 40:
        raise ValueError("container_floor_or_rim_unobserved")
    # The basket wall top is supported by a band of points. Reject sparse parts
    # of the handle above the wall when estimating the nominal rim.
    rim_z = float(np.quantile(wall, .92))
    floor_pool = points[center & (points[:, 2] < rim_z - .016), 2]
    if len(floor_pool) < 35:
        raise ValueError("container_floor_unobserved")
    levels, counts = np.unique(np.floor(floor_pool / .005), return_counts=True)
    level = (levels[np.argmax(counts)] + .5) * .005
    floor = (np.abs(points[:, 2] - level) < .009) & (normalized < .93)
    if np.count_nonzero(floor) < 60:
        raise ValueError("insufficient_container_floor_evidence")
    floor_z = float(np.median(points[floor, 2]))
    # The observed floor can be asymmetric under occlusion. Assign the
    # interior envelope from the measured wall bounds and require local
    # floor visibility separately at each candidate.
    inner_upper = outer_half - .012
    inner_lower = -inner_upper
    return ContainerOpening(pose, outer_half, inner_lower, inner_upper, floor_z, rim_z)


def cylinder_half_extent(axis: np.ndarray, radius: float, half_length: float) -> np.ndarray:
    """Axis-aligned bounds of a finite cylinder in the axis's coordinate frame."""
    return np.abs(axis) * half_length + radius * np.sqrt(np.maximum(0., 1. - axis ** 2))


def vertical_clearance(
    opening: ContainerOpening,
    scene: np.ndarray,
    object_pose: np.ndarray,
    tcp_xyz: np.ndarray,
    radius: float,
    half_length: float,
    travel_m: float,
    *,
    margin_m: float = .005,
    tcp_radius_m: float = .023,
) -> tuple[bool, dict]:
    center = opening.local_xy(object_pose[:3, 3])
    axis = opening.pose[:3, :3].T @ object_pose[:3, 2]
    extents = cylinder_half_extent(axis, radius, half_length)
    minimum = center - extents[:2] - margin_m
    maximum = center + extents[:2] + margin_m
    in_footprint = bool(np.all(minimum >= opening.inner_lower_xy)
                        and np.all(maximum <= opening.inner_upper_xy))
    local = opening.local_xy(scene)
    z = scene[:, 2]
    above_floor = z > opening.floor_z + .012
    within_footprint = np.all((local >= minimum) & (local <= maximum), axis=1)
    object_high = object_pose[2, 3] + extents[2] + travel_m + margin_m
    points_in_drop = int(np.count_nonzero(within_footprint & above_floor & (z <= object_high)))
    tcp_local = opening.local_xy(tcp_xyz)
    nearby_tcp = np.linalg.norm(local - tcp_local, axis=1) < tcp_radius_m + margin_m
    points_in_tcp = int(np.count_nonzero(
        nearby_tcp & above_floor & (z >= tcp_xyz[2] - .022)
        & (z <= tcp_xyz[2] + travel_m + .022)
    ))
    floor_samples = int(np.count_nonzero(within_footprint & (np.abs(z - opening.floor_z) < .010)))
    object_bottom = float(object_pose[2, 3] - extents[2])
    clear = in_footprint and points_in_drop == 0 and points_in_tcp == 0 and floor_samples >= 12
    clear = clear and object_bottom > opening.floor_z + .008
    return bool(clear), dict(
        contained_footprint=in_footprint, obstructing_object_points=points_in_drop,
        obstructing_tcp_points=points_in_tcp, floor_samples=floor_samples, object_bottom_m=object_bottom,
        floor_m=opening.floor_z, rim_m=opening.rim_z,
    )


def contained_observation(opening: ContainerOpening, points: np.ndarray) -> bool:
    if len(points) < 25:
        return False
    low, high = np.quantile(opening.local_xy(points), [.05, .95], axis=0)
    bottom, top = np.quantile(points[:, 2], [.05, .95])
    return bool(
        np.all(low >= opening.inner_lower_xy - .012)
        and np.all(high <= opening.inner_upper_xy + .012)
        and opening.floor_z - .012 <= bottom <= opening.floor_z + .043
        and top <= opening.rim_z + .040
    )
