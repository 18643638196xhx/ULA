"""RGB-D aperture measurement and incremental motion for hanging_mug."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from adapters.cup_target_focus import world_points_image
from traditional_place_empty_cup.geometry import depth_to_metres, homogeneous_transform


@dataclass(frozen=True)
class Aperture:
    center: np.ndarray
    normal: np.ndarray
    radius: float
    half_thickness: float
    plane_error: float
    camera: str


def capture_view(task, name):
    if name != "observer_camera":
        return task.get_camera_observation(name)
    from envs.camera.camera import geometric_depth_mm

    task._update_render()
    camera = task.cameras.observer_camera
    camera.take_picture()
    return {
        "depth": geometric_depth_mm(camera.get_picture("Position")),
        "intrinsic_cv": camera.get_intrinsic_matrix(),
        "extrinsic_cv": camera.get_extrinsic_matrix(),
    }


def _pixel_rays(pixels, intr, extr):
    x, y = pixels.T
    directions = np.linalg.solve(intr, np.vstack((x, y, np.ones_like(x)))).T
    return directions @ extr[:3, :3]


def measure_aperture(name, view, background, prior, prior_normal):
    """Measure a closed opening and its plane from a small region in one RGB-D view."""
    depth = view["depth"]
    intr = np.asarray(view["intrinsic_cv"], dtype=float)
    extr = homogeneous_transform(view["extrinsic_cv"])
    camera_prior = extr[:3, :3] @ prior + extr[:3, 3]
    if camera_prior[2] <= 0:
        return None
    uv = (intr @ camera_prior)[:2] / camera_prior[2]
    radius_px = 0.065 * max(intr[0, 0], intr[1, 1]) / camera_prior[2]
    height, width = depth.shape
    lo = np.maximum(np.floor(uv - radius_px).astype(int), (0, 0))
    hi = np.minimum(np.ceil(uv + radius_px).astype(int) + 1, (width, height))
    if np.any(hi - lo < 7):
        return None

    roi = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
    local_intr = intr.copy()
    local_intr[:2, 2] -= lo
    world, valid = world_points_image(depth[roi], local_intr, extr)
    delta = world - prior
    foreground = (
        valid & (np.linalg.norm(delta, axis=-1) < 0.065)
        & (np.abs(delta @ prior_normal) < 0.030)
    )
    metres = depth_to_metres(depth)[roi]
    static = np.zeros_like(foreground)
    if background is not None:
        static = np.abs(metres - background[roi]) < 0.003
        foreground &= ~static

    camera_position = -extr[:3, :3].T @ extr[:3, 3]
    # Repair short silhouette gaps from mixed-depth pixels at the rod/handle edge.
    outline = ndimage.binary_closing(foreground, iterations=2) | foreground
    labels, count = ndimage.label(ndimage.binary_fill_holes(outline) & ~outline)
    candidates = []
    for label in range(1, count + 1):
        opening = labels == label
        ys, xs = np.where(opening)
        if len(xs) < 5 or min(np.ptp(xs), np.ptp(ys)) < 2:
            continue
        band = ndimage.binary_dilation(opening, iterations=2) & foreground
        surface = world[band]
        if len(surface) < 12:
            continue
        midpoint = np.median(surface, axis=0)
        _, singular, axes = np.linalg.svd(surface - midpoint, full_matrices=False)
        if singular[1] < 0.005:
            continue
        normal = axes[-1]
        if normal @ prior_normal < 0:
            normal = -normal
        if normal @ prior_normal < 0.75:
            continue
        spread = (surface - midpoint) @ normal
        plane_error = float(np.quantile(np.abs(spread), 0.75))
        if plane_error > 0.006:
            continue
        pixels = np.column_stack((xs, ys))
        center_px = pixels.mean(axis=0)
        border = opening & ~ndimage.binary_erosion(opening)
        by, bx = np.where(border)
        rays = _pixel_rays(np.vstack((center_px, np.column_stack((bx, by)))), local_intr, extr)
        divisor = rays @ normal
        if np.min(np.abs(divisor)) < 0.30:
            continue
        hits = camera_position + rays * (((midpoint - camera_position) @ normal) / divisor)[:, None]
        center = hits[0]
        distance = float(np.linalg.norm(center - prior))
        radius = float(np.min(np.linalg.norm(hits[1:] - center, axis=1)))
        if distance > 0.040 or not 0.004 <= radius <= 0.026:
            continue
        # A real aperture shows through to background pixels. A region of
        # missing depth or shallow recess in the jaw should not drive motion.
        plane_depth = ((midpoint - camera_position) @ normal) / (
            _pixel_rays(pixels, local_intr, extr) @ normal
        )
        visible_through = valid[opening].copy()
        visible_through &= ((metres[opening] - plane_depth > 0.006) | static[opening])
        if visible_through.mean() < 0.70:
            continue
        estimate = Aperture(
            center=center,
            normal=normal,
            radius=radius,
            half_thickness=float(np.clip(np.quantile(np.abs(spread), 0.9), 0.003, 0.012)),
            plane_error=plane_error,
            camera=name,
        )
        candidates.append((distance + 2 * plane_error, estimate))

    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def fit_peg(points, hook):
    """Refine the hook frame and radius from the visible straight branch."""
    offsets = np.asarray(points) - hook[:3, 3]
    axis = hook[:3, 1]
    along = offsets @ axis
    radial = np.linalg.norm(offsets - along[:, None] * axis, axis=1)
    branch = np.asarray(points)[(along < -0.004) & (along > -0.070) & (radial < 0.012)]
    if len(branch) < 20:
        return None
    center = branch.mean(axis=0)
    offsets = branch - center
    _, singular, axes = np.linalg.svd(offsets, full_matrices=False)
    rod = axes[0] * (1 if axes[0] @ axis >= 0 else -1)
    if rod @ axis < 0.94 or singular[0] < 2 * singular[1]:
        return None
    span = offsets @ rod
    radial = np.linalg.norm(offsets - span[:, None] * rod, axis=1)
    radius = max(0.003, float(np.quantile(radial, 0.90)))
    up = hook[:3, 2] - (hook[:3, 2] @ rod) * rod
    up /= np.linalg.norm(up)
    refined = hook.copy()
    refined[:3, :3] = np.column_stack((np.cross(rod, up), rod, up))
    refined[:3, 3] = center + ((hook[:3, 3] - center) @ rod) * rod
    return refined, radius


def alignment(aperture, hook):
    axis = hook[:3, 1]
    delta = aperture.center - hook[:3, 3]
    axial = float(delta @ axis)
    lateral = delta - axial * axis
    normal = aperture.normal if aperture.normal @ axis >= 0 else -aperture.normal
    angle = float(np.arccos(np.clip(normal @ axis, -1, 1)))
    return axial, lateral, normal, angle


def servo_step(ee, aperture, hook, radial_tol):
    """Align without advancing, or advance at most five millimetres on axis."""
    axial, lateral, normal, angle = alignment(aperture, hook)
    axis = hook[:3, 1]
    target = ee.copy()
    if np.linalg.norm(lateral) > radial_tol or angle > np.deg2rad(8):
        distance = np.linalg.norm(lateral)
        if distance > radial_tol:
            target[:3, 3] -= lateral * min(1, 0.005 / distance)
        if angle > np.deg2rad(8):
            cross = np.cross(normal, axis)
            correction = Rotation.from_rotvec(cross / np.linalg.norm(cross) * min(angle, np.deg2rad(5)))
            target[:3, :3] = correction.as_matrix() @ ee[:3, :3]
            target[:3, 3] += correction.apply(ee[:3, 3] - aperture.center) - (ee[:3, 3] - aperture.center)
        return target, "align"
    if axial <= -(aperture.half_thickness + 0.010):
        return None, "through"
    depth = axial + aperture.half_thickness + 0.010
    target[:3, 3] -= axis * min(0.005, max(0.003, depth))
    return target, "advance"
