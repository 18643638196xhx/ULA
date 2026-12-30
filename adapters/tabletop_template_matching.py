"""Match measured demo point clouds against tabletop RGB-D components."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from adapters.cup_target_focus import visual_table_height, world_points_image
from adapters.handover.initial_depth import split_depth_masks
from adapters.unified_perception import _load_demo_template_module
from adapters.unified_vision import TargetObservation


DERIVED_ROOT = Path(__file__).resolve().parents[1] / "derived"
TEMPLATE_ROOT = DERIVED_ROOT / "pointcloud_templates"
_CONTAINER_BANK_PATH = TEMPLATE_ROOT / "place_container_plate" / "container_bank.npz"
_CONTAINER_BANK_KEYS = (
    "bowl_1_points_world", "bowl_2_points_world", "bowl_3_points_world", "bowl_5_points_world",
    "cup_1_points_world", "cup_2_points_world", "cup_3_points_world", "cup_4_points_world",
    "cup_5_points_world", "cup_6_points_world", "cup_7_points_world",
)
_CONTAINER_DEMO_VARIANTS = (
    tuple((_CONTAINER_BANK_PATH, k) for k in _CONTAINER_BANK_KEYS)
    + tuple(
        (DERIVED_ROOT / "perception" /
         f"demo_multiview_template_place_container_plate_both_v1__perc_episode_{episode:07d}__estimate.npz", "cup")
        for episode in (1, 2, 3)
    )
)


@dataclass(frozen=True)
class TabletopMatch:
    mask: np.ndarray
    points: np.ndarray
    center: np.ndarray
    audit: dict

    def as_observation(self, role):
        return TargetObservation(
            key=role, status="ok", required_available=True, fresh=True, points=self.points,
            geometry={"position_world": self.center,
                      "bounds_world": np.quantile(self.points, (0.01, 0.99), axis=0)},
            assignment={"template_match": self.audit},
        )


@lru_cache(maxsize=32)
def _template_record(path, target, planar=False, low=False):
    matcher = _load_demo_template_module()
    arr_name = target if str(target).endswith("_points_world") else f"{target}_points_world"
    label = str(target).removesuffix("_points_world")
    template = matcher._template_record(label, path, arr_name)
    template["foreground_height_m"] = 0.005
    if planar:
        template["points"][:, 2] = 0.0
        template["extent_m"][2] = 1e-6
    if planar or low:
        template["foreground_height_m"] = 0.001
        demo_frame = path.with_name("rgbd.npz")
        if demo_frame.is_file():
            with np.load(demo_frame) as data:
                world, valid = world_points_image(
                    data["depth"], data["intrinsic"], data["world_to_camera"],
                )
            clearance = template["source_centre_world"][2] - visual_table_height(world, valid)
            # Leave 0.1 mm for depth variation around the demonstrated pad surface.
            if clearance > 0:
                template["foreground_height_m"] = float(np.clip(clearance - 0.0001, 0.0005, 0.001))
    return template


def _coarse_template_candidates(templates, match_points, matcher, top_k: int = 4):
    if len(templates) <= top_k:
        return templates
    cand_ext = np.ptp(np.asarray(match_points, dtype=float), axis=0)
    scored = []
    for key, template in templates:
        t_ext = np.asarray(template["extent_m"], dtype=float)
        pen = float(matcher._shape_penalty(t_ext, cand_ext)) + 2.0 * abs(float(t_ext[2]) - float(cand_ext[2]))
        scored.append((pen, key, template))
    scored.sort(key=lambda x: x[0])
    return [(key, template) for _, key, template in scored[:top_k]]


def _rank_templates(candidates, templates, matcher):
    ranked = []
    for mask, measured, center, match_points in candidates:
        scores = []
        shortlist = _coarse_template_candidates(templates, match_points, matcher, top_k=4)
        for key, template in shortlist:
            try:
                result = matcher._match(template, match_points)
            except RuntimeError:
                continue
            if result["accepted"]:
                scores.append((result["cost"], key, template["path"].name))
        if scores:
            cost, key, file = min(scores)
            ranked.append((cost, key, file, mask, measured, center))
    ranked.sort(key=lambda item: item[0])
    if not ranked or ranked[0][0] > 0.15:
        return None
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < 0.04:
        return None
    return ranked[0]


def _outboard_x(points):
    """Return the sign and observed outer edge of a support offset from the table center."""
    if len(points) < 10:
        return None
    x = points[:, 0]
    side = np.sign(np.median(x))
    if side == 0.0:
        return None
    return side, float(np.quantile(side * x, 0.95))


def match_initial_templates(
    depth, intrinsic, world_to_camera, template_path, targets, *,
    target_templates=None, alternate_templates=None, x_sides=None, x_ranges=None,
    planar_targets=(), low_targets=(), outboard_of=None,
):
    """Match measured components against their primary and alternate demo templates."""
    template_path = Path(template_path).resolve()
    if not template_path.is_file():
        return {}
    world, valid = world_points_image(depth, intrinsic, world_to_camera)
    table_z = visual_table_height(world, valid)
    matcher = _load_demo_template_module()
    target_templates = target_templates or {}
    alternate_templates = alternate_templates or {}
    outboard_of = outboard_of or {}
    x_sides = x_sides or {}
    x_ranges = x_ranges or {}
    components_by_height = {}
    matches = {}
    for target in dict.fromkeys((*outboard_of.values(), *targets)):
        planar = target == "pad" or target in planar_targets
        sources = [
            (template_path, key) if isinstance(key, str) else key
            for key in target_templates.get(target, (target,))
        ]
        templates = [
            (key, _template_record(path, key, planar, target in low_targets))
            for path, key in sources if path.is_file()
        ]
        if not templates:
            continue
        min_height = templates[0][1]["foreground_height_m"]
        if min_height not in components_by_height:
            foreground = valid & (world[..., 2] > table_z + min_height)
            components_by_height[min_height] = [
                (mask, world[mask]) for mask in split_depth_masks(foreground, world)
            ]
        candidates = []
        support = matches.get(outboard_of.get(target))
        outboard = _outboard_x(support.points) if support is not None else None
        raw_cands = []
        for mask, measured in components_by_height[min_height]:
            if support is not None:
                overlap = float(np.sum(mask & support.mask)) / max(1, int(np.sum(mask)))
                if overlap > 0.35:
                    continue
            center = np.median(measured, axis=0)
            if target in x_sides and center[0] * x_sides[target] <= 0:
                continue
            if target in x_ranges:
                lower, upper = x_ranges[target]
                if not lower <= center[0] <= upper:
                    continue
            if outboard is not None and outboard[0] * center[0] < outboard[1]:
                continue
            match_points = measured
            if planar:
                if np.quantile(measured[:, 2], 0.95) > table_z + 0.01:
                    continue
                match_points = measured.copy()
                match_points[:, 2] = 0.0
            raw_cands.append((mask, measured, center, match_points))
        # Merge duplicate/overlapping masks before ranking
        for mask, measured, center, match_points in raw_cands:
            merged = False
            for idx, (m_mask, m_meas, m_ctr, m_mp) in enumerate(candidates):
                ov = float(np.sum(mask & m_mask)) / max(1, min(int(np.sum(mask)), int(np.sum(m_mask))))
                if ov > 0.35 or float(np.linalg.norm(center[:2] - m_ctr[:2])) < 0.025:
                    comb_mask = m_mask | mask
                    comb_meas = world[comb_mask]
                    comb_ctr = np.median(comb_meas, axis=0)
                    comb_mp = comb_meas.copy() if planar else comb_meas
                    if planar:
                        comb_mp[:, 2] = 0.0
                    candidates[idx] = (comb_mask, comb_meas, comb_ctr, comb_mp)
                    merged = True
                    break
            if not merged:
                candidates.append((mask, measured, center, match_points))
        selected = _rank_templates(candidates, templates, matcher)
        if selected is None and target in alternate_templates:
            alternatives = [
                (key, _template_record(path, key, planar, target in low_targets))
                for path, key in alternate_templates[target] if path.is_file()
            ]
            if alternatives:
                selected = _rank_templates(candidates, alternatives, matcher)
        if selected is None:
            continue
        cost, key, file, mask, points, center = selected
        name = "bottle" if target == "pillbottle" else target
        source = "clean_demo_pad_footprint" if planar else f"clean_demo_{name}_pointcloud"
        audit = dict(source=source, cost=cost, template=key, template_file=file,
                     table_height_m=table_z, foreground_height_m=min_height)
        matches[target] = TabletopMatch(mask, points, center, audit)
    return matches

_PLACEMENT_SCENES = {
    "place_burger_fries": (("hamburg", "frenchfries", "tray"), {
        "x_sides": {"hamburg": -1, "frenchfries": 1},
        "low_targets": ("tray",),
        "target_templates": {"frenchfries": (
            "frenchfries",
            (TEMPLATE_ROOT / "place_burger_fries/frenchfries_alt.npz", "frenchfries_alt"),
        )},
    }),
    "place_container_plate": (("container", "plate"), {
        "low_targets": ("plate",),
        "target_templates": (
            {"container": tuple((_CONTAINER_BANK_PATH, k) for k in _CONTAINER_BANK_KEYS)}
            if _CONTAINER_BANK_PATH.is_file() else {}
        ),
        "alternate_templates": {"container": _CONTAINER_DEMO_VARIANTS},
        # The clean demos place the container outboard of the plate.
        "outboard_of": {"container": "plate"},
    }),
    "place_dual_shoes": (("left_shoe", "right_shoe", "shoe_box"),
        {"x_sides": {"left_shoe": -1, "right_shoe": 1}, "low_targets": ("shoe_box",)}),
    "place_empty_cup": (("cup", "coaster"), {"low_targets": ("coaster",)}),
    "place_fan": (("fan", "pad"), {}),
    "place_mouse_pad": (("mouse", "target"), {"planar_targets": ("target",)}),
}


def match_placement_scene(task, depth, intrinsic, extrinsic):
    """Localize the placement scene's configured objects from live RGB-D."""
    targets, options = _PLACEMENT_SCENES[task]
    path = TEMPLATE_ROOT / task / "template.npz"
    try:
        return match_initial_templates(depth, intrinsic, extrinsic, path, targets, **options)
    except (ValueError, RuntimeError) as error:
        print(f"[{task}] depth template search unavailable: {error}", flush=True)
        return {}


def estimate_template_first(task, perception, rgb, depth, intrinsic, extrinsic):
    """Seed the two-target perception request before invoking its detector."""
    (object_name, support_name), options = _PLACEMENT_SCENES[task]
    matches = match_placement_scene(task, depth, intrinsic, extrinsic)
    initial_targets = {role: matches[name].as_observation(role)
                       for role, name in (("object", object_name), ("support", support_name))
                       if name in matches}
    estimate = perception.estimate(rgb, depth, intrinsic, extrinsic, initial_targets=initial_targets)
    if "object" not in initial_targets and options.get("outboard_of", {}).get(object_name) == support_name:
        support_points = np.asarray(estimate.coaster_points_world, dtype=float)
        object_points = np.asarray(estimate.cup_points_world, dtype=float)
        outboard = _outboard_x(support_points)
        if outboard is not None and len(object_points):
            side, edge = outboard
            if side * float(np.median(object_points[:, 0])) < edge:
                raise RuntimeError(f"{object_name}_observation_not_outboard_of_{support_name}")
    return estimate
