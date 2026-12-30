"""Select and compose bread/skillet rules from measured demonstration surfaces.

Model labels annotate the offline templates. Selection receives only current
RGB-D point clouds, a visually inferred arm assignment and visual frames.
"""
from __future__ import annotations

from dataclasses import replace
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from adapters.cup_target_focus import world_points_image
from adapters.rule_compiler import load_and_compile_rule


@contextmanager
def evaluation_scene_models(models):
    """Set identities only while constructing a controlled collection/eval scene."""
    if models is None:
        yield
        return
    bread, skillet = models
    if bread not in (0, 1, 3, 5, 6) or skillet not in (0, 1, 2, 3):
        raise ValueError("Unknown controlled-scene bread/skillet model")
    original = np.random.choice

    def choice(values, size=None, replace=True, p=None):
        array = np.asarray(values)
        if size is None and array.shape == (5,) and np.array_equal(array, [0, 1, 3, 5, 6]):
            return int(bread)
        if size is None and array.shape == (4,) and np.array_equal(array, [0, 1, 2, 3]):
            return int(skillet)
        return original(values, size=size, replace=replace, p=p)

    np.random.choice = choice
    try:
        yield
    finally:
        np.random.choice = original


def scene_components(depth, intrinsic, extrinsic, table_z):
    world, valid = world_points_image(depth, intrinsic, extrinsic)
    mask = (valid & (abs(world[..., 0]) < .42) & (world[..., 1] > -.34)
            & (world[..., 1] < .26) & (world[..., 2] > table_z + .004)
            & (world[..., 2] < table_z + .20))
    labels, count = ndimage.label(mask)
    return [world[labels == label] for label in range(1, count + 1)
            if np.count_nonzero(labels == label) >= 60]


def component_near(components, semantic_points):
    center = np.median(semantic_points, axis=0)
    nearest = min(components, key=lambda p: np.linalg.norm(np.median(p, axis=0)[:2] - center[:2]),
                  default=None)
    if nearest is None or np.linalg.norm(np.median(nearest, axis=0)[:2] - center[:2]) > .08:
        return np.asarray(semantic_points)
    return nearest


def shape_descriptor(points):
    """Yaw/translation-invariant observed size, in metres, including thickness."""
    points = np.asarray(points, dtype=float)
    xy_variance = np.maximum(np.linalg.eigvalsh(np.cov(points[:, :2].T)), 0.)
    height = float(np.quantile(points[:, 2], .98) - np.quantile(points[:, 2], .02))
    return np.r_[np.sqrt(xy_variance), height]


def match_upright_surface(reference, observed):
    """Fit table-supported initial surfaces using yaw and translation only.

    Unconstrained 3-D ICP can tilt one partial surface into another and reject
    the correct model. Initial tabletop model selection needs planar heading.
    """
    def sample(points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Expected finite measured Nx3 surface")
        _, indices = np.unique(np.floor(points / .003).astype(np.int64), axis=0, return_index=True)
        points = points[np.sort(indices)]
        if len(points) > 600:
            points = points[np.linspace(0, len(points) - 1, 600).astype(int)]
        return points

    reference, observed = sample(reference), sample(observed)
    if min(len(reference), len(observed)) < 25:
        return None, {"accepted": False, "reason": "too_few_surface_points"}
    source_tree, target_tree = cKDTree(reference), cKDTree(observed)
    candidates = []
    for yaw in np.linspace(-np.pi, np.pi, 12, endpoint=False):
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
        translation = np.median(observed, axis=0) - rotation @ np.median(reference, axis=0)
        previous = float("inf")
        for _ in range(30):
            distances, nearest = source_tree.query((observed - translation) @ rotation)
            keep = distances <= min(.035, float(np.quantile(distances, .8))) + 1e-12
            if keep.sum() < 25:
                break
            source, target = reference[nearest[keep]], observed[keep]
            a, b = source.mean(axis=0), target.mean(axis=0)
            u, _, vt = np.linalg.svd((source[:, :2] - a[:2]).T @ (target[:, :2] - b[:2]))
            if np.linalg.det(vt.T @ u.T) < 0:
                vt[-1] *= -1
            rotation[:2, :2] = vt.T @ u.T
            translation = b - rotation @ a
            error = float(np.mean(distances[keep] ** 2))
            if abs(previous - error) < 1e-9:
                break
            previous = error
        distances, _ = source_tree.query((observed - translation) @ rotation)
        reverse, _ = target_tree.query(reference @ rotation.T + translation)
        rmse = float(np.sqrt(np.mean(np.sort(distances)[:max(25, int(.8 * len(distances)))] ** 2)))
        overlap, reference_overlap = float(np.mean(distances <= .012)), float(np.mean(reverse <= .012))
        if rmse > .012 or overlap < .45 or reference_overlap < .30:
            continue
        quality = dict(trimmed_rmse_m=rmse, observation_overlap=overlap,
                       reference_overlap=reference_overlap, inferred_tilt_deg=0., accepted=True)
        score = rmse + .01 * (1 - overlap) + .01 * (1 - reference_overlap)
        motion = np.eye(4)
        motion[:3, :3], motion[:3, 3] = rotation, translation
        candidates.append((score, motion, quality))
    if not candidates:
        return None, {"accepted": False, "reason": "no_upright_surface_match"}
    _, motion, quality = min(candidates, key=lambda candidate: candidate[0])
    return motion, quality


def compose_model_plan(skillet_plan, bread_plan, demo_bowl_in_skillet, current_bowl_in_skillet):
    """Retain the skillet schedule; substitute bread geometry without losing dependencies."""
    donors = {(stage.primitive, stage.role): stage for stage in bread_plan.stages
              if stage.object_name == "bread"}
    stages = []
    for stage in skillet_plan.stages:
        if stage.object_name != "bread":
            stages.append(stage)
            continue
        donor = donors[(stage.primitive, stage.role)]
        if donor.arm != stage.arm:
            raise ValueError("Model-specific donors must use the same arm assignment")
        relations = dict(donor.relations)
        if stage.primitive == "place":
            goal = relations["goal"]
            if goal.reference != "skillet":
                raise ValueError("Expected a bread goal relative to the skillet")
            bowl_goal = np.linalg.solve(demo_bowl_in_skillet,
                                        np.asarray(goal.T_reference_controlled))
            transferred = current_bowl_in_skillet @ bowl_goal
            relations["goal"] = replace(goal, T_reference_controlled=transferred.tolist(),
                                         source=f"{goal.source}:model_specific_bowl_transfer")
        stages.append(replace(donor, stage_id=stage.stage_id, depends_on=stage.depends_on,
                              child_ids=stage.child_ids, relations=relations,
                              principal_axis_alignment=None))
    return replace(skillet_plan, stages=tuple(stages),
                   source_path=f"model_bank:skillet={skillet_plan.source_path};bread={bread_plan.source_path}")


class BreadSkilletDemoBank:
    def __init__(self, path):
        self.path = Path(path).resolve()
        document = json.loads(self.path.read_text())
        if document.get("schema") != "ula_bread_skillet_visual_demo_bank_v1":
            raise ValueError("Unsupported bread/skillet demo bank")
        self.entries = document["entries"]
        if not self.entries:
            raise ValueError("Empty demo bank")
        self.templates = {}
        self.plans = {}
        for entry in self.entries:
            with np.load(entry["template"], allow_pickle=False) as values:
                self.templates[entry["name"]] = {key: values[key].copy() for key in values.files}
            self.plans[entry["name"]] = load_and_compile_rule(entry["rule"])

    def match(self, role, points, skillet_arm):
        points = np.asarray(points, dtype=float)
        candidates, seen = [], set()
        observed_shape = shape_descriptor(points)
        for entry in self.entries:
            model = entry[f"{role}_model"]
            if entry["skillet_arm"] != skillet_arm or model in seen:
                continue
            seen.add(model)
            template = self.templates[entry["name"]]
            motion, selected = match_upright_surface(template[role], points)
            if motion is None:
                continue
            registration_score = (selected["trimmed_rmse_m"]
                     + .01 * (1 - selected["observation_overlap"])
                     + .01 * (1 - selected["reference_overlap"]))
            # A small local surface can fit a different model well after ICP
            # trimming. Also compare overall width, length and thickness,
            # all expressed in metres and independent of table position/yaw.
            reference_shape = shape_descriptor(template[role])
            shape_distance = float(np.linalg.norm(reference_shape - observed_shape))
            score = registration_score + shape_distance
            selected = dict(selected, registration_score_m=registration_score,
                            shape_descriptor_distance_m=shape_distance,
                            reference_shape_m=reference_shape.tolist(),
                            observed_shape_m=observed_shape.tolist())
            candidates.append((score, entry, motion, selected))
        if not candidates:
            raise RuntimeError(f"No {role} demonstration matched the observed surface for {skillet_arm}")
        candidates.sort(key=lambda item: item[0])
        score, entry, motion, quality = candidates[0]
        audit = dict(role=role, selected_demo=entry["name"], model_label=entry[f"{role}_model"],
                     score=score, quality=quality, selection_uses_object_truth=False,
                     alternatives=[dict(demo=e["name"], model_label=e[f"{role}_model"], score=s)
                                   for s, e, _, _ in candidates[:4]])
        return entry, motion, audit

    def select(self, bread_points, skillet_points, skillet_arm, skillet_pose, bowl_pose):
        bread, motion, bread_audit = self.match("bread", bread_points, skillet_arm)
        skillet, _, skillet_audit = self.match("skillet", skillet_points, skillet_arm)
        template = self.templates[bread["name"]]
        bread_pose = motion @ template["bread_pose"]
        # Initial bread frames are demo-world aligned. Relative template motion
        # supplies yaw; symmetric objects do not support a unique heading.
        covariance = np.cov(np.asarray(bread_points)[:, :2].T)
        eigenvalues = np.linalg.eigvalsh(covariance)
        aspect = float(np.sqrt(max(eigenvalues[-1], 1e-12) / max(eigenvalues[0], 1e-12)))
        yaw = np.arctan2(motion[1, 0], motion[0, 0])
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2 if aspect >= 1.35 else 0.0
        c, s = np.cos(yaw), np.sin(yaw)
        bread_pose[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        bread_audit.update(relative_yaw_deg=float(np.degrees(yaw)), observed_xy_aspect=aspect)
        demo_bowl = np.linalg.solve(template["skillet_pose"], template["bowl_pose"])
        current_bowl = np.linalg.solve(skillet_pose, bowl_pose)
        plan = compose_model_plan(self.plans[skillet["name"]], self.plans[bread["name"]],
                                  demo_bowl, current_bowl)
        return plan, bread_pose, {"bread": bread_audit, "skillet": skillet_audit,
                                  "bank": str(self.path), "uses_object_truth": False,
                                  "matcher_version": "upright_shape_and_trimmed_icp_v3"}
