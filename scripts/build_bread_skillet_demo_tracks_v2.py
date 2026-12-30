#!/usr/bin/env python3
"""Build dual-arm dynamic RGB-D visual tracks for place_bread_skillet (v2).

Both ``skillet`` and ``bread`` are tracked dynamically (no ``static_entities``),
using the unified canonical ``bowl_center -> handle_center`` frame from
``adapters.unified_plan_a.skillet_geometry`` so offline rule extraction and
runtime Plan A share the exact same coordinate convention.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adapters.cup_target_focus import world_points_image
from adapters.demo_primitive_extraction import ExtractionConfig, detect_arm_events, pose_matrix
from adapters.unified_plan_a.skillet_geometry import fit_skillet_canonical_frame


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _world_to_camera(cam2world_gl: np.ndarray) -> np.ndarray:
    return np.diag([1.0, -1.0, -1.0, 1.0]) @ np.linalg.inv(np.asarray(cam2world_gl, dtype=float))


def build_tracks(demo_path: Path, output_dir: Path, *, overwrite: bool = False) -> Path:
    demo_path = demo_path.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists() and not overwrite:
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    demo_hash = _digest(demo_path)
    with h5py.File(demo_path, "r") as f:
        freq = float(f["additional_info/frequency"][()])
        left_ee = np.asarray(f["state/left_ee_poses"], dtype=float)
        right_ee = np.asarray(f["state/right_ee_poses"], dtype=float)
        left_g = np.asarray(f["state/left_ee_joint_states"], dtype=float).reshape(-1)
        right_g = np.asarray(f["state/right_ee_joint_states"], dtype=float).reshape(-1)
        n_frames = len(left_ee)

        depth = np.asarray(f["vision/cam_head/depths"][0], dtype=float)
        intr = np.asarray(f["vision/cam_head/intrinsic_matrix"][0], dtype=float)
        ext = _world_to_camera(f["vision/cam_head/extrinsics_matrix"][0])
        world, valid = world_points_image(depth, intr, ext)

    ws = (
        valid
        & (np.abs(world[:, :, 0]) < 0.35)
        & (world[:, :, 1] > -0.25)
        & (world[:, :, 1] < 0.15)
        & (world[:, :, 2] > 0.65)
        & (world[:, :, 2] < 0.85)
    )
    table_z = float(np.percentile(world[ws, 2], 25))
    fg = ws & (world[:, :, 2] > table_z + 0.004) & (world[:, :, 2] < table_z + 0.20)
    lbl, n_comp = ndimage.label(fg)
    comps = sorted(
        [(int((lbl == lab).sum()), lab) for lab in range(1, n_comp + 1) if int((lbl == lab).sum()) >= 100],
        reverse=True,
    )
    if len(comps) < 2:
        raise RuntimeError(f"Expected >=2 foreground objects (skillet & bread), found {len(comps)}")

    skillet_pts = world[lbl == comps[0][1]]
    bread_pts = world[lbl == comps[1][1]]

    T_skillet_0, T_bowl_0, sk_info = fit_skillet_canonical_frame(skillet_pts)
    if T_skillet_0 is None or T_bowl_0 is None:
        raise RuntimeError(f"Canonical skillet frame extraction failed: {sk_info}")

    T_bread_0 = np.eye(4, dtype=float)
    T_bread_0[:3, 3] = np.median(bread_pts, axis=0)

    # Determine which arm grasps skillet vs bread from EE proximity at grasp closure
    cfg = ExtractionConfig()
    ev_l = detect_arm_events(left_ee, left_g, freq, cfg)["events"]
    ev_r = detect_arm_events(right_ee, right_g, freq, cfg)["events"]
    close_l = next(e for e in ev_l if e["kind"] == "gripper_close")
    close_r = next(e for e in ev_r if e["kind"] == "gripper_close")
    open_l = next((e for e in ev_l if e["kind"] == "gripper_open"), None)
    open_r = next((e for e in ev_r if e["kind"] == "gripper_open"), None)

    sk_arm = "right" if T_skillet_0[0, 3] > 0.0 else "left"
    br_arm = "left" if sk_arm == "right" else "right"
    ee_map = {"left": left_ee, "right": right_ee}
    close_map = {"left": close_l, "right": close_r}
    open_map = {"left": open_l, "right": open_r}

    sk_grasp_f = int(close_map[sk_arm]["end_frame"])
    br_grasp_f = int(close_map[br_arm]["end_frame"])
    br_rel_f = int(open_map[br_arm]["start_frame"]) if open_map[br_arm] is not None else n_frames - 1

    T_ee_sk_grasp_inv = np.linalg.inv(pose_matrix(ee_map[sk_arm][sk_grasp_f]))
    T_ee_br_grasp_inv = np.linalg.inv(pose_matrix(ee_map[br_arm][br_grasp_f]))

    pose_skillet = np.zeros((n_frames, 4, 4), dtype=float)
    pose_bread = np.zeros((n_frames, 4, 4), dtype=float)
    for t in range(n_frames):
        if t <= sk_grasp_f:
            pose_skillet[t] = T_skillet_0
        else:
            pose_skillet[t] = pose_matrix(ee_map[sk_arm][t]) @ T_ee_sk_grasp_inv @ T_skillet_0

        if t <= br_grasp_f:
            pose_bread[t] = T_bread_0
        elif t <= br_rel_f:
            pose_bread[t] = pose_matrix(ee_map[br_arm][t]) @ T_ee_br_grasp_inv @ T_bread_0
        else:
            pose_bread[t] = pose_bread[br_rel_f]

    metadata = {
        "demo_sha256": demo_hash,
        "world_frame": "world",
        "units": "m",
        "source": "unified_canonical_skillet_frame_and_proprioceptive_rigid_propagation",
        "static_entities": [],
        "skillet_arm": sk_arm,
        "bread_arm": br_arm,
        "skillet_grasp_frame": sk_grasp_f,
        "bread_grasp_frame": br_grasp_f,
        "bread_release_frame": br_rel_f,
        "table_z_m": round(table_z, 5),
        "skillet_canonical_frame": sk_info,
        "uses_CAD": False,
        "uses_object_truth": False,
    }

    tracks_path = output_dir / "tracks.npz"
    np.savez_compressed(
        tracks_path,
        frame_indices=np.arange(n_frames, dtype=np.int64),
        pose__skillet=pose_skillet,
        pose__bread=pose_bread,
        initial_skillet_points_world=skillet_pts.astype(np.float32),
        initial_bread_points_world=bread_pts.astype(np.float32),
        initial_skillet_bowl_pose=T_bowl_0,
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(f"[tracks_v2] wrote {tracks_path} (sk_arm={sk_arm}, yaw={sk_info['yaw_deg']}deg, handle_len={sk_info['handle_length_m']}m)")
    return tracks_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    build_tracks(args.demo, args.output, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
