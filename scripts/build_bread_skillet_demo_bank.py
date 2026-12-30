#!/usr/bin/env python3
"""Compile model-specific RGB-D demonstrations into a visual rule bank."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from build_bread_skillet_demo_tracks_v2 import build_tracks
from adapters.rule_compiler import load_and_compile_rule


def supplement_existing(records, root):
    """Reuse successful native collections for roles missing from new collection."""
    records = list(records)
    covered = {(role, entry["skillet_arm"], entry[f"{role}_model"])
               for entry in records for role in ("bread", "skillet")}
    for scene_path in sorted(root.glob("*/*/place_bread_skillet/*/scene_info.json")):
        for episode, scene in json.loads(scene_path.read_text()).items():
            info = scene.get("info", {})
            if not all(key in info for key in ("{A}", "{B}", "{a}")):
                continue
            arm = info["{a}"]
            bread, skillet = int(info["{B}"].split("base")[-1]), int(info["{A}"].split("base")[-1])
            number = int(episode.split("_")[-1])
            demo = scene_path.parent / "data" / f"episode_{number:07d}.hdf5"
            keys = {("bread", arm, bread), ("skillet", arm, skillet)}
            if not demo.is_file() or keys <= covered:
                continue
            instruction = scene_path.parent / "instruction" / f"episode_{number:07d}.json"
            seed = json.loads(instruction.read_text()).get("seed") if instruction.exists() else None
            records.append(dict(name=f"bread{bread}_skillet{skillet}_{arm}_existing",
                                demo=str(demo), seed=seed, skillet_arm=arm,
                                bread_model=bread, skillet_model=skillet, success=True,
                                source="successful_native_collection", provenance=str(scene_path)))
            covered.update(keys)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--existing-demo-root", type=Path,
                        default=Path("/root/autodl-tmp/data/ula_demo_rgbd"))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = json.loads(args.manifest.read_text())
    entries = []
    records = supplement_existing(source["entries"], args.existing_demo_root)
    for record in records:
        name = record["name"]
        directory = output / name
        tracks = build_tracks(Path(record["demo"]), directory / "tracks")
        subprocess.run([
            sys.executable, str(ROOT / "scripts/extract_demo_primitives.py"),
            "--task", "place_bread_skillet", "--demo", record["demo"],
            "--object", "bread", "--target", "skillet", "--visual-tracks", str(tracks),
            "--output", str(directory / "compiled"),
        ], check=True, cwd=ROOT)
        rule = directory / "compiled/tasks/place_bread_skillet/rule.yaml"
        plan = load_and_compile_rule(rule)
        if not any(s.primitive == "place" for s in plan.stages):
            raise ValueError(f"No reusable placement was extracted for {name}")
        with np.load(tracks, allow_pickle=False) as values:
            np.savez_compressed(directory / "template.npz",
                bread=values["initial_bread_points_world"],
                skillet=values["initial_skillet_points_world"],
                bread_pose=values["pose__bread"][0],
                skillet_pose=values["pose__skillet"][0],
                bowl_pose=values["initial_skillet_bowl_pose"])
        entries.append(dict(record, rule=str(rule), template=str(directory / "template.npz")))
        coverage = {f"{role}_{arm}": sorted({e[f"{role}_model"] for e in entries
                                             if e["skillet_arm"] == arm})
                    for role in ("bread", "skillet") for arm in ("left", "right")}
        (output / "bank.json").write_text(json.dumps({
            "schema": "ula_bread_skillet_visual_demo_bank_v1",
            "selection_inputs": "measured_RGBD_only", "entries": entries,
            "collection_manifest": str(args.manifest.resolve()),
            "coverage_by_skillet_arm": coverage,
            "complete_model_coverage": all(
                coverage[f"{role}_{arm}"] == ([0, 1, 3, 5, 6] if role == "bread" else [0, 1, 2, 3])
                for role in ("bread", "skillet") for arm in ("left", "right")),
        }, indent=2))
        print(f"[demo-bank] compiled {name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
