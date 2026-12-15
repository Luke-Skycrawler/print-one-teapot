"""Prepare the earlier right-handed finger positions for the current viewer.

The holes are idealized zero-thickness pressure-release patches on the
interior, not the previously proposed finite-length printed finger channels.
"""
import argparse
import hashlib
import json
from pathlib import Path

import igl
import numpy as np

from design_io import save_design
from hole_design import Hole, FixedHoleTopology, build_design
from polyscope_viewer import load_masks, load_mesh


def make_example(output):
    mesh_path = Path("assets/gun_viewer_example.stl")
    masks_path = Path("assets/gun_viewer_example.npz")
    positions = json.loads(Path("assets/m1911_side_finger_positions.json").read_text())
    original = Path("assets")/positions["mesh"]
    if hashlib.sha256(original.read_bytes()).hexdigest() != positions["sha256"]:
        raise ValueError("Earlier finger positions do not match their original mesh")
    mesh = load_mesh(mesh_path, .001)
    base_masks = load_masks(masks_path, len(mesh.faces), ["inlet", "window", "bottom"], mesh_path)
    holes = []
    for entry in positions["finger_patches"]:
        source = np.asarray(entry["interior_center"], dtype=float)*.001
        distance, face, closest = igl.point_mesh_squared_distance(source[None, :], mesh.vertices, mesh.faces)
        face = int(np.asarray(face).reshape(-1)[0])
        closest = np.asarray(closest).reshape(-1, 3)[0]
        distance_mm = float(np.sqrt(np.asarray(distance).reshape(-1)[0])*1000)
        if distance_mm > .5 or np.dot(mesh.normals[face], entry["nominal_outward_direction"]) < .9:
            raise ValueError(f"{entry['finger']} position does not match the current gun surface")
        holes.append(Hole(closest, mesh.normals[face].copy(), float(entry["nominal_radius"]),
                          name=entry["finger"]))
        print(f"{entry['finger']}: projected {distance_mm:.3f} mm to face {face}")
    design, masks, hole_masks = build_design(mesh, base_masks, holes)
    topology = FixedHoleTopology(design, masks, hole_masks, holes)
    save_design(output, mesh, base_masks, design, masks, holes, hole_masks,
                [False]*len(holes), {"inlet": True, "window": True, "bottom": False},
                1., topology, [])
    print(f"Saved {len(holes)} holes and {len(design.faces)} faces to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/gun_three_holes.npz"))
    args = parser.parse_args()
    make_example(args.output)
