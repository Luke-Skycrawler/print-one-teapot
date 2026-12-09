"""Prepare a simplified, labeled gun interior for the Polyscope viewer.

Requires the workspace's original gun/whistle assets and requirements-analysis.txt.
The simplification tolerance is in the original STL's millimetres.
"""
import argparse
import hashlib
from pathlib import Path

import manifold3d
import numpy as np
import trimesh

from m1911_resonance_experiment import mouth_transform, classify_fixed_patches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerance", type=float, default=.25)
    parser.add_argument("--output", type=Path, default=Path("assets/gun_viewer_example.stl"))
    args = parser.parse_args()
    if not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("tolerance must be positive")
    load = lambda path: trimesh.load(path, force="mesh")
    source = load("assets/interior_gun_remeshed_mouthpiece_on.stl")
    gun = load("assets/interior_gun_remeshed.stl")
    mouth = load("assets/interior_lowpoly.stl")
    barrel = load("assets/m1911_interior_barrel.stl")
    grip = load("assets/m1911_interior_grip.stl")
    transform = mouth_transform(gun, mouth, barrel, grip)
    solid = manifold3d.Manifold(manifold3d.Mesh(
        np.asarray(source.vertices, dtype=np.float32), np.asarray(source.faces, dtype=np.uint32)))
    if solid.status() != manifold3d.Error.NoError:
        raise ValueError(f"Source mesh is not a valid manifold: {solid.status()}")
    reduced = solid.simplify(args.tolerance).to_mesh()
    mesh = trimesh.Trimesh(vertices=reduced.vert_properties[:, :3], faces=reduced.tri_verts,
                           process=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(args.output)
    # STL stores faces in order. Reload the exported file before labeling it.
    mesh = load(args.output)
    patches = classify_fixed_patches(mesh, transform, grip.bounding_box_oriented.primitive.transform)
    if not mesh.is_watertight or any(not patch.any() for patch in patches.values()):
        raise ValueError("Simplification lost a boundary patch or produced an open mesh; reduce tolerance")
    output_masks = args.output.with_suffix(".npz")
    np.savez(output_masks, **patches, mesh_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())
    print(f"Mesh: {args.output}, {len(mesh.faces)} faces")
    print(f"Masks: {output_masks}; " + ", ".join(f"{key}={value.sum()}" for key, value in patches.items()))
    print("Default viewer patches inlet and window are open; bottom is closed.")


if __name__ == "__main__":
    main()
