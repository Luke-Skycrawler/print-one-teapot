"""Reproducible BEM experiments for the M1911 air cavity.

The mouthpiece and grip selections are specific to the workspace geometry.
Requires optional trimesh and manifold3d packages (see requirements-analysis.txt).
Finger channels are capped in the mesh; a mask decides which caps are open.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.linalg import solve

from helmholtz_bem import HelmholtzBEM, TriangleMesh
from resonance import linearized_candidates


def mouth_transform(gun, mouth, barrel, grip):
    """Reconstruct the side-window placement used for this air cavity."""
    frame = barrel.bounding_box_oriented.primitive.transform
    axis = frame[:3, 2]
    origin = frame[:3, 3]
    tip = origin + axis*np.min((gun.vertices-origin) @ axis)
    side = grip.bounding_box_oriented.primitive.transform[:3, 0].copy()
    side -= axis*np.dot(side, axis)
    side /= np.linalg.norm(side)
    z = -np.cross(axis, side)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack([axis, -side, z])
    transform[:3, 3] = tip+side*10.33-z*16.5-axis*mouth.bounds[0, 0]
    return transform


def classify_fixed_patches(mesh, transform, grip_transform):
    """Identify the two mouth openings and the magazine bottom by position."""
    c, n = mesh.triangles_center, mesh.face_normals
    mouth_c = (c-transform[:3, 3]) @ transform[:3, :3]
    mouth_n = n @ transform[:3, :3]
    grip_c = (c-grip_transform[:3, 3]) @ grip_transform[:3, :3]
    grip_n = n @ grip_transform[:3, :3]
    inlet = ((mouth_c[:, 0] < 1) & (mouth_n[:, 0] < -.7)
             & (mouth_c[:, 1] > .5) & (mouth_c[:, 1] < 3.5)
             & (mouth_c[:, 2] > 8) & (mouth_c[:, 2] < 18))
    window = ((abs(mouth_c[:, 1]-.2) < .6) & (mouth_n[:, 1] < -.7)
              & (mouth_c[:, 0] > 27) & (mouth_c[:, 0] < 34))
    bottom = (grip_c[:, 2] > 45) & (grip_n[:, 2] > .7)
    return {"inlet": inlet, "window": window, "bottom": bottom}


def add_finger_ports(mesh, entries, radius=3.0, overlap=1.5, sections=24):
    """Add capped cylindrical air channels from the grip to the exterior.

    Positions and lengths are in STL units. The end cap, not the cylindrical
    wall, is the open/closed boundary. The channel extends into the cavity to
    guarantee an overlap and ends at the sampled exterior position.
    """
    for entry in entries:
        center = np.asarray(entry["interior_center"], dtype=float)
        direction = np.asarray(entry["nominal_outward_direction"], dtype=float)
        direction /= np.linalg.norm(direction)
        length = float(entry["distance_to_exterior"])
        if radius <= 0 or overlap <= 0 or length <= 0:
            raise ValueError("port dimensions must be positive")
        transform = trimesh.geometry.align_vectors([0, 0, 1], direction)
        transform[:3, 3] = center+direction*(length-overlap)/2
        port = trimesh.creation.cylinder(radius=radius, height=length+overlap,
                                         sections=sections, transform=transform)
        mesh = trimesh.boolean.union([mesh, port], engine="manifold")
        if not mesh.is_watertight or len(mesh.split(only_watertight=False)) != 1:
            raise ValueError("finger port did not form one closed air volume")
    return mesh


def classify_finger_caps(mesh, entries, radius=3.0):
    c, n = mesh.triangles_center, mesh.face_normals
    masks = {}
    for entry in entries:
        center = np.asarray(entry["interior_center"], dtype=float)
        direction = np.asarray(entry["nominal_outward_direction"], dtype=float)
        direction /= np.linalg.norm(direction)
        length = float(entry["distance_to_exterior"])
        relative = c-center
        axial = relative @ direction
        radial = np.linalg.norm(relative-axial[:, None]*direction, axis=1)
        masks[entry["finger"]] = ((abs(axial-length) < .15)
                                  & (n @ direction > .95) & (radial < radius+.2))
    return masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=Path("assets/interior_gun_remeshed_mouthpiece_on.stl"))
    parser.add_argument("--simplify-tolerance", type=float, default=.1, help="maximum geometric deviation in STL units; 0 disables")
    parser.add_argument("--bottom", choices=["open", "closed"], default="closed")
    parser.add_argument("--finger-ports", action="store_true", help="include three capped 3 mm radius channels")
    parser.add_argument("--open-fingers", nargs="*", choices=["middle", "ring", "pinky"], default=[])
    parser.add_argument("--frequency-hz", type=float, default=200)
    parser.add_argument("--mouth-rotation-deg", type=float, default=0,
                        help="mouthpiece rotation about the barrel axis; positive is clockwise looking from muzzle toward grip")
    parser.add_argument("--scan-hz", nargs="+", type=float,
                        help="instead of eigenvalue iteration, run a driven response scan at these frequencies")
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--quadrature-order", type=int, default=8)
    parser.add_argument("--backend", choices=["scipy", "matlab"], default="scipy")
    parser.add_argument("--device", default=None)
    parser.add_argument("--export-mesh", type=Path)
    parser.add_argument("--export-masks", type=Path)
    args = parser.parse_args()
    if args.open_fingers and not args.finger_ports:
        parser.error("--open-fingers requires --finger-ports")
    if not np.isfinite(args.frequency_hz) or args.frequency_hz <= 0 or args.iterations < 1 or not np.isfinite(args.simplify_tolerance) or args.simplify_tolerance < 0 or not np.isfinite(args.mouth_rotation_deg):
        parser.error("frequency and iterations must be positive; simplification tolerance must be nonnegative")
    mesh = trimesh.load(args.mesh, force="mesh")
    gun = trimesh.load("assets/interior_gun_remeshed.stl", force="mesh")
    mouth = trimesh.load("assets/interior_lowpoly.stl", force="mesh")
    barrel = trimesh.load("assets/m1911_interior_barrel.stl", force="mesh")
    grip = trimesh.load("assets/m1911_interior_grip.stl", force="mesh")
    transform = mouth_transform(gun, mouth, barrel, grip)
    if args.mouth_rotation_deg:
        frame = barrel.bounding_box_oriented.primitive.transform
        axis, origin = frame[:3, 2], frame[:3, 3]
        tip = origin + axis*np.min((gun.vertices-origin) @ axis)
        rotation = trimesh.transformations.rotation_matrix(np.deg2rad(args.mouth_rotation_deg),
                                                            axis, point=tip)
        transform = rotation @ transform
    if args.simplify_tolerance:
        import manifold3d
        manifold = manifold3d.Manifold(manifold3d.Mesh(np.asarray(mesh.vertices, dtype=np.float32),
                                                       np.asarray(mesh.faces, dtype=np.uint32)))
        if manifold.status() != manifold3d.Error.NoError:
            raise ValueError(f"cannot simplify mesh: {manifold.status()}")
        simplified = manifold.simplify(args.simplify_tolerance).to_mesh()
        mesh = trimesh.Trimesh(vertices=simplified.vert_properties[:, :3], faces=simplified.tri_verts)
    entries = json.loads(Path("assets/m1911_side_finger_positions.json").read_text())["finger_patches"]
    if args.finger_ports:
        mesh = add_finger_ports(mesh, entries)
    if args.export_mesh:
        args.export_mesh.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(args.export_mesh)
        # Masks must use the same face order as a consumer loading this STL.
        mesh = trimesh.load(args.export_mesh, force="mesh")
    patches = classify_fixed_patches(mesh, transform, grip.bounding_box_oriented.primitive.transform)
    if args.finger_ports:
        patches.update(classify_finger_caps(mesh, entries))
    for name, patch in patches.items():
        if not patch.any():
            raise ValueError(f"no triangles identified for {name}; inspect geometry and selection")
    mask = patches["inlet"] | patches["window"]
    if args.bottom == "open":
        mask |= patches["bottom"]
    for name in args.open_fingers:
        mask |= patches[name]
    if args.export_masks:
        args.export_masks.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.export_masks, **patches, dirichlet=mask)
    mesh_bem = TriangleMesh(mesh.vertices*.001, mesh.faces)
    print(f"panels={len(mask)} bottom={args.bottom} finger_ports={args.finger_ports} "
          f"open_fingers={args.open_fingers}", flush=True)
    print("patch areas (STL units squared):", {key: round(float(mesh.area_faces[value].sum()), 3) for key, value in patches.items()}, flush=True)
    if args.scan_hz:
        if any(not np.isfinite(f) or f <= 0 for f in args.scan_hz):
            parser.error("scan frequencies must be finite and positive")
        for frequency in args.scan_hz:
            bem = HelmholtzBEM(mesh_bem, 2*np.pi*frequency/343, domain="interior",
                               device=args.device, quadrature_order=args.quadrature_order)
            a, rhs = bem.mixed_system(mask, u=0, q=1)
            a[:, mask] /= .05
            unknown = solve(a, rhs, check_finite=False, overwrite_a=True, overwrite_b=True)
            weight = mesh_bem.areas[~mask]
            pressure = unknown[~mask]
            rms = np.sqrt(np.sum(weight*np.abs(pressure)**2)/np.sum(weight))
            print(f"frequency_hz={frequency:.6f} wall_pressure_rms={rms:.8g}", flush=True)
        return
    k = 2*np.pi*args.frequency_hz/343
    previous = None
    for i in range(args.iterations):
        bem = HelmholtzBEM(mesh_bem, k, domain="interior", device=args.device,
                           quadrature_order=args.quadrature_order)
        a, _ = bem.mixed_system(mask)
        a[:, mask] /= .05
        if previous is not None:
            residual = np.linalg.norm(a @ previous)/(np.linalg.norm(a, ord=np.inf)*np.linalg.norm(previous))
            print(f"reassembled_residual={residual:.8g}", flush=True)
        bem.S = bem.D = bem.H = None
        gc.collect()
        derivative = bem.mixed_matrix_k_derivative(mask)
        derivative[:, mask] /= .05
        delta, vectors = linearized_candidates(a, derivative, count=3, backend=args.backend)
        print(f"iteration={i} start_hz={k*343/(2*np.pi):.6f} candidate_hz={(k+delta[0])*343/(2*np.pi)}", flush=True)
        k += delta[0].real
        if k <= 0:
            raise ValueError("iteration left the positive real-wavenumber range")
        previous = vectors[:, 0]
        del a, derivative, bem
        gc.collect()


if __name__ == "__main__":
    main()
