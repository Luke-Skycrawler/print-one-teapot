"""Run an analytical sphere benchmark in the conda 'warp' environment."""

import argparse
import json
from pathlib import Path

import numpy as np

from helmholtz_bem import HelmholtzBEM, TriangleMesh, outgoing_point_source, plane_wave


def relative_l2(numerical, exact, weights=None):
    if weights is None:
        weights = np.ones(len(exact))
    return float(np.sqrt(np.sum(weights*np.abs(numerical-exact)**2)
                         / np.sum(weights*np.abs(exact)**2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=Path(__file__).parent/"assets/sphere.obj")
    parser.add_argument("--k", type=float, default=10.0, help="real wavenumber in inverse mesh units")
    parser.add_argument("--domain", choices=["interior", "exterior"], default="exterior")
    parser.add_argument("--bc", choices=["dirichlet", "neumann"], default="dirichlet")
    parser.add_argument("--device", default=None, help="cpu or cuda:0 (default: Warp preferred device)")
    parser.add_argument("--quadrature-order", type=int, default=8)
    parser.add_argument("--singular-order", type=int, default=24)
    parser.add_argument("--refinements", type=int, nargs="+", default=[0],
                        help="sphere refinement levels, e.g. 0 1 2 (180, 720, 2880 triangles)")
    parser.add_argument("--output", type=Path, help="optional .npz results for the last refinement")
    args = parser.parse_args()
    if any(level < 0 for level in args.refinements):
        parser.error("refinement levels must be nonnegative")
    if args.k <= 0 and args.domain == "interior":
        parser.error("the plane-wave benchmark needs k > 0")
    base = TriangleMesh.from_obj(args.mesh)
    # This CLI benchmark expects a sphere, but the solver accepts general closed meshes.
    center = base.vertices.mean(axis=0)
    radii = np.linalg.norm(base.vertices-center, axis=1)
    radius = radii.mean()
    if not np.allclose(radii, radius, rtol=2e-4, atol=radius*1e-6):
        parser.error("sphere benchmark expects a sphere with approximately uniform vertex radii")
    directions = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                           [1., 1., 1.], [-1., 2., -1.], [2., -1., 1.]])
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    field_radius = radius*(2 if args.domain == "exterior" else 0.35)
    points = center + field_radius*directions
    exact_function = outgoing_point_source if args.domain == "exterior" else plane_wave
    exact_kwargs = {"source": center} if args.domain == "exterior" else {"direction": (1, 2, 3)}
    for level in sorted(set(args.refinements)):
        mesh = base
        for _ in range(level):
            mesh = mesh.refine(sphere_center=center, sphere_radius=radius)
        solver = HelmholtzBEM(mesh, args.k, domain=args.domain, device=args.device,
                              quadrature_order=args.quadrature_order, singular_order=args.singular_order)
        exact_u, exact_q = exact_function(mesh.centroids, args.k, normals=mesh.normals, **exact_kwargs)
        solution = (solver.solve_dirichlet(exact_u) if args.bc == "dirichlet"
                    else solver.solve_neumann(exact_q))
        field = solution.evaluate(points)
        exact_field = exact_function(points, args.k, **exact_kwargs)
        report = {
            "triangles": len(mesh.faces), "refinement": level,
            "k": args.k, "ka": float(args.k*radius), "device": str(solver.device),
            "domain": args.domain, "bc": args.bc,
            "u_relative_l2": relative_l2(solution.u, exact_u, mesh.areas),
            "q_relative_l2": relative_l2(solution.q, exact_q, mesh.areas),
            "field_relative_l2": relative_l2(field, exact_field),
            "linear_system_relative_residual": solution.relative_residual,
        }
        print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.output, vertices=mesh.vertices, faces=mesh.faces, centroids=mesh.centroids,
                 normals=mesh.normals, u=solution.u, q=solution.q, exact_u=exact_u, exact_q=exact_q,
                 field_points=points, field=field, exact_field=exact_field, report=json.dumps(report))


if __name__ == "__main__":
    main()
