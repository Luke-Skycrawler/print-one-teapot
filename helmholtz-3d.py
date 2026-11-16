"""Run an SI acoustic-pressure sphere benchmark (m, Hz, m/s, kg/m^3, Pa)."""

import argparse
import json
from pathlib import Path

import numpy as np

from helmholtz_bem import HelmholtzBEM, TriangleMesh, outgoing_point_source, plane_wave
from acoustics import AcousticParameters


def relative_l2(numerical, exact, weights=None):
    if weights is None:
        weights = np.ones(len(exact))
    return float(np.sqrt(np.sum(weights*np.abs(numerical-exact)**2)
                         / np.sum(weights*np.abs(exact)**2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=Path(__file__).parent/"assets/sphere.obj")
    frequency = parser.add_mutually_exclusive_group()
    frequency.add_argument("--frequency-hz", "--frequency", type=float,
                           help="frequency in Hz (default: 500)")
    frequency.add_argument("--k", type=float, help="override wavenumber in rad/m")
    parser.add_argument("--sound-speed", type=float, default=343.0, help="sound speed in m/s (default: 343)")
    parser.add_argument("--density", type=float, default=1.204, help="ambient density in kg/m^3 (default: 1.204)")
    parser.add_argument("--mesh-scale", type=float, default=1.0,
                        help="meters per OBJ unit (default: 1; use 0.001 for mm)")
    parser.add_argument("--pressure-pa", type=float, default=1.0,
                        help="peak pressure amplitude in Pa at sphere radius (exterior) or for plane wave (interior)")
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
    if not np.isfinite(args.pressure_pa) or args.pressure_pa <= 0:
        parser.error("--pressure-pa must be finite and positive")
    if args.k is not None and (not np.isfinite(args.k) or args.k < 0):
        parser.error("--k must be finite and nonnegative")
    frequency_hz = 500.0 if args.frequency_hz is None else args.frequency_hz
    if args.k is not None:
        frequency_hz = args.k*args.sound_speed/(2*np.pi)
    try:
        acoustic = AcousticParameters(frequency_hz, args.sound_speed, args.density)
        base = TriangleMesh.from_obj(args.mesh, scale_to_meters=args.mesh_scale)
    except ValueError as error:
        parser.error(str(error))
    k = acoustic.wavenumber_rad_m
    if k == 0 and args.domain == "interior":
        parser.error("the plane-wave benchmark needs k > 0")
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
    # The monopole helper is exp(ikr)/r. Normalize it to pressure_pa at r=a,
    # including phase, so its multiplicative source strength has units Pa*m.
    amplitude = (args.pressure_pa*radius*np.exp(-1j*k*radius)
                 if args.domain == "exterior" else args.pressure_pa)
    for level in sorted(set(args.refinements)):
        mesh = base
        for _ in range(level):
            mesh = mesh.refine(sphere_center=center, sphere_radius=radius)
        solver = HelmholtzBEM(mesh, k, domain=args.domain, device=args.device,
                              quadrature_order=args.quadrature_order, singular_order=args.singular_order)
        exact_u, exact_q = exact_function(mesh.centroids, k, normals=mesh.normals, **exact_kwargs)
        exact_u, exact_q = amplitude*exact_u, amplitude*exact_q
        solution = (solver.solve_dirichlet(exact_u) if args.bc == "dirichlet"
                    else solver.solve_neumann(exact_q))
        field = solution.evaluate(points)
        exact_field = amplitude*exact_function(points, k, **exact_kwargs)
        report = {
            "triangles": len(mesh.faces), "refinement": level,
            "k": k, "ka": float(k*radius), "device": str(solver.device),
            "frequency_hz": acoustic.frequency_hz, "sound_speed_m_s": acoustic.sound_speed_m_s,
            "density_kg_m3": acoustic.density_kg_m3,
            "wavenumber_rad_m": k,
            "wavelength_m": acoustic.wavelength_m if acoustic.frequency_hz > 0 else None,
            "sphere_radius_m": float(radius), "mesh_scale_to_meters": args.mesh_scale,
            "pressure_amplitude_pa": args.pressure_pa,
            "units": {"coordinates": "m", "u": "Pa", "q": "Pa/m", "normal_velocity": "m/s"},
            "domain": args.domain, "bc": args.bc,
            "u_relative_l2": relative_l2(solution.u, exact_u, mesh.areas),
            "q_relative_l2": relative_l2(solution.q, exact_q, mesh.areas),
            "field_relative_l2": relative_l2(field, exact_field),
            "linear_system_relative_residual": solution.relative_residual,
        }
        print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        velocity_data = {}
        if acoustic.frequency_hz > 0:
            velocity_data = {"normal_velocity_m_s": acoustic.normal_velocity(solution.q),
                             "exact_normal_velocity_m_s": acoustic.normal_velocity(exact_q)}
        np.savez(args.output, vertices=mesh.vertices, faces=mesh.faces, centroids=mesh.centroids,
                 normals=mesh.normals, u=solution.u, q=solution.q, exact_u=exact_u, exact_q=exact_q,
                 field_points=points, field=field, exact_field=exact_field, report=json.dumps(report),
                 **velocity_data)


if __name__ == "__main__":
    main()
