"""Local BEM resonance prediction for the supplied small whistle interior STL.

Requires trimesh, plus MATLAB Engine for the optional MATLAB backend. The
opening selection is specific to the original interior_lowpoly.stl coordinates.
"""
import argparse
from pathlib import Path

import numpy as np
import trimesh

from helmholtz_bem import HelmholtzBEM, TriangleMesh
from resonance import linearized_candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=Path("assets/interior_lowpoly.stl"))
    parser.add_argument("--frequency-hz", type=float, default=2200.0)
    parser.add_argument("--sound-speed", type=float, default=343.0)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--quadrature-order", type=int, default=12)
    parser.add_argument("--device", default=None)
    parser.add_argument("--backend", choices=("scipy", "matlab"), default="scipy")
    args = parser.parse_args()
    if (not np.isfinite(args.frequency_hz) or not np.isfinite(args.sound_speed)
            or args.frequency_hz <= 0 or args.sound_speed <= 0 or args.iterations < 1):
        parser.error("frequency, sound speed, and iterations must be positive")
    raw = trimesh.load(args.mesh, force="mesh")
    centers, normals = raw.triangles_center, raw.face_normals
    inlet = (centers[:, 0] < .6) & (normals[:, 0] < -.8)
    outlet = (centers[:, 1] < .6) & (normals[:, 1] < -.8)
    mask = inlet | outlet
    if not inlet.any() or not outlet.any() or mask.all():
        parser.error("could not identify both opening regions; check mesh and coordinates")
    mesh = TriangleMesh(raw.vertices*.001, raw.faces)
    k = 2*np.pi*args.frequency_hz/args.sound_speed
    print(f"panels={len(mask)}, Dirichlet panels={mask.sum()}, backend={args.backend}", flush=True)
    previous = None
    for iteration in range(args.iterations):
        solver = HelmholtzBEM(mesh, k, domain="interior", device=args.device,
                              quadrature_order=args.quadrature_order)
        a, _ = solver.mixed_system(mask)
        # Balance units: the Neumann unknown has dimension pressure/length.
        # A constant column scaling leaves resonance locations unchanged.
        a[:, mask] /= .02
        if previous is not None:
            residual = np.linalg.norm(a @ previous)/(np.linalg.norm(a, ord=np.inf)*np.linalg.norm(previous))
            print(f"  reassembled real-k residual={residual:.6g}", flush=True)
        b = solver.mixed_matrix_k_derivative(mask)
        b[:, mask] /= .02
        delta, vectors = linearized_candidates(a, b, count=3, backend=args.backend)
        # This demonstration follows the smallest correction. Other roots may
        # be relevant and a candidate is not automatically a physical mode.
        step = delta[0]
        print(f"iteration={iteration} start_hz={k*args.sound_speed/(2*np.pi):.6f} "
              f"candidate_hz={(k+step)*args.sound_speed/(2*np.pi)}", flush=True)
        k += step.real
        previous = vectors[:, 0]
        if k <= 0:
            raise RuntimeError("iteration left the supported positive real-k domain")
    del a, b, solver
    verify = HelmholtzBEM(mesh, k, domain="interior", device=args.device,
                          quadrature_order=args.quadrature_order)
    actual, _ = verify.mixed_system(mask)
    actual[:, mask] /= .02
    residual = np.linalg.norm(actual @ previous)/(np.linalg.norm(actual, ord=np.inf)*np.linalg.norm(previous))
    print(f"final reassembled real-k residual={residual:.6g}")
    print("Candidate is a local linearization; verify against the nonlinear matrix and mode shape.")


if __name__ == "__main__":
    main()
