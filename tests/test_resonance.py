"""Checks for the local nonlinear-eigenvalue approximation."""
from pathlib import Path
import unittest

import numpy as np
import warp as wp

from helmholtz_bem import HelmholtzBEM, TriangleMesh
from resonance import linearized_candidates


class ResonanceTests(unittest.TestCase):
    def test_linear_pencil(self):
        a = np.diag([1., 3., 10., 20., 30.]).astype(complex)
        b = np.eye(5, dtype=complex)
        delta, vectors = linearized_candidates(a, b, count=2)
        np.testing.assert_allclose(delta, [-1, -3], atol=1e-10)
        for value, vector in zip(delta, vectors.T):
            np.testing.assert_allclose((a+value*b) @ vector, 0, atol=1e-10)

    def test_sphere_dirichlet_mode(self):
        mesh = TriangleMesh.from_obj(Path(__file__).resolve().parents[1]/"assets/sphere.obj")
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        mask = np.ones(len(mesh.faces), dtype=bool)
        k = 28.0
        for _ in range(3):
            solver = HelmholtzBEM(mesh, k, domain="interior", device=device)
            a, _ = solver.mixed_system(mask)
            delta, vectors = linearized_candidates(a, solver.mixed_matrix_k_derivative(mask), count=2)
            k += delta[0].real
        # First Dirichlet mode of the ideal 0.1 m sphere is pi/0.1. The
        # supplied flat, coarse polyhedron has a small geometry error.
        self.assertLess(abs(k-np.pi/0.1)/(np.pi/0.1), 0.04)
        verify = HelmholtzBEM(mesh, k, domain="interior", device=device)
        actual, _ = verify.mixed_system(mask)
        self.assertLess(np.linalg.norm(actual @ vectors[:, 0])/np.linalg.norm(actual, ord=2), 3e-4)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            linearized_candidates(np.eye(4), np.eye(3))
        with self.assertRaises(ValueError):
            linearized_candidates(np.eye(4), np.eye(4), count=3)
