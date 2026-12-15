"""Compare CUDA non-Hermitian iterations and assembly with CPU references."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
import warp as wp
from scipy.linalg import eigvals

from helmholtz_bem import HelmholtzBEM, TriangleMesh


@unittest.skipUnless(importlib.util.find_spec("cupy") and wp.is_cuda_available(),
                     "CuPy and a CUDA device are required")
class GPUResonanceTests(unittest.TestCase):
    def test_nonnormal_eigen_and_generalized_pencil(self):
        import cupy as cp
        from gpu_resonance import nearest_eigenpair, nearest_eigenpair_with_fallback

        a = np.diag([.2+.1j, 1+1j, 2, 3, 4, 5]).astype(complex)
        a[0, 1] = 0.5
        a[2, 3] = 0.8j
        b = np.diag([1, 2, .8, 1.4, 1.1, 2]).astype(complex)
        for derivative in (None, b):
            reference = eigvals(a) if derivative is None else eigvals(a, -b)
            closest = reference[np.argmin(np.abs(reference))]
            for method in ("power", "arnoldi"):
                with self.subTest(derivative=derivative is not None, method=method):
                    result = nearest_eigenpair(cp.asarray(a), None if derivative is None else cp.asarray(b),
                                               method=method, tol=1e-7)
                    self.assertLess(abs(result.eigenvalue-closest), 1e-6)
                    self.assertLessEqual(result.residual, 1e-7)
        with self.assertRaises(RuntimeError):
            nearest_eigenpair(cp.asarray(a), method="power", tol=1e-14, max_iterations=1)
        clustered = cp.diag(cp.asarray([1., 1.0001, 2., 3., 4., 5.], dtype=cp.complex128))
        fallback = nearest_eigenpair_with_fallback(clustered, method="power", tol=1e-7)
        self.assertEqual(fallback.method, "arnoldi-fallback")
        self.assertAlmostEqual(fallback.eigenvalue.real, 1., places=6)

    def test_gpu_assembly_and_prediction(self):
        import cupy as cp
        from polyscope_viewer import predict, eigenvalue_curve

        mesh = TriangleMesh.from_obj(Path(__file__).resolve().parents[1]/"assets/sphere.obj")
        solver = HelmholtzBEM(mesh, 28, domain="interior", device="cuda:0")
        mask = mesh.centroids[:, 0] > 0
        matrix, _ = solver.mixed_system(mask)
        derivative = solver.mixed_matrix_k_derivative(mask)
        np.testing.assert_allclose(cp.asnumpy(solver.mixed_matrix_cuda(mask)), matrix, atol=1e-14)
        np.testing.assert_allclose(cp.asnumpy(solver.mixed_matrix_cuda(mask, True)), derivative, atol=1e-14)
        all_open = np.ones(len(mask), dtype=bool)
        cpu = predict(mesh, all_open, 1500, 3, "cuda:0", "scipy", 8)
        gpu = predict(mesh, all_open, 1500, 3, "cuda:0", "cuda-arnoldi", 8)
        self.assertLess(abs(cpu[0]-gpu[0]), .01)
        self.assertLess(gpu[1], .001)
        cpu_curve = eigenvalue_curve(mesh, all_open, 1400, 2000, 5, "cuda:0", 8,
                                     "scipy", max_refinements=0)
        gpu_curve = eigenvalue_curve(mesh, all_open, 1400, 2000, 5, "cuda:0", 8,
                                     "cuda-arnoldi", max_refinements=0)
        np.testing.assert_allclose(cpu_curve[1], gpu_curve[1], rtol=2e-6, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
