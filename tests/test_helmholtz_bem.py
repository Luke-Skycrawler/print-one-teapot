"""Numerical checks; run: python -m unittest discover -s tests -v.

SciPy supplies independent adaptive-integration reference values.
"""

from pathlib import Path
import unittest

import numpy as np
from scipy.integrate import dblquad
import warp as wp

from helmholtz_bem import HelmholtzBEM, TriangleMesh, outgoing_point_source, plane_wave, triangle_gauss_rule


MESH_PATH = Path(__file__).resolve().parents[1]/"assets/sphere.obj"


def rel_error(a, b):
    return np.linalg.norm(a-b)/np.linalg.norm(b)


def reference_self(triangle, k):
    """Independent adaptive 2D Duffy integral; no analytic radial integration."""
    center = triangle.mean(0)
    result = 0j
    for i in range(3):
        a, b = triangle[i]-center, triangle[(i+1) % 3]-center
        jac = np.linalg.norm(np.cross(a, b))
        def integrand(t, s):
            length = np.linalg.norm((1-s)*a+s*b)
            return jac*np.exp(1j*k*t*length)/(4*np.pi*length)
        result += dblquad(lambda t, s: integrand(t, s).real, 0, 1, lambda s: 0, lambda s: 1,
                          epsabs=1e-12, epsrel=1e-12)[0]
        result += 1j*dblquad(lambda t, s: integrand(t, s).imag, 0, 1, lambda s: 0, lambda s: 1,
                             epsabs=1e-12, epsrel=1e-12)[0]
    return result


class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()
        cls.device = "cuda:0" if wp.is_cuda_available() else "cpu"
        cls.mesh = TriangleMesh.from_obj(MESH_PATH)

    def solver(self, k=10, domain="exterior", **kwargs):
        return HelmholtzBEM(self.mesh, k, domain=domain, device=self.device, **kwargs)

    def test_triangle_rule_moments(self):
        b, w = triangle_gauss_rule(5)
        self.assertAlmostEqual(w.sum(), 1.0, places=14)
        np.testing.assert_allclose(w @ b, np.full(3, 1/3), atol=1e-14)
        np.testing.assert_allclose(w @ b**2, np.full(3, 1/6), atol=1e-14)

    def test_self_against_adaptive_double_integral(self):
        # Includes the exact Laplace limit, a tiny k, and oscillatory Helmholtz.
        for k in (0, 1e-8, 10, 200):
            with self.subTest(k=k):
                s, d = self.solver(k).assemble()
                for j in (0, 37):
                    exact = reference_self(self.mesh.vertices[self.mesh.faces[j]], k)
                    self.assertLess(abs(s[j, j]-exact)/abs(exact), 2e-11)
                np.testing.assert_array_equal(np.diag(d), 0)

    def test_double_layer_sign_against_adaptive_integration(self):
        solver = self.solver()
        target = np.array([[0.23, -0.17, 0.31]])
        s, d = solver._operators(target, np.array([-1], dtype=np.int32))
        j = 37
        a, b, c = self.mesh.vertices[self.mesh.faces[j]]
        def integrand(v, u):
            y = a + u*(b-a)+(1-u)*v*(c-a)
            delta = y-target[0]
            r = np.linalg.norm(delta)
            g = np.exp(1j*solver.k*r)/(4*np.pi*r)
            return (2*self.mesh.areas[j]*(1-u)*g*(1j*solver.k*r-1)
                    * np.dot(delta, self.mesh.normals[j])/r**2)
        exact = dblquad(lambda v, u: integrand(v, u).real, 0, 1, lambda u: 0, lambda u: 1,
                        epsabs=1e-13)[0]
        exact += 1j*dblquad(lambda v, u: integrand(v, u).imag, 0, 1, lambda u: 0, lambda u: 1,
                            epsabs=1e-13)[0]
        self.assertLess(abs(d[0, j]-exact), 1e-13)
        self.assertTrue(np.isfinite(s).all())

    def test_laplace_constant_interior_trace(self):
        solver = self.solver(k=0, domain="interior", quadrature_order=20)
        solver.assemble()
        # Closed-surface solid-angle identity at face-interior collocation points.
        np.testing.assert_allclose(solver.D.sum(axis=1), -0.5, atol=1e-8, rtol=0)
        solution = solver.solve_dirichlet(1)
        self.assertLess(np.linalg.norm(solution.q)/np.sqrt(len(solution.q)), 1e-6)
        field = solution.evaluate(np.array([[0., 0., 0.], [0.02, -0.01, 0.03]]))
        np.testing.assert_allclose(field, 1, atol=1e-8)

    def test_thin_box_static_identity(self):
        vertices = np.array([[0,0,0], [1,0,0], [1,1,0], [0,1,0],
                             [0,0,.001], [1,0,.001], [1,1,.001], [0,1,.001]])
        faces = np.array([[0,2,1], [0,3,2], [4,5,6], [4,6,7],
                          [0,1,5], [0,5,4], [1,2,6], [1,6,5],
                          [2,3,7], [2,7,6], [3,0,4], [3,4,7]])
        solver = HelmholtzBEM(TriangleMesh(vertices, faces), 0, device=self.device,
                              quadrature_order=2)
        solver.assemble()
        np.testing.assert_allclose(solver.D.sum(axis=1), -.5, atol=5e-13, rtol=0)
        solver = HelmholtzBEM(solver.mesh, 10, device=self.device, quadrature_order=4)
        ds, dd = solver.assemble_k_derivatives()
        h = 1e-4
        plus = HelmholtzBEM(solver.mesh, 10+h, device=self.device, quadrature_order=4).assemble()
        minus = HelmholtzBEM(solver.mesh, 10-h, device=self.device, quadrature_order=4).assemble()
        np.testing.assert_allclose(ds, (plus[0]-minus[0])/(2*h), rtol=2e-7, atol=2e-11)
        np.testing.assert_allclose(dd, (plus[1]-minus[1])/(2*h), rtol=2e-7, atol=2e-11)

    def test_interior_and_exterior_boundary_conditions(self):
        for domain in ("interior", "exterior"):
            solver = self.solver(domain=domain)
            exact = plane_wave if domain == "interior" else outgoing_point_source
            u, q = exact(self.mesh.centroids, solver.k, normals=self.mesh.normals)
            points = np.array([[0.01, 0.02, -0.03], [-0.01, 0.01, 0.02]])
            if domain == "exterior":
                points *= 10
            for bc in ("dirichlet", "neumann"):
                with self.subTest(domain=domain, bc=bc):
                    solution = solver.solve_dirichlet(u) if bc == "dirichlet" else solver.solve_neumann(q)
                    self.assertLess(rel_error(solution.q, q), 0.04)
                    self.assertLess(rel_error(solution.u, u), 0.04)
                    self.assertLess(rel_error(solution.evaluate(points), exact(points, solver.k)), 0.02)
                    self.assertLess(solution.relative_residual, 1e-12)

    def test_mixed_boundary_conditions(self):
        mask = self.mesh.centroids[:, 0] > 0
        for domain in ("interior", "exterior"):
            solver = self.solver(domain=domain)
            exact = plane_wave if domain == "interior" else outgoing_point_source
            u, q = exact(self.mesh.centroids, solver.k, normals=self.mesh.normals)
            points = (np.array([[0.01, 0.02, -0.03], [-0.01, 0.01, 0.02]])
                      if domain == "interior" else np.array([[0.2, 0.1, 0.1], [-0.2, 0.1, 0.1]]))
            with self.subTest(domain=domain):
                solution = solver.solve_mixed(mask, u=u, q=q)
                np.testing.assert_array_equal(solution.u[mask], u[mask])
                np.testing.assert_array_equal(solution.q[~mask], q[~mask])
                self.assertLess(rel_error(solution.u, u), 0.04)
                self.assertLess(rel_error(solution.q, q), 0.04)
                self.assertLess(rel_error(solution.evaluate(points), exact(points, solver.k)), 0.02)
                self.assertLess(solution.relative_residual, 1e-12)
                matrix, rhs = solver.mixed_system(mask, u=u, q=q)
                unknown = np.where(mask, solution.q, solution.u)
                np.testing.assert_allclose(matrix @ unknown, rhs, atol=1e-12)

                for all_dirichlet in (True, False):
                    uniform_mask = np.full(len(mask), all_dirichlet)
                    mixed = solver.solve_mixed(uniform_mask, u=u, q=q)
                    uniform = solver.solve_dirichlet(u) if all_dirichlet else solver.solve_neumann(q)
                    np.testing.assert_allclose(mixed.u, uniform.u, atol=1e-12)
                    np.testing.assert_allclose(mixed.q, uniform.q, atol=1e-12)

    def test_mixed_boundary_validation_and_static_limit(self):
        solver = self.solver(k=0, domain="interior")
        n = len(self.mesh.faces)
        for mask in (np.ones(n), np.ones(n-1, dtype=bool), True):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                solver.mixed_system(mask)
        with self.assertRaises(ValueError):
            solver.solve_mixed(np.zeros(n, dtype=bool))
        mask = self.mesh.centroids[:, 0] > 0
        solution = solver.solve_mixed(mask, u=1, q=0)
        np.testing.assert_allclose(solution.u, 1, atol=1e-3)
        np.testing.assert_allclose(solver.H @ solution.u, solver.S @ solution.q, atol=1e-12)

    def test_wavenumber_derivatives(self):
        mask = self.mesh.centroids[:, 0] > 0
        for k in (0, 1e-8, 10, 200):
            with self.subTest(k=k):
                solver = self.solver(k=k, domain="interior")
                ds, dd = solver.assemble_k_derivatives()
                derivative = solver.mixed_matrix_k_derivative(mask)
                np.testing.assert_allclose(derivative, np.where(mask[None, :], ds, -dd))
                h = 1e-4
                sp, dp = self.solver(k=k+h, domain="interior").assemble()
                if k >= h:
                    sm, dm = self.solver(k=k-h, domain="interior").assemble()
                    reference_s, reference_d = (sp-sm)/(2*h), (dp-dm)/(2*h)
                else:
                    s0, d0 = solver.assemble()
                    s2, d2 = self.solver(k=k+2*h, domain="interior").assemble()
                    reference_s = (-3*s0+4*sp-s2)/(2*h)
                    reference_d = (-3*d0+4*dp-d2)/(2*h)
                np.testing.assert_allclose(ds, reference_s, rtol=2e-7, atol=2e-11)
                np.testing.assert_allclose(dd, reference_d, rtol=2e-7, atol=2e-11)
                np.testing.assert_array_equal(np.diag(dd), 0)

    def test_monopole_mesh_convergence(self):
        errors = []
        mesh = self.mesh
        points = np.array([[0.2, 0., 0.], [0., 0., -0.2]])
        for level in range(2):
            solver = HelmholtzBEM(mesh, 10, device=self.device)
            u, q = outgoing_point_source(mesh.centroids, 10, normals=mesh.normals)
            solution = solver.solve_dirichlet(u)
            errors.append((rel_error(solution.q, q),
                           rel_error(solution.evaluate(points), outgoing_point_source(points, 10))))
            if level == 0:
                mesh = mesh.refine(sphere_center=(0, 0, 0), sphere_radius=0.1)
        self.assertTrue(np.all(np.array(errors[1]) < 0.4*np.array(errors[0])), errors)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_cpu_cuda_agreement(self):
        gpu = self.solver()
        cpu = HelmholtzBEM(self.mesh, 10, device="cpu")
        gs, gd = gpu.assemble()
        cs, cd = cpu.assemble()
        np.testing.assert_allclose(cs, gs, rtol=2e-12, atol=1e-14)
        np.testing.assert_allclose(cd, gd, rtol=2e-12, atol=1e-14)

    def test_mesh_orientation_and_validation(self):
        reversed_mesh = TriangleMesh(self.mesh.vertices, self.mesh.faces[:, ::-1])
        np.testing.assert_allclose(reversed_mesh.normals, self.mesh.normals)
        with self.assertRaises(ValueError):
            TriangleMesh(self.mesh.vertices, self.mesh.faces[:-1])
        with self.assertRaises(ValueError):
            HelmholtzBEM(self.mesh, -1)
        with self.assertRaises(ValueError):
            HelmholtzBEM(self.mesh, 1+0j)
        with self.assertRaises(ValueError):
            self.solver(domain="interior", k=0).solve_neumann(0)


if __name__ == "__main__":
    unittest.main()
