"""Headless checks for the optional Polyscope viewer's analysis adapter."""
import importlib.util
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HAVE_VIEWER = all(importlib.util.find_spec(name) for name in ("igl", "polyscope"))


@unittest.skipUnless(HAVE_VIEWER, "install requirements-viewer.txt")
class ViewerTests(unittest.TestCase):
    def test_load_masks_and_predict_sphere(self):
        from polyscope_viewer import (load_mesh, load_masks, predict, eigenvalue_curve,
                                      note_name, assemble_matrix, curve_hover, frequency_sample_count)
        from helmholtz_bem import HelmholtzBEM, TriangleMesh
        from scipy.linalg import eigvals

        mesh = load_mesh(Path(__file__).resolve().parents[1]/"assets/sphere.obj", 1)
        mask = np.ones(len(mesh.faces), dtype=bool)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"masks.npz"
            np.savez(path, opening=mask)
            masks = load_masks(path, len(mesh.faces), ["opening"])
            np.testing.assert_array_equal(masks["opening"], mask)
            with self.assertRaises(ValueError):
                load_masks(path, len(mesh.faces)+1, ["opening"])
            mesh_path = Path(directory)/"source.obj"
            mesh_path.write_bytes(b"mesh")
            np.savez(path, opening=mask, mesh_sha256=hashlib.sha256(b"other").hexdigest())
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_masks(path, len(mesh.faces), ["opening"], mesh_path)
        frequency, residual, pressure = predict(mesh, mask, 1500, 3, "cpu", "scipy", 8)
        self.assertLess(abs(frequency.real-343/(2*.1))/(343/(2*.1)), .04)
        self.assertLess(residual, .001)
        np.testing.assert_array_equal(pressure, 0)
        frequencies, magnitudes, refined, timings = eigenvalue_curve(
            mesh, mask, 1300, 2100, 5, "cpu", 4)
        np.testing.assert_array_equal(frequencies, [1300, 1500, 1700, 1900, 2100])
        self.assertTrue(np.all(np.isfinite(magnitudes) & (magnitudes > 0)))
        self.assertTrue(refined)
        self.assertLess(abs(refined[0][0]-343/(2*.1))/(343/(2*.1)), .04)
        self.assertTrue(all(value >= 0 for value in timings.values()))
        with self.assertRaises(ValueError):
            eigenvalue_curve(mesh, mask, 300, 100, 3, "cpu", 4)
        tetra = TriangleMesh(np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1.]]),
                             np.array([[0,2,1], [0,1,3], [0,3,2], [1,2,3]]))
        tetra_mask = np.array([True, False, False, False])
        frequencies, magnitudes, _, _ = eigenvalue_curve(tetra, tetra_mask, 30, 50, 3, "cpu", 4,
                                                          max_refinements=0)
        for f, value in zip(frequencies, magnitudes):
            solver = HelmholtzBEM(tetra, 2*np.pi*f/343, domain="interior", device="cpu", quadrature_order=4)
            exact = np.min(np.abs(eigvals(assemble_matrix(solver, tetra_mask))))
            self.assertAlmostEqual(value, exact, places=10)
        # Sparse, flat samples contain no discrete valley; a derivative-based
        # candidate must still be considered.
        with patch("scipy.sparse.linalg.eigs", return_value=np.array([1+0j])), \
             patch("polyscope_viewer.predict", return_value=(200+0j, 0., None)):
            _, flat, refined, _ = eigenvalue_curve(tetra, tetra_mask, 100, 300, 3, "cpu", 4,
                                                   max_refinements=1)
        np.testing.assert_array_equal(flat, np.ones(3))
        self.assertEqual(refined[0][0], 200.)
        self.assertEqual(note_name(440), "A4 (+0 cents)")
        self.assertEqual(frequency_sample_count(100, 400, 150), 3)
        self.assertEqual(frequency_sample_count(100, 450, 150), 4)
        with self.assertRaises(ValueError):
            frequency_sample_count(100, 400, 0)
        f, value, nearest = curve_hover(260, 100, 300, 10, np.array([100., 200., 300.]),
                                        np.array([1., .01, 1.]))
        self.assertAlmostEqual(f, 207.14285714285714)
        self.assertEqual(nearest, 1)
        self.assertAlmostEqual(value, 10**(-2+2/14))


if __name__ == "__main__":
    unittest.main()
