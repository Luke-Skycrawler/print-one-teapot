"""Check SI conversion, momentum-equation phase, and benchmark exports."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from acoustics import AcousticParameters
from helmholtz_bem import TriangleMesh


ROOT = Path(__file__).resolve().parents[1]


class AcousticsTests(unittest.TestCase):
    def test_air_wavelength_and_plane_wave_impedance(self):
        air = AcousticParameters(frequency_hz=1000)
        self.assertAlmostEqual(air.wavelength_m, 0.343)
        self.assertAlmostEqual(air.wavenumber_rad_m, 2*np.pi/0.343)
        pressure = 1+2j
        q = 1j*air.wavenumber_rad_m*pressure
        # For a plane wave along the normal, p/v = rho*c with no phase lag.
        np.testing.assert_allclose(air.normal_velocity(q), pressure/(air.density_kg_m3*air.sound_speed_m_s))

    def test_invalid_parameters_and_static_limit(self):
        for kwargs in ({"frequency_hz": -1}, {"sound_speed_m_s": 0},
                       {"density_kg_m3": -1}, {"frequency_hz": np.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AcousticParameters(**kwargs)
        static = AcousticParameters(frequency_hz=0)
        self.assertEqual(static.wavenumber_rad_m, 0)
        self.assertTrue(np.isinf(static.wavelength_m))
        with self.assertRaises(ValueError):
            static.normal_velocity(1)

    def test_obj_scale_converts_lengths_and_areas(self):
        meters = TriangleMesh.from_obj(ROOT/"assets/sphere.obj")
        scaled = TriangleMesh.from_obj(ROOT/"assets/sphere.obj", scale_to_meters=0.001)
        np.testing.assert_allclose(scaled.centroids, meters.centroids*0.001)
        np.testing.assert_allclose(scaled.areas, meters.areas*1e-6)
        np.testing.assert_allclose(scaled.normals, meters.normals, atol=1e-14)
        for scale in (0, -1, np.inf):
            with self.assertRaises(ValueError):
                TriangleMesh.from_obj(ROOT/"assets/sphere.obj", scale_to_meters=scale)

    def test_cli_frequency_and_k_produce_equivalent_si_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, frequency_args in (("hz", ["--frequency-hz", "500"]),
                                         ("k", ["--k", str(2*np.pi*500/343)])):
                run = subprocess.run([sys.executable, str(ROOT/"helmholtz-3d.py"),
                                      *frequency_args, "--pressure-pa", "2", "--device", "cpu",
                                      "--output", str(Path(tmp)/f"{name}.npz")],
                                     cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
            with np.load(Path(tmp)/"hz.npz") as hz, np.load(Path(tmp)/"k.npz") as wave:
                for key in ("u", "q", "field", "normal_velocity_m_s"):
                    np.testing.assert_allclose(hz[key], wave[key], rtol=1e-12, atol=1e-14)
                report = json.loads(str(hz["report"]))
                self.assertAlmostEqual(report["sphere_radius_m"], 0.1, places=7)
                self.assertAlmostEqual(report["wavelength_m"], 0.686)
                self.assertEqual(report["units"]["q"], "Pa/m")
                # The targets lie at r=2a: the 2 Pa sphere has 1 Pa exact pressure there.
                np.testing.assert_allclose(np.abs(hz["exact_field"]), 1, atol=1e-14)
                np.testing.assert_allclose(hz["normal_velocity_m_s"], AcousticParameters().normal_velocity(hz["q"]))


if __name__ == "__main__":
    unittest.main()
