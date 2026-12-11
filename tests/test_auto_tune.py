"""Finite-difference tuning on known synthetic objectives."""
import unittest

import numpy as np

from auto_tune import TuneTarget, tune_holes


class FakeMesh:
    faces = np.zeros((2, 3), dtype=int)

    def __init__(self, radii):
        self.radii = np.asarray(radii)


class FakeTopology:
    mesh = FakeMesh([3., 3.])

    def deform(self, radii):
        return FakeMesh(radii)


class AutoTuneTests(unittest.TestCase):
    def test_two_configurations_recover_radii(self):
        targets = [TuneTarget(np.array([True, False]), 440.),
                   TuneTarget(np.array([False, True]), 510.)]

        def predictor(mesh, mask, start):
            return (400+10*mesh.radii[0] if mask[0]
                    else 450+15*mesh.radii[1])

        result = tune_holes(FakeTopology(), targets, [3., 3.], predictor, step_mm=.1)
        np.testing.assert_allclose(result.radii, [4., 4.], atol=.02)
        np.testing.assert_allclose(result.frequencies, [440., 510.], atol=.1)
        self.assertTrue(result.converged)

    def test_overdetermined_targets_compromise_and_validate(self):
        targets = [TuneTarget(np.array([True, False]), 430.),
                   TuneTarget(np.array([True, False]), 450.)]
        def predictor(mesh, mask, start):
            return 400+10*mesh.radii[0]
        result = tune_holes(FakeTopology(), targets, [3., 3.], predictor)
        self.assertGreater(result.frequencies[0], 430)
        self.assertLess(result.frequencies[0], 450)
        self.assertLess(result.errors_cents[0]*result.errors_cents[1], 0)
        with self.assertRaises(ValueError):
            tune_holes(FakeTopology(), [], [3., 3.], predictor)


if __name__ == "__main__":
    unittest.main()
