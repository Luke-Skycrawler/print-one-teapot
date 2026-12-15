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
        forward = tune_holes(FakeTopology(), targets, [3., 3.], predictor,
                             step_mm=.1, difference="forward")
        np.testing.assert_allclose(forward.radii, [4., 4.], atol=.02)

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

    def test_forward_difference_falls_back_if_mesh_invalid(self):
        class LimitedTopology(FakeTopology):
            def deform(self, radii):
                if radii[0] > 3.01:
                    raise ValueError("mesh would invert")
                return FakeMesh(radii)
        targets = [TuneTarget(np.array([True, False]), 420.)]
        result = tune_holes(LimitedTopology(), targets, [3., 3.],
                            lambda mesh, mask, start: 400+10*mesh.radii[0],
                            difference="forward")
        self.assertAlmostEqual(result.radii[0], 2., places=2)

    def test_requested_five_note_fingerings(self):
        from types import SimpleNamespace
        from tune_gun_five_notes import five_note_targets

        fixed = np.array([True, False, False, False, False])
        hole_masks = [np.eye(5, dtype=bool)[i] for i in (2, 3, 4)]
        design = SimpleNamespace(
            holes=[SimpleNamespace(name=name) for name in ("middle", "ring", "pinky")],
            state={"inlet": True, "window": True, "bottom": False},
            masks={"inlet": fixed, "window": np.array([False, True, False, False, False])},
            hole_masks=hole_masks)
        targets = five_note_targets(design)
        self.assertEqual([t.label for t in targets], ["cco F5", "coc G5", "coo A5", "oco B5", "ooo C6"])
        expected = [[False, False, True], [False, True, False], [False, True, True],
                    [True, False, True], [True, True, True]]
        for target, opening in zip(targets, expected):
            np.testing.assert_array_equal(target.mask[2:], opening)
        np.testing.assert_allclose([t.frequency for t in targets],
                                   [698.456462866, 783.990871963, 880., 987.766602512, 1046.502261202],
                                   rtol=1e-9)

    def test_five_note_optimizer_with_known_solution(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from tune_gun_five_notes import SPECS, optimize_five_notes

        class FiveTopology:
            mesh = SimpleNamespace(faces=np.zeros((5, 3), dtype=int))
            def deform(self, radii):
                return FakeMesh(radii)

        design = SimpleNamespace(
            holes=[SimpleNamespace(name=name, radius_mm=3.) for name in ("middle", "ring", "pinky")],
            state={"inlet": True, "window": True, "bottom": False},
            masks={"inlet": np.eye(5, dtype=bool)[0], "window": np.eye(5, dtype=bool)[1]},
            hole_masks=[np.eye(5, dtype=bool)[i] for i in (2, 3, 4)], topology=FiveTopology())
        solution = np.array([3.2, 2.8, 3.1])
        def fake_predict(mesh, mask, start, *args):
            spec = next(spec for spec in SPECS if spec[3] == start)
            target = 440*2**((spec[2]-69)/12)
            coefficients = np.array([1. if c == "o" else 0. for c in spec[0]])
            return complex(target+20*(coefficients @ (mesh.radii-solution))), 0., None
        with patch("tune_gun_five_notes.predict", side_effect=fake_predict):
            result, before, targets = optimize_five_notes(design, backend="scipy", max_evaluations=8,
                                                           progress=None)
        np.testing.assert_allclose(result.radii, solution, atol=.001)
        np.testing.assert_allclose(result.frequencies, [t.frequency for t in targets], atol=.01)
        self.assertEqual(len(before), 5)


if __name__ == "__main__":
    unittest.main()
