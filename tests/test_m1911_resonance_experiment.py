"""Checks for the instrument experiment's boundary and port construction."""
import unittest

import numpy as np

try:
    import manifold3d  # noqa: F401
    import trimesh
    from m1911_resonance_experiment import (add_finger_ports, classify_finger_caps,
                                            classify_fixed_patches)
except ImportError:
    trimesh = None


@unittest.skipIf(trimesh is None, "install requirements-analysis.txt for geometry tests")
class M1911ExperimentTests(unittest.TestCase):
    def test_identifies_fixed_boundaries(self):
        class Surface:
            triangles_center = np.array([[.2, 2, 10], [30, .2, 12],
                                         [0, 0, 60], [50, 50, 50]])
            face_normals = np.array([[-1, 0, 0], [0, -1, 0],
                                     [0, 0, 1], [0, 0, -1]])
        patches = classify_fixed_patches(Surface(), np.eye(4), np.eye(4))
        np.testing.assert_array_equal(patches["inlet"], [True, False, False, False])
        np.testing.assert_array_equal(patches["window"], [False, True, False, False])
        np.testing.assert_array_equal(patches["bottom"], [False, False, True, False])

    def test_capped_port_is_connected_and_identifiable(self):
        body = trimesh.creation.box(extents=[20, 20, 20])
        entry = {"finger": "middle", "interior_center": [10, 0, 0],
                 "nominal_outward_direction": [1, 0, 0], "distance_to_exterior": 4}
        result = add_finger_ports(body, [entry], radius=2, overlap=1)
        self.assertTrue(result.is_watertight)
        self.assertEqual(len(result.split()), 1)
        self.assertGreater(result.volume, body.volume)
        cap = classify_finger_caps(result, [entry], radius=2)["middle"]
        self.assertGreater(cap.sum(), 0)
        # Area of a regular 24-sided polygon of radius 2.
        expected = 24/2*2**2*np.sin(2*np.pi/24)
        self.assertAlmostEqual(result.area_faces[cap].sum(), expected, places=4)
        np.testing.assert_allclose(result.face_normals[cap], np.tile([1, 0, 0], (cap.sum(), 1)), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
