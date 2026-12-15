"""Round-trip fixed topology, fingerings and targets without pickle."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from auto_tune import TuneTarget
from design_io import load_design, save_design
from helmholtz_bem import TriangleMesh
from hole_design import FixedHoleTopology, Hole, build_design


class DesignIOTests(unittest.TestCase):
    def test_round_trip_resized_hole_and_target(self):
        v = np.array([[0,0,0], [.1,0,0], [.1,.1,0], [0,.1,0],
                      [0,0,.1], [.1,0,.1], [.1,.1,.1], [0,.1,.1]])
        f = np.array([[0,2,1], [0,3,2], [4,5,6], [4,6,7], [0,1,5], [0,5,4],
                      [1,2,6], [1,6,5], [2,3,7], [2,7,6], [3,0,4], [3,4,7]])
        base = TriangleMesh(v, f)
        base_masks = {"bottom": base.normals[:, 2] < -.9}
        original = Hole(np.array([.05,.05,.1]), np.array([0.,0.,1.]), 3., name="middle")
        reference, masks, hole_masks = build_design(base, base_masks, [original])
        topology = FixedHoleTopology(reference, masks, hole_masks, [original])
        mesh = topology.deform([3.1])
        hole = replace(original, radius_mm=3.1)
        targets = [TuneTarget((masks["bottom"] | hole_masks[0]).copy(), 440., "test fingering")]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"design.npz"
            save_design(path, base, base_masks, mesh, masks, [hole], hole_masks,
                        [True], {"bottom": False}, 1., topology, targets)
            loaded = load_design(path, base, base_masks)
            np.testing.assert_array_equal(loaded.mesh.faces, mesh.faces)
            np.testing.assert_allclose(loaded.mesh.vertices, mesh.vertices, atol=1e-14, rtol=0)
            np.testing.assert_array_equal(loaded.hole_masks[0], hole_masks[0])
            self.assertEqual(loaded.holes[0].name, "middle")
            self.assertEqual(loaded.holes[0].radius_mm, 3.1)
            self.assertEqual(loaded.topology.radii[0], 3.)
            self.assertEqual(loaded.state, {"bottom": False})
            self.assertEqual(loaded.hole_enabled, [True])
            self.assertEqual(loaded.targets[0].frequency, 440.)
            np.testing.assert_array_equal(loaded.targets[0].mask, targets[0].mask)
            # The restored fixed template remains editable without a remesh.
            changed = loaded.topology.deform([3.2])
            np.testing.assert_array_equal(changed.faces, mesh.faces)
            with self.assertRaisesRegex(ValueError, "different base"):
                load_design(path, TriangleMesh(v*2, f), base_masks)

    def test_empty_design(self):
        vertices = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.], [0.,0.,1.]])
        faces = np.array([[0,2,1], [0,1,3], [0,3,2], [1,2,3]])
        mesh = TriangleMesh(vertices, faces)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"empty.npz"
            save_design(path, mesh, {}, mesh, {}, [], [], [], {}, 1., None, [])
            loaded = load_design(path, mesh, {})
            self.assertEqual(loaded.holes, [])
            np.testing.assert_array_equal(loaded.mesh.faces, mesh.faces)

    @unittest.skipUnless(Path("assets/gun_viewer_example.stl").exists()
                         and Path("assets/m1911_side_finger_positions.json").exists()
                         and Path("assets/m1911_interior_side_window.stl").exists(),
                         "workspace gun example assets not present")
    def test_saved_three_finger_example(self):
        from polyscope_viewer import load_mesh, load_masks
        from three_hole_example import make_example

        base = load_mesh("assets/gun_viewer_example.stl", .001)
        masks = load_masks("assets/gun_viewer_example.npz", len(base.faces),
                           ["inlet", "window", "bottom"], "assets/gun_viewer_example.stl")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"gun.npz"
            make_example(path)
            loaded = load_design(path, base, masks)
            self.assertEqual([h.name for h in loaded.holes], ["middle", "ring", "pinky"])
            self.assertFalse(loaded.state["bottom"])
            self.assertEqual(loaded.hole_enabled, [False, False, False])
            for i, hole_mask in enumerate(loaded.hole_masks):
                self.assertTrue(hole_mask.any())
                self.assertLess(abs(loaded.mesh.areas[hole_mask].sum()/(np.pi*.003**2)-1), .05)
                for other in loaded.hole_masks[:i]:
                    self.assertFalse(np.any(hole_mask & other))


if __name__ == "__main__":
    unittest.main()
