"""Geometric checks for local surface-hole editing."""
import unittest
from dataclasses import replace

import numpy as np

from helmholtz_bem import HelmholtzBEM, TriangleMesh
from hole_design import Hole, build_design, FixedHoleTopology


class HoleDesignTests(unittest.TestCase):
    def setUp(self):
        vertices = np.array([[0,0,0], [.1,0,0], [.1,.1,0], [0,.1,0],
                             [0,0,.1], [.1,0,.1], [.1,.1,.1], [0,.1,.1]])
        faces = np.array([[0,2,1], [0,3,2], [4,5,6], [4,6,7], [0,1,5], [0,5,4],
                          [1,2,6], [1,6,5], [2,3,7], [2,7,6], [3,0,4], [3,4,7]])
        self.mesh = TriangleMesh(vertices, faces)
        self.hole = Hole(np.array([.05,.05,.1]), np.array([0.,0.,1.]), 3.)

    def test_hole_radii_are_local_closed_and_labeled(self):
        base_mask = {"bottom": self.mesh.normals[:, 2] < -.9}
        for radius in (1., 3., 8.):
            with self.subTest(radius=radius):
                hole = Hole(self.hole.center, self.hole.normal, radius)
                mesh, masks, openings = build_design(self.mesh, base_mask, [hole])
                # TriangleMesh construction validates closed, consistent topology.
                self.assertTrue(openings[0].any())
                self.assertFalse(np.any(masks["bottom"] & openings[0]))
                self.assertLess(abs(mesh.areas[openings[0]].sum()/(np.pi*(radius*.001)**2)-1), .04)
                self.assertTrue(np.allclose(mesh.centroids[openings[0], 2], .1))
                tri = mesh.vertices[mesh.faces[openings[0]]]
                lengths = np.stack([np.linalg.norm(tri[:, (i+1)%3]-tri[:, (i+2)%3], axis=1)
                                    for i in range(3)], axis=1)
                x, y = np.roll(lengths, 1, axis=1), np.roll(lengths, 2, axis=1)
                angles = np.degrees(np.arccos(np.clip((x*x+y*y-lengths*lengths)/(2*x*y), -1, 1)))
                self.assertGreater(angles.min(), 19.)

    def test_scale_resize_delete_and_overlap(self):
        changed, _, patches = build_design(self.mesh, {}, [self.hole], scale=2.)
        self.assertAlmostEqual(changed.centroids[patches[0], 2].mean(), .2)
        self.assertLess(abs(changed.areas[patches[0]].sum()/(np.pi*.003**2)-1), .04)
        restored, _, patches = build_design(self.mesh, {}, [], scale=1.)
        np.testing.assert_array_equal(restored.faces, self.mesh.faces)
        self.assertFalse(patches)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            build_design(self.mesh, {}, [self.hole, self.hole])
        with self.assertRaises(ValueError):
            build_design(self.mesh, {}, [Hole(self.hole.center, self.hole.normal, .5)])

    def test_nearby_holes_keep_distinct_labels(self):
        other = Hole(np.array([.06,.05,.1]), self.hole.normal, 3.)
        mesh, _, holes = build_design(self.mesh, {}, [self.hole, other])
        self.assertFalse(np.any(holes[0] & holes[1]))
        for mask in holes:
            self.assertLess(abs(mesh.areas[mask].sum()/(np.pi*.003**2)-1), .04)

    def test_radius_edits_preserve_reserved_seam_and_outside(self):
        first, _, _ = build_design(self.mesh, {}, [self.hole])
        reservation = self.hole._reservation
        saved_vertices, saved_faces, _, region = reservation[1]
        outside = saved_faces[~region]
        enlarged_hole = replace(self.hole, radius_mm=8.)
        second, _, openings = build_design(self.mesh, {}, [enlarged_hole])
        self.assertIs(enlarged_hole._reservation, reservation)
        self.assertEqual(enlarged_hole.reserve_mm, self.hole.reserve_mm)
        for mesh in (first, second):
            np.testing.assert_array_equal(mesh.vertices[:len(saved_vertices)], saved_vertices)
            faces = {tuple(row) for row in mesh.faces}
            self.assertTrue(all(tuple(face) in faces for face in outside))
        self.assertLess(abs(second.areas[openings[0]].sum()/(np.pi*.008**2)-1), .04)

    def test_fixed_topology_radius_edits(self):
        reference, labels, patches = build_design(self.mesh, {}, [self.hole])
        topology = FixedHoleTopology(reference, labels, patches, [self.hole])
        for radius in (1., 2.9, 3.1, 4.):
            with self.subTest(radius=radius):
                changed = topology.deform([radius])
                np.testing.assert_array_equal(changed.faces, reference.faces)
                np.testing.assert_array_equal(changed.vertices[~topology.active], reference.vertices[~topology.active])
                self.assertEqual(len(changed.faces), len(patches[0]))
                self.assertLess(abs(changed.areas[patches[0]].sum()/(np.pi*(radius*.001)**2)-1), .04)
        with self.assertRaises(ValueError):
            topology.deform([8.])  # This fixed template would invert.
        changed = topology.deform([3.1])
        untouched = np.flatnonzero(np.all(~topology.active[reference.faces], axis=1))[:3]
        self.assertEqual(len(untouched), 3)
        operators = []
        for mesh in (reference, changed):
            solver = HelmholtzBEM(mesh, 10, domain="interior", device="cpu", quadrature_order=2)
            single, double = solver._operators(mesh.centroids[untouched], untouched.astype(np.int32))
            operators.append((single[:, untouched], double[:, untouched]))
        for original, updated in zip(*operators):
            np.testing.assert_allclose(updated, original, atol=1e-14, rtol=0)

    def test_multiple_holes_change_with_same_connectivity(self):
        other = Hole(np.array([.06,.05,.1]), self.hole.normal, 3.)
        reference, labels, patches = build_design(self.mesh, {}, [self.hole, other])
        topology = FixedHoleTopology(reference, labels, patches, [self.hole, other])
        changed = topology.deform([3.1, 2.9])
        np.testing.assert_array_equal(changed.faces, reference.faces)
        for mask, radius in zip(patches, (3.1, 2.9)):
            self.assertLess(abs(changed.areas[mask].sum()/(np.pi*(radius*.001)**2)-1), .04)


if __name__ == "__main__":
    unittest.main()
