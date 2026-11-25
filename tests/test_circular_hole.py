"""Independent checks on the exported round bore and its simulation meshes."""
from pathlib import Path
import json
import unittest
import numpy as np
from helmholtz_bem import TriangleMesh
from instrument_analysis import load_case

ROOT=Path(__file__).resolve().parents[1]


def bore_points(mesh):
    tri=mesh.vertices[mesh.faces]
    radii=np.sqrt(tri[:,:,0]**2+(tri[:,:,2]-28)**2)
    mask=(np.all(np.abs(radii-3)<.003,axis=1)
          &np.all(tri[:,:,1]>20,axis=1)&(np.abs(mesh.normals[:,1])<.001))
    return np.unique(tri[mask].reshape(-1,3),axis=0)


def volume(mesh):
    tri=mesh.vertices[mesh.faces]-mesh.vertices.mean(axis=0)
    return np.einsum('ij,ij->',tri[:,0],np.cross(tri[:,1],tri[:,2]))/6


class CircularHoleTests(unittest.TestCase):
    def assert_round(self,mesh):
        points=bore_points(mesh)
        self.assertGreater(len(points),90)
        np.testing.assert_allclose(points[:,[0,2]].min(axis=0),[-3,25],atol=1e-5)
        np.testing.assert_allclose(points[:,[0,2]].max(axis=0),[3,31],atol=1e-5)

    def test_printed_stl_matches_round_obj(self):
        mesh=TriangleMesh.from_obj(ROOT/'models'/'test_bottle_one_hole.obj')
        self.assert_round(mesh)
        record=np.dtype([('n','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')])
        stl=np.fromfile(ROOT/'models'/'test_bottle_one_hole.stl',dtype=record,offset=84)
        np.testing.assert_allclose(stl['v'],mesh.vertices[mesh.faces],atol=1e-6)
        np.testing.assert_allclose(stl['n'],mesh.normals,atol=1e-6)
        np.testing.assert_allclose(np.ptp(mesh.vertices,axis=0),[52,52,80],atol=1e-5)

    def test_cut_is_one_circular_hole_through_three_mm_wall(self):
        original=TriangleMesh.from_obj(ROOT/'models'/'test_bottle.obj')
        drilled=TriangleMesh.from_obj(ROOT/'models'/'test_bottle_one_hole.obj')
        # The hole lies within the same two front facets of both cylindrical
        # walls, so the axial wall depth is exactly 3 mm across this bore.
        polygon_area=96/2*3**2*np.sin(2*np.pi/96)
        self.assertAlmostEqual(volume(original)-volume(drilled),3*polygon_area,delta=.02)

    def test_both_mouthpieces_use_the_same_round_bore(self):
        for variant,manifest in [('three_piece','instrument.json'),('one_piece','instrument_one_piece.json')]:
            with self.subTest(variant=variant):
                opened=load_case(ROOT,'open',variant)
                covered=load_case(ROOT,'covered',variant)
                self.assert_round(opened.mesh)
                self.assertEqual(len(bore_points(covered.mesh)),0)
                data=json.loads((ROOT/'models'/manifest).read_text())
                self.assertEqual(data['finger_hole'],dict(shape='circle',diameter_mm=6,center_height_mm=28))


if __name__=='__main__':unittest.main()
