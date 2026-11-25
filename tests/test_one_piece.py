"""Check the exported one-piece print and the distinct acoustic assemblies."""
from pathlib import Path
import unittest
import numpy as np
from helmholtz_bem import TriangleMesh
from instrument_analysis import load_case

ROOT=Path(__file__).resolve().parents[1]


class OnePieceTests(unittest.TestCase):
    def test_exported_stl_orientation_and_overhangs(self):
        mesh=TriangleMesh.from_obj(ROOT/'models'/'mouthpiece_one_piece.obj')
        record=np.dtype([('normal','<f4',(3,)),('v','<f4',(3,3)),('a','<u2')])
        stl=np.fromfile(ROOT/'models'/'mouthpiece_one_piece.stl',dtype=record,offset=84)
        np.testing.assert_allclose(stl['v'],mesh.vertices[mesh.faces],atol=1e-6)
        np.testing.assert_allclose(stl['normal'],mesh.normals,atol=1e-6)
        np.testing.assert_allclose(np.ptp(mesh.vertices,axis=0),[43,15,31],atol=1e-5)
        self.assertAlmostEqual(mesh.vertices[:,2].min(),0)
        bed=np.max(mesh.vertices[mesh.faces][:,:,2],axis=1)<1e-5
        down=(mesh.normals[:,2]<-1e-6)&~bed
        angles=np.degrees(np.arcsin(-mesh.normals[down,2]))
        self.assertLessEqual(angles.max(),45.1)
        # A collection of separate parts must not masquerade as a one-piece STL.
        adjacent=[set() for _ in mesh.vertices]
        for a,b,c in mesh.faces:
            adjacent[a].update((b,c));adjacent[b].update((a,c));adjacent[c].update((a,b))
        visited={0};pending=[0]
        while pending:
            v=pending.pop()
            unseen=adjacent[v]-visited;visited.update(unseen);pending.extend(unseen)
        self.assertEqual(len(visited),len(mesh.vertices))

    def test_both_one_piece_fingerings_and_original_variant(self):
        opened=load_case(ROOT,'open','one_piece')
        covered=load_case(ROOT,'covered','one_piece')
        original=load_case(ROOT,'open','three_piece')
        self.assertEqual(opened.variant,'one_piece')
        self.assertEqual(original.variant,'three_piece')
        self.assertNotEqual(opened.mesh_path,original.mesh_path)
        np.testing.assert_allclose(opened.mesh.areas[opened.drive_faces].sum(),
                                   covered.mesh.areas[covered.drive_faces].sum(),rtol=1e-6)
        def volume(mesh):
            tri=mesh.vertices[mesh.faces]
            return np.einsum('ij,ij->',tri[:,0],np.cross(tri[:,1],tri[:,2]))/6
        self.assertGreater(volume(covered.mesh),volume(opened.mesh))
        cap_vertices=opened.mesh.vertices[opened.mesh.vertices[:,2]>69]
        self.assertAlmostEqual(cap_vertices[:,1].max(),18,places=5)


if __name__=='__main__':unittest.main()
