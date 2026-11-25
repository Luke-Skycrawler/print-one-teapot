"""Regression checks for near-panel integration and the full prototype assembly."""
from pathlib import Path
import unittest
import numpy as np
import warp as wp
from helmholtz_bem import HelmholtzBEM,TriangleMesh
from instrument_analysis import load_case,solve_at,sweep,export_csv

ROOT=Path(__file__).resolve().parents[1]


class InstrumentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init();cls.device='cuda:0' if wp.is_cuda_available() else 'cpu'

    def test_thin_closed_box_exact_static_identity(self):
        v=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                    [0,0,.001],[1,0,.001],[1,1,.001],[0,1,.001]])
        f=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],
                    [0,1,5],[0,5,4],[1,2,6],[1,6,5],
                    [2,3,7],[2,7,6],[3,0,4],[3,4,7]])
        mesh=TriangleMesh(v,f)
        solver=HelmholtzBEM(mesh,0,device=self.device,quadrature_order=2)
        solver.assemble()
        np.testing.assert_allclose(solver.D.sum(axis=1),-.5,atol=5e-13,rtol=0)

    def test_skinny_self_is_finite(self):
        mesh=TriangleMesh([[0,0,0],[1,0,0],[.5,1e-9,0],[0,0,1]],
                         np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]]))
        s,d=HelmholtzBEM(mesh,0,device=self.device).assemble()
        self.assertTrue(np.isfinite(s).all() and np.isfinite(d).all())

    def test_bottle_regular_quadrature_converges(self):
        mesh=TriangleMesh.from_obj(ROOT/'models'/'test_bottle.obj')
        q=np.zeros(len(mesh.faces));q[np.argmin(np.linalg.norm(mesh.centroids-(0,0,4),axis=1))]=1
        results=[]
        for order in (8,32):
            solver=HelmholtzBEM(mesh,2*np.pi*450*.001/343,device=self.device,quadrature_order=order)
            results.append(solver.solve_neumann(q).u)
        self.assertLess(np.linalg.norm(results[0]-results[1])/np.linalg.norm(results[1]),5e-4)

    def test_assembly_and_two_fingerings(self):
        cases=[load_case(ROOT,s) for s in ('open','covered')]
        areas=[case.mesh.areas[case.drive_faces].sum() for case in cases]
        np.testing.assert_allclose(areas[0],areas[1],rtol=1e-6)
        for case in cases:
            self.assertAlmostEqual(case.mesh.vertices[:,0].min(),-30)
            self.assertAlmostEqual(case.mesh.vertices[:,2].max(),85,places=5)
            field=solve_at(case,450,self.device)
            self.assertTrue(np.isfinite(field.pressure).all())
            self.assertGreater(field.response,0)
            self.assertLess(field.residual,1e-8)

    def test_cancel_before_first_frequency(self):
        result=sweep(load_case(ROOT),150,1200,3,self.device,cancelled=lambda:True)
        self.assertTrue(result.cancelled)
        self.assertEqual(result.fields,[])
        self.assertIsNone(result.peak)


if __name__=='__main__':unittest.main()
