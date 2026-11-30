import unittest,json
from pathlib import Path
import numpy as np
from geofactor.geometry import cuboid,camera_project,look_at
from geofactor.evidence import schur,select,uncertainty
from geofactor.problem import Problem
from geofactor.synthetic import make
from geofactor.solve import fit
from geofactor.providers.cloud import fit_similarity_2d
from geofactor.providers.qwen import apply_labels
from geofactor.evaluate import sizes
CFG=json.loads(Path("configs/p0.json").read_text())
class Core(unittest.TestCase):
    def test_size(self):
        q=np.r_[[0.,0.,.5],np.log([2.,1.,1.]),0.]
        self.assertTrue(np.allclose(np.ptp(cuboid(q),axis=0),[2,1,1]))
    def test_similarity(self):
        X=np.array([[0,0],[1,0],[0,2.]])
        Y=X@np.array([[0,1],[-1,0]])*2+3
        s,R,t=fit_similarity_2d(X,Y); self.assertTrue(np.allclose(s*X@R.T+t,Y))
    def test_scale_gauge(self):
        X=np.array([[1.,0.,1.],[0.,0.,1.]])
        p=look_at(np.array([1.,-5.,2.]),np.array([0.,0.,1.]))
        a,_=camera_project(X,p,[500,500,300,300]); p[:3]*=2
        b,_=camera_project(2*X,p,[500,500,300,300])
        self.assertTrue(np.allclose(a,b))
    def test_schur(self):
        H=np.array([[2.,1.],[1.,1.]])
        self.assertTrue(np.allclose(schur(H,np.array([0])),[[1.]]))
    def test_select(self):
        p=Problem(make(CFG)); a=[f["id"] for f in p.factors if f["role"]=="mandatory"]
        b=[f["id"] for f in p.factors if f["role"]=="candidate"]
        ids,_=select(p,p.x0,a,b,CFG); self.assertLessEqual(len(ids)-len(a),CFG["budget"])
        self.assertTrue(set(ids)<=set(a+b))
    def test_missing(self):
        self.assertEqual(sizes([], [{"id":"a","size_m":[1,1,1]}])["coverage"],0.)
    def test_label_invalid(self):
        raw=make(CFG)
        with self.assertRaises(ValueError): apply_labels(raw,{"labels":[{"factor_id":"invented"}]})

    def test_line_candidates(self):
        from geofactor.assemble import line_candidates
        q=np.r_[[0,0,.6],np.log([1.,1.,1.2]),0.]
        pose=look_at(np.array([0.,-5,2]),np.array([0.,0.,.6]))
        K=[500,500,320,240]
        uv,_=camera_project(cuboid(q),pose,K)
        a=line_candidates(q,{"pose":pose,"K":K},[np.r_[uv[0],uv[1]]],np.ones((480,640),bool))
        self.assertTrue(a)
        self.assertEqual(len(a[0]["alternatives"]),2)
    def test_repair_guard(self):
        from geofactor.feedback import repair
        p=Problem(make(CFG))
        with self.assertRaises(ValueError): repair(p,p.x0,["f001"],["f001"],CFG)
if __name__=="__main__": unittest.main()

