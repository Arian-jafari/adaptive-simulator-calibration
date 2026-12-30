import unittest
from unittest.mock import patch
import numpy as np
from scipy.interpolate import BSpline
from kan_model import Settings, SplineLayer, network, torch
from joint_sampling import GLOBAL, METHODS, propose, N
from run_joint_recovery import collect


class JointTests(unittest.TestCase):
    def test_splines(self):
        layer = SplineLayer(1,2)
        x = torch.linspace(-1,1,101)[:,None]
        basis = layer.basis(x)[:,0]
        expected = BSpline.design_matrix(x.numpy().ravel(),layer.knots.numpy(),3).toarray()
        np.testing.assert_allclose(basis,expected,atol=1e-6)
        torch.testing.assert_close(basis.sum(1),torch.ones(101))

    def test_backward(self):
        model = network("KAN",Settings())
        x = torch.rand(20,4)*2-1
        y = model(x)
        self.assertEqual(tuple(y.shape),(20,1))
        torch.testing.assert_close(model[0](x),model[0].edges(x).sum(-1)+model[0].base.bias)
        y.mean().backward()
        for p in model.parameters():
            self.assertTrue(p.grad.isfinite().all() and p.grad.abs().sum()>0)

    def test_bounds_replay_no_truth(self):
        z = np.random.default_rng(4).uniform(-5,2,(125,4))
        for method in METHODS:
            args = method,(75,0,0,2),z,np.linalg.norm(z,axis=1),Settings(epochs=2)
            a = propose(*args)[0]
            with patch("lotka_volterra.RATES",np.full(4,np.nan)):
                b = propose(*args)[0]
            np.testing.assert_equal(a,b)
            self.assertEqual(a.shape,(125,4))
            self.assertTrue(((a>=-6)&(a<=4)).all())
            self.assertEqual(len(np.unique(a,axis=0)),125)

    def test_shared_budget(self):
        key = (44,0,0,1)
        z = propose("Fixed",key,None,None,Settings())[0]
        a = collect(z,key,10,np.zeros(9),np.ones(9))
        b = collect(z,key,10,np.zeros(9),np.ones(9))
        np.testing.assert_equal(a["paths"],b["paths"])
        self.assertEqual(len(a["success"]),N)
        self.assertEqual(5*N,625)
