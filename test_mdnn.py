import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import multivariate_normal
from scipy.special import logsumexp
from mdnn import torch

from mdnn import MDNN, decode


class DensityTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22)
        self.raw = torch.randn(6,60,dtype=torch.double)*.25
        self.q = decode(self.raw,4,.01)
        self.x = torch.rand(6,9)
        self.z = torch.randn(6,4)

    def test_shapes(self):
        self.assertEqual([tuple(t.shape) for t in MDNN()(self.x)], [(6,4),(6,4,4),(6,4,4,4)])
        self.assertEqual(MDNN().net[-1].out_features,60)

    def test_weights(self):
        torch.testing.assert_close(self.q.logw.exp().sum(-1), torch.ones(6,dtype=torch.double))

    def test_positive(self):
        self.assertTrue((torch.linalg.eigvalsh(self.q.L @ self.q.L.mT)>0).all())
        self.assertTrue((torch.linalg.eigvalsh(self.q.moments()[1])>0).all())

    def reference(self,k):
        q = decode(self.raw[:,:15*k],k,.01)
        cov = q.L @ q.L.mT
        expected = [logsumexp([float(q.logw[i,j])+multivariate_normal.logpdf(
            self.z[i],q.mu[i,j],cov[i,j]) for j in range(k)]) for i in range(6)]
        np.testing.assert_allclose(q.log_prob(self.z.double()),expected,rtol=1e-10)

    def test_gaussian(self):
        self.reference(1)

    def test_mixture(self):
        self.reference(4)

    def test_extreme(self):
        self.raw[:,:4] = torch.tensor([-1e5,1e5,0,0])
        self.raw[:,20:] = -100.
        q = decode(self.raw,4,.01)
        self.assertTrue(q.log_prob(self.z.double()).isfinite().all())

    def test_gradients(self):
        r = self.raw[:2].clone().requires_grad_()
        def loss(raw):
            return -decode(raw,4,.01).log_prob(self.z[:2].double()).mean()
        self.assertTrue(torch.autograd.gradcheck(loss,(r,)))
        self.assertTrue(torch.autograd.grad(loss(r),r)[0].isfinite().all())

    def test_moments(self):
        q = decode(self.raw[:1],4,.01)
        a = q.sample(100000,2)[:,0]
        mean,cov = q.moments()
        torch.testing.assert_close(mean[0],a.mean(0),rtol=0,atol=.015)
        torch.testing.assert_close(cov[0],a.T.cov(),rtol=0,atol=.02)

    def test_restore(self):
        m = MDNN(log1p=True).fit_scaler(self.x,self.z)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"test.pt"
            m.save(path)
            torch.testing.assert_close(m(self.x), MDNN.load(path)(self.x))

    def test_reproducible(self):
        torch.manual_seed(3)
        a = MDNN()(self.x).sample(15,9)
        torch.manual_seed(3)
        torch.testing.assert_close(a, MDNN()(self.x).sample(15,9))

    def test_jacobian(self):
        x,z = self.x.double(),self.z.double()*3
        m = MDNN().double().fit_scaler(x,z)
        q = decode(m.net(m.inputs(x)),4,.01)
        expected = q.log_prob((z-m.zm)/m.zs)-m.zs.log().sum()
        torch.testing.assert_close(m(x).log_prob(z),expected)

    def test_train_only(self):
        self.x[:,3] = 1.
        m = MDNN(log1p=True).fit_scaler(self.x[:4],self.z[:4])
        m(self.x[4:]*100)
        torch.testing.assert_close(m.xm,m.transform(self.x[:4]).mean(0))
        torch.testing.assert_close(m.zm,self.z[:4].mean(0))
        self.assertEqual(m.xs[3],1)
        torch.testing.assert_close(m.transform(self.x)[:,2:],self.x[:,2:])
