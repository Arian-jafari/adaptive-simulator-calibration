"""CPU full-covariance conditional Gaussian mixtures, with log-rate density units."""
import math
import os
from pathlib import Path
from typing import NamedTuple

# Stage 2 uses only the pinned project-local CPU distribution.
import sys
vendor = Path(__file__).resolve().parent/"vendor"
if vendor.is_dir() and str(vendor) not in sys.path:
    sys.path.insert(0,str(vendor))

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(os.environ.get("MDNN_ROOT", "results/stage2-mdnn"))
torch.set_num_threads(int(os.environ.get("MDNN_THREADS", "1")))
LEVELS = (.5, .8, .9, .95)


class Mixture(NamedTuple):
    logw: torch.Tensor
    mu: torch.Tensor
    L: torch.Tensor

    def log_prob(self, z):
        # z is [batch,4] or [draws,batch,4].
        delta = z.unsqueeze(-2) - self.mu
        v = torch.linalg.solve_triangular(self.L, delta.unsqueeze(-1), upper=False)
        log_volume = self.L.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        return torch.logsumexp(self.logw - log_volume - .5*v.square().sum((-2,-1))
                               - 2*math.log(2*math.pi), -1)

    def moments(self):
        w = self.logw.exp().unsqueeze(-1)
        mean = (w*self.mu).sum(1)
        delta = (self.mu-mean[:, None]).unsqueeze(-1)
        cov = self.L @ self.L.mT + delta @ delta.mT
        return mean, (w.unsqueeze(-1)*cov).sum(1)

    def sample(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        ids = torch.multinomial(self.logw.exp(), n, replacement=True, generator=g).T
        rows = torch.arange(len(self.mu))
        noise = torch.randn(n, len(rows), 4, 1, dtype=self.mu.dtype, generator=g)
        return self.mu[rows, ids] + (self.L[rows, ids] @ noise).squeeze(-1)


def decode(raw, k, floor):
    logits, means, lower = raw.split([k, 4*k, 10*k], dim=-1)
    i, j = torch.tril_indices(4, 4)
    a = lower.reshape(-1, k, 10)
    L = raw.new_zeros(len(raw), k, 4, 4)
    L[..., i, j] = torch.where(i == j, F.softplus(a) + floor, a)
    return Mixture(logits.log_softmax(-1), means.reshape(-1, k, 4), L)


class MDNN(nn.Module):
    def __init__(self, k=4, width=128, floor=.01, log1p=False):
        super().__init__()
        if floor <= 0:
            raise ValueError("Cholesky floor must be positive")
        self.config = dict(k=k, width=width, floor=floor, log1p=log1p)
        layers = []
        for d in (9, width, width):
            layers.extend([nn.Linear(d, width), nn.SiLU()])
        self.net = nn.Sequential(*layers, nn.Linear(width, 15*k))
        for name, d in [('xm',9), ('xs',9), ('zm',4), ('zs',4)]:
            self.register_buffer(name, torch.ones(d) if name.endswith('s') else torch.zeros(d))

    def transform(self, x):
        if self.config["log1p"]:
            return torch.cat((x[:, :2].log1p(), x[:, 2:]), 1)
        return x

    @torch.no_grad()
    def fit_scaler(self, x, z):
        x = self.transform(x)
        for data, m, s in [(x,self.xm,self.xs), (z,self.zm,self.zs)]:
            m.copy_(data.mean(0))
            std = data.std(0, correction=0)
            s.copy_(torch.where(std < 1e-7, 1., std))
        return self

    def inputs(self, x):
        return (self.transform(x)-self.xm)/self.xs

    def forward(self, x):
        q = decode(self.net(self.inputs(x)), self.config["k"], self.config["floor"])
        # Left-scale L by diag(zs), incorporating the density Jacobian.
        return Mixture(q.logw, self.zm+self.zs*q.mu, self.zs[:, None]*q.L)

    def save(self, path):
        torch.save(dict(config=self.config, state=self.state_dict()), path)

    @classmethod
    def load(cls, path):
        data = torch.load(path, weights_only=True, map_location="cpu")
        model = cls(**data["config"]).to(data["state"]["xm"].dtype)
        model.load_state_dict(data["state"])
        return model.eval()
