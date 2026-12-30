"""Edge-additive spline KAN and its matched regression control."""
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from mdnn import torch

nn = torch.nn
F = nn.functional


@dataclass(frozen=True)
class Settings:
    widths: tuple = (4, 16, 8, 1)
    mlp: tuple = (4, 39, 39, 1)
    degree: int = 3
    intervals: int = 5
    lr: float = .001
    epochs: int = 150
    patience: int = 20
    batch: int = 64
    decay: float = 1e-4
    validation: float = .15


class SplineLayer(nn.Module):
    def __init__(self, inputs, outputs, intervals=5, degree=3):
        super().__init__()
        self.degree = degree
        self.step = 2 / intervals
        self.register_buffer("knots", torch.arange(-degree, intervals+degree+1)*self.step-1)
        self.base = nn.Linear(inputs, outputs)
        self.coef = nn.Parameter(torch.randn(outputs, inputs, intervals+degree)*.02)

    def basis(self, x):
        """Cox-de Boor recursion on a uniform grid extended past both endpoints."""
        t = self.knots
        u = x.unsqueeze(-1)
        b = ((u >= t[:-1]) & (u < t[1:])).to(x.dtype)
        for p in range(1, self.degree+1):
            b = ((u-t[:-p-1])*b[..., :-1]+(t[p+1:]-u)*b[..., 1:])/(p*self.step)
        return b

    def forward(self, x):
        return self.base(F.silu(x)) + F.linear(self.basis(x).flatten(1), self.coef.flatten(1))

    def edges(self, x):
        """Contributions [sample,output,input] before summing and adding node biases."""
        return (F.silu(x)[:,None,:]*self.base.weight +
                torch.einsum("bik,oik->boi", self.basis(x), self.coef))


def network(kind, cfg):
    layers = []
    widths = cfg.widths if kind == "KAN" else cfg.mlp
    for i,(a,b) in enumerate(zip(widths, widths[1:])):
        if i:
            layers.append(nn.Tanh() if kind == "KAN" else nn.SiLU())
        layers.append(SplineLayer(a,b,cfg.intervals,cfg.degree) if kind=="KAN" else nn.Linear(a,b))
    return nn.Sequential(*layers)


def normalize(z):
    return torch.as_tensor((z+1.)/5., dtype=torch.float32)


def fit(kind, z, discrepancy, seed, cfg):
    start = perf_counter()
    torch.manual_seed(seed)
    net = network(kind,cfg)
    x, y = normalize(z), torch.tensor(np.log1p(discrepancy),dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(x),generator=gen)
    nv = max(1, round(len(x)*cfg.validation))
    va,tr = perm[:nv],perm[nv:]
    mean,sd = y[tr].mean(),y[tr].std(correction=0).clamp_min(1e-6)
    y = (y-mean)/sd
    opt = torch.optim.Adam(net.parameters(),lr=cfg.lr,weight_decay=cfg.decay)
    best = float("inf")
    for epoch in range(1,cfg.epochs+1):
        for idx in tr[torch.randperm(len(tr),generator=gen)].split(cfg.batch):
            loss = F.mse_loss(net(x[idx]).flatten(),y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            val = F.mse_loss(net(x[va]).flatten(),y[va]).item()
        if val < best:
            best,at,state = val,epoch,deepcopy(net.state_dict())
        if epoch-at >= cfg.patience:
            break
    net.load_state_dict(state)
    net.eval()
    info = dict(training_s=perf_counter()-start,params=sum(p.numel() for p in net.parameters()),
                epochs=epoch,best_epoch=at,val_mse=best)
    return net,mean,sd,info


@torch.no_grad()
def predict(net, mean, sd, z):
    x = normalize(z)
    return (torch.cat([net(b).flatten() for b in x.split(2048)])*sd+mean).numpy()
