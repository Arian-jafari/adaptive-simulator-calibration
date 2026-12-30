"""Search proposals depend only on successful log parameters and measured discrepancies."""
import numpy as np
from kan_model import fit, predict
from lv_dataset import Uniform

METHODS = ("Fixed","Global","Gaussian","MLP","KAN")
INITIAL = Uniform("Misspecified")
GLOBAL = Uniform("Broad")
N = 125
POOL = 20000


def rng(key, role, index=0):
    return np.random.default_rng(np.random.SeedSequence([*key,role,index]))


def uniform(box, count, generator):
    return generator.uniform(*box.bounds,size=(count,4))


def elite_gaussian(z,d,count,g):
    elite = z[np.argsort(d)[:max(2,int(np.ceil(len(z)*.20)))]]
    cov = np.cov(elite.T)+.1**2*np.eye(4)
    lo,hi = GLOBAL.bounds
    good = []
    while len(good)<count:
        draws = g.multivariate_normal(elite.mean(0),cov,size=2*count)
        good.extend(draws[((lo<=draws)&(draws<=hi)).all(1)])
    return np.array(good[:count])


def propose(kind, key, z, d, cfg):
    info = dict(training_s=0.,params=0,epochs=0,best_epoch=0,val_mse=np.nan)
    extra = {}
    if kind=="Fixed":
        return uniform(INITIAL,N,rng(key,1)),info,extra
    explore = uniform(GLOBAL,25,rng(key,2))
    if kind=="Global":
        focus = uniform(GLOBAL,100,rng(key,3))
    elif kind=="Gaussian":
        focus = elite_gaussian(z,d,100,rng(key,3))
    elif kind in ("KAN","MLP"):
        seed = int(rng(key,4).integers(2**31))
        model,mean,sd,info = fit(kind,z,d,seed,cfg)
        pool = uniform(GLOBAL,POOL,rng(key,5))
        score = predict(model,mean,sd,pool)
        region = np.argsort(score)[:POOL//20]
        picks = rng(key,6).choice(region,100,replace=False)
        focus = pool[picks]
        extra.update(region=pool[region], scores=score[region],
                     prediction=np.r_[score[picks],predict(model,mean,sd,explore)])
        if kind=="KAN":
            from mdnn import torch
            with torch.no_grad():
                u = torch.linspace(-1,1,201)
                extra["edge"] = model[0].edges(u[:,None].expand(-1,4)).numpy()
                extra["base"] = model[0].base.weight.numpy()
                extra["coef"] = model[0].coef.numpy()
    else:
        raise ValueError(kind)
    return np.vstack((focus,explore)),info,extra
