"""Replay final KAN fits and estimate nonadditivity of log-discrepancy scores."""
import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np
from kan_model import Settings, fit, predict
from joint_sampling import rng, uniform, GLOBAL, POOL
from run_joint_recovery import ROOT
from lv_dataset import load, write_csv


def inspect(root,r,s,config):
    start = process_time()
    folder=root/f"ref{r}-seed{s}"
    j=config["rounds"]
    a=[load(folder/f"{'KAN' if i>1 else 'Fixed'}-{i}.npz") for i in range(1,j+1)]
    d=np.concatenate([p["d"] for p in a[:-1]])
    z=np.vstack([p["z"] for p in a[:-1]])
    ok=np.isfinite(d)
    key=(config["master"],r,s,j)
    seed=int(rng(key,4).integers(2**31))
    net,mean,sd,_=fit("KAN",z[ok],d[ok],seed,Settings(**config["settings"]))
    pool=uniform(GLOBAL,POOL,rng(key,5))
    score=predict(net,mean,sd,pool)
    order=np.argsort(score)[:1000]
    np.testing.assert_equal(pool[order],a[-1]["region"])
    np.testing.assert_allclose(score[order],a[-1]["scores"],atol=1e-6)
    # Independent uniform A and B. Jansen first-order estimators for each coordinate.
    A,B=[uniform(GLOBAL,POOL,rng(key,i)) for i in (80,81)]
    def f(x):
        return predict(net,mean,sd,x).astype(float)
    left,right=f(A),f(B)
    var=np.var(np.r_[left,right])
    first=[]
    for i in range(4):
        mixed=B.copy()
        mixed[:,i]=A[:,i]
        first.append(1-np.mean((left-f(mixed))**2)/(2*var))
    # Recombine the same marginal values, independently across columns.
    g=rng(key,82)
    region=pool[order]
    recombined=np.column_stack([g.permutation(col) for col in region.T])
    return dict(ref=r,seed=s,interaction=1-sum(first),
                retained=np.mean(f(recombined)<=score[order[-1]]),
                cpu_s=process_time()-start,**{f"main_z{i+1}":v for i,v in enumerate(first)})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT)
    root=parser.parse_args().output
    config=json.loads((root/"config.json").read_text())
    rows=[]
    for s in range(config["seeds"]):
        for r in range(config["references"]):
            row=inspect(root,r,s,config)
            rows.append(row)
            print(row,flush=True)
    write_csv(root/"structure.csv",rows)
