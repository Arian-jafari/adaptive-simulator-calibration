"""Evaluate frozen models. No optimization or selection on held-out/reference data."""
import json
import resource
from time import perf_counter

import numpy as np
from mdnn import torch
from scipy.spatial.distance import cdist

from mdnn import MDNN, Mixture, ROOT, LEVELS
from train_mdnn import SEEDS, scores, write_csv
from lv_mdnn import SPLITS, choices, subset, pairs
import lv_dataset as ds
import lotka_volterra as lv

REF = ROOT/"reference_observations"
MET = ROOT/"metrics"


class Constant:
    def __init__(self,x,z):
        self.mu = z.mean(0)
        self.L = torch.linalg.cholesky(torch.cov(z.T,correction=0))
        self.xm = x.mean(0)
        self.xs = x.std(0,correction=0).clamp_min(1e-7)

    def inputs(self,x):
        return (x-self.xm)/self.xs

    def __call__(self,x):
        n = len(x)
        return Mixture(x.new_zeros(n,1), self.mu.expand(n,1,4), self.L.expand(n,1,4,4))


def save_rows(path,rows):
    np.savez_compressed(path,**{key:np.asarray([r[key] for r in rows]) for key in rows[0]})


def references():
    path = REF/"observations.npz"
    if not path.exists():
        rows = []
        while sum(r["success"] for r in rows)<20 and len(rows)<40:
            i = len(rows)
            r = ds.execute(np.log(lv.RATES),ds.stream(20261222,i,"reference"),200000)
            rows.append(dict(stream_id=i,master_seed=20261222,**r))
        save_rows(path,rows)
    data = ds.load(path)
    print("reference",len(data["success"]),data["success"].sum(),flush=True)
    return torch.tensor(data["summaries"][data["success"]],dtype=torch.float32)


def outside(samples,name):
    lo,hi = ds.Uniform(name).bounds
    return ((samples<lo)|(samples>hi)).any(-1).mean(0)


def reference_diagnostics(tag,name,model,x,ref):
    train = model.inputs(x).numpy()
    transformed = model.inputs(ref).numpy()
    distances = cdist(train,train)
    np.fill_diagonal(distances,np.inf)
    nn = cdist(transformed,train).min(1)
    percentile = (distances.min(1)[:,None] <= nn).mean(0)
    q = model(ref)
    mean,cov = q.moments()
    draws = q.sample(1024,306).numpy()
    borders = np.array([[(1-p)/2,(1+p)/2] for p in LEVELS])
    limits = np.quantile(draws,borders,axis=0)
    distance = np.linalg.norm(mean.numpy()-np.log(lv.RATES),axis=1)
    out = outside(draws,name)
    np.savez_compressed(REF/f"{tag}.npz",mean=mean,cov=cov,samples=draws,intervals=limits,
                        distance=distance,outside=out,nearest=nn,percentile=percentile)
    # Five matched observations per model. No clipping, resampling or feedback.
    path = REF/f"{tag}-predictive.npz"
    if not path.exists():
        rows = []
        for i in range(5):
            z = draws[0,i].astype(float)
            result = ds.execute(z,ds.stream(20261223,i,"simulation"),200000)
            discrepancy = np.nan
            if result["success"]:
                v = torch.tensor(result["summaries"][None],dtype=x.dtype)
                # Common training-only log-mean scaler for predictive comparisons.
                def transform(t):
                    return torch.cat((t[:,:2].log1p(),t[:,2:]),1)
                sd = transform(x).std(0,correction=0).clamp_min(1e-7)
                discrepancy = float(((transform(v)-transform(ref[i:i+1]))/sd).norm())
            rows.append(dict(ref_index=i,master_seed=20261223,z=z,discrepancy=discrepancy,**result))
        save_rows(path,rows)
    pred = ds.load(path)
    good = pred["success"]
    return dict(ref_distance=distance.mean(),ref_out=out.mean(),ref_nn95=(percentile>=.95).sum(),
                predictive_valid=good.sum(),predictive_seconds=pred["seconds"].sum(),
                predictive_distance=pred["discrepancy"][good].mean() if good.any() else "")


@torch.no_grad()
def evaluate(name,ref):
    data = [subset(name,seeds) for seeds in SPLITS.values()]
    tr,va,te = map(pairs,data)
    x,z = te
    splits = choices(name)
    jobs = [(0,"constant",0)]+[(k,t,s) for k in (1,4) for t in ("standard","log1p") for s in SEEDS]
    rows,groups = [],[]
    for k,t,s in jobs:
        tag = f"{name}-{k}-{t}-{s}"
        if k:
            path = ROOT/"checkpoints"/tag
            model = MDNN.load(path.with_suffix(".pt"))
            meta = json.loads(path.with_suffix(".json").read_text())
        else:
            start = perf_counter()
            model = Constant(*tr)
            meta = dict(seconds=perf_counter()-start,params=14,
                        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
            np.savez(ROOT/f"checkpoints/{tag}.npz",mu=model.mu,L=model.L)
        q = model(x)
        start = perf_counter()
        for _ in range(50):
            model(x)
        us = (perf_counter()-start)*1e6/(50*len(x))
        d,draws = scores(q,z,1024)
        d["outside"] = outside(draws,name)
        perm = torch.randperm(len(x),generator=torch.Generator().manual_seed(602))
        d["shuffled"] = -model(x[perm]).log_prob(z).numpy()
        for key,v in d.items():
            if not np.isfinite(v).all():
                raise FloatingPointError(f"{tag}: nonfinite {key}")
        np.savez_compressed(MET/f"{tag}.npz",**data[-1],**d)
        delta = d["mean"]-z.numpy()
        identity = dict(tag=tag,support=name,k=k,transform=t,seed=s,
                        selected=k==0 or splits[str(k)]["selected"]==t)
        row = dict(**identity,train=float(-model(tr[0]).log_prob(tr[1]).mean()),
                   val=float(-model(va[0]).log_prob(va[1]).mean()),test=d["nll"].mean(),
                   shuffled=d["shuffled"].mean(),outside=d["outside"].mean(),
                   seconds=meta["seconds"],us=us,params=meta["params"],peak_mib=meta["peak_mib"])
        for j in range(4):
            row[f"mae{j+1}"] = abs(delta[:,j]).mean()
            row[f"rmse{j+1}"] = np.sqrt((delta[:,j]**2).mean())
            row[f"weight{j+1}"] = d["weights"][:,j].mean() if j<max(k,1) else 0.
        row["min_utilization"] = d["weights"].mean(0).min()
        row["min_diag"] = float(q.L.diagonal(dim1=-2,dim2=-1).min())
        for level in (50,80,90,95):
            for prefix in ("coverage","width","joint"):
                key = prefix+str(level)
                row[key] = d[key].mean()
                if prefix!="joint":
                    for j in range(4):
                        row[key+f"_z{j+1}"] = d[key][:,j].mean()
        for g in ("early","later","none"):
            mask = data[-1]["group"]==g
            groups.append(dict(**identity,group=g,n=mask.sum(),
                nll=d["nll"][mask].mean() if mask.any() else "",
                mae=abs(delta[mask]).mean() if mask.any() else "",
                joint90=d["joint90"][mask].mean() if mask.any() else ""))
        row.update(reference_diagnostics(tag,name,model,tr[0],ref))
        rows.append(row)
        print(tag,row["test"],row["shuffled"],flush=True)
    single = np.mean([r["test"] for r in rows if r["k"]==1 and r["selected"]])
    for row in rows:
        row["gain_constant"] = rows[0]["test"]-row["test"]
        row["gain_single"] = single-row["test"]
    write_csv(MET/f"models-{name}.csv",rows)
    write_csv(MET/f"extinction-{name}.csv",groups)


if __name__=="__main__":
    for name in ds.BOXES:
        choices(name)
    ref = references()
    for name in ds.BOXES:
        evaluate(name,ref)
