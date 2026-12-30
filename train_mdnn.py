"""Single-round training utilities. Only training and validation pairs enter fit()."""
from copy import deepcopy
import json
import resource
from time import perf_counter

import numpy as np
from mdnn import torch
from mdnn import MDNN, ROOT, LEVELS
from lv_dataset import write_csv

DEV = dict(width=128, lr=.001, batch=64, epochs=300, patience=30, clip=5., floor=.01)
PAPER = dict(width=1024, lr=1e-5, batch=100, epochs=1000, patience=0, clip=5., floor=.01)
SEEDS = [11, 23, 37]


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def fit(train, val, k, seed, log1p, path, config=DEV):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.with_suffix(".json").exists():
        return MDNN.load(path.with_suffix(".pt")), json.loads(path.with_suffix(".json").read_text())
    torch.manual_seed(seed)
    x, z = train
    model = MDNN(k, config["width"], config["floor"], log1p).fit_scaler(x,z)
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    rng = torch.Generator().manual_seed(3000+seed)
    history = []
    best, epoch_best = float("inf"), 0
    start = perf_counter()
    for epoch in range(1,config["epochs"]+1):
        t = perf_counter()
        max_norm = 0.
        for idx in torch.randperm(len(x), generator=rng).split(config["batch"]):
            loss = -model(x[idx]).log_prob(z[idx]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{path} epoch {epoch} nonfinite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),config["clip"],
                                                  error_if_nonfinite=True)
            max_norm = max(max_norm,float(norm))
            opt.step()
        with torch.no_grad():
            q = model(x)
            tr = float(-q.log_prob(z).mean())
            va = float(-model(val[0]).log_prob(val[1]).mean())
            if not np.isfinite([tr,va]).all():
                raise FloatingPointError(f"{path} epoch {epoch} invalid train/validation NLL")
            diag = q.L.diagonal(dim1=-2,dim2=-1)/model.zs
            row = dict(epoch=epoch,train=tr,val=va,seconds=perf_counter()-t,
                       grad_max=max_norm,min_diag=float(diag.min()),
                       min_weight=float(q.logw.exp().min()))
            row.update({f"weight{i}":float(w) for i,w in enumerate(q.logw.exp().mean(0))})
            history.append(row)
            if va < best:
                best, epoch_best, state = va, epoch, deepcopy(model.state_dict())
            if config["patience"] and epoch-epoch_best >= config["patience"]:
                break
    seconds = perf_counter()-start
    model.load_state_dict(state)
    model.eval()
    model.save(path.with_suffix(".pt"))
    write_csv(path.with_suffix(".csv"),history)
    meta = dict(seed=seed,k=k,log1p=log1p,config=config,epochs=epoch,best_epoch=epoch_best,
                train=history[epoch_best-1]["train"],val=best,seconds=seconds,
                params=sum(p.numel() for p in model.parameters()),
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                threads=torch.get_num_threads())
    dump(path.with_suffix(".json"),meta)
    return model,meta


@torch.no_grad()
def scores(q, z, n=512, seed=151):
    """Observation-level equal-tail coverage and mixture density level set ranks."""
    mean,cov = q.moments()
    logp = q.log_prob(z)
    samples = q.sample(n,seed)
    rank = torch.cat([q.log_prob(s) for s in samples.split(64)])
    rank = (rank >= logp).float().mean(0)
    metrics = dict(nll=-logp,mean=mean,cov=cov,weights=q.logw.exp(),rank=rank)
    for level in LEVELS:
        lab = str(round(level*100))
        lo,hi = torch.quantile(samples,samples.new_tensor([(1-level)/2,(1+level)/2]),dim=0)
        metrics["coverage"+lab] = ((lo<=z)&(z<=hi)).float()
        metrics["width"+lab] = hi-lo
        metrics["joint"+lab] = (rank<=level).float()
    return {k:v.numpy() for k,v in metrics.items()}, samples.numpy()
