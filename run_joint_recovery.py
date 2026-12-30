"""CPU single-observation adaptive search. Independent resimulation is never fed back."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from time import perf_counter, process_time

import numpy as np
import lv_dataset as ds
from joint_sampling import METHODS, N, propose, rng
from kan_model import Settings

ROOT = Path("results/stage3-joint-recovery")


def transform(x):
    y = x.copy()
    y[..., :2] = np.log1p(y[..., :2])
    return y


def scaler():
    parts = []
    for i in range(6):
        data = ds.load(ds.ROOT/"datasets"/f"Broad-{i}.npz")
        parts.append(data["summaries"][data["B"] & data["success"]])
    x = transform(np.vstack(parts))
    return x.mean(0),x.std(0)


def collect(z,key,role,reference,scale):
    rows = [ds.execute(v,rng(key,role,i),200000) for i,v in enumerate(z)]
    data = {k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    data["z"] = z
    data["d"] = np.linalg.norm((transform(data["summaries"])-transform(reference))/scale,axis=1)
    assert np.array_equal(data["success"],np.isfinite(data["d"]))
    return data


def one_round(folder,method,key,history,reference,scale,cfg):
    start = perf_counter()
    cpu = process_time()
    z,d = history
    valid = np.isfinite(d)
    picks,info,extra = propose(method,key,z[valid],d[valid],cfg)
    data = collect(picks,key,10,reference,scale)
    info["search_s"] = perf_counter()-start
    z,d = np.vstack((z,picks)),np.r_[d,data["d"]]
    assert np.isfinite(d).sum()>=5
    best = np.argsort(d)[:5]
    evaluation = collect(np.repeat(z[best],5,axis=0),key,11,reference,scale)
    info.update(total_s=perf_counter()-start,cpu_s=process_time()-cpu)
    np.savez_compressed(folder/f"{method}-{key[-1]}.npz",**data,**info,**extra,
                        **{"eval_"+k:v for k,v in evaluation.items()})
    return z,d


def worker(job):
    root,master,r,s,method,rounds,cfg,reference,scale = job
    folder = root/f"ref{r}-seed{s}"
    folder.mkdir(exist_ok=True)
    initial = folder/"Fixed-1.npz"
    if method=="initial":
        if not initial.exists():
            one_round(folder,"Fixed",(master,r,s,1),(np.empty((0,4)),np.empty(0)),reference,scale,cfg)
    else:
        first = ds.load(initial)
        history = first["z"],first["d"]
        for j in range(2,rounds+1):
            path = folder/f"{method}-{j}.npz"
            if path.exists():
                d = ds.load(path)
                history = np.vstack((history[0],d["z"])),np.r_[history[1],d["d"]]
            else:
                history = one_round(folder,method,(master,r,s,j),history,reference,scale,cfg)
    return r,s,method


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--workers",type=int,default=7)
    parser.add_argument("--output",type=Path,default=ROOT)
    parser.add_argument("--settings",type=Path,help="JSON overrides for kan_model.Settings")
    args = parser.parse_args()
    cfg = Settings(**(json.loads(args.settings.read_text()) if args.settings else {}))
    root = args.output
    root.mkdir(exist_ok=True,parents=True)
    master,nr,ns,rounds = (39000,1,1,3) if args.smoke else (39001,5,3,5)
    config = dict(master=master,references=nr,seeds=ns,rounds=rounds,settings=asdict(cfg),
                  workers=args.workers,attempts=N)
    path = root/"config.json"
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(config)):
        raise ValueError("Use a fresh output directory")
    path.write_text(json.dumps(config,indent=2))
    start = perf_counter()
    center,scale = scaler()
    np.savez(root/"scaler.npz",center=center,scale=scale)
    refs = []
    i = 0
    while len(refs)<nr:
        path = root/f"observation-{i}.npz"
        if not path.exists():
            result = ds.execute(np.log(ds.lv.RATES),ds.stream(master,i,"reference"),200000)
            np.savez_compressed(path,**result)
        obs = ds.load(path)
        if obs["success"]:
            refs.append(obs["summaries"])
        i+=1
    with ProcessPoolExecutor(args.workers) as pool:
        for methods in [("initial",),("KAN","MLP","Global","Gaussian","Fixed")]:
            jobs = [(root,master,r,s,m,rounds,cfg,refs[r],scale)
                    for s in range(ns) for r in range(nr) for m in methods]
            from concurrent.futures import as_completed
            for task in as_completed([pool.submit(worker,j) for j in jobs]):
                print(*task.result(),round(perf_counter()-start,2),flush=True)
    (root/"elapsed.json").write_text(json.dumps(dict(wall_s=perf_counter()-start,reference_attempts=i)))


if __name__=="__main__":
    main()
