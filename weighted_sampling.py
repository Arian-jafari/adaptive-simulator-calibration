"""Stage 5 weighted KAN proposals on the frozen Stage 4 histories."""
import argparse, hashlib, json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from kan_model import Settings, fit, predict, torch
from joint_sampling import GLOBAL, POOL, rng, uniform
from run_joint_recovery import collect, scaler
from geometry_ablation import histories, tag, history_files
from lv_dataset import load

ROOT = Path("results/stage5-weighted-sampling")
SOURCE = Path("results/my-full-run")
STAGE4 = Path("results/stage4-geometry-ablation")
COUNT = 100
MASTER = 48001  # Stage 4 pool/history key; proposal simulation roles remain distinct.
TARGETS = (("Weighted20", 4000), ("Weighted5", 1000), ("Weighted1", 200))

def weights_for_ess(prediction, target):
    """Return beta, normalized weights and the achieved ESS."""
    p = np.asarray(prediction, dtype=float)
    def at(beta):
        logw = -beta*p
        logw -= logw.max()
        w = np.exp(logw); w /= w.sum()
        return w, 1.0/np.sum(w*w)
    lo, hi = 0.0, 1.0
    while at(hi)[1] > target:
        hi *= 2.0
    for _ in range(80):
        mid = (lo+hi)/2
        if at(mid)[1] > target: lo = mid
        else: hi = mid
    w, ess = at((lo+hi)/2)
    return (lo+hi)/2, w, ess

def atomic_save(path, **data):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)

def worker(job):
    source, output, history, cfg, scale, reference = job
    path = output / "batches" / (tag(history)+".npz")
    if path.exists(): return tag(history), "cached"
    start, cpu = perf_counter(), process_time()
    ref, seed, end, origin = history
    key = (MASTER, ref, seed, end, {"Shared":0,"KAN":1,"MLP":2}[origin])
    batches = [load(p) for p in history_files(source, history)]
    z = np.vstack([b["z"] for b in batches]); d = np.concatenate([b["d"] for b in batches])
    valid = np.isfinite(d); assert valid.sum() >= 10
    fit_seed = int(rng(key, 1).integers(2**31))
    pool = uniform(GLOBAL, POOL, rng(key, 2))
    model, mean, sd, info = fit("KAN", z[valid], d[valid], fit_seed, cfg)
    t = perf_counter(); prediction = predict(model, mean, sd, pool); score_s = perf_counter()-t
    designs, diagnostics = [], []
    for j, (name, target) in enumerate(TARGETS):
        beta, w, ess = weights_for_ess(prediction, target)
        # choice uses probabilities directly and replacement is intentional.
        picks = rng(key, 30+j).choice(POOL, COUNT, replace=True, p=w)
        designs.append(pool[picks])
        diagnostics.append((beta, ess, len(np.unique(picks)), float(w.max()), w, picks))
    outcomes=[]; sim_s=[]
    for j, points in enumerate(designs):
        t=perf_counter(); outcomes.append(collect(points, key, 20+j, reference, scale)); sim_s.append(perf_counter()-t)
    combined={k:np.stack([b[k] for b in outcomes]) for k in outcomes[0]}
    atomic_save(path, **combined, **info, prediction=prediction, pool=pool, z_history=z,
                d_history=d, valid_history=valid, fit_seed=fit_seed, key=key,
                beta=np.array([x[0] for x in diagnostics]), achieved_ess=np.array([x[1] for x in diagnostics]),
                unique=np.array([x[2] for x in diagnostics]), max_probability=np.array([x[3] for x in diagnostics]),
                picks=np.array([x[5] for x in diagnostics]), fit_s=info["training_s"], score_s=score_s,
                sim_s=np.array(sim_s), wall_s=perf_counter()-start, cpu_s=process_time()-cpu)
    return tag(history), round(perf_counter()-start,2)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--source",type=Path,default=SOURCE); ap.add_argument("--output",type=Path,default=ROOT)
    ap.add_argument("--workers",type=int,default=7); ap.add_argument("--smoke",action="store_true"); a=ap.parse_args()
    cfg=json.loads((a.source/"config.json").read_text()); assert (cfg["references"],cfg["seeds"],cfg["rounds"])==(5,3,5)
    settings=Settings(**cfg["settings"]); center,scale=scaler()
    refs=[load(p)["summaries"] for p in sorted(a.source.glob("observation-*.npz")) if load(p)["success"]]; assert len(refs)==5
    jobs=list(histories()); jobs=jobs[:1] if a.smoke else jobs
    a.output.mkdir(parents=True,exist_ok=True); (a.output/"batches").mkdir(exist_ok=True)
    files=[Path(x) for h in jobs for x in history_files(a.source,h)] + list(a.source.glob("observation-*.npz")) + [a.source/"config.json",a.source/"scaler.npz"]
    files += [Path(x) for x in ("weighted_sampling.py","geometry_ablation.py","kan_model.py","joint_sampling.py","run_joint_recovery.py","lotka_volterra.py","lv_dataset.py","mdnn.py")]
    manifest={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))}
    record=dict(source=str(a.source),stage4=str(STAGE4),master=MASTER,settings=asdict(settings),smoke=a.smoke,histories=len(jobs),attempts=COUNT,targets=dict(TARGETS),manifest=manifest,torch=str(torch.__version__),numpy=np.__version__,threads=torch.get_num_threads())
    cp=a.output/"config.json"; serial=json.dumps(record,indent=2)
    if cp.exists() and cp.read_text()!=serial: raise ValueError("Existing experiment has a different configuration")
    cp.write_text(serial); np.savez(a.output/"scaler.npz",center=center,scale=scale)
    t=perf_counter()
    with ProcessPoolExecutor(a.workers) as pool:
        fs=[pool.submit(worker,(a.source,a.output,h,settings,scale,refs[h[0]])) for h in jobs]
        for n,f in enumerate(as_completed(fs),1): print(n,len(jobs),*f.result(),round(perf_counter()-t,1),flush=True)
    (a.output/"elapsed.json").write_text(json.dumps(dict(wall_s=perf_counter()-t,workers=a.workers)))

if __name__=="__main__": main()
