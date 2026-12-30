"""Common-history geometry ablation with fresh, matched simulation streams."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from kan_model import Settings, fit, predict, torch
from joint_sampling import GLOBAL, POOL, rng, uniform
from run_joint_recovery import collect, scaler
from lv_dataset import load

ROOT = Path("results/stage4-geometry-ablation")
SOURCE = Path("results/my-full-run")
METHODS = ("KAN Joint", "KAN Independent", "KAN Rectangle", "KAN Gaussian", "MLP Joint")
COUNT = 100
MASTER = 48001


def histories():
    for ref in range(5):
        for seed in range(3):
            yield ref, seed, 1, "Shared"
            for end in (2, 3, 4):
                for origin in ("KAN", "MLP"):
                    yield ref, seed, end, origin


def history_files(source, history):
    ref, seed, end, origin = history
    folder = source / f"ref{ref}-seed{seed}"
    return [folder / "Fixed-1.npz"] + [
        folder / f"{origin}-{j}.npz" for j in range(2, end + 1)
    ]


def tag(history):
    ref, seed, end, origin = history
    return f"ref{ref}-seed{seed}-round{end}-{origin}"


def recombine(region, generator):
    independent = np.column_stack([generator.permutation(col) for col in region.T])
    np.testing.assert_array_equal(np.sort(region, axis=0), np.sort(independent, axis=0))
    return independent


def gaussian(region, generator):
    lo, hi = GLOBAL.bounds
    covariance = np.cov(region.T) + .01 * np.eye(4)
    accepted = []
    total = 0
    while sum(map(len, accepted)) < COUNT:
        draws = generator.multivariate_normal(region.mean(0), covariance, size=COUNT)
        total += len(draws)
        accepted.append(draws[((lo <= draws) & (draws <= hi)).all(axis=1)])
    return np.concatenate(accepted)[:COUNT], covariance, total


def atomic_save(path, **data):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


def worker(job):
    source, output, history, cfg, scale, reference = job
    path = output / "batches" / (tag(history) + ".npz")
    if path.exists():
        return tag(history), "cached"
    start, cpu = perf_counter(), process_time()
    ref, seed, end, origin = history
    key = (MASTER, ref, seed, end, {"Shared": 0, "KAN": 1, "MLP": 2}[origin])
    batches = [load(p) for p in history_files(source, history)]
    z = np.vstack([b["z"] for b in batches])
    d = np.concatenate([b["d"] for b in batches])
    valid = np.isfinite(d)
    assert len(z) == 125 * end and valid.sum() >= 10
    fit_seed = int(rng(key, 1).integers(2**31))
    pool = uniform(GLOBAL, POOL, rng(key, 2))
    models = {}
    regions = []
    scores = []
    fit_times = []
    score_times = []
    info = {}
    for kind in ("KAN", "MLP"):
        model, mean, sd, meta = fit(kind, z[valid], d[valid], fit_seed, cfg)
        models[kind] = (model, mean, sd)
        fit_times.append(meta["training_s"])
        t = perf_counter()
        score = predict(model, mean, sd, pool)
        assert np.isfinite(score).all()
        index = np.argsort(score)[:POOL // 20]
        regions.append(pool[index])
        scores.append(score[index])
        score_times.append(perf_counter()-t)
        info.update({kind+"_"+k:v for k,v in meta.items()})
    region, mlp_region = regions
    designs = []
    design_times = []
    t = perf_counter()
    idx = rng(key, 3).choice(len(region), COUNT, replace=False)
    designs.append(region[idx])
    design_times.append(perf_counter()-t)
    t = perf_counter()
    independent = recombine(region, rng(key, 4))
    designs.append(independent[idx])
    design_times.append(perf_counter()-t)
    t = perf_counter()
    lo, hi = np.quantile(region, [.025, .975], axis=0)
    designs.append(rng(key, 5).uniform(lo, hi, size=(COUNT, 4)))
    design_times.append(perf_counter()-t)
    t = perf_counter()
    draws, cov, generated = gaussian(region, rng(key, 6))
    designs.append(draws)
    design_times.append(perf_counter()-t)
    t = perf_counter()
    designs.append(mlp_region[idx])
    design_times.append(perf_counter()-t)
    outcomes = []
    sim_times, diagnostic_times = [], []
    predictions = []
    for method, points in enumerate(designs):
        assert points.shape == (COUNT, 4) and ((points >= -6) & (points <= 4)).all()
        t = perf_counter()
        prediction = predict(*models["MLP" if method == 4 else "KAN"], points)
        predictions.append(prediction)
        diagnostic_times.append(perf_counter()-t)
        t = perf_counter()
        outcomes.append(collect(points, key, 10, reference, scale))
        sim_times.append(perf_counter()-t)
    combined = {k:np.stack([b[k] for b in outcomes]) for k in outcomes[0]}
    atomic_save(path, **combined, **info, region=region, independent=independent,
                mlp_region=mlp_region, region_scores=np.array(scores), indices=idx,
                rectangle_lo=lo, rectangle_hi=hi, rectangle_volume=np.prod(hi-lo),
                gaussian_cov=cov, gaussian_generated=generated, predictions=predictions,
                previous_best=np.min(d[valid]), previous_top10=np.sort(d[valid])[:10].mean(),
                history_valid=valid.sum(), fit_seed=fit_seed, key=key,
                fit_s=fit_times, score_s=score_times, design_s=design_times,
                sim_s=sim_times, diagnostic_s=diagnostic_times,
                wall_s=perf_counter()-start, cpu_s=process_time()-cpu)
    return tag(history), round(perf_counter()-start, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    source, output = args.source, args.output
    config = json.loads((source / "config.json").read_text())
    assert (config["references"], config["seeds"], config["rounds"]) == (5,3,5)
    cfg = Settings(**config["settings"])
    center, scale = scaler()
    np.testing.assert_array_equal(scale, load(source/"scaler.npz")["scale"])
    refs = [load(p)["summaries"] for p in sorted(source.glob("observation-*.npz"))
            if load(p)["success"]]
    assert len(refs)==5
    jobs = list(histories())
    assert len(jobs)==105
    if args.smoke:
        jobs = [jobs[0]]
    output.mkdir(parents=True, exist_ok=True)
    (output/"batches").mkdir(exist_ok=True)
    files = set(p for h in jobs for p in history_files(source,h))
    files.update(source.glob("observation-*.npz"))
    files.update([source/"config.json", source/"scaler.npz"])
    files.update(Path(p) for p in ("geometry_ablation.py","kan_model.py","joint_sampling.py",
                                  "run_joint_recovery.py","lotka_volterra.py","lv_dataset.py","mdnn.py"))
    manifest = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    record = dict(source=str(source), master=MASTER, settings=asdict(cfg), smoke=args.smoke,
                  histories=len(jobs), attempts=COUNT, methods=METHODS, manifest=manifest,
                  torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads())
    config_path = output/"config.json"
    serial = json.dumps(record, indent=2)
    if config_path.exists() and config_path.read_text()!=serial:
        raise ValueError("Existing experiment has a different configuration")
    config_path.write_text(serial)
    np.savez(output/"scaler.npz",center=center,scale=scale)
    start = perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(worker,(source,output,h,cfg,scale,refs[h[0]])) for h in jobs]
        for n,f in enumerate(as_completed(futures),1):
            print(n,len(jobs),*f.result(),round(perf_counter()-start,1),flush=True)
    (output/"elapsed.json").write_text(json.dumps(dict(wall_s=perf_counter()-start,workers=args.workers)))


if __name__=="__main__":
    main()
