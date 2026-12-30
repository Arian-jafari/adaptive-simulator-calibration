"""Paired CPU calibration. Run analysis separately after completion."""
import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "MDNN_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from contextlib import contextmanager
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import queue
import signal
import time

import numpy as np
import run_stage7 as st
from run_stage9 import gp
from run_joint_recovery import transform

ROOT = Path("results/stage14-paper-comparison")
SCALE = Path("results/my-full-run/scaler.npz")
METHODS = ("GP-Weighted1", "KAN-Weighted1")
ARMS = ("weighted", "mixed")
MASTER = 1402026
clock = time.perf_counter


def config(smoke):
    files = [Path(name + ".py") for name in (
        "run_stage14", "run_stage7", "run_stage9", "joint_sampling",
        "run_joint_recovery", "lotka_volterra", "lv_dataset")]
    return dict(master=MASTER, references=1 if smoke else 20,
                seeds=1 if smoke else 3, rounds=2 if smoke else 10,
                methods=list(METHODS), arms=list(ARMS), target=100, cap=125,
                evaluation=20, pool=st.POOL_SIZE, ess=st.TARGET_ESS,
                hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in files + [SCALE]})


@contextmanager
def atomic(path):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        yield stream
    os.replace(tmp, path)


def save(path, **values):
    with atomic(path) as stream:
        np.savez_compressed(stream, **values)


def validate(root, cfg, create=False):
    path = root / "config.json"
    if create and not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        if any(root.glob("*.npz")):
            raise ValueError("Missing checkpoint configuration")
        with atomic(path) as f:
            f.write(json.dumps(cfg, indent=2).encode())
    if json.loads(path.read_text()) != cfg:
        raise ValueError(f"Incompatible Stage 14 configuration in {root}")


def simulate_batch(points, key, role, target=None):
    rows = []
    count = 0
    for i, z in enumerate(points):
        row = st.ds.execute(z, st.rng(key, role, i), 200000)
        rows.append(row)
        count += int(row["success"])
        if count == target:
            break
    return dict(z=points[:len(rows)], **{
        k: np.asarray([row[k] for row in rows]) for k in rows[0]})


def draw(pool, weights, generator, focused, global_count):
    ids = generator.choice(len(pool), focused, replace=True, p=weights)
    broad = generator.uniform(st.GLO, st.GHI, (global_count, 4))
    return generator.permutation(np.vstack((pool[ids], broad)))


def proposal(method, z, d, key):
    pool = st.rng(key, 5).uniform(st.GLO, st.GHI, (st.POOL_SIZE, 4))
    start = clock()
    if method == METHODS[0]:
        scores, end, _ = gp(st.normalize(z), np.log1p(d), st.normalize(pool), False)
    else:
        seed = int(st.rng(key, 4).integers(2**31))
        model = st.fit_surrogate(z, d, method, seed)
        end = clock()
        scores = st.predict(model, pool)
    w, beta, ess = st.weights_for_ess(scores)
    draws = [draw(pool, w, st.rng(key, role), a, b)
             for role, a, b in [(6, 100, 25), (7, 20, 0), (8, 16, 4)]]
    return draws, dict(training_seconds=end-start, beta=beta, ess=ess)


def checkpoint(root, r, s, method, j):
    return root / f"r{r}-s{s}-{method}-{j}.npz"


def cached_batch(path, points, key, role, target):
    if not path.exists():
        start = clock()
        data = simulate_batch(points, key, role, target)
        save(path, **data, elapsed=clock()-start)
    with np.load(path) as f:
        return dict(f)


def worker(job):
    root, r, s, rounds = job
    ref = cached_batch(root/f"ref{r}.npz", np.tile(st.GT, (100, 1)),
                       (MASTER, r), 90, 1)
    if not ref["success"][-1]:
        raise RuntimeError("Reference generation exhausted")
    obs = transform(ref["summaries"][-1])
    with np.load(SCALE) as f:
        scale = f["scale"]
    first = (MASTER, r, s, 1)
    initial = cached_batch(root/f"initial{r}-{s}.npz",
                           st.rng(first, 0).uniform(st.ILO, st.IHI, (125, 4)),
                           first, 10, 100)
    for method in METHODS:
        history = []
        points = None
        for j in range(1, rounds+1):
            path = checkpoint(root, r, s, method, j)
            if path.exists():
                with np.load(path) as f:
                    history.append((f["valid_z"], f["d"]))
                    points = f["next_points"]
                continue
            start = clock()
            key = (MASTER, r, s, j)
            batch = initial if j == 1 else simulate_batch(points, key, 10, 100)
            ok = batch["success"]
            z = batch["z"][ok]
            d = np.linalg.norm((transform(batch["summaries"][ok])-obs)/scale, axis=1)
            history.append((z, d))
            all_z, all_d = map(np.concatenate, zip(*history))
            if len(all_d) < 12:
                raise RuntimeError(f"Too few successes for {path}")
            (points, weighted, mixed), info = proposal(method, all_z, all_d, key)
            data = {f"train_{k}": v for k, v in batch.items()}
            for role, (arm, samples) in enumerate(zip(ARMS, (weighted, mixed)), 20):
                evaluation = simulate_batch(samples, key, role)
                data.update({f"{arm}_{k}": v for k, v in evaluation.items()})
            elapsed = clock()-start + (float(initial["elapsed"]) if j == 1 else 0)
            save(path, **data, **info, valid_z=z, d=d, next_points=points,
                 runtime_seconds=elapsed)
            progress.put(path.name)


def init_worker(events):
    global progress
    progress = events
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    st.torch.set_num_threads(1)
    st.torch.set_num_interop_threads(1)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = ROOT.with_name(ROOT.name+"-smoke") if args.smoke else ROOT
    cfg = config(args.smoke)
    validate(root, cfg, True)
    jobs = [(root, r, s, cfg["rounds"]) for r in range(cfg["references"])
            for s in range(cfg["seeds"])]
    paths = [checkpoint(root, r, s, m, j) for _, r, s, n in jobs
             for m in METHODS for j in range(1, n+1)]
    completed = {p.name for p in paths if p.exists()}
    remaining = len(paths)-len(completed)
    start = clock()

    def status(label):
        elapsed = clock()-start
        left = len(paths)-len(completed)
        new = remaining-left
        eta = f"{elapsed*left/new:.0f}s" if new else "pending"
        print(f"{label} {len(completed)}/{len(paths)} elapsed {elapsed:.0f}s ETA {eta}",
              flush=True)

    status(str(root))
    if not remaining:
        return
    timing = root/"timing.json"
    previous = json.loads(timing.read_text())["total_seconds"] if timing.exists() else 0

    def record_time():
        elapsed = clock()-start
        with atomic(timing) as f:
            f.write(json.dumps(dict(last_session_seconds=elapsed,
                                    total_seconds=previous+elapsed,
                                    resumed_from=len(paths)-remaining)).encode())

    ctx = mp.get_context("spawn")
    events = ctx.Queue()
    try:
        with ctx.Pool(args.workers, init_worker, (events,)) as pool:
            # Only seed zero creates each reference. Release siblings once ready.
            pending = {pool.apply_async(worker, (job,)): job for job in jobs if job[2] == 0}
            heartbeat = clock()+30
            while pending or len(completed) < len(paths):
                for result, job in list(pending.items()):
                    if result.ready():
                        result.get()
                        del pending[result]
                        if job[2] == 0:
                            for other in jobs:
                                if other[1] == job[1] and other[2]:
                                    pending[pool.apply_async(worker, (other,))] = other
                try:
                    name = events.get(timeout=0.5)
                    completed.add(name)
                    status(name)
                except queue.Empty:
                    pass
                if clock() >= heartbeat:
                    status("heartbeat")
                    record_time()
                    heartbeat = clock()+30
    finally:
        record_time()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Rerun the same command to resume.", flush=True)
        raise SystemExit(130)
