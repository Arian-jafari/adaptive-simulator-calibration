"""BayesSim-EDGE (as reimplemented), compared on the same references, seeds and budget.

Deviations from Kamaras et al.: 3x128 MDNN; fewer rounds; no proposal-prior
correction (q(z|x_ref) is used directly as the posterior).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import lv_dataset as ds
from joint_sampling import GLOBAL, INITIAL, N, rng
from run_joint_recovery import collect
from mdnn import MDNN, torch

DELTA, TAU, ETA = 0.1, 0.005, 0.2   # paper's EDGE settings; do not tune
MASTER = 39001                      # master seed of the full run


def posterior(z, x, ref, seed, count=20000):
    """Train the MDNN on all successful simulations, then sample q(z|ref)."""
    torch.manual_seed(seed)
    order = np.random.default_rng(seed).permutation(len(z))
    nval = max(5, int(.15*len(z)))
    zt = torch.tensor(z, dtype=torch.float32)
    xt = torch.tensor(x, dtype=torch.float32)
    val, train = order[:nval], torch.tensor(order[nval:])
    model = MDNN(log1p=True).fit_scaler(xt[train], zt[train])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, state, wait = np.inf, None, 0
    for _ in range(300):
        model.train()
        for batch in train[torch.randperm(len(train))].split(64):
            loss = -model(xt[batch]).log_prob(zt[batch]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
        model.eval()
        with torch.no_grad():
            score = -model(xt[val]).log_prob(zt[val]).mean().item()
        if score < best:
            best, wait = score, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= 30:
            break
    model.load_state_dict(state)
    with torch.no_grad():
        q = model(torch.tensor(ref[None], dtype=torch.float32))
        return q.sample(count, seed)[:, 0].numpy().astype(float)


def edge(draws, lo, hi):
    """Expand any bound whose outer 10% holds more than TAU posterior mass."""
    width = hi - lo
    clipped = np.clip(draws, lo, hi)
    left = (clipped <= lo + DELTA*width).mean(0) > TAU
    right = (clipped >= hi - DELTA*width).mean(0) > TAU
    low, high = GLOBAL.bounds
    return (np.where(left, np.maximum(lo - ETA*width, low), lo),
            np.where(right, np.minimum(hi + ETA*width, high), hi))


def worker(job):
    source, out, r, s, rounds, ref, scale = job
    folder = out/f"ref{r}-seed{s}"
    folder.mkdir(parents=True, exist_ok=True)
    first = ds.load(source/f"ref{r}-seed{s}"/"Fixed-1.npz")   # shared round 1
    z, d, x = first["z"], first["d"], first["summaries"]
    lo, hi = (np.array(np.broadcast_to(b, 4), float) for b in INITIAL.bounds)
    for j in range(2, rounds+1):
        key = (MASTER, r, s, j)
        path = folder/f"EDGE-{j}.npz"
        if path.exists():
            data = ds.load(path)
            lo, hi, picks = data["lo"], data["hi"], data["z"]
        else:
            ok = np.isfinite(d)
            draws = posterior(z[ok], x[ok], ref, int(rng(key, 4).integers(2**31)))
            lo, hi = edge(draws, lo, hi)
            picks = np.clip(draws[rng(key, 6).choice(len(draws), N, replace=False)], lo, hi)
            data = collect(picks, key, 10, ref, scale)
            best = np.argsort(np.r_[d, data["d"]])[:5]
            candidates = np.vstack((z, picks))[best]
            ev = collect(np.repeat(candidates, 5, axis=0), key, 11, ref, scale)
            np.savez_compressed(path, **data, lo=lo, hi=hi,
                                **{"eval_"+k: v for k, v in ev.items()})
        z = np.vstack((z, picks))
        d = np.r_[d, data["d"]]
        x = np.vstack((x, data["summaries"]))
    return f"done ref{r} seed{s}  bounds low={lo.round(2)} high={hi.round(2)}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--source", type=Path, default=Path("results/my-full-run"))
    p.add_argument("--output", type=Path, default=Path("results/stage3-edge"))
    a = p.parse_args()
    nr, ns, rounds = (1, 1, 3) if a.smoke else (5, 3, 5)
    scale = ds.load(a.source/"scaler.npz")["scale"]
    files = sorted(a.source.glob("observation-*.npz"), key=lambda f: int(f.stem.split("-")[1]))
    refs = [o["summaries"] for o in map(ds.load, files) if o["success"]]
    jobs = [(a.source, a.output, r, s, rounds, refs[r], scale)
            for r in range(nr) for s in range(ns)]
    with ProcessPoolExecutor(a.workers) as pool:
        for message in pool.map(worker, jobs):
            print(message, flush=True)


if __name__ == "__main__":
    main()
