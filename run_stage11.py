"""Stage 11: matched randomized box experiment. CPU. Run alongside run_stage7.py.
No Stage 10 file needed. Primary endpoint: leave-pair-out balanced accuracy
of the fixed six-feature ridge classifier. No tuning or test-fold scaling.
"""

import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import argparse, csv, hashlib, json, time, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import run_stage7 as st
import numpy as np

ROOT = Path(__file__).resolve().parent
SCALE = ROOT / "results/my-full-run/scaler.npz"
MASTER = 11034861
N = 125
F = ["fail", "log_q10", "log_median", "log_iqr", "elite_shift", "edge_excess"]


def require(test, msg):
    if not test:
        raise RuntimeError(msg)


def design(k):
    g = np.random.default_rng([MASTER, k])
    mid = np.log([0.01, 0.5, 1.0, 0.01]) + g.uniform(-0.12, 0.12, 4)
    shift = g.choice([-1, 1], 4) * g.uniform(0.13, 0.34, 4)
    truth = np.stack([mid - shift, mid + shift])
    boxes = []
    for side in range(2):
        a, b = truth[side], truth[1 - side]
        for j, fraction in enumerate([0.15, 0.5, 0.85]):
            axes = g.choice(4, 1 + (k + j) % 2, replace=False)
            width = g.uniform(1.6, 2.6, 4)
            lower = np.maximum(st.GLO, np.maximum(a, b) - width + 0.04)
            upper = np.minimum(st.GHI - width, np.minimum(a, b) - 0.04)
            for i in axes:
                # Cut between the two truths; some orientations may hit global limits.
                cut = b[i] + fraction * (a[i] - b[i])
                if b[i] < a[i]:
                    lower[i] = upper[i] = cut
                else:
                    width[i] = min(width[i], cut - st.GLO[i])
                    lower[i] = upper[i] = max(st.GLO[i], cut - width[i])
            lo = g.uniform(lower, upper)
            hi = lo + width
            excluded = ((truth < lo) | (truth > hi)).sum(1)
            require(
                excluded[side] == 0 and excluded[1 - side] == len(axes), "bad pairing"
            )
            require(
                np.all(lo >= st.GLO - 1e-9) and np.all(hi <= st.GHI + 1e-9),
                "bad bounds",
            )
            boxes.append([lo, hi])
    return truth, np.array(boxes)


def references(job):
    k, out, scale = job
    path = out / f"refs-{k}.npz"
    if path.exists():
        return
    st.torch.set_num_threads(1)
    truth, boxes = design(k)
    refs = np.zeros((2, 2, 9))
    attempts = np.zeros((2, 2), int)
    for side, r in np.ndindex(2, 2):
        for t in range(100):
            obs = st.collect(
                truth[side, None], (MASTER, k, 2 * side + r, t), 90, np.zeros(9), scale
            )
            if np.isfinite(obs["summaries"][0]).all():
                refs[side, r] = obs["summaries"][0]
                attempts[side, r] = t + 1
                break
        else:
            raise RuntimeError(f"No valid observation pair {k} side {side} ref {r}")
    st.atomic_save(path, truth=truth, boxes=boxes, refs=refs, attempts=attempts)


def batch(job):
    k, j, r, out, scale = job
    path = out / f"batch-{k}-{j}-{r}.npz"
    if path.exists():
        return
    st.torch.set_num_threads(1)
    with np.load(out / f"refs-{k}.npz") as f:
        lo, hi = f["boxes"][j]
        refs = f["refs"][:, r]
    key = (MASTER + 1, k, j, r)
    z = st.rng(key, 0).uniform(lo, hi, (N, 4))
    # Same simulator streams in both arms. Reuse summaries if the discrepancy
    # formula agrees with the local collector, otherwise replay its exact calls.
    obs = st.collect(z, key, 10, refs[0], scale)
    x = obs["summaries"]
    d0 = obs["d"]
    require(np.array_equal(z, obs["z"]) and d0.shape == (N,), str(path))
    valid = np.isfinite(x).all(1)
    d = np.full((2, N), np.inf)
    d[:, valid] = np.linalg.norm((x[None, valid, :] - refs[:, None, :]) / scale, axis=2)
    replay = not (
        np.array_equal(valid, np.isfinite(d0))
        and np.allclose(d[0, valid], d0[valid], rtol=1e-9, atol=1e-10)
    )
    if replay:
        other = st.collect(z, key, 10, refs[1], scale)
        require(
            np.array_equal(x, other["summaries"], equal_nan=True),
            "unmatched simulator streams",
        )
        d[1] = other["d"]
    d[0] = d0
    require(
        np.array_equal(np.isfinite(d[0]), np.isfinite(d[1]))
        and np.isfinite(d[0]).sum() >= 10,
        f"Insufficient or unmatched successes {path}",
    )
    st.atomic_save(path, z=z, d=d, summaries=x, replay=int(replay))


def features(z, d, lo, hi):
    x = (z - lo) / (hi - lo)
    ok = np.isfinite(d)
    q = np.quantile(np.log1p(d[ok]), [0.1, 0.25, 0.5, 0.75])
    elite = x[ok][np.argsort(d[ok])[:10]]

    def boundary(v):
        return np.r_[(v <= 0.1).mean(0), (v >= 0.9).mean(0)]

    return [
        1 - ok.mean(),
        q[0],
        q[2],
        q[3] - q[1],
        np.linalg.norm(elite.mean(0) - x.mean(0)),
        max(boundary(elite) - boundary(x)),
    ]


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(out, K):
    rows = []
    replays = attempts = 0
    for k in range(K):
        with np.load(out / f"refs-{k}.npz") as a:
            boxes = a["boxes"]
            truth = a["truth"]
            attempts += int(a["attempts"].sum())
        for j, r in np.ndindex(6, 2):
            lo, hi = boxes[j]
            with np.load(out / f"batch-{k}-{j}-{r}.npz") as a:
                z = a["z"]
                ds = a["d"]
                replays += int(a["replay"])
            require(np.all((z >= lo) & (z <= hi)), "out of range")
            for s in range(2):
                dist = np.maximum(0, np.maximum(lo - truth[s], truth[s] - hi))
                rows.append(
                    dict(
                        pair=k,
                        box=j,
                        ref=r,
                        side=s,
                        outside=int(dist.max() > 0),
                        distance=np.linalg.norm(dist),
                        excluded=int((dist > 0).sum()),
                        **dict(zip(F, features(z, ds[s], lo, hi))),
                    )
                )
    x = np.array([[v[f] for f in F] for v in rows])
    y = np.array([v["outside"] for v in rows])
    groups = np.array([v["pair"] for v in rows])
    require(np.isfinite(x).all() and np.all(y[::2] + y[1::2] == 1), "invalid pairs")
    require(np.array_equal(x[::2, 0], x[1::2, 0]), "failure control mismatch")
    save(out / "features.csv", rows)
    print(
        f"{len(y)} histories, {K*12*N} unique candidate attempts, {replays*N} replay attempts, {attempts} reference attempts"
    )
    if K == 1:
        print("Smoke passed. Run without --smoke to finish.")
        return
    summary = []
    folds = []
    for name, cols in [
        ("failure_only", [0]),
        ("discrepancy_only", [1, 2, 3]),
        ("all", list(range(6))),
    ]:
        scores = np.zeros(len(y))
        for k in range(K):
            test = groups == k
            a = x[~test][:, cols]
            b = x[test][:, cols]
            mu = a.mean(0)
            sd = a.std(0)
            sd[sd < 1e-9] = 1
            a = (a - mu) / sd
            w = np.linalg.solve(
                a.T @ a + len(a) * np.eye(len(cols)), a.T @ (y[~test] - 0.5)
            )
            scores[test] = 0.5 + (b - mu) / sd @ w
        pred = (scores > 0.5).astype(int)
        for v, t, p in zip(rows, scores, pred):
            v[name + "_score"] = t
            v[name + "_pred"] = p

        def metrics(mask):
            inside = (pred[mask & (y == 0)] == 0).mean()
            outside = (pred[mask & (y == 1)] == 1).mean()
            gap = (scores[mask][::2] - scores[mask][1::2]) * (2 * y[mask][::2] - 1)
            return dict(
                balanced_accuracy=(inside + outside) / 2,
                inside_recall=inside,
                outside_recall=outside,
                matched_ranking=np.mean((gap > 0) + 0.5 * (gap == 0)),
                correct=int((pred[mask] == y[mask]).sum()),
                n=int(mask.sum()),
            )

        m = metrics(groups >= 0)
        summary.append(dict(model=name, **m))
        for k in range(K):
            folds.append(dict(model=name, pair=k, **metrics(groups == k)))
        print(
            name,
            "balanced accuracy %.2f%% | matched ranking %.2f%%"
            % (100 * m["balanced_accuracy"], 100 * m["matched_ranking"]),
        )
    require(summary[0]["balanced_accuracy"] == 0.5, "negative control failed")
    save(out / "summary.csv", summary)
    save(out / "by_pair.csv", folds)
    save(out / "predictions.csv", rows)
    print("Output:", out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.workers < 1:
        p.error("workers must be positive")
    K = 1 if a.smoke else 10
    out = ROOT / "results/stage11-matched"
    out.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), SCALE] + [
        ROOT / f
        for f in [
            "run_stage7.py",
            "run_joint_recovery.py",
            "lotka_volterra.py",
            "lv_dataset.py",
            "joint_sampling.py",
        ]
    ]
    manifest = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.exists()
    }
    config = out / "config.json"
    if config.exists():
        require(
            json.loads(config.read_text()) == manifest,
            "Code or scale changed. Rename stage11-matched before rerunning.",
        )
    else:
        st.write_json(config, manifest)
    with np.load(SCALE) as f:
        scale = f["scale"]
    require(np.all(np.isfinite(scale) & (scale > 0)), "bad scale")
    for k in range(K):
        design(k)
    start = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=a.workers, mp_context=mp.get_context("spawn")
    ) as pool:
        for fn, jobs in [
            (references, [(k, out, scale) for k in range(K)]),
            (batch, [(k, j, r, out, scale) for k, j, r in np.ndindex(K, 6, 2)]),
        ]:
            futures = [pool.submit(fn, job) for job in jobs]
            for i, f in enumerate(as_completed(futures), 1):
                f.result()
                if i % 5 == 0 or i == len(jobs):
                    print(fn.__name__, i, "/", len(jobs), flush=True)
    analyze(out, K)
    print("Elapsed %.2f min" % ((time.perf_counter() - start) / 60))


if __name__ == "__main__":
    main()
