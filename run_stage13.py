"""Stage 13: locked, exploratory one-step feedback rule applied sequentially.
Requires run_stage7.py, run_stage9.py, their local imports and Stage 7 scaler.
Start with --smoke or use --workers 6. Smoke is a separate seed and output.
"""

import os

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
import argparse, csv, hashlib, json, multiprocessing as mp, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.stats import t
import run_stage7 as st
import run_stage9 as gp

ROOT = Path(__file__).resolve().parent
SCALE = ROOT / "results/my-full-run/scaler.npz"
METHODS = ("GP-Weighted1", "GP-LCB", "Scheduled", "Feedback", "Local-GP", "Global")
BOXES = ("inside", "outside")
CASES = 24


def check(test, msg):
    if not test:
        raise RuntimeError(str(msg))


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def bounded(d):
    good = np.isfinite(d)
    check((d[good] >= 0).all(), "negative loss")
    v = np.ones(len(d))
    v[good] = d[good] / (1 + d[good])
    return float(v.mean())


def monitor(z, d):
    # Top ten distinct settings, scoring each by its mean bounded loss, failures included.
    _, ix = np.unique(z, axis=0, return_inverse=True)
    ix = ix.reshape(-1)
    a = np.ones(len(d))
    ok = np.isfinite(d)
    a[ok] = d[ok] / (1 + d[ok])
    return float(np.sort(np.bincount(ix, weights=a) / np.bincount(ix))[:10].mean())


def decide(method, j, gain):
    if method == "Scheduled":
        return "W" if j % 2 == 0 else "L"
    if method == "Feedback":
        return "W" if j == 2 or gain >= 0.05 else "L"
    return {"GP-Weighted1": "W", "GP-LCB": "L", "Local-GP": "I", "Global": "U"}[method]


def propose(act, z, d, key, lo, hi):
    if act in ("W", "L"):
        picks, info = gp.proposal(z, d, gp.NEW[int(act == "L")], key)
        return picks, int(not info["gp_converged"])
    if act == "U":
        return st.rng(key, 6).uniform(st.GLO, st.GHI, (125, 4)), 0
    pool = st.rng(key, 5).uniform(lo, hi, (st.POOL_SIZE, 4))
    ok = np.isfinite(d)
    score, _, opt = gp.gp(
        st.normalize(z[ok]), np.log1p(d[ok]), st.normalize(pool), False
    )
    w, _, _ = st.weights_for_ess(score)
    ids = st.rng(key, 6).choice(len(pool), 100, replace=True, p=w)
    return np.vstack([pool[ids], st.rng(key, 7).uniform(lo, hi, (25, 4))]), int(
        not opt.success
    )


def setup(master, c, scale, folder):
    path = folder / "design.npz"
    if path.exists():
        return
    g = np.random.default_rng([master, c, 776])
    truth = np.log([0.01, 0.5, 1.0, 0.01]) + g.uniform(-0.32, 0.32, 4)
    width = g.uniform(1.65, 2.3, 4)
    lo = np.maximum(st.GLO, truth - width * g.uniform(0.3, 0.7, 4))
    hi = lo + width
    low = lo.copy()
    axes = g.choice(4, 1 + c % 2, replace=False)
    for i in axes:
        margin = g.uniform(0.15, 0.45) * width[i]
        options = [
            v
            for v in (truth[i] + margin, truth[i] - width[i] - margin)
            if v >= st.GLO[i] and v + width[i] <= st.GHI[i]
        ]
        check(options, "no shift possible")
        low[i] = g.choice(options)
    boxes = np.array([[lo, hi], [low, low + width]])
    for i, (a, b) in enumerate(boxes):
        check(
            np.all(a >= st.GLO)
            and np.all(b <= st.GHI)
            and int(((truth < a) | (truth > b)).sum()) == i * len(axes),
            "bad design",
        )
    refs = []
    attempts = []
    for r in range(2):
        for attempt in range(100):
            obs = st.collect(
                truth[None], (master + 1, c, r, attempt), 90, np.zeros(9), scale
            )
            if np.isfinite(obs["summaries"][0]).all():
                refs.append(obs["summaries"][0])
                attempts.append(attempt + 1)
                break
        else:
            raise RuntimeError("reference generation failed")
    st.atomic_save(
        path, boxes=boxes, truth=truth, refs=np.array(refs), attempts=attempts
    )


def worker(job):
    master, c, scale, out = job
    st.torch.set_num_threads(1)
    folder = out / f"case-{c:02d}"
    folder.mkdir(exist_ok=True)
    setup(master, c, scale, folder)
    with np.load(folder / "design.npz") as data:
        boxes = data["boxes"]
        ref, test = data["refs"]
    rows = []
    for b, (lo, hi) in enumerate(boxes):
        root = folder / BOXES[b]
        root.mkdir(exist_ok=True)
        first = root / "initial.npz"
        if not first.exists():
            key = (master, c, b, 1)
            z = st.rng(key, 0).uniform(lo, hi, (125, 4))
            obs = st.collect(z, key, 10, ref, scale)
            st.atomic_save(first, z=z, d=obs["d"])
        with np.load(first) as data:
            z0 = data["z"]
            d0 = data["d"]
        check(np.isfinite(d0).sum() >= 12, "too few successful initial simulations")
        for method in METHODS:
            z, d = z0, d0
            history = ""
            gain = 0.0
            prev = monitor(z, d)
            trace = []
            warnings = 0
            for j in range(2, 6):
                act = decide(method, j, gain)
                history += act
                # Identical action prefixes have exactly the same state and simulation keys.
                cache = root / (history + ".npz")
                key = (master, c, b, j)
                if not cache.exists():
                    picks, warn = propose(act, z, d, key, lo, hi)
                    check(
                        picks.shape == (125, 4)
                        and np.all(picks >= st.GLO)
                        and np.all(picks <= st.GHI),
                        "invalid proposals",
                    )
                    if act == "I":
                        check(
                            np.all(picks >= lo) and np.all(picks <= hi), "local escape"
                        )
                    obs = st.collect(picks, key, 10, ref, scale)
                    st.atomic_save(cache, z=picks, d=obs["d"], warn=warn)
                with np.load(cache) as f:
                    z = np.vstack((z, f["z"]))
                    d = np.r_[d, f["d"]]
                    warnings += int(f["warn"])
                current = monitor(z, d)
                trace.append(
                    dict(
                        case=c,
                        box=BOXES[b],
                        method=method,
                        round=j,
                        action=act,
                        prior_gain=gain if j > 2 else "",
                        top10_loss=current,
                    )
                )
                gain = (prev - current) / max(prev, 1e-12)
                prev = current
            check(len(d) == 625, "budget")
            path = root / (history + "-validation.npz")
            if not path.exists():
                elite = st.best_distinct(z, d, count=5)
                check(len(elite) == 5, "insufficient elites")
                ev = st.collect(
                    np.repeat(elite, 10, axis=0), (master, c, b, 6), 11, test, scale
                )
                st.atomic_save(path, z=ev["z"], d=ev["d"])
            with np.load(path) as f:
                val = f["d"]
            check(val.shape == (50,), "validation budget")
            rows.append(
                (
                    dict(
                        case=c,
                        box=BOXES[b],
                        method=method,
                        actions=history,
                        loss=bounded(val),
                        search_failure=float((~np.isfinite(d)).mean()),
                        validation_failure=float((~np.isfinite(val)).mean()),
                        raw_valid_mean=(
                            float(val[np.isfinite(val)].mean())
                            if np.isfinite(val).any()
                            else ""
                        ),
                        gp_iteration_limits=warnings,
                    ),
                    trace,
                )
            )
    return rows


def analyze(out, results, n):
    rows = [v for v, _ in results]
    save(out / "runs.csv", rows)
    save(out / "decisions.csv", [r for _, tr in results for r in tr])
    summary = []
    pairs = []
    passed = True
    for box in ["pooled", *BOXES]:
        losses = {}
        for m in METHODS:
            subset = [
                v for v in rows if v["method"] == m and box in ("pooled", v["box"])
            ]
            losses[m] = np.array(
                [
                    np.mean([v["loss"] for v in subset if v["case"] == c])
                    for c in range(n)
                ]
            )
            summary.append(
                dict(
                    box=box,
                    method=m,
                    loss=losses[m].mean(),
                    search_failure=np.mean([v["search_failure"] for v in subset]),
                    validation_failure=np.mean(
                        [v["validation_failure"] for v in subset]
                    ),
                    distinct_sequences=len(set(v["actions"] for v in subset)),
                    gp_limit_count=sum(v["gp_iteration_limits"] for v in subset),
                )
            )
            if box == "pooled":
                print(f"{m:16s} {losses[m].mean():.6f}")
        if n < 2:
            continue
        for m in METHODS:
            if m == "Feedback":
                continue
            diff = losses["Feedback"] - losses[m]
            rel = -diff.mean() / max(losses[m].mean(), 1e-12)
            half = t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
            upper = diff.mean() + half
            pairs.append(
                dict(
                    box=box,
                    comparator=m,
                    difference=diff.mean(),
                    ci_low=diff.mean() - half,
                    ci_high=upper,
                    relative_improvement=rel,
                    wins=int((diff < 0).sum()),
                    ties=int((diff == 0).sum()),
                    cases=n,
                )
            )
            if box == "pooled":
                passed = passed and upper < 0 and rel >= 0.01
                print(
                    f"vs {m}: {rel:+.2%} improvement, paired loss CI [{diff.mean()-half:+.5f}, {upper:+.5f}]"
                )
    save(out / "summary.csv", summary)
    if n > 1:
        save(out / "paired.csv", pairs)
        print("GO" if passed else "NO-GO for this rule under the preset criterion")
    else:
        print("Smoke only. No inference.")
    print(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    check(args.workers >= 1, "workers must be positive")
    check(
        (st.N, st.POOL_SIZE, st.N_FOCUSED, st.N_GLOBAL, st.TARGET_ESS)
        == (125, 20000, 100, 25, 200),
        "stage 7 constants changed",
    )
    n, master = (1, 1300011) if args.smoke else (CASES, 1300091)
    out = ROOT / "results" / ("stage13-smoke" if args.smoke else "stage13-sequential")
    out.mkdir(exist_ok=True, parents=True)
    files = [Path(__file__), SCALE] + [
        ROOT / f
        for f in [
            "run_stage7.py",
            "run_stage9.py",
            "lv_dataset.py",
            "lotka_volterra.py",
            "run_joint_recovery.py",
            "joint_sampling.py",
        ]
    ]
    check(SCALE.is_file(), f"Missing {SCALE}")
    cfg = dict(
        n=n,
        master=master,
        threshold=0.05,
        min_relative_gain=0.01,
        methods=list(METHODS),
        hashes={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files
            if f.exists()
        },
    )
    config = out / "config.json"
    if config.exists():
        check(
            json.loads(config.read_text()) == cfg,
            "Inputs changed. Rename output directory before restarting.",
        )
    else:
        st.write_json(config, cfg)
    with np.load(SCALE) as f:
        scale = f["scale"]
    start = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=min(n, args.workers), mp_context=mp.get_context("spawn")
    ) as pool:
        fs = [pool.submit(worker, (master, c, scale, out)) for c in range(n)]
        for i, f in enumerate(as_completed(fs), 1):
            print(
                f'[{i}/{n}] completed case {f.result()[0][0]["case"]}, {(time.perf_counter()-start)/60:.1f} min',
                flush=True,
            )
        analyze(out, [v for f in fs for v in f.result()], n)


if __name__ == "__main__":
    main()
