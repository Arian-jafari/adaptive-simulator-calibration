"""Extend completed Stage 8 in a separate directory. No GP posterior inference."""

import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import argparse, hashlib, json, multiprocessing, shutil, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

NEW = ("GP-Weighted1", "GP-LCB")
OLD = ("KAN-Weighted1", "MLP-Weighted1", "KAN-Gaussian", "EDGE-Corrected", "Global")


def gp(x, y, pool, uncertainty):
    # ARD Matern 5/2, unit signal variance on standardized targets.
    mean, scale = y.mean(), max(y.std(), 1e-8)
    y = (y - mean) / scale
    n = len(y)

    def kernel(a, b, length):
        r = np.sqrt(5) * cdist(a / length, b / length)
        return (1 + r + r * r / 3) * np.exp(-r)

    def factor(h):
        length = np.exp(h[:-1])
        k = kernel(x, x, length)
        k.flat[:: n + 1] += np.exp(h[-1]) + 1e-8
        L = cho_factor(k, lower=True)
        return L, cho_solve(L, y)

    def objective(h):
        L, alpha = factor(h)
        val = np.log(np.diag(L[0])).sum() + 0.5 * y @ alpha
        A = 0.5 * (cho_solve(L, np.eye(n)) - np.outer(alpha, alpha))
        u = x / np.exp(h[:-1])
        r = np.sqrt(5) * cdist(u, u)
        B = A * (5 / 3) * (1 + r) * np.exp(-r)
        grad = [np.sum(B * (v[:, None] - v) ** 2) for v in u.T]
        return val, np.array(grad + [np.trace(A) * np.exp(h[-1])])

    opt = minimize(
        objective,
        np.log([0.7] * 4 + [0.1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-4, 3)] * 4 + [(-12, 1)],
        options={"maxiter": 60},
    )
    if not np.isfinite(opt.fun) or (not opt.success and opt.status != 1):
        raise RuntimeError(str(opt.message))
    L, alpha = factor(opt.x)
    start = time.perf_counter()
    scores = []
    for i in range(0, len(pool), 1024):
        k = kernel(x, pool[i : i + 1024], np.exp(opt.x[:-1]))
        a = alpha @ k
        if uncertainty:
            v = solve_triangular(L[0], k, lower=True)
            a -= 2 * np.sqrt(np.maximum(0, 1 - (v * v).sum(axis=0)))
        scores.append(mean + scale * a)
    return np.concatenate(scores), start, opt


def proposal(z, d, method, key):
    import run_stage7 as st

    ok = np.isfinite(d) & (d >= 0) & np.isfinite(z).all(axis=1)
    if ok.sum() < 12 or method not in NEW:
        raise ValueError(method)
    pool = st.rng(key, 5).uniform(st.GLO, st.GHI, (st.POOL_SIZE, 4))
    start = time.perf_counter()
    scores, end, opt = gp(
        st.normalize(z[ok]), np.log1p(d[ok]), st.normalize(pool), method == NEW[1]
    )
    info = dict(
        training_seconds=end - start,
        gp_hyperparameters=np.exp(opt.x),
        gp_converged=bool(opt.success),
        beta=np.nan,
        candidate_ess=np.nan,
    )
    if method == NEW[0]:
        w, beta, ess = st.weights_for_ess(scores)
        ids = st.rng(key, 6).choice(len(pool), st.N_FOCUSED, replace=True, p=w)
        info.update(beta=beta, candidate_ess=ess)
    else:
        # Static batch acquisition, no within-batch refits or fantasies.
        ids = np.argsort(scores)[: st.N_FOCUSED]
    exploration = st.rng(key, 7).uniform(st.GLO, st.GHI, (st.N_GLOBAL, 4))
    return np.vstack((pool[ids], exploration)), info


def worker(job):
    import run_stage8 as s

    s.METHODS = NEW
    s.proposal = proposal
    return s.worker(job)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import run_stage8 as s

    st = s.st
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run first full paired group only, reusable",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    s.validate()
    src = s.ROOT / "results/stage8-generalization"
    out = s.ROOT / "results/stage9-gp"
    out.mkdir(parents=True, exist_ok=True)
    config = src / "config.json"
    cfg = json.loads(config.read_text())
    if (
        cfg["rates"] != s.RATES
        or cfg["boxes"] != json.loads(json.dumps(s.BOXES))
        or [cfg[k] for k in ("rounds", "references_per_case", "seeds")] != [5, 3, 2]
    ):
        raise RuntimeError("Unexpected Stage 8 design")
    for name, h in cfg["hashes"].items():
        path = s.SCALE if name == s.SCALE.name else s.ROOT / name
        if digest(path) != h:
            raise RuntimeError("Stage 8 file changed: " + str(path))
    scale = st.ds.load(s.SCALE)["scale"]
    jobs = []
    hashes = {"config": digest(config), "script": digest(Path(__file__))}
    for c in range(3):
        base = Path(f"case-{c+1}")
        for box in s.BOXES:
            for r in range(3):
                refpath = base / f"reference-{r}.npz"
                ref = st.ds.load(src / refpath)["summaries"][0]
                hashes[str(refpath)] = digest(src / refpath)
                for seed in range(2):
                    rel = base / box / f"ref{r}-seed{seed}"
                    initial = rel / "shared-initial.npz"
                    hashes[str(initial)] = digest(src / initial)
                    for m in OLD:
                        if not (src / rel / m / "final.json").exists():
                            raise FileNotFoundError(src / rel / m)
                    jobs.append(
                        (
                            c,
                            box,
                            (
                                out / base / box,
                                r,
                                seed,
                                ref,
                                scale,
                                5,
                                cfg["master"] + c,
                            ),
                        )
                    )
    manifest = out / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != hashes:
        raise RuntimeError("Inputs changed. Move stage9-gp aside before restarting.")
    st.write_json(manifest, hashes)
    if args.smoke:
        jobs = jobs[:1]
    for c, box, (folder, r, seed, *_) in jobs:
        dest = folder / f"ref{r}-seed{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        p = dest / "shared-initial.npz"
        if not p.exists():
            shutil.copyfile(src / p.relative_to(out), p)
        if digest(p) != hashes[str(p.relative_to(out))]:
            raise RuntimeError(str(p))
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(jobs)),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        fs = [pool.submit(worker, j) for j in jobs]
        for i, f in enumerate(as_completed(fs), 1):
            print(f"[{i}/{len(fs)}]", f.result(), flush=True)
    rows = []
    for c, box, (folder, r, seed, *_) in jobs:
        for m in OLD + NEW:
            path = (
                (src if m in OLD else out)
                / folder.relative_to(out)
                / f"ref{r}-seed{seed}"
                / m
                / "final.json"
            )
            v = json.loads(path.read_text())
            if (
                v["reference"],
                v["seed"],
                v["method"],
                v["attempts"],
                v["predictive_attempts"],
            ) != (r, seed, m, 625, 50):
                raise RuntimeError(str(path))
            rows.append(
                dict(
                    case=c + 1,
                    box=box,
                    reference=r,
                    seed=seed,
                    method=m,
                    **{k: v[k] for k in s.METRICS},
                )
            )
    prefix = "smoke-" if args.smoke else ""

    def save(name, data):
        st.write_csv(out / (prefix + name + ".csv"), data)

    save("runs", rows)

    def aggregate(keys):
        groups = {}
        for row in rows:
            groups.setdefault(tuple(row[k] for k in keys), []).append(row)
        return [
            dict(
                **dict(zip(keys, key)),
                **{k: float(np.mean([v[k] for v in group])) for k in s.METRICS},
            )
            for key, group in groups.items()
        ]

    summary = aggregate(["method"])
    save("summary", summary)
    save("by_case_and_box", aggregate(["case", "box", "method"]))
    refs = aggregate(["case", "reference", "method"])
    paired = []
    for v in refs:
        if v["method"] not in NEW:
            continue
        a = next(
            u
            for u in refs
            if u["case"] == v["case"]
            and u["reference"] == v["reference"]
            and u["method"] == "KAN-Weighted1"
        )
        paired.append(
            dict(
                case=v["case"],
                reference=v["reference"],
                comparison="KAN-Weighted1 minus " + v["method"],
                **{k: a[k] - v[k] for k in s.METRICS},
            )
        )
    save("paired_by_reference", paired)
    print("SMOKE ONLY" if args.smoke else "FULL COMPARISON")
    for v in summary:
        print(
            f"{v['method']:20} predictive={v['predictive']:.4f} predFail={v['predictive_failure']:.2%} error={v['parameter_error']:.4f}"
        )
    print(out)


if __name__ == "__main__":
    main()
