"""Exploratory Stage 12. Copy beside unmodified Stage 11. Run with --workers 6.
Primary comparison: held-out geometry-enhanced choice vs both fixed policies.
Each arm gets 32 proposals and 3 x 5 validation simulations. Shared 16 proposals.
"""

import run_stage11 as s
import numpy as np
import argparse, hashlib, json, time, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

st = s.st
src = s.ROOT / "results/stage11-matched"
out = s.ROOT / "results/stage12-expansion"
G = ["slope", "min_curvature", "edge_gain", "outward_descent", "shell_gain", "residual"]
MASTER = 12034861


def shell(g, lo, hi, n):
    a = np.maximum(st.GLO, lo - 0.25 * (hi - lo))
    b = np.minimum(st.GHI, hi + 0.25 * (hi - lo))
    parts = []
    for _ in range(100):
        z = g.uniform(a, b, (2 * n, 4))
        parts.extend(z[((z < lo) | (z > hi)).any(1)])
        if len(parts) >= n:
            return np.array(parts[:n])
    raise ValueError("Empty exterior")


def geometry(z, d, lo, hi):
    # Fixed quadratic ridge on normalized coordinates. Extrapolations are diagnostics only.
    ok = np.isfinite(d)

    def norm(v):
        return 2 * (v - lo) / (hi - lo) - 1

    i, j = np.triu_indices(4)

    def basis(x):
        return np.column_stack([np.ones(len(x)), x, x[:, i] * x[:, j]])

    X = basis(norm(z[ok]))
    y = np.log1p(d[ok])
    w = np.linalg.solve(X.T @ X + np.diag([0] + [1] * 14), X.T @ y)
    H = np.zeros((4, 4))
    H[i, j] = w[5:]
    H = H + H.T
    g = np.random.default_rng(1234)
    x = g.uniform(-1, 1, (1024, 4))
    face = np.repeat(x[:128], 8, axis=0)
    axes = np.arange(len(face)) % 4
    sign = np.where(np.arange(len(face)) % 8 < 4, 1, -1)
    face[np.arange(len(face)), axes] = sign
    p = basis(face) @ w
    best = np.argmin(p)
    gradient = w[1:5] + H @ face[best]
    exterior = basis(norm(shell(g, lo, hi, 1024))) @ w
    inside = basis(x) @ w
    return [
        np.linalg.norm(w[1:5]),
        np.linalg.eigvalsh(H)[0],
        inside.min() - p.min(),
        -gradient[axes[best]] * sign[best],
        np.quantile(inside, 0.05) - np.quantile(exterior, 0.05),
        np.sqrt(np.mean((X @ w - y) ** 2)),
    ]


def work(job):
    k, j, r, scale = job
    st.torch.set_num_threads(1)
    path = out / f"pair-{k}-{j}-{r}.json"
    if path.exists():
        return json.loads(path.read_text())
    with np.load(src / f"refs-{k}.npz") as f:
        lo, hi = f["boxes"][j]
        refs = f["refs"]
        truth = f["truth"]
    with np.load(src / f"batch-{k}-{j}-{r}.npz") as f:
        z = f["z"]
        ds = f["d"]
    s.require(
        z.shape == (125, 4) and ds.shape == (2, 125) and np.all((z >= lo) & (z <= hi)),
        "Stage 11 input mismatch",
    )
    g = np.random.default_rng([MASTER, k, j, r])
    proposals = np.vstack([g.uniform(lo, hi, (32, 4)), shell(g, lo, hi, 16)])
    s.require(np.all((proposals >= st.GLO) & (proposals <= st.GHI)), "unsafe domain")
    rows = []
    for side in (0, 1):
        d = ds[side]
        key = (MASTER, k, j, 2 * r + side)
        row = dict(
            pair=k,
            box=j,
            ref=r,
            side=side,
            outside=int(np.any((truth[side] < lo) | (truth[side] > hi))),
        )
        row.update(zip(s.F + G, s.features(z, d, lo, hi) + geometry(z, d, lo, hi)))
        data = st.collect(proposals, key, 10, refs[side, r], scale)
        for arm, ids in [("stay", np.arange(32)), ("expand", np.r_[0:16, 32:48])]:
            dd = data["d"][ids]
            pool = np.vstack([z, proposals[ids]])
            scores = np.r_[d, dd]
            elite = st.best_distinct(pool, scores, count=3)
            s.require(len(elite) == 3, "Insufficient successful candidates")
            # Common fresh validation streams, reference swapped only AFTER selection.
            ev = st.collect(
                np.repeat(elite, 5, axis=0), key, 11, refs[side, 1 - r], scale
            )["d"]
            valid = np.isfinite(ev)
            loss = np.ones(15)
            s.require(np.all(ev[valid] >= 0), "negative discrepancy")
            loss[valid] = ev[valid] / (1 + ev[valid])
            row[arm] = float(loss.mean())
            row[arm + "_failure"] = float(1 - valid.mean())
            row[arm + "_search_failure"] = float(1 - np.isfinite(dd).mean())
            row[arm + "_outside_elites"] = float(
                np.mean(((elite < lo) | (elite > hi)).any(1))
            )
            row[arm + "_best"] = float(np.min(scores[np.isfinite(scores)]))
        row["gain"] = row["stay"] - row["expand"]
        rows.append(row)
    s.require(sum(v["outside"] for v in rows) == 1, "Unmatched box")
    st.atomic_save(path.with_suffix(".npz"), proposals=proposals)
    st.write_json(path, rows)
    return rows


def analyze(rows):
    def col(k):
        return np.array([v[k] for v in rows])

    group = col("pair")
    y = col("outside")
    gain = col("gain")
    s.require(len(rows) == 240 and np.all(y[::2] + y[1::2] == 1), "Incomplete design")
    actions = {"stay": np.zeros(len(y), bool), "expand": np.ones(len(y), bool)}
    report = []
    details = []
    for model, fields in [
        ("train_mean", []),
        ("stage11", s.F),
        ("geometry_only", G),
        ("combined", s.F + G),
    ]:
        X = np.array([[v[f] for f in fields] for v in rows])
        target = np.column_stack([y, gain])
        pred = np.zeros_like(target)
        s.require(np.isfinite(X).all() and np.isfinite(target).all(), "invalid input")
        for k in range(10):
            tr = group != k
            a = X[tr]
            mu = a.mean(0)
            sd = a.std(0)
            sd[sd < 1e-9] = 1
            a = (a - mu) / sd
            t = target[tr]
            base = t.mean(0)
            pred[~tr] = base
            if fields:
                w = np.linalg.solve(
                    a.T @ a + len(a) * np.eye(len(fields)), a.T @ (t - base)
                )
                pred[~tr] += ((X[~tr] - mu) / sd) @ w
        score = pred[:, 0]
        det = score > 0.5
        actions[model] = pred[:, 1] > 0
        if model == "combined":
            actions["expand_if_detected"] = det
        for v, p in zip(rows, pred):
            v[model + "_score"], v[model + "_predicted_gain"] = p
        for k in [-1, *range(10)]:
            m = group >= 0 if k < 0 else group == k
            gap = (score[m][::2] - score[m][1::2]) * (2 * y[m][::2] - 1)
            report.append(
                dict(
                    model=model,
                    pair=k,
                    balanced_accuracy=np.mean(det[m] == y[m]),
                    matched_ranking=np.mean((gap > 0) + 0.5 * (gap == 0)),
                )
            )
    actions["hindsight_only"] = gain > 0
    for name, choose in actions.items():

        def chosen(suffix):
            return np.where(choose, col("expand" + suffix), col("stay" + suffix))

        loss = chosen("")
        for k in [-1, *range(10)]:
            m = group >= 0 if k < 0 else group == k
            details.append(
                dict(
                    policy=name,
                    pair=k,
                    loss=loss[m].mean(),
                    expand_rate=choose[m].mean(),
                    minus_stay=(loss - col("stay"))[m].mean(),
                    minus_expand=(loss - col("expand"))[m].mean(),
                    validation_failure=chosen("_failure")[m].mean(),
                    search_failure=chosen("_search_failure")[m].mean(),
                    outside_elites=chosen("_outside_elites")[m].mean(),
                )
            )
    s.save(out / "predictions.csv", rows)
    s.save(out / "detection_by_pair.csv", report)
    s.save(out / "policy_by_pair.csv", details)
    for name, table in [("detection", report), ("policy", details)]:
        pooled = [v for v in table if v["pair"] == -1]
        s.save(out / (name + ".csv"), pooled)
        for v in pooled:
            print(
                v.get("model", v.get("policy")),
                round(v.get("balanced_accuracy", v.get("loss")), 6),
            )
    print("Positive gain favors expansion")
    for flag in [0, 1]:
        g = gain[y == flag]
        print(
            "outside=",
            flag,
            "mean gain",
            round(g.mean(), 6),
            "wins",
            sum(g > 0),
            "ties",
            sum(g == 0),
            "of",
            len(g),
        )
    print(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.workers < 1:
        p.error("positive worker count required")
    out.mkdir(exist_ok=True, parents=True)

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    for name, h in json.loads((src / "config.json").read_text()).items():
        path = s.SCALE if name == "scaler.npz" else s.ROOT / name
        s.require(digest(path) == h, "Changed Stage 11 dependency: " + name)
    files = [src / f"refs-{k}.npz" for k in range(10)] + [
        src / f"batch-{k}-{j}-{r}.npz" for k, j, r in np.ndindex(10, 6, 2)
    ]
    manifest = {
        p.name: digest(p) for p in files + [Path(__file__), src / "config.json"]
    }
    cfg = out / "config.json"
    if cfg.exists():
        s.require(
            json.loads(cfg.read_text()) == manifest,
            "Changed inputs. Rename stage12-expansion before rerunning.",
        )
    else:
        st.write_json(cfg, manifest)
    with np.load(s.SCALE) as f:
        scale = f["scale"]
    jobs = [(k, j, r, scale) for k, j, r in np.ndindex(10, 6, 2)]
    if a.smoke:
        jobs = jobs[:2]
    start = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=min(a.workers, len(jobs)), mp_context=mp.get_context("spawn")
    ) as pool:
        futures = [pool.submit(work, job) for job in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            f.result()
            if i % 5 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}]", flush=True)
    rows = [v for f in futures for v in f.result()]
    if a.smoke:
        print("Smoke passed. Full run will reuse these jobs.")
    else:
        analyze(rows)
    print("Elapsed minutes", round((time.perf_counter() - start) / 60, 2))


if __name__ == "__main__":
    main()
