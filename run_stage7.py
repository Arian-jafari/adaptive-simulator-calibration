"""Stage 7: six-method sequential Lotka-Volterra calibration.

Place this file in ~/Downloads/kan-recovery.
Default: smoke test, then full experiment. --smoke or --full runs just one.
Uses the existing collect(), domain definitions, frozen scaler and
run_edge_corrected.py. KAN/MLP are reconstructed from the audit (1825/1795
parameters); exact Stage 6 training hyperparameters are not verified.
Corrected EDGE is a defensive, proposal-corrected variant, not a verified
reproduction of the published BayesSim-EDGE. Calibration, not posterior inference.
"""
import os
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import csv
import json
import multiprocessing as mp
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import t
import lv_dataset as ds
from joint_sampling import GLOBAL, INITIAL, N, rng
from run_joint_recovery import collect
from run_edge_corrected import (
    fit_mdnn, posterior_draws, edge, sample_proposal, torch,
)
from torch import nn
from torch.nn import functional as F

MASTER = 7102026
GT = np.log([0.01, 0.5, 1.0, 0.01])
METHODS = ("Global", "MLP-Weighted1", "KAN-Top1", "KAN-Weighted1",
           "KAN-Gaussian", "EDGE-Corrected")
POOL_SIZE, TOP_K, TARGET_ESS = 20000, 200, 200
N_GLOBAL, N_FOCUSED = 25, 100
assert N == N_GLOBAL + N_FOCUSED == 125


def bounds(domain):
    return tuple(np.array(np.broadcast_to(b, 4), dtype=float)
                 for b in domain.bounds)


GLO, GHI = bounds(GLOBAL)
ILO, IHI = bounds(INITIAL)


class SplineLayer(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.base = nn.Parameter(torch.empty(n_out, n_in))
        nn.init.xavier_uniform_(self.base)
        self.coeffs = nn.Parameter(0.03 * torch.randn(n_out, n_in, 8))
        self.bias = nn.Parameter(torch.zeros(n_out))
        self.register_buffer("knots", torch.arange(-3, 9, dtype=torch.float32)
                             * 0.4 - 1.0)

    def basis(self, x):
        x = x.unsqueeze(-1)
        k = self.knots
        b = ((x >= k[:-1]) & (x < k[1:])).to(x.dtype)
        for degree in range(1, 4):
            left = (x - k[:-(degree + 1)]) / (k[degree:-1] - k[:-(degree + 1)])
            right = (k[degree + 1:] - x) / (k[degree + 1:] - k[1:-degree])
            b = left * b[..., :-1] + right * b[..., 1:]
        return b

    def forward(self, x):
        return (F.linear(F.silu(x), self.base, self.bias)
                + torch.einsum("bik,oik->bo", self.basis(x), self.coeffs))


class KAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(SplineLayer(4, 16), nn.Tanh(),
                                    SplineLayer(16, 8), nn.Tanh(),
                                    SplineLayer(8, 1))

    def forward(self, x):
        return self.layers(x).squeeze(-1)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(4, 39), nn.SiLU(),
                                    nn.Linear(39, 39), nn.SiLU(),
                                    nn.Linear(39, 1))

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def normalize(z):
    return 2 * (z - GLO) / (GHI - GLO) - 1


def fit_surrogate(z, d, method, seed):
    torch.manual_seed(seed)
    ok = np.isfinite(d) & (d >= 0) & np.isfinite(z).all(axis=1)
    x = torch.tensor(normalize(z[ok]), dtype=torch.float32)
    y = torch.tensor(np.log1p(d[ok]), dtype=torch.float32)
    if len(x) < 12:
        raise RuntimeError("Insufficient surrogate training data")
    ids = torch.randperm(len(x))
    nval = max(5, int(0.15 * len(x)))
    val, train = ids[:nval], ids[nval:]
    model = MLP() if method.startswith("MLP") else KAN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, state, wait = np.inf, None, 0
    for _ in range(150):
        model.train()
        for batch in train[torch.randperm(len(train))].split(64):
            loss = F.mse_loss(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            score = F.mse_loss(model(x[val]), y[val]).item()
        if np.isfinite(score) and score < best:
            best, wait = score, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= 20:
            break
    if state is None:
        raise RuntimeError("Surrogate training failed")
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def predict(model, candidates):
    x = torch.tensor(normalize(candidates), dtype=torch.float32)
    p = np.concatenate([model(b).cpu().numpy() for b in x.split(4096)]).astype(float)
    if not np.isfinite(p).all():
        raise RuntimeError("Nonfinite surrogate predictions")
    return p


def weights_for_ess(predictions):
    scores = predictions - predictions.min()

    def weights(beta):
        w = np.exp(-beta * scores)
        return w / w.sum()

    def ess(beta):
        return 1 / np.square(weights(beta)).sum()

    lo, hi = 0.0, 1.0
    while ess(hi) > TARGET_ESS and hi < 1e6:
        hi *= 2
    for _ in range(50):
        mid = (lo + hi) / 2
        if ess(mid) > TARGET_ESS:
            lo = mid
        else:
            hi = mid
    beta = (lo + hi) / 2
    w = weights(beta)
    return w, beta, 1 / np.square(w).sum()


def gaussian_samples(elite, generator):
    mean = elite.mean(axis=0)
    cov = np.cov(elite, rowvar=False) + 1e-5 * np.eye(4)
    accepted, total = [], 0
    for _ in range(1000):
        samples = generator.multivariate_normal(mean, cov, size=256)
        good = samples[np.all((samples >= GLO) & (samples <= GHI), axis=1)]
        accepted.append(good)
        total += len(good)
        if total >= N_FOCUSED:
            return np.vstack(accepted)[:N_FOCUSED]
    raise RuntimeError("Gaussian rejection limit reached")


def learned_proposal(z, d, method, key):
    seed = int(rng(key, 4).integers(2**31))
    generator = rng(key, 6)
    start = time.perf_counter()
    model = fit_surrogate(z, d, method, seed)
    training_seconds = time.perf_counter() - start
    candidates = rng(key, 5).uniform(GLO, GHI, size=(POOL_SIZE, 4))
    predictions = predict(model, candidates)
    elite = candidates[np.argsort(predictions)[:TOP_K]]
    info = {"beta": np.nan, "candidate_ess": np.nan,
            "training_seconds": training_seconds}
    if method.endswith("Weighted1"):
        w, beta, ess = weights_for_ess(predictions)
        ids = generator.choice(len(candidates), N_FOCUSED, replace=True, p=w)
        focused = candidates[ids]
        info.update(beta=beta, candidate_ess=ess)
    elif method == "KAN-Top1":
        focused = elite[generator.choice(len(elite), N_FOCUSED, replace=True)]
    elif method == "KAN-Gaussian":
        focused = gaussian_samples(elite, generator)
    else:
        raise ValueError(method)
    exploration = rng(key, 7).uniform(GLO, GHI, size=(N_GLOBAL, 4))
    return np.vstack((focused, exploration)), info


def best_distinct(z, d, count=5):
    selected, seen = [], set()
    for idx in np.argsort(d):
        if not np.isfinite(d[idx]):
            continue
        k = tuple(z[idx])
        if k in seen:
            continue
        seen.add(k)
        selected.append(z[idx])
        if len(selected) == count:
            break
    return np.asarray(selected).reshape(-1, 4)


def finite_mean(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


def search_metrics(z, d):
    ok = np.isfinite(d)
    vd, vz = d[ok], z[ok]
    if not len(vd):
        return dict(best=np.nan, top10=np.nan, parameter_error=np.nan,
                    mean_parameter_error=np.nan, search_failure=1.0)
    return dict(best=float(vd.min()),
                top10=float(np.sort(vd)[:10].mean()),
                parameter_error=float(np.linalg.norm(vz[vd.argmin()] - GT)),
                mean_parameter_error=float(np.linalg.norm(vz - GT, axis=1).mean()),
                search_failure=float(1 - ok.mean()))


def atomic_save(path, **data):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **data)
    temp.replace(path)


def write_json(path, data):
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def generate_references(output, nr, scale, master):
    refs = []
    for r in range(nr):
        path = output / f"reference-{r}.npz"
        if path.exists():
            refs.append(ds.load(path)["summaries"][0])
            continue
        for attempt in range(100):
            obs = collect(GT[None, :], (master, r, attempt, 0),
                          90, np.zeros(9), scale)
            atomic_save(output / f"reference-{r}-attempt-{attempt}.npz", **obs)
            if np.isfinite(obs["summaries"]).all():
                atomic_save(path, **obs)
                refs.append(obs["summaries"][0])
                break
        else:
            raise RuntimeError("Reference generation failed")
    return refs


def run_job(job):
    output, r, s, ref, scale, rounds, master = job
    torch.set_num_threads(1)
    folder = output / f"ref{r}-seed{s}"
    folder.mkdir(exist_ok=True)
    first_path = folder / "shared-initial.npz"
    if first_path.exists():
        first = ds.load(first_path)
    else:
        key = (master, r, s, 1)
        initial_z = rng(key, 0).uniform(ILO, IHI, size=(N, 4))
        first = collect(initial_z, key, 10, ref, scale)
        atomic_save(first_path, **first)

    for method in METHODS:
        method_dir = folder / method
        method_dir.mkdir(exist_ok=True)
        final_path = method_dir / "final.json"
        if final_path.exists():
            print(f"Skipping completed {r}/{s}/{method}", flush=True)
            continue
        start_run = time.perf_counter()
        z, d, x = first["z"].copy(), first["d"].copy(), first["summaries"].copy()
        training_seconds = simulation_seconds = 0.0
        history = [{"round": 1, **search_metrics(z, d)}]
        edge_model = None
        edge_lo, edge_hi = ILO.copy(), IHI.copy()
        weighted_z, weighted_x, weighted_w = [], [], []
        boundary_rates, ess_history, duplicate_rates = [], [], []
        if method == "EDGE-Corrected":
            ok = np.isfinite(d)
            start = time.perf_counter()
            edge_model = fit_mdnn(z[ok], x[ok], np.ones(ok.sum()),
                                 seed=int(rng((master, r, s, 1), 4).integers(2**31)))
            training_seconds += time.perf_counter() - start

        for j in range(2, rounds + 1):
            key = (master, r, s, j)
            diagnostics = {}
            if method == "Global":
                picks = rng(key, 6).uniform(GLO, GHI, size=(N, 4))
            elif method == "EDGE-Corrected":
                seed = int(rng(key, 4).integers(2**31))
                draws = posterior_draws(edge_model, ref, seed)
                edge_lo, edge_hi, edge_info = edge(draws, edge_lo, edge_hi,
                                                  fractional=False)
                picks, w, log_q, atoms = sample_proposal(
                    edge_model, ref, edge_lo, edge_hi, key)
                diagnostics.update(edge_info)
                diagnostics.update(lo=edge_lo, hi=edge_hi, importance_weights=w,
                                   log_proposal=log_q, boundary_atoms=atoms)
                boundary_rates.append(float(atoms.mean()))
            else:
                picks, info = learned_proposal(z, d, method, key)
                training_seconds += info["training_seconds"]
                diagnostics.update(info)
            if (picks.shape != (N, 4) or not np.isfinite(picks).all()
                    or np.any(picks < GLO - 1e-10) or np.any(picks > GHI + 1e-10)):
                raise RuntimeError(f"Invalid proposal: {method}")
            duplicate_rates.append(1 - len(np.unique(picks, axis=0)) / N)
            start = time.perf_counter()
            data = collect(picks, key, 10, ref, scale)
            simulation_seconds += time.perf_counter() - start
            if method == "EDGE-Corrected":
                valid = (np.isfinite(data["d"])
                         & np.isfinite(data["summaries"]).all(axis=1) & (w > 0))
                weighted_z.append(picks[valid])
                weighted_x.append(data["summaries"][valid])
                weighted_w.append(w[valid])
                all_w = np.concatenate(weighted_w)
                ess = float(all_w.sum() ** 2 / np.square(all_w).sum()) if len(all_w) else 0.0
                ess_history.append(ess)
                diagnostics["ess"] = ess
                if j < rounds and len(all_w) >= 12:
                    start = time.perf_counter()
                    edge_model = fit_mdnn(np.concatenate(weighted_z),
                                          np.concatenate(weighted_x), all_w,
                                          seed=seed, model=edge_model)
                    training_seconds += time.perf_counter() - start
                elif j < rounds:
                    print("EDGE: keeping prior model; insufficient weighted data",
                          flush=True)
            z, d = np.vstack((z, picks)), np.r_[d, data["d"]]
            x = np.vstack((x, data["summaries"]))
            history.append({"round": j, **search_metrics(z, d)})
            atomic_save(method_dir / f"round-{j}.npz", **{**data, **diagnostics})
            print(f"ref={r} seed={s} {method} round={j}/{rounds} "
                  f"best={history[-1]['best']:.4f} top10={history[-1]['top10']:.4f}",
                  flush=True)

        assert len(z) == rounds * N
        selected = best_distinct(z, d)
        if len(selected) < 5:
            raise RuntimeError("Fewer than five distinct valid candidates")
        start = time.perf_counter()
        evaluation = collect(np.repeat(selected, 10, axis=0),
                             (master, r, s, rounds + 1), 11, ref, scale)
        evaluation_seconds = time.perf_counter() - start
        atomic_save(method_dir / "predictive.npz", **evaluation)
        atomic_save(method_dir / "accumulated.npz", z=z, d=d, summaries=x)
        result = dict(reference=r, seed=s, method=method, **search_metrics(z, d),
                      predictive=finite_mean(evaluation["d"]),
                      predictive_failure=float(1 - np.isfinite(evaluation["d"]).mean()),
                      duplicate_rate=finite_mean(duplicate_rates),
                      edge_boundary_rate=finite_mean(boundary_rates),
                      edge_final_ess=ess_history[-1] if ess_history else np.nan,
                      training_seconds=training_seconds,
                      simulation_seconds=simulation_seconds,
                      evaluation_seconds=evaluation_seconds,
                      runtime_seconds=time.perf_counter() - start_run,
                      attempts=len(z), predictive_attempts=len(evaluation["d"]),
                      history=history)
        write_json(final_path, result)
    return f"Completed reference {r}, seed {s}"


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(output, nr, ns, rounds):
    results = [json.loads((output / f"ref{r}-seed{s}" / m / "final.json").read_text())
               for r in range(nr) for s in range(ns) for m in METHODS]
    metrics = ("best", "top10", "predictive", "parameter_error", "mean_parameter_error",
               "search_failure", "predictive_failure", "duplicate_rate",
               "edge_boundary_rate", "edge_final_ess", "training_seconds",
               "simulation_seconds", "evaluation_seconds", "runtime_seconds")
    write_csv(output / "runs.csv", [
        {k: v for k, v in row.items() if k != "history"} for row in results])
    per_ref = {m: {
        metric: np.array([finite_mean([row[metric] for row in results
                                      if row["method"] == m and row["reference"] == r])
                          for r in range(nr)])
        for metric in metrics} for m in METHODS}
    summary = [{"method": m, **{k: finite_mean(v) for k, v in per_ref[m].items()}}
               for m in METHODS]
    write_csv(output / "summary.csv", summary)
    print("\nFINAL COMPARISON")
    print(f"{'Method':20s} {'Best':>8s} {'Top10':>8s} {'Predictive':>11s} "
          f"{'Error':>8s} {'SearchFail':>11s} {'PredFail':>10s}")
    for row in summary:
        print(f"{row['method']:20s} {row['best']:8.4f} {row['top10']:8.4f} "
              f"{row['predictive']:11.4f} {row['parameter_error']:8.4f} "
              f"{row['search_failure']:11.2%} {row['predictive_failure']:10.2%}")
    paired = []
    for other in METHODS:
        if other == "KAN-Weighted1":
            continue
        for metric in ("predictive", "best", "top10", "parameter_error",
                       "search_failure", "predictive_failure"):
            diff = per_ref["KAN-Weighted1"][metric] - per_ref[other][metric]
            diff = diff[np.isfinite(diff)]
            n, mean = len(diff), finite_mean(diff)
            hw = t.ppf(.975, n-1)*diff.std(ddof=1)/np.sqrt(n) if n > 1 else np.nan
            paired.append(dict(comparison=f"KAN-Weighted1 vs {other}", metric=metric,
                               references=n, difference=mean, ci_low=mean-hw,
                               ci_high=mean+hw, kan_wins=int((diff < 0).sum())))
    write_csv(output / "paired.csv", paired)
    write_csv(output / "convergence.csv", [
        dict(reference=row["reference"], seed=row["seed"], method=row["method"], **item)
        for row in results for item in row["history"]])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for m in METHODS:
        subset = [row for row in results if row["method"] == m]
        for ax, metric in zip(axes, ("best", "top10", "parameter_error")):
            curve = [finite_mean([row["history"][j][metric] for row in subset])
                     for j in range(rounds)]
            ax.plot(np.arange(1, rounds+1)*N, curve, marker="o", label=m)
            ax.set_xlabel("Simulation attempts")
            ax.set_ylabel(metric)
            ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "convergence.png", dpi=180)
    fig.savefig(output / "convergence.pdf")
    plt.close(fig)
    print(f"Results saved in {output}", flush=True)


def run_experiment(output, nr, ns, rounds, workers, master):
    output.mkdir(parents=True, exist_ok=True)
    config = dict(master=master, references=nr, seeds=ns, rounds=rounds,
                  methods=list(METHODS), attempts_per_round=N, candidate_pool=POOL_SIZE,
                  target_ess=TARGET_ESS, evaluation_per_run=50, edge_zone="absolute",
                  implementation="reconstructed-surrogates-v1")
    path = output / "config.json"
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise RuntimeError(f"Incompatible configuration in {output}; choose new directory")
    else:
        write_json(path, config)
    scale = ds.load(Path("results/my-full-run/scaler.npz"))["scale"]
    refs = generate_references(output, nr, scale, master)
    jobs = [(output, r, s, refs[r], scale, rounds, master)
            for r in range(nr) for s in range(ns)]
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)),
                             mp_context=mp.get_context("spawn")) as pool:
        for message in pool.map(run_job, jobs):
            print(message, flush=True)
    summarize(output, nr, ns, rounds)
    print("Elapsed minutes:", round((time.perf_counter()-start)/60, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output and not (args.smoke or args.full):
        parser.error("--output requires --smoke or --full")
    print("KAN parameters:", sum(p.numel() for p in KAN().parameters()), flush=True)
    print("MLP parameters:", sum(p.numel() for p in MLP().parameters()), flush=True)
    if not args.full:
        run_experiment(args.output or Path("results/stage7-smoke"), 1, 1, 3, 1, MASTER+1)
    if not args.smoke:
        run_experiment(args.output or Path("results/stage7-complete-comparison"),
                       10, 3, 5, args.workers, MASTER)


if __name__ == "__main__":
    main()
