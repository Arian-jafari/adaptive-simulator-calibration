"""First-round paired stochastic Lotka–Volterra datasets in log-rate coordinates."""

import argparse
import csv
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, process_time
from typing import Protocol

import numpy as np
import lotka_volterra as lv

ROOT = Path("results/stage1-lv-dataset")
BOXES = {
    "OK": [(-5, 2)] * 4,
    "Misspecified": [(-3, 2), (-5, -1.5), (-5, 2), (-5, 2)],
    "Broad": [(-6, 4)] * 4,
    "Broader": [(-6, 5)] * 4,
    "Broadest": [(-7, 7)] * 4,
}
FAILURES = ("event_limit", "overflow", "nonfinite", "undefined_summary", "other")


class Proposal(Protocol):
    def sample(self, rng: np.random.Generator) -> np.ndarray: ...
    def log_prob(self, z: np.ndarray) -> float: ...


@dataclass(frozen=True)
class Uniform:
    name: str

    @property
    def bounds(self):
        return np.asarray(BOXES[self.name], float).T

    def sample(self, rng):
        return rng.uniform(*self.bounds)

    def log_prob(self, z):
        lo, hi = self.bounds
        if not np.all((lo <= z) & (z <= hi)):
            return -np.inf
        return -np.log(hi - lo).sum()


def stream(seed, index, role):
    # Common random numbers across boxes, separate purposes within each attempt.
    key = {"proposal": 0, "simulation": 1, "reference": 2}[role]
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(key, index)))


def execute(z, rng, guard):
    info = {}
    failure, message = "", ""
    features = np.full(9, np.nan)
    rates = np.full(4, np.nan)
    start = perf_counter()
    try:
        with np.errstate(over="raise", invalid="raise"):
            rates = np.exp(z)
            path = lv.simulate(rng, z, max_events=guard, diagnostics=info)
            info["path"] = path
            if not np.isfinite(path).all():
                failure = "nonfinite"
            else:
                try:
                    values = lv.summaries(path)
                    if np.isfinite(values).all():
                        features = values
                    else:
                        failure = "undefined_summary"
                except ValueError as exc:
                    failure, message = "undefined_summary", str(exc)
    except lv.EventLimit as exc:
        failure, message = "event_limit", str(exc)
    except (OverflowError, FloatingPointError) as exc:
        failure, message = "overflow", str(exc)
    except Exception as exc:
        failure, message = "other", repr(exc)
    elapsed = perf_counter() - start
    path = info.get("path", np.full((len(lv.TIMES), 2), -1))
    # Zero is absorbing per species. At a cutoff only observed extinction is known.
    state = np.asarray(info.get("state", [-1, -1]))
    extinct = np.where((path == 0).any(0) | (state == 0), 1,
                       0 if (path >= 0).all() and np.isfinite(path).all() else -1)
    return dict(rates=rates, paths=path, summaries=features, success=not failure,
                failure=failure, error=message, seconds=elapsed,
                events=info.get("events", -1) if "state" in info else -1,
                predator_extinct=extinct[0], prey_extinct=extinct[1])


def generate(proposal: Proposal, name, seed, target=100, cap=125, fixed=125, guard=200000):
    """Run the union of two budgets exactly once. A and B are prefix masks."""
    if min(target, cap, fixed) < 1 or min(seed, guard) < 0:
        raise ValueError("Invalid seed, guard or budget")
    rows, successes = [], 0
    for i in range(max(cap, fixed)):
        a, b = i < cap and successes < target, i < fixed
        if not (a or b):
            break
        z = proposal.sample(stream(seed, i, "proposal"))
        log_q = proposal.log_prob(z)
        if np.shape(z) != (4,) or not np.isfinite(log_q):
            raise ValueError("Invalid proposal draw or density")
        row = execute(z, stream(seed, i, "simulation"), guard)
        successes += int(row["success"])
        rows.append(dict(attempt_id=f"{name}-{seed}-1-{i}", master_seed=seed,
                         stream_id=i, support=name, iteration=1, z=z, log_q=log_q,
                         A=a, B=b, **row))
    return {key: np.asarray([r[key] for r in rows]) for key in rows[0]}


def save(path, data):
    np.savez_compressed(path, **data, times=lv.TIMES)


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def metrics(data, protocol, target):
    mask = data[protocol]
    ok = data["success"][mask]
    n, k = len(ok), int(ok.sum())
    sec = data["seconds"][mask].sum()
    counts = {f: int((data["failure"][mask] == f).sum()) for f in FAILURES}
    return dict(protocol=protocol, support=data["support"][0], seed=data["master_seed"][0],
                attempts=n, successes=k, failures=n-k, rate=k/n,
                shortfall=max(0, target-k) if protocol == "A" else "",
                seconds=sec, ms_per_attempt=1000*sec/n,
                predator_extinct_valid=int((ok & (data["predator_extinct"][mask] == 1)).sum()),
                prey_extinct_valid=int((ok & (data["prey_extinct"][mask] == 1)).sum()),
                **counts)


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def worker(job):
    name, seed, args = job
    start = process_time()
    data = generate(Uniform(name), name, seed, args.target, args.cap, args.fixed, args.guard)
    save(args.output / "datasets" / f"{name}-{seed}.npz", data)
    return ([metrics(data, p, args.target) for p in "AB"], process_time()-start,
            len(data["success"]), int(data["success"].sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    for key, default in dict(seed=0, seeds=10, workers=4, target=100, cap=125,
                             fixed=125, guard=200000).items():
        parser.add_argument("--"+key, type=int, default=default)
    args = parser.parse_args()
    if min(args.seeds, args.workers, args.target, args.cap, args.fixed) < 1 or min(args.seed, args.guard) < 0:
        parser.error("Budgets and worker count must be positive, seed and guard nonnegative")
    root = args.output
    for sub in ["datasets", "figures", "logs", "metrics", "configs"]:
        (root / sub).mkdir(parents=True, exist_ok=True)
    cfg = dict(vars(args), output=str(root), python=platform.python_version(), numpy=np.__version__,
               supports=BOXES, proposal="uniform in natural log rates", target_prior=None,
               iteration=1, initial=[50, 100], features=lv.FEATURES,
               rng="PCG64 SeedSequence(master_seed, spawn_key=(role, stream_id)), roles 0 proposal, 1 simulation, 2 reference")
    with (root / "configs/run.json").open("x") as out:
        json.dump(cfg, out, indent=2)
    jobs = [(name, seed, args) for seed in range(args.seed, args.seed+args.seeds) for name in BOXES]
    rows = []
    cpu = attempts = valid = 0
    start, parent = perf_counter(), process_time()
    with ProcessPoolExecutor(args.workers) as pool:
        for pair, cost, n, k in pool.map(worker, jobs):
            rows.extend(pair)
            cpu += cost
            attempts += n
            valid += k
            print(pair[0]["seed"], pair[0]["support"], k, "/", n, flush=True)
    write_csv(root / "metrics/seeds.csv", rows)
    costs = dict(unique_attempts=attempts, successes=valid, worker_cpu_s=cpu,
                 parent_cpu_s=process_time()-parent, wall_s=perf_counter()-start)
    (root / "logs/timing.json").write_text(json.dumps(costs, indent=2))
    print(costs)


if __name__ == "__main__":
    main()
