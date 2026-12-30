"""CPU starter for the stochastic Lotka–Volterra benchmark, independent of pilot.py."""

import argparse
import math
from pathlib import Path

import numpy as np

RATES = np.array([0.01, 0.5, 1.0, 0.01])
TIMES = np.linspace(0, 30, 151)
FEATURES = [
    "mean_x",
    "mean_y",
    "logvar_x",
    "logvar_y",
    "acf1_x",
    "acf1_y",
    "acf2_x",
    "acf2_y",
    "cross_xy",
]


class EventLimit(RuntimeError):
    """The next reaction would exceed the configured budget."""


def simulate(rng, log_rates=None, initial=(50, 100), times=TIMES, max_events=200_000,
             *, diagnostics=None):
    """Exact jump process at a fixed grid. X is predators, Y is prey."""
    rates = RATES if log_rates is None else np.exp(np.asarray(log_rates, dtype=float))
    if rates.shape != (4,) or not np.isfinite(rates).all() or np.any(rates <= 0):
        raise ValueError(
            "Provide four finite log rates whose exponentials are positive and finite."
        )
    times = np.asarray(times, dtype=float)
    if (
        times.ndim != 1
        or not len(times)
        or times[0] != 0
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Record at strictly increasing times starting at zero.")
    x, y = initial
    if x < 0 or y < 0 or int(x) != x or int(y) != y:
        raise ValueError("Populations must be nonnegative integers.")
    x, y = int(x), int(y)
    a, b, c, d = map(float, rates)
    out = np.full((len(times), 2), -1, dtype=np.int64)
    if diagnostics is not None:
        diagnostics.update(path=out, events=0)
    out[0] = (x, y)
    i, t, events = 1, 0.0, 0
    while i < len(times):
        r1 = a * x * y
        r2 = r1 + b * x
        r3 = r2 + c * y
        total = r3 + d * x * y
        if total == 0:
            out[i:] = (x, y)
            break
        if not math.isfinite(total):
            raise OverflowError("Nonfinite event rate")
        t += rng.exponential(1 / total)
        while i < len(times) and times[i] < t:
            out[i] = (x, y)
            i += 1
        if i == len(times):
            break
        if events >= max_events:
            if diagnostics is not None:
                diagnostics.update(events=events, state=(x, y))
            raise EventLimit("Event limit reached")
        u = rng.random() * total
        if u < r1:
            x += 1
        elif u < r2:
            x -= 1
        elif u < r3:
            y += 1
        else:
            y -= 1
        events += 1
    if diagnostics is not None:
        diagnostics.update(events=events, state=(x, y))
    return out


def summaries(path):
    """Means, log population variances, two full-denominator ACFs and cross-correlation."""
    path = np.asarray(path, dtype=float)
    if (
        path.ndim != 2
        or path.shape[1] != 2
        or len(path) < 3
        or not np.isfinite(path).all()
    ):
        raise ValueError("Expected at least three finite pairs.")
    means = path.mean(0)
    centered = path - means
    energy = (centered**2).sum(0)
    if (energy <= 0).any():
        raise ValueError(
            "Zero variance makes the log variance and correlation undefined."
        )
    ac1 = (centered[:-1] * centered[1:]).sum(0) / energy
    ac2 = (centered[:-2] * centered[2:]).sum(0) / energy
    cross = centered[:, 0] @ centered[:, 1] / np.sqrt(energy.prod())
    return np.r_[means, np.log(energy / len(path)), ac1, ac2, cross]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/lv"))
    args = parser.parse_args()
    if args.trajectories < 1 or args.seed < 0:
        parser.error("Use a positive trajectory count and a nonnegative seed.")
    args.output.mkdir(parents=True, exist_ok=True)
    runs = np.full((args.trajectories, len(TIMES), 2), -1, dtype=np.int64)
    features = np.full((args.trajectories, 9), np.nan)
    errors = ["index,error"]
    for i, seed in enumerate(np.random.SeedSequence(args.seed).spawn(len(runs))):
        try:
            runs[i] = simulate(np.random.default_rng(seed))
            features[i] = summaries(runs[i])
        except (ValueError, RuntimeError) as exc:
            errors.append(f"{i},{exc}")
    valid = np.isfinite(features).all(1)
    np.savez_compressed(
        args.output / "trajectories.npz",
        times=TIMES,
        paths=runs,
        summaries=features,
        valid=valid,
        rates=RATES,
        seed=args.seed,
    )
    np.savetxt(
        args.output / "summaries.csv",
        features,
        header=",".join(FEATURES),
        comments="",
        delimiter=",",
    )
    (args.output / "failures.csv").write_text("\n".join(errors) + "\n", encoding="utf8")
    print(
        f"{valid.sum()} valid out of {len(runs)} attempts. Summary shape: {features.shape}"
    )
    if not valid.any():
        raise SystemExit("No valid trajectories. See failures.csv.")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    indices = np.flatnonzero(valid)[:3]
    fig, axes = plt.subplots(
        1, len(indices), figsize=(4.3 * len(indices), 3.6), squeeze=False, sharey=True
    )
    for ax, i in zip(axes[0], indices):
        ax.plot(TIMES, runs[i, :, 0], color="#1f559a", label="Predators")
        ax.plot(TIMES, runs[i, :, 1], color="#008066", label="Prey")
        ax.set(xlabel="Time", title=f"Trajectory {i+1}", xlim=(0, 30))
        ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].set_ylabel("Population")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        frameon=False,
    )
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(args.output / "trajectories.png", dpi=150)
    print("Saved results in", args.output.resolve())


if __name__ == "__main__":
    main()
