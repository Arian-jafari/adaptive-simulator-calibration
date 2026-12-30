"""Audit a directory containing pilot-2, pilot-32 and lv from the README runs."""

import argparse
import csv
from pathlib import Path

import numpy as np

from lotka_volterra import FEATURES

REFERENCE = Path(__file__).resolve().parent / "reference" / "pilot-results.csv"


def read_table(path, keys, metrics):
    table = {}
    with path.open(newline="", encoding="utf8") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in keys)
            values = np.array([float(row[k]) for k in metrics])
            if key in table or not np.isfinite(values).all():
                raise ValueError(f"{path} has a duplicate key or invalid value at {key}")
            table[key] = values
    return table


def audit_pilot(root):
    with REFERENCE.open() as f:
        header = next(csv.reader(f))
    keys, metrics = header[:4], header[4:]
    ref = read_table(REFERENCE, keys, metrics)
    if len(ref) != 1536:
        raise ValueError("Unexpected reference size")
    for n in (2, 32):
        folder = root / f"pilot-{n}"
        rows = read_table(folder / "runs.csv", keys, metrics)
        summary = read_table(folder / "summary.csv", keys[:3], ["seeds", *metrics])
        expected = {k for k in ref if int(k[-1]) < n}
        if set(rows) != expected or len(expected) != 48*n or len(summary) != 48:
            raise ValueError(f"Incorrect run or summary keys in {folder}")
        delta = np.array([np.abs(rows[k] - ref[k]) for k in rows])
        print(n, "seeds,", len(rows), "rows, max absolute differences")
        print(dict(zip(metrics, delta.max(axis=0).tolist())))
        print("Rows exceeding 1e-7:", (delta.max(axis=1) > 1e-7).sum())
        groups = {}
        for group in summary:
            values = np.array([rows[group + (str(i),)] for i in range(n)])
            np.testing.assert_allclose(summary[group], np.r_[n, values.mean(0)],
                                       rtol=0, atol=1e-12)
            groups[group] = values[:, metrics.index("reached")]
    for (task, window, method), values in groups.items():
        if method == "KAN":
            for other in ("MLP", "Quadratic", "KAN equal", "KAN solo"):
                diff = 100 * (values - groups[task, window, other])
                draws = np.random.default_rng(213).choice(diff, (10000, len(diff)))
                ci = np.quantile(draws.mean(1), [.025, .975])
                print(task, window, "KAN minus", other, np.r_[diff.mean(), ci].round(2))


def audit_lv(folder):
    with np.load(folder / "trajectories.npz") as data:
        paths, valid, stats = (data[k] for k in ("paths", "valid", "summaries"))
        np.testing.assert_allclose(data["times"], np.arange(151)/5)
        np.testing.assert_equal(data["rates"], [.01, .5, 1., .01])
        np.testing.assert_equal(data["seed"], 42)
    with (folder / "failures.csv").open() as f:
        failures = list(csv.DictReader(f))
    print("Failures", failures)
    np.testing.assert_equal([int(r["index"]) for r in failures], np.flatnonzero(~valid))
    np.testing.assert_equal(paths.shape, (100, 151, 2))
    np.testing.assert_equal(stats.shape, (100, 9))
    np.testing.assert_equal(valid, np.isfinite(stats).all(1))
    np.testing.assert_equal(stats, np.loadtxt(folder / "summaries.csv", delimiter=",", skiprows=1))
    x = paths[valid]
    if not (x >= 0).all() or not (x[:, 0] == [50, 100]).all():
        raise ValueError("Invalid populations")
    print("Valid paths with sampled extinction per species", (x == 0).any(1).sum(0))
    distances = np.linalg.norm(x[1:] - x[0], axis=(1, 2))
    print("Raw distances to first valid trajectory, min and median",
          distances.min(), np.median(distances))
    for path, row in zip(x, stats[valid]):
        ac = [np.correlate(z-z.mean(), z-z.mean(), "full") for z in path.T]
        lag = [[c[150+k]/c[150] for c in ac] for k in (1, 2)]
        expected = np.r_[path.mean(0), np.log(path.var(0)), *lag, np.corrcoef(path.T)[0, 1]]
        np.testing.assert_allclose(row, expected, rtol=0, atol=1e-12)
    for name, values in zip(FEATURES, stats[valid].T):
        print(name, "mean, sample SD, min, max", np.round(
            [values.mean(), values.std(ddof=1), values.min(), values.max()], 5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    audit_pilot(args.root)
    audit_lv(args.root / "lv")
