"""Run the matched CPU comparisons from the project root."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import pilot
import numpy as np


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["task"], row["window"], row["method"])
        groups.setdefault(key, []).append(row)
    output = []
    for (task, window, method), data in groups.items():
        stats = dict(task=task, window=window, method=method, seeds=len(data))
        stats.update(
            {
                k: np.mean([r[k] for r in data])
                for k in data[0]
                if k not in ("task", "window", "method", "seed")
            }
        )
        output.append(stats)
    return output


def compare(rows):
    ref = Path(__file__).resolve().parent / "reference" / "pilot-results.csv"

    def key(r):
        return r["task"], r["window"], r["method"], int(r["seed"])

    with ref.open(encoding="utf-8") as f:
        known = {key(r): r for r in csv.DictReader(f)}
    numeric = list(rows[0])[4:]
    diffs = [
        max(abs(float(r[k]) - float(known[key(r)][k])) for k in numeric)
        for r in rows
        if key(r) in known
    ]
    if diffs:
        print(
            f"{len(diffs)} matched reference rows. Largest absolute metric difference: {max(diffs):.3g}"
        )
        if max(diffs) > 1e-7:
            print(
                "Different numeric libraries or model changes may alter sampled grid cells."
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", type=int, default=32, help="Paired seeds per setting (default 32)"
    )
    parser.add_argument(
        "--output", type=Path, help="Results directory, defaults to results/pilot-N"
    )
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Use a positive seed count.")
    folder = args.output or Path("results") / f"pilot-{args.seeds}"
    folder.mkdir(exist_ok=True, parents=True)
    pilot.check_gradients()
    start = perf_counter()
    rows = []
    for task in ("split", "curved", "wave"):
        for window in ("half", "full"):
            for seed in range(args.seeds):
                for method in pilot.methods:
                    rows.append(pilot.run(task, window, method, seed))
            print(
                f"{task:6} {window:4}  {len(rows):5} runs   {perf_counter()-start:6.1f}s",
                flush=True,
            )
    assert len(rows) == args.seeds * 48
    stats = summarize(rows)
    save_csv(folder / "runs.csv", rows)
    save_csv(folder / "summary.csv", stats)
    print("Mean initially excluded mass reached (half start)")
    for method in pilot.methods:
        print(
            f"{method:10}",
            "  ".join(
                f"{r['task']} {r['reached']:.1%}"
                for r in stats
                if r["window"] == "half" and r["method"] == method
            ),
        )
    compare(rows)
    if not args.no_plot:
        from plots import show_case, plt

        fig = show_case()
        fig.savefig(folder / "split.png", dpi=150)
        plt.close(fig)
    print("Saved results in", folder.resolve())


if __name__ == "__main__":
    main()
