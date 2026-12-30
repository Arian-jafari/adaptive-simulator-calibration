"""Read completed Stage 14 checkpoints without fitting or simulating."""
import run_stage14 as run
import argparse
import csv
import io
import json
from functools import lru_cache
from collections import defaultdict

import numpy as np
from scipy.stats import t
from matplotlib.figure import Figure

PARAMS = ("theta1", "theta2", "theta3", "theta4")
TRAJ = ("flat_L2", "mean_step_L2", "relative_L2", "initial_scaled_mean_step_L2")
LOSSES = PARAMS + TRAJ
# Figure 7 vector error-bar centres and half lengths. See stage14_protocol.md.
PUBLISHED = {
    "OK": [(0.104,.069),(.231,.139),(.295,.208),(.227,.172),(1.515,1.754)],
    "Misspec.": [(1.465,.453),(2.149,.633),(3.442,2.680),(1.009,.797),(5.135,.576)],
    "Broad": [(.380,.259),(.455,.279),(.961,.772),(.654,.523),(1.374,1.427)],
    "EDGE": [(.605,.377),(.757,.629),(.909,.731),(.508,.391),(1.321,1.749)],
    "MODE": [(1.525,.345),(1.725,.457),(3.025,2.923),(1.030,.797),(4.476,.554)],
    "CENTRE": [(1.171,.097),(1.168,.132),(1.011,.368),(.956,.236),(1.109,.433)]}


def losses(z, paths, ok, ref):
    delta = paths[ok].astype(float) - ref
    flat = np.linalg.norm(delta, axis=(1, 2))
    values = dict(zip(PARAMS, np.abs(z-run.st.GT).T))
    values.update(flat_L2=flat, mean_step_L2=np.linalg.norm(delta, axis=2).mean(1),
                  relative_L2=flat/np.linalg.norm(ref),
                  initial_scaled_mean_step_L2=np.linalg.norm(delta/ref[0], axis=2).mean(1))
    return values


@lru_cache(None)
def critical(n):
    return t.ppf(.975, n-1)/np.sqrt(n)


def stats(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    mean = x.mean() if n else np.nan
    sd = x.std(ddof=1) if n > 1 else np.nan
    half = critical(n)*sd if n > 1 else np.nan
    return dict(n=n, mean=mean, sd=sd, low=mean-half, high=mean+half)


def round_rows(f, ref, r, s, method, j):
    train = f["train_success"]
    for arm in run.ARMS:
        ok = f[arm+"_success"]
        values = losses(f[arm+"_z"], f[arm+"_paths"], ok, ref)
        common = dict(reference=r, seed=s, method=method, round=j, arm=arm,
                      attempted=len(train), successful=train.sum(), failed=(~train).sum(),
                      eval_attempted=len(ok), eval_successful=ok.sum(), eval_failed=(~ok).sum(),
                      training_seconds=float(f["training_seconds"]),
                      runtime_seconds=float(f["runtime_seconds"]), ess=float(f["ess"]))
        for name, x in values.items():
            for metric, samples in [(name, x), ("exp_"+name, np.exp(-x))]:
                yield dict(**common, metric=metric, n=len(samples),
                           mean=samples.mean() if len(samples) else np.nan,
                           sd=samples.std(ddof=1) if len(samples)>1 else np.nan,
                           exp_of_mean_loss=np.exp(-x.mean()) if len(x) else np.nan)
        yield dict(**common, metric="failure_rate", n=len(ok), mean=(~ok).mean(),
                   sd=(~ok).std(ddof=1), exp_of_mean_loss=np.nan)


def groups(rows, keys):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)
    for key, items in out.items():
        yield dict(zip(keys, key)), items


def aggregate(rows):
    keys = ["arm", "round", "metric"]
    refs, summary, paired = [], [], []
    for key, items in groups(rows, keys+["method", "reference"]):
        means = stats([x["mean"] for x in items])
        refs.append(dict(**key, n_seeds=means["n"], mean=means["mean"],
                         seed_sd=means["sd"],
                         within_sd=stats([x["sd"] for x in items])["mean"],
                         exp_of_mean_loss=stats([x["exp_of_mean_loss"] for x in items])["mean"]))
    for key, items in groups(refs, keys+["method"]):
        summary.append(dict(**key, **stats([x["mean"] for x in items]),
                            within_sd=stats([x["within_sd"] for x in items])["mean"],
                            exp_of_mean_loss=stats([x["exp_of_mean_loss"] for x in items])["mean"]))
    for key, items in groups(rows, keys):
        diffs = []
        for _, block in groups(items, ["reference"]):
            means = {(x["seed"], x["method"]): x["mean"] for x in block}
            matched = [means[s, run.METHODS[1]]-means[s, run.METHODS[0]]
                       for s in sorted({x["seed"] for x in block})]
            diffs.append(stats(matched)["mean"])
        paired.append(dict(**key, contrast="KAN minus GP", **stats(diffs)))
    return refs, summary, paired


def write(root, name, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    with run.atomic(root/name) as f:
        f.write(stream.getvalue().encode())


def comparison(summary):
    for x in summary:
        if x["round"] != 10 or x["metric"] not in LOSSES:
            continue
        i = min(4, LOSSES.index(x["metric"]))
        for label, published in PUBLISHED.items():
            yield dict(arm=x["arm"], method=x["method"], metric=x["metric"],
                       mean=x["mean"], reference_sd=x["sd"], within_sd=x["within_sd"],
                       published="BayesSim-"+label, approx_mean=published[i][0],
                       approx_sd=published[i][1], scope="descriptive only",
                       uncertainty="trajectory units unknown" if i==4 else "sampling and replication differ")


def charts(root, summary, rounds):
    lookup = {(x["arm"], x["method"], x["metric"], x["round"]): x for x in summary}
    for arm in run.ARMS:
        fig = Figure(figsize=(13, 7), layout="constrained")
        axes = fig.subplots(2, 4)
        for ax, metric in zip(axes.flat, TRAJ+PARAMS):
            for m in run.METHODS:
                js = np.arange(1, rounds+1)
                series = [lookup[arm, m, "exp_"+metric, j] for j in js]
                line, = ax.plot(js, [x["mean"] for x in series], ".-", label=m)
                ax.fill_between(js, [x["low"] for x in series], [x["high"] for x in series],
                                color=line.get_color(), alpha=.15)
            ax.set(title=metric, xlabel="Round", xticks=js, ylim=(-.03,1.03))
            ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8)
        fig.suptitle(f"{arm}   |   Mean exp(−loss) with 95% reference intervals")
        with run.atomic(root/f"figure6_{arm}.png") as f:
            fig.savefig(f, format="png", dpi=150)
        if rounds != 10:
            continue
        fig = Figure(figsize=(14, 8), layout="constrained")
        axes = fig.subplots(2, 4)
        for i, (ax, metric) in enumerate(zip(axes.flat, LOSSES)):
            local = [lookup[arm, m, metric, 10] for m in run.METHODS]
            bars = ([v[i] for v in PUBLISHED.values()] if i<4 else [])
            labels = (list(PUBLISHED) if i<4 else []) + ["GP","KAN"]
            bars += [(x["mean"], x["within_sd"]) for x in local]
            heights, errors = zip(*bars)
            ax.bar(labels, heights, yerr=errors, capsize=2,
                   color=["#a6afb9"]*(len(labels)-2)+["#247ba0","#e47732"])
            ax.tick_params(axis="x", labelrotation=55)
            ax.set_title(metric)
        fig.suptitle(f"{arm}   |   Round 10 mean ± average within-run SD   •   Grey bars from Figure 7"
                     "\nPublished trajectory units unresolved. Local trajectory panels use separate scales.")
        with run.atomic(root/f"figure7_{arm}.png") as f:
            fig.savefig(f, format="png", dpi=150)


def analyze(root, cfg):
    rows = []
    offline = initial = 0
    for r in range(cfg["references"]):
        with np.load(root/f"ref{r}.npz") as f:
            ref = f["paths"][-1]
            offline += len(f["success"])
        for s in range(cfg["seeds"]):
            for m in run.METHODS:
                for j in range(1, cfg["rounds"]+1):
                    with np.load(run.checkpoint(root,r,s,m,j)) as f:
                        rows.extend(round_rows(f, ref, r, s, m, j))
                        if j == 1 and m == run.METHODS[0]:
                            initial += len(f["train_success"])
    refs, summary, paired = aggregate(rows)
    for name, data in [("per_round", rows), ("per_reference", refs),
                       ("summary", summary), ("paired", paired),
                       ("published_comparison", list(comparison(summary)))]:
        if data:
            write(root, name+".csv", data)
    charts(root, summary, cfg["rounds"])
    lines = ["# Stage 14", "", f"Reference generation used {offline} attempts for "
             f"{cfg['references']} references. Shared initial batches used {initial} attempts "
             "counted in both methods below. Evaluation is separate.", ""]
    timing = root/"timing.json"
    if timing.exists():
        info = json.loads(timing.read_text())
        lines.append(f"Recorded wall time was {info['total_seconds']:.1f} s. Last session took {info['last_session_seconds']:.1f} s "
                     f"starting with {info['resumed_from']} completed rounds.")
    for m in run.METHODS:
        blocks = [x for x in rows if x["method"]==m and x["metric"]=="failure_rate"]
        train = [x for x in blocks if x["arm"] == "weighted"]
        lines.append(f"\n**{m}** used {sum(x['attempted'] for x in train)} training attempts "
                     f"with {sum(x['failed'] for x in train)} failures, "
                     f"{sum(x['training_seconds'] for x in train):.1f} s fitting and "
                     f"{sum(x['runtime_seconds'] for x in train):.1f} worker seconds overall.")
        for arm in run.ARMS:
            block = [x for x in blocks if x["arm"]==arm]
            lines.append(f"- {arm} evaluation failed on {sum(x['eval_failed'] for x in block)} "
                         f"of {20*len(block)} draws.")
    lines += ["", "## Selected rounds", "",
              "Each entry gives mean ± reference SD and a 95% t interval. "
              "Paired differences use matched seeds within references. Lower raw losses are better.",
              "", "|Round|Proposal|Loss|GP|KAN|KAN − GP|", "|---|---|---|---|---|---|"]
    def fmt(x):
        return f"{x['mean']:.4g} ± {x['sd']:.3g} [{x['low']:.3g}, {x['high']:.3g}]"
    for key, block in groups(summary+paired, ["round","arm","metric"]):
        if key["round"] in (5,10) and not key["metric"].startswith("exp_"):
            lines.append("|{round}|{arm}|{metric}|".format(**key)+"|".join(map(fmt,block))+"|")
    lines += ["", "## Published context", "",
              "[Figure 7](https://arxiv.org/pdf/2510.26656v4#page=7) reports posterior draws. "
              "Our draws come from calibration proposals. Replication, failure handling and "
              "trajectory scaling are unresolved. No percentage comparisons are justified. "
              "See stage14_protocol.md for formulas and summary.csv for all rounds."]
    if cfg["rounds"] == 10:
        for arm in run.ARMS:
            lines += ["", f"![{arm} learning curves](figure6_{arm}.png)",
                      f"![{arm} discrepancies](figure7_{arm}.png)"]
    with run.atomic(root/"REPORT.md") as f:
        f.write(("\n".join(lines)+"\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    smoke = parser.parse_args().smoke
    root = run.ROOT.with_name(run.ROOT.name+"-smoke") if smoke else run.ROOT
    cfg = run.config(smoke)
    run.validate(root, cfg)
    analyze(root, cfg)
