"""First-round LV diagnostics from saved attempts only."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
import numpy as np

import lv_dataset as ds
from lotka_volterra import RATES

BLUE, RED, GOLD, INK = "#14698a", "#c54327", "#e7a027", "#172c41"
NAMES = list(ds.BOXES)
PAIRS = list(combinations(range(4), 2))
LABELS = ["Predator birth", "Predator death", "Prey birth", "Predation"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#95a6b2", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})


def finish(fig, folder, name, title, subtitle, handles=()):
    h = fig.get_figheight()
    fig.text(.025, 1-.18/h, title, fontsize=16, weight="bold", va="top")
    fig.text(.025, 1-.51/h, subtitle, fontsize=10, va="top")
    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=[.01, (.43 if handles else .04)/h, .99, 1-.75/h])
    for ext in ["png", "pdf"]:
        fig.savefig(folder/f"{name}.{ext}", dpi=220, facecolor="white")
    plt.close(fig)


def read(root):
    with (root/"metrics/seeds.csv").open() as f:
        rows = list(csv.DictReader(f))
    data = {}
    for name in NAMES:
        blocks = [ds.load(root/"datasets"/f"{name}-{r['seed']}.npz") for r in rows
                  if r["support"] == name and r["protocol"] == "B"]
        data[name] = {k: np.concatenate([d[k][d["B"]] for d in blocks])
                      for k in ("z", "success", "summaries", "failure")}
    return rows, data


def performance(folder, rows):
    for key, scale, file, title, label in [
        ("rate", 100, "A_success", "Simulation success by sampling support", "Successful attempts (%)"),
        ("ms_per_attempt", 1, "B_cost", "Time per simulation attempt", "Elapsed time (ms)")]:
        fig, ax = plt.subplots(figsize=(9, 4.6))
        for p, shift, color, marker in [("A", -.12, BLUE, "o"), ("B", .12, RED, "s")]:
            for i, name in enumerate(NAMES):
                v = np.array([float(r[key])*scale for r in rows
                              if r["protocol"] == p and r["support"] == name])
                ax.scatter(i+shift+np.linspace(-.06,.06,len(v)), v, s=15, color=color, alpha=.3)
                ax.errorbar(i+shift, v.mean(), yerr=v.std(ddof=1) if len(v)>1 else None,
                            fmt=marker, color=color, capsize=5, lw=1.7)
        ax.set(xticks=range(5), xticklabels=NAMES, ylabel=label, xlim=(-.5,4.5))
        ax.set_ylim(bottom=0 if scale==1 else None)
        ax.grid(axis="y", alpha=.2)
        handles = [Line2D([],[],marker=m, color=c, label=s) for m,c,s in
                   [("o",BLUE,"A · success target with cap"), ("s",RED,"B · fixed attempt budget")]]
        finish(fig, folder, file, title,
               "Round 1   /   Faint points show individual seeds. Bars show mean ± one sample SD.", handles)


def failures(folder, data):
    labels = ["Event limit", "Overflow", "Nonfinite\noutput", "Undefined\nsummary", "Other"]
    counts = np.array([[(d["failure"] == f).sum() for f in ds.FAILURES] for d in data.values()])
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.imshow(np.log1p(counts), cmap="Blues", aspect="auto")
    for (i,j), v in np.ndenumerate(counts):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=12,
                color="white" if v>25 else INK)
    ax.set(yticks=range(5), yticklabels=NAMES, xticks=range(5), xticklabels=labels)
    ax.tick_params(length=0, pad=8)
    finish(fig, folder, "C_failures", "Reasons for unsuccessful attempts",
           "Round 1   /   Protocol B   /   Cells show counts. Shading uses log(1 + count).")


def grid(folder, data, boundaries):
    fig, axes = plt.subplots(5, 6, figsize=(14, 11), sharex=True, sharey=True)
    truth = np.log(RATES)
    for row, (name,d) in enumerate(data.items()):
        lo, hi = ds.Uniform(name).bounds
        z, ok = d["z"], d["success"]
        for col, (i,j) in enumerate(PAIRS):
            ax = axes[row,col]
            ax.set(xlim=(-7.5,7.5), ylim=(-7.5,7.5), xticks=[-6,0,6], yticks=[-6,0,6])
            if row == 0:
                ax.set_title(f"$z_{i+1}$ × $z_{j+1}$")
            if col == 0:
                ax.set_ylabel(name, weight="bold")
            if boundaries:
                ax.add_patch(Rectangle((lo[i],lo[j]), hi[i]-lo[i],hi[j]-lo[j],
                                       facecolor="#e2f3f2",edgecolor=BLUE,lw=1.3))
                ax.scatter(*truth[[i,j]], marker="*", s=120, color=RED, zorder=4)
            else:
                for mask, color, size, opacity in [(ok, BLUE, 3, .22),(~ok, RED, 6, .73)]:
                    ax.scatter(z[mask,i],z[mask,j],s=size,c=color,alpha=opacity,
                               linewidths=0, rasterized=True)
    if boundaries:
        finish(fig,folder,"E_supports","Support projections and reference rates",
               "Round 1   /   Shading shows the box. Stars mark the reference for evaluation. The first coordinate is horizontal.")
    else:
        finish(fig,folder,"D_pairs","Where simulations fail in log-rate space",
               "Round 1   /   Protocol B   /   Each panel shows the same attempts in a different projection. The first coordinate is horizontal.",
               [Patch(color=BLUE,label="Successful"), Patch(color=RED,label="Failed")])


def features(folder, data):
    titles = ["Mean predators", "Mean prey", "Log variance · predators", "Log variance · prey",
              "Lag 1 · predators", "Lag 1 · prey", "Lag 2 · predators", "Lag 2 · prey", "Cross-correlation"]
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharey=True)
    for j, ax in enumerate(axes.flat):
        vals = [d["summaries"][d["success"],j] for d in data.values()]
        if j < 2:
            ax.set_xscale("log")
        box = ax.boxplot(vals, vert=False, patch_artist=True, widths=.55,
                         whis=(5,95), showfliers=False, medianprops=dict(color=RED,lw=2))
        for b in box["boxes"]:
            b.set(facecolor="#bcdee8",edgecolor=BLUE)
        for i, values in enumerate(vals):
            ax.scatter(values,i+1+np.linspace(-.16,.16,len(values)),s=2,
                       alpha=.15, color=BLUE, linewidths=0, rasterized=True, zorder=1)
        ax.set(yticks=range(1,6), yticklabels=NAMES, ylim=(5.6,.4))
        ax.set_title(titles[j], loc="left", weight="bold", fontsize=11)
        ax.grid(axis="x",alpha=.18)
    finish(fig, folder,"F_summaries","Distributions of the nine trajectory summaries",
           "Round 1   /   Valid B attempts   /   Boxes span quartiles, whiskers mark 5–95%, and lines mark medians. Population means use log axes.")


def selection(folder, data):
    fig, axes = plt.subplots(5,4,figsize=(12,10),sharey=True)
    for row, (name,d) in enumerate(data.items()):
        for j,ax in enumerate(axes[row]):
            z = d["z"][:,j]
            edges = np.linspace(*ds.BOXES[name][j], 15)
            for v,col in [(z,INK),(z[d["success"]],RED)]:
                if v.size:
                    ax.stairs(100*np.histogram(v,edges)[0]/len(v), edges, color=col, lw=1.5)
            if row == 0:
                ax.set_title(f"$z_{j+1}$   {LABELS[j]}",fontsize=11)
            if j == 0:
                ax.set_ylabel(name,weight="bold")
            ax.set_xticks([edges[0], edges[7], edges[-1]])
            ax.set_xlim(edges[0],edges[-1])
            ax.grid(axis="y",alpha=.2)
    finish(fig, folder,"G_selection","How success filtering changes sampled log rates",
           "Round 1   /   Protocol B   /   Percent per bin within each group. Each horizontal axis spans the corresponding support.",
           [Line2D([],[],color=INK,label="All attempts"),Line2D([],[],color=RED,label="Successful only")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ds.ROOT)
    root = parser.parse_args().output
    folder = root/"figures"
    rows, data = read(root)
    performance(folder, rows)
    failures(folder, data)
    grid(folder, data, False)
    grid(folder, data, True)
    features(folder, data)
    selection(folder, data)
