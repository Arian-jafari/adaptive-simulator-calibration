"""Diagnostic plots. No graphical desktop required."""

from pilot import N, grid, axis, run
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def show_case(seed=0, task="split", window="half", round_number=4):
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True)
    for ax, method in zip(axes.flat, ["KAN", "KAN box", "MLP", "Quadratic"]):
        outcome, p, trace, start, d2 = run(task, window, method, seed, True)
        ids, points = trace[round_number - 1]
        mask = np.zeros(N * N)
        mask[ids] = 1
        ax.imshow(
            mask.reshape(N, N),
            origin="lower",
            extent=[-1.02, 1.02, -1.02, 1.02],
            cmap=ListedColormap(["white", "#a2e0d6"]),
            vmin=0,
            vmax=1,
            interpolation="nearest",
            aspect="auto",
        )
        ax.contour(
            axis, axis, d2.reshape(N, N), levels=[4], colors=["#163851"], linewidths=1.7
        )
        ax.scatter(*grid[start].T, s=6, c="#949da8", alpha=0.6)
        ax.scatter(*grid[points].T, s=14, c="#b94415", alpha=0.86)
        ax.axvline(0, ls=":", c="#606875", lw=0.8)
        ax.set(
            xlim=(-1, 1),
            ylim=(-1, 1),
            xticks=[-1, -0.5, 0, 0.5, 1],
            yticks=[-1, -0.5, 0, 0.5, 1],
        )
        ax.set_title(
            method + "   |   %.0f%% reference mass" % (100 * p[ids].sum()),
            fontsize=11,
            loc="left",
        )
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Parameter a")
    for ax in axes[:, 0]:
        ax.set_ylabel("Parameter b")
    fig.suptitle(
        f"{task.capitalize()} task, {window} start   /   seed {seed}, batch {round_number}",
        fontsize=15,
        y=0.98,
    )
    fig.legend(
        handles=[
            Patch(color="#a2e0d6", label="Focused region"),
            Line2D([], [], color="#163851", label="Useful region boundary"),
            Line2D(
                [], [], ls="", marker="o", ms=4, color="#949da8", label="Initial draws"
            ),
            Line2D(
                [], [], ls="", marker="o", ms=5, color="#b94415", label="Next 32 draws"
            ),
        ],
        ncol=4,
        loc="lower center",
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    return fig
