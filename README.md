# Adaptive simulator calibration

**How should we spend a limited simulation budget when the initial parameter range excludes the true rates?**

This CPU research project compares ways to choose the next simulations for a stochastic Lotka–Volterra model. Given one observed predator–prey trajectory, each method searches for four reaction rates that produce similar dynamics. We also test whether the selected rates predict trajectories from new initial populations.

The experiments vary the starting range, the model used to predict simulation error, and the way candidates are sampled. The comparisons include uniform search, Gaussian processes (GPs), multilayer perceptrons (MLPs), Kolmogorov–Arnold networks (KANs), and methods that adapt a parameter box or a joint candidate density.

[Quick start](#quick-start) · [Benchmark](#benchmark) · [Results](#results) · [Run the experiments](#run-the-experiments) · [Research log](RESEARCH_LOG.md)

## Quick start

Run commands from the repository root on Linux. The tested environment uses Ubuntu 24.04, system Python 3.12.3, NumPy 1.26.4, SciPy 1.11.4 and Matplotlib 3.6.3. On Ubuntu, the corresponding packages are `python3-numpy`, `python3-scipy` and `python3-matplotlib`.

The two-parameter pilot and the standalone simulator need only NumPy and Matplotlib. Both write to `results/` and replace their own output files on repeat runs.

```bash
/usr/bin/python3 run_pilot.py --seeds 2 --output results/smoke
/usr/bin/python3 lotka_volterra.py --trajectories 100 --seed 42 --output results/lv
```

The pilot writes 96 runs to `runs.csv`, group means to `summary.csv` and a search plot to `split.png`. The simulator writes `trajectories.npz` and `failures.csv`. Use the `valid` mask to select paths with finite summaries.

### CPU PyTorch and tests

The full test suite and neural models need CPU PyTorch. The project can load it from `vendor/`. On Ubuntu 24.04 with the system pip wheel, install the pinned packages once from the project root.

```bash
PYTHONPATH=/usr/share/python-wheels/pip-24.0-py3-none-any.whl /usr/bin/python3 -m pip install --disable-pip-version-check --no-cache-dir --target vendor --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu -r requirements-mdnn.txt
/usr/bin/python3 -m unittest -v
```

## Benchmark

[lotka_volterra.py](lotka_volterra.py) simulates a continuous-time Markov jump process. With predator count $x$ and prey count $y$, the four event rates are $axy$, $bx$, $cy$ and $dxy$ for predator birth, predator death, prey birth and prey death. The standard case uses rates $(0.01, 0.5, 1, 0.01)$ and starts at $(50, 100)$. Each path records 151 pairs from time 0 to 30 at intervals of 0.2.

Search uses natural log rates. The standard misspecified box is $[-3,2] \times [-5,-1.5] \times [-5,2] \times [-5,2]$. It excludes both true predator rates. The global search domain $[-6,4]^4$ contains all four true log rates. Stage 8 also tests an inclusive box and a milder misspecification with the same widths across three fixed physical systems.

### How calibration works

1. **Measure discrepancy.** Summarize each path by two means, two log variances, lag-1 and lag-2 autocorrelations for each population, and cross-correlation. Apply `log1p` to the means. Divide each difference from the observed summaries by its frozen standard deviation, then take the Euclidean norm $d$.
2. **Choose simulations.** In Stages 8–9 and 17, methods share 125 initial attempts and get four more batches of 125. The weighted methods fit a model to $\log(1+d)$ on successful runs. They score 20,000 candidates and sample 100 with replacement using weights proportional to $\exp(-\beta \hat{s})$, where $\hat{s}$ is the predicted score. They tune $\beta$ for an effective sample size of 200 and add 25 independent global draws.
3. **Evaluate independently.** Rerun the five best distinct settings ten times each. Report the mean discrepancy over successful reruns alongside the failure rate. The search budget of 625 attempts excludes these 50 reruns, offline scaling, reference generation and held-out evaluation.

Failed attempts consume budget. The simulator has a 200,000-event limit. Extinction can still yield a valid trajectory when all summaries are finite. Adaptive methods use observed summaries and simulation history. True rates enter reference generation, error measurements and the oracle control.

The discrepancy models support parameter search. Their sampling weights describe the next proposal. Stage 2 separately studies conditional density estimation, and Stage 16 includes approximate posterior draws. The local EDGE variants and the Lotka–Volterra conventions are documented in the [implementation audit](CODE_REVIEW_AND_EDGE_AUDIT.md) and [Stage 14 protocol](stage14_protocol.md). The benchmark draws on [Kamaras, Innes and Ramamoorthy, sections III–V](https://arxiv.org/abs/2510.26656v4).

## Results

**A closer fit to the calibration trajectory can come with worse predictions at new initial populations.** In Stage 17, GP-Adaptive improved predictive discrepancy over GP-Weighted1 on eight of nine reference trajectories. Its ensemble energy distance was higher on all nine.

The table reports means for the original misspecified box across three fixed systems, three reference trajectories per system and two search seeds per reference. Lower values are better. The paired comparisons average seeds within each reference.

| Method | Predictive discrepancy | Search failures | Held-out energy, single | Held-out energy, ensemble |
| --- | ---: | ---: | ---: | ---: |
| GP-Weighted1 | 0.800 | 5.08% | 0.181 | 0.108 |
| KAN-Weighted1 | 0.939 | 8.52% | 0.178 | 0.097 |
| GP-LCB | 0.881 | 5.65% | 0.183 | 0.114 |
| GP-Adaptive | 0.666 | 2.36% | 0.207 | 0.165 |
| KAN-Adaptive | 1.020 | 6.83% | 0.225 | 0.190 |
| KDE-Direct | 1.744 | 5.16% | 0.279 | 0.148 |

GP-Adaptive and KAN-Adaptive draw 30%, 50%, 60% and 70% of successive candidate pools from a joint kernel density estimate (KDE) fitted to promising settings. The rest of each pool is uniform. KDE-Direct samples the mixed pool without surrogate scoring. GP-LCB ranks candidates by a lower confidence bound.

For the held-out test, each method validates 24 distinct settings with five fresh runs each. It ranks them by mean $d/(1+d)$, assigning a loss of 1 to failures. The best setting and an equal mixture of the top 12 each get 48 simulations at each of eight new initial populations. Energy distance compares the resulting path distributions with independent target simulations. It uses bounded population values $p/(100+p)$ and a separate failure coordinate.

These are exploratory results for the tested systems. The generated tables are `search-summary.csv`, `summary.csv`, `search-paired.csv` and `paired.csv` under `results/stage17-adaptive-original/`.

## Run the experiments

A fresh clone includes the [archived pilot](reference/) and source code. Git ignores `results/` and `vendor/`. Some scripts read specific paths under `results/`, so use the paths below for dependencies. Use fresh output directories for variants and keep code and settings fixed when resuming. CPU libraries can affect numerical rankings.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MDNN_THREADS=1
```

## Stage 1 · First-round LV datasets

Generate the five boxes with seeds 0–9. The next stages expect this exact dataset directory. The generator refuses to replace an existing configuration.

```bash
/usr/bin/python3 lv_dataset.py --seed 0 --seeds 10 --target 100 --cap 125 --fixed 125 --guard 200000 --workers 5 --output results/stage1-lv-dataset
/usr/bin/python3 audit_lv_dataset.py --output results/stage1-lv-dataset
/usr/bin/python3 plot_lv_dataset.py --output results/stage1-lv-dataset
```

Each NPZ contains one support and seed. Protocol A stops at 100 successes or 125 attempts. Protocol B uses all 125 attempts. The masks select overlapping prefixes of the same indexed draws. For a small independent check, use `--seed 1000 --seeds 1 --target 6 --cap 10 --fixed 10 --output results/lv-smoke` and audit that directory.

```python
from lv_dataset import load
data = load("results/stage1-lv-dataset/datasets/Broad-0.npz")
attempted = data["B"]
valid = attempted & data["success"]
print(attempted.sum(), valid.sum(), data["summaries"][valid].shape)
print(data["failure"][attempted & ~valid])
```

- `attempt_id` is unique within a run. `master_seed`, `stream_id`, `support`, `iteration` and `configs/run.json` identify each draw. Streams are indexed from zero, iteration from one.
- `z` holds four log rates. `rates` holds exp(z). `log_q` is the normalized proposal log density in z. The target prior remains unset for diagnostics.
- `paths` has shape (attempts,151,2) and uses −1 for unrecorded entries. `summaries` has nine columns in the order given in `configs/run.json`. Invalid summaries are NaN.
- `success`, `failure`, `error`, `seconds` and `events` describe each attempt. The two extinction flags use 1 for observed extinction, 0 for survival and −1 for unknown.

## Stage 2 · Single-round MDNN

The optional mixture density neural network (MDNN) fits a conditional Gaussian mixture to successful Protocol B simulations. It uses seeds 0–5 for training, 6–7 for validation and 8–9 for testing. The driver runs synthetic checks, benchmarks, training, evaluation and audits. It reads Stage 1 directly.

```bash
MDNN_ROOT=results/stage2-mdnn-recheck MDNN_THREADS=1 bash reproduce_mdnn.sh
```

See [the driver](reproduce_mdnn.sh) for the individual commands. It trains five supports concurrently. To train one at a time, replace the background loop with sequential calls to `/usr/bin/python3 lv_mdnn.py train SUPPORT` in the same environment.

## Stage 3 · Joint simulation search

The frozen scaler uses successful Broad Protocol B summaries from seeds 0–5. To try sequential calibration after Stage 1, generate the scaler and run the Stage 7 smoke test. The full Stage 3 run below also generates the scaler.

```bash
/usr/bin/python3 - <<'PY'
from pathlib import Path
import numpy as np
from run_joint_recovery import scaler

path = Path("results/my-full-run/scaler.npz")
if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    center, scale = scaler()
    np.savez(path, center=center, scale=scale)
PY
/usr/bin/python3 run_stage7.py --smoke --output results/stage7-smoke
```

The smoke test uses one reference, one seed and three rounds. For the full Stage 3 comparison, use five references, three seeds and five rounds. Stages 4–6 and the standalone EDGE scripts need the full histories under `results/my-full-run/`.

```bash
/usr/bin/python3 run_joint_recovery.py --output results/my-full-run --workers 7
/usr/bin/python3 evaluate_joint_recovery.py --output results/my-full-run
/usr/bin/python3 check_joint_structure.py --output results/my-full-run
/usr/bin/python3 plot_joint_recovery.py --output results/my-full-run
```

Use `--settings file.json` to override fields of `kan_model.Settings`. For example, `{"intervals": 7, "patience": 25}` defines a separate variant. The recorded main run uses the defaults. The first round is stored once at `refR-seedS/Fixed-1.npz`. Later files are named by method and round. Each NPZ has search vectors, summary vectors, paths, success flags, failure categories, event counts, elapsed times and observed distances. The `eval_` fields hold 25 independent reruns of the current top five, ordered by parameter rank then replicate. Invalid discrepancies are NaN.

For MLP and KAN, rows 0–99 are the focused sample and 100–124 are matched global scouts. `prediction` and `scores` are in log1p discrepancy units. Use `numpy.expm1` for comparison with `d`. `region` stores the 1,000 retained four-dimensional candidates in rank order. `edge` holds first-layer KAN contributions on 201 evenly spaced log-rate values from −6 through 4. No ground-truth coordinates enter training.

The evaluator writes `runs.csv`, `references.csv`, `summary.csv` and `paired.csv`. The structure check refits the final KAN and tests how much the scores depend on interactions by permuting the candidate coordinates and estimating first-order sensitivity indices.

The standalone [EDGE-inspired search](run_edge.py) uses a coordinate-wise box update. The [corrected variant](run_edge_corrected.py) adds global exploration and importance weighting. Stage 7 uses the latter implementation directly. See the [audit](CODE_REVIEW_AND_EDGE_AUDIT.md) for limitations of the original comparison.

## Stages 4–6 · Controlled proposal comparisons

These experiments replay 105 histories from Stage 3. Stage 4 compares joint candidates, independent coordinate permutations, a rectangle, a correlated Gaussian and an MLP proposal. Stage 5 varies the concentration of KAN weights. Stage 6 tests top-k selection, weighting, replacement and the choice of surrogate.

```bash
/usr/bin/python3 geometry_ablation.py --workers 7 --output results/stage4-geometry-ablation
/usr/bin/python3 analyze_geometry.py --output results/stage4-geometry-ablation
/usr/bin/python3 plot_geometry.py --output results/stage4-geometry-ablation
/usr/bin/python3 weighted_sampling.py --workers 7 --output results/stage5-weighted-sampling
/usr/bin/python3 analyze_weighted.py --output results/stage5-weighted-sampling
/usr/bin/python3 stage6_controlled.py --workers 7 --output results/stage6-controlled-ablation
```

Stage 5 analysis reads Stage 4's `runs.csv` at the path above. Each proposal gets 100 fresh attempts per history. Stage 5 targets effective sample sizes of 4,000, 1,000 and 200. The [research log](RESEARCH_LOG.md) gives the paired comparisons and timing.

## Stages 7–9 and 17 · Sequential calibration and held-out predictions

With the frozen scaler in place, run Stages 8 and 9 before Stage 17. Stage 7 supplies shared code and can also run independently with `--full`. Stage 8 generates the complete set of initial batches and baseline histories. Stage 9 adds GP-Weighted1 and GP-LCB using those same batches.

```bash
/usr/bin/python3 run_stage8.py --workers 7
/usr/bin/python3 run_stage9.py --workers 4
/usr/bin/python3 run_stage17.py --check
/usr/bin/python3 run_stage17.py --workers 6
```

Stage 8 uses master seed 8120900. Stage 17 checks the shared initial data and reuses the saved GP-Weighted1, KAN-Weighted1 and GP-LCB baselines. Its default run covers the original box. Use `--all-boxes` to include the other two, or `--search-only` to stop after the search comparison. The `--check` option validates inputs and reports the number of new simulation calls.

### Other experiments

| Stage | Entry point | Inputs and purpose |
| --- | --- | --- |
| 10 | [run_stage10.py](run_stage10.py) | Analyze Stages 8–9 offline. Test whether initial-batch diagnostics predict which GP policy will perform better. |
| 11 | [run_stage11.py](run_stage11.py) | Use the scaler and paired synthetic systems to study whether an initial box contains the truth. |
| 12 | [run_stage12.py](run_stage12.py) | Use Stage 11 batches to compare staying inside the box with sampling beyond its faces. |
| 13 | [run_stage13.py](run_stage13.py) | Compare fixed, scheduled and feedback-driven GP policies using the scaler. |
| 14 | [run_stage14.py](run_stage14.py) | Use the scaler for a ten-round comparison with 20 new references. Follow the [protocol](stage14_protocol.md) for commands, trajectory losses and analysis. |
| 15 | [run_stage15.py](run_stage15.py) | Use full Stages 8–9 to select one setting per method and test it at eight new initial populations. |
| 16 | [run_stage16_bolfi.py](run_stage16_bolfi.py) | Use full Stages 8, 9 and 15 for a paper-based BOLFI implementation. The default uses the broad domain and batches of 125. |

For Stage 16, run Stage 15 with its default all-box design. Both scripts support `--check`. The Stage 17 ensemble experiment uses the Stage 15 evaluation code and generates its own targets.

## Two-parameter pilot and reference audit

The pilot uses a degree-one spline KAN as a forward emulator. Each task has a half start (initially `a ≥ 0`) and a full start (control). Start with 64 queries. Each of four rounds adds 32. KAN, MLP and quadratic regression rank the full grid by predicted fit. They allocate 24 queries to their best 132 cells and eight uniformly across all 2,601 cells. KAN solo omits uniform exploration. KAN equal uses one 11 × 12 box of highest predicted mass. KAN box encloses the top 132 cells. Fixed stays in its original window. Uniform samples the entire grid after initialization.

The `reached` column is the fraction of negative-side reference posterior mass within one grid cell per axis of a queried negative-side point. It measures search efficiency. Reference values use a known noise law and uniform discrete prior. Only selected noisy observations enter training. Simulation cost excludes reference calculations. Different CPU math libraries can change candidate rankings. The comparison uses the frozen reference; interpret deviations after modifying the experiment accordingly.

Use a new folder name each time. The audit expects the exact counts and seeds below. It checks unique keys, finite metrics, group means, failure indices and all nine trajectory statistics. It reports deviations from the archived CSV and paired bootstrap intervals in percentage points. Inspect any nonzero differences above rounding tolerance.

```bash
/usr/bin/python3 run_pilot.py --seeds 2 --output results/recheck/pilot-2
/usr/bin/python3 run_pilot.py --seeds 32 --output results/recheck/pilot-32
/usr/bin/python3 lotka_volterra.py --trajectories 100 --seed 42 --output results/recheck/lv
/usr/bin/python3 verify_results.py results/recheck
```

The archived notebook in `reference/` contains the original analysis, plots and paired bootstrap intervals. It is optional. If you want to execute it, work on a copy in a new directory because its original code writes `pilot-results.csv` relative to the working directory. Use the Python scripts as the source for changes.
