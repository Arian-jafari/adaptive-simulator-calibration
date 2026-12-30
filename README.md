# KAN joint support recovery

CPU implementations of a two-parameter pilot, a stochastic Lotka–Volterra simulator and a first-round dataset generator. The pilot learns a forward model online and uses its prediction error to choose simulations. Stage 2 adds single-round conditional density estimation with CPU PyTorch. BayesSim, EDGE, MODE, CENTRE, posterior-conditioned KAN policies and symbolic rule extraction are future experiments.

## Setup on Linux

Use the Linux system interpreter. Tested on Ubuntu 24.04 with Python 3.12.3, NumPy 1.26.4 and Matplotlib 3.6.3. Check imports first. If missing, the Ubuntu packages are `python3-numpy` and `python3-matplotlib`. The previous dependency pins were NumPy 2.3.5 and Matplotlib 3.10.8. Numerical rankings can vary across versions.

```bash
/usr/bin/python3 -c 'import numpy, matplotlib; print(numpy.__version__, matplotlib.__version__)'
/usr/bin/python3 -m unittest -v
/usr/bin/python3 run_pilot.py --seeds 2 --output results/smoke
```

VS Code defaults to `/usr/bin/python3` with automatic activation disabled. If a previous interpreter selection persists, choose that path in the Python interpreter picker. All scripts run on CPU.

## Experiments

| Command | Result |
|---|---|
| `/usr/bin/python3 -m unittest -v` | 30 checks including Stage 2 when CPU PyTorch is installed |
| `/usr/bin/python3 run_pilot.py --seeds 2` | 96 smoke-test rows in results/pilot-2 |
| `/usr/bin/python3 run_pilot.py --seeds 32` | Full 1,536 rows in results/pilot-32 |
| `/usr/bin/python3 lotka_volterra.py --trajectories 100 --seed 42` | Paths, nine statistics, failures and figure in results/lv |

The pilot writes runs.csv, summary.csv and split.png. The figure is seed 0, split, half start, fourth round. Use --no-plot to skip it. Use --output results/another-name to preserve variants. Both entry points replace their own files on repeat runs. Reference files stay unchanged when running the scripts with their defaults.

The archived notebook in reference/ contains the original analysis, plots and paired bootstrap intervals. It is optional. If you want to execute it, work on a copy in a new directory because its original code writes pilot-results.csv relative to the working directory. Use the Python scripts as the source for changes.

## How to read the output

Each task has a half start (initially a ≥ 0) and a full start (control). Start with 64 queries. Each of four rounds adds 32. KAN, MLP and quadratic regression rank the full grid by predicted fit. They allocate 24 queries to their best 132 cells and eight uniformly across all 2,601 cells. KAN solo omits uniform exploration. KAN equal uses one 11 × 12 box of highest predicted mass. KAN box encloses the top 132 cells. Fixed stays in its original window. Uniform samples the entire grid after initialization.

The reached column is the fraction of negative-side reference posterior mass within one grid cell per axis of a queried negative-side point. It measures search efficiency. Reference values use a known noise law and uniform discrete prior. Only selected noisy observations enter training. Simulation cost excludes reference calculations. Different CPU math libraries can change candidate rankings. The comparison uses the frozen reference; interpret deviations after modifying the experiment accordingly.

## Lotka–Volterra assumptions

[Source paper, sections III–V](https://arxiv.org/abs/2510.26656v4). Figure 3 spans time 0 to 30. We record at intervals of 0.2 including both endpoints, so there are 151 pairs per path. The direct jump process uses separate predator birth, predator death, prey birth and prey death rates. Summary statistics use natural log population variance, lag 1 and 2 autocorrelations normalised by full centered energy, and Pearson cross-correlation. These conventions and the 200,000-event guard are explicit implementation choices. The original authors' code has not been matched.

Read trajectories.npz with numpy.load. Use valid to select successful paths and summaries. Invalid paths can contain -1 sentinels, invalid summary rows contain NaN, and failures.csv records exceptions. Extinction with finite summaries is retained. This script only generates reference trajectories at fixed ground-truth rates. It does not estimate parameters or recreate the paper's results.

## Verify a fresh run

Use a new folder name each time. The audit expects the exact counts and seeds below. It checks unique keys, finite metrics, group means, failure indices and all nine trajectory statistics. It reports deviations from the archived CSV and paired bootstrap intervals in percentage points. Inspect any nonzero differences above rounding tolerance.

```bash
/usr/bin/python3 run_pilot.py --seeds 2 --output results/recheck/pilot-2
/usr/bin/python3 run_pilot.py --seeds 32 --output results/recheck/pilot-32
/usr/bin/python3 lotka_volterra.py --trajectories 100 --seed 42 --output results/recheck/lv
/usr/bin/python3 verify_results.py results/recheck
```

See [the research log](RESEARCH_LOG.md) for the system run, limitations and baseline reproduction plan.

## Stage 1 · First-round LV datasets

[Results and scientific interpretation](RESEARCH_LOG.md#stage-1--first-round-lv-datasets) · [Summary CSV](results/stage1-lv-dataset/metrics/summary.csv) · [Figures](results/stage1-lv-dataset/figures/)

The completed run lives in `results/stage1-lv-dataset/`. Use a fresh output root for replication. The generator refuses to replace an existing run configuration. Run these commands from the project directory in Bash.

```bash
set -eo pipefail
r=results/stage1-lv-recheck
mkdir -p "$r/logs"
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=$(mktemp -d)
/usr/bin/python3 -m unittest -v 2>&1 | tee "$r/logs/tests.log"
/usr/bin/python3 lv_dataset.py --seeds 1 --seed 1000 --target 6 --cap 10 --fixed 10 --workers 5 --output "$r/smoke" | tee "$r/logs/smoke.log"
/usr/bin/python3 lv_dataset.py --seed 0 --seeds 10 --target 100 --cap 125 --fixed 125 --guard 200000 --workers 5 --output "$r" | tee "$r/logs/full.log"
/usr/bin/python3 audit_lv_dataset.py --output "$r/smoke" | tee "$r/logs/smoke_audit.log"
/usr/bin/python3 audit_lv_dataset.py --output "$r" | tee "$r/logs/audit.log"
/usr/bin/python3 plot_lv_dataset.py --output "$r" 2>&1 | tee "$r/logs/plots.log"
```

For the original artifacts run `sha256sum -c results/stage1-lv-dataset/logs/manifest.sha256`. Timing fields and file hashes can differ on a new run. Use normal Python execution because the auditor includes assertions. Reducing workers changes scheduling and timing while preserving indexed random streams.

Each NPZ contains both protocols for one support and master seed. Use the Boolean masks A and B separately. Never concatenate the two subsets as independent observations. All arrays have one row per unique attempt except the shared recording grid `times`.

```python
from lv_dataset import load
data = load("results/stage1-lv-dataset/datasets/Broad-0.npz")
attempted = data["B"]
valid = attempted & data["success"]
print(attempted.sum(), valid.sum(), data["summaries"][valid].shape)
print(data["failure"][attempted & ~valid])
```

- `attempt_id` is unique within a run. `master_seed`, `stream_id`, `support`, `iteration` and configs/run.json identify each draw. Streams are indexed from zero, iteration from one.
- `z` holds four log rates. `rates` holds exp(z). `log_q` is the normalized proposal log density in z. The target prior remains unset for diagnostics.
- `paths` has shape (attempts,151,2) and uses −1 for unrecorded entries. `summaries` has nine columns in the order given in configs/run.json. Invalid summaries are NaN.
- `success`, `failure`, `error`, `seconds` and `events` record validity, category, exception text, elapsed attempt time including summaries and event count (−1 if unavailable). Extinction flags `predator_extinct` and `prey_extinct` use 1 for observed extinction, 0 for survival through the horizon, −1 for unknown.
- `metrics/seeds.csv` and `summary.csv` cover both budgets. Fixed-budget diagnostics include costs, features, selection and guard CSV files. Plots A–B compare protocols, C–G use B or the common boxes. These are first-round diagnostics only. Figure 5 of the paper requires sequential inference.

## Stage 2 · Single-round MDNN

[Complete scientific report](results/stage2-mdnn/REPORT.md) · [All metrics](results/stage2-mdnn/metrics/summary.csv) · [Figures](results/stage2-mdnn/figures/) · [Experiment configuration](results/stage2-mdnn/configs/run.json)

The project-local CPU PyTorch installation is already present on this machine. The density module finds it in `vendor/`. The earlier standalone experiments do not depend on PyTorch. The full test suite and Stage 2 require it. On a fresh Ubuntu machine with the same system NumPy, SciPy and Matplotlib, install the pinned dependencies once using Ubuntu's pip wheel and the official PyTorch CPU index. Run from the project root.

```bash
PYTHONPATH=/usr/share/python-wheels/pip-24.0-py3-none-any.whl /usr/bin/python3 -m pip install --disable-pip-version-check --no-cache-dir --target vendor --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu -r requirements-mdnn.txt
```

The driver checks all prior files, runs tests and synthetic validation, inspects the Stage 1 data, runs a smoke fit and two short CPU benchmarks, then trains five support jobs, evaluates them, generates figures and audits the outputs. This requires the existing Stage 1 NPZ files. It does not regenerate them.

```bash
/usr/bin/python3 -m unittest -v
MDNN_ROOT=results/stage2-mdnn-recheck MDNN_THREADS=1 bash reproduce_mdnn.sh
```

Use a fresh root per configuration. To resume an interrupted run, repeat the same command with unchanged code and configuration. The fit routine reuses completed model files with JSON metadata. Interrupted fits restart from epoch one. The evaluator reuses stored reference and predictive attempts and recalculates derived measurements. Timing and process memory may change. Replication reports automatically include numeric tables. The original interpretation and benchmark conclusions are specific to the recorded run.

For an audit alone, use `/usr/bin/python3 audit_mdnn.py` from the root. This replays 345 diagnostic simulations without adding data. To reduce CPU concurrency, execute `/usr/bin/python3 lv_mdnn.py train` instead of the background training loop in the driver, retaining the same exported root. See [reproduce_mdnn.sh](reproduce_mdnn.sh) for the exact stage commands. The driver assumes one CPU thread per job by default.

## Stage 3 · Joint simulation search

[Experiment report](results/stage3-joint-recovery/REPORT.md) · [Round measurements](results/stage3-joint-recovery/runs.csv) · [Paired comparisons](results/stage3-joint-recovery/paired.csv) · [Figures](results/stage3-joint-recovery/figures/)

This experiment searches for log-rate vectors matching a fresh trajectory. It uses the existing CPU PyTorch installation, the stochastic LV simulator, and only successful Protocol B summaries from Broad seeds 0–5 for the frozen scaler. It does not fit a posterior. The MDNN is never trained or evaluated by this search. The Stage 0 hinge network remains independent.

Run from the project directory. For a new experiment use a fresh output path. Repeat the same commands with the same settings to resume completed rounds. Keep the smoke and main runs in distinct directories.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MDNN_THREADS=1
export MPLCONFIGDIR=$(mktemp -d)
r=results/stage3-joint-recheck
mkdir -p "$r/logs"
/usr/bin/python3 -m unittest -v test_joint_recovery
/usr/bin/python3 run_joint_recovery.py --smoke --output "$r/smoke" | tee "$r/logs/smoke.log"
/usr/bin/python3 run_joint_recovery.py --output "$r" --workers 7 | tee "$r/logs/full.log"
/usr/bin/python3 evaluate_joint_recovery.py --output "$r/smoke"
/usr/bin/python3 evaluate_joint_recovery.py --output "$r"
/usr/bin/python3 check_joint_structure.py --output "$r"
/usr/bin/python3 plot_joint_recovery.py --output "$r"
```

Use `--settings file.json` to override fields of `kan_model.Settings`. For example, `{"intervals": 7, "patience": 25}` defines a separate variant. The recorded main run uses the defaults. The first round is stored once at `refR-seedS/Fixed-1.npz`. Later files are named by method and round. Each NPZ has search vectors, summary vectors, paths, success flags, failure categories, event counts, elapsed times and observed distances. The `eval_` fields hold 25 independent reruns of the current top five, ordered by parameter rank then replicate. Invalid discrepancies are NaN.

For MLP and KAN, rows 0–99 are the focused sample and 100–124 are matched global scouts. `prediction` and `scores` are in log1p discrepancy units. Use `numpy.expm1` for comparison with `d`. `region` stores the 1,000 retained four-dimensional candidates in rank order. `edge` holds first-layer KAN contributions on 201 evenly spaced log-rate values from −6 through 4. No ground-truth coordinates enter training.

`runs.csv` records each run by round. The two grouping levels are in `references.csv` and `summary.csv`. Reference SD uses the five seed-averaged scores. Within-reference SD is the root mean square of the five seed SDs. `paired.csv` reports KAN minus each control for every reference. Runtime charges each method for its own full budget including the shared round. The wall clock for the parallel run is recorded separately.

`check_joint_structure.py` refits each final KAN deterministically, verifies the 1,000 original candidate vectors and scores, and estimates the share of predicted log-discrepancy variance attributable to interactions. It uses Jansen first-order indices on two fresh 20,000-point uniform pools. The interaction estimate is one minus their sum, with no clipping of Monte Carlo estimates. It also independently permutes the coordinates of the final candidate set, retaining all four marginal distributions, and records the fraction still meeting the original score threshold. These are score diagnostics only. They require no extra simulator calls.

## Stage 4 · Common-history geometry ablation

The ablation uses the saved Stage 3 search histories from `results/my-full-run` and the existing Broad summary scaler. Five alternatives are evaluated from each frozen history. Use the same CPU dependencies as Stage 3. Run from the project directory.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MDNN_THREADS=1
export MPLCONFIGDIR=$(mktemp -d)
out=results/stage4-geometry-recheck
mkdir -p "$out/logs"
/usr/bin/python3 geometry_ablation.py --smoke --workers 1 --output "$out/smoke"
/usr/bin/python3 geometry_ablation.py --workers 7 --output "$out"
/usr/bin/python3 analyze_geometry.py --output "$out"
/usr/bin/python3 plot_geometry.py --output "$out"
```

The runner writes one compressed NPZ per history using atomic replacement. It checks hashes of the source histories and simulation/model code on resume. Repeat with the same output path and unchanged configuration to continue completed work. Each main run contains 105 histories, 525 proposal batches and 52,500 new simulator attempts. The smoke run replays the first history with the same seed and is excluded from all main aggregates. The stored simulation arrays have shape (5,100,...) in the strategy order recorded in config.json. The two selected clouds, permuted cloud, proposal indices, percentile bounds, covariance, prediction values, simulator diagnostics and timing arrays accompany the outcomes.

The metrics summarize the fresh proposal batches. Discrepancy is conditional on valid simulations. Improvement probabilities use all 100 attempts as their denominator. Reference-level paired comparisons average the 21 histories within each of five reference trajectories. See the [experiment report](results/stage4-geometry-ablation/REPORT.md) and [raw metrics](results/stage4-geometry-ablation/runs.csv).

## Stage 5 · Adaptive weighted KAN sampling

Stage 5 reuses the 105 frozen Stage 4 histories and deterministic 20,000-point pools. One KAN is fit per history and its original-scale log1p predictions are converted to stable `softmax(-beta * prediction)` weights. Binary search selects beta for ESS targets 4,000, 1,000 and 200. Each variant draws 100 candidates with replacement. Stage 4 KAN Joint and Gaussian outcomes are reused for paired comparisons.

```bash
/usr/bin/python3 weighted_sampling.py --smoke --workers 1 --output results/stage5-weighted-sampling/smoke
/usr/bin/python3 weighted_sampling.py --workers 7 --output results/stage5-weighted-sampling
/usr/bin/python3 analyze_weighted.py --output results/stage5-weighted-sampling
```

See the [Stage 5 report](results/stage5-weighted-sampling/REPORT.md), [raw metrics](results/stage5-weighted-sampling/runs.csv) and [paired comparisons](results/stage5-weighted-sampling/paired.csv). Sampling is with replacement, so duplicate rate is reported explicitly. This remains a predictive proposal comparison, not posterior inference.
