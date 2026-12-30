# KAN-Based Joint Support Recovery under Misspecification in Simulation-Based Inference

## 2026-12-22 · CPU verification

The first objective is to reproduce the exploratory pilot and check the stochastic simulator. The paper's inverse model and adaptive baselines remain future work.

Ubuntu 24.04.2, Intel i7-12700H, system `/usr/bin/python3` 3.12.3, NumPy 1.26.4, Matplotlib 3.6.3. SciPy 1.11.4 is available. PyTorch was absent from system package metadata and is unnecessary here. No installs. The archived notebook reports NumPy 2.3.5 and Matplotlib 3.10.8. Requirements now allow the tested system versions. The existing environment directory was left untouched. Matplotlib used a temporary writable cache. No changes to experiment code, seeds, tuning or metrics.

Reproduce with the README verification commands substituting `results/system-check` for `results/recheck`. Shell timing logs include startup and plotting. The output folder also contains hashes of sources and reference files. Seven existing tests passed. Both networks passed coordinate-wise finite differences for half the mean squared vector norm. The KAN has 200 parameters and the MLP 202. Each fit uses 160 Adam steps, with respective starting learning rates 0.008 and 0.02 and a fivefold reduction after step 128.

### Interpretation and audit

- A seed defines a deliberately negative-side truth snapped to a grid and an observation. The fixed uniform grid prior gives mass proportional to exp(−d²/2), where d² sums squared residuals divided by their respective noise variances. The evaluator enumerates all cells. The proposer only receives the observation, queried training examples and known noise scales. No evidence of ground-truth leakage was found.
- Each run allocates 64 initial queries and four batches of 32. Initial locations and indexed noise match within each task, window and seed. Most learned methods use eight global draws each round. The 192 locations are a nominal query budget. The implementation looks up noisy outputs lazily, so the final 32 never enter a fit and the two passive controls need no noisy training outputs. The exhaustive evaluator and figure reruns are separate work included in elapsed time.
- Reached sums the reference probability of negative-side cells within one grid step per coordinate of any negative-side draw, divided by all negative-side probability. Repeats count once. A full start measures a control region. This measures search efficiency. It cannot establish posterior calibration or distinguish modes just from hits on opposite sides.
- The final region is chosen after 160 queries. Its mass is distinct from coverage after 192. In the seed-0 Split plot the KAN covers two narrow branches (87% total mass), while its enclosing box includes much intervening space (98%). MLP and quadratic cover 88% and 89%. The equal-area control fixes aspect ratio. Later training data differ across policies, so geometry alone is not isolated.
- The original CSV comparison silently ignores unmatched keys and can overwrite duplicate reference keys. The new audit checks keys and finite values independently. The test called test_prior checks normalized posterior weights. Neither that test nor the finite differences establish statistical calibration. Exploratory intervals reuse the notebook protocol of 10,000 paired seed resamples with seed 213, percentile endpoints, no multiplicity or tuning correction. The smoke run is a subset.

### Verified outcomes

| Run | Wall seconds | User + system CPU seconds | Result |
|---|---:|---:|---|
| Unit suite | 0.603 | 0.598 | 7/7 |
| Seeds 0–1 | 14.128 | 14.068 | 96 unique rows, max absolute deviation 2.22e−16 |
| Seeds 0–31 | 160.265 | 159.746 | 1536 unique rows, max absolute deviation 4.44e−16 |
| LV seed 42 | 2.664 | 2.657 | 99 valid of 100 attempted |

All nine pilot metrics checked. Summary means recomputed across all 48 groups in both runs. Both Split PNGs have identical hashes, as expected for a fixed example. SHA-256 checks passed for the original reference CSV and notebook. No pilot run failed. The full pilot allocated 294,912 queries across methods. See [audit output](results/system-check/audit.log) for full-start comparisons and additional statistics.

| Half-start reached | Split | Curved | Wave |
|---|---:|---:|---:|
| Fixed | 0% | 0% | 0% |
| Uniform | 35.0% | 37.6% | 37.5% |
| Quadratic | 93.0% | 92.5% | 35.9% |
| MLP | 78.1% | 86.9% | 73.5% |
| KAN | 86.4% | 88.5% | 77.3% |
| KAN box | 49.8% | 61.0% | 39.9% |
| KAN equal | 70.8% | 59.0% | 45.5% |
| KAN solo | 19.4% | 88.8% | 30.0% |

KAN minus MLP in percentage points with exploratory 95% intervals was 8.29 [1.65, 15.72], 1.54 [−0.76, 3.76] and 3.81 [−2.96, 12.17] in table order. The two quadratic tasks favor the correctly specified regression family. The equal-area rectangle loses to KAN on all three tasks. Global exploration particularly helps Split and Wave.

### LV checks

The direct jump process uses propensities (aXY, bX, cY, dXY) for changes (+1,0), (−1,0), (0,+1), (0,−1). Waiting times have mean reciprocal total propensity. No rate or reaction error found. Initial populations (50,100), rates (0.01,0.5,1,0.01), 151 samples including both endpoints over [0,30]. Independent NumPy recomputation confirmed all valid summaries to absolute tolerance 1e−12. Log variances use divisor 151. Lagged products use full centered energy. The cross statistic is Pearson correlation.

All stored arrays matched the earlier results/lv run including NaNs. Zero-based attempt 75 hit the 200,000-event guard. It remains in the denominator with missing summaries. Among 99 valid paths, 25 reached zero predators and 46 zero prey at recorded times. These counts overlap. The first three plotted paths show prey peaks preceding predator peaks and a pronounced population collapse in the third. The mean of each summary across valid paths, in file order, was (91.04188, 44.19781, 8.45612, 7.74685, 0.97941, 0.97235, 0.93594, 0.91618, 0.09614).

Raw Euclidean distances between the first valid trajectory and the other 98 had minimum 408.03 and median 1013.56. Even the smallest gives exp(−L) below 1e−177. Figure 6 shows appreciable scores. The published description leaves scaling or aggregation unresolved. Seek author code or clarification before claiming numerical reproduction. Retain raw losses and label any normalized alternative explicitly.

## Baseline reproduction plan

Read [Kamaras, Innes and Ramamoorthy, v4](https://arxiv.org/pdf/2510.26656v4), including Algorithms 1–4 and Appendices A–C. The main LV benchmark uses discrete jumps. Appendix A changes to a noisy ODE with different rates, initial conditions and APT. Appendix B studies heuristic sensitivity and feasibility. Appendix C uses M/G/1. The robot study uses different summaries and training settings. Keep these protocols separate.

### First implement a logged dataset generator

Work in z = ln θ. Draw uniformly in log coordinates, exponentiating only in the simulator. This implies density proportional to the reciprocal product of rates in physical coordinates within the box. Section III gives these initial sampling domains.

| Setting | Log-rate bounds |
|---|---|
| OK | [−5, 2]⁴ |
| Misspecified | [−3, 2] × [−5, −1.5] × [−5, 2]² |
| Broad | [−6, 4]⁴ |
| Broader | [−6, 5]⁴ |
| Broadest | [−7, 7]⁴ |

Figure 4 labels the third column **Broader**. Figure 5 compares all five. Section V uses Broad as Φ. Do not silently truncate the wider Figure 5 controls to Φ. Test membership of the reference log rates only in evaluation tests. Generate observations on separate streams. Share initial draws among strategies with the same start, and use matched unit-cube draws across different boxes.

The text asks for 100 additions per round but caps attempts at 125. Proposed reconstruction stops at 100 successes or 125 attempts and retains short batches. Record seed lineage, round, attempt, proposal parameters and log density, z, status, error, cost, path and nine summaries when available. Separate numerical failures from extinctions and undefined summaries. Test replay, failure exhaustion, bounds, shapes, missing values and zero variance. Compare methods at matched attempt counts as a separate analysis. The event cutoff is local and must be sensitivity-tested. Discarding failures can change the estimand when success depends on z.

### Density estimation and proposal correction

Section III-B specifies three 1024-unit dense layers, four full-covariance Gaussians, Adam at 1e−5, batch 100, 1000 epochs and ten rounds with accumulated data. Use nine inputs and 60 raw outputs (four logits, sixteen means, forty lower-triangular entries). Positive Cholesky diagonals ensure positive definite covariances. Minimize negative log mixture density using triangular solves and log-sum-exp. Test against known densities, sample moments and held-out log scores before sequential inference. Activation, scaling, covariance floor and warm starts need documented choices. Benchmark CPU cost before the full schedule.

Equation 1 assumes training under one proposal g. For a fixed target π and proposal-conditioned estimate q, the corrected density is proportional to q(z|x)π(z)/g(z) wherever g is positive. Algorithm 1 changes the reference prior and pools data. Its line 15 cannot be assumed to correct pooled samples for a fixed target. Keep any literal reconstruction separately labelled. For fixed counts with known normalized proposals and complete data the pooled design density is Σ nᵢgᵢ/Σ nᵢ. Adaptive stopping, clipping and success filtering complicate that argument. Clipping creates probability on boundaries. A corrected density need not remain a four-Gaussian mixture.

For a separate controlled study, propose π uniform on Φ and give every round positive coverage via a common broad exploration component. With fixed attempts and normalized gᵢ, weighting each valid training loss by π/gᵢ targets the joint distribution of parameters and valid outputs under π. This treats invalid attempts as a distinct failure outcome. It does not recover unobserved uncensored trajectories. Monitor weight concentration and validate on an analytic example. This changes the paper protocol. A strictly restricted first proposal alone cannot identify the posterior outside its box by reweighting.

### Support updates and evaluation

- EDGE expands each side by 20% of the current width if marginal edge probability exceeds 0.005. The prose calls δ = 0.1 a fraction but Algorithm 2 adds δ directly. Compare fractional and absolute bands and document how tails are handled.
- MODE skips the first update. Sum component weights moving outward by more than 0.01 within normalized boundary proximity 0.4. Expand by 20% if weight exceeds 0.05. Component indices can permute. Compare literal index tracking with explicitly matched components.
- CENTRE slides a fixed-width box to the mixture mean, translating it back inside Φ as needed. EDGE and MODE saturate at Φ. Test both sides and all four coordinates.
- Figure 4 needs samples, bounds, cumulative means, posterior projections and weighted mean histories. Figure 5 needs attempts, success rates and cumulative failures. Figures 6–7 compare OK, misspecified, Broad and the three adaptive methods over ten rounds. Use 20 posterior draws per round for evaluation only, with separate predictive simulation costs. Record per-coordinate absolute log-rate errors and trajectory Euclidean distances. Preserve individual losses so mean exp(−L) and exp(−mean L) can be distinguished. Report final raw means and standard deviations over draws separately from uncertainty across independent runs. Verify trajectory scaling before comparing plotted values.

## Stage 1 · First-round LV datasets

2026-12-22. [Reproduction commands and data dictionary](README.md#stage-1--first-round-lv-datasets) · [Configuration](results/stage1-lv-dataset/configs/run.json) · [Measurements](results/stage1-lv-dataset/metrics/) · [Figures](results/stage1-lv-dataset/figures/)

### Design and departures from the paper

Used the five Section III-A boxes listed above, including the two wider than the Section V feasible domain. The [paper](https://arxiv.org/pdf/2510.26656v4#page=4) gives a target of 100 additions with a 125-attempt limit. It does not specify all shortfall and feasibility conventions. A stops on the 100th valid trajectory or attempt 125. B always executes 125. Both use the identical prefix of the same indexed draws. B is an added controlled experiment. The first round contains no posterior updates or sequential inference. This does not reproduce the full Figure 5.

For box [l,u], z = l + (u−l) ⊙ U with independent uniform unit coordinates. Inside the box log q(z) = −Σ log(uⱼ−lⱼ), outside it is −∞. The simulator exponentiates z, so the corresponding physical density is q(log θ)/∏θⱼ. We record log q in log coordinates. No target prior is needed to measure feasibility. The run configuration explicitly leaves it unset. Neither the true rates nor a target prior enter the proposal. Only the evaluation overlay and membership tests need reference rates.

NumPy PCG64 uses SeedSequence(master, spawn_key=(role,index)), roles 0 for proposals, 1 for dynamics, 2 reserved for independent observations. No new reference observations were needed. Masters 0–9 are independent replicates. Within a master, the unit draws and initial dynamics streams are matched across boxes and protocols. Different rates may consume different numbers of variates. Worker scheduling does not change the next attempt. The system Python configuration is unchanged from Stage 0. Simulator diagnostics preserve the partial recording grid, count reactions and retain the last state on event-limit exits. The scalar finiteness check now uses math.isfinite. No changes to reaction rules or summary formulas.

A valid path reaches t = 30 and yields nine finite statistics. Extinction is absorbing per species and is recorded independently of computational status. A guard exit occurs when one additional event before the horizon would exceed the limit. Unobserved future survival is unknown. The 200,000-event default, endpoint inclusion and summary conventions are local choices. No trials were replaced. No claims are made about biological plausibility of valid trajectories.

### Results

The initial seed-1000 smoke test yielded 44/50 in 1.409 s, with 3.345 worker CPU seconds. The full run used five workers and 70.923 s elapsed, 326.002 worker CPU seconds and 0.042 parent CPU seconds. The worker sum covers job execution including compression. Startup, post-run auditing, tests and plotting are outside the simulation budget. The 6,250 unique attempts generated 180,247,901 reactions. A uses 5,545 of these attempts, including 4,938 successes and 607 failures. Its summed attempt time is 302.08 s. B includes all 6,250 with 5,612 successes and 638 failures. Summed attempt times overlap across workers and protocols.

Figures below are means ± sample SD over ten master seeds. A averages the seed-level success proportions, each with its own denominator. B has equal denominators. Do not treat the A stopping-time percentage as an unbiased estimate of a fixed-budget rate.

| Support | A attempts | A successes | A success % | A ms per attempt | Total shortfall |
|---|---:|---:|---:|---:|---:|
| OK | 101.6 ± 1.26 | 100 ± 0 | 98.44 ± 1.22 | 15.02 ± 5.93 | 0 |
| Misspecified | 100.1 ± 0.32 | 100 ± 0 | 99.90 ± 0.31 | 10.97 ± 2.42 | 0 |
| Broad | 111.8 ± 4.05 | 100 ± 0 | 89.55 ± 3.20 | 55.55 ± 10.66 | 0 |
| Broader | 116.8 ± 4.16 | 100 ± 0 | 85.71 ± 3.07 | 69.95 ± 8.69 | 0 |
| Broadest | 124.2 ± 1.75 | 93.8 ± 3.49 | 75.57 ± 3.87 | 105.74 ± 10.92 | 62 |

| Support | B successes per seed | B success % | B ms per attempt | Event limits | Undefined | Valid predator / prey extinctions |
|---|---:|---:|---:|---:|---:|---:|
| OK | 123.3 ± 1.16 | 98.64 ± 0.93 | 14.30 ± 4.66 | 17 | 0 | 639 / 1183 |
| Misspecified | 124.9 ± 0.32 | 99.92 ± 0.25 | 10.70 ± 1.76 | 1 | 0 | 53 / 1249 |
| Broad | 112.1 ± 3.70 | 89.68 ± 2.96 | 55.96 ± 8.58 | 129 | 0 | 606 / 1038 |
| Broader | 106.6 ± 3.41 | 85.28 ± 2.72 | 72.44 ± 8.64 | 184 | 0 | 622 / 985 |
| Broadest | 94.3 ± 4.50 | 75.44 ± 3.60 | 106.14 ± 10.41 | 305 | 2 | 553 / 849 |

Extinction counts overlap. A fell short on eight Broadest seeds. No overflows, nonfinite output or other computational errors occurred. Broadest-2-1-89 and Broadest-5-1-66 each completed 100 events with constant predator counts. The log variance, both predator autocorrelations and cross-correlation are undefined. Their complete paths remain available. Of 324.405 summed attempt seconds, failures consumed 227.465 s (70.1%). Times include simulation and summary extraction and exclude dataset I/O.

### Figure interpretation and selection

A shows the loss of valid yield as the boxes widen. Misspecified achieves the highest yield while excluding two true coordinates. B shows Broadest uses 7.4 times as much time per attempt as OK. C isolates cutoff failures from summary failures. D shows concentrations near low z₄ and high z₂ in wide boxes. E verifies the geometry of all six pairwise projections. Only the Misspecified box excludes the reference, in coordinates 1 and 2. F shows long-tailed population means and concentrated prey statistics. In 4,231 of 5,612 valid paths prey had reached zero by t = 0.2, fixing the observed prey mean to 100/151. G shows how valid-only histograms shift relative to the original draws.

For Broadest, z₄ below −3.5 gave 185/315 event-limit failures, while z₄ at least 3.5 gave 1/287. Two additional upper-quarter failures came from undefined summaries. The pooled mean z₄ was −0.109 before filtering, +1.050 among paths completing within the limit and +1.040 after the summary check. The per-seed successful-minus-all mean shift was +1.150 ± 0.262, positive on all ten seeds. This is evidence for parameter-dependent selection within this design. The marginal plots do not establish a unique causal mechanism or a benefit from any particular network.

Event counts permit exact retrospective checks at lower caps for B. The same paths successful under a lower cap must have completed within it. No extra simulations were used.

| Support | 50k | 100k | 200k |
|---|---:|---:|---:|
| OK | 1199 | 1220 | 1233 |
| Misspecified | 1213 | 1240 | 1249 |
| Broad | 1034 | 1081 | 1121 |
| Broader | 981 | 1017 | 1066 |
| Broadest | 857 | 901 | 943 |

For success indicator S, the accepted design density is q(z | S=1) ∝ q(z)P(S=1 | z). The conditional density learned from valid pairs is proportional to q(z)p(x,S=1 | z). Multiplying by π(z)/q(z) targets inference conditional on success under π where coverage holds. It need not recover the uncensored simulator posterior. High event limits and summary validity can depend on the realized trajectory even at fixed z. Blind division by marginal success rates would not generally fix this. The outcomes beyond 200k remain unknown.

### Verification and next decision

All 7 prior tests and 11 new tests passed. Both smoke and full datasets passed integrity checks including 8 and 90 selected replays respectively, excluding timing. The full audit checked all summary rows, rate conversions, indexed draws, masks, density values, CSV consistency and unique IDs. Both archived reference hashes passed. Seven PNG figures were visually reviewed and all seven PDFs parsed as single pages.

For Stage 2 validate a conventional full-covariance mixture density model on known conditional densities first. Split by master seed before fitting scalers or selecting models. Test handling of repeated prey summaries, held-out log scores, calibration and predictive trajectories. Check guard sensitivity with targeted higher-cap replays as a separately budgeted study. Keep feasibility, predictive agreement and recovery separate in any future KAN evaluation. No inverse estimator or learned policy was trained in Stage 1.

## 2026-12-22 · Stage 2 single-round conditional densities

[Scientific report with numeric appendix](results/stage2-mdnn/REPORT.md) · [Reproduction and resume commands](README.md#stage-2--single-round-mdnn) · [Seed-level and aggregate metrics](results/stage2-mdnn/metrics/)

Installed torch 2.7.1+cpu under vendor only using the Ubuntu pip 24.0 wheel and official CPU index. No changes to system packages. Ran on the i7-12700H with one PyTorch thread per support process. All 30 tests passed. The independent audit confirmed 14,560 held-out densities with SciPy, replayed all 20 reference and 325 predictive attempts and verified Stage 1 and archived hashes.

For z = ln θ, the model learns q(z | x, S=1) under each original uniform proposal and the simulation success condition. Log mixture weights and a 4 × 4 lower-triangular factor per component define the density. Cholesky diagonals use softplus + 0.01. In raw log coordinates the trained standardized density contributes −Σ log sⱼ to log density. Full details and tests are linked in the report. No posterior correction, adaptive sampling or sequential inference took place.

Synthetic validation used independent 3072/512/768 splits. Single versus four-component test NLL was 2.955 vs 2.980 for the Gaussian, 3.947 vs 3.436 for the two modes and 4.422 vs 3.400 for the banana law. Curvature approximation remains imperfect. Only one synthetic initialization was evaluated.

Protocol B successes only, master seeds 0–5/6–7/8–9 for train/validation/test. No replacements or discarded valid extinctions. We ran 60 neural fits across five supports, two component counts, two input transforms and initializations 11/23/37 plus five unconditional fits. Mean validation NLL favored log1p on the two population means in all ten comparisons. All scalers use training data only. The development model uses SiLU, 3 × 128 units, Adam at 0.001, batches of 64, norm clipping at 5, maximum 300 epochs and patience 30 with best checkpoint restoration. Diagnostics use unbounded draws.

| Support | Constant NLL | Single NLL | MDNN NLL | MDNN test outside | Joint 90% |
|---|---:|---:|---:|---:|---:|
| OK | 8.436 | 2.740 | 2.738 | 16.2% | 87.9% |
| Misspecified | 7.402 | 2.011 | 1.931 | 17.4% | 88.3% |
| Broad | 9.823 | 6.807 | 5.046 | 16.4% | 85.8% |
| Broader | 10.168 | 7.068 | 5.834 | 16.1% | 86.1% |
| Broadest | 10.963 | 7.749 | 7.287 | 17.2% | 88.2% |

Compare columns within support. The paired test-attempt bootstrap gives positive MDNN gains over the single Gaussian on the three wide boxes. OK and Misspecified intervals include zero. Shuffling inputs increases NLL markedly. Prey birth is weakly resolved and early prey extinction is associated with larger point errors in groups with adequate later samples. The 20 independent reference cases were generated only after selection. Every selected Misspecified MDNN reference draw was outside its box, with high error. This is extrapolation. There is no evidence here of successful support recovery.

The 15-epoch paper-width OK benchmark projects to 346 seconds for 1,000 epochs under fixed data volume. No repeated paper-scale training was run. Stage 3 should begin with controlled density-correction tests, fixed targets, proposal coverage and a specified treatment of success filtering and boundaries. Joint undercoverage and atypical reference summaries require continued investigation.

## Stage 4 · Common-history geometry ablation

[Scientific report](results/stage4-geometry-ablation/REPORT.md) · [Paired reference-level results](results/stage4-geometry-ablation/paired.csv) · [Reproduction commands](README.md#stage-4--common-history-geometry-ablation)

Completed the controlled five-strategy geometry experiment following the independent EDGE review. Source is the single existing my-full-run data set. A total of 105 unique histories cover five references × three seeds × (one shared round-1 history + six origin-specific histories for rounds 2–4). Each history fits one KAN and one MLP using the same validation split and 20,000-point uniform pool. Four KAN alternatives use the same selected 1,000 rows. Independent permutes columns exactly, Rectangle uses 2.5–97.5% bounds, Gaussian uses full covariance plus 0.01I with global-domain rejection, and Joint preserves candidate rows. Each alternative gets 100 fresh attempts with matched indexed streams, master 48001. No evaluation feedback. Separate 500-attempt smoke replay is excluded from summary.

Full run 52,500 attempts, 49,404 valid, 3,096 failures, 428.5 wall seconds on seven CPU workers, 2,753.3 summed worker CPU seconds. All 34 tests passed. Verified raw summary statistics, discrepancy, masks, budgets, candidate memberships, exact cloud marginals and source hashes. The fresh batch is predictive evaluation; no further resimulation of its selected winners.

| Strategy | Mean valid discrepancy | Top 10 | Failure % | Improve previous best % | Winner error |
|---|---:|---:|---:|---:|---:|
| Joint | 3.042 | 1.258 | 5.21 | 9.30 | 1.639 |
| Independent | 3.122 | 1.228 | 5.86 | 8.93 | 1.573 |
| Rectangle | 3.459 | 1.406 | 5.64 | 8.39 | 1.765 |
| Gaussian | 3.077 | 1.221 | 5.38 | 9.88 | 1.369 |
| MLP | 3.444 | 1.430 | 7.40 | 4.47 | 1.789 |

Mean-discrepancy improvements are 2.6%, 12.1%, 1.1% and 11.7% for Joint relative to each comparator. Reference-level paired intervals span zero for Gaussian. All five references favor Joint on mean discrepancy against Independent, Rectangle and MLP. Pairwise absolute Pearson cloud correlation falls from 0.124 to 0.026 under exact marginal permutation. Independent and Gaussian give slightly better top-10 and winner errors. Nonlinear geometry shows modest mean-quality benefit, but the simpler correlated Gaussian remains competitive. Common-history architecture results favor KAN on average, with about 2.7 times the normalized fit time. These five existing references are development data. No claim of confirmatory generalization. See report for per-reference differences, uncertainty intervals, geometry diagnostics and nine figures.

## 2026-12-22 · Stage 5 adaptive weighted KAN sampling

Implemented and executed `weighted_sampling.py` and `analyze_weighted.py` using the frozen Stage 4 histories and deterministic 20,000-candidate pools. Each history fits one KAN and shares its predictions across three weighted proposals. For target ESS `E`, weights are computed stably as `exp(-beta*p - max)/sum(exp(-beta*p - max))`, where `p` is the original-scale log1p discrepancy prediction. Beta is selected by binary search. Sampling uses replacement and indexed fresh simulator streams. Stage 4 KAN Joint and Gaussian results are reused from their stored `runs.csv` for paired reference-level comparisons.

The smoke replay completed one history. The full run completed 105 histories, 315 weighted batches and 31,500 attempts in 247.5 wall seconds on seven CPU workers. Achieved mean ESS values were exactly 4000, 1000 and 200. Mean valid discrepancies were 4.679, 3.458 and 2.213 for Weighted20, Weighted5 and Weighted1. Failure rates were 7.21%, 5.30% and 2.92%. Mean duplicate rates increased from 1.21% to 4.27% to 19.34%. Relative to Stage 4 KAN Joint, Weighted1 had a −0.828 discrepancy difference [−0.911, −0.746], a −0.406 top-10 difference [−0.517, −0.295], a −0.023 failure-rate difference [−0.042, −0.004] and a −0.692 mean parameter-error difference [−0.835, −0.549]. Relative to KAN Gaussian, the corresponding Weighted1 differences were −0.864 [−0.979, −0.749] for mean discrepancy and −0.369 [−0.490, −0.248] for top-10. These intervals are exploratory and use the five existing development references. All 34 tests passed. Full artifacts are in `results/stage5-weighted-sampling/REPORT.md`.

## Stage 14 · Paper-aligned LV evaluation prepared

Added run_stage14.py, analyze_stage14.py, stage14_protocol.md and test_stage14.py. New master 1402026, 20 references × 3 seeds, unchanged GP/KAN fits, shuffled early stopping, independent weighted and mixed evaluations after every round. Prespecified four trajectory losses and paired reference intervals. Extracted Figure 7 from v4 vector geometry. Syntax and six synthetic tests passed. No calibration, smoke or full run executed. No performance conclusions.

## 2026-12-30 · Review of saved calibration runs

The completed Stage 14 report in `results/stage14-paper-comparison/REPORT.md` records 20 references and three seeds. GP-Weighted1 used 62,615 training attempts with 2,771 failures. KAN-Weighted1 used 63,217 with 4,209 failures. The 6,000 shared initial attempts count toward each method. Evaluation draws are separate. At round 10 the weighted evaluation failure rates were 2.25% and 3.00%, respectively. The paired KAN minus GP difference was 0.75 percentage points with a 95% interval from −0.69 to 2.19.

Stage 17 reused Stage 8 and 9 histories for the original misspecified box, with Stage 8 master seed 8120900. The comparison covers three fixed systems, three references per system and two search seeds per reference. Each method had 625 search attempts and 50 predictive reruns. The separate held-out evaluation used 120 shortlist validation calls per method and 48 calls per endpoint at each of eight initial populations. The adaptive pool mixed a joint KDE with uniform draws, increasing the KDE fraction from 30% to 70% over four rounds.

GP-Adaptive minus GP-Weighted1 gave a predictive discrepancy difference of −0.134 [−0.226, −0.042] and a held-out ensemble energy distance difference of +0.057 [0.025, 0.088]. The first metric improved on eight of nine references and the second worsened on all nine. These exploratory 95% paired t intervals average seeds within each reference. The [README results](README.md#results) summarize the recorded means. The source tables are `search-paired.csv` and `paired.csv` under `results/stage17-adaptive-original/`.

The documentation check passed all 40 unit tests, the two-seed pilot, the Stage 1 smoke audit and the six-method Stage 7 smoke run. Stage 16 and 17 input checks passed. The full-run numbers above come from saved outputs.
