# Stage 14 · Lotka–Volterra evaluation

[Paper v4, Sections III–V and Figures 6–7](https://arxiv.org/pdf/2510.26656v4#page=4)

Run from the project root using system Python.

```bash
/usr/bin/python3 -m unittest -v test_stage14
/usr/bin/python3 run_stage14.py --smoke --workers 1
/usr/bin/python3 run_stage14.py --full --workers 6
/usr/bin/python3 analyze_stage14.py
```

Full output goes to results/stage14-paper-comparison/. Smoke uses the sibling directory with suffix -smoke, one reference, one seed and two rounds at unchanged budgets. Optional analysis with --smoke omits final-step comparisons. Run one writer per directory. Ctrl+C terminates the spawn pool. Repeat the command to resume from atomic round files. Worker count can change. Source and scaler hashes guard against mixing configurations. Analysis requires all checkpoints.

## Design

Section III's MJP starts at (50,100), records both endpoints of 0–30 every 0.2 and uses natural log coordinates. Truth rates are (0.01,0.5,1,0.01). Use the existing two means, two log variances, lag 1 and 2 autocorrelations and cross-correlation. Preserve the local 200,000-event guard and finite-summary requirement. Record every attempt including failures, partial paths and diagnostics. Generate each reference until valid with a safety cap of 100 tries. Reference generation and the pre-existing frozen scaler are offline costs.

Master seed 1402026 indexes 20 new references and three calibration seeds each. Share references across seeds and both methods. Pair methods by seed, initial history, pool and indexed random streams. Each repeated parameter draw gets an independent simulation within its batch. The first of ten rounds uses uniform [-3,2] × [-5,-1.5] × [-5,2] × [-5,2]. Stop each training batch at 100 successes or 125 attempts. Retain short batches. Halt if fewer than 12 cumulative successes prevent fitting.

Section IV's posterior support adaptation methods appear only as published context. GP-Weighted1 and KAN-Weighted1 perform calibration. They use Stage 9 GP and Stage 7 KAN defaults unchanged. Fit once after each round to cumulative successes. The target is log1p of Euclidean summary distance after log1p on both means and scaling differences by results/my-full-run/scaler.npz. Truth is excluded from fitting and proposal construction.

Score 20,000 fresh uniform points in [-6,4]^4. Match Gibbs ESS to 200 via Stage 7 binary search. Sample with replacement. Shuffle 100 weighted and 25 independent global points before stopping next round. Save these points for resume. Separately draw 20 weighted points and an independent shuffled 16 weighted plus 4 global for sensitivity. Evaluate both without retries or feedback. No extra fit, tuning or candidate ranking.

## Prespecified losses

Section V gives Euclidean distance but does not specify trajectory normalization, time reduction or failed-draw treatment. For each completed successful draw let D be the 151 by 2 population path minus the observed path R. Report all four without selecting by performance.

|Column|Definition|
|---|---|
|flat_L2|Euclidean norm of all 302 entries|
|mean_step_L2|Time average of row Euclidean norms|
|relative_L2|flat_L2 divided by the flattened norm of R|
|initial_scaled_mean_step_L2|Time average of row norms after dividing columns of D by 50 and 100|

Compute absolute errors in each log rate on all 20 draws, even if simulation fails. Trajectory losses condition on success. Report failure fraction separately. For Figure 6 average exp(−loss) per draw with alpha 1. Also store exp_of_mean_loss for the opposite order within each batch. Underflow to zero is possible. Figure 7 uses raw means and sample SD (paper divisor unspecified).

In per_round.csv training counts and worker times repeat across metrics and arms. Count once per method, reference, seed and round. Runtime includes training simulation, fitting, proposal and both evaluations, excludes checkpoint I/O, and charges shared initialization to both methods. timing.json tracks session wall seconds including reference generation, excluding analysis. Abrupt process loss may omit time since the last heartbeat. Incomplete rounds replay from deterministic seeds.

Average available seed means equally within reference, then reference means equally. Report sample SD and two-sided pointwise Student t intervals across references. Paired contrasts average matched KAN minus GP seed differences within each reference first. Missing means are excluded and fewer than two observations yield undefined SD and interval. No multiplicity adjustment. Figure 7 local bars show average within-batch SD, distinct from reference SD and confidence intervals.

## Published context

Converted PDF page 7 with pdftocairo -f 7 -l 7 -svg. In the first plot's untransformed SVG stroke coordinates the zero grid is 143.278629 and two units span 79.578966. For each vertical error segment use its midpoint above zero and half length, both divided by 39.789483. Read five segments per series in legend order. Approximate mean ± SD follows.

|BayesSim|θ1|θ2|θ3|θ4|Trajectory|
|---|---|---|---|---|---|
|OK|0.104±0.069|0.231±0.139|0.295±0.208|0.227±0.172|1.515±1.754|
|Misspec.|1.465±0.453|2.149±0.633|3.442±2.680|1.009±0.797|5.135±0.576|
|Broad|0.380±0.259|0.455±0.279|0.961±0.772|0.654±0.523|1.374±1.427|
|EDGE|0.605±0.377|0.757±0.629|0.909±0.731|0.508±0.391|1.321±1.749|
|MODE|1.525±0.345|1.725±0.457|3.025±2.923|1.030±0.797|4.476±0.554|
|CENTRE|1.171±0.097|1.168±0.132|1.011±0.368|0.956±0.236|1.109±0.433|

The published 20 posterior draws have no established matching reference and seed hierarchy here. OK and Broad also start with different supports. Treat the comparison as descriptive. Keep published trajectory numbers off local axes and omit relative improvements. No competing model is trained.
