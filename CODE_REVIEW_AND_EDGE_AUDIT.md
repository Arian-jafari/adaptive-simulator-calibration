# Independent audit of Stage 3 search and the local EDGE implementation

## Executive verdict

**Classification C, EDGE-inspired heuristic.** The coordinate-wise expansion rule is a reasonable interpretation of Algorithm 2. The complete procedure omits the prior ratio in Algorithm 1 and fits a substantially different density estimator. Its data support comparison with an explicitly named, uncorrected MDNN search baseline. They cannot establish superiority over published BayesSim-EDGE.

**The recorded arithmetic is reliable. The architecture claim is unresolved.** KAN improves fresh valid-only discrepancy against Global on all five references. It beats MLP and local EDGE on three each. KAN also fails on 14 of 375 final predictive attempts, compared with three each for the latter two. A sensitivity check reverses the KAN–MLP ranking. The most defensible result is that adaptive joint discrepancy search is promising under this particular misspecification.

## Repository and scope

Read-only review of the project sources, instructions, prior research log, Stage 1/2 conventions, Stage 3 runners, evaluation, plots, tests, structure diagnostics and saved outputs. The research log ends at Stage 2. The recently dated files include the Stage 3 KAN and search scripts (14:39–14:44), then run_edge.py (16:12), compare_edge.py (16:20) and comparison outputs (16:21), December 22. Git status and diff were unavailable because the workspace has no usable Git repository. Times are filesystem evidence only.

The primary inputs were [my-full-run](results/my-full-run/), [stage3-edge](results/stage3-edge/) and [edge-comparison](results/edge-comparison/). Smoke trials were excluded. The config has master 39001, five references, three seeds, five rounds and seven workers. EDGE has no corresponding saved configuration. Its master matches in source. For each of 375 original method-round views (including reused initial data), the parameter arrays, search distances and predictive distances match stage3-joint-recovery exactly. These folders are **one experiment** for inference. Stage 2 checkpoints are separate. Stage 3 saves selected regions and first-layer KAN parameters, without complete fitted networks. EDGE saves bounds and attempts without its model states or pre-clipping samples.

The specification is [Kamaras et al. v4, Eq. 1 and Algorithm 1](https://arxiv.org/pdf/2510.26656v4#page=2), [LV settings](https://arxiv.org/pdf/2510.26656v4#page=4), [Algorithm 2](https://arxiv.org/pdf/2510.26656v4#page=5) and [Section V](https://arxiv.org/pdf/2510.26656v4#page=6). No verified author implementation of this particular experiment was located. The local reference notebook and CSV concern the toy pilot. Unknown choices below remain unknown. No source was edited, model fitted or simulation launched for this review. I did not run compare_edge.py because lines 77–89 and 104–116 write outputs.

## EDGE audit

**Correct elements.** run_edge.py:16,55–63,70–74 uses log-rate boxes, positive widths, left and right marginal tests, strict greater-than thresholds and independent outward moves based on pre-update width. Both sides can expand. Saturation at the global limits agrees with Algorithm 2's comments. The parameters δ = 0.1, τ = 0.005 and η = 0.2 agree with Section V. With 20,000 draws, 101 qualifying samples trigger the update. All 60 stored updates stayed fixed or moved by the prescribed amount within [−6,4]⁴. Every saved draw was inside its updated box. This checks feasible moves, not whether the unrecorded masses justified them.

|Severity and location|Finding versus paper|Consequence and recommended correction|
|---|---|---|
|CRITICAL for a published-method comparison · run_edge.py:1–5,20–29,49–52,80–83,90–92|Each refit uses pooled successful simulations and directly samples q. Equation 1 distinguishes desired and proposal priors. Algorithm 1 line 15 uses a changing prior ratio. The code explicitly omits this step.|The learned conditional law reflects earlier proposals and success filtering. It drives both expansion and sampling. Label this comparator as uncorrected. Specify the target and actual proposal laws, then validate any ratio on pooled adaptive data before making a BayesSim claim. The paper does not fully resolve pooled correction or zero-density regions.|
|HIGH · run_edge.py:55–60,81–83|Clipping before measuring edge mass counts the full exterior tail at each face. For a lower face this estimates P(Z ≤ l+δw), rather than only P(l ≤ Z ≤ l+δw). The paper defines finite bands and mentions clipping outliers. Its precise order and treatment of tail mass are uncertain.|Confident extrapolation can trigger growth even with little interior evidence. Save raw tail, interior-band and clipped masses separately. Compare the two conventions with the same fit. Do not silently substitute truncation.|
|HIGH · run_edge.py:81–83|The same 20,000 draws determine the new bounds and supply the 125 random indices. Coordinate clipping to those bounds yields a mixed distribution with atoms. Algorithm 1 updates the supported sampling law. Exact sampling and reuse details are unspecified.|Distinct indices can become identical parameter vectors. Log raw and final proposals, use independent draws after expansion and distinguish clipping from normalized truncation. Retain the current variant as a control.|
|HIGH for reproduction · run_edge.py:22–49 and mdnn.py:60–92|Four full-covariance components agree. The implementation uses three 128-unit layers, Adam 0.001, batches of 64, at most 300 epochs, 15% validation and patience 30. Section III-B gives 3 × 1024, 0.00001, 100 and 1,000 epochs.|Density quality can change boundary decisions in either direction. Benchmark a paper-setting control. SiLU, log1p scaling, floor, reinitialization and validation policy are local choices with uncertain author equivalents.|
|HIGH for reproduction · run_edge.py:73–92,103 and run_joint_recovery.py:32–37|Five rounds of 125 attempts including failures, with four fits before rounds 2–5. Sections III–V use ten iterations, target 100 additions and a 125-attempt cap. No terminal refit evaluates the final accumulated dataset.|Fair fixed-attempt search budget, different inference protocol. Preserve both labels. To reproduce the paper, log shortfalls and evaluate the final fitted distribution over ten rounds. Exact replacement and failure rules are uncertain.|
|HIGH for interpretation · run_edge.py:85–89 and compare_edge.py:21–35|The five best observed vectors receive five repeats each. Section V evaluates 20 draws from the inferred distribution with parameter and trajectory losses.|This measures selected-vector calibration. It cannot evaluate posterior fidelity. Report search outcomes separately from paper-style distributional diagnostics.|
|MEDIUM · run_edge.py:16,55–60|The code uses 10% of each width. Algorithm 2 writes an additive δ while Section IV calls it a fraction.|The initial first-coordinate band is 0.5 instead of 0.1 under the literal alternative. Keep the fractional interpretation explicit and test sensitivity.|
|MEDIUM · run_edge.py:20,52,59–60,81|Monte Carlo threshold noise and repeated use of the initialization seed for mixture sampling. The paper does not specify a mass estimator.|Near τ the binomial standard error is about 0.00050. Use separate RNG roles and record masses or analytic univariate mixture probabilities where appropriate.|
|MEDIUM · run_edge.py:21–28,80–81,90–92|All previous successful pairs are eligible, but a new validation split withholds some each round. The fit models successful outputs only. Algorithm 1 accumulates data. Failure selection details are uncertain.|Report successful-only conditioning, unique parameters and effective fit counts. Keep predictive rows separate. Avoid claiming an uncensored fixed-prior posterior.|
|MEDIUM · run_edge.py:30–49,80–87|No explicit nonfinite-loss guard. A bad validation sequence can leave state unset. Fewer than five successes can select failed rows.|Fail loudly on nonfinite training and insufficient valid candidates. No observed shortfall of this kind.|
|HIGH for provenance · run_edge.py:17,74–78,88–89,98–107|Cached rounds load by path alone. Smoke and full defaults share paths, and master is hardcoded irrespective of source. Bounds, model and stream provenance cannot be fully audited.|Save and verify source/configuration hashes, reference IDs, master, pre-clipping draws, masses, training histories, states and timings. Isolate smoke outputs. No measured scale/reference mismatch in these files.|

### What clipping did in these runs

|Round|Draws on ≥1 current face / 1,875|Duplicate excess within batches|Boxes containing truth / 15|
|---|---:|---:|---:|
|2|1,875|360|0|
|3|1,332|0|10|
|4|904|0|12|
|5|879|0|12|

In round 2 the first lower bound can only reach −4, short of −4.605. Even an upper move for the second coordinate reaches −0.8, short of −0.693. EDGE has a structural delay before joint inclusion. KAN, MLP and Global can explore the full domain immediately. The 360 repeats consume real attempts and provide stochastic replication, but reduce distinct search locations. These observations establish boundary concentration, not its causal effect on the ranking.

## KAN and fairness audit

kan_model.py:26–60 implements a genuine spline KAN. Each edge has a learned SiLU coefficient and eight cubic spline coefficients on five intervals. The uniform extended knots support the normalized endpoints. The recursion uses the correct degree times spacing denominator. Flattened basis multiplication sums edge outputs with a node bias. Tanh bounds the hidden inputs. The input map at lines 63–64 sends −6 and 4 to −1 and 1. Autograd differentiates polynomial pieces and learned coefficients. test_joint_recovery.py:11–27 checks SciPy basis agreement, edge sums and finite nonzero gradients. It does not prove gradient accuracy by finite differences.

kan_model.py:67–103 fits standardized log(1+d) by MSE, with training-only target scaling, random 15% validation, Adam, clipping and best-state restoration. joint_sampling.py:42–58 ranks a common 20,000-vector pool, retains the lowest 1,000 scores, draws 100 distinct indices and adds 25 global scouts. Ranking in log units preserves order. No independent min/max box replaces the joint set. run_joint_recovery.py:41–56 returns only search z and d. Neither fresh evaluation outcomes nor future rounds enter training. Truth is confined to reference generation (lines 100–110) and evaluation (evaluate_joint_recovery.py:12–16,82–92). Boundary constants encode the benchmark design. I found no direct truth leakage.

The related saved structure.csv reports mean interaction fraction 0.532 in the final KAN score and 76.4% retention after marginal permutation. check_joint_structure.py:14–45 estimates one minus summed first-order effects under uniform inputs and tests recombinations. I used the matching archived diagnostics without refitting. They support nonadditive scores. They do not prove disconnected regions or a causal benefit of interactions. Mean final focused-batch Spearman correlations are 0.783 KAN and 0.614 MLP, conditional on successful attempts in **different** selected regions.

|Severity and location|Assessment and action|
|---|---|
|HIGH · joint_sampling.py:35–51 vs run_edge.py:80–84|Only the discrepancy strategies have a guaranteed broad exploration component. Global is fully broad, Fixed never leaves, and EDGE draws entirely from a bounded fit. Compare the native policies as systems, then add matched-exploration and common-history ablations before assigning cause.|
|MEDIUM · run_joint_recovery.py:17–37,44–46 and run_edge.py:28–29|All reported distances use the same frozen 664-row Broad scaler and log1p means. EDGE internally scales local summaries and fits inverse NLL. KAN/MLP learn a forward scalar discrepancy that benefits from offline Broad information. Disclose this external design cost and distinguish training objectives.|
|MEDIUM · kan_model.py:53–60,67–95 and joint_sampling.py:42–51|KAN has 1,825 parameters versus 1,795 for MLP. Activations, optimization dynamics and later data differ. Mean cumulative fit times were about 9.35 vs 3.60 seconds per run. EDGE lacks comparable training timing. Compare equal compute and shared histories.|
|MEDIUM · run_joint_recovery.py:44–52 and evaluate_joint_recovery.py:79–95|Finite-only regression ignores feasibility. Winner error uses a single stochastic minimum. Joint crossing includes failed attempts. Report both feasibility and fresh quality. Count successful jointly excluded discoveries separately.|
|LOW · joint_sampling.py:52–58, test_joint_recovery.py:41–48|Only first-layer parameters are saved and the budget test partly checks constants. Save complete states and assert actual history identity across methods.|
|MEDIUM · run_joint_recovery.py:59–77,94–107|Resume checks configuration but does not bind cached histories to exact code and scaler hashes. Store immutable manifests.|

Every method uses 15 paired runs, each charged 625 search attempts and 125 separate predictive attempts over five rounds. The first 125 search and 25 evaluation outcomes are shared per pair. Method-specific trajectories use matching stream keys by position, with fresh role 11 for evaluation. This matches budgets and gives common random numbers, not independent samples across methods. No complete comparison of wall time or compute parity is possible. Fixed, Global and elite Gaussian are valid controls for accessibility, broad sampling and local covariance exploitation respectively. Gaussian uses 20% elites with ridge 0.01I and rejection (joint_sampling.py:21–29). The original pilot rectangles are unrelated.

## Independent metric verification

Using system Python and NumPy/SciPy with no simulation, I reconstructed the Broad scaler, reference and successful search/evaluation summaries from stored paths, recomputed Euclidean distances, checked success masks, validated 125 + 25 counts per round, and checked that evaluation vectors repeat the correct five selected vectors. All final sets contained five distinct vectors. No tied minimum was detected. The 300 comparison rows agreed within 1.4 × 10⁻¹⁵ for the five metrics and predictive failure fractions. The 20 summary rows and 30 paired mean differences, interval endpoints and win counts agreed within 10⁻¹⁰. The scripts' raw observations support the numerical claims. No inference about the unsaved training path follows from this agreement.

|Severity and location|Metric or implementation finding and recommendation|
|---|---|
|HIGH · compare_edge.py:15–18,28–35,85–89|Predictive loss pools finite repeats only. Parameters with fewer successes get less weight. Final predictive failure is recorded per run but omitted from headline summaries and pair tests. Report both outcomes and a prespecified failure-aware utility.|
|MEDIUM · compare_edge.py:21–35,61–76|Finite d acts as success. Fewer than ten successes silently changes top-10. Equal cumulative budgets can be equally wrong. No check binds EDGE files to the specified source. Validate masks, exact counts, reference/scaler hashes and candidate identities. No current numerical discrepancy.|
|MEDIUM · compare_edge.py:79–88,97–103|An undefined seed propagates through the reference mean, then finite filtering can drop a reference. Pairing may use different subsets. Explicitly flag missing cases and present common-subset diagnostics. All five references were usable here.|
|MEDIUM · compare_edge.py:10–11,94–116|Fixed and Gaussian are omitted. Intervals assume approximately normal paired differences with four degrees of freedom and no multiplicity correction. Plots omit uncertainty. Include all controls, reference dots and a primary endpoint.|
|LOW · compare_edge.py:26–31,52–55,77–78|Tie selection can differ after filtering. Smoke changes counts but keeps full paths and output defaults. Use a stable attempt-ID tie rule and distinct output directories.|

## Final numerical comparison

All five primary scores are lower-is-better. Each cell gives mean ± sample SD (median) of **five reference means**, each averaging three algorithm seeds. Failure is a fraction. Error is log-space Euclidean distance of the observed winner. Predictive is valid-only fresh mean at round five. Top 10 is the average of the ten lowest successful discrepancies accumulated across all rounds.

|Method|Best|Top 10|Predictive|Error|Failure|
|---|---:|---:|---:|---:|---:|
|Fixed|3.5849 ± 0.1446 (3.5712)|4.1386 ± 0.1240 (4.1629)|3.9448 ± 0.1167 (4.0007)|3.3659 ± 0.7668 (2.9150)|0.0001 ± 0.0002 (0.0000)|
|Global|1.0035 ± 0.2226 (1.0177)|1.9183 ± 0.1474 (1.9072)|1.7341 ± 0.1305 (1.7227)|2.1045 ± 0.5667 (2.3992)|0.0737 ± 0.0039 (0.0752)|
|Gaussian|1.4188 ± 0.4368 (1.2450)|2.1021 ± 0.3853 (2.2068)|2.0387 ± 0.3936 (1.9131)|2.9166 ± 0.9309 (2.4295)|0.0181 ± 0.0017 (0.0181)|
|MLP|0.4718 ± 0.0778 (0.5035)|0.8506 ± 0.0592 (0.8515)|1.0326 ± 0.1808 (1.0281)|1.5091 ± 0.5238 (1.5838)|0.0748 ± 0.0133 (0.0763)|
|KAN|0.4637 ± 0.1282 (0.5227)|0.7655 ± 0.0771 (0.7846)|0.9723 ± 0.1219 (0.9332)|1.1544 ± 0.4230 (1.1727)|0.0617 ± 0.0089 (0.0608)|
|EDGE|0.7441 ± 0.4408 (0.8534)|0.8612 ± 0.4163 (0.9117)|1.2494 ± 0.4408 (1.4491)|3.1002 ± 1.6755 (3.4265)|0.0166 ± 0.0147 (0.0080)|

|Method|Predictive failures / 375|Both excluded directions, all attempts|Best vector satisfies both / 15|
|---|---:|---:|---:|
|Fixed|0|0%|0|
|Global|15|13.47%|11|
|Gaussian|0|5.62%|7|
|MLP|3|33.85%|12|
|KAN|14|33.02%|13|
|Local EDGE|3|29.88%|8|

**HIGH sensitivity to failure handling.** As a diagnostic only, charge every unsuccessful predictive attempt a loss of 5. Means become KAN 1.122, MLP 1.063, EDGE 1.280 and Global 1.861. At 10 they become 1.309, 1.103, 1.320 and 2.061. These are hypothetical costs, not fabricated observations or recommended penalties. KAN's small conditional lead over MLP reverses, and its lead over EDGE nearly disappears at 10. No entire final five-repeat group failed.

## Paired statistical analysis

Differences are first minus second. Negative favors the first. Improvement is 100 × (second mean − first mean) / second mean. For failures use the absolute gap in percentage points as well. Confidence intervals are unadjusted paired t intervals. Exact two-sided sign-flip p values enumerate 32 sign patterns under a symmetric paired null. With five independent references the minimum attainable two-sided p is 0.0625. Neither these exploratory checks nor multiple unadjusted intervals establish general superiority.

|Pair|Metric|Mean gap|Median gap|Gap SD|95% CI|Improvement|Wins|Exact p|
|---|---|---:|---:|---:|---|---:|---:|---:|
|KAN − MLP|best|-0.0081|0.0134|0.0903|-0.1202, 0.1041|1.7%|2/5|0.8750|
|KAN − MLP|top10|-0.0851|-0.0964|0.0845|-0.1901, 0.0198|10.0%|4/5|0.1875|
|KAN − MLP|predictive|-0.0603|-0.0708|0.1139|-0.2017, 0.0811|5.8%|3/5|0.3125|
|KAN − MLP|error|-0.3547|-0.2993|0.5499|-1.0375, 0.3280|23.5%|4/5|0.2500|
|KAN − MLP|fail_rate|-0.0131|-0.0155|0.0104|-0.0260, -0.0002|17.5%|4/5|0.1250|
|KAN − EDGE|best|-0.2804|-0.2629|0.4592|-0.8505, 0.2898|37.7%|3/5|0.3750|
|KAN − EDGE|top10|-0.0957|-0.0611|0.4431|-0.6459, 0.4545|11.1%|3/5|0.6875|
|KAN − EDGE|predictive|-0.2771|-0.3667|0.5039|-0.9028, 0.3486|22.2%|3/5|0.3125|
|KAN − EDGE|error|-1.9458|-1.8682|1.4893|-3.7950, -0.0966|62.8%|4/5|0.1250|
|KAN − EDGE|fail_rate|0.0450|0.0448|0.0092|0.0336, 0.0564|-270.5%|0/5|0.0625|
|KAN − Global|best|-0.5397|-0.5487|0.3162|-0.9324, -0.1471|53.8%|5/5|0.0625|
|KAN − Global|top10|-1.1527|-1.1586|0.1680|-1.3614, -0.9441|60.1%|5/5|0.0625|
|KAN − Global|predictive|-0.7618|-0.8004|0.1829|-0.9889, -0.5347|43.9%|5/5|0.0625|
|KAN − Global|error|-0.9501|-0.9819|0.3996|-1.4463, -0.4538|45.1%|5/5|0.0625|
|KAN − Global|fail_rate|-0.0121|-0.0160|0.0117|-0.0266, 0.0025|16.4%|4/5|0.1250|
|MLP − EDGE|best|-0.2723|-0.3281|0.4694|-0.8552, 0.3106|36.6%|3/5|0.3125|
|MLP − EDGE|top10|-0.0106|-0.0602|0.4283|-0.5424, 0.5212|1.2%|3/5|0.8750|
|MLP − EDGE|predictive|-0.2168|-0.1399|0.5054|-0.8443, 0.4107|17.4%|3/5|0.4375|
|MLP − EDGE|error|-1.5911|-1.5688|1.7235|-3.7311, 0.5489|51.3%|4/5|0.1875|
|MLP − EDGE|fail_rate|0.0581|0.0555|0.0086|0.0474, 0.0688|-349.4%|0/5|0.0625|

### Predictive variation and influence

|Reference|Global|MLP|KAN|Local EDGE|
|---|---:|---:|---:|---:|
|0|1.789|1.057|1.119|0.878|
|1|1.924|1.028|0.933|0.681|
|2|1.646|0.816|0.845|1.586|
|3|1.723|0.953|0.882|1.653|
|4|1.589|1.309|1.082|1.449|

Within-reference predictive SD over the three seeds ranges from 0.076–0.459 for KAN, 0.052–0.219 for MLP and 0.207–0.641 for EDGE. These are different from uncertainty across references. Removing reference 4 cuts KAN's mean predictive lead over MLP to about 0.019. EDGE wins on references 0 and 1 and loses most heavily on 2 and 3. The direction varies substantially. KAN improves over Global on all five for the four quality endpoints. Its predictive reduction is 43.9%. Against local EDGE the 22.2% conditional reduction has a wide interval, and KAN's search failure rate is 4.50 percentage points higher. KAN's error advantage over EDGE excludes zero in the nominal t interval but has exact p = 0.125. KAN's best discrepancy beats MLP on only two references despite a marginally better mean.

## Prioritized steps before publication

1. **CRITICAL for attribution.** Rename the current baseline and lock the estimand. Keep a distinct, documented paper reconstruction. Verify the proposal and posterior update against known densities, explicitly treating boundary atoms, coverage and success conditioning. The simple ratio cannot create evidence where no simulations exist.
2. **HIGH.** Save pre-clip draws, face probabilities and model states. Compare interior versus tail-inclusive expansion and document sensitivity to clipping, training scale and evaluation protocol. Preserve the current run.
3. **HIGH.** Prespecify predictive quality and failure handling. Repeat with substantially more independent reference trajectories and several truths and exclusion geometries. Use a reference-level power calculation, retain paired seeds, and report uncertainty across problems. Five observations at one truth cannot establish general support recovery.
4. **HIGH.** Separate guaranteed exploration, nonlinear geometry and architecture with common-history proposals, matched scouts, a marginal-recombination control and matched tuning/compute. Measure successful discovery by focused versus scout attempts. No claim about KAN-specific gains should precede these controls.
5. **MEDIUM.** Keep calibration search and Bayesian evaluation separate. If claiming inference, test posterior calibration and distributional accuracy under a specified target, separately from winner error.

## Final method verdicts

- **Fixed** is a useful inaccessible-domain control with no route to the excluded coordinates.
- **Global** is a sound broad-search control. The adaptive neural methods give a substantial practical improvement here.
- **Elite Gaussian** is a useful local proposal control. Its worse fresh mean than Global in this run does not discredit Gaussian proposals generally.
- **MLP** is the closest architectural control and remains competitive. It has fewer final predictive failures than KAN.
- **KAN** is an authentic joint nonlinear search model. It discovers good excluded combinations, with a strong forward-search signal. Superiority over MLP and the local EDGE comparator remains uncertain. No calibrated posterior or full support recovery has been demonstrated.
- **Local EDGE** is category C overall. The expansion logic is defensible. The missing prior update, clipping concentration and different protocol rule out treating this as a verified published comparator.

**Continue development.** Trust the saved descriptive search scores under their stated conventions. The strongest evidence concerns adaptive simulator calibration versus global sampling. The weakest points are the identity of the EDGE comparator, sensitivity to failed predictions and the small number of independent cases. Resolve those before claiming a new architecture or Bayesian support-recovery advantage.

