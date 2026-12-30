# Working with Arian on joint support recovery

This is an experimental CPU project. Read README.md first. The runnable sources are pilot.py, plots.py, run_pilot.py, lotka_volterra.py, verify_results.py and test_project.py. Keep reference/ as the original exploratory run. Write new outputs under results/ using --output to separate variants.

Use system Python only. Keep RESEARCH_LOG.md current. Run /usr/bin/python3 -m unittest -v and /usr/bin/python3 run_pilot.py --seeds 2 --output results/smoke for a quick check. The full pilot uses --seeds 32. The original toy KAN is a degree-one spline network trained as a forward emulator. Do not describe the toy rectangle baselines as EDGE or claim a BayesSim reproduction.

For fair comparisons, keep the target prior fixed, match initial samples, noise and query budgets, count failed attempts, and keep true parameters and reference masses out of proposer inputs. Report changes to seeds, tuning and evaluation metrics. Separate offline costs from per-observation budgets.

Suggested next milestone when requested: add a dataset generator for the paper's log-parameter boxes using lotka_volterra.simulate and summaries. Test correct, misspecified and broad supports. Record all attempted simulations including failures. Then implement and test a conventional mixture density baseline before comparing new proposals. Do not reuse the two-dimensional toy grid as a four-dimensional inference model.
