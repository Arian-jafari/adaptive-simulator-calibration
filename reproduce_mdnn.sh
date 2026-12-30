#!/bin/bash
# Run from the repository root. Choose a new root for a new experiment.
set -euo pipefail
export PYTHONPATH="$PWD/vendor"
export MDNN_THREADS="${MDNN_THREADS:-1}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mdnn-mpl}"
export MDNN_ROOT="${MDNN_ROOT:-results/stage2-mdnn-recheck}"
r="$MDNN_ROOT"
mkdir -p "$r"/{configs,synthetic,checkpoints,preprocessing,metrics,figures,reference_observations,benchmarks,logs}
if [ ! -e "$r/logs/prior.sha256" ]; then
    find results/stage1-lv-dataset reference -type f -print0 | sort -z | xargs -0 sha256sum > "$r/logs/prior.sha256"
fi
sha256sum -c "$r/logs/prior.sha256" > "$r/logs/integrity.log"
/usr/bin/python3 -m unittest -v 2>&1 | tee "$r/logs/tests.log"
/usr/bin/python3 synthetic_mdnn.py | tee "$r/logs/synthetic.log"
/usr/bin/python3 lv_mdnn.py inspect | tee "$r/logs/inspect.log"
/usr/bin/python3 lv_mdnn.py smoke | tee "$r/logs/smoke.log"
for size in dev paper; do
    /usr/bin/python3 benchmark_mdnn.py "$size" | tee "$r/logs/bench-$size.log"
done
pids=()
for support in OK Misspecified Broad Broader Broadest; do
    /usr/bin/python3 lv_mdnn.py train "$support" > "$r/logs/train-$support.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
/usr/bin/python3 evaluate_mdnn.py | tee "$r/logs/evaluation.log"
/usr/bin/python3 summarize_mdnn.py | tee "$r/logs/summary.log"
/usr/bin/python3 plot_mdnn.py 2>&1 | tee "$r/logs/plots.log"
/usr/bin/python3 audit_mdnn.py | tee "$r/logs/audit.log"
/usr/bin/python3 report_mdnn.py
