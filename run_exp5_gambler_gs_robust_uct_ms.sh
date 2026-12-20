#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

out="${OUT:-experiments/results/gs_robust_uct_ms/exp5}"
mkdir -p "$out/logs"
exec 9>"$out/logs/gambler.lock"
flock 9
remaining=()
for power in 1 4 8 16 32 inf; do
    summary="$out/run/gs_robust_uct_ms/gambler/sims2000/p$power/summary.csv"
    if [[ -f "$summary" ]] && awk -F, 'NR==1 {for(i=1;i<=NF;i++) if($i=="n_seeds") col=i; next} col && $col==20 {count++} END {exit !(NR==9 && count==8)}' "$summary"; then
        continue
    fi
    remaining+=("$power")
done
if (( ${#remaining[@]} == 0 )); then exit 0; fi
ENVS=gambler ALGOS=gs-robust-uct-ms SIMS=2000 EPS=none P_VALUES="${remaining[*]}" \
    THETA_PLAN=0.6 THETA_EXEC="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8" \
    EVAL_SEEDS=20 WORKERS="${WORKERS:-$(nproc)}" SKIP_TUNE= \
    TUNE_ROOT="$out/tune" RUN_ROOT="$out/run" LOG_DIR="$out/logs" \
    bash scripts/run_pipeline.sh
