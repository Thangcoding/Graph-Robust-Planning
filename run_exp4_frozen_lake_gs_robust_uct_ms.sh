#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg

out="${OUT:-experiments/results/gs_robust_uct_ms/exp4}"
ENVS=frozen_lake ALGOS=gs-robust-uct-ms SIMS=2000 EPS="0.1 0.2 0.3 0.4 0.5 0.6" P_VALUES=none \
    THETA_PLAN=0.02 THETA_EXEC="0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8" \
    EVAL_SEEDS="${EVAL_SEEDS:-100}" WORKERS="${WORKERS:-$(nproc)}" SKIP_TUNE= \
    TUNE_ROOT="$out/tune" RUN_ROOT="$out/run" LOG_DIR="$out/logs" \
    bash scripts/run_pipeline.sh
