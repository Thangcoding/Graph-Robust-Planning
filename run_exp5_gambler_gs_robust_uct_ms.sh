#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

out="${OUT:-experiments/results/gs_robust_uct_ms/exp5}"
ENVS=gambler ALGOS=gs-robust-uct-ms SIMS=2000 EPS=none P_VALUES="1 4 8 16 32 inf" \
    THETA_PLAN=0.6 THETA_EXEC="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8" \
    EVAL_SEEDS=50 WORKERS="${WORKERS:-$(nproc)}" SKIP_TUNE= \
    TUNE_ROOT="$out/tune" RUN_ROOT="$out/run" LOG_DIR="$out/logs" \
    bash scripts/run_pipeline.sh
