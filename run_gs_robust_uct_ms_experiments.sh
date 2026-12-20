#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

usage() {
    echo "Usage: bash run_gs_robust_uct_ms_experiments.sh [all|exp4|exp5|main]"
}

stage="${1:-all}"
case "$stage" in
    all|exp4|exp5|main) ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    usage >&2
    exit 2
fi

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export WORKERS="${WORKERS:-$(nproc)}"

algo=gs-robust-uct-ms
out="${OUT:-experiments/results/gs_robust_uct_ms}"

run_sensitivity() {
    local experiment="$1" env="$2" plan="$3" exec_grid="$4" eps="$5" powers="$6"
    local destination="$out/$experiment" seeds=100
    if [[ "$experiment" == exp5 ]]; then seeds=20; fi

    ENVS="$env" ALGOS="$algo" SIMS=2000 EPS="$eps" P_VALUES="$powers" \
        THETA_PLAN="$plan" THETA_EXEC="$exec_grid" EVAL_SEEDS="$seeds" SKIP_TUNE= \
        TUNE_ROOT="$destination/tune" RUN_ROOT="$destination/run" LOG_DIR="$destination/logs" \
        bash scripts/run_pipeline.sh
}

if [[ "$stage" == all || "$stage" == exp4 ]]; then
    run_sensitivity exp4 frozen_lake 0.02 "0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8" \
        "0.1 0.2 0.3 0.4 0.5 0.6" none
    run_sensitivity exp4 gambler 0.7 "0.2 0.3 0.4 0.5 0.6 0.7 0.8" \
        "0.05 0.1 0.2 0.3 0.4 0.5 0.6 0.7" none
fi

if [[ "$stage" == all || "$stage" == exp5 ]]; then
    exec_grid="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8"
    powers="1 4 8 16 32 inf"
    run_sensitivity exp5 frozen_lake 0.1 "$exec_grid" none "$powers"
    run_sensitivity exp5 gambler 0.6 "$exec_grid" none "$powers"
fi

if [[ "$stage" == all || "$stage" == main ]]; then
    mkdir -p "$out/main"
    python -u experiments/main_comparison.py \
        --envs frozen_lake gambler cliffwalking american_option \
        --algos "$algo" --sims 16 32 64 128 256 512 1024 2048 \
        --workers "$WORKERS" --out "$out/main" 2>&1 | tee -a "$out/main/run.log"
fi
