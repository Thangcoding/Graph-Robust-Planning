#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export ENVS="${EXP7_ENV:-gambler}" SIMS=2048 EVAL_SEEDS=100 P_VALUES=none
export THETA_EXEC="0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8"
export WORKERS="${WORKERS:-$(nproc)}"
stage="experiments/results/main_comparision/exp7_${ENVS}_eps0.2_sims2048"
methods=(stochastic-power-uct:st_power_uct:none gs-power-uct:gs_power_uct:none
         gsf-power-uct:gs_power_uct_f:none robust-uct:robust_uct:0.2)
if [[ "$ENVS" == american_option ]]; then
    methods+=(uct:uct:none gsf-robust-uct-plus:gsf_robust_uct_plus:0.2)
else
    methods+=(gs-robust-uct:gs_robust_uct:0.2 gsf-robust-uct:gs_robust_uct_f:0.2)
fi

for plan in 0.4 0.6 0.8; do
    export THETA_PLAN="$plan"
    export TUNE_ROOT="$stage/plan$plan/tune"
    export RUN_ROOT="$stage/plan$plan/run"
    export LOG_DIR="$stage/plan$plan/logs"
    for entry in "${methods[@]}"; do
        IFS=: read -r algo folder eps <<< "$entry"
        suffix="$folder/$ENVS/sims$SIMS"
        if [[ "$eps" != none ]]; then
            suffix+="/eps$eps"
        fi
        if [[ -s "$RUN_ROOT/$suffix/summary.csv" && -s "$RUN_ROOT/$suffix/episodes.csv" ]]; then
            continue
        fi
        skip_tune=""
        if [[ -s "$TUNE_ROOT/$suffix/top3.json" ]]; then
            skip_tune=1
        fi
        printf '\n%s | plan=%s | %s | epsilon=%s\n' "$ENVS" "$plan" "$algo" "$eps"
        ALGOS="$algo" EPS="$eps" SKIP_TUNE="$skip_tune" bash scripts/run_pipeline.sh
    done
done

python experiments/results/experiement_7/gambler/plot_exp1_pipeline.py "$stage" --env "$ENVS"
