#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

python_cmd="${PYTHON:-python}"
output="${OUT:-experiments/results/main_comparision/exp7_retuned_sims2048}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
workers="${WORKERS:-}"
if [[ -z "$workers" ]]; then
    workers=$("$python_cmd" -c 'import os; print(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))')
fi
mkdir -p "$output"

printf 'Exp7 retuning | N=2048 | 50 evaluation seeds | %s workers\n' "$workers"
common=(--sims 2048 --out "$output" --workers "$workers")
"$python_cmd" -u experiments/main_comparison.py "${common[@]}" --envs gambler \
    --summary-out "$output/mean_reward_gambler.csv"
"$python_cmd" -u experiments/main_comparison.py "${common[@]}" --envs american_option \
    --algos gs-power-uct gsf-power-uct robust-uct gsf-robust-uct-plus stochastic-power-uct uct \
    --summary-out "$output/mean_reward_american_option.csv"
"$python_cmd" -u experiments/results/experiement_7/plot_sims2048.py --retuned-results "$output"
