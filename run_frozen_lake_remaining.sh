#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
    python_cmd=(python)
elif [[ -x .venv/Scripts/python.exe ]]; then
    python_cmd=(.venv/Scripts/python.exe)
elif [[ -x .venv/bin/python ]]; then
    python_cmd=(.venv/bin/python)
elif command -v py >/dev/null 2>&1; then
    python_cmd=(py -3)
else
    python_cmd=(python3)
fi

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
workers="${WORKERS:-}"
if [[ -z "$workers" ]]; then
    workers=$("${python_cmd[@]}" -c 'import os; print(getattr(os, "process_cpu_count", os.cpu_count)() or 1)')
fi

output="${OUT:-experiments/results/main_comparision/per_theta_pair}"
run_name="${RUN_NAME:-frozen_lake_remaining}"
mkdir -p "$output"
printf 'Frozen Lake | 50 seeds for new evaluations | %s workers\n' "$workers"
"${python_cmd[@]}" -u experiments/main_comparison.py \
    --envs frozen_lake --sims 1024 2048 --workers "$workers" \
    --out "$output" --summary-out "$output/mean_reward_${run_name}.csv" \
    --use-frozen-lake-substitutes "$@" 2>&1 | tee -a "$output/$run_name.log"
