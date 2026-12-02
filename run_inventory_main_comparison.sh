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

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
workers="${WORKERS:-}"
if [[ -z "$workers" ]]; then
    workers=$("${python_cmd[@]}" -c 'import os; print(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))')
fi

read -r -a plans <<< "${PLANS:-10 8 12}"
read -r -a simulations <<< "${SIMS:-16 32 64 128 256 512 1024 2048}"
read -r -a algos <<< "${ALGOS:-}"
file_tag="plan-${plans[*]}_sims-${simulations[*]}_algos-${algos[*]:-all}"
file_tag="${file_tag// /-}"
output="${OUT:-experiments/results/main_comparision/per_theta_pair}"
mkdir -p "$output"

args=(--envs inventory --plans "${plans[@]}" --sims "${simulations[@]}" --workers "$workers"
      --out "$output" --summary-out "$output/inventory_${file_tag}.csv")
if (( ${#algos[@]} )); then
    args+=(--algos "${algos[@]}")
fi
printf 'Inventory | plans=%s | simulations=%s | %s workers | 50 evaluation seeds\n' \
    "${plans[*]}" "${simulations[*]}" "$workers"
"${python_cmd[@]}" -u experiments/main_comparison.py "${args[@]}" "$@" \
    2>&1 | tee -a "$output/inventory_${file_tag}.log"
