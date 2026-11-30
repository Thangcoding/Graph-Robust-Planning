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
output="${OUT:-experiments/results/main_comparision/per_theta_pair}"
options=(--out "$output")
if [[ -n "${WORKERS:-}" ]]; then
    options+=(--workers "$WORKERS")
fi
mkdir -p "$output"
"${python_cmd[@]}" -u experiments/tune_cliffwalking_2048.py "${options[@]}" "$@" \
    2>&1 | tee -a "$output/cliffwalking_2048_shared_tuning.log"
