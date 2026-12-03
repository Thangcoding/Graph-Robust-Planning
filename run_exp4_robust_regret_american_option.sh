#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
    python_cmd=(python)
elif command -v conda >/dev/null 2>&1; then
    if ! conda run -n robustmcgs python --version >/dev/null 2>&1; then
        conda env create -f environment.yml
    fi
    python_cmd=(conda run --no-capture-output -n robustmcgs python)
elif [[ -x .venv/bin/python ]]; then
    python_cmd=(.venv/bin/python)
else
    python_cmd=(python3)
fi

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

workers="${WORKERS:-}"
if [[ -z "$workers" ]]; then
    workers=$("${python_cmd[@]}" -c 'import os; print(getattr(os, "process_cpu_count", os.cpu_count)() or 1)')
fi

out="${OUT:-experiments/results/experiement_4/american_option_plan0.2}"
mkdir -p "$out"
printf 'Exp4 robust regret | American Option | theta_plan=0.2 | 50 seeds | %s workers\n' "$workers"

"${python_cmd[@]}" -u experiments/exp4_robust_regret.py \
    --envs american_option \
    --algos robust-uct gsf-robust-uct gsf-robust-uct-plus \
    --theta-plan 0.2 \
    --theta-exec 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 \
    --sims 16 32 64 128 256 512 1024 2048 \
    --eps 0.1 0.3 0.5 \
    --seeds 50 \
    --workers "$workers" \
    --out "$out" 2>&1 | tee -a "$out/run.log"

"${python_cmd[@]}" experiments/results/experiement_4/plot_exp4.py --results "$out"
printf 'Exp4 results and plots saved in %s\n' "$out"
