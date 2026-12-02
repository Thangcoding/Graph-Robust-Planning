#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# Use the active Conda environment, or create/use the repo's robustmcgs env.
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
    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    python_cmd=(.venv/bin/python)
fi

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

workers="${WORKERS:-}"
if [[ -z "$workers" ]]; then
    workers=$("${python_cmd[@]}" -c 'import os; print(getattr(os, "process_cpu_count", os.cpu_count)() or 1)')
fi

read -r -a sims <<< "${SIMS:-16 32 64 128 256 512 1024 2048}"
read -r -a epsilons <<< "${EPSILONS:-0.1 0.3 0.5}"
read -r -a theta_exec <<< "${THETA_EXEC:-0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8}"
read -r -a algos <<< "${ALGOS:-robust-uct gs-robust-uct gsf-robust-uct gsf-robust-uct-plus}"

out="${OUT:-experiments/results/experiement_3/american_option_plan0.2}"
mkdir -p "$out"
printf 'Exp3 robust regret | American Option | theta_plan=0.2 | sims=%s | eps=%s | seeds=%s | workers=%s\n' \
    "${SIMS:-16 32 64 128 256 512 1024 2048}" "${EPSILONS:-0.1 0.3 0.5}" "${SEEDS:-50}" "$workers"

"${python_cmd[@]}" -u experiments/exp4_robust_regret.py \
    --envs american_option \
    --algos "${algos[@]}" \
    --theta-plan 0.2 \
    --theta-exec "${theta_exec[@]}" \
    --sims "${sims[@]}" \
    --eps "${epsilons[@]}" \
    --seeds "${SEEDS:-50}" \
    --workers "$workers" \
    --out "$out" 2>&1 | tee -a "$out/run.log"

# Draw the per-epsilon robust-regret figures after all evaluations are complete.
"${python_cmd[@]}" experiments/results/experiement_3/plot_exp4.py --results "$out"
echo "Exp3 robust-regret run and plots saved in: $out"
