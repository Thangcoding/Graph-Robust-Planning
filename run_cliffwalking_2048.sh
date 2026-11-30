#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ -x .venv/Scripts/python.exe ]]; then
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
output="${OUT:-experiments/results/main_comparision/cliffwalking_2048_seeds50}"
mkdir -p "$output"
exec > >(tee -a "$output/progress.log") 2>&1
printf 'CliffWalking N=2048 | 50 seeds | %s workers\n' "$workers"

for entry in gs-power-uct:gs_power_uct gsf-power-uct:gs_power_uct_f \
    robust-uct:robust_uct gs-robust-uct:gs_robust_uct gsf-robust-uct:gs_robust_uct_f \
    gsf-robust-uct-plus:gsf_robust_uct_plus stochastic-power-uct:st_power_uct uct:uct; do
    algo="${entry%%:*}"
    suffix="${entry#*:}/cliffwalking/sims2048"
    for plan in 0.2 0.3 0.4 0.5; do
        for execution in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8; do
            pair="$output/cliffwalking/plan$plan/exec$execution"
            if [[ -s "$pair/run/$suffix/summary.csv" && -s "$pair/run/$suffix/episodes.csv" ]]; then
                continue
            fi
            printf '\n%s | plan=%s | exec=%s\n' "$algo" "$plan" "$execution"
            args=(--env cliffwalking --algo "$algo" --sims 2048 --workers "$workers"
                  --theta-plan "$plan" --theta-exec "$execution" --tune-root "$pair/tune")
            if [[ ! -s "$pair/tune/$suffix/top3.json" ]]; then
                "${python_cmd[@]}" -u experiments/tune.py "${args[@]}"
            fi
            "${python_cmd[@]}" -u experiments/run.py "${args[@]}" --seeds 50 --run-root "$pair/run"
        done
    done
done

printf '\nHoan tat. Ket qua: %s\n' "$output"
