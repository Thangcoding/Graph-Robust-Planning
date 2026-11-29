#!/usr/bin/env bash
set -euo pipefail

workers=${1:-8}
if [[ $# -gt 0 ]]; then shift; fi
status=false
if [[ ${1:-} == --status ]]; then status=true; shift; fi
if [[ ! "$workers" =~ ^[1-9][0-9]*$ || $# -gt 0 ]]; then
    printf 'Usage: bash run_cliffwalking_wsl.sh [workers] [--status]\n' >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin=${ROBUSTMCGS_PYTHON:-python3}
results=experiments/results/main_comparision/per_theta_pair/cliffwalking
planner_ids=(gs-power-uct gsf-power-uct robust-uct gs-robust-uct gsf-robust-uct gsf-robust-uct-plus stochastic-power-uct uct)
planner_dirs=(gs_power_uct gs_power_uct_f robust_uct gs_robust_uct gs_robust_uct_f gsf_robust_uct_plus st_power_uct uct)
plans=(0.2 0.3 0.4 0.5)
execs=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8)
budgets=(1024 2048)

cached_pair() {
    local summary=$1 algo=$2 sims=$3 plan=$4 theta=$5
    [[ -s "$summary" && -s "${summary%/*}/episodes.csv" ]] || return 1
    awk -F, -v algo="$algo" -v sims="$sims" -v plan="$plan" -v theta="$theta" '
        NR == 1 {
            for (i = 1; i <= NF; i++) col[$i] = i
            next
        }
        NR == 2 {
            if ($(col["config_id"]) != algo || $(col["theta_plan"]) + 0 != plan + 0 ||
                $(col["theta_exec"]) + 0 != theta + 0 || $(col["mean_reward"]) == "")
                exit 1
            actual = $(col["num_simulations"]) + 0
            seeds = $(col["n_seeds"]) + 0
            episodes = $(col["n_episodes"]) + 0
            if (actual == sims && ((seeds == 50 && episodes == 100) || (seeds == 100 && episodes == 200)))
                cached = 1
            else if (algo !~ /robust/ && seeds == 100 && episodes == 200 &&
                     ("comparison_num_simulations" in col) && $(col["comparison_num_simulations"]) + 0 == sims &&
                     ((sims == 1024 && plan + 0 == 0.5 && actual == 1000) || (sims == 2048 && actual == 2000)))
                cached = 1
        }
        END { exit !(NR == 2 && cached) }
    ' "$summary"
}

for sims in "${budgets[@]}"; do
    cached=0
    for index in "${!planner_ids[@]}"; do
        for plan in "${plans[@]}"; do
            for theta in "${execs[@]}"; do
                summary="$results/plan$plan/exec$theta/run/${planner_dirs[index]}/cliffwalking/sims$sims/summary.csv"
                if cached_pair "$summary" "${planner_ids[index]}" "$sims" "$plan" "$theta"; then
                    ((cached += 1))
                fi
            done
        done
    done
    printf 'CliffWalking | %s sims | %s/256 cached | %s pending\n' "$sims" "$cached" "$((256-cached))"
done
if "$status"; then exit 0; fi

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec > >(tee -a cliffwalking.log) 2>&1
for sims in "${budgets[@]}"; do
    for index in "${!planner_ids[@]}"; do
        algo=${planner_ids[index]}
        suffix="${planner_dirs[index]}/cliffwalking/sims$sims"
        for plan in "${plans[@]}"; do
            for theta in "${execs[@]}"; do
                pair="$results/plan$plan/exec$theta"
                summary="$pair/run/$suffix/summary.csv"
                if cached_pair "$summary" "$algo" "$sims" "$plan" "$theta"; then continue; fi
                if [[ -e "$summary" && -s "$pair/run/$suffix/episodes.csv" ]]; then
                    printf 'Conflicting existing result: %s\n' "$summary" >&2
                    exit 1
                fi
                flags=(--env cliffwalking --algo "$algo" --sims "$sims" --workers "$workers"
                       --theta-plan "$plan" --theta-exec "$theta" --tune-root "$pair/tune")
                printf 'CliffWalking | %s | %s sims | plan=%s | exec=%s\n' "$algo" "$sims" "$plan" "$theta"
                if [[ ! -s "$pair/tune/$suffix/top3.json" ]]; then
                    "$python_bin" -u experiments/tune.py "${flags[@]}"
                fi
                "$python_bin" -u experiments/run.py "${flags[@]}" --seeds 50 --run-root "$pair/run"
                cached_pair "$summary" "$algo" "$sims" "$plan" "$theta"
            done
        done
    done
done
