#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/robustmcgs-exp2-uct-mpl}"

out=experiments/results/experiement_2
exp3=experiments/results/experiement_3
workers="${WORKERS:-6}"

python "$exp3/plot_exp3_execution_time.py"
for sims in 16 32 64 100 300 512 1000 2000; do
  for env in frozen_lake cliffwalking gambler; do
    plan=0.5
    if [[ "$env" == gambler ]]; then plan=0.7; fi
    suffix="uct/$env/sims$sims"
    if [[ ! -s "$out/run/$suffix/summary.csv" || ! -s "$out/run/$suffix/episodes.csv" ]]; then
      args=(--env "$env" --algo uct --sims "$sims" --workers "$workers"
            --theta-plan "$plan" --theta-exec 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 --tune-root "$out/tune")
      if [[ ! -s "$out/tune/$suffix/top3.json" ]]; then
        python -u experiments/tune.py "${args[@]}"
      fi
      python -u experiments/run.py "${args[@]}" --seeds 100 --run-root "$out/run"
    fi
    python "$out/plot_exp2.py"
    python "$exp3/join_exp2_exp3.py"
  done
done
echo 'Experiment 2 UCT comparison complete.'
