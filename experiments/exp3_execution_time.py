"""Benchmark wall-clock and CPU time for one planner search in Experiment 3."""

import argparse
import itertools
from pathlib import Path
import time

import numpy as np
import pandas as pd

import tune
from value_iteration import solve

PLAN = {"gambler": 0.7, "frozen_lake": 0.1, "cliffwalking": 0.1}
SIMS = tuple(2**i for i in range(4, 12))
HERE = Path(tune.ROOT) / "experiments/results/experiement_3"


def benchmark(env, output):
    theta = PLAN[env]
    history = HERE / env / "times.csv"
    if history.is_file():
        samples = pd.read_csv(history, usecols=["state", "seed"])
        roots = sorted(samples.state.astype(int).unique())
        seeds = sorted(samples.seed.astype(int).unique())
    else:
        model = tune.make_env(env, theta)
        scored = tune.scored_states({theta: solve(model, tune.FIXED["gamma"], 0.0)})
        roots = sorted(np.random.default_rng(0).choice(scored, size=min(10, len(scored)), replace=False))
        seeds = range(3)
    rows = []
    for sims, algo in itertools.product(SIMS, tune.PLANNERS):
        fields = tune.PLANNERS[algo].config_cls.__dataclass_fields__
        config = {key: value for key, value in tune.FIXED.items() if key in fields}
        comparison_params = {"exploration_const": 1.0, "p": 1.0, "uncertainty_budget": 0.2}
        config.update({key: value for key, value in comparison_params.items() if key in fields})
        config["num_simulations"] = sims
        for state, seed in itertools.product(roots, seeds):
            model = tune.make_env(env, theta, seed=int(seed))
            tune.set_state(model, int(state))
            planner = tune.make_planner(algo, model, **config, seed=int(seed))
            start_wall, start_cpu = time.perf_counter(), time.process_time()
            planner.plan(model)
            cpu_seconds = time.process_time() - start_cpu
            seconds = time.perf_counter() - start_wall
            rows.append({"env": env, "theta_plan": theta, "algo": algo, "sims": sims,
                         "state": state, "seed": seed, "seconds": seconds, "cpu_seconds": cpu_seconds,
                         "exploration_const": config["exploration_const"], "p": config.get("p"),
                         "uncertainty_budget": config.get("uncertainty_budget"), "max_depth": planner.config.max_depth})
        recent = rows[-len(roots) * len(seeds):]
        print(f"{env} | {algo:22} | N={sims:4} | {1000 * sum(row['seconds'] for row in recent) / len(recent):8.2f} ms",
              flush=True)
    raw = pd.DataFrame(rows)
    summary = raw.groupby(["env", "theta_plan", "algo", "sims"], as_index=False).agg(
        mean=("seconds", "mean"), sem=("seconds", "sem"), median=("seconds", "median"),
        cpu_mean=("cpu_seconds", "mean"), cpu_sem=("cpu_seconds", "sem"), count=("seconds", "size"))
    output.mkdir(parents=True, exist_ok=True)
    raw.to_csv(output / f"exp3_execution_time_{env}_raw.csv", index=False)
    summary.to_csv(output / f"exp3_execution_time_{env}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=PLAN, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    benchmark(args.env, args.out)
