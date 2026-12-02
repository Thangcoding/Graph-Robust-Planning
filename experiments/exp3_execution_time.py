"""Benchmark wall-clock and CPU time for one planner search in Experiment 3."""

import argparse
import itertools
from pathlib import Path
import time

import numpy as np
import pandas as pd

import tune
from value_iteration import solve

PLAN = {"gambler": 0.6, "frozen_lake": 0.5, "cliffwalking": 0.5, "american_option": 0.2}
SIMS = tuple(2**i for i in range(4, 12))
HERE = Path(tune.ROOT) / "experiments/results/experiement_3"


def timed_search(env, theta, algo, config, state, seed, step=0):
    model = tune.make_env(env, theta, seed=int(seed))
    tune.set_state(model, int(state), step)
    planner = tune.make_planner(algo, model, **config, seed=int(seed))
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    planner.plan(model)
    cpu_seconds = time.process_time() - start_cpu
    return time.perf_counter() - start_wall, cpu_seconds, planner.config.max_depth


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
            seconds, cpu_seconds, max_depth = timed_search(env, theta, algo, config, state, seed)
            rows.append({"env": env, "theta_plan": theta, "algo": algo, "sims": sims,
                         "state": state, "seed": seed, "seconds": seconds, "cpu_seconds": cpu_seconds,
                         "exploration_const": config["exploration_const"], "p": config.get("p"),
                         "uncertainty_budget": config.get("uncertainty_budget"), "max_depth": max_depth})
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


def american_configs(source, env, theta, sims, algo):
    configs = {}
    for execution in (i / 10 for i in range(1, 9)):
        pair = source / env / f"plan{theta:g}" / f"exec{execution:g}"
        path = Path(tune.result_dir(pair / "run", algo, env, sims)) / "summary.csv"
        row, = pd.read_csv(path).itertuples(index=False)
        if (row.config_id, row.theta_plan, row.theta_exec, row.num_simulations) != (
            algo, theta, execution, sims
        ):
            raise ValueError(f"Unexpected Exp2 configuration: {path}")
        config = tuple((key, getattr(row, key)) for key in tune.PARAM_NAMES if hasattr(row, key))
        configs.setdefault(config, []).append(execution)
    return configs


def save_american_timings(raw, raw_path, summary_path):
    keys = ["env", "theta_plan", "algo", "sims"]
    # Repeated parameters share a measurement. Treat each state/seed as one sample.
    samples = raw.groupby([*keys, "state", "seed"], as_index=False)[["seconds", "cpu_seconds"]].mean()
    summary = samples.groupby(keys, as_index=False).agg(
        mean=("seconds", "mean"), sem=("seconds", "sem"), median=("seconds", "median"),
        cpu_mean=("cpu_seconds", "mean"), cpu_sem=("cpu_seconds", "sem"), count=("seconds", "size"))
    for table, output in ((raw, raw_path), (summary, summary_path)):
        temporary = output.with_suffix(".tmp")
        table.to_csv(temporary, index=False)
        temporary.replace(output)


def benchmark_american_option(output, budgets):
    env = "american_option"
    results = HERE.parent
    source = results / "main_comparision/per_theta_pair"
    exp2 = pd.read_csv(results / "experiement_2/mean_reward.csv")
    selected = exp2.loc[exp2.env.eq(env) & exp2.num_simulations.isin(budgets)]
    theta = PLAN[env]
    if len(selected) != 6 * len(budgets) or not selected.theta_plan.eq(theta).all():
        raise ValueError("Exp2 must contain the six American Option algorithms at theta_plan=0.2.")
    model = tune.make_env(env, theta)
    states = tune.scored_states({theta: solve(model, tune.FIXED["gamma"], 0.0)})
    roots = sorted(np.random.default_rng(0).choice(states, size=min(10, len(states)), replace=False))
    seeds = range(3)
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / f"exp3_execution_time_{env}_raw.csv"
    summary_path = output / f"exp3_execution_time_{env}.csv"
    raw = pd.read_csv(raw_path) if raw_path.is_file() else pd.DataFrame()
    for point in selected.sort_values(["num_simulations", "algo"]).itertuples(index=False):
        algo, sims = point.algo, point.num_simulations
        if not raw.empty and (raw.algo.eq(algo) & raw.sims.eq(sims)).sum() == len(roots) * len(seeds) * 8:
            continue
        rows = []
        configs = american_configs(source, env, theta, sims, algo)
        for config_id, (params, executions) in enumerate(configs.items()):
            config = dict(params)
            for state, seed in itertools.product(roots, seeds):
                step = model.nodes[state][0]
                seconds, cpu_seconds, max_depth = timed_search(env, theta, algo, config, state, seed, step)
                for execution in executions:
                    rows.append({
                        "env": env, "theta_plan": theta, "theta_exec": execution, "algo": algo,
                        "sims": sims, "state": state, "step": step, "seed": seed, "config_id": config_id,
                        "seconds": seconds, "cpu_seconds": cpu_seconds, **config, "max_depth": max_depth,
                    })
        new = pd.DataFrame(rows)
        if not raw.empty:
            raw = raw.loc[~(raw.algo.eq(algo) & raw.sims.eq(sims))]
        raw = pd.concat([raw, new], ignore_index=True)
        save_american_timings(raw, raw_path, summary_path)
        print(f"{env} | {algo:22} | N={sims:4} | {len(configs)} configs | "
              f"{1000 * new.seconds.mean():8.2f} ms", flush=True)
    if not raw.empty:
        save_american_timings(raw, raw_path, summary_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=PLAN, required=True)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--sims", nargs="+", type=int, choices=SIMS, default=SIMS,
                        help="budgets to benchmark for American Option")
    args = parser.parse_args()
    if args.env == "american_option":
        benchmark_american_option(args.out, args.sims)
    else:
        benchmark(args.env, args.out)
