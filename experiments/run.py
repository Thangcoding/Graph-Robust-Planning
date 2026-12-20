"""Evaluate the best configuration saved by tune.py.

For each planning and execution model pair, run complete episodes and save
episodes.csv and summary.csv. Use --tune-sims to reuse a different tuning budget.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune  # noqa: E402
from tune import FIXED, PARAM_NAMES, ROOT, init_worker, make_env, make_planner, regret, set_state  # noqa: E402
from value_iteration import solve  # noqa: E402

OUT = os.path.join(ROOT, "experiments", "results")

# ---------------------------------------------------------------- settings

PLAN_THETAS = tune.THETAS        # nominal models the planner plans on (the ones it was tuned on)
EXEC_THETAS = tune.EXEC_THETAS   # envs the actions are executed in (the ones it was tuned for)
SEEDS = list(range(100))
EPISODES = 2                     # per seed, config, theta_plan and theta_exec
RUN_TAG = 104729                 # random streams of these runs, apart from the tuning ones
OPT_TOL = 1e-6                   # regret below this counts as an optimal action

KEYS = ["group", "config_id", "theta_plan", "theta_exec"]   # one row of summary.csv


# ---------------------------------------------------------------- inputs

def load_best_configs(env: str, algo: str, sims: int, eps: float | None = None,
                      p: float | None = None, tune_root: str = tune.OUT) -> list[dict]:
    """[{group, config_id, params}]: the single rank-1 config of tune.py (group = its uncertainty_budget, 0 for a
    non-robust planner)."""
    path = os.path.join(tune.result_dir(tune_root, algo, env, sims, eps, p), "top3.json")
    if not os.path.exists(path):
        eps_arg = "" if eps is None else f" --eps {eps:g}"
        power_arg = "" if p is None else f" --power {p:g}"
        raise SystemExit(f"{path} not found: run first  python experiments/tune.py --env {env} --algo {algo} "
                         f"--sims {sims}{eps_arg}{power_arg} --tune-root {tune_root}")
    with open(path) as f:
        best = next(entry for entry in json.load(f)["top"] if entry["rank"] == 1)
    return [{"group": tune.group_of(best["params"]), "config_id": algo, "params": best["params"]}]


def solve_models(env: str, configs: list[dict]) -> dict:
    """The Q* run_episode scores against: (theta_plan, eps of every config) for `regret`, (theta_exec, 0) for
    `regret_true`."""
    epsilons = {tune.group_of(c["params"]) for c in configs}
    planning_models = set(product(PLAN_THETAS[env], epsilons))
    execution_models = {(theta, 0.0) for theta in EXEC_THETAS[env]}
    needed = planning_models | execution_models
    return {(theta, eps): solve(make_env(env, theta), FIXED["gamma"], eps) for theta, eps in sorted(needed)}


def run_episode(job: dict) -> dict:
    """One episode: the planner plans on the nominal model theta_plan and its actions are executed in the real env
    theta_exec (a new search at every real step, only the root action is executed). Every executed action is scored
    twice with exact Q* from value iteration:
        regret       against Q*(theta_plan, eps): the problem the planner is given (robust if eps > 0)
        regret_true  against Q*(theta_exec, 0):   how good the action really is in the env it is executed in
    """
    # Keep the random streams independent and reproducible across worker counts.
    sequence = np.random.SeedSequence([job["seed"], job["episode"], RUN_TAG])
    env_seed, plan_seed, planner_seed = (
        int(stream.generate_state(1)[0]) for stream in sequence.spawn(3)
    )
    config = job["config"]
    q_target = tune.TRUTH[job["theta_plan"], tune.group_of(config)]
    q_true = tune.TRUTH[job["theta_exec"], 0.0]

    real_env = make_env(job["env"], job["theta_exec"], seed=env_seed)   # where the actions are executed
    plan_env = make_env(job["env"], job["theta_plan"], seed=plan_seed)  # the model the planner searches on
    planner = make_planner(job["algo"], plan_env, **config, seed=planner_seed)
    real_env.reset(seed=env_seed)

    reward = 0.0
    disc_reward = 0.0
    discount = 1.0
    steps = 0
    regrets, regrets_true = [], []
    start = time.time()
    while True:
        state = real_env.s
        set_state(plan_env, state, real_env.t)   # the planning model starts from the real state
        action = planner.plan(plan_env)
        regrets.append(regret(q_target, state, action))
        regrets_true.append(regret(q_true, state, action))

        _, step_reward, terminated, truncated, _ = real_env.step(action)
        reward += step_reward
        disc_reward += discount * step_reward
        discount *= config["gamma"]
        steps += 1
        if terminated or truncated:
            break
    elapsed = time.time() - start

    return {
        # which run
        "env": job["env"], "algo": job["algo"], "config_id": job["config_id"],
        # seeds: (seed, episode) -> the three random streams below
        "seed": job["seed"], "episode": job["episode"],
        "env_seed": env_seed, "plan_seed": plan_seed, "planner_seed": planner_seed,
        # models: the planner plans on theta_plan, its actions are executed in theta_exec
        "theta_plan": job["theta_plan"], "theta_exec": job["theta_exec"],
        # planner parameters
        **config,
        # results of the execution
        "success": float(reward > 0), "reward": reward, "disc_reward": disc_reward, "steps": steps,
        "regret_true": np.mean(regrets_true), "regret": np.mean(regrets),
        "opt_rate": np.mean(np.array(regrets_true) < OPT_TOL),
        "time_per_search": elapsed / steps,
    }


def run_all(env: str, algo: str, configs: list[dict], workers: int, truth: dict,
            seeds: list[int] = SEEDS) -> pd.DataFrame:
    """Run every episode in parallel, then restore a deterministic row order."""
    combinations = product(configs, PLAN_THETAS[env], EXEC_THETAS[env], seeds, range(EPISODES))
    jobs = [
        {
            "env": env,
            "algo": algo,
            "config_id": config["config_id"],
            "config": config["params"],
            "theta_plan": theta_plan,
            "theta_exec": theta_exec,
            "seed": seed,
            "episode": episode,
        }
        for config, theta_plan, theta_exec, seed, episode in combinations
    ]
    print(f"{len(configs)} configs x {len(PLAN_THETAS[env])} theta_plan x {len(EXEC_THETAS[env])} theta_exec "
          f"x {len(seeds)} seeds x {EPISODES} episodes = {len(jobs)} episodes", flush=True)

    rows, start = [], time.time()
    with Pool(workers, initializer=init_worker, initargs=(truth,)) as pool:
        for done, row in enumerate(pool.imap_unordered(run_episode, jobs, chunksize=2), 1):
            rows.append(row)
            if done % max(1, len(jobs) // 10) == 0:
                print(f"  {done}/{len(jobs)}  ({time.time() - start:.0f}s)", flush=True)

    episodes = pd.DataFrame(rows)
    labels = pd.DataFrame([{k: c[k] for k in ("config_id", "group")} for c in configs])
    episodes = labels.merge(episodes, on="config_id")
    return episodes.sort_values(["group", "theta_plan", "theta_exec", "seed", "episode"]).reset_index(drop=True)


def summarize(episodes: pd.DataFrame) -> pd.DataFrame:
    """One row per (config, theta_plan, theta_exec). Means over episodes, standard errors over per-seed means."""
    # Episodes sharing a seed contribute one observation to the standard error.
    metrics = ["success", "reward", "disc_reward", "regret_true"]
    per_seed = episodes.groupby([*KEYS, "seed"])[metrics].mean()
    errors = per_seed.groupby(KEYS).sem().fillna(0.0).add_suffix("_se")
    by_config = episodes.groupby(KEYS)
    means = by_config.agg(
        success_rate=("success", "mean"), mean_reward=("reward", "mean"), mean_disc_reward=("disc_reward", "mean"),
        mean_regret_true=("regret_true", "mean"), mean_regret=("regret", "mean"), opt_rate=("opt_rate", "mean"),
        mean_steps=("steps", "mean"), time_per_search=("time_per_search", "mean"),
        n_seeds=("seed", "nunique"), n_episodes=("success", "size"))
    param_columns = [name for name in PARAM_NAMES if name in episodes.columns]
    params = by_config[param_columns].first()
    return params.join(means).join(errors).reset_index()


def save_tables(out_dir, episodes, summary):
    os.makedirs(out_dir, exist_ok=True)
    for filename, data in (("episodes.csv", episodes), ("summary.csv", summary)):
        target = os.path.join(out_dir, filename)
        temporary = target + ".tmp"
        data.to_csv(temporary, index=False)
        os.replace(temporary, target)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", required=True, choices=sorted(tune.ENVS))
    parser.add_argument("--algo", required=True, choices=sorted(tune.PLANNERS))
    parser.add_argument("--sims", type=int, default=100, help="simulations per search (must have been tuned)")
    parser.add_argument("--tune-sims", type=int, help="reuse parameters tuned at this simulation budget")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--seeds", type=int, default=len(SEEDS), help="number of evaluation seeds")
    parser.add_argument("--eps", type=float, default=None, help="run the config tuned with this fixed eps")
    parser.add_argument("--power", type=float, help="load the config tuned with this fixed p")
    parser.add_argument("--tune-root", default=tune.OUT)
    parser.add_argument("--run-root", default=OUT)
    tune.add_theta_args(parser)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    if args.tune_sims is not None and args.tune_sims < 1:
        parser.error("--tune-sims must be positive")
    return args


def main() -> None:
    args = _parse_args()
    tune.apply_theta_args(args)

    tuning_budget = args.tune_sims if args.tune_sims is not None else args.sims
    configs = load_best_configs(args.env, args.algo, tuning_budget, args.eps, args.power, args.tune_root)
    if tuning_budget != args.sims:
        for config in configs:
            config["params"]["num_simulations"] = args.sims
    truth = solve_models(args.env, configs)
    episodes = run_all(args.env, args.algo, configs, args.workers, truth, list(range(args.seeds)))
    summary = summarize(episodes)
    if tuning_budget != args.sims:
        episodes["tuning_num_simulations"] = tuning_budget
        summary["tuning_num_simulations"] = tuning_budget

    out_dir = tune.result_dir(args.run_root, args.algo, args.env, args.sims, args.eps, args.power)
    save_tables(out_dir, episodes, summary)

    for theta_plan, rows in summary.groupby("theta_plan"):
        table = rows.pivot(index="config_id", columns="theta_exec", values="success_rate").round(3)
        print(f"\nsuccess rate, plan on theta = {theta_plan}  (columns: theta_exec)\n{table.to_string()}")
    print(f"\nsaved {out_dir}")


if __name__ == "__main__":
    main()
