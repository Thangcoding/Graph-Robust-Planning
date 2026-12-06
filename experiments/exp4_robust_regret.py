"""Measure root robust regret under execution-model mismatch.

Each planner builds its tree at theta_plan. Its chosen root action is scored
by exact robust value iteration at theta_exec using the configuration's TV
budget. For each fixed epsilon, tune exploration constant and power per
model pair, then evaluate the best configuration on independent seeds.
Reuse root actions across execution models when the planning inputs match.
Aggregate regret by averaging the execution settings within each seed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tune  # noqa: E402
from src.envs import Inventory  # noqa: E402
from value_iteration import solve  # noqa: E402

# at module level: the worker processes import this file again, they would not see a change made in main()
tune.ENVS["inventory"] = (Inventory, "lam")

ALGOS = ["robust-uct", "gs-robust-uct", "gsf-robust-uct", "gsf-robust-uct-plus"]
# Planning models match Exp3 (wall-clock time per search).
THETA_PLAN = {"frozen_lake": 0.1, "cliffwalking": 0.1, "gambler": 0.7,
              "american_option": 0.2, "inventory": 10.0}
SIMS = [2 ** exponent for exponent in range(4, 12)]
THETA_EXEC = [i / 10 for i in range(1, 9)]
BUDGETS = [0.1, 0.3, 0.5]
DEFAULT_STATE_LIMITS = {"frozen_lake": 10}
EVAL_SEEDS = 50
EVAL_TAG = 15485863   # eval searches get their own random streams, apart from tune (TUNE_TAG) and run (RUN_TAG)
OPT_TOL = 1e-6        # robust regret below this counts as a robust-optimal action
OUT = os.path.join(tune.ROOT, "experiments", "results", "experiement_4", "frozen10_seeds50")

def root_states(robust_models: dict, n: int | None) -> list[int]:
    states = tune.scored_states(robust_models) or sorted(next(iter(robust_models.values())))
    if n is None or n >= len(states):
        return states
    return sorted(int(s) for s in np.random.default_rng(0).choice(states, size=n, replace=False))


# ---------------------------------------------------------------- tune (tune.py rounds, robust regret as the score)

def tune_robust(env, algo, sims, eps, states, workers, truth, actions):
    configs = dict(enumerate(tune.make_configs(algo, sims, eps)))

    def score(configs, seeds, stage):
        searches = evaluate(env, algo, configs, states, seeds, workers, truth, stage, tune.TUNE_TAG, actions)
        return searches.assign(regret_true=searches.robust_regret)

    screen = score(configs, tune.SCREEN_SEEDS, "screen")
    screened = tune.rank(tune.summarize(screen))
    finalists = screened[screened["rank"] <= tune.REFINE_TOP].config_id.tolist()
    refine = score({i: configs[i] for i in finalists}, tune.REFINE_SEEDS, "refine")
    pooled = tune.rank(tune.summarize(pd.concat([screen[screen.config_id.isin(finalists)], refine])))
    dropped = screened[~screened.config_id.isin(finalists)]
    results = pd.concat([pooled.assign(refined=True), dropped.assign(refined=False)], ignore_index=True)
    return pd.concat([screen, refine], ignore_index=True), results


def save_tune(out_dir: str, env: str, algo: str, sims: int, theta_exec: float, states: list[int], searches, results) -> None:
    os.makedirs(out_dir, exist_ok=True)
    searches.to_csv(os.path.join(out_dir, "searches.csv"), index=False)
    results.sort_values("rank").to_csv(os.path.join(out_dir, "results.csv"), index=False)
    summary = {"env": env, "algo": algo, "num_simulations": sims, "theta_plan": tune.THETAS[env][0],
               "theta_exec": theta_exec, "score": "robust regret at the root", "states": states, "top": tune.top_configs(results)}
    temporary = os.path.join(out_dir, "top3.json.tmp")
    with open(temporary, "w") as f:
        json.dump(summary, f, indent=2)
    os.replace(temporary, os.path.join(out_dir, "top3.json"))


# ---------------------------------------------------------------- eval

def search_once(job: dict) -> tuple:
    seeds = np.random.SeedSequence([job["seed"], job["state"], round(job["theta_plan"] * 1e6), job["tag"]]).spawn(2)
    env_seed, planner_seed = (int(s.generate_state(1)[0]) for s in seeds)
    plan_env = tune.make_env(job["env"], job["theta_plan"], seed=env_seed)
    plan_env.reset(seed=env_seed)
    tune.set_state(plan_env, job["state"])
    planner = tune.make_planner(job["algo"], plan_env, **job["config"], seed=planner_seed)
    return planner.plan(plan_env), env_seed, planner_seed


def score_action(job, outcome, truth):
    action, env_seed, planner_seed = outcome
    config = job["config"]
    robust = truth["robust"][config["uncertainty_budget"]]
    r_rob = tune.regret(robust, job["state"], action)
    return {**config, "config_id": job["config_id"], "round": job["round"],
            "theta_plan": job["theta_plan"], "theta_exec": truth["theta_exec"],
            "seed": job["seed"], "state": job["state"], "action": action, "env_seed": env_seed,
            "planner_seed": planner_seed, "robust_regret": r_rob, "robust_opt": float(r_rob < OPT_TOL),
            "nominal_regret": tune.regret(truth["nominal"], job["state"], action)}


def action_key(algo, config, tag, state, seed):
    # Plus derives its effective depth from num_simulations and gamma.
    params = tuple(sorted((name, value) for name, value in config.items()
                          if name != "max_depth" or algo != "gsf-robust-uct-plus"))
    return params, tag, state, seed


def load_actions(directory, algo, theta_plan, tag, actions):
    path = os.path.join(directory, "searches.csv")
    if not os.path.isfile(path):
        return
    searches = pd.read_csv(path, float_precision="round_trip")
    params = [name for name in tune.PARAM_NAMES if name in searches.columns]
    columns = [*params, "theta_plan", "state", "seed", "action", "env_seed", "planner_seed"]
    for row in searches[columns].itertuples(index=False, name=None):
        plan, state, seed, *outcome = row[len(params):]
        if plan != theta_plan:
            raise ValueError(f"Unexpected theta_plan in {path}")
        key = action_key(algo, dict(zip(params, row)), tag, state, seed)
        outcome = tuple(outcome)
        if actions.setdefault(key, outcome) != outcome:
            raise ValueError(f"Conflicting cached searches in {path}")


def evaluate(env, algo, configs, states, seeds, workers, truth, stage, tag, actions):
    jobs = [{"env": env, "algo": algo, "config": config, "config_id": config_id,
             "theta_plan": tune.THETAS[env][0], "state": state, "seed": seed, "round": stage, "tag": tag}
            for config_id, config in configs.items() for state in states for seed in seeds]
    keys = [action_key(algo, job["config"], tag, job["state"], job["seed"]) for job in jobs]
    missing = {key: job for key, job in zip(keys, jobs) if key not in actions}
    print(f"[{stage}] {len(configs)} configs, {len(jobs)} scores, {len(missing)} new searches", flush=True)
    if missing:
        with Pool(min(workers, len(missing))) as pool:
            outcomes = pool.imap(search_once, missing.values(), chunksize=4)
            for done, (key, outcome) in enumerate(zip(missing, outcomes), 1):
                actions[key] = outcome
                if done % max(1, len(missing) // 10) == 0:
                    print(f"  {done}/{len(missing)}", flush=True)
    rows = [score_action(job, actions[key], truth) for key, job in zip(keys, jobs)]
    return pd.DataFrame(rows).sort_values(["state", "seed"]).reset_index(drop=True)


def summarize(searches: pd.DataFrame, config: dict, env: str, algo: str) -> pd.DataFrame:
    """One row: per-state means averaged over the states; SE over the seeds of the per-seed state average."""
    metrics = ["robust_regret", "nominal_regret", "robust_opt"]
    per_state = searches.groupby("state")[metrics].mean().mean()
    per_seed = searches.groupby("seed")[metrics].mean()
    row = {"env": env, "algo": algo, "theta_plan": tune.THETAS[env][0], "theta_exec": searches.theta_exec.iat[0], **config,
           **{f"mean_{m}": per_state[m] for m in metrics},
           **{f"{m}_se": per_seed[m].sem() for m in metrics},
           "n_states": searches.state.nunique(), "n_seeds": searches.seed.nunique()}
    return pd.DataFrame([row])


def aggregate_results(out, envs, algorithms, sims_values, budgets, theta_plan, n_seeds):
    """Average the full execution grid within each seed before estimating SE."""
    records = []
    for env in envs:
        plan = THETA_PLAN[env] if theta_plan is None else theta_plan
        for algo in algorithms:
            for sims in sims_values:
                for eps in budgets:
                    directories = []
                    for theta_exec in THETA_EXEC:
                        pair = os.path.join(out, env, f"plan{plan:g}", f"exec{theta_exec:g}", "run")
                        directories.append(tune.result_dir(pair, algo, env, sims, eps))
                    if not all(os.path.isfile(os.path.join(d, "summary.csv")) for d in directories):
                        continue
                    seed_means = []
                    for theta_exec, directory in zip(THETA_EXEC, directories):
                        source = os.path.join(directory, "searches.csv")
                        searches = pd.read_csv(source, usecols=["seed", "state", "theta_exec", "robust_regret"])
                        scores = searches.groupby("seed").robust_regret.mean()
                        if (list(scores.index) != list(range(n_seeds)) or not searches.theta_exec.eq(theta_exec).all()
                                or searches.duplicated(["seed", "state"]).any()
                                or len(searches) != n_seeds * searches.state.nunique()):
                            raise ValueError(f"Unexpected evaluation grid in {source}")
                        seed_means.append(scores)
                    per_seed = pd.concat(seed_means, axis=1).mean(axis=1)
                    records.append([env, algo, plan, sims, eps, len(THETA_EXEC), n_seeds,
                                    per_seed.mean(), per_seed.sem()])
    columns = ["env", "algo", "theta_plan", "num_simulations", "uncertainty_budget",
               "n_theta_exec", "n_seeds", "mean_robust_regret", "robust_regret_se"]
    os.makedirs(out, exist_ok=True)
    temporary = os.path.join(out, "robust_regret_average.csv.tmp")
    summary = os.path.join(out, "robust_regret_average.csv")
    pd.DataFrame(records, columns=columns).to_csv(temporary, index=False)
    os.replace(temporary, summary)
    print(f"Saved {len(records)} complete groups to {summary}", flush=True)


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--envs", nargs="+", default=["frozen_lake", "gambler"], choices=sorted(tune.ENVS))
    parser.add_argument("--algos", nargs="+", default=ALGOS,
                        choices=[*ALGOS, "robust-uct-ms", "gs-robust-uct-ms"])
    parser.add_argument("--sims", nargs="+", type=int, default=SIMS)
    parser.add_argument("--eps", type=float, nargs="+", default=BUDGETS, help="fixed TV budgets to run")
    parser.add_argument("--aggregate-only", action="store_true", help="rebuild averages from saved evaluation searches")
    parser.add_argument("--theta-exec", nargs="+", type=float, default=THETA_EXEC)
    parser.add_argument("--theta-plan", type=float, default=None, help="default: THETA_PLAN of the env")
    parser.add_argument("--states", type=int,
                        help="override root state limit (default: 10 for Frozen Lake, all scored states elsewhere)")
    parser.add_argument("--seeds", type=int, default=EVAL_SEEDS, help="eval seeds per state")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()
    if args.seeds < 2:
        parser.error("--seeds must be at least 2 to estimate standard error")
    if args.states is not None and args.states < 1:
        parser.error("--states must be positive")

    if not args.aggregate_only:
        for env in args.envs:
            theta = THETA_PLAN[env] if args.theta_plan is None else args.theta_plan
            state_limit = args.states if args.states is not None else DEFAULT_STATE_LIMITS.get(env)
            tune.THETAS[env] = [theta]
            models = {}
            for theta_exec in args.theta_exec:
                model = tune.make_env(env, theta_exec)
                robust = {eps: solve(model, tune.FIXED["gamma"], eps) for eps in sorted(set(BUDGETS) | set(args.eps))}
                truth = {"robust": robust, "nominal": solve(model, tune.FIXED["gamma"], 0.0),
                         "theta_exec": theta_exec}
                models[theta_exec] = truth, root_states(robust, state_limit)

            def pair_dir(theta_exec, stage, algo, sims, eps):
                root = os.path.join(args.out, env, f"plan{theta:g}", f"exec{theta_exec:g}", stage)
                return tune.result_dir(root, algo, env, sims, eps)

            saved_pairs = sorted((Path(args.out) / env / f"plan{theta:g}").glob("exec*"))
            for sims in args.sims:
                for algo in args.algos:
                    for eps in args.eps:
                        print(f"==== {env} | {algo} | sims {sims} | eps {eps:g} ====", flush=True)
                        actions = {}
                        for pair in saved_pairs:
                            for stage, tag in (("tune", tune.TUNE_TAG), ("run", EVAL_TAG)):
                                directory = tune.result_dir(str(pair / stage), algo, env, sims, eps)
                                load_actions(directory, algo, theta, tag, actions)
                        for theta_exec, (truth, states) in models.items():
                            print(f"plan={theta:g}, exec={theta_exec:g}, {len(states)} root states", flush=True)
                            tune_dir = pair_dir(theta_exec, "tune", algo, sims, eps)
                            tune_path = os.path.join(tune_dir, "top3.json")
                            if not os.path.exists(tune_path):
                                searches, results = tune_robust(env, algo, sims, eps, states, args.workers, truth, actions)
                                save_tune(tune_dir, env, algo, sims, theta_exec, states, searches, results)
                            run_dir = pair_dir(theta_exec, "run", algo, sims, eps)
                            summary_path = os.path.join(run_dir, "summary.csv")
                            if os.path.exists(summary_path):
                                print("already run", run_dir, flush=True)
                                continue
                            with open(tune_path) as file:
                                config = next(entry for entry in json.load(file)["top"] if entry["rank"] == 1)["params"]
                            if algo == "gsf-robust-uct-plus":
                                config["max_depth"] = tune.PLANNERS[algo].config_cls(**config).max_depth
                            searches = evaluate(env, algo, {0: config}, states, range(args.seeds), args.workers,
                                                truth, "eval", EVAL_TAG, actions)
                            summary = summarize(searches, config, env, algo)
                            os.makedirs(run_dir, exist_ok=True)
                            searches.to_csv(os.path.join(run_dir, "searches.csv"), index=False)
                            temporary = summary_path + ".tmp"
                            summary.to_csv(temporary, index=False)
                            os.replace(temporary, summary_path)
                            print(summary[["uncertainty_budget", "mean_robust_regret", "robust_regret_se"]]
                                  .round(5).to_string(index=False), flush=True)
    aggregate_results(args.out, args.envs, args.algos, args.sims, args.eps, args.theta_plan, args.seeds)
    print("exp4 done", flush=True)


if __name__ == "__main__":
    main()
