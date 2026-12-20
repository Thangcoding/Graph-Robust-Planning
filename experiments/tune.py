"""Select planner parameters by minimizing mean regret across model pairs.

Screen the full grid, refine the best candidates on fresh seeds, then write
the top configurations to top3.json for run.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.algorithms import PLANNERS, make_planner  # noqa: E402
from src.envs import AmericanOption, CliffWalking, FrozenLake, Gambler, Inventory  # noqa: E402
from value_iteration import solve  # noqa: E402

OUT = os.path.join(ROOT, "experiments", "tune_config")

# planner name -> folder name of its results (the planner's source file name)
ALGO_DIRS = {"uct": "uct", "stochastic-power-uct": "st_power_uct",
             "gs-power-uct": "gs_power_uct", "gsf-power-uct": "gs_power_uct_f",
             "robust-uct": "robust_uct", "gs-robust-uct": "gs_robust_uct", "gsf-robust-uct": "gs_robust_uct_f"}


def result_dir(root: str, algo: str, env: str, sims: int, eps: float | None = None, p: float | None = None) -> str:
    """<root>/<algo folder>/<env>/sims<sims>[/eps<eps>]: the layout of both tune_config/ and results/."""
    out = os.path.join(root, ALGO_DIRS.get(algo, algo.replace("-", "_")), env, f"sims{sims}")
    if eps is not None:
        out = os.path.join(out, f"eps{eps:g}")
    return out if p is None else os.path.join(out, f"p{p:g}")

# ---------------------------------------------------------------- settings

# env name -> (class, name of its model parameter theta)
ENVS = {"gambler": (Gambler, "p_h"), "frozen_lake": (FrozenLake, "slip_rate"),
        "cliffwalking": (CliffWalking, "slip_rate"), "american_option": (AmericanOption, "p_up"),
        "inventory": (Inventory, "lam")}
# nominal models the planners plan on, and the real envs their actions are scored in (run.py uses the same ones)
THETAS = {"gambler": [0.4, 0.6, 0.8], "frozen_lake": [0.1, 0.2, 0.3, 0.4],
          "cliffwalking": [0.1, 0.2, 0.3, 0.4], "american_option": [0.2, 0.4, 0.6, 0.8],
          "inventory": [10.0, 8.0, 12.0]}
EXEC_THETAS = {
    "gambler": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    "frozen_lake": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    "cliffwalking": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    "american_option": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    "inventory": [float(n) for n in range(6, 15)],
}

# values tried for the hyper-parameters a planner has; the others are not searched
SEARCH_SPACE = {
    "exploration_const": [0.1, 0.25, 0.5, 1.0, 2.0],
    "p": [1, 4, 8, 16, 32, np.inf],
    "uncertainty_budget": [0.05, 0.1, 0.2, 0.3, 0.5],
}
# same for every config
FIXED = {"gamma": 0.99, "rollout_depth": 100, "max_depth": 50, "final_action": "most_visited",
         "uncertainty_type": "tv"}
PARAM_NAMES = ["num_simulations", *SEARCH_SPACE, *FIXED]   # planner parameters, one column each in the tables

SCREEN_SEEDS = [0, 1, 2, 3, 4]
REFINE_SEEDS = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
REFINE_TOP = 8      # configs that go to round 2
TOP_K = 3           # configs that are kept
TUNE_TAG = 7919     # tuning searches get their own random streams
FLAT_TOL = 1e-6     # a state whose Q* values differ by less than this is not scored


# ---------------------------------------------------------------- environments

def make_env(env: str, theta: float, seed: int | None = None):
    env_class, parameter = ENVS[env]
    return env_class(**{parameter: theta}, seed=seed)


def set_state(env, state: int, t: int = 0) -> None:
    """Put a model in the given state (the gambler's legal bets depend on it)."""
    env.s, env.t = state, t
    if hasattr(env, "update_action_space"):
        env.update_action_space()


def make_configs(algo: str, sims: int, eps: float | None = None, p: float | None = None) -> list[dict]:
    """Every combination of the searched hyper-parameters that this planner's config has (uncertainty_budget fixed
    to eps when given)."""
    fields = PLANNERS[algo].config_cls.__dataclass_fields__
    space = SEARCH_SPACE.copy()
    if eps is not None:
        space["uncertainty_budget"] = [eps]
    if p is not None:
        if "p" not in fields or not p > 0:
            raise ValueError(f"{algo} requires a positive power parameter for --power")
        space["p"] = [p]
    searched = {name: values for name, values in space.items() if name in fields}
    fixed = {name: value for name, value in FIXED.items() if name in fields}

    # Grid order determines config_id, which breaks ties during ranking.
    configs = []
    for values in product(*searched.values()):
        parameters = dict(zip(searched, values))
        configs.append({**fixed, "num_simulations": sims, **parameters})
    return configs


def group_of(config: dict) -> float:
    """The uncertainty budget (0 for a planner without one)."""
    return config.get("uncertainty_budget", 0.0)


def params_of(row: pd.Series) -> dict:
    """The planner parameters of a result row, as plain Python values (ready for make_planner)."""
    return {name: row[name].item() if hasattr(row[name], "item") else row[name]
            for name in PARAM_NAMES if name in row.index}


# ---------------------------------------------------------------- exact values

TRUTH: dict = {}   # theta_exec -> {state: Q*(state, .) over the legal actions}; set in every worker process


def solve_models(env: str) -> dict:
    """Q* of every real env (ordinary value iteration: the true value of an action there)."""
    return {theta: solve(make_env(env, theta), FIXED["gamma"], 0.0) for theta in EXEC_THETAS[env]}


def init_worker(truth: dict) -> None:
    TRUTH.clear()
    TRUTH.update(truth)


def regret(q_star: dict, state: int, action: int) -> float:
    return float(q_star[state].max() - q_star[state][action])


def scored_states(truth: dict) -> list[int]:
    """The states where the actions really differ in at least one real env; elsewhere every action is optimal and
    the regret is always 0."""
    states = sorted(next(iter(truth.values())))
    return [s for s in states if any(q[s].max() - q[s].min() > FLAT_TOL for q in truth.values())]


# ---------------------------------------------------------------- searches

def search_once(job: dict) -> list[dict]:
    """One search from a fixed state of the nominal model; the root action is scored in every real env."""
    # All configurations use the same random streams for each state and model.
    theta_id = round(job["theta_plan"] * 1e6)
    sequence = np.random.SeedSequence([job["seed"], job["state"], theta_id, TUNE_TAG])
    env_seed, planner_seed = (int(stream.generate_state(1)[0]) for stream in sequence.spawn(2))
    config = job["config"]

    plan_env = make_env(job["env"], job["theta_plan"], seed=env_seed)
    plan_env.reset(seed=env_seed)
    set_state(plan_env, job["state"])
    planner = make_planner(job["algo"], plan_env, **config, seed=planner_seed)
    action = planner.plan(plan_env)

    search = {"config_id": job["config_id"], "round": job["round"],
              "seed": job["seed"], "env_seed": env_seed, "planner_seed": planner_seed,
              "theta_plan": job["theta_plan"], "state": job["state"], **config, "action": action}
    return [{**search, "theta_exec": theta, "regret_true": regret(q_star, job["state"], action)}
            for theta, q_star in TRUTH.items()]


def evaluate(env: str, algo: str, configs: dict[int, dict], seeds: list[int], round_name: str,
             workers: int, truth: dict, states_by_config: dict[int, list[int]] | None = None) -> pd.DataFrame:
    """One search per config, nominal theta, scored state and seed, in parallel."""
    if states_by_config is None:
        states = scored_states(truth)
        states_by_config = dict.fromkeys(configs, states)
    jobs = []
    for config_id, config in configs.items():
        states = states_by_config[config_id]
        for theta, state, seed in product(THETAS[env], states, seeds):
            jobs.append({
                "env": env,
                "algo": algo,
                "round": round_name,
                "config_id": config_id,
                "config": config,
                "theta_plan": theta,
                "state": state,
                "seed": seed,
            })
    print(f"[{round_name}] {len(configs)} configs, {len(jobs)} searches", flush=True)

    rows = []
    with Pool(workers, initializer=init_worker, initargs=(truth,)) as pool:
        for done, search_rows in enumerate(pool.imap_unordered(search_once, jobs, chunksize=8), 1):
            rows.extend(search_rows)
            if done % max(1, len(jobs) // 10) == 0:
                print(f"  {done}/{len(jobs)}", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- ranking

def summarize(searches: pd.DataFrame) -> pd.DataFrame:
    """One row per config. The mean regret is computed on each (theta_plan, theta_exec) pair, then averaged over the
    pairs, so every pair weighs the same. The standard error is over the per-seed values of that average."""
    pairs = ["theta_plan", "theta_exec"]
    searches = searches.sort_values(["config_id", *pairs, "seed", "state"])
    per_pair = searches.groupby(["config_id", *pairs]).regret_true.mean()
    seed_keys = ["config_id", "seed"]
    per_seed_pair = searches.groupby([*seed_keys, *pairs]).regret_true.mean()
    per_seed = per_seed_pair.groupby(seed_keys).mean()

    # Each search produces one row per execution model.
    by_config = searches.groupby("config_id")
    scores = pd.DataFrame({
        "mean_regret": per_pair.groupby("config_id").mean(),
        "regret_se": per_seed.groupby("config_id").sem().fillna(0.0),
        "n_searches": by_config.size() // searches.theta_exec.nunique(),
    })
    param_columns = [name for name in PARAM_NAMES if name in searches.columns]
    params = by_config[param_columns].first()
    return params.join(scores).reset_index()


def rank(summary: pd.DataFrame) -> pd.DataFrame:
    """Lowest mean regret first; config_id makes ties deterministic."""
    ranked = summary.sort_values(["mean_regret", "config_id"]).reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    return ranked


# ---------------------------------------------------------------- tuning

def tune(env: str, algo: str, sims: int, workers: int, eps: float | None = None,
         p: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (all searches, ranked results)."""
    configs = dict(enumerate(make_configs(algo, sims, eps, p)))
    truth = solve_models(env)

    # round 1: every config
    screen = evaluate(env, algo, configs, SCREEN_SEEDS, "screen", workers, truth)
    screened = rank(summarize(screen))

    # round 2: the best configs, on new seeds
    finalists = screened.loc[screened["rank"] <= REFINE_TOP, "config_id"].tolist()
    finalist_configs = {i: configs[i] for i in finalists}
    refine = evaluate(env, algo, finalist_configs, REFINE_SEEDS, "refine", workers, truth)

    # Only finalists are ranked again. Other configurations keep their screen ranks.
    finalist_screen = screen[screen.config_id.isin(finalists)]
    pooled_searches = pd.concat([finalist_screen, refine])
    pooled = rank(summarize(pooled_searches))
    dropped = screened[~screened.config_id.isin(finalists)]

    results = pd.concat([pooled.assign(refined=True), dropped.assign(refined=False)], ignore_index=True)
    return pd.concat([screen, refine], ignore_index=True), results


# ---------------------------------------------------------------- output

def top_configs(results: pd.DataFrame) -> list[dict]:
    """The TOP_K best configs: rank, parameters and score."""
    return [{"rank": int(row["rank"]), "params": params_of(row), "mean_regret": float(row["mean_regret"]),
             "regret_se": float(row["regret_se"]), "n_searches": int(row["n_searches"])}
            for _, row in results[results["rank"] <= TOP_K].sort_values("rank").iterrows()]


def save(env: str, algo: str, sims: int, searches: pd.DataFrame, results: pd.DataFrame,
         eps: float | None = None, p: float | None = None, out: str = OUT) -> str:
    out_dir = result_dir(out, algo, env, sims, eps, p)
    os.makedirs(out_dir, exist_ok=True)
    searches.to_csv(os.path.join(out_dir, "searches.csv"), index=False)
    results.sort_values("rank").to_csv(os.path.join(out_dir, "results.csv"), index=False)

    summary = {"env": env, "algo": algo, "num_simulations": sims, "thetas_plan": THETAS[env],
               "thetas_exec": EXEC_THETAS[env], "top": top_configs(results)}
    temporary = os.path.join(out_dir, "top3.json.tmp")
    with open(temporary, "w") as f:
        json.dump(summary, f, indent=2)
    os.replace(temporary, os.path.join(out_dir, "top3.json"))
    return out_dir


def add_theta_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--theta-plan", type=float, nargs="+", help="override the nominal models for this environment")
    parser.add_argument("--theta-exec", type=float, nargs="+", help="override the execution models for this environment")


def apply_theta_args(args: argparse.Namespace) -> None:
    if args.theta_plan is not None:
        THETAS[args.env] = args.theta_plan
    if args.theta_exec is not None:
        EXEC_THETAS[args.env] = args.theta_exec


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", required=True, choices=sorted(ENVS))
    parser.add_argument("--algo", required=True, choices=sorted(PLANNERS))
    parser.add_argument("--sims", type=int, default=100, help="simulations per search")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--eps", type=float, default=None,
                        help="fix uncertainty_budget to this value (output in sims<N>/eps<eps>/); default: tune it")
    parser.add_argument("--power", type=float, help="fix p to this value, including inf")
    parser.add_argument("--tune-root", default=OUT)
    add_theta_args(parser)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    apply_theta_args(args)

    searches, results = tune(args.env, args.algo, args.sims, args.workers, args.eps, args.power)
    out_dir = save(args.env, args.algo, args.sims, searches, results, args.eps, args.power, args.tune_root)

    best = results[results["rank"] <= TOP_K].sort_values("rank")
    columns = ["rank", "exploration_const", "p", "uncertainty_budget", "mean_regret", "regret_se", "n_searches"]
    table = best[[c for c in columns if c in best.columns]].round(5).to_string(index=False)
    print(f"\ntop {TOP_K}:\n{table}\n\nsaved {out_dir}")


if __name__ == "__main__":
    main()
