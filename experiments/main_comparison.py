import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

import tune

PLAN = {"gambler": (0.2, 0.4, 0.6, 0.8), "frozen_lake": (0.2, 0.3, 0.4, 0.5)}
PLAN["cliffwalking"] = PLAN["frozen_lake"]
# American Option main-comparison plan models for the current retune.
PLAN["american_option"] = (0.1, 0.3, 0.5)
PLAN["inventory"] = tuple(tune.THETAS["inventory"])
EXEC = tuple(i / 10 for i in range(1, 9))
INVENTORY_EXEC = tuple(tune.EXEC_THETAS["inventory"])
ROOT = Path(tune.ROOT)
NON_ROBUST = {"uct", "stochastic-power-uct", "gs-power-uct", "gsf-power-uct"}


def tune_pairs(env, algo, sims, theta_plan, pairs, workers):
    """Preserve each execution model's state set and finalist ranking."""
    tune.THETAS[env] = [theta_plan]
    tune.EXEC_THETAS[env] = list(pairs)
    truth = tune.solve_models(env)
    states = {theta: tune.scored_states({theta: q}) for theta, q in truth.items()}
    configs = dict(enumerate(tune.make_configs(algo, sims)))
    screen = tune.evaluate(env, algo, configs, tune.SCREEN_SEEDS, "screen", workers, truth)
    screened = {}
    candidates = {}
    for theta, rows in screen.groupby("theta_exec"):
        rows = rows[rows.state.isin(states[theta])]
        ranks = tune.rank(tune.summarize(rows))
        finalists = set(ranks.loc[ranks["rank"] <= tune.REFINE_TOP, "config_id"])
        screened[theta] = rows, ranks, finalists
        for config_id in finalists:
            candidates.setdefault(config_id, set()).update(states[theta])
    subsets = {i: sorted(roots) for i, roots in candidates.items()}
    refine = tune.evaluate(env, algo, {i: configs[i] for i in subsets}, tune.REFINE_SEEDS,
                           "refine", workers, truth, states_by_config=subsets)
    for theta, pair in pairs.items():
        rows, ranks, finalists = screened[theta]
        refined = refine[refine.theta_exec.eq(theta) & refine.state.isin(states[theta])
                         & refine.config_id.isin(finalists)]
        pooled = tune.rank(tune.summarize(pd.concat([rows[rows.config_id.isin(finalists)], refined])))
        results = pd.concat([pooled.assign(refined=True), ranks[~ranks.config_id.isin(finalists)].assign(refined=False)])
        tune.EXEC_THETAS[env] = [theta]
        tune.save(env, algo, sims, pd.concat([rows, refined]), results, out=pair / "tune")

def has_tuned(pair, env, algo, sims, theta_plan, theta_exec):
    path = Path(tune.result_dir(pair / "tune", algo, env, sims)) / "top3.json"
    try:
        data = json.loads(path.read_text())
        return (data["env"] == env and data["algo"] == algo and data["num_simulations"] == sims
                and data["thetas_plan"] == [theta_plan] and data["thetas_exec"] == [theta_exec]
                and any(entry["rank"] == 1 for entry in data["top"]))
    except (OSError, ValueError, KeyError):
        return False

def valid_summary(rows, algo, theta_plan, theta_exec, sims, seeds):
    return (len(rows) == 1 and rows.theta_plan.iat[0] == theta_plan
            and rows.theta_exec.iat[0] == theta_exec and rows.num_simulations.iat[0] == sims
            and rows.config_id.iat[0] == algo and rows.n_seeds.iat[0] == seeds
            and pd.notna(rows.mean_reward.iat[0]))

def is_frozen_lake_substitute(rows, algo, theta_plan, theta_exec, sims):
    if algo not in NON_ROBUST or "comparison_num_simulations" not in rows.columns:
        return False
    if len(rows) != 1 or rows.comparison_num_simulations.iat[0] != sims:
        return False
    if "n_episodes" not in rows.columns or rows.n_episodes.iat[0] != 200:
        return False
    if sims == 1024 and theta_plan == 0.5:
        return valid_summary(rows, algo, theta_plan, theta_exec, 1000, 100)
    if sims == 2048 and (theta_exec <= 0.5 or theta_plan == 0.5):
        return valid_summary(rows, algo, theta_plan, theta_exec, 2000, 100)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    parser.add_argument("--workers", type=int, default=workers)
    parser.add_argument("--envs", nargs="+", choices=PLAN, default=["gambler", "frozen_lake"])
    parser.add_argument("--plans", nargs="+", type=float, help="run only these planning parameters")
    parser.add_argument("--algos", nargs="+", choices=tune.PLANNERS, default=list(tune.PLANNERS))
    parser.add_argument("--sims", nargs="+", type=int, choices=[2**i for i in range(4, 12)],
                        default=[2**i for i in range(4, 12)])
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/results/main_comparision/per_theta_pair")
    parser.add_argument("--summary-out", type=Path, help="write the aggregate CSV to this path")
    parser.add_argument("--use-frozen-lake-substitutes", action="store_true",
                        help="use the imported 1000/2000-simulation non-robust Frozen Lake results")
    args = parser.parse_args()
    if args.plans and any(set(args.plans) - set(PLAN[env]) for env in args.envs):
        parser.error("--plans must be valid for every selected environment")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary_out = args.summary_out or output / "mean_reward.csv"
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    averages = []
    for sims in args.sims:
        for env in args.envs:
            plans = args.plans or PLAN[env]
            executions = INVENTORY_EXEC if env == "inventory" else EXEC
            for algo in args.algos:
                rewards = []
                n_substitutes = 0
                for theta_plan in plans:
                    pairs = {theta: output / env / f"plan{theta_plan:g}" / f"exec{theta:g}" for theta in executions}
                    summaries = {theta: Path(tune.result_dir(pair / "run", algo, env, sims)) / "summary.csv"
                                 for theta, pair in pairs.items()}
                    shared = env in {"american_option", "inventory"} or (sims > 128 and env != "cliffwalking")
                    seeds = 50 if shared else 100
                    cached = {
                        theta: pd.read_csv(path) for theta, path in summaries.items()
                        if path.is_file()
                        and (env != "american_option" or path.with_name("episodes.csv").is_file())
                    }
                    substitutes = {
                        theta for theta, rows in cached.items()
                        if args.use_frozen_lake_substitutes and env == "frozen_lake"
                        and is_frozen_lake_substitute(rows, algo, theta_plan, theta, sims)
                    }
                    n_substitutes += len(substitutes)
                    pending = {theta: pair for theta, pair in pairs.items()
                               if theta not in substitutes and (theta not in cached or
                                   not valid_summary(cached[theta], algo, theta_plan, theta, sims, seeds))}
                    if shared:
                        missing = {theta: pair for theta, pair in pending.items()
                                   if not has_tuned(pair, env, algo, sims, theta_plan, theta)}
                        if missing:
                            print(f"Shared tuning: {env} {algo} N={sims} plan={theta_plan:g} exec={list(missing)}",
                                  flush=True)
                            tune_pairs(env, algo, sims, theta_plan, missing, args.workers)
                    for theta_exec, pair in pairs.items():
                        summary = summaries[theta_exec]
                        if theta_exec in pending:
                            print(f"{env} {algo} N={sims} plan={theta_plan:g} exec={theta_exec:g}", flush=True)
                            settings = dict(
                                ENVS=env, ALGOS=algo, SIMS=str(sims), WORKERS=str(args.workers),
                                THETA_PLAN=str(theta_plan), THETA_EXEC=str(theta_exec), EPS="none", P_VALUES="none",
                                TUNE_ROOT=str(pair / "tune"), RUN_ROOT=str(pair / "run"),
                                SKIP_TUNE="1" if shared or (
                                    env == "cliffwalking" and has_tuned(pair, env, algo, sims, theta_plan, theta_exec)
                                ) else "", EVAL_SEEDS=str(seeds),
                                LOG_DIR=str(ROOT / "experiments/logs/main_comparison" / env / pair.parent.name / pair.name),
                                PATH=f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
                            )
                            if os.name == "nt":
                                command = [sys.executable, "-u"]
                                flags = ["--env", env, "--algo", algo, "--sims", str(sims),
                                         "--workers", str(args.workers), "--theta-plan", str(theta_plan),
                                         "--theta-exec", str(theta_exec), "--tune-root", settings["TUNE_ROOT"]]
                                if not settings["SKIP_TUNE"]:
                                    subprocess.run([*command, "experiments/tune.py", *flags], cwd=ROOT, check=True)
                                subprocess.run([*command, "experiments/run.py", *flags, "--seeds", str(seeds),
                                                "--run-root", settings["RUN_ROOT"]], cwd=ROOT, check=True)
                            else:
                                subprocess.run(["bash", "scripts/run_pipeline.sh"], cwd=ROOT,
                                               env={**os.environ, **settings}, check=True)
                            cached[theta_exec] = pd.read_csv(summary)
                        rows = cached[theta_exec]
                        if theta_exec not in substitutes and not valid_summary(
                                rows, algo, theta_plan, theta_exec, sims, seeds):
                            raise ValueError(f"Unexpected pair summary in {summary}")
                        rewards.append(rows.mean_reward.iat[0])
                averages.append({"env": env, "algo": algo, "num_simulations": sims,
                                 "n_pairs": len(rewards), "average_mean_reward": sum(rewards) / len(rewards)})
                if args.use_frozen_lake_substitutes:
                    averages[-1]["n_substituted_pairs"] = n_substitutes
                temporary = summary_out.with_name(summary_out.name + ".tmp")
                pd.DataFrame(averages).to_csv(temporary, index=False)
                temporary.replace(summary_out)
    print(f"Main Comparison complete. Results in {summary_out}", flush=True)


if __name__ == "__main__":
    main()
