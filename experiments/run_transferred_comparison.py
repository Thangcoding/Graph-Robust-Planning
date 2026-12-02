"""Evaluate remaining pairs with their nearest available tuning checkpoint."""

import argparse
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from itertools import groupby
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import pandas as pd

import run
import tune
from main_comparison import EXEC, PLAN, ROOT, has_tuned, is_frozen_lake_substitute, valid_summary
from shared_episode_steps import evaluate_shared_steps

SOURCE_BUDGETS = {"gambler": {2048: (1024,)},
                  "cliffwalking": {2048: (1024,)},
                  "frozen_lake": {1024: (1024, 512), 2048: (2048, 1024, 512)},
                  "american_option": {1024: (1024, 512), 2048: (2048, 1024, 512)}}
AMERICAN_OPTION_EXCLUDED = {"gs-robust-uct", "gsf-robust-uct"}


def completed_summary(summary, env, sims, algo, plan, execution, seeds):
    if not (summary.is_file() and summary.with_name("episodes.csv").is_file()):
        return None
    rows = pd.read_csv(summary)
    if len(rows) == 1:
        saved_seeds = rows.n_seeds.iat[0]
        if (saved_seeds >= seeds and valid_summary(rows, algo, plan, execution, sims, saved_seeds)
                and rows.n_episodes.iat[0] == saved_seeds * run.EPISODES):
            return rows.iloc[0]
    if env == "frozen_lake" and is_frozen_lake_substitute(rows, algo, plan, execution, sims):
        return rows.iloc[0]
    return None


def backup_existing(output, env, sims, summary):
    for path in (summary, summary.with_name("episodes.csv")):
        if path.is_file():
            backup = output / f"{env}_{sims}_transfer_backup" / path.relative_to(output)
            backup.parent.mkdir(parents=True, exist_ok=True)
            if not backup.exists():
                shutil.copy2(path, backup)


def evaluate_groups(output, env, sims, pending, workers, seeds):
    for (algo, plan), candidates in groupby(pending, key=lambda item: item[:2]):
        files = {}
        configs = {}
        tuning_budgets = {}
        families = defaultdict(list)
        for _, _, execution, pair, summary, tuning_budget in candidates:
            if completed_summary(summary, env, sims, algo, plan, execution, seeds) is not None:
                continue
            config, = run.load_best_configs(env, algo, tuning_budget, tune_root=pair / "tune")
            config["params"]["num_simulations"] = sims
            files[execution] = summary
            configs[execution] = config
            tuning_budgets[execution] = tuning_budget
            families[tuple(sorted(config["params"].items()))].append(execution)
        if not families:
            continue
        run.PLAN_THETAS[env] = [plan]
        run.EXEC_THETAS[env] = list(files)
        truth = run.solve_models(env, list(configs.values()))
        jobs = [
            dict(env=env, algo=algo, theta_plan=plan, config=dict(params), executions=executions,
                 seed=seed, episode=episode)
            for seed in range(seeds) for episode in range(run.EPISODES)
            for params, executions in families.items()
        ]
        print(f"Shared steps | {env} | N={sims} | {algo} | plan={plan:g} | exec={list(files)} | "
              f"{len(families)} parameter groups | {len(jobs)} jobs", flush=True)
        rows = defaultdict(list)
        searches = separate_searches = 0
        start = perf_counter()
        with Pool(workers, initializer=tune.init_worker, initargs=(truth,)) as pool:
            for done, (episodes, used) in enumerate(pool.imap_unordered(evaluate_shared_steps, jobs), 1):
                searches += used
                separate_searches += sum(episode["steps"] for episode in episodes)
                for episode in episodes:
                    execution = episode["theta_exec"]
                    rows[execution].append(episode)
                    if len(rows[execution]) == seeds * run.EPISODES:
                        summary = files[execution]
                        data = pd.DataFrame(rows[execution]).sort_values(["seed", "episode"])
                        data.insert(0, "group", configs[execution]["group"])
                        combined = run.summarize(data)
                        for table in (data, combined):
                            table["tuning_num_simulations"] = tuning_budgets[execution]
                            table["evaluation_mode"] = "shared_steps"
                        backup_existing(output, env, sims, summary)
                        run.save_tables(summary.parent, data, combined)
                        if completed_summary(summary, env, sims, algo, plan, execution, seeds) is None:
                            raise RuntimeError(f"Unexpected evaluation result: {summary}")
                        print(f"saved {summary.parent}", flush=True)
                if done % max(1, len(jobs) // 10) == 0 or done == len(jobs):
                    print(f"  {done}/{len(jobs)} jobs ({perf_counter() - start:.0f}s)", flush=True)
        print(f"MCTS calls | separate={separate_searches} | shared={searches} | "
              f"saved={1 - searches / separate_searches:.1%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=SOURCE_BUDGETS, default="cliffwalking")
    parser.add_argument("--sims", nargs="+", type=int, choices=(1024, 2048))
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/results/main_comparision/per_theta_pair")
    cpu_count = getattr(os, "process_cpu_count", os.cpu_count)
    parser.add_argument("--workers", type=int, default=cpu_count() or 1)
    parser.add_argument("--seeds", type=int, default=50, help="evaluation seeds per newly evaluated pair")
    parser.add_argument("--check", action="store_true", help="validate matching tuning checkpoints without evaluating")
    parser.add_argument("--share-steps", action="store_true", help="share identical planning steps across execution settings")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    seeds = args.seeds
    env = args.env
    available = SOURCE_BUDGETS[env]
    budgets = args.sims or list(available)
    if any(sims not in available for sims in budgets):
        parser.error(f"Supported budgets for {env}: {list(available)}")
    if env != "cliffwalking" and not (args.share_steps or args.check):
        parser.error(f"Use --share-steps for {env}.")
    output = args.out.resolve()
    for sims in budgets:
        pending = []
        for algo in tune.PLANNERS:
            if env == "american_option" and algo in AMERICAN_OPTION_EXCLUDED:
                continue
            for plan in PLAN[env]:
                for execution in EXEC:
                    pair = output / env / f"plan{plan:g}" / f"exec{execution:g}"
                    summary = Path(tune.result_dir(pair / "run", algo, env, sims)) / "summary.csv"
                    if completed_summary(summary, env, sims, algo, plan, execution, seeds) is not None:
                        continue
                    tuning_budget = next(
                        (budget for budget in available[sims]
                         if has_tuned(pair, env, algo, budget, plan, execution)),
                        None,
                    )
                    if tuning_budget is None:
                        raise RuntimeError(f"Missing tuning checkpoint: {pair} {algo} N={sims}")
                    pending.append((algo, plan, execution, pair, summary, tuning_budget))
        counts = dict(sorted(Counter(pair[-1] for pair in pending).items()))
        print(f"{env} | N={sims} | {len(pending)} pairs to evaluate | "
              f"tuning budget counts={counts} | {seeds} seeds | {args.workers} workers", flush=True)
        if args.check:
            continue
        if args.share_steps:
            evaluate_groups(output, env, sims, pending, args.workers, seeds)
        else:
            evaluate_separately(output, env, sims, pending, args.workers, seeds)
        print(f"{env} N={sims} complete.", flush=True)


def evaluate_separately(output, env, sims, pending, workers, seeds):
    for index, (algo, plan, execution, pair, summary, tuning_budget) in enumerate(pending, 1):
        if completed_summary(summary, env, sims, algo, plan, execution, seeds) is not None:
            continue
        backup_existing(output, env, sims, summary)
        print(f"[{index}/{len(pending)}] {algo} | plan={plan:g} | exec={execution:g}", flush=True)
        subprocess.run(
            [sys.executable, "-u", str(ROOT / "experiments/run.py"), "--env", env,
             "--algo", algo, "--sims", str(sims), "--tune-sims", str(tuning_budget),
             "--seeds", str(seeds), "--workers", str(workers), "--theta-plan", str(plan),
             "--theta-exec", str(execution), "--tune-root", str(pair / "tune"), "--run-root", str(pair / "run")],
            cwd=ROOT, check=True,
        )
        result = completed_summary(summary, env, sims, algo, plan, execution, seeds)
        if result is None or result.tuning_num_simulations != tuning_budget:
            raise RuntimeError(f"Unexpected evaluation result: {summary}")


if __name__ == "__main__":
    main()
