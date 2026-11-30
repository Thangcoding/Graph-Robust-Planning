"""Tune missing CliffWalking N=2048 pairs, sharing searches across execution settings."""

import argparse
import os
from pathlib import Path

import pandas as pd

from main_comparison import EXEC, PLAN, ROOT, has_tuned, tune_pairs, valid_summary
from tune import PLANNERS, result_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/results/main_comparision/per_theta_pair")
    cpu_count = getattr(os, "process_cpu_count", os.cpu_count)
    parser.add_argument("--workers", type=int, default=cpu_count() or 1)
    parser.add_argument("--dry-run", action="store_true", help="list pending groups without running tuning")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    env, sims = "cliffwalking", 2048
    completed = tuned = pending_total = 0
    for algo in PLANNERS:
        for plan in PLAN[env]:
            pending = {}
            for execution in EXEC:
                pair = args.out / env / f"plan{plan:g}" / f"exec{execution:g}"
                summary = Path(result_dir(pair / "run", algo, env, sims)) / "summary.csv"
                if summary.is_file() and summary.with_name("episodes.csv").is_file():
                    rows = pd.read_csv(summary)
                    if any(valid_summary(rows, algo, plan, execution, sims, seeds) for seeds in (50, 100)):
                        completed += 1
                        continue
                if has_tuned(pair, env, algo, sims, plan, execution):
                    tuned += 1
                    continue
                pending[execution] = pair
            if pending:
                pending_total += len(pending)
                print(f"{env} | {algo} | N={sims} | plan={plan:g} | exec={list(pending)}", flush=True)
                if not args.dry_run:
                    tune_pairs(env, algo, sims, plan, pending, args.workers)
    label = "need tuning" if args.dry_run else "newly tuned"
    print(f"{completed} evaluated, {tuned} already tuned, {pending_total} {label}.", flush=True)


if __name__ == "__main__":
    main()
