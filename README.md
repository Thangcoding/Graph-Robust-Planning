# RobustMCGS

RobustMCGS compares tree and graph search planners when the model used to choose actions differs from the environment where those actions take effect. You can compare rewards, decision quality, and search time across five environments.

[Quick start](#quick-start) · [Planners](#planners) · [Run a comparison](#run-a-comparison) · [Experiment results](#experiment-results)

## Installation

Run the commands below from a terminal with Conda installed.

```bash
git clone https://github.com/Thangcoding/Graph-Robust-Planning.git
cd Graph-Robust-Planning
conda env create -f environment.yml
conda activate robustmcgs
```

Alternatively, create a Python 3.12 virtual environment, activate it, and run `python -m pip install -r requirements.txt`. Run all examples from the repository root.

## Quick start

Try RGP-UCT-MS on Frozen Lake. The planner expects a slip probability of 0.2. The experiment evaluates it at 0.2 and 0.3 so you can compare performance with and without a model mismatch.

**1. Tune the planner.** This small example fixes the uncertainty budget and power so the tuner only searches the exploration settings.

```bash
python experiments/tune.py --env frozen_lake --algo gs-robust-uct-ms \
  --sims 16 --eps 0.2 --power 4 --workers 2 \
  --theta-plan 0.2 --theta-exec 0.2 0.3 \
  --tune-root experiments/results/quickstart/tune
```

**2. Evaluate the best configuration.** Use the same planner, budget, fixed parameters, and model settings. Two seeds and two episodes per seed give eight episodes across the two execution settings.

```bash
python experiments/run.py --env frozen_lake --algo gs-robust-uct-ms \
  --sims 16 --eps 0.2 --power 4 --workers 2 --seeds 2 \
  --theta-plan 0.2 --theta-exec 0.2 0.3 \
  --tune-root experiments/results/quickstart/tune \
  --run-root experiments/results/quickstart/run
```

**3. Inspect the results.** Open `experiments/results/quickstart/run/gs_robust_uct_ms/frozen_lake/sims16/eps0.2/p4/summary.csv`. Compare `mean_reward` and `success_rate` across the two rows. This short run checks the setup. Use more seeds for a research comparison.

## Planners

Use the identifier in the second column with `--algo` or the pipeline's `ALGOS` option.

| Name in figures and tables | Command-line identifier |
| --- | --- |
| UCT | `uct` |
| Stochastic-Power-UCT | `stochastic-power-uct` |
| GS-Stochastic-Power-UCT | `gs-power-uct` |
| GSF-Stochastic-Power-UCT | `gsf-power-uct` |
| Robust-Power-UCT | `robust-uct` |
| RGP-UCT | `gs-robust-uct` |
| RGP-UCT-F | `gsf-robust-uct` |
| RGP-UCT-MS | `gs-robust-uct-ms` |

The registry also accepts the legacy identifier `gsf-robust-uct-plus`. The American Option comparison table marks cells that use this planner as a proxy for RGP-UCT with †.

## Environments

Use `--theta-plan` for the model the planner searches and `--theta-exec` for the environment that executes its actions. Both options accept multiple values.

| Environment | `--env` | Setting varied |
| --- | --- | --- |
| Frozen Lake | `frozen_lake` | Slip probability |
| CliffWalking | `cliffwalking` | Slip probability |
| Gambler | `gambler` | Probability of winning a bet |
| American Option | `american_option` | Probability of an upward price move |
| Inventory | `inventory` | Mean demand |

## Run a comparison

The [Bash pipeline](scripts/run_pipeline.sh) tunes and evaluates each combination. This example compares two planners at two simulation budgets on Gambler.

```bash
ENVS="gambler" ALGOS="uct gs-robust-uct-ms" SIMS="16 32" \
  THETA_PLAN="0.6" THETA_EXEC="0.4 0.6" WORKERS=2 EVAL_SEEDS=2 \
  TUNE_ROOT=experiments/results/demo/tune RUN_ROOT=experiments/results/demo/run \
  LOG_DIR=experiments/results/demo/logs bash scripts/run_pipeline.sh
```

- Set `SKIP_TUNE=1` to reuse existing configurations in `TUNE_ROOT`.
- Set `EVAL_TUNE_SIMS=16` with `SKIP_TUNE=1` to reuse parameters tuned at 16 simulations across evaluation budgets. The equivalent option in `run.py` is `--tune-sims 16`.
- Use separate output directories when changing model settings or seed counts. These settings are absent from the output path, so rerunning can overwrite earlier results.

## Output files

[Tuning](experiments/tune.py) screens candidate configurations, evaluates finalists on fresh seeds, and ranks them by mean regret. [Evaluation](experiments/run.py) loads the highest-ranked configuration and replans at each step of a complete episode. Both use [value iteration](experiments/value_iteration.py) to score decisions.

| File | Contents |
| --- | --- |
| `searches.csv` | Tuning decisions and scores for each execution setting |
| `results.csv` | Configuration rankings and tuning scores |
| `top3.json` | Up to three configurations for reuse |
| `episodes.csv` | Individual episode rewards, seeds, steps, regret, and timing |
| `summary.csv` | Averages and standard errors for each planning and execution pair |

By default, tuning writes to `experiments/tune_config/` and evaluation writes to `experiments/results/`. In `summary.csv`, `reward_se` summarizes variation across seed averages and `time_per_search` is in seconds.

## Experiment results

| Results | What to compare |
| --- | --- |
| [Main Comparison](experiments/results/main_comparision/per_theta_pair/) | Mean reward by planning setting and simulation budget |
| [Experiment 1](experiments/results/experiement_1/) | Reward as the simulation budget increases |
| [Experiment 2](experiments/results/experiement_2/) | CPU and wall-clock time per search |
| [Experiment 3](experiments/results/experiement_3/) | Root decision quality across environments |
| [Experiment 4](experiments/results/experiement_4/) | Sensitivity to the uncertainty budget |
| [Experiment 5](experiments/results/experiement_5/) | Sensitivity to the power parameter on Frozen Lake and Gambler |
| [Experiment 6](experiments/results/experiement_6/) | Reward across execution settings for four planning models |

## Tests and command help

```bash
python -m pytest -q tests/
python experiments/tune.py --help
python experiments/run.py --help
```

## References

- L. Kocsis and C. Szepesvári, 2006. UCT and bandit-based online planning. [Bandit Based Monte-Carlo Planning](https://link.springer.com/chapter/10.1007/11871842_29)
- T. Dam, O.-A. Maillard, and E. Kaufmann, 2024. Power-mean backups for stochastic tree search. [Power Mean Estimation in Stochastic Monte-Carlo Tree Search](https://proceedings.mlr.press/v244/dam24a.html)
- T. Tran, V. B. Mai, H. Ta, and T. Dam, 2026. State sharing and adaptive horizons for stochastic graph search. [Graph-Based Stochastic Power-UCT](https://arxiv.org/abs/2609.19956)
- I. Tzortzis, C. D. Charalambous, and T. Charalambous, 2015. Dynamic programming under total variation ambiguity. [Dynamic Programming Subject to Total Variation Distance Ambiguity](https://doi.org/10.1137/140955707)
