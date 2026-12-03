# RobustMCGS

**Robust Monte Carlo graph search for stochastic planning under model mismatch**

RobustMCGS is a research implementation for studying how state merging and robust value backups affect online planning. It compares eight tree- and graph-based planners on tabular stochastic environments. A planner chooses actions using a model with parameter $\theta_{\mathrm{plan}}$. Those actions are applied in a separate environment with parameter $\theta_{\mathrm{exec}}$. The experiments vary these parameters, the simulation budget $N$, and the total variation (TV) ambiguity budget $\epsilon$.

[Installation](#installation) · [Quick start](#quick-start) · [Method](#method) · [Experiments](#experiments) · [Metrics](#metrics-and-output-files) · [References](#references)

## Evaluation workflow

```mermaid
flowchart LR
    S["Observed state"] --> P["Planner on the planning model"]
    P -->|Root action| E["Execution environment"]
    E -->|Next state| S
    E --> R["Episode reward and timing"]
    S --> G["Action-value gap"]
    P -->|Selected action| G
    V["Reference value iteration on the execution model"] --> G
```

Main Comparison measures reward from full episodes under repeated replanning. Exp4 measures the quality of an individual root decision under a robust execution-model reference. These protocols use different units of observation.

## Installation

Clone the repository and run commands from its root.

```bash
git clone https://github.com/Thangcoding/Graph-Robust-Planning.git
cd Graph-Robust-Planning
```

### Conda

The included environment specifies Python 3.12 and installs the dependencies in [requirements.txt](requirements.txt).

```bash
conda env create -f environment.yml
conda activate robustmcgs
python -c "from src.algorithms import PLANNERS; print(', '.join(sorted(PLANNERS)))"
```

### Virtual environment

With Python 3.12 available on Linux, macOS, or WSL, create and activate a virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, create the environment with `py -3.12 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. The Python commands below work in an activated environment. Use Bash or WSL for the `.sh` launchers.

For local Jupyter use, register the activated environment as a kernel.

```bash
python -m ipykernel install --user --name robustmcgs --display-name "Python (RobustMCGS)"
```

## Quick start

This example plans with a Frozen Lake slip probability of `0.2` and executes with a slip probability of `0.3`. It replans from the observed state at each step and reports cumulative reward for one episode.

```python
from src.algorithms import make_planner
from src.envs import make_env

planning = make_env("frozen_lake", slip_rate=0.2, seed=0)
execution = make_env("frozen_lake", slip_rate=0.3, seed=1)
state, _ = execution.reset(seed=1)

planner = make_planner(
    "gsf-robust-uct-plus",
    planning,
    num_simulations=128,
    uncertainty_budget=0.2,
    p=4,
    gamma=0.99,
    seed=2,
)

total_reward = 0.0
while True:
    # Frozen Lake uses the same state IDs in both models.
    planning.s, planning.t = state, execution.t
    action = planner.plan(planning)
    state, reward, terminated, truncated, _ = execution.step(action)
    total_reward += reward
    if terminated or truncated:
        break

print(f"Cumulative episode reward: {total_reward:.3f}")
```

`planner.plan(env)` builds a new search from the supplied model state and returns a root action. After a search, `planner.root_stats()` reports each root action's visit count and estimated value.

## Method

### Search and state sharing

Each call to `plan()` starts a new search and draws $N$ simulations from the planning model. A simulation selects actions using the current value estimate and an exploration bonus, expands or revisits a successor node, estimates a leaf value, and backs up the visited path. UCT uses $c\sqrt{\log T(s)/T(s,a)}$ for visited actions. The stochastic power-mean and robust variants use $c\sqrt{\sqrt{T(s)}/T(s,a)}$. Unvisited actions are tried first. The default root policy selects a most-visited action. [Search loop](src/algorithms/base/planner.py) · [UCT implementation](src/algorithms/planner/uct.py) · [Stochastic-Power-UCT implementation](src/algorithms/planner/st_power_uct.py)

Tree nodes are keyed by the parent, action, and successor state. GS shares a node when trajectories reach the same state at the same depth. GSF keys nodes by state, sharing estimates across depths. Full sharing can create cycles and pool estimates with different remaining horizons. The full-merge simulation loop enforces the configured depth limit using its own step count. [GS implementation](src/algorithms/planner/gs_power_uct.py) · [GSF implementation](src/algorithms/planner/gs_robust_uct_f.py)

### Planners

Use the identifiers below in `make_planner()` and the experiment CLI.

| Planner identifier | Search structure | Backup |
| --- | --- | --- |
| `uct` | Tree | UCT with mean aggregation |
| `stochastic-power-uct` | Tree | Power mean |
| `gs-power-uct` | Graph, shared state at the same depth | Power mean |
| `gsf-power-uct` | Graph, shared state across depths | Power mean |
| `robust-uct` | Tree | TV-robust reward and continuation values, with power-mean aggregation |
| `gs-robust-uct` | Graph, shared state at the same depth | TV-robust backup with power-mean aggregation |
| `gsf-robust-uct` | Graph, shared state across depths | TV-robust backup with power-mean aggregation |
| `gsf-robust-uct-plus` | Graph, shared state across depths | GSF-Robust-UCT with an adaptive search horizon |

### Value backups

The stochastic power-mean variants aggregate action values at a visited node using action visit counts as weights. For the set $A_+(s)$ of visited actions, the weights are $w_a=T(s,a)/\sum_{b\in A_+(s)}T(s,b)$. The aggregation is

$$
V(s)=\left(\sum_{a\in A_+(s)} w_a Q(s,a)^p\right)^{1/p}.
$$

The implementation uses the weighted mean at $p=1$ and the maximum over visited actions at $p=\infty$. [Power-mean backup](src/algorithms/planner/st_power_uct.py)

For a discrete reference distribution $\mu$ and outcome values $z_i$, the TV-robust expectation in this repository is

$$
\mathcal{W}_{\epsilon}(z;\mu)
= \min_{q\in\Delta:\,\frac12\lVert q-\mu\rVert_1\le\epsilon}
  \sum_i q_i z_i.
$$

The TV routine transfers up to $\epsilon$ probability mass from higher-value outcomes to the lowest-value outcome in the supplied support. The robust backup applies this operator separately to observed rewards and successor values:

$$
Q(s,a)
= \mathcal{W}_{\epsilon}(r;\widehat\mu^R_{s,a})
+ \gamma\,\mathcal{W}_{\epsilon}(V;\widehat\mu^{S'}_{s,a}).
$$

The search estimates $\widehat\mu^R_{s,a}$ and $\widehat\mu^{S'}_{s,a}$ from simulation counts. The reference value-iteration solver uses the model probabilities and the same split backup, with the maximum over legal actions in its state-value update. Each term has its own minimization. At $\epsilon=0$, each robust expectation reduces to the expectation under its reference distribution. [TV backup](src/algorithms/planner/robust_uct.py) · [Reference solver](experiments/value_iteration.py)

### Parameters

| Setting | Meaning |
| --- | --- |
| `num_simulations` ($N$) | Simulations per call to `plan()` |
| `exploration_const` | Weight of the exploration bonus |
| `p` | Power-mean exponent, where `inf` selects the maximum |
| `uncertainty_budget` ($\epsilon$) | TV ambiguity radius for robust planners |
| `gamma` | Discount factor used inside planning |
| `max_depth`, `rollout_depth` | Search depth and rollout depth |
| `final_action` | Root action selection using `most_visited` or `max_q` |
| `seed` | Planner random seed |

For `gsf-robust-uct-plus`, the configuration derives the search horizon from $N$ and $\gamma$, replacing the supplied `max_depth`. This variant requires $0<\gamma<1$. [Adaptive horizon](src/algorithms/planner/gs_robust_uct_f_plus.py)

$$
H(N,\gamma)=\max\!\left\{1,\left\lceil
\frac{\log(\max(2,N))}{2\log(1/\gamma)}
\right\rceil\right\}.
$$

### Environments

| Environment | Experiment CLI | Python `make_env()` | Parameter varied |
| --- | --- | --- | --- |
| Frozen Lake, $8\times8$ grid | `frozen_lake` | `frozen_lake` | `slip_rate`, probability of taking a side move |
| CliffWalking, $4\times12$ grid | `cliffwalking` | `cliff_walking` | `slip_rate`, probability of taking a side move |
| Gambler | `gambler` | `gambler` | `p_h`, probability of winning a bet |
| American Option, binomial price model | `american_option` | `american_option` | `p_up`, probability of an upward price move |

American Option stores exercise payoff divided by the strike. Its reported reward remains in those normalized units unless a figure explicitly converts it.

## Experiments

### Tune and evaluate one configuration

Use a small Gambler comparison to check the workflow. It tunes one planner for a single planning model and two execution settings, then evaluates the best configuration on two seeds, with two episodes per seed and execution setting.

```bash
python experiments/tune.py --env gambler --algo uct --sims 16 \
  --theta-plan 0.2 --theta-exec 0.2 0.4 --workers 2 \
  --tune-root experiments/results/quickstart/tune

python experiments/run.py --env gambler --algo uct --sims 16 \
  --theta-plan 0.2 --theta-exec 0.2 0.4 --workers 2 --seeds 2 \
  --tune-root experiments/results/quickstart/tune \
  --run-root experiments/results/quickstart/run
```

The general tuner ranks configurations by **nominal root regret on the execution model**. It scores states where the reference action values differ, screens configurations on seeds 0–4, and refines up to eight finalists on seeds 5–14. It ranks the finalists using both rounds and writes up to three configurations to `top3.json`. The grid searches the parameters the planner supports. By default it uses $c\in\{0.1,0.25,0.5,1,2\}$, $p\in\{1,4,8,16,32,\infty\}$, and $\epsilon\in\{0.05,0.1,0.2,0.3,0.5\}$. The experiment configuration fixes $\gamma=0.99$. [Tuning implementation](experiments/tune.py)

Evaluation loads the rank-one configuration, uses random streams separate from tuning, and takes two episodes per evaluation seed and model pair. Use the same `--env`, `--algo`, `--sims`, `--eps`, `--power`, `--tune-root`, and model settings for tuning and evaluation. The evaluator's `--tune-sims` option loads a checkpoint tuned at another budget and records its original budget in `tuning_num_simulations`. [Episode evaluation](experiments/run.py)

The [Bash pipeline](scripts/run_pipeline.sh) runs tuning and evaluation for a grid. `EPS` and `P_VALUES` accept space-separated lists of fixed values. Omitting them lets the tuner search the applicable parameters.

```bash
ENVS=frozen_lake ALGOS=gsf-robust-uct SIMS="16 32" EPS=0.2 \
THETA_PLAN=0.2 THETA_EXEC="0.2 0.4" WORKERS=4 EVAL_SEEDS=10 \
TUNE_ROOT=experiments/results/pipeline_demo/tune \
RUN_ROOT=experiments/results/pipeline_demo/run \
bash scripts/run_pipeline.sh
```

Set `SKIP_TUNE=1` to evaluate checkpoints already present in `TUNE_ROOT`. The pipeline writes its logs to `experiments/logs/` by default.

### Run a comparison

The Main Comparison runner tunes and evaluates each planning–execution pair. This example selects one planner, one planning setting, and two simulation budgets.

```bash
python experiments/main_comparison.py --envs frozen_lake --plans 0.2 \
  --algos uct --sims 16 32 --workers 4 \
  --out experiments/results/main_comparison_demo
```

Reuse the same output directory to resume from compatible results. The runner averages mean reward equally over the selected model pairs. [Main Comparison runner](experiments/main_comparison.py)

For specialized experiments, see the [timing benchmark](experiments/exp3_execution_time.py), the [Exp4 robust-regret runner](experiments/exp4_robust_regret.py), and the [notebooks](notebooks/).

## Metrics and output files

### Reward and regret

| Metric | Definition |
| --- | --- |
| `reward` | Undiscounted cumulative reward for one episode, $\sum_t r_t$ |
| `mean_reward` | Mean of the cumulative episode rewards for one planner and model pair |
| `disc_reward` | Discounted cumulative episode reward, $\sum_t\gamma^t r_t$ |
| `success_rate` | Fraction of evaluation episodes with positive cumulative reward |
| `regret_true` | Mean per-step action-value gap evaluated with nominal value iteration at $\theta_{\mathrm{exec}}$ and $\epsilon=0$ for every planner |
| `regret` | Mean per-step action-value gap evaluated on the planning model at the planner's configured $\epsilon$ |
| `robust_regret` | Exp4 root action-value gap evaluated with robust value iteration at $\theta_{\mathrm{exec}}$ and the tested $\epsilon$ |
| `time_per_search` | Episode loop wall-clock time divided by its number of steps, in seconds |

For an action $\hat a$ selected at state $s$, the regret calculation is

$$
g(s,\hat a;Q_{\mathrm{ref}})=\max_{a}Q_{\mathrm{ref}}(s,a)-Q_{\mathrm{ref}}(s,\hat a).
$$

Both values come from the same reference table. The search supplies the action $\hat a$. The nominal reference in `regret_true` lets all planners be scored against the same execution-model objective, even when their planning ambiguity budgets differ. Episode regret averages the gaps across the steps actually taken. Exp4 scores one root action per search and uses the robust reference at the tested $\epsilon$. Smaller values indicate better actions under the respective reference. [Episode scoring](experiments/run.py) · [Exp4 scoring](experiments/exp4_robust_regret.py)

### Aggregation and uncertainty

- **Main Comparison and Exp2.** For a model pair, average undiscounted cumulative reward across evaluation episodes. For a fixed planning setting and simulation budget, average those pair means equally over execution settings. The Main Comparison runner's aggregate CSV also averages across the requested planning settings.
- **Exp4.** Within each seed, average the root-action gaps over the scored states for each execution setting. Then average the execution-setting means equally over the grid. With $m$ evaluation seeds and seed-level averages $z_1,\ldots,z_m$, report $\bar z$ and $\operatorname{SE}=s_z/\sqrt{m}$, where $s_z$ is the sample standard deviation across seeds.
- **Exp7.** At a fixed planning setting and budget, each plotted point is the mean cumulative episode reward for one execution setting. The dotted line indicates where the two model parameters coincide.

### Data artifacts

| File | Contents |
| --- | --- |
| `top3.json` | Top tuning configurations, model grid, and simulation budget |
| `searches.csv` | Per-search tuning records or Exp4 root evaluations |
| `results.csv` | Ranked tuning results |
| `episodes.csv` | Per-episode rewards, regret, seeds, planner parameters, and timing |
| `summary.csv` | Aggregate metrics for each planner configuration and model pair |
| `mean_reward.csv` | Main Comparison reward aggregated across the selected model pairs |
| `robust_regret_average.csv` | Exp4 robust regret and standard error aggregated across execution settings |

Pairwise Main Comparison outputs use this layout:

```text
experiments/results/main_comparision/per_theta_pair/
  <environment>/plan<theta_plan>/exec<theta_exec>/
    tune/<planner-folder>/<environment>/sims<N>/
    run/<planner-folder>/<environment>/sims<N>/
```

Git ignores generated files under `experiments/results/` and `experiments/logs/` by default. Keep a separate copy of any checkpoints and results you need to resume runs or reproduce figures.

### Reproducibility

Record the commit, Python and dependency versions, command-line settings, and checkpoint directories with each run. Timing comparisons also need the hardware and worker settings. Use the recorded `num_simulations`, `tuning_num_simulations`, and, where present, `comparison_num_simulations` fields to trace transferred tuning configurations and imported evaluation results.

```bash
git rev-parse HEAD
python --version
python -m pip freeze
```

## Repository layout

| Path | Contents |
| --- | --- |
| [src/algorithms/](src/algorithms/) | Planner registry, search structures, and backup implementations |
| [src/envs/](src/envs/) | Tabular environments with separate simulation random streams |
| [experiments/](experiments/) | Tuning, evaluation, reference value iteration, comparisons, and timing benchmarks |
| [scripts/](scripts/) | Bash experiment pipelines |
| [notebooks/](notebooks/) | Kaggle notebooks for selected Main Comparison runs |
| [tests/](tests/) | Planner and search tests |

Run the test suite from the repository root.

```bash
python -m pytest tests/
```

## References

- L. Kocsis and C. Szepesvári, 2006. UCT and bandit-based online planning. [Bandit Based Monte-Carlo Planning](https://link.springer.com/chapter/10.1007/11871842_29)
- T. Dam, O.-A. Maillard, and E. Kaufmann, 2024. Power-mean backups for stochastic tree search. [Power Mean Estimation in Stochastic Monte-Carlo Tree Search](https://proceedings.mlr.press/v244/dam24a.html)
- T. Tran, V. B. Mai, H. Ta, and T. Dam, 2026. State sharing and adaptive horizons for stochastic graph search. [Graph-Based Stochastic Power-UCT](https://arxiv.org/abs/2609.19956)
- I. Tzortzis, C. D. Charalambous, and T. Charalambous, 2015. Dynamic programming under total variation ambiguity. [Dynamic Programming Subject to Total Variation Distance Ambiguity](https://doi.org/10.1137/140955707)
