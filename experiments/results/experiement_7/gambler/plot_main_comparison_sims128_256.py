from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

OUTPUT = Path(__file__).resolve().parent
RESULTS = OUTPUT.parents[1]
sys.path.insert(0, str(RESULTS.parent))

from plot_styles import PLANNER_STYLES as STYLES
from tune import result_dir

PLANS = (0.4, 0.6, 0.8)
EXECUTIONS = tuple(i / 10 for i in range(1, 9))
BUDGETS = (128, 256)
SEEDS = {(seed, episode) for seed in range(50) for episode in range(2)}


def mean_reward(plan, execution, algo, budget):
    main = RESULTS / "main_comparision/per_theta_pair/gambler"
    run = main / f"plan{plan:g}" / f"exec{execution:g}" / "run"
    path = Path(result_dir(run, algo, "gambler", budget)) / "episodes.csv"
    episodes = pd.read_csv(path)
    episodes = episodes[episodes.seed.between(0, 49)]
    if len(episodes) != len(SEEDS) or set(zip(episodes.seed, episodes.episode)) != SEEDS:
        raise ValueError(f"Expected two episodes for each of the first 50 seeds in {path}")
    for field, value in (("theta_plan", plan), ("theta_exec", execution),
                         ("config_id", algo), ("num_simulations", budget)):
        if not episodes[field].eq(value).all():
            raise ValueError(f"Unexpected {field} in {path}")
    if episodes.reward.isna().any():
        raise ValueError(f"Missing rewards in {path}")
    return episodes.reward.mean()


def main():
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8), sharex=True, sharey=True)
    for row, budget in enumerate(BUDGETS):
        for column, plan in enumerate(PLANS):
            ax = axes[row, column]
            for algo, (label, color, marker, linestyle) in STYLES.items():
                rewards = [mean_reward(plan, execution, algo, budget) for execution in EXECUTIONS]
                ax.plot(EXECUTIONS, rewards, label=label, color=color, marker=marker,
                        linestyle=linestyle, linewidth=1.6, markersize=4)
            ax.set_title(rf"$N={budget}$ · $\theta_{{\mathrm{{plan}}}}={plan:g}$")
            ax.set_xticks(EXECUTIONS)
            ax.set_ylim(0, 1.02)
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Exp6 Gambler · Main Comparison (50 seeds)", y=0.96)
    fig.supxlabel(r"$\theta_{\mathrm{exec}}$ (win probability $p_h$)", y=0.10)
    fig.supylabel("Mean reward")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.16, top=0.89, hspace=0.25)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"exp6_gambler_main_comparison_sims128_256.{extension}", dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    main()
