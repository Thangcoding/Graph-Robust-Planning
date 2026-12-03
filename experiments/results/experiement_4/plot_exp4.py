"""Plot robust regret averaged across the complete execution grid."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from plot_styles import PLANNER_STYLES

TITLES = {
    "frozen_lake": "Frozen Lake",
    "gambler": "Gambler",
    "cliffwalking": "CliffWalking",
    "american_option": "American Option",
}


def draw_panel(ax, group, eps):
    handles = {}
    for algo, series in group.groupby("algo", sort=False):
        series = series.sort_values("num_simulations")
        x, y, se = series.num_simulations, series.mean_robust_regret, series.robust_regret_se
        label, color, marker, linestyle = PLANNER_STYLES[algo]
        ax.fill_between(x, y - se, y + se, color=color, alpha=0.15, linewidth=0)
        handles[algo] = ax.errorbar(
            x, y, yerr=se, color=color, marker=marker, linestyle=linestyle,
            linewidth=1.8, markersize=5, capsize=2.5, label=label,
        )
    ticks = sorted(group.num_simulations.unique())
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, labels=[str(n) for n in ticks])
    ax.minorticks_off()
    ax.tick_params(labelsize=12)
    ax.set_title(rf"$\epsilon = {eps:g}$", fontsize=17, pad=10)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    return handles


def heading(env, plan):
    return rf"{TITLES.get(env, env)} · $\theta_{{\mathrm{{plan}}}} = {plan:g}$"


def plot_combined(data, env, plan, output):
    groups = list(data.groupby("uncertainty_budget"))
    fig, axes = plt.subplots(1, len(groups), figsize=(5.7 * len(groups), 5.6), squeeze=False)
    handles = {}
    for ax, (eps, group) in zip(axes[0], groups, strict=True):
        handles.update(draw_panel(ax, group, eps))
    fig.subplots_adjust(left=.075, right=.985, bottom=.27, top=.78, wspace=.32)
    fig.suptitle(heading(env, plan), fontsize=24, y=.965)
    fig.supxlabel("Number of simulations per search (N)", fontsize=15, y=.17)
    fig.supylabel("Mean robust regret (±1 SE)", fontsize=15, x=.018)
    fig.legend(handles=list(handles.values()), loc="lower center", bbox_to_anchor=(.5, .03),
               ncol=min(4, len(handles)), frameon=False, fontsize=12)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot(results: Path) -> None:
    data = pd.read_csv(results / "robust_regret_average.csv")
    for (env, plan, eps), group in data.groupby(["env", "theta_plan", "uncertainty_budget"]):
        fig, ax = plt.subplots(figsize=(8.2, 5.8))
        handles = draw_panel(ax, group, eps)
        fig.subplots_adjust(left=.16, right=.97, bottom=.32, top=.79)
        fig.suptitle(heading(env, plan), fontsize=22, y=.96)
        ax.set_xlabel("Number of simulations per search (N)", fontsize=14)
        ax.set_ylabel("Mean robust regret (±1 SE)", fontsize=14)
        fig.legend(handles=list(handles.values()), loc="lower center", bbox_to_anchor=(.5, .025),
                   ncol=2, frameon=False, fontsize=11)
        for ext in ("png", "pdf"):
            fig.savefig(results / f"exp4_average_{env}_plan{plan:g}_eps{eps:g}.{ext}", dpi=200)
        plt.close(fig)
    for (env, plan), group in data.groupby(["env", "theta_plan"]):
        plot_combined(group, env, plan, results / f"exp4_average_{env}_plan{plan:g}_combined.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "frozen10_seeds50")
    plot(parser.parse_args().results)
