"""Plot robust regret averaged across the complete execution grid."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from plot_styles import PLANNER_COLORS as COLORS

TITLES = {
    "frozen_lake": "Frozen Lake",
    "gambler": "Gambler",
    "cliffwalking": "CliffWalking",
    "american_option": "American Option",
}


def plot(results: Path) -> None:
    data = pd.read_csv(results / "robust_regret_average.csv")
    for (env, plan, eps), group in data.groupby(["env", "theta_plan", "uncertainty_budget"]):
        fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
        for algo, series in group.groupby("algo", sort=False):
            series = series.sort_values("num_simulations")
            x, y, se = series.num_simulations, series.mean_robust_regret, series.robust_regret_se
            color = COLORS[algo]
            ax.fill_between(x, y - se, y + se, color=color, alpha=0.2, linewidth=0)
            style = {"marker": "o"}
            if algo == "gsf-robust-uct":
                style = {"marker": "o", "markerfacecolor": "none", "markersize": 8, "zorder": 4}
            elif algo == "gsf-robust-uct-plus":
                style = {"marker": "x", "markersize": 5, "linestyle": "--", "zorder": 5}
            ax.errorbar(x, y, yerr=se, color=color, capsize=2, label=algo.upper(), **style)
        ticks = sorted(group.num_simulations.unique())
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, labels=[str(n) for n in ticks])
        ax.minorticks_off()
        ax.set(xlabel="Simulations per search", ylabel="Mean robust regret (±1 SE)",
               title=rf"{TITLES.get(env, env)} · $\theta_{{\mathrm{{plan}}}}={plan:g}$ · $\epsilon={eps:g}$")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        for ext in ("png", "pdf"):
            fig.savefig(results / f"exp4_average_{env}_plan{plan:g}_eps{eps:g}.{ext}", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "frozen10_seeds50")
    plot(parser.parse_args().results)
