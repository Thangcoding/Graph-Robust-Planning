"""Plot American Option results for four planning settings."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

OUTPUT = Path(__file__).resolve().parent
RESULTS = OUTPUT.parents[1]
sys.path.insert(0, str(RESULTS.parent))

from plot_styles import PLANNER_STYLES
from tune import result_dir

PLANS = (0.1, 0.2, 0.3, 0.4)
STYLES = {algo: style for algo, style in PLANNER_STYLES.items()
          if algo not in {"gs-robust-uct", "gsf-robust-uct"}}
EXECUTIONS = tuple(i / 10 for i in range(1, 9))
SEEDS = {(seed, episode) for seed in range(50) for episode in (0, 1)}


def load_curve(plan, algo, sims):
    root = RESULTS / "main_comparision/per_theta_pair/american_option"
    rewards = []
    for execution in EXECUTIONS:
        pair = root / f"plan{plan:g}" / f"exec{execution:g}" / "run"
        path = Path(result_dir(pair, algo, "american_option", sims)) / "episodes.csv"
        if not path.is_file():
            return None
        episodes = pd.read_csv(path)
        episodes = episodes[episodes.seed.between(0, 49)]
        if len(episodes) != len(SEEDS) or set(zip(episodes.seed, episodes.episode)) != SEEDS:
            return None
        for field, expected in (("env", "american_option"), ("theta_plan", plan),
                                ("theta_exec", execution), ("config_id", algo),
                                ("num_simulations", sims)):
            if not episodes[field].eq(expected).all():
                raise ValueError(f"Unexpected {field} in {path}")
        if episodes.reward.isna().any():
            raise ValueError(f"Missing rewards in {path}")
        rewards.append(episodes.reward.mean())
    return rewards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sims", choices=(1024, 2048), type=int, default=2048)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    curves = {plan: {algo: load_curve(plan, algo, args.sims) for algo in STYLES} for plan in PLANS}
    counts = {plan: sum(values is not None for values in series.values())
              for plan, series in curves.items()}
    print("Complete algorithm curves per planning setting:", counts, flush=True)
    if args.require_complete and any(n < len(STYLES) for n in counts.values()):
        return 2

    fig, axes = plt.subplots(1, 4, figsize=(18, 5.5), sharex=True, sharey=True)
    for ax, plan in zip(axes, PLANS, strict=True):
        for algo, (_, color, marker, linestyle) in STYLES.items():
            rewards = curves[plan][algo]
            if rewards is not None:
                ax.plot(EXECUTIONS, rewards, color=color, marker=marker, linestyle=linestyle,
                        linewidth=1.7, markersize=4)
        ax.axvline(plan, color="#777777", linestyle=":", linewidth=0.9)
        title = rf"$\theta_{{\mathrm{{plan}}}} = {plan:g}$"
        if counts[plan] < len(STYLES):
            title += f" · {counts[plan]}/{len(STYLES)} algorithms"
        ax.set_title(title, fontsize=16, pad=9)
        ax.set_xticks(EXECUTIONS)
        ax.tick_params(axis="both", labelsize=13)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=.07, right=.985, top=.78, bottom=.29, wspace=.15)
    fig.suptitle(f"American Option N = {args.sims}", fontsize=24, y=.965)
    fig.supxlabel(r"$\theta_{\mathrm{exec}}$", y=.175, fontsize=16)
    fig.supylabel("Mean reward", x=.016, fontsize=16)
    handles = [Line2D([], [], label=label, color=color, marker=marker,
                      linestyle=linestyle, markersize=4)
               for label, color, marker, linestyle in STYLES.values()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .02),
               ncol=3, frameon=False, fontsize=12)
    target = OUTPUT / f"exp7_american_option_4_plans_sims{args.sims}.png"
    temporary = target.with_suffix(".tmp.png")
    fig.savefig(temporary, dpi=200)
    plt.close(fig)
    temporary.replace(target)
    print(target, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
