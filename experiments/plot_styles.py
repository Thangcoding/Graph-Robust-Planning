"""Shared planner colors for experiment figures."""

PLANNER_STYLES = {
    "uct": ("UCT", "#333333", "o", "--"),
    "stochastic-power-uct": ("Stochastic-Power-UCT", "#6A3D9A", "s", "--"),
    "robust-uct": ("Robust-Power-UCT", "#005AB5", "^", "-"),
    "gs-power-uct": ("GS-Stochastic-Power-UCT", "#A66C00", "D", "--"),
    "gsf-power-uct": ("GSF-Stochastic-Power-UCT+", "#C94325", "v", "--"),
    "gs-robust-uct": ("GS-Robust-Power-UCT", "#007A53", "P", "-"),
    "gsf-robust-uct": ("GSF-Robust-Power-UCT", "#A52E70", "X", "-"),
    "gsf-robust-uct-plus": ("GSF-Robust-Power-UCT+", "#008198", "h", "-"),
}

PLANNER_COLORS = {name: style[1] for name, style in PLANNER_STYLES.items()}
