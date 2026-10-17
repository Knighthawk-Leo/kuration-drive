"""Matplotlib defaults matching the web UI (Ikshana Design System, light theme)."""
from __future__ import annotations

PRIMARY, SECONDARY, ACCENT, TEXT = "#ffffff", "#e2e8f0", "#ff8800", "#121212"
MUTED = "#64748b"
GRID = "#e2e8f0"
CHART = {"orange": "#ff8800", "blue": "#2b8bff", "green": "#21a14a", "amber": "#f5b30a", "red": "#ef4444",
         "grey": "#a3adbb"}
ARM_COLORS = {"random": CHART["grey"], "filter_only": CHART["blue"], "balance_only": CHART["amber"],
              "curated": CHART["orange"], "(whole pool)": "#cbd5e1"}


def apply() -> None:
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": PRIMARY, "axes.facecolor": PRIMARY, "savefig.facecolor": PRIMARY,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "font.size": 9.5, "axes.titlesize": 10.5,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
        "axes.axisbelow": True, "font.family": "DejaVu Sans",
    })
