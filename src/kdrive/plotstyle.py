"""Matplotlib defaults matching the web UI palette (sample.css)."""
from __future__ import annotations

PRIMARY, SECONDARY, ACCENT, TEXT = "#232931", "#393e46", "#4ecca3", "#eeeeee"
MUTED = "#9aa1a9"
ARM_COLORS = {"random": "#9aa1a9", "filter_only": "#7fb3d5", "balance_only": "#e8b04b",
              "curated": ACCENT, "(whole pool)": "#5d646d"}


def apply() -> None:
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": PRIMARY, "axes.facecolor": PRIMARY, "savefig.facecolor": PRIMARY,
        "axes.edgecolor": SECONDARY, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": SECONDARY,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 11, "legend.frameon": False, "axes.axisbelow": True,
    })
