"""Shared figure style and helpers for the notebooks (colors, report folders, number format)."""

import matplotlib.pyplot as plt
import pandas as pd

from . import config as C

BLUE, ORANGE, GREY, RED, GREEN = "#2878B5", "#E07A2D", "#8C8C8C", "#C0392B", "#3A8F5C"
CLUSTER_COLORS = ["#2878B5", "#E07A2D", "#3A8F5C", "#8E5BAA", "#C0392B", "#8C6D31"]
TIER_COLORS = {"Tier 1": "#C0392B", "Tier 2": "#E07A2D", "Tier 3": "#8C8C8C"}
LABEL_BOX = dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5)


def setup(step: str):
    """Apply the shared matplotlib/pandas style for a notebook step (e.g. "05_classification").

    Returns the report folder of the step and a `save(fig, name)` function writing PNG figures into it."""
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25})
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    report_dir = C.REPORTS_DIR / step
    report_dir.mkdir(parents=True, exist_ok=True)

    def save(fig, name: str) -> None:
        fig.savefig(report_dir / f"{name}.png", dpi=160, bbox_inches="tight")

    return report_dir, save


def fmt(n) -> str:
    return f"{n:,.0f}"
