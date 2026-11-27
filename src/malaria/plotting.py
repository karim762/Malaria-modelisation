"""Shared figure style."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#9c9c9c"
SHADE = "#efefef"

# categorical slots, fixed order
C1, C2, C3 = "#257de0", "#f47230", "#00b894"

SEQ = LinearSegmentedColormap.from_list("blue", [
    "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def setup() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "regular",
        "axes.titlelocation": "left", "axes.labelcolor": TEXT_2,
        "axes.edgecolor": NEUTRAL, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "text.color": TEXT, "lines.linewidth": 1.6,
        "legend.frameon": False, "legend.fontsize": 8,
    })


def save(fig, path) -> None:
    fig.savefig(path)
    plt.close(fig)
