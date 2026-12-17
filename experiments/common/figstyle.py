"""Shared figure style for the stage-0 reports (static PNGs embedded in the READMEs)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4, fixed order
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]  # sequential, steps 100-700
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
_CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def setup():
    try:
        font_manager.fontManager.addfont(_CJK)
        family = [font_manager.FontProperties(fname=_CJK).get_name(), "DejaVu Sans"]
    except Exception:  # font missing: fall back, labels with CJK will not render
        family = ["DejaVu Sans"]
    plt.rcParams.update({
        "font.family": family, "font.size": 10, "axes.unicode_minus": False,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-", "axes.axisbelow": True,
        "xtick.major.size": 0, "ytick.major.size": 0, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "savefig.dpi": 170, "legend.frameon": False,
    })
    return plt
