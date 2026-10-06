"""Shared figure style so every project figure looks the same.

Colors come from a validated categorical palette (checked for color-vision
deficiency separation with the dataviz validator). Use the slots in this fixed
order; never cycle or invent new hues.

* Two-way comparisons (random vs leave-study-out, train vs benchmark) use
  slots 1-2: blue and orange.
* Platforms (450K, EPIC, EPICv2) use slots 1-3. Aqua is below 3:1 contrast on
  the light surface, so figures that use it also carry direct labels or a table.
"""

import matplotlib

matplotlib.use("Agg")  # file output only; works without a display
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots (light mode), in fixed order.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SERIES = [BLUE, ORANGE, AQUA]

# Sequential blue ramp (light -> dark) for magnitudes such as heatmaps.
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#1c5cab", "#104281", "#0d366b"]

# Chart chrome and ink.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
DEEMPH = "#c3c2b7"  # gray for de-emphasized context marks

PLATFORM_COLORS = {"450K": BLUE, "EPIC": ORANGE, "EPICv2": AQUA, "27K": YELLOW}
PROTOCOL_COLORS = {"random": BLUE, "lso": ORANGE}
PROTOCOL_LABELS = {"random": "Random split (within-study)", "lso": "Leave-study-out"}


def apply_style() -> None:
    """Set matplotlib defaults: system sans, hairline axes, recessive grid."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.facecolor": SURFACE,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "text.color": INK,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "patch.linewidth": 0,
    })


def panel_label(ax, letter: str) -> None:
    """Put a bold panel letter (a, b, c, ...) at the top-left of an axes."""
    ax.text(-0.02, 1.06, letter, transform=ax.transAxes, fontsize=11, fontweight="bold",
            color=INK, ha="right", va="bottom")
