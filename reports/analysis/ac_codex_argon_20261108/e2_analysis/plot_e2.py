#!/usr/bin/env python3
"""Render the completed E2 selector/repeat figure from recomputed unit metrics.

Run with the project's .venv Python. Outputs are one PNG and one editable SVG.
The input CSV was independently recomputed from completed E2 predictions by
analyze.py. This script performs no fitting and produces no uncertainty bars.
"""

import argparse
import csv
import hashlib
import math
from pathlib import Path
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyze_run import guard_path


TRAJECTORIES = (
    ("mlp_S", "MLP–S"),
    ("gate_out_S", "Outside–S real"),
    ("gate_out_rewired_S", "Outside–S rewired"),
    ("gcn_empty_S", "GCN empty"),
    ("gcn_S_rep0", "GCN real · repeat 0"),
    ("gcn_S_rep1", "GCN real · repeat 1"),
    ("gcn_rewired_S_rep0", "GCN rewired · repeat 0"),
    ("gcn_rewired_S_rep1", "GCN rewired · repeat 1"),
)
COLORS = {"sel_pooled": "#0072B2", "sel_cohort": "#D55E00"}
MARKERS = {"sel_pooled": "o", "sel_cohort": "s"}


def load_metrics(path):
    """Read the complete 15-unit cohort-MAE vectors without collapsing repeats."""
    guard_path(path)
    by_arm = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            unit = (int(row["seed"]), int(row["fold"]))
            arm = by_arm.setdefault(row["arm"], {})
            if unit in arm:
                raise ValueError(f"Duplicate arm/unit: {row['arm']}, {unit}")
            value = float(row["score_mae_cohort"])
            if not math.isfinite(value):
                raise ValueError("Non-finite cohort MAE.")
            arm[unit] = value
    expected = {(seed, fold) for seed in range(3) for fold in range(5)}
    for trajectory, _ in TRAJECTORIES:
        for selector in COLORS:
            arm = trajectory + "__" + selector
            if set(by_arm.get(arm, {})) != expected:
                raise ValueError(f"Expected all 15 completed units for {arm}.")
    return by_arm, sorted(expected)


def plot(metrics, units):
    """Draw paired selector means and all per-unit numerical-repeat differences."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelsize": 11, "axes.titlesize": 12,
        "xtick.labelsize": 10, "ytick.labelsize": 11,
        "svg.fonttype": "none", "savefig.facecolor": "white",
    })
    figure, (left, right) = plt.subplots(1, 2, figsize=(15.2, 7.5),
                                        gridspec_kw={"width_ratios": [1.0, 1.18]})
    figure.subplots_adjust(left=0.175, right=0.98, top=0.79, bottom=0.22, wspace=0.45)
    figure.suptitle("E2: checkpoint selection and GCN numerical repeats", x=0.04, y=0.98,
                   ha="left", fontsize=17, fontweight="semibold")

    original_mlp = statistics.fmean(metrics["mlp_S__sel_pooled"].values())
    left.axvline(original_mlp, color="#626262", linestyle=(0, (4, 4)), linewidth=1.2, zorder=1)
    for y, (trajectory, _) in enumerate(TRAJECTORIES):
        means = [statistics.fmean(metrics[trajectory + "__" + selector].values()) for selector in COLORS]
        positions = [y - 0.075, y + 0.075]
        left.plot(means, positions, color="#BBBBBB", linewidth=1.7, zorder=2)
        for mean, position, selector in zip(means, positions, COLORS):
            left.scatter(mean, position, s=55, marker=MARKERS[selector], color=COLORS[selector],
                         edgecolors="white", linewidths=0.65, zorder=3)
    left.set_yticks(range(len(TRAJECTORIES)), [label for _, label in TRAJECTORIES])
    left.set_ylim(7.6, -0.6)
    left.set_xlim(3.45, 4.57)
    left.xaxis.set_major_locator(MultipleLocator(0.2))
    left.set_xlabel("Mean unit cohort MAE (years)", labelpad=10)
    left.set_title("A  Eight neural trajectories", loc="left", pad=14, fontweight="semibold")
    left.grid(axis="x", color="#E1E1E1", linewidth=0.7)
    left.set_axisbelow(True)
    left.tick_params(axis="y", length=0, pad=9)

    groups = (("gcn_S", "sel_pooled", "Real · pooled"),
              ("gcn_S", "sel_cohort", "Real · cohort"),
              ("gcn_rewired_S", "sel_pooled", "Rewired · pooled"),
              ("gcn_rewired_S", "sel_cohort", "Rewired · cohort"))
    # Fixed offsets separate all 15 points; the same unit keeps its offset in
    # every row. Vertical position within a row has no quantitative meaning.
    permutation = (7, 1, 12, 4, 10, 0, 14, 6, 9, 3, 11, 5, 13, 2, 8)
    offsets = [(index - 7) * 0.024 for index in permutation]
    right.axvline(0, color="#707070", linewidth=1.0, zorder=1)
    for y, (model, selector, _) in enumerate(groups):
        differences = [metrics[f"{model}_rep1__{selector}"][unit]
                       - metrics[f"{model}_rep0__{selector}"][unit] for unit in units]
        mean = statistics.fmean(differences)
        right.scatter(differences, [y + offset for offset in offsets], s=37,
                      color=COLORS[selector], marker=MARKERS[selector], alpha=0.82,
                      edgecolors="white", linewidths=0.5, zorder=3)
        right.scatter([mean], [y], s=61, color="#202020", marker="D",
                      edgecolors="white", linewidths=0.65, zorder=4)
        right.text(mean + 0.12, y - 0.29, f"mean {mean:+.3f}", color="#202020", fontsize=10,
                   ha="left", va="center")
    right.set_yticks(range(4), [label for _, _, label in groups])
    right.set_ylim(3.6, -0.6)
    right.set_xlim(-1.4, 4.95)
    right.xaxis.set_major_locator(MultipleLocator(1))
    right.set_xlabel("Repeat 1 − repeat 0 in cohort MAE (years)\nPositive: higher error in repeat 1", labelpad=10)
    right.set_title("B  Every unit's repeat difference", loc="left", pad=14, fontweight="semibold")
    right.grid(axis="x", color="#E1E1E1", linewidth=0.7)
    right.set_axisbelow(True)
    right.tick_params(axis="y", length=0, pad=8)

    handles = [Line2D([], [], marker=MARKERS[selector], linestyle="none", markersize=7,
                      markerfacecolor=COLORS[selector], markeredgecolor="white",
                      label=label) for selector, label in (("sel_pooled", "Pooled-MAE selector"),
                                                           ("sel_cohort", "Cohort-MAE selector"))]
    handles += [Line2D([], [], color="#626262", linestyle=(0, (4, 4)), linewidth=1.2,
                       label=f"Original pooled MLP–S reference: {original_mlp:.3f} (A)"),
                Line2D([], [], marker="D", linestyle="none", markersize=6.5, color="#202020",
                       label="Mean of 15 differences (B)")]
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04, 0.925),
                  ncol=2, frameon=False, fontsize=10.5, columnspacing=2.2, handlelength=2.6)
    figure.text(0.04, 0.083,
                "15 overlapping development units (3 fold seeds × 5 folds). Numerical repeats are not independent seeds.",
                ha="left", fontsize=10.5, color="#333333")
    figure.text(0.04, 0.047,
                "ComputAgeBench inner scoring cohorts · Panel B shows all 15 units in every row; no confidence intervals.",
                ha="left", fontsize=10, color="#555555")
    return figure


def main():
    """Save the standalone PNG and SVG alongside the reproducible analysis."""
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=directory / "recomputed_unit_metrics.csv")
    parser.add_argument("--output-prefix", type=Path, default=directory / "e2_selector_repeat_diagnostics")
    args = parser.parse_args()
    guard_path(args.output_prefix)
    metrics, units = load_metrics(args.metrics)
    figure = plot(metrics, units)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(args.metrics.read_bytes()).hexdigest()
    provenance = f"Completed E2; data={args.metrics.name}; SHA256={digest}; plotted by plot_e2.py"
    png = args.output_prefix.with_suffix(".png")
    svg = args.output_prefix.with_suffix(".svg")
    figure.savefig(png, dpi=200, metadata={"Description": provenance})
    figure.savefig(svg, metadata={"Description": provenance, "Creator": "E2 analysis / Matplotlib"})
    plt.close(figure)
    print(png)
    print(svg)


if __name__ == "__main__":
    main()
