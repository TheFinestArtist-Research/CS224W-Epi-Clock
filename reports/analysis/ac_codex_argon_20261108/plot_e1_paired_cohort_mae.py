"""Plot descriptive paired E1 differences without treating overlapping units as independent."""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SOURCE = REPO / "results/bipartite_gates_ac_argon_codex_e1_20261108/units.csv"
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import blended_transform_factory


PANELS = (
    ("A   Cold starts and ElasticNet reference", (
        ("mlp_S", "MLP-S · original reference"),
        ("enet", "ElasticNet · 2,000 CpGs"),
        ("gate_out_S", "Outside-S context"),
        ("gate_out_rewired_S", "Outside-S context · rewired"),
        ("gate_in_S", "Within-S context"),
    )),
    ("B   Continued training from the selected cold MLP-S", (
        ("mlp_S_warm", "MLP-S · continued"),
        ("gate_out_S_warm", "Outside-S context"),
        ("gate_out_rewired_S_warm", "Outside-S context · rewired"),
        ("gate_in_S_warm", "Within-S context"),
    )),
)
SEEDS = (0, 1, 2)
COLORS = ("#0072B2", "#D55E00", "#009E73")


def paired_summaries() -> dict:
    """Validate all 15 paired units per arm and compute equal-unit and fold-seed means."""
    with SOURCE.open(newline="") as handle:
        records = list(csv.DictReader(handle))
    expected = {(seed, fold) for seed in SEEDS for fold in range(5)}
    values = {}
    for row in records:
        arm = row["arm"]
        key = (int(row["seed"]), int(row["fold"]))
        value = float(row["score_mae_cohort"])
        if not math.isfinite(value):
            raise ValueError(f"Non-finite MAE for {arm}, {key}")
        per_arm = values.setdefault(arm, {})
        if key in per_arm:
            raise ValueError(f"Duplicate unit for {arm}, {key}")
        per_arm[key] = value
    declared = {arm for _, panel in PANELS for arm, _ in panel}
    if set(values) != declared:
        raise ValueError("Input arms do not match the nine figure arms")
    if any(set(per_arm) != expected for per_arm in values.values()):
        raise ValueError("Every arm must contain exactly the same 15 units")
    reference = values["mlp_S"]
    result = {}
    for arm, per_arm in values.items():
        differences = {key: per_arm[key] - reference[key] for key in sorted(expected)}
        overall = mean(differences.values())
        seed_means = {seed: mean(differences[(seed, fold)] for fold in range(5)) for seed in SEEDS}
        absolute = mean(per_arm.values())
        # Independently check the algebra and equal weighting of the three five-unit seeds.
        if not math.isclose(overall, absolute - mean(reference.values()), abs_tol=1e-12):
            raise AssertionError(f"Paired/unpaired mean identity failed for {arm}")
        if not math.isclose(overall, mean(seed_means.values()), abs_tol=1e-12):
            raise AssertionError(f"Seed-weighting check failed for {arm}")
        result[arm] = {"mean_delta": overall, "seed_means": seed_means, "mean_mae": absolute}
    return result


def make_figure(summary: dict) -> None:
    """Draw overall and three fold-seed means; deliberately omit independent-unit intervals."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.labelcolor": "#25313B",
        "text.color": "#25313B",
        "xtick.color": "#52616C",
        "ytick.color": "#25313B",
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 1, figsize=(12.6, 9.2), sharex=True,
                             gridspec_kw={"height_ratios": [5, 4]})
    fig.subplots_adjust(left=0.295, right=0.79, bottom=0.19, top=0.82, hspace=0.36)
    fig.text(0.055, 0.965, "E1 · CpG context versus the original MLP-S", fontsize=19, weight="bold")
    fig.text(0.055, 0.929,
             f"Paired change in cohort-mean MAE  |  Original MLP-S: {summary['mlp_S']['mean_mae']:.3f} years",
             fontsize=12)
    handles = [Line2D([], [], marker="o", linestyle="none", color=color, markersize=5.5,
                      label=f"Fold seed {seed}") for seed, color in zip(SEEDS, COLORS)]
    handles.append(Line2D([], [], marker="D", linestyle="none", color="#20272D", markersize=6.5,
                          label="Overall mean (15 units)"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.05, 0.898), ncol=4,
               frameon=False, columnspacing=2.0, handletextpad=0.5)

    for ax, (title, rows) in zip(axes, PANELS):
        ax.set_title(title, loc="left", fontsize=11.5, weight="bold", pad=16)
        ax.axvspan(-0.225, 0, color="#EEF6F8", zorder=0)
        ax.axvline(0, color="#687680", linewidth=1.25, zorder=1)
        ax.set_xlim(-0.225, 0.485)
        ax.set_ylim(len(rows) - 0.45, -0.55)
        ax.set_yticks(range(len(rows)), [label for _, label in rows])
        ax.tick_params(axis="y", length=0, pad=14)
        ax.tick_params(axis="x", length=0, pad=7, labelbottom=True)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        ax.grid(axis="x", color="#DCE3E8", linewidth=0.7, zorder=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        transform = blended_transform_factory(ax.transAxes, ax.transData)
        ax.text(1.045, 1.065, "Overall Δ", transform=ax.transAxes, fontsize=9.5, color="#52616C")
        ax.text(1.255, 1.065, "Mean MAE", transform=ax.transAxes, fontsize=9.5, color="#52616C")
        for y, (arm, _) in enumerate(rows):
            row = summary[arm]
            # The vertical offsets separate coincident means; x positions are never jittered.
            for seed, color, offset in zip(SEEDS, COLORS, (-0.24, -0.08, 0.08)):
                ax.scatter(row["seed_means"][seed], y + offset, s=29, color=color,
                           edgecolors="white", linewidths=0.45, zorder=3)
            ax.scatter(row["mean_delta"], y + 0.24, s=48, marker="D", color="#20272D",
                       edgecolors="white", linewidths=0.55, zorder=4)
            delta_text = "0.000" if arm == "mlp_S" else f"{row['mean_delta']:+.3f}"
            ax.text(1.045, y + 0.24, delta_text, transform=transform, va="center", fontsize=10.5,
                    weight="bold")
            ax.text(1.255, y + 0.24, f"{row['mean_mae']:.3f}", transform=transform, va="center",
                    fontsize=10.5)

    axes[1].set_xlabel("Change from original MLP-S (years; lower is better)", labelpad=13, fontsize=11)
    fig.text(0.055, 0.115, "Left of zero: lower error. Right of zero: higher error. S is ElasticNet's selected CpG support.",
             fontsize=9.5)
    fig.text(0.055, 0.088,
             "Exploratory inner scoring cohorts; outer test rows were not used. Each unit weights its scoring cohorts equally.",
             fontsize=9.3)
    fig.text(0.055, 0.064,
             "Seed points average five paired units; the overall mean averages all 15. Units overlap across folds and seeds; no CIs are shown.",
             fontsize=9.3)
    fig.text(0.055, 0.037, f"Source: {SOURCE.relative_to(REPO)}", fontsize=8.4, color="#52616C")
    for extension in ("png", "svg"):
        path = HERE / f"fig_e1_paired_cohort_mae.{extension}"
        fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.18)
        print(f"Wrote {path}")
    plt.close(fig)


def main() -> None:
    """Verify every plotted number against units.csv and render the two output formats."""
    summary = paired_summaries()
    print(json.dumps(summary, indent=2))
    make_figure(summary)


if __name__ == "__main__":
    main()
