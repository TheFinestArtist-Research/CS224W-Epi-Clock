#!/usr/bin/env python3
"""Render the completed, independently audited E3 descriptive comparison.

Reads the analysis tables beside this script, never raw or pending experiment
outputs. Point values are means of unit cohort MAEs, not pooled sample errors.
"""

import csv
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent


def main():
    verification = json.loads((HERE / "verification.json").read_text())
    if not verification.get("valid") or verification["validated_arm_units"] != 585:
        raise ValueError("A completed and validated 39-arm/15-unit analysis is required.")
    with (HERE / "arm_means.csv").open(newline="") as handle:
        records = [row for row in csv.DictReader(handle) if row["scale"] == "score_mae_cohort"]
    if len(records) != 39 or any(int(row["n_units"]) != 15 for row in records):
        raise ValueError("Expected 39 complete cohort-MAE output arms.")
    means = {row["arm"]: float(row["mean"]) for row in records}
    original = means["mlp_S__sel_pooled"]
    primary_mlp = means["mlp_S__sel_cohort"]
    if abs(original - verification["original_pooled_MLP_mean_unit_cohort_MAE"]) > 1e-12:
        raise ValueError("Original pooled MLP reference differs from the audited analysis.")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.titlesize": 12, "axes.labelsize": 11,
        "svg.fonttype": "none", "savefig.facecolor": "white",
    })
    styles = {
        "real": ("#0072B2", "o", -0.07),
        "rewired": ("#D55E00", "s", 0.07),
        "empty": ("#727272", "X", 0.23),
        "mlp": ("#009E73", "D", -0.23),
    }
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 7.8), sharex=True, sharey=True)
    y_positions = [0.0, 1.0, 2.35, 3.35, 4.70, 5.70]
    rows = [(subset, repeat) for subset in "STR" for repeat in (0, 1)]
    for ax, selector, title in zip(
        axes, ("cohort", "pooled"),
        ("A   Cohort selector · primary", "B   Pooled selector · sensitivity"),
    ):
        for separator in (1.675, 4.025):
            ax.axhline(separator, color="#e4e4e4", lw=0.8, zorder=0)
        ax.axvline(original, color="#202020", ls=":", lw=1.7, zorder=1)
        if selector == "cohort":
            ax.axvline(primary_mlp, color="#009E73", ls="--", lw=1.2, zorder=1)
        for y, (subset, repeat) in zip(y_positions, rows):
            values = {
                "real": means[f"gcn_{subset}_rep{repeat}__sel_{selector}"],
                "rewired": means[f"gcn_rewired_{subset}_rep{repeat}__sel_{selector}"],
                "empty": means[f"gcn_empty_{subset}__sel_{selector}"],
                "mlp": means[f"mlp_{subset}__sel_{selector}"],
            }
            ax.plot([values["real"], values["rewired"]], [y - 0.07, y + 0.07],
                    color="#aaaaaa", lw=1.0, zorder=2)
            for family, value in values.items():
                color, marker, offset = styles[family]
                ax.scatter(value, y + offset, s=58, marker=marker, color=color,
                           edgecolor="white", linewidth=0.65, zorder=3)
        ax.set_title(title, loc="left", pad=12, fontweight="bold")
        ax.set_xlim(3.43, 5.64)
        ax.set_ylim(6.18, -0.53)
        ax.set_xticks([3.5, 4.0, 4.5, 5.0, 5.5])
        ax.set_yticks(y_positions, [f"{subset} · repeat {repeat}" for subset, repeat in rows])
        ax.tick_params(axis="y", length=0, labelleft=True, pad=8)
        ax.tick_params(axis="x", length=3)
        ax.set_xlabel("Mean unit cohort-MAE (years; lower is better)", labelpad=10)
        ax.grid(axis="x", color="#eeeeee", linewidth=0.8, zorder=0)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#b0b0b0")

    handles = []
    for family, label in (("real", "Real GCN"), ("rewired", "Repeat-matched rewired GCN"),
                          ("empty", "Subset empty GCN"), ("mlp", "Subset MLP")):
        color, marker, _ = styles[family]
        handles.append(Line2D([], [], color=color, marker=marker, linestyle="none",
                              markersize=7, label=label))
    handles.extend([
        Line2D([], [], color="#202020", ls=":", lw=1.7,
               label=f"Original MLP-S pooled ({original:.3f})"),
        Line2D([], [], color="#009E73", ls="--", lw=1.2,
               label=f"MLP-S cohort ({primary_mlp:.3f}; primary panel)"),
    ])
    fig.suptitle("E3: feature content and graph controls", x=0.075, ha="left", y=0.978,
                 fontsize=16, fontweight="bold")
    fig.text(0.075, 0.932, "No subset passes the frozen C017 screen; both real-GCN repeats must beat all three primary controls.",
             fontsize=11, ha="left")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.071, 0.897),
               ncol=3, frameon=False, fontsize=10, columnspacing=2.2, handletextpad=0.7)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.765, bottom=0.205, wspace=0.30)
    fig.text(0.075, 0.104, "S: ElasticNet support    T: top-|correlation|    R: random. Sizes and model capacity match within each unit.", fontsize=10)
    fig.text(0.075, 0.074, "MLP and empty controls are shared across repeats. Points average 15 overlapping development units; no confidence intervals.", fontsize=10)
    fig.text(0.075, 0.044, "Numerical repeats use the same seeds and are not independent seeds. Pooled selection is a sensitivity analysis.", fontsize=10)
    stem = HERE / "e3_subset_graph_controls"
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    fig.savefig(stem.with_suffix(".svg"))
    plt.close(fig)
    print(json.dumps({"png": str(stem.with_suffix('.png')), "svg": str(stem.with_suffix('.svg'))}))


if __name__ == "__main__":
    main()
