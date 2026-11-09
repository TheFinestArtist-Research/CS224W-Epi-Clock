#!/usr/bin/env python3
"""Plot completed E4 analysis: selector means and all 15 paired development units.

Reads only the finished analysis artifacts beside this script. Saves PNG/SVG
and a small provenance manifest; no project matrix, training or GPU work.
"""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
INPUTS = ("manifest.json", "decision.json", "arm_summary.csv", "paired_units.csv", "paired_summary.csv")
OUTPUTS = ("e4_outside_context.png", "e4_outside_context.svg", "plot_manifest.json")


def read_csv(name):
    """Read one named completed-analysis table."""
    with (ROOT / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def sha(path):
    """Fingerprint one exact figure input or this plotting source."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    """Draw selector means and paired points without inferential error bars."""
    if any((ROOT / name).exists() for name in OUTPUTS):
        raise SystemExit("Figure artifacts exist; choose new names before replacing them.")
    manifest = json.loads((ROOT / "manifest.json").read_text())
    decision = json.loads((ROOT / "decision.json").read_text())
    if not (manifest["units"] == 15 and manifest["arm_units"] == 165
            and manifest["passing_e4_audit_required"] and manifest["current_metrics_recomputed"]):
        raise SystemExit("A completed, fully audited E4 analysis is required.")
    arms = {row["arm"]: row for row in read_csv("arm_summary.csv")}
    paired = read_csv("paired_units.csv")
    summaries = read_csv("paired_summary.csv")
    primary_color, pooled_color = "#176B9A", "#D77B14"
    seed_colors = ("#4A80B5", "#BF6C28", "#4A8A6B")
    seed_markers = ("o", "s", "^")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelcolor": "#30343B", "text.color": "#20242B",
                         "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(15.8, 7.5), facecolor="white")
    grid = fig.add_gridspec(1, 2, left=.15, right=.91, bottom=.25, top=.80,
                           width_ratios=(1, 1.35), wspace=.67)
    means_ax, pair_ax = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    margin = -decision["primary_candidates"][0]["difference_vs_inside_PC"]
    fig.text(.055, .956, f"E4: outside PCs meet the fixed rule by {margin:.3f} years", fontsize=18, weight="bold")
    fig.text(.055, .912, "Original pooled-selected MLP remains lower; pooled-selector sensitivity fails both controls.",
             fontsize=11.4, color="#505966")

    labels = ("MLP-S", "MLP-S + outside PCs", "MLP-S + inside PCs", "MLP-S + outside RP",
              "ElasticNet (MAE selector)", "ElasticNet (original MSE)")
    trajectories = ("mlp_S", "mlp_S_pc_out", "mlp_S_pc_in", "mlp_S_rp_out", "enet")
    metric = "score_mae_cohort_unit_mean"
    original = float(arms["mlp_S__sel_pooled"][metric])
    means_ax.axvline(original, color="#8C739B", lw=1.1, linestyle=":", alpha=.7, zorder=0)
    for i, trajectory in enumerate(trajectories):
        y = 5 - i
        ckey = trajectory + ("__sel_cohort_mae" if trajectory == "enet" else "__sel_cohort")
        pkey = trajectory + ("__sel_pooled_mae" if trajectory == "enet" else "__sel_pooled")
        cohort, pooled = float(arms[ckey][metric]), float(arms[pkey][metric])
        means_ax.plot([cohort, pooled], [y + .11, y - .11], color="#CCD1D5", lw=1.3, zorder=1)
        means_ax.scatter(cohort, y + .11, color=primary_color, s=55, zorder=3)
        means_ax.scatter(pooled, y - .11, edgecolor=pooled_color, facecolor="white", marker="s", linewidth=1.7, s=50, zorder=3)
        means_ax.annotate(f"{cohort:.3f}", (cohort, y + .11), xytext=(6, 4), textcoords="offset points",
                          va="bottom", fontsize=9, color=primary_color)
        means_ax.annotate(f"{pooled:.3f}", (pooled, y - .11), xytext=(6, -4), textcoords="offset points",
                          va="top", fontsize=9, color=pooled_color)
    old_en = float(arms["enet__sel_pooled_mse"][metric])
    means_ax.scatter(old_en, 0, color="#68717C", marker="D", s=48, zorder=3)
    means_ax.annotate(f"{old_en:.3f}", (old_en, 0), xytext=(6, 0), textcoords="offset points", va="center", color="#68717C", fontsize=9)
    means_ax.set(yticks=list(range(5, -1, -1)), yticklabels=labels, ylim=(-.6, 5.65), xlim=(3.54, 4.03),
                 xlabel="Mean unit cohort-MAE (years; lower is better)")
    means_ax.set_title("A  Mean performance by validation selector", loc="left", fontsize=11.5, weight="bold", pad=22)
    means_ax.tick_params(axis="y", length=0, pad=9)
    means_ax.grid(axis="x", color="#E8EBEE", lw=.8)

    specs = (("pc_out_vs_matched_MLP", "Outside PC − matched MLP"),
             ("pc_out_vs_inside_PC", "Outside PC − inside PC"),
             ("outside_PC_vs_outside_RP", "Outside PC − outside RP"),
             ("pc_out_vs_original_pooled_MLP", "Outside PC − original pooled MLP"),
             ("rp_out_vs_matched_MLP", "Outside RP − matched MLP"),
             ("rp_out_vs_inside_PC", "Outside RP − inside PC"))
    selected = [row for row in paired if row["selector"] == "cohort" and row["scale"] == "score_mae_cohort"
                and row["contrast"] in {name for name, _ in specs}]
    all_values = [float(row["difference_candidate_minus_reference"]) for row in selected]
    pair_ax.axvline(0, color="#5F6771", lw=1.1, zorder=0)
    for i, (contrast, label) in enumerate(specs):
        y = 5 - i
        rows = [row for row in selected if row["contrast"] == contrast]
        assert len(rows) == 15
        for seed in range(3):
            group = sorted((row for row in rows if int(row["seed"]) == seed), key=lambda row: int(row["fold"]))
            x = [float(row["difference_candidate_minus_reference"]) for row in group]
            yy = [y + (seed - 1) * .115 + (int(row["fold"]) - 2) * .018 for row in group]
            pair_ax.scatter(x, yy, color=seed_colors[seed], marker=seed_markers[seed], s=30, alpha=.77,
                            edgecolors="white", linewidths=.4, zorder=2)
        summary = next(row for row in summaries if row["contrast"] == contrast and row["selector"] == "cohort"
                       and row["scale"] == "score_mae_cohort")
        mean, wins = float(summary["difference_mean"]), int(summary["candidate_lower_units"])
        pair_ax.scatter(mean, y, color="#20242B", marker="D", s=61, edgecolors="white", linewidths=.8, zorder=4)
        pair_ax.text(1.03, y, f"{mean:+.3f}   {wins:2d}/15", transform=pair_ax.get_yaxis_transform(),
                     va="center", fontsize=9.3, color="#30343B")
    pair_ax.text(1.03, 5.57, "Mean Δ   Lower", transform=pair_ax.get_yaxis_transform(),
                 va="bottom", fontsize=8.8, color="#505966")
    pair_ax.set(yticks=list(range(5, -1, -1)), yticklabels=[label for _, label in specs],
                ylim=(-.6, 5.65), xlim=(min(all_values) - .10, max(all_values) + .10),
                xlabel="Candidate − reference (years; left favors candidate)")
    pair_ax.set_title("B  Paired units with cohort-selected candidates", loc="left", fontsize=11.5, weight="bold", pad=22)
    pair_ax.tick_params(axis="y", length=0, pad=8)
    pair_ax.grid(axis="x", color="#E8EBEE", lw=.8)
    for ax in (means_ax, pair_ax):
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#BCC3CA")
        ax.tick_params(axis="x", color="#BCC3CA", labelsize=9)

    selector_handles = [Line2D([], [], marker="o", linestyle="none", color=primary_color, markersize=6.5, label="Cohort-selected (primary)"),
                        Line2D([], [], marker="s", linestyle="none", color=pooled_color, markerfacecolor="white", markersize=6.5, label="Pooled-selected"),
                        Line2D([], [], marker="D", linestyle="none", color="#68717C", markersize=5.5, label="Original EN MSE")]
    fig.legend(handles=selector_handles, loc="lower left", bbox_to_anchor=(.055, .132), ncol=3, frameon=False,
               fontsize=9, handletextpad=.45, columnspacing=1.1)
    unit_handles = [Line2D([], [], marker=seed_markers[s], linestyle="none", color=seed_colors[s], markersize=5.8, label=f"Seed {s}") for s in range(3)]
    unit_handles.append(Line2D([], [], marker="D", linestyle="none", color="#20242B", markersize=5.8, label="Mean"))
    fig.legend(handles=unit_handles, loc="lower left", bbox_to_anchor=(.60, .132), ncol=4, frameon=False,
               fontsize=9, handletextpad=.45, columnspacing=1.0)
    fig.text(.055, .082, "All 15 overlapping development units are shown; diamonds are means, with no confidence intervals.",
             fontsize=10, color="#505966")
    fig.text(.055, .046, "C021 permits a frozen stability check. It does not establish a robust gain or improvement over the original MLP.",
             fontsize=10, color="#505966")
    fig.savefig(ROOT / OUTPUTS[0], dpi=180, facecolor="white", bbox_inches="tight", pad_inches=.16)
    fig.savefig(ROOT / OUTPUTS[1], facecolor="white", bbox_inches="tight", pad_inches=.16)
    plt.close(fig)
    with (ROOT / OUTPUTS[2]).open("x") as handle:
        json.dump({"source_sha256": sha(Path(__file__)), "input_sha256": {name: sha(ROOT / name) for name in INPUTS},
                   "figure_files": list(OUTPUTS[:2]), "paired_points_per_contrast": 15,
                   "primary_scale": "mean unit cohort-MAE", "independent_unit_CI": False}, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"figures": [str(ROOT / name) for name in OUTPUTS[:2]]}))


if __name__ == "__main__":
    main()
