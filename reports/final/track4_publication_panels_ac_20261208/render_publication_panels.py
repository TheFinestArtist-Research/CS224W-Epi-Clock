#!/usr/bin/env python3
"""Split the audited Track 4 figures into readable, complete publication panels.

This renderer reads only the approved report's exported summary values. It does
not fit, select, aggregate, or recompute a scientific metric or dispersion.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

RECEIPT_SHA = "d26bfadb80870c27beb5267f05cde84febb49aa8d2aca8061049424f2f3f208c"
REPORTER_SHA = "97d4563b3bf1549ba565721a9387234086e3a23fef6e69dd732aa9ad65028d9d"
BASE = ("enet", "ridge", "mlp_S", "gcn_S", "gcn_rewired_S", "gcn_er_S", "gcn_empty_S")
MODELS = BASE + tuple(f"{prefix}__enet_plus_{name}" for name in BASE[1:]
                      for prefix in ("blend_val", "blend_50"))
IMPUTERS = ("mean_impute", "ledoit_wolf_dense", "panel_ridge", "comethyl_fp", "comethyl_rewired_fp",
            "comethyl_er_fp", "gmrf_spd_fp", "gmrf_rewired_spd_fp", "mask_mlp", "mask_gnn",
            "mask_gnn_rewired", "mask_gnn_er", "mask_gnn_empty")
NATIVE_CLOCKS = ("mlp_S", "enet", "blend50")
SCALES = ("study_equal_mae", "pooled_sample_mae")
LABELS = ("ElasticNet", "Ridge", "MLP", "GCN real", "GCN rewired", "GCN ER", "GCN empty")
NATIVE_LABELS = ("Mean", "Dense Ledoit–Wolf", "Panel Ridge", "Co-methylation diffusion", "Diffusion: rewired",
                 "Diffusion: ER", "Sparse GMRF", "GMRF: rewired", "Mask MLP", "Mask GNN",
                 "Mask GNN: rewired", "Mask GNN: ER", "Mask GNN: empty")
VALUES = ("seed0", "seed1", "seed2", "mean_across_fit_seeds", "sd_across_fit_seeds")


def digest(path):
    """Return a named file's SHA256 without parsing its content."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    """Refuse an unexpected input instead of modifying it for rendering."""
    if not condition:
        raise ValueError(message)


def verify_source(source):
    """Authenticate the complete existing report before and after rendering."""
    receipt_path = source / "report_receipt.json"
    require(digest(receipt_path) == RECEIPT_SHA, "Approved report receipt changed")
    receipt = json.loads(receipt_path.read_text())
    require(receipt["status"] == "complete" and not receipt["synthetic_preview"], "A completed real report is required")
    require(receipt["reporter_sha256"] == REPORTER_SHA, "Unexpected report generator")
    for name, expected in receipt["output_sha256"].items():
        require(digest(source / name) == expected, f"Approved report output changed: {name}")
    return receipt


def read_summary(path, key_fields, expected_keys, counts):
    """Read exact exported values and require the already declared full roster."""
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_key = {}
    for original in rows:
        key = tuple(original[field] for field in key_fields)
        require(key not in by_key, "Duplicate summary key")
        require((int(original["n_hc_samples"]), int(original["n_hc_studies"])) == counts, "Endpoint counts changed")
        require(int(original["n_fit_seeds"]) == int(original["n_defined_seeds"]) == 3, "Three complete seeds are required")
        row = dict(original)
        for name in VALUES:
            row[name] = float(original[name])
            require(math.isfinite(row[name]) and row[name] >= 0, "Nonfinite or negative summary value")
        by_key[key] = row
    require(set(by_key) == expected_keys, "Incomplete or unexpected panel roster")
    return by_key


def limits(rows):
    """Copy the approved renderer's shared range rule, including zero and all dots."""
    lower = min(0.0, min(row["mean_across_fit_seeds"] - row["sd_across_fit_seeds"] for row in rows))
    upper = max(max(row[f"seed{s}"] for s in range(3)) for row in rows)
    upper = max(upper, max(row["mean_across_fit_seeds"] + row["sd_across_fit_seeds"] for row in rows))
    return [lower, upper + max(0.05 * (upper - lower), 0.05)]


def draw_panel(output, name, rows, labels, title, subtitle, counts, xlim, native):
    """Draw one full-width panel directly from exported seeds, mean, and SD."""
    height = 8.6 if native else 6.0
    fig, ax = plt.subplots(figsize=(10, height))
    fig.subplots_adjust(left=0.365 if native else 0.235, right=0.965,
                        top=0.755 if native else 0.665, bottom=0.145 if native else 0.205)
    ys = list(range(len(rows)))
    ax.errorbar([r["mean_across_fit_seeds"] for r in rows], ys,
                xerr=[r["sd_across_fit_seeds"] for r in rows], fmt="D", color="#222222",
                capsize=4, markersize=5, linewidth=1.5, label="Mean ± fit-seed SD")
    for seed, color in enumerate(("#0072B2", "#D55E00", "#009E73")):
        ax.scatter([r[f"seed{seed}"] for r in rows], [y + (seed - 1) * 0.16 for y in ys],
                   color=color, s=35, zorder=3, label=f"Fit seed {seed}")
    ax.set_yticks(ys, labels, fontsize=13.5)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.set_xlim(*xlim)
    ax.set_xlabel("MAE (years)", fontsize=14, labelpad=8)
    ax.tick_params(axis="x", labelsize=13)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(axis="x", color="#dddddd", linewidth=0.8)
    ax.axvline(0, color="#606060", linewidth=1.0, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(0.04, 0.975, title, fontsize=18, weight="bold", va="top")
    fig.text(0.04, 0.927 if native else 0.905, subtitle, fontsize=15, va="top")
    fig.text(0.04, 0.887 if native else 0.848,
             f"{counts[0]:,} unique HC samples · {counts[1]} studies · 3 fit seeds",
             fontsize=13, va="top")
    handles, names = ax.get_legend_handles_labels()
    # Preserve the original mean/SD and three seed legend entries, in this order.
    order = [names.index("Mean ± fit-seed SD")] + [names.index(f"Fit seed {s}") for s in range(3)]
    fig.legend([handles[i] for i in order], [names[i] for i in order], loc="upper left",
               bbox_to_anchor=(0.035, 0.846 if native else 0.794), ncol=2,
               frameon=False, fontsize=12.5, handletextpad=0.7, columnspacing=2.0)
    foot = "Dots: same external samples for each fit seed. Bars: sample SD, not a confidence interval."
    fig.text(0.04, 0.055 if native else 0.075, foot, fontsize=11.8, va="top")
    fig.text(0.04, 0.025 if native else 0.032,
             "Exploratory evaluation; prior P9 benchmark exposure. Fixed method order; no ranking.",
             fontsize=11.8, va="top", color="#444444")
    files = []
    for extension in ("png", "svg"):
        target = output / f"{name}.{extension}"
        require(not target.exists(), "Panel output already exists")
        fig.savefig(target, dpi=300, metadata={"Creator": "CS224W Track 4 publication-panel renderer"})
        files.append(target.name)
    plt.close(fig)
    return files


def main():
    """Produce separate complete panels while leaving the audited report intact."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source_dir.resolve(), args.output_dir.resolve()
    require(source != output and not output.exists(), "A fresh derivative directory is required")
    receipt = verify_source(source)
    native = read_summary(source / "native_summary.csv", ("imputer", "clock", "metric"),
                          {(i, c, m) for i in IMPUTERS for c in NATIVE_CLOCKS for m in SCALES}, (103, 2))
    hc = read_summary(source / "hc_summary.csv", ("model", "metric"),
                      {(a, m) for a in MODELS for m in SCALES}, (2830, 40))
    captions = json.loads((source / "captions.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": "cs224w-track4-panels-20261208"})
    panels, files = [], []
    for metric in SCALES:
        scale = "Study-equal" if metric == SCALES[0] else "Pooled-sample"
        native_limits = limits([r for (i, c, m), r in native.items() if m == metric])
        for clock, label in zip(NATIVE_CLOCKS, ("Frozen support MLP", "Frozen ElasticNet", "Fixed 50/50 blend")):
            name = f"native_{metric}_{clock}"
            rows = [native[(i, clock, metric)] for i in IMPUTERS]
            files += draw_panel(output, name, rows, NATIVE_LABELS,
                                f"{scale} native-27K HC MAE", label, (103, 2), native_limits, True)
            panels.append({"name": name, "endpoint": "native", "metric": metric, "clock": clock,
                           "row_order": list(IMPUTERS), "labels": list(NATIVE_LABELS), "xlim": native_limits,
                           "n_hc_samples": 103, "n_hc_studies": 2, "caption": captions["native"]})
        hc_limits = limits([r for (a, m), r in hc.items() if m == metric])
        groups = (("standalone", BASE, LABELS, "Standalone clocks"),
                  ("validation_blends", tuple("blend_val__enet_plus_" + a for a in BASE[1:]), LABELS[1:], "Validation-selected ElasticNet blends"),
                  ("fixed_blends", tuple("blend_50__enet_plus_" + a for a in BASE[1:]), LABELS[1:], "Fixed 50/50 ElasticNet blends"))
        for group, arms, labels, title in groups:
            name = f"hc_{metric}_{group}"
            rows = [hc[(arm, metric)] for arm in arms]
            files += draw_panel(output, name, rows, labels,
                                f"{scale} HC MAE", title, (2830, 40), hc_limits, False)
            panels.append({"name": name, "endpoint": "hc", "metric": metric, "group": group,
                           "row_order": list(arms), "labels": list(labels), "xlim": hc_limits,
                           "n_hc_samples": 2830, "n_hc_studies": 40, "caption": captions["hc"]})
    provenance = {"schema_version": 1, "status": "rendered_formatting_derivatives", "source_directory": str(source),
                  "source_report_receipt_sha256": RECEIPT_SHA, "source_reporter_sha256": REPORTER_SHA,
                  "source_summary_sha256": {n: receipt["output_sha256"][n] for n in ("hc_summary.csv", "native_summary.csv")},
                  "generator_sha256": digest(__file__), "panels": panels,
                  "values": "All seed points, means and sample SDs are read directly from the approved summary CSVs; no re-aggregation or scientific recomputation.",
                  "axes": "Identical limits across all three panels within each endpoint and estimator; copied approved range formula includes zero, seed dots and mean ± SD.",
                  "coverage": "Six native panels retain all 13 imputers and three frozen clocks for both estimators. Six HC panels retain all 19 clocks in the original three sections for both estimators.",
                  "limits": captions["limits"], "original_report_unchanged": True}
    (output / "panel_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    files.append("panel_provenance.json")
    shutil.copyfile(__file__, output / "render_publication_panels.py")
    files.append("render_publication_panels.py")
    verify_source(source)
    final = {"schema_version": 1, "status": "complete", "scope": "Rendering-only derivatives of the approved Track 4 report",
             "source_report_receipt_sha256": RECEIPT_SHA, "generator_sha256": digest(__file__),
             "panel_count": 12, "source_report_unchanged": True,
             "output_sha256": {name: digest(output / name) for name in files}}
    (output / "rendering_receipt.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps({"status": "complete", "panel_count": 12, "receipt_sha256": digest(output / "rendering_receipt.json")}))


if __name__ == "__main__":
    main()
