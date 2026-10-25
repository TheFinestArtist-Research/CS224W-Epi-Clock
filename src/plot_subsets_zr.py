"""Rebuild descriptive P1/P2/P7 subgroup figures from nine tracked CSV tables.

Run from any directory: python -B src/plot_subsets_zr.py
Outputs use zr in every filename or parent directory. No shared Data is read.
MAE is pooled within each subgroup for each seed, then averaged across seeds;
it is not cohort-mean MAE. These tables contain no uncertainty or sample counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import plot_style as ps
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PANELS = [
    ("P1", "gcn", "GCN", 10),
    ("P2", "pna", "PNA", 3),
    ("P7", "gat", "GAT", 3),
    ("P7", "gin", "GIN", 3),
    ("P7", "sage", "GraphSAGE", 3),
]
DIMS = {"age_group": ("age_group", "Age group"),
        "platform": ("Platform", "Platform"),
        "celltype": ("CellType", "Cell type")}
ARMS = [("enet", "ElasticNet", ps.MUTED, "s"),
        ("", "Real graph", ps.BLUE, "o"),
        ("_rewired", "Rewired", ps.ORANGE, "^"),
        ("_er", "Erdos-Renyi", ps.AQUA, "D"),
        ("_empty", "No edges", ps.YELLOW, "X")]
FOOT = ("ComputAgeBench training set | 5-fold leave-study-out (whole cohorts)\n"
        "Subgroup pooled MAE per seed, averaged across seeds; descriptive, no uncertainty or counts in source tables.")
CAPTIONS = """# zr subset figures and pipeline

Run: python -B src/plot_subsets_zr.py

## Scope and interpretation
These figures replot the existing P1 (GCN, 10 seeds), P2 (PNA, 3 seeds)
and P7 (GAT, GIN, GraphSAGE, 3 seeds) default-setting runs on the
ComputAgeBench training set under five-fold leave-study-out evaluation.
Each panel shows its own run's ElasticNet baseline and the architecture's
real, degree-preserving rewired, Erdos-Renyi and no-edge arms.
The P1-only MLP is omitted so every panel uses the same baseline/arm layout.
The real graph is co-methylation: |r| >= 0.45, top 10 partners per CpG,
then symmetrized; all arms use the same fold's 2,000 selected CpGs.

The ordinate/color is the subgroup's sample-pooled MAE computed separately
for each seed and then averaged over seeds, as in train_gnn.summarize.
It is NOT cohort-mean MAE or an MAE obtained by averaging predictions.
These nine CSVs contain no seed-level dispersion or sample counts.
Accordingly, no error bars, sample counts, significance, or equivalence
claims are inferred. Small cell-type groups may be unstable; group sizes
cannot be assessed from these files. The primary graph-effect decisions
remain those of protocol_p1.md, sections 4, 6 and 8.

## fig_subsets_zr_age_group
Subgroup error by age: <20, 20-40, 40-60, 60+ years, matching the source bins.
Each dot is a source-table MAE, with one shared error axis across panels.
Age-bin labels are carried through unchanged; see train_gnn.AGE_BINS
for exact boundary conventions.

## fig_subsets_zr_platform
Subgroup error for all three platforms present in the inputs: 450K, EPIC,
EPICv2. Same marks, model arms and scale definition as the age figure.

## fig_subsets_zr_celltype
All 13 cell types in the inputs, ordered alphabetically rather than by
error. Cells print the source MAE rounded to one decimal; the audit CSV
preserves the original float values. One shared color scale covers all
architectures and model arms. Cells are descriptive; darker cells alone
do not establish a model or graph difference.

## fig_pipeline_zr
Diagram of the existing P1/P2/P7 design, not a new experiment:
whole cohorts define outer LSO test folds; outer-training cohorts define
inner train and validation sets. Select CpGs, fit preprocessing and build
the real graph on inner-train rows only. Construct graph controls, train
on inner train, choose epochs/penalties on validation, and score the
chosen model once on held-out cohorts. Repeat five folds for each seed.
Graph control definitions follow protocol_p1.md sections 3, 4 and 6.
The primary graph comparison uses cohort-level paired differences and
two-way clustered uncertainty; subgroup panels are secondary descriptions.

## Reproducibility
Only nine tracked subgroup CSVs are loaded. The script does not load raw
data, predictions, checkpoints, third-party outputs or closed logs.
results/subsets_zr/plotted_values_zr.csv contains every displayed MAE.
results/subsets_zr/manifest_zr.json records the input SHA-256 hashes,
script/style hashes and plot scope. Existing outputs are never overwritten:
use --out-root pointing to a new directory with zr in its path to rebuild.
PNG and editable SVG versions are generated.
"""


def read_inputs(root: Path) -> tuple[pd.DataFrame, list[dict]]:
    """Validate the fixed input grid and retain exact source values and provenance."""
    records, sources = [], []
    for phase in ("P1", "P2", "P7"):
        for dim, (column, _) in DIMS.items():
            relative = Path("results") / f"gnn_pilot_{phase.lower()}" / f"metrics_by_{dim}.csv"
            path = root / relative
            frame = pd.read_csv(path)
            required = {"model", "protocol", column, "mae"}
            if not required.issubset(frame.columns):
                raise ValueError(f"Missing columns in {relative}: {required - set(frame.columns)}")
            if frame[list(required)].isna().any().any():
                raise ValueError(f"Missing values in {relative}")
            if set(frame.protocol) != {"lso"}:
                raise ValueError(f"Expected LSO only in {relative}")
            if frame.duplicated(["model", "protocol", column]).any():
                raise ValueError(f"Duplicate subgroup keys in {relative}")
            if not np.isfinite(frame.mae).all() or (frame.mae < 0).any():
                raise ValueError(f"Invalid MAE in {relative}")
            groups = set(frame[column])
            if dim == "age_group" and groups != {"<20", "20-40", "40-60", "60+"}:
                raise ValueError(f"Unexpected age groups in {relative}")
            if dim == "platform" and groups != {"450K", "EPIC", "EPICv2"}:
                raise ValueError(f"Unexpected platforms in {relative}")
            expected_models = {"enet", "mlp"} if phase == "P1" else {"enet"}
            for p, arch, label, seeds in PANELS:
                if p != phase:
                    continue
                expected_models.update(arch + suffix for suffix, *_ in ARMS[1:])
                for suffix, arm, _, _ in ARMS:
                    model = "enet" if suffix == "enet" else arch + suffix
                    subset = frame[frame.model == model]
                    if set(subset[column]) != groups or len(subset) != len(groups):
                        raise ValueError(f"Incomplete groups for {model} in {relative}")
                    for _, row in subset.iterrows():
                        records.append({"phase": p, "architecture": label, "seeds": seeds,
                                        "dimension": dim, "group": row[column], "model": model,
                                        "arm": arm, "mae": row.mae,
                                        "source": relative.as_posix()})
            if set(frame.model) != expected_models:
                raise ValueError(f"Unexpected model set in {relative}")
            sources.append({"path": relative.as_posix(), "sha256": digest(path), "rows": len(frame)})
    data = pd.DataFrame(records)
    for dim in DIMS:
        group_sets = data[data.dimension == dim].groupby("architecture")["group"].agg(set)
        if any(s != group_sets.iloc[0] for s in group_sets):
            raise ValueError(f"Group sets differ across runs for {dim}")
    return data, sources


def digest(path: Path) -> str:
    """Hash only an explicitly allowed source or implementation file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def destinations(root: Path) -> list[Path]:
    """List every output before writing so a collision stops the entire render."""
    stems = [f"fig_subsets_zr_{d}" for d in DIMS] + ["fig_pipeline_zr"]
    return [root / "figures" / f"{stem}.{ext}" for stem in stems for ext in ("png", "svg")] + [
        root / "results/subsets_zr/plotted_values_zr.csv",
        root / "results/subsets_zr/manifest_zr.json",
        root / "figures/captions_subsets_zr.md",
    ]


def guard_outputs(paths: list[Path]) -> None:
    """Refuse overwrites or output paths without the user's zr identifier."""
    for path in paths:
        if "zr" not in str(path):
            raise ValueError(f"Output must contain zr: {path}")
        if path.exists():
            raise FileExistsError(f"Output already exists; choose a new --out-root: {path}")


def save_pair(fig, root: Path, stem: str) -> None:
    """Save a figure to PNG and editable SVG and release its memory."""
    for ext in ("png", "svg"):
        path = root / "figures" / f"{stem}.{ext}"
        fig.savefig(path)
        if ext == "svg":
            # Matplotlib emits trailing spaces in path data; keep diffs clean.
            path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n",
                            encoding="utf-8", newline="\n")
    plt.close(fig)


def dot_figure(data: pd.DataFrame, dim: str, root: Path) -> None:
    """Draw aligned model-arm dots with a common MAE axis and fixed group order."""
    groups = ["<20", "20-40", "40-60", "60+"] if dim == "age_group" else ["450K", "EPIC", "EPICv2"]
    sub = data[data.dimension == dim]
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.9), sharex=True, sharey=True)
    upper = sub.mae.max() * 1.12
    for i, ((_, _, label, seeds), ax) in enumerate(zip(PANELS, axes)):
        panel = sub[sub.architecture == label]
        for j, (_, arm, color, marker) in enumerate(ARMS):
            values = panel[panel.arm == arm].set_index("group").loc[groups, "mae"]
            ys = np.arange(len(groups)) + (j - 2) * 0.12
            ax.scatter(values, ys, c=color, marker=marker, s=35, zorder=3)
        ax.set_title(f"{label} | {seeds} seeds", pad=14)
        ax.set_xlim(0, upper)
        ax.set_yticks(range(len(groups)), groups)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("MAE (years)")
        ax.grid(axis="y", visible=False)
        if i == 0:
            ax.set_ylabel(DIMS[dim][1])
    axes[0].invert_yaxis()
    handles = [Line2D([], [], color=c, marker=m, linestyle="", label=a, markersize=6)
               for _, a, c, m in ARMS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.87), ncol=5)
    fig.suptitle(f"Leave-study-out error by {DIMS[dim][1].lower()}", x=0.07, y=0.98,
                 ha="left", fontsize=17, fontweight="semibold")
    fig.text(0.07, 0.015, FOOT, fontsize=8.5, color=ps.INK_2, linespacing=1.6)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.71, bottom=0.23, wspace=0.16)
    save_pair(fig, root, f"fig_subsets_zr_{dim}")


def celltype_figure(data: pd.DataFrame, root: Path) -> None:
    """Show every cell type and model arm using one shared sequential color scale."""
    sub = data[data.dimension == "celltype"]
    groups = sorted(sub.group.unique())
    fig, axes = plt.subplots(1, 5, figsize=(19, 8.6), sharey=True)
    cmap = LinearSegmentedColormap.from_list("zr_blue", ps.BLUE_RAMP)
    upper = float(sub.mae.max())
    arms = [a for _, a, _, _ in ARMS]
    short = ["ENet", "Real", "Rewired", "ER", "None"]
    for i, ((_, _, label, seeds), ax) in enumerate(zip(PANELS, axes)):
        matrix = sub[sub.architecture == label].pivot(index="group", columns="arm", values="mae").loc[groups, arms]
        im = ax.imshow(matrix.to_numpy(), vmin=0, vmax=upper, cmap=cmap, aspect="auto")
        ax.set_title(f"{label} | {seeds} seeds", pad=14)
        ax.set_xticks(range(5), short, rotation=55, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(groups)), groups)
        ax.tick_params(axis="both", length=0)
        ax.grid(False)
        for (y, x), value in np.ndenumerate(matrix.to_numpy()):
            # Choose black or white from the actual cell background's luminance.
            rgb = np.array(im.cmap(im.norm(value))[:3])
            linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            luminance = float(linear @ [0.2126, 0.7152, 0.0722])
            ink = ps.INK if luminance > 0.179 else "white"
            ax.text(x, y, f"{value:.1f}", ha="center", va="center", color=ink, fontsize=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Leave-study-out error across all recorded cell types", x=0.14, y=0.98,
                 ha="left", fontsize=17, fontweight="semibold")
    fig.text(0.14, 0.895, "ENet = same-run ElasticNet  |  Real / Rewired / ER / None = graph arms",
             fontsize=10, color=ps.INK_2)
    fig.text(0.14, 0.015, FOOT, fontsize=8.5, color=ps.INK_2, linespacing=1.6)
    fig.subplots_adjust(left=0.14, right=0.925, top=0.82, bottom=0.16, wspace=0.12)
    cax = fig.add_axes([0.945, 0.25, 0.009, 0.49])
    fig.colorbar(im, cax=cax, label="MAE (years)")
    save_pair(fig, root, "fig_subsets_zr_celltype")


def pipeline_figure(root: Path) -> None:
    """Draw the fixed training/validation/test separation with explicit data flow."""
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.set(xlim=(0, 15), ylim=(0, 8))
    ax.axis("off")

    def box(x, y, w, h, title, body, color=ps.BLUE):
        """Add a labeled process box using the shared palette."""
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.10",
                                   facecolor=ps.SURFACE, edgecolor=color, linewidth=1.5))
        ax.text(x + 0.16, y + h - 0.18, title, ha="left", va="top", fontsize=11, weight="semibold", color=color)
        ax.text(x + 0.16, y + h - 0.57, body, ha="left", va="top", fontsize=9, linespacing=1.5)

    def arrow(start, end, color=ps.MUTED):
        """Connect process boxes with a directed data-flow arrow."""
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                    linewidth=1.3, color=color))

    ax.text(0.2, 7.65, "How the existing P1 / P2 / P7 experiments avoid leakage",
            fontsize=19, weight="semibold")
    box(0.3, 5.65, 3.0, 1.3, "1  Public input", "ComputAgeBench training set\n7,418 samples; 44 cohorts\n180,335 common CpGs")
    box(4.0, 5.65, 3.1, 1.3, "2  Whole-cohort LSO", "5 outer folds per seed\nHold out entire cohorts\nShared fixed splits")
    box(8.0, 5.65, 3.0, 1.3, "3  Inner cohort split", "Outer-training cohorts only\nInner train + validation\nSame split for all models")
    box(11.8, 5.65, 2.8, 1.3, "Held-out cohorts", "Keep separate until scoring\nNever choose settings here", ps.ORANGE)
    arrow((3.4, 6.3), (3.85, 6.3))
    arrow((7.2, 6.3), (7.85, 6.3))
    ax.plot([5.6, 5.6, 13.2, 13.2], [7.05, 7.25, 7.25, 7.05], color=ps.ORANGE, linewidth=1.2)
    arrow((13.2, 7.15), (13.2, 7.02), ps.ORANGE)
    box(0.3, 3.0, 4.0, 1.7, "4  Fit on inner train only",
        "Select 2,000 CpGs by age association\nFit imputation and standardization\nBuild co-methylation graph: |r| >= 0.45\nTop 10 partners, then symmetrize")
    box(5.0, 3.0, 4.0, 1.7, "5  Models + graph controls",
        "GCN / PNA / GAT / GIN / GraphSAGE\nReal, rewired, ER and no-edge graphs\nSame-run ElasticNet comparison\nTrain using inner-train samples only")
    box(9.8, 3.0, 4.8, 1.7, "6  Choose using validation",
        "Apply inner-train preprocessing\nChoose epochs / penalties on validation\nRetain the chosen fitted model\nNo test-guided tuning")
    ax.plot([9.5, 9.5, 2.3, 2.3], [5.55, 5.1, 5.1, 4.9], color=ps.MUTED, linewidth=1.3)
    arrow((2.3, 5.05), (2.3, 4.82))
    arrow((4.4, 3.85), (4.85, 3.85))
    arrow((9.1, 3.85), (9.65, 3.85))
    box(0.3, 0.55, 7.0, 1.35, "8  Report with the fixed analysis rules",
        "Repeat 5 folds; P1: 10 seeds, P2/P7: 3 seeds\nPrimary: paired cohort differences with clustered uncertainty\nSecondary: descriptive subgroup pooled MAE (these figures)")
    box(8.1, 0.55, 6.5, 1.35, "7  Score the chosen model once",
        "Apply inner-train transforms to held-out cohorts\nNo training or model selection on test samples\nSave existing prediction / metric tables")
    arrow((12.2, 2.88), (12.2, 2.02))
    ax.plot([14.72, 14.9, 14.9, 14.72], [6.2, 6.2, 1.2, 1.2], color=ps.ORANGE, linewidth=1.3)
    arrow((14.85, 1.2), (14.72, 1.2), ps.ORANGE)
    arrow((7.98, 1.2), (7.42, 1.2))
    ax.text(0.3, 0.05, "Existing protocol only; no new training. P7 here means GAT / GIN / GraphSAGE; RGCN is outside these input tables.",
            fontsize=9, color=ps.INK_2)
    save_pair(fig, root, "fig_pipeline_zr")


def main() -> None:
    """Validate inputs, refuse output collisions, then render and write provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=ROOT,
                        help="New output root; all generated paths contain zr.")
    args = parser.parse_args()
    out = args.out_root.resolve()
    paths = destinations(out)
    guard_outputs(paths)
    data, sources = read_inputs(ROOT)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    ps.apply_style()
    plt.rcParams["svg.fonttype"] = "none"
    for dim in ("age_group", "platform"):
        dot_figure(data, dim, out)
    celltype_figure(data, out)
    pipeline_figure(out)
    data.to_csv(out / "results/subsets_zr/plotted_values_zr.csv", index=False, lineterminator="\n")
    manifest = {"sources": sources, "panels": PANELS,
                "metric": "subgroup sample-pooled MAE per seed, averaged across seeds",
                "uncertainty": "not available in inputs; no error bars or inferential claims",
                "script_sha256": digest(Path(__file__)),
                "style_sha256": digest(ROOT / "src/plot_style.py")}
    (out / "results/subsets_zr/manifest_zr.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "figures/captions_subsets_zr.md").write_text(CAPTIONS, encoding="utf-8")
    print(f"Wrote {len(paths)} zr outputs from {len(sources)} tracked CSVs ({len(data)} displayed values).")


if __name__ == "__main__":
    main()
