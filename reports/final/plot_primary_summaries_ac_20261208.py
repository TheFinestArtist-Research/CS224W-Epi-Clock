"""Plot complete frozen primary summaries in a fixed order, without selection.

Inputs are named output directories of the pinned operational summarizer only.
No experiment runner, model, per-sample prediction, or unselected candidate table
is imported or opened. Error bars describe the SD of three five-fold seed means.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/codex_primary_plot_mplconfig_20261208")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
import pandas as pd


SUMMARIZER = Path("/home/anna_intercellular_ai/DBDS/agent_exchange/audit_tools/codex_20261208/summarize_cs224w_primary_codex.py")
SUMMARIZER_SHA = "63a40d5e8f223c0bb27e5b06b72b8466c33bbe21fc5f6e210cf5e20fec266662"
COLLECTOR_SHA = "4b1d84928d4206c755979bfefe101429be0e27b337ca721608d12b392c0ccc8f"
AUDITOR_SHA = "dc85635743dad497ee523a4de634a76b5dfc4a21c45d2ff69ed2bc0785aed825"
COMMIT = "6758b83300e6d1497be5f8f714946d21373210ad"
SOURCE_HASHES = {
    "cross_platform_prop_ac.py": "0196b189e2820d577d4eb26b957f9e39575c99e753e49afaff42da442ac49ee2",
    "bio_module_deconf_ac.py": "f2c6f9cb574c8c6da7f5ddafb9d66d5b4d4703f4d47070ac0852183c0d50b099",
    "support_tune_blend_ac.py": "f1992275e8a36d7d0a73b829cc473c34d133e8706ae262bea4f31c8982c35918",
}
SEEDS = (0, 1, 2)
UNITS = tuple(itertools.product(SEEDS, range(5)))
FOUR_MAES = ("val_cohort_mae", "val_pooled_mae", "score_cohort_mae", "score_pooled_mae")
CONFIG_GRID = [
    {"id": "cfg0_lr1e-3_wd1e-4", "lr": 0.001, "weight_decay": 0.0001},
    {"id": "cfg1_lr1e-3_wd1e-3", "lr": 0.001, "weight_decay": 0.001},
    {"id": "cfg2_lr3e-4_wd1e-4", "lr": 0.0003, "weight_decay": 0.0001},
    {"id": "cfg3_lr3e-4_wd1e-3", "lr": 0.0003, "weight_decay": 0.001},
]
COMMON_CONFIG = {"commit": COMMIT, "k": 2000, "device": "cuda"}
FIXED_CONFIG = {
    "t1": {**COMMON_CONFIG, "primary_mask": "gpl8490_27k", "primary_endpoint": "mlp_S_cohort_mae",
           "gamma_grid": [0.01, 0.1, 1.0], "ridge_alpha_grid": [1.0, 10.0, 100.0, 500.0],
           "neural_imputer_lrs": [0.001, 0.0003]},
    "t2": {**COMMON_CONFIG, "n_reps": 3, "cgi_bins": ["Island", "N_Shore", "S_Shore", "N_Shelf", "S_Shelf", "non_cgi"],
           "coral_grid": [0.1, 1.0], "ref_abs_corr_max": 0.02, "min_finite_ref_per_bin": 5},
    "t3": {**COMMON_CONFIG, "n_reps": 3, "include_secondary_archs": False, "run_rotations": False,
           "config_grid": CONFIG_GRID, "blend_grid": [round(i / 10, 1) for i in range(11)],
           "blend_scale": "Horvath transformed-age F(age), inverted to years",
           "primary_selector": "inner_validation_cohort_mean_mae"},
}
MASKS = ("gpl8490_27k", "altumage_20k", "genomic_block_50pct", "classical_clocks_667")
T1_ARMS = ("unmasked_oracle_ref", "mean_impute", "ledoit_wolf_dense", "panel_ridge", "comethyl_fp",
           "comethyl_rewired_fp", "comethyl_rewired_permw_fp", "comethyl_er_fp", "gmrf_spd_fp",
           "gmrf_rewired_spd_fp", "mask_mlp", "mask_gnn", "mask_gnn_rewired", "mask_gnn_er", "mask_gnn_empty")
T1_LABELS = ("Unmasked reference", "Mean imputation", "Dense Ledoit–Wolf", "Panel Ridge", "Co-methylation diffusion",
             "Rewired diffusion", "Rewired + permuted weights", "ER diffusion", "Sparse GMRF", "Rewired sparse GMRF",
             "Mask MLP", "Mask GNN", "Rewired mask GNN", "ER mask GNN", "Empty-edge mask GNN")
T2_ARMS = ("enet", "enet_ref", "mlp_S", "mlp_S_ref", "mlp_S_coral", "mlp_S_ref_coral") + tuple(
    f"biomod{control}_{mode}" for control in ("", "_rewired0", "_rewired1", "_empty")
    for mode in ("raw", "ref", "coral", "ref_coral"))
NEURAL = ("mlp_S", "gcn_S", "gcn_rewired_S", "gcn_er_S", "gcn_empty_S")
STANDALONE = ("enet", "ridge", *NEURAL, "mlp_S_hist_pooled_rep0")
SELECTED_BLOCKS = {"enet": "baseline", "ridge": "baseline", "mlp_S_hist_pooled_rep0": "historical_ref",
                   **{arm: "primary" for arm in NEURAL}}
MODEL_LABELS = {"enet": "ElasticNet", "ridge": "Ridge", "mlp_S": "MLP",
                "gcn_S": "Co-methylation GCN", "gcn_rewired_S": "Rewired GCN", "gcn_er_S": "ER GCN",
                "gcn_empty_S": "Empty-edge GCN", "mlp_S_hist_pooled_rep0": "Historical MLP"}
BLEND_MODES = ("val_selected", "fixed_50_50")
SEED_COLORS = ("#0072B2", "#D55E00", "#009E73")
SEED_MARKERS = ("o", "^", "s")
ABS_TOL = 1e-8
REL_TOL = 1e-10
PROVENANCE_LIMIT = (
    "The pinned summarizer does not hash generated CSVs in its provenance. This plotter records their hashes "
    "and checks exact rosters, metadata and seed/summary agreement. A coordinated edit of both CSVs cannot "
    "be authenticated without the separate post-summary hash receipt or recomputation from audited unit inputs. "
    "The 15-unit descriptive SD cannot be reconstructed from three seed means and is not plotted."
)


class PlotError(ValueError):
    """Required complete, fixed, provenance-backed plotting inputs are invalid."""


def require(condition, message):
    """Raise an operational error without printing scientific values."""
    if not condition:
        raise PlotError(message)


def canonical(value):
    """Compare strict JSON semantics, including numeric versus Boolean fields."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(raw):
    """Return the SHA256 of the exact bytes consumed."""
    return hashlib.sha256(raw).hexdigest()


def safe_path(path):
    """Require explicit absolute paths outside closed experiment archives/logs."""
    path = Path(path)
    require(path.is_absolute(), "Paths must be explicit and absolute")
    resolved = path.resolve()
    require("runs_with_test_metrics" not in resolved.parts and "Agent" not in resolved.parts,
            "Closed archives are outside this plotting helper")
    require(not re.match(r"(?:train_log_.*\.csv|history_.*\.json|q_.*\.log)$", resolved.name),
            "Closed logs are outside this plotting helper")
    return resolved


def read_input(path, evidence):
    """Read one regular explicitly named input, preserving its byte evidence."""
    require(path.is_file() and not path.is_symlink(), f"Missing regular input: {path.name}")
    require(path.stat().st_size <= 32 * 1024 * 1024, "Unexpectedly large summary input")
    raw = path.read_bytes()
    evidence[path.name] = {"sha256": digest(raw), "bytes": len(raw)}
    return raw


def worker_for(track, seed):
    """Return the recorded primary worker assignment, without contacting it."""
    return 1 if track == "t1" or (track == "t3" and seed == 2) else (3 if track == "t2" else 2)


def table_specs(track):
    """Return complete fixed summary families, excluding unselected candidates."""
    if track == "t1":
        metrics = tuple(f"{clock}_{scale}_mae" for clock in ("mlp_S", "enet", "blend50")
                        for scale in ("cohort", "pooled")) + ("unmasked_mlp_S_cohort_mae",)
        return {"units": {"groups": ("mask", "arm"), "roster": tuple(itertools.product(MASKS, T1_ARMS)), "metrics": metrics}}
    if track == "t2":
        return {"units": {"groups": ("arm",), "roster": tuple((arm,) for arm in T2_ARMS), "metrics": FOUR_MAES}}
    return {
        "selected_standalone": {"groups": ("block", "arm"),
                                "roster": tuple((block, arm) for arm, block in SELECTED_BLOCKS.items()), "metrics": FOUR_MAES},
        "blends": {"groups": ("mode", "component", "blend_arm"),
                   "roster": tuple((mode, arm, f"blend_{mode}__enet_plus_{arm}")
                                   for mode in BLEND_MODES for arm in ("ridge", *NEURAL)), "metrics": FOUR_MAES},
    }


def check_evidence(value):
    """Check a recorded source-file digest/size without following its path."""
    require(isinstance(value, dict) and bool(re.fullmatch(r"[0-9a-f]{64}", str(value.get("sha256", ""))))
            and type(value.get("bytes")) is int and value["bytes"] > 0, "Invalid recorded artifact evidence")


def check_provenance(provenance, track):
    """Require complete frozen source/config and all 15 recorded audit identities."""
    require(provenance.get("status") == "complete" and provenance.get("track") == track, "Provenance is not complete for this track")
    require(provenance.get("commit") == COMMIT and provenance.get("source_sha256") == SOURCE_HASHES,
            "Unexpected frozen scientific source provenance")
    require(provenance.get("helper_sha256") == SUMMARIZER_SHA and provenance.get("collector_sha256") == COLLECTOR_SHA
            and provenance.get("auditor_sha256") == AUDITOR_SHA, "Unexpected operational helper provenance")
    require(canonical(provenance.get("fixed_config")) == canonical(FIXED_CONFIG[track]), "Fixed scientific configuration differs")
    units = provenance.get("unit_provenance")
    require(isinstance(units, list) and len(units) == 15, "Missing complete unit provenance")
    expected = {f"{track}_s{seed}f{fold}": worker_for(track, seed) for seed, fold in UNITS}
    seen, versions = set(), set()
    expected_files = {"config.json"}
    if track in ("t1", "t2"):
        expected_files |= {"units.csv", "predictions_primary_27k.csv.gz" if track == "t1" else "predictions.csv.gz"}
    else:
        expected_files |= {"selected_units.csv", "blend_units.csv", "all_candidates.csv", "predictions_va_and_sc.csv.gz"}
    for item in units:
        require(isinstance(item, dict), "Invalid unit provenance")
        unit = item.get("unit")
        require(unit in expected and unit not in seen and type(item.get("worker")) is int
                and item["worker"] == expected[unit], "Missing, duplicate or unexpected primary unit/worker")
        seen.add(unit)
        folder = item.get("folder")
        require(isinstance(folder, str) and folder and Path(folder).name == folder and folder not in (".", ".."),
                "Invalid recorded unit folder")
        check_evidence(item.get("archive"))
        metadata = item.get("metadata", {})
        require(isinstance(metadata, dict) and set(metadata) == {"receipt.json", "audit_receipt.json", "audit.json"},
                "Missing recorded audit receipt evidence")
        files = item.get("files", {})
        require(isinstance(files, dict) and expected_files <= set(files), "Missing recorded unit source-file evidence")
        for entry in [*metadata.values(), *files.values()]:
            check_evidence(entry)
        version = item.get("torch")
        require(isinstance(version, str) and bool(version), "Missing recorded Torch version")
        versions.add(version)
    require(set(expected) == seen and len(versions) == 1, "Unit coverage or software versions differ")


def numeric(frame, columns, *, integer=False, nonnegative=True):
    """Convert required numeric fields and reject missing/nonfinite/bad values."""
    require(set(columns) <= set(frame), "Required summary numeric field missing")
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        values = frame[column].to_numpy(dtype=np.float64)
        require(np.isfinite(values).all() and (not nonnegative or (values >= 0).all()), "Invalid finite/nonnegative summary value")
        if integer:
            require((values == np.floor(values)).all(), "Invalid integer summary coordinate/count")
            frame[column] = values.astype(np.int64)


def expected_labels(track, family, identity, metric):
    """Reproduce scope labels from the pinned summarizer without inspecting values."""
    split = "inner_validation" if metric.startswith("val_") else "inner_scoring"
    scale = "cohort_mean_within_unit" if "cohort" in metric else "pooled_within_unit"
    replayed = (track == "t1" and identity["mask"] == MASKS[0] and not metric.startswith("unmasked_")) or (
        track == "t2" and split == "inner_scoring") or track == "t3"
    labels = {"track": track, "family": family, "aggregation_scope": "fold_mean_inner_units",
              "endpoint_scope": split, "within_unit_scale": scale, "units": "years",
              "independent_replay": "passed" if replayed else "not_replayed",
              "metric_role": "repeated_unmasked_reference" if metric.startswith("unmasked_") else "reported_MAE"}
    if track == "t1":
        labels.update(is_primary_mask=str(identity["mask"] == MASKS[0]),
                      mask_regime="ood_extreme_stress" if identity["mask"] == MASKS[-1] else "cross_platform_panel")
    return labels


def parse_table(raw):
    """Parse CSV text with strict headers and string identities preserved."""
    text = raw.decode("utf-8-sig")
    header = next(csv.reader(io.StringIO(text)), [])
    require(header and len(set(header)) == len(header), "Empty or duplicate CSV columns")
    frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    require(not frame.empty, "Empty summary table")
    return frame


def check_family(seed_table, summary, spec, track, family):
    """Check all family groups/metrics/seed rows and recompute the plotted dispersion."""
    groups, metrics = list(spec["groups"]), spec["metrics"]
    keys = [*groups, "metric"]
    expected = {(*identity, metric) for identity in spec["roster"] for metric in metrics}
    for frame, is_seed in ((seed_table, True), (summary, False)):
        identity_columns = [*keys, *( ["fold_seed"] if is_seed else [])]
        require(set(identity_columns) <= set(frame), "Missing summary identity columns")
        if is_seed:
            numeric(frame, ["fold_seed", "n_folds"], integer=True)
            numeric(frame, ["fold_mean_mae"])
            require(frame.fold_seed.isin(SEEDS).all() and frame.n_folds.eq(5).all(), "Incomplete seed/fold counts")
            target = {(*key, seed) for key in expected for seed in SEEDS}
        else:
            numeric(frame, ["n_units", "n_seeds", "folds_per_seed"], integer=True)
            require(frame.n_units.eq(15).all() and frame.n_seeds.eq(3).all() and frame.folds_per_seed.eq(5).all(),
                    "Summary is not complete: 15 units, 3 seeds, 5 folds")
            numeric(frame, ["unit_mean_mae", "descriptive_unit_sd", "seed_mean_sd",
                            *(f"seed_{seed}_mean_mae" for seed in SEEDS)])
            target = expected
        require(not frame.duplicated(identity_columns).any(), "Duplicate summary group/metric/seed")
        require(set(frame[identity_columns].itertuples(index=False, name=None)) == target,
                "Missing or unexpected family group/metric/seed coverage")
        for row in frame.to_dict("records"):
            labels = expected_labels(track, family, {group: row[group] for group in groups}, row["metric"])
            require(all(row.get(key) == value for key, value in labels.items()), "Summary scope or independent-replay label differs")
    seed_index = seed_table.set_index([*keys, "fold_seed"])
    for row in summary.to_dict("records"):
        identity = tuple(row[key] for key in keys)
        values = np.asarray([seed_index.loc[(*identity, seed), "fold_mean_mae"] for seed in SEEDS], dtype=float)
        reported = np.asarray([row[f"seed_{seed}_mean_mae"] for seed in SEEDS], dtype=float)
        require(np.allclose(values, reported, rtol=REL_TOL, atol=ABS_TOL), "Summary seed means differ from per-seed CSV")
        require(np.isclose(np.mean(values), row["unit_mean_mae"], rtol=REL_TOL, atol=ABS_TOL)
                and np.isclose(np.std(values, ddof=1), row["seed_mean_sd"], rtol=REL_TOL, atol=ABS_TOL),
                "Summary mean/seed SD do not replay from all three seed means")


def validate_summary(summary_dir: Path, track: str) -> dict:
    """Validate complete summaries before plotting or creating an output directory."""
    require(track in FIXED_CONFIG, "Unsupported primary track")
    summary_dir = safe_path(summary_dir)
    require(summary_dir.is_dir(), "Summary directory missing")
    require(SUMMARIZER.is_file() and not SUMMARIZER.is_symlink()
            and digest(SUMMARIZER.read_bytes()) == SUMMARIZER_SHA, "Pinned summarizer source changed")
    evidence = {}
    complete = json.loads(read_input(summary_dir / "completeness.json", evidence))
    required = {"track": track, "status": "complete", "expected_units": 15, "present_units": 15,
                "missing_units": [], "scientific_summaries_written": True}
    require(all(canonical(complete.get(key)) == canonical(value) for key, value in required.items()),
            "Track is incomplete; no figure may be drawn")
    provenance = json.loads(read_input(summary_dir / "provenance.json", evidence))
    check_provenance(provenance, track)
    tables = {}
    for family, spec in table_specs(track).items():
        seed_table = parse_table(read_input(summary_dir / f"{family}_per_seed.csv", evidence))
        summary = parse_table(read_input(summary_dir / f"{family}_summary.csv", evidence))
        check_family(seed_table, summary, spec, track, family)
        tables[family] = {"per_seed": seed_table, "summary": summary}
    return {"track": track, "summary_dir": summary_dir, "tables": tables,
            "completeness": complete, "provenance": provenance, "input_evidence": evidence,
            "source_csv_hashes": {name: value["sha256"] for name, value in evidence.items() if name.endswith(".csv")}}


def selected_rows(validated, family, arms, metric, **filters):
    """Extract fixed named rows in declared order, never sorted by an outcome."""
    frame = validated["tables"][family]["summary"]
    rows = frame.loc[frame.metric.eq(metric)]
    for column, value in filters.items():
        rows = rows.loc[rows[column].eq(value)]
    arm_column = "blend_arm" if family == "blends" else "arm"
    rows = rows.loc[rows[arm_column].isin(arms)]
    require(set(rows[arm_column]) == set(arms) and len(rows) == len(arms), "Plot group coverage differs")
    require(rows.independent_replay.eq("passed").all() and rows.endpoint_scope.eq("inner_scoring").all(),
            "Plotted endpoint lacks a passed independent scoring replay")
    return rows.set_index(arm_column).loc[list(arms)].reset_index()


def axis_label(scale):
    """Name the hierarchy so within-unit pooling cannot be mistaken for global pooling."""
    return "Fold-mean inner cohort MAE (years)" if scale == "cohort" else "Fold-mean within-unit pooled MAE (years)"


def panel_record(title, arms, *, reused=()):
    """Record the predetermined displayed arm and seed inventory."""
    return {"title": title, "arms": list(arms), "seed_ids": list(SEEDS),
            "n_seed_points": len(arms) * len(SEEDS), "reused_arms": list(reused)}


def draw_panel(ax, rows, labels, title, x_max, *, reference_first=False):
    """Draw every seed mean, plus mean ± descriptive seed-mean sample SD."""
    n = len(rows)
    for index in range(n):
        if index % 2 == 0:
            ax.axhspan(index - 0.48, index + 0.48, color="#F6F7F8", zorder=0)
    if reference_first:
        ax.axhspan(-0.48, 0.48, color="#E8ECEF", zorder=0.1)
        ax.axhline(0.5, color="#7E8990", linewidth=0.8, linestyle=(0, (3, 2)))
    y = np.arange(n)
    for seed, color, marker, shift in zip(SEEDS, SEED_COLORS, SEED_MARKERS, (-0.21, -0.07, 0.07)):
        ax.scatter(rows[f"seed_{seed}_mean_mae"], y + shift, color=color, marker=marker,
                   s=23, linewidths=0.45, edgecolors="white", zorder=4)
    ax.errorbar(rows.unit_mean_mae, y + 0.22, xerr=rows.seed_mean_sd, fmt="D", markersize=3.1,
                color="#202A33", linewidth=1.0, capsize=2.4, zorder=3)
    ax.set_yticks(y, labels=labels, fontsize=9.0)
    ax.set_ylim(n - 0.45, -0.5)
    ax.set_xlim(*x_max)
    ax.set_title(title, fontsize=10.1, loc="left", pad=11, fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DCE1E4", linewidth=0.65)
    ax.tick_params(axis="both", length=0, pad=5, labelsize=8.7)
    ax.locator_params(axis="x", nbins=5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#AEB8BF")
    if reference_first:
        ax.get_yticklabels()[0].set_fontweight("bold")


def figure_common(fig, title, scale, *, subtitle=None):
    """Add the shared scale/seed legend and explicit noninferential interpretation."""
    fig.suptitle(title, x=0.035, y=0.985, ha="left", fontsize=12.4, fontweight="bold", color="#172D3E")
    if subtitle:
        fig.text(0.035, 0.950, subtitle, ha="left", va="top", fontsize=8.8, color="#52616D")
    handles = [Line2D([], [], marker=marker, linestyle="none", color=color, markersize=5,
                      label=f"Seed {seed}: five-fold mean")
               for seed, color, marker in zip(SEEDS, SEED_COLORS, SEED_MARKERS)]
    handles.append(Line2D([], [], marker="D", linestyle="-", color="#202A33", markersize=3.3,
                          label="Mean ± seed-mean SD"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.047),
               frameon=False, fontsize=8.0, ncol=2, columnspacing=1.9, handletextpad=0.5)
    fig.supxlabel(axis_label(scale), fontsize=9.4, y=0.126)
    fig.text(0.5, 0.021, "15 overlapping inner units · descriptive SD across 3 seed means · no inferential interval",
             ha="center", fontsize=8.1, color="#52616D")


def max_extent(groups):
    """Use a common axis that includes zero and every seed/SD extent."""
    largest = max(float(np.max(np.maximum(rows.unit_mean_mae + rows.seed_mean_sd,
                                          rows[[f"seed_{seed}_mean_mae" for seed in SEEDS]].max(axis=1))))
                  for rows in groups)
    smallest = min(float(np.min(rows.unit_mean_mae - rows.seed_mean_sd)) for rows in groups)
    require(np.isfinite(largest) and np.isfinite(smallest), "Plot extent is nonfinite")
    return min(smallest * 1.05, 0.0), max(largest * 1.10, 1.0)


def make_figures(validated, scale):
    """Create the entire fixed track inventory without inspecting candidate outcomes."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none",
                         "svg.hashsalt": "ac_primary_summaries_20261208", "savefig.facecolor": "white"})
    track = validated["track"]
    metric = f"mlp_S_{scale}_mae" if track == "t1" else f"score_{scale}_mae"
    created = []
    if track == "t1":
        rows = selected_rows(validated, "units", T1_ARMS, metric, mask=MASKS[0])
        fig, ax = plt.subplots(figsize=(7.5, 7.4))
        fig.subplots_adjust(left=0.315, right=0.965, top=0.865, bottom=0.185)
        draw_panel(ax, rows, T1_LABELS, "All 14 imputation methods + unmasked reference", max_extent([rows]), reference_first=True)
        figure_common(fig, "Track 1 · primary 27K mask, frozen support-MLP clock", scale,
                      subtitle="GPL8490 mask; unmasked row is a separately labeled reference, not an imputer.")
        created.append((fig, {"name": f"track1_{scale}", "metric": metric, "axis_label": axis_label(scale),
                             "panels": [panel_record("Primary27K · frozen mlp_S", T1_ARMS)]}))
    elif track == "t2":
        definitions = (("raw", "No reference features\nNo cohort penalty", "mlp_S", "enet", False),
                       ("ref", "Reference features\nNo cohort penalty", "mlp_S_ref", "enet_ref", False),
                       ("coral", "No reference features\nWith cohort penalty", "mlp_S_coral", "enet", True),
                       ("ref_coral", "Reference features\nWith cohort penalty", "mlp_S_ref_coral", "enet_ref", True))
        groups = []
        for mode, title, mlp, enet, reused in definitions:
            arms = tuple(f"biomod{control}_{mode}" for control in ("", "_rewired0", "_rewired1", "_empty")) + (mlp, enet)
            groups.append((selected_rows(validated, "units", arms, metric), arms, title, enet, reused))
        fig, axes = plt.subplots(2, 2, figsize=(7.5, 7.7))
        fig.subplots_adjust(left=0.145, right=0.965, top=0.845, bottom=0.190, wspace=0.55, hspace=0.68)
        x_max = max_extent([group[0] for group in groups])
        panels = []
        for ax, (rows, arms, title, enet, reused) in zip(axes.flat, groups):
            draw_panel(ax, rows, ("Real modules", "Rewire 1", "Rewire 2", "Empty edges", "Matched MLP", "EN anchor"), title, x_max)
            panels.append(panel_record(title.replace("\n", " / "), arms, reused=(enet,) if reused else ()))
        figure_common(fig, "Track 2 · modules with matched reference access", scale,
                      subtitle="Age-residualized cohort-mean penalty. Each unpenalized EN anchor is reused across penalty panels.")
        created.append((fig, {"name": f"track2_{scale}", "metric": metric, "axis_label": axis_label(scale), "panels": panels}))
    else:
        primary, historical = STANDALONE[:-1], STANDALONE[-1:]
        rows = selected_rows(validated, "selected_standalone", STANDALONE, metric)
        primary_rows, historical_rows = rows.iloc[:-1], rows.iloc[-1:]
        fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.8), gridspec_kw={"height_ratios": [7, 1.45]})
        fig.subplots_adjust(left=0.285, right=0.965, top=0.855, bottom=0.210, hspace=0.67)
        x_max = max_extent([rows])
        draw_panel(axes[0], primary_rows, [MODEL_LABELS[arm] for arm in primary], "Selected standalone arms", x_max)
        draw_panel(axes[1], historical_rows, [MODEL_LABELS[arm] for arm in historical], "Separate historical reference", x_max)
        figure_common(fig, "Track 3 · selected standalone clocks", scale,
                      subtitle="Historical MLP: pooled-validation selection, one repetition; kept separate from matched tuning.")
        created.append((fig, {"name": f"track3_standalone_{scale}", "metric": metric, "axis_label": axis_label(scale),
                             "panels": [panel_record("Selected standalone arms", primary),
                                        panel_record("Historical pooled-selector MLP · one repetition", historical)]}))
        groups = []
        for mode, title in zip(BLEND_MODES, ("Validation-selected component weight", "Fixed 50/50 blend")):
            arms = tuple(f"blend_{mode}__enet_plus_{arm}" for arm in ("ridge", *NEURAL))
            groups.append((selected_rows(validated, "blends", arms, metric, mode=mode), arms, title))
        fig, axes = plt.subplots(2, 1, figsize=(7.5, 8.1))
        fig.subplots_adjust(left=0.325, right=0.965, top=0.865, bottom=0.180, hspace=0.45)
        x_max = max_extent([group[0] for group in groups])
        labels = ["EN + " + MODEL_LABELS[arm] for arm in ("ridge", *NEURAL)]
        panels = []
        for ax, (rows, arms, title) in zip(axes, groups):
            draw_panel(ax, rows, labels, title, x_max)
            panels.append(panel_record(title, arms))
        figure_common(fig, "Track 3 · every planned ElasticNet blend", scale,
                      subtitle="Both blend modes retained; predictions blend in transformed-age space before inversion.")
        created.append((fig, {"name": f"track3_blends_{scale}", "metric": metric,
                             "axis_label": axis_label(scale), "panels": panels}))
    return created


def check_text_bounds(fig):
    """Fail on clipped visible text rather than silently saving an unreadable figure."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    # Locators retain some out-of-view tick Text objects that Axis never draws.
    # Check only ticks inside the displayed interval, plus all actual plot text.
    labels = list(fig.texts)
    for legend in fig.legends:
        labels.extend(legend.get_texts())
    for ax in fig.axes:
        labels.extend([ax.title, ax._left_title, ax._right_title, *ax.texts])
        for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            labels.extend([axis.label, axis.offsetText])
            low, high = sorted(limits)
            for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                if low <= tick.get_loc() <= high:
                    labels.extend([tick.label1, tick.label2])
    outside = []
    for label in labels:
        if not label.get_visible() or not label.get_text():
            continue
        bounds = label.get_window_extent(renderer)
        if bounds.x0 < -1 or bounds.y0 < -1 or bounds.x1 > width + 1 or bounds.y1 > height + 1:
            outside.append(label.get_text())
    require(not outside, "Rendered text would be clipped: " + repr(outside))


def caption_for(track, scale, figure):
    """Describe estimands, fixed inventory and limitations without outcome claims."""
    caption = (f"**{figure['name']}.** All points are five-fold means within fold seed 0, 1 or 2. "
               "Black diamonds show their equal mean; bars show the sample SD (ddof=1) of those three seed means. "
               "All 15 predetermined inner units (three fold seeds × five outer folds) are present. "
               "These units overlap and have prior development exposure; dispersion is descriptive, not a confidence interval "
               "or independent-replication claim. No outer-test performance is displayed. ")
    if scale == "cohort":
        caption += "The endpoint is fold-mean inner-scoring cohort-mean age MAE, in years: each unit first averages cohort MAEs equally. "
    else:
        caption += ("The endpoint is fold-mean within-unit pooled age MAE, in years: sample-pooled MAE is computed separately "
                    "inside each scoring unit before averaging folds and seeds. It is not global pooled-sample MAE. ")
    if track == "t1":
        caption += ("The primary GPL8490/27K mask and frozen support-MLP clock are fixed in advance. "
                    "Every one of the 14 imputation methods and the unmasked reference is retained in fixed order. "
                    "The shaded unmasked row is an oracle reference, not an available imputation method. "
                    "This uses the audited mlp_S endpoint for that row, not the repeated unmasked diagnostic column. ")
    elif track == "t2":
        caption += ("The four panels cross reference-feature access with the age-residualized cohort-mean activation penalty. "
                    "Each includes real modules, two rewires, empty edges, the matched MLP, and an access-matched ElasticNet anchor. "
                    "ElasticNet is unpenalized: the same enet row is reused in both no-reference panels and the same enet_ref row "
                    "in both reference panels. They are not separate penalty fits. The penalty is not general covariance CORAL "
                    "and this observational comparison does not establish causal deconfounding. ")
    else:
        caption += ("All eight selected standalone arms are retained across the standalone panels, including the separately "
                    "labeled historical pooled-validation-selector MLP with one repetition. All 12 blend rows are retained "
                    "across validation-selected and fixed 50/50 panels. Component order is Ridge, MLP, real, rewired, ER, empty GCN. "
                    "Blends operate in Horvath transformed-age space before inversion. No unselected candidate table is read or "
                    "used to choose a configuration, comparison, panel or order. ")
    caption += ("All plotted endpoints carry passed independent-replay labels in the pinned complete summary. "
                "The original 15-unit SD remains in source tables and is a different descriptive quantity from the plotted seed-mean SD. "
                + PROVENANCE_LIMIT)
    return caption


def build_plots(summary_dir: Path, output_dir: Path, track: str, include_pooled: bool = False) -> dict:
    """Create a fresh complete figure bundle after all fixed input gates pass."""
    output_dir = safe_path(output_dir)
    summary_dir = safe_path(summary_dir)
    require(output_dir.parent.is_dir() and not output_dir.exists() and not output_dir.is_symlink(), "Output must be a fresh directory")
    require(not output_dir.is_relative_to(summary_dir) and not summary_dir.is_relative_to(output_dir), "Output and inputs must be separate")
    validated = validate_summary(summary_dir, track)
    stage = Path(tempfile.mkdtemp(prefix=".primary-plots-", dir=output_dir.parent))
    figures = []
    try:
        manifest = {"schema_version": 1, "status": "complete", "track": track, "commit": COMMIT,
                    "summarizer_sha256": SUMMARIZER_SHA, "plotter_sha256": digest(Path(__file__).read_bytes()),
                    "source_sha256": SOURCE_HASHES, "input_directory": str(summary_dir),
                    "input_evidence": validated["input_evidence"], "source_csv_hashes": validated["source_csv_hashes"],
                    "seed_ids": list(SEEDS), "n_units": 15, "n_folds_per_seed": 5,
                    "order": "Frozen method inventory; never ranked or selected by outcomes",
                    "error_bars": "Sample SD (ddof=1) across 3 five-fold seed means; descriptive only",
                    "summary_check_tolerances": {"absolute": ABS_TOL, "relative": REL_TOL},
                    "provenance_limitation": PROVENANCE_LIMIT, "matplotlib": matplotlib.__version__,
                    "png_dpi": 320, "svg_text": "editable", "figures": []}
        for scale in ("cohort", "pooled") if include_pooled else ("cohort",):
            figures.extend(make_figures(validated, scale))
        for fig, info in figures:
            check_text_bounds(fig)
            info["text_bounds_checked"] = True
            info["files"] = {}
            for extension in ("svg", "png"):
                name = info["name"] + "." + extension
                fig.savefig(stage / name, format=extension, dpi=320,
                            metadata={"Title": info["name"], **({"Date": None} if extension == "svg" else {})})
                info["files"][extension] = {"name": name, "sha256": digest((stage / name).read_bytes())}
            caption_name = info["name"] + ".caption.md"
            (stage / caption_name).write_text(caption_for(track, scale="cohort" if info["name"].endswith("_cohort") else "pooled", figure=info)
                                             + "\n", encoding="utf-8")
            info["files"]["caption"] = {"name": caption_name, "sha256": digest((stage / caption_name).read_bytes())}
            manifest["figures"].append(info)
        # Hash the same named files again; never walk collection directories.
        for name, evidence in validated["input_evidence"].items():
            raw = (summary_dir / name).read_bytes()
            require({"sha256": digest(raw), "bytes": len(raw)} == evidence, "Summary input changed during plotting")
        (stage / "provenance.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        require(not output_dir.exists(), "Output directory appeared concurrently")
        stage.rename(output_dir)
        return manifest
    finally:
        for fig, _ in figures:
            plt.close(fig)
        if stage.exists():
            shutil.rmtree(stage)


def main(argv=None):
    """Print operational success/failure only; scientific values remain in figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--track", choices=tuple(FIXED_CONFIG), required=True)
    parser.add_argument("--include-pooled", action="store_true")
    args = parser.parse_args(argv)
    try:
        build_plots(args.summary_dir, args.output_dir, args.track, args.include_pooled)
    except Exception:
        print("FAIL")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
