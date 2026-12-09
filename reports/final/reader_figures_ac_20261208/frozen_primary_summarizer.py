#!/usr/bin/env python3
"""Descriptive MAE summaries of complete, audited frozen primary tracks only.

Five inner-scoring fold units are averaged within each fold seed. Report the
mean of all 15 units, their descriptive sample SD, all three seed means and the
sample SD of those means. Neither SD is an inferential interval. No fitting,
ranking, selection, tests, predictions pooling, or runner imports occur.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import itertools
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd


COLLECTOR_PATH = Path("/home/anna_intercellular_ai/DBDS/agent_exchange/audit_tools/codex_20261208/collect_cs224w_primary_codex.py")
COLLECTOR_SHA = "4b1d84928d4206c755979bfefe101429be0e27b337ca721608d12b392c0ccc8f"
AUDITOR_SHA = "dc85635743dad497ee523a4de634a76b5dfc4a21c45d2ff69ed2bc0785aed825"
COMMIT = "6758b83300e6d1497be5f8f714946d21373210ad"
SOURCE_HASHES = {
    "cross_platform_prop_ac.py": "0196b189e2820d577d4eb26b957f9e39575c99e753e49afaff42da442ac49ee2",
    "bio_module_deconf_ac.py": "f2c6f9cb574c8c6da7f5ddafb9d66d5b4d4703f4d47070ac0852183c0d50b099",
    "support_tune_blend_ac.py": "f1992275e8a36d7d0a73b829cc473c34d133e8706ae262bea4f31c8982c35918",
}
UNITS = tuple(itertools.product(range(3), range(5)))
UNIT_KEYS = ["fold_seed", "outer_fold"]
FOUR_MAES = ["val_cohort_mae", "val_pooled_mae", "score_cohort_mae", "score_pooled_mae"]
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
    "t2": {**COMMON_CONFIG, "n_reps": 3,
           "cgi_bins": ["Island", "N_Shore", "S_Shore", "N_Shelf", "S_Shelf", "non_cgi"],
           "coral_grid": [0.1, 1.0], "ref_abs_corr_max": 0.02, "min_finite_ref_per_bin": 5},
    "t3": {**COMMON_CONFIG, "n_reps": 3, "include_secondary_archs": False, "run_rotations": False,
           "config_grid": CONFIG_GRID, "blend_grid": [round(i / 10, 1) for i in range(11)],
           "blend_scale": "Horvath transformed-age F(age), inverted to years",
           "primary_selector": "inner_validation_cohort_mean_mae"},
}
VARIABLE_CONFIG = {"seeds", "folds", "out_tag", "runtime_min", "command", "torch"}
MASKS = ["gpl8490_27k", "altumage_20k", "genomic_block_50pct", "classical_clocks_667"]
T1_ARMS = ["unmasked_oracle_ref", "mean_impute", "ledoit_wolf_dense", "panel_ridge", "comethyl_fp",
           "comethyl_rewired_fp", "comethyl_rewired_permw_fp", "comethyl_er_fp", "gmrf_spd_fp",
           "gmrf_rewired_spd_fp", "mask_mlp", "mask_gnn", "mask_gnn_rewired", "mask_gnn_er", "mask_gnn_empty"]
T2_ARMS = ["enet", "enet_ref", "mlp_S", "mlp_S_ref", "mlp_S_coral", "mlp_S_ref_coral"] + [
    f"biomod{control}_{mode}" for control in ("", "_rewired0", "_rewired1", "_empty")
    for mode in ("raw", "ref", "coral", "ref_coral")]
NEURAL = ["mlp_S", "gcn_S", "gcn_rewired_S", "gcn_er_S", "gcn_empty_S"]
SELECTED_BLOCKS = {"enet": "baseline", "ridge": "baseline", "mlp_S_hist_pooled_rep0": "historical_ref",
                   **{arm: "primary" for arm in NEURAL}}
AUDIT_INPUTS = {
    "t1": {"config.json", "units.csv", "predictions_primary_27k.csv.gz"},
    "t2": {"config.json", "units.csv", "predictions.csv.gz"},
    "t3": {"config.json", "selected_units.csv", "blend_units.csv", "predictions_va_and_sc.csv.gz"},
}


def load_collector():
    """Import only the hash-pinned operational helper, never an experiment runner."""
    require(COLLECTOR_PATH.is_file() and not COLLECTOR_PATH.is_symlink(), "Missing regular collector dependency")
    require(hashlib.sha256(COLLECTOR_PATH.read_bytes()).hexdigest() == COLLECTOR_SHA, "Collector dependency hash mismatch")
    spec = importlib.util.spec_from_file_location("frozen_primary_collector", COLLECTOR_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SummaryError(ValueError):
    """Inputs are incomplete, incompatible, unaudited or corrupted."""


def require(condition, message):
    """Reject invalid input without printing scientific values."""
    if not condition:
        raise SummaryError(message)


def canonical(obj):
    """Compare exact JSON semantics, including booleans versus numeric settings."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def worker_for(track, seed):
    """Return the frozen worker owning a predetermined track/seed."""
    return 1 if track == "t1" or (track == "t3" and seed == 2) else (3 if track == "t2" else 2)


def table_specs(track):
    """Define exact frozen row identities and MAE families, with no metric selection."""
    if track == "t1":
        maes = [f"{clock}_{scale}_mae" for clock in ("mlp_S", "enet", "blend50") for scale in ("cohort", "pooled")]
        return {"units": {"file": "units.csv", "groups": ["mask", "arm"],
                          "roster": list(itertools.product(MASKS, T1_ARMS)), "maes": [*maes, "unmasked_mlp_S_cohort_mae"]}}
    if track == "t2":
        return {"units": {"file": "units.csv", "groups": ["arm"], "roster": [(a,) for a in T2_ARMS], "maes": FOUR_MAES}}
    candidates = [(block, arm, cfg["id"], rep) for arm in NEURAL for cfg in CONFIG_GRID
                  for block, rep in (("primary", 0), ("primary", 1), ("primary", 2), ("primary_3rep_fixed_cfg", -1))]
    blends = [(mode, arm, f"blend_{mode}__enet_plus_{arm}")
              for mode in ("val_selected", "fixed_50_50") for arm in ("ridge", *NEURAL)]
    return {
        "selected_standalone": {"file": "selected_units.csv", "groups": ["block", "arm"],
                                "roster": [(block, arm) for arm, block in SELECTED_BLOCKS.items()], "maes": FOUR_MAES},
        "blends": {"file": "blend_units.csv", "groups": ["mode", "component", "blend_arm"], "roster": blends, "maes": FOUR_MAES},
        "all_candidates": {"file": "all_candidates.csv", "groups": ["block", "arm", "config_id", "model_rep"],
                           "roster": candidates, "maes": FOUR_MAES},
    }


def read_csv_snapshot(raw):
    """Parse one previously hashed CSV with strict headers and preserved string IDs."""
    text = raw.decode("utf-8-sig")
    header = next(csv.reader(io.StringIO(text)), [])
    require(header and len(set(header)) == len(header), "Empty or duplicate CSV header")
    frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    require(not frame.empty, "Empty unit table")
    return frame


def check_table(frame, spec, seed, fold, family, track):
    """Require each frozen unit roster and finite nonnegative reported MAEs exactly once."""
    required = [*UNIT_KEYS, *spec["groups"], *spec["maes"]]
    require(set(required) <= set(frame), "Required unit-table column missing")
    require({col for col in frame if col.endswith("_mae")} == set(spec["maes"]), "Unexpected MAE schema")
    for col in [*UNIT_KEYS, *( ["model_rep"] if "model_rep" in frame else [])]:
        values = pd.to_numeric(frame[col], errors="raise").to_numpy(dtype=float)
        require(np.isfinite(values).all() and (values == np.floor(values)).all(), "Invalid unit/rep coordinate")
        frame[col] = values.astype(np.int64)
    require(set(frame.fold_seed) == {seed} and set(frame.outer_fold) == {fold}, "Rows belong to another unit")
    keys = spec["groups"]
    require(not frame.duplicated(keys).any(), "Duplicate unit/arm key")
    require(set(frame[keys].itertuples(index=False, name=None)) == set(spec["roster"]), "Missing or unexpected arm/config coverage")
    for col in spec["maes"]:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
        require(np.isfinite(frame[col]).all() and (frame[col] >= 0).all(), "Nonfinite or negative reported MAE")
    if track == "t1":
        require({"is_primary_mask", "mask_regime"} <= set(frame), "Missing mask classifications")
        require((frame.is_primary_mask == frame["mask"].map(lambda m: str(m == MASKS[0]))).all(), "Primary mask flag mismatch")
        require((frame.mask_regime == frame["mask"].map(lambda m: "ood_extreme_stress" if m == MASKS[-1] else "cross_platform_panel")).all(), "Mask regime mismatch")
    if track == "t3" and family != "blends":
        require("rotation" in frame and pd.to_numeric(frame.rotation, errors="raise").eq(0).all(), "Nonprimary rotation present")
    if family == "all_candidates":
        expected_idx = {cfg["id"]: i for i, cfg in enumerate(CONFIG_GRID)}
        require({"config_idx", "arch", "graph_kind"} <= set(frame), "Missing candidate identity fields")
        require(pd.to_numeric(frame.config_idx, errors="raise").eq(frame.config_id.map(expected_idx)).all(), "Config index mismatch")
        graph = dict(zip(NEURAL, ["none", "comethyl", "rewired", "er", "empty"]))
        require(frame.graph_kind.eq(frame.arm.map(graph)).all()
                and frame.arch.eq(frame.arm.map(lambda a: "mlp" if a == "mlp_S" else "gcn")).all(), "Candidate architecture/graph mismatch")
    if family == "blends":
        require("weight_comp" in frame, "Missing recorded blend weight")
        weights = pd.to_numeric(frame.weight_comp, errors="raise")
        require(weights.isin(FIXED_CONFIG["t3"]["blend_grid"]).all(), "Recorded blend weight outside frozen grid")
        require(weights[frame["mode"] == "fixed_50_50"].eq(0.5).all(), "Fixed blend weight mismatch")
    return frame


def metric_labels(track, family, group, metric):
    """Explain endpoint scope and the exact limits of the independent replay."""
    split = "inner_validation" if metric.startswith("val_") else "inner_scoring"
    scale = "cohort_mean_within_unit" if "cohort" in metric else "pooled_within_unit"
    replayed = (track == "t1" and group["mask"] == MASKS[0] and not metric.startswith("unmasked_")) or (
        track == "t2" and split == "inner_scoring") or (track == "t3" and family != "all_candidates")
    return {"endpoint_scope": split, "within_unit_scale": scale, "units": "years",
            "independent_replay": "passed" if replayed else "not_replayed",
            "metric_role": "repeated_unmasked_reference" if metric.startswith("unmasked_") else "reported_MAE"}


def aggregate(frame, spec, track, family):
    """Average five folds per seed; retain both descriptive SDs without inference."""
    per_seed, summary = [], []
    for identity, group in frame.groupby(spec["groups"], sort=False, dropna=False):
        identity = identity if isinstance(identity, tuple) else (identity,)
        labels = dict(zip(spec["groups"], identity))
        require(set(group[UNIT_KEYS].itertuples(index=False, name=None)) == set(UNITS) and len(group) == 15,
                "Aggregation requires every predetermined unit exactly once")
        for metric in spec["maes"]:
            common = {"track": track, "family": family, **labels, "metric": metric,
                      "aggregation_scope": "fold_mean_inner_units",
                      **metric_labels(track, family, labels, metric)}
            if track == "t1":
                common.update(is_primary_mask=labels["mask"] == MASKS[0],
                              mask_regime="ood_extreme_stress" if labels["mask"] == MASKS[-1] else "cross_platform_panel")
            means = group.groupby("fold_seed", sort=True)[metric].mean().reindex([0, 1, 2])
            for seed, value in means.items():
                per_seed.append({**common, "fold_seed": int(seed), "n_folds": 5, "fold_mean_mae": float(value)})
            summary.append({**common, "n_units": 15, "n_seeds": 3, "folds_per_seed": 5,
                            "unit_mean_mae": float(means.mean()),
                            "descriptive_unit_sd": float(group[metric].std(ddof=1)),
                            "seed_mean_sd": float(means.std(ddof=1)),
                            **{f"seed_{seed}_mean_mae": float(means.loc[seed]) for seed in range(3)}})
    return pd.DataFrame(per_seed), pd.DataFrame(summary)


def load_unit(c, directory, track, seed, fold):
    """Verify original collection, successful replay receipts and exact primary config."""
    worker, unit = worker_for(track, seed), f"{track}_s{seed}f{fold}"
    metadata = {}
    def read_meta(name):
        raw = c.read_bytes(directory / name, c.MAX_JSON)
        metadata[name] = {"sha256": c.digest(raw), "bytes": len(raw)}
        return c.json_object(raw)
    receipt = read_meta("receipt.json")
    repo = c.safe_path(receipt.get("repo", ""))
    original = c.verify_archive(directory / "archive.tar", worker, unit, repo)
    require(canonical(receipt) == canonical(original), "Collection receipt differs from verified archive")
    result_dir = directory / "results" / receipt["folder"]
    for name, expected in receipt["files"].items():
        require(c.file_evidence(result_dir / name) == expected, "Collected file changed")
    audit_receipt, audit = read_meta("audit_receipt.json"), read_meta("audit.json")
    require(audit_receipt.get("auditor_sha256") == AUDITOR_SHA and audit_receipt.get("status") == "passed"
            and audit_receipt.get("report") == metadata["audit.json"], "Missing successful pinned audit receipt")
    expected_comparisons = {"t1": 90, "t2": 44, "t3": 80}[track]
    comparisons = audit.get("comparisons", [])
    require(audit.get("status") == "passed" and audit.get("reported_run_commit") == COMMIT
            and audit.get("track") == track and audit.get("configured_units") == [[seed, fold]]
            and audit.get("failed_comparisons") == 0 and audit.get("comparison_count") == expected_comparisons
            and len(comparisons) == expected_comparisons and all(row.get("passed") is True for row in comparisons)
            and audit.get("atol_years") == 1e-6 and audit.get("rtol") == 0, "Audit scope or outcome mismatch")
    require(isinstance(audit.get("inputs"), dict) and set(audit["inputs"]) == AUDIT_INPUTS[track], "Audit input coverage mismatch")
    require(all(evidence == receipt["files"].get(name) for name, evidence in audit["inputs"].items()), "Audit input hashes differ")
    raw_config = c.read_bytes(result_dir / "config.json", c.MAX_JSON)
    config = c.json_object(raw_config)
    fixed = {key: value for key, value in config.items() if key not in VARIABLE_CONFIG}
    require(set(config) == set(FIXED_CONFIG[track]) | VARIABLE_CONFIG
            and canonical(fixed) == canonical(FIXED_CONFIG[track]), "Config differs from frozen primary settings")
    require(isinstance(config["torch"], str) and bool(config["torch"]), "Missing Torch provenance")
    frames = {}
    for family, spec in table_specs(track).items():
        raw = c.read_bytes(result_dir / spec["file"])
        require({"sha256": c.digest(raw), "bytes": len(raw)} == receipt["files"][spec["file"]], "Unit table changed during summary")
        frames[family] = check_table(read_csv_snapshot(raw), spec, seed, fold, family, track)
    return frames, {"unit": unit, "worker": worker, "folder": receipt["folder"], "archive": receipt["archive"],
                    "metadata": metadata, "files": receipt["files"], "torch": config["torch"]}


def build_report(collection, output, track, allow_incomplete=False):
    """Write fresh complete summaries, or explicitly partial operational metadata only."""
    require(track in FIXED_CONFIG, "Unsupported track")
    c = load_collector()
    collection, output = c.safe_path(collection), c.safe_path(output)
    require(collection.is_dir() and output.parent.is_dir(), "Input or output-parent directory missing")
    require(not output.exists() and not output.is_symlink(), "Output already exists")
    require(not output.is_relative_to(collection) and not collection.is_relative_to(output), "Output must be separate from collection")
    paths = {(seed, fold): c.safe_path(collection / f"worker{worker_for(track, seed)}_{track}_s{seed}f{fold}") for seed, fold in UNITS}
    missing = [f"{track}_s{s}f{f}" for (s, f), path in paths.items() if not path.is_dir()]
    completeness = {"track": track, "status": "partial" if missing else "complete", "expected_units": 15,
                    "present_units": 15 - len(missing), "missing_units": missing, "scientific_summaries_written": False}
    require(not missing or allow_incomplete, "Track incomplete; no scientific summary written")
    outputs, provenance = {}, []
    if not missing:
        frames = {family: [] for family in table_specs(track)}
        for (seed, fold), path in paths.items():
            loaded, evidence = load_unit(c, path, track, seed, fold)
            provenance.append(evidence)
            for family, frame in loaded.items():
                frames[family].append(frame)
        require(len({row["torch"] for row in provenance}) == 1, "Torch versions differ between units")
        for family, spec in table_specs(track).items():
            outputs[family] = aggregate(pd.concat(frames[family], ignore_index=True), spec, track, family)
        completeness["scientific_summaries_written"] = True
    scope = {
        "status": completeness["status"], "track": track, "commit": COMMIT,
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(), "collection": str(collection),
        "scope": "Controlled exploratory development comparisons on overlapping inner units; prior development exposure.",
        "aggregation": "Equal mean over five reported fold-unit MAEs within each fold seed; then equal mean across three seed means.",
        "unit_mean_mae": "Arithmetic mean of all 15 unit MAEs; equals the mean of the three seed means because each has five folds.",
        "descriptive_unit_sd": "Sample SD (ddof=1) of 15 reported unit MAEs, preserving the original descriptive reporting rule.",
        "seed_mean_sd": "Sample SD (ddof=1) of 3 fold-seed means; descriptive only, not an inferential CI or independent replication claim.",
        "scale": "Each row distinguishes within-unit cohort-mean versus within-unit pooled MAE. Aggregates are fold-mean metrics, not global pooled-sample MAE or the original outer-test seed-by-cohort estimator.",
        "exclusions": "No p-values, significance/equivalence claims, ranking, config selection, fitting, beta-MSE aggregation, or rotation/secondary-architecture runs.",
        "candidate_scope": "All candidate configurations and individual reps are a separate descriptive family; score values never select a candidate.",
        "replay_limits": "Only endpoints marked passed were replayed. Nonprimary T1 masks, T2 validation and T3 unselected candidates lack the corresponding per-sample exports; the repeated T1 unmasked-reference diagnostic is outside the auditor's checked endpoints.",
        "plan_basis": "frozen_run_manifest_ac_20261207.md section1 (unit means/SD, exploratory scope); protocol_p1.md section4 defines a different outer-test cohort estimator. Added seed hierarchy leaves original unit SD visible.",
        "source_sha256": SOURCE_HASHES, "collector_sha256": COLLECTOR_SHA, "auditor_sha256": AUDITOR_SHA,
        "helper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fixed_config": FIXED_CONFIG[track], "unit_provenance": provenance,
    }
    stage = Path(tempfile.mkdtemp(prefix=".summary-", dir=output.parent))
    try:
        for family, (seed_table, summary_table) in outputs.items():
            seed_table.to_csv(stage / f"{family}_per_seed.csv", index=False, float_format="%.12g")
            summary_table.to_csv(stage / f"{family}_summary.csv", index=False, float_format="%.12g")
        (stage / "completeness.json").write_text(json.dumps(completeness, indent=2) + "\n")
        (stage / "provenance.json").write_text(json.dumps(scope, indent=2, allow_nan=False) + "\n")
        require(not output.exists() and not output.is_symlink(), "Output appeared concurrently")
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return completeness


def main(argv=None):
    """Print operational completeness only; scientific values remain in CSV outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection-dir", type=Path, required=True)
    parser.add_argument("--track", choices=sorted(FIXED_CONFIG), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-incomplete-status", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = build_report(args.collection_dir, args.output_dir, args.track, args.allow_incomplete_status)
    except Exception as exc:
        print(json.dumps({"status": "summary_refused", "error_type": type(exc).__name__}), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
