#!/usr/bin/env python3
"""Independent completed-result audit for fixed-MLP graph ridge corrections; no fits."""
import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
HELPERS = HERE.parent / "ac_codex_argon_20261108"
sys.path.insert(0, str(HELPERS))
from analyze_run import AuditError, audit as audit_metrics, guard_path, number, require, token, write_csv
from audit_e4 import reference_checks

E4_SHA = "4fbf81be6f7afd4e4e28cb8dde183c9e99ce150b6c17e1315522f8fbca62d786"
E2_SHA = "acb5263090eb0cac9fddf38533075c5c8542fe8e67a50f58de0235a5aaf4c8cd"
E4_MANIFEST_SHA = "ddac95f4a4f1d25a7a482ac8d69e5a55b84d49deec0000c205cd0003a5525354"
ENET_ARMS = ("enet__sel_pooled_mse", "enet__sel_pooled_mae", "enet__sel_cohort_mae")
REFERENCES = ENET_ARMS + ("mlp_S__sel_pooled", "mlp_S__sel_cohort")
HEADS = (("mlp_S_ridge_neigh_linear", "out_linear"), ("mlp_S_ridge_neigh_product", "out_product"),
         ("mlp_S_ridge_neigh_resid_product", "out_resid_product"),
         ("mlp_S_ridge_neigh_product_rew0", "out_product_rew0"),
         ("mlp_S_ridge_neigh_product_rew1", "out_product_rew1"),
         ("mlp_S_ridge_neigh_resid_product_rew0", "out_resid_product_rew0"),
         ("mlp_S_ridge_neigh_resid_product_rew1", "out_resid_product_rew1"),
         ("mlp_S_ridge_square", "square"))
ARMS = REFERENCES + tuple(name + "__sel_pooled" for name, _ in HEADS)
LAMBDAS = (None, 1e4, 1e3, 1e2, 1e1, 1.0, 1e-1, 1e-2, 1e-3, 1e-4)
RUN_FILES = ("config.json", "units.csv", "predictions.csv.gz", "summary.csv", "paired.csv",
             "memberships.jsonl", "graphs.jsonl", "contexts.jsonl", "ridge_path.csv")
NOTE = ("Exploratory fitting-residual corrections to a fixed pooled-selected MLP. "
        "Negative differences favor the candidate. Fifteen seed/fold units overlap; "
        "no independent-unit inference, information-isolation claim, or impossibility claim.")


def safe_path(path):
    """Reject closed components and symlinks before opening an explicit artifact."""
    path = Path(path).absolute()
    guard_path(path)
    for part in (path, *path.parents):
        require(not part.is_symlink(), f"Symlink refused: {part}")
    return path


def sha(path):
    """Hash one explicitly named permitted file."""
    return hashlib.sha256(safe_path(path).read_bytes()).hexdigest()


def read_json(path, expected=None):
    """Parse precisely the JSON bytes bound by an optional independent SHA256 pin."""
    raw = safe_path(path).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected is not None:
        require(actual == expected, f"SHA256 mismatch: {path}")
    return json.loads(raw), actual


def integer(value, label):
    """Require a finite integral number instead of silently truncating metadata."""
    parsed = number(value, label)
    require(parsed.is_integer(), f"Nonintegral {label}")
    return int(parsed)


def utc(value):
    """Parse a timezone-bearing provenance timestamp."""
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(parsed.tzinfo is not None, "Provenance timestamp lacks a timezone")
    return parsed


def csv_rows(path):
    """Read complete CSV records after completion evidence has already passed."""
    path = safe_path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "Invalid CSV header")
        rows = list(reader)
    require(rows and all(None not in row and all(v is not None for v in row.values()) for row in rows),
            f"Empty or malformed CSV: {path.name}")
    return rows


def jsonl_rows(path):
    """Read nonempty JSON-lines metadata without evaluating any saved code."""
    rows = [json.loads(line) for line in safe_path(path).read_text().splitlines() if line.strip()]
    require(rows and all(isinstance(row, dict) for row in rows), f"Invalid JSONL: {path.name}")
    return rows


def provenance(opts):
    """Require successful bound launcher/config/source evidence before score-file access."""
    run = safe_path(opts.run)
    config, config_sha = read_json(run / "config.json")
    require(config.get("status") == "complete", "Run config is incomplete; predictions were not read")
    status, status_sha = read_json(opts.launcher_status, opts.launcher_status_sha256)
    require(status.get("state") == "completed" and status.get("returncode") == 0
            and status.get("timed_out") is False, "Launcher did not complete successfully")
    manifest, manifest_sha = read_json(opts.source_manifest, opts.source_manifest_sha256)
    require(config.get("script_sha256") == opts.expected_script_sha256, "Runner differs from reviewed pin")
    sources = config.get("source_sha256")
    require(isinstance(sources, dict) and sources, "Missing imported-source fingerprints")
    require(sources.get("graph_interaction_context_ac.py") == opts.expected_script_sha256
            and sources.get("outside_pc_context_ac.py") == E4_SHA
            and sources.get("selection_metric_ac.py") == E2_SHA, "Frozen source lineage mismatch")
    source_root = safe_path(opts.source_root)
    for name, expected in sources.items():
        require(Path(name).name == name and name.endswith(".py")
                and re.fullmatch(r"[0-9a-f]{64}", expected), "Invalid dependency map")
        require(manifest.get("files", {}).get("src/" + name) == expected
                and sha(source_root / name) == expected, f"Dependency drift: {name}")
    require(re.fullmatch(r"[0-9a-f]{64}", str(manifest.get("launcher_sha256", ""))),
            "Manifest lacks the launcher source hash")
    require(sha(opts.launcher_source) == manifest["launcher_sha256"], "Launcher source differs from manifest")
    launched = [item for item in status.get("command", []) if item != "-u"]
    recorded = [item for item in shlex.split(config.get("command", "")) if item != "-u"]
    require(launched == recorded and len(launched) >= 2
            and Path(launched[1]).name == "graph_interaction_context_ac.py", "Launcher/config command mismatch")
    require("--out-tag" in launched and launched[launched.index("--out-tag") + 1] == config.get("out_tag"),
            "Launcher output tag mismatch")
    require(utc(status["started_at"]) <= utc(config["created_at"]) <= utc(config["completed_at"])
            <= utc(status["finished_at"]) <= utc(status["deadline"]), "Invalid completion chronology")
    require(number(status["elapsed_seconds"], "launcher elapsed") >= 0, "Negative elapsed time")
    seeds, folds = ([0], [0]) if opts.scope == "smoke" else ([0, 1, 2], list(range(5)))
    require(config.get("seeds") == seeds and config.get("folds") == folds, "Wrong fixed execution scope")
    require(config.get("arms") == list(ARMS) and config.get("output_arms") == list(ARMS), "Wrong arm declaration")
    require(config.get("completed_arm_units") == len(seeds) * len(folds) * 13, "Incomplete arm-unit count")
    require(config.get("k") == 2000, "Wrong screened panel size")
    for field, expected in (("blas_threads", 4), ("column_scale_floor", 1e-6), ("ridge_grid", list(LAMBDAS)),
                            ("rewire_seed_bases", [70000, 80000]), ("swaps_per_edge", 10),
                            ("minimum_accepted_swaps", 1), ("require_mutually_distinct_graphs", True),
                            ("neural_trajectories_per_unit", 1), ("primary_selector", "sel_pooled"),
                            ("primary_arm", "mlp_S_ridge_neigh_resid_product__sel_pooled"),
                            ("secondary_arm", "mlp_S_ridge_neigh_product__sel_pooled")):
        require(config.get(field) == expected, f"Changed frozen recipe: {field}")
    dependencies = {name: value for name, value in sources.items() if name != "graph_interaction_context_ac.py"}
    require(config.get("dependencies_sha256") == mapping_hash(dependencies), "Dependency digest mismatch")
    require(run.name == "graph_interaction_context" + config["out_tag"], "Run folder and output tag differ")
    require(isinstance(config.get("environment"), dict) and config["environment"], "Missing execution environment")
    return config, {(str(s), str(f)) for s in seeds for f in folds}, {
        "config_sha256": config_sha, "launcher_status_sha256": status_sha,
        "source_manifest_sha256": manifest_sha, "source_sha256": sources,
        "launcher_sha256": manifest["launcher_sha256"], "completed_before_prediction_read": True}


def reference_evidence(opts):
    """Bind the completed E4 reference to its reviewed audit and artifact manifest."""
    manifest, _ = read_json(opts.e4_manifest, E4_MANIFEST_SHA)
    previous_audit, _ = read_json(opts.e4_audit, manifest["audit_sha256"])
    require(previous_audit.get("valid") is True, "Historical E4 audit did not pass")
    require(manifest.get("source_sha256") == E4_SHA and manifest.get("selection_metric_sha256") == E2_SHA,
            "Historical E4 source lineage mismatch")
    require(set(manifest["input_sha256"]) == {"config.json", "units.csv", "predictions.csv.gz", "summary.csv"},
            "Unexpected E4 reference artifact set")
    for name, expected in manifest["input_sha256"].items():
        require(sha(Path(opts.e4_run) / name) == expected, "Historical E4 artifact drift: " + name)
    return manifest


def boolean(value, label):
    """Read explicit JSON/CSV booleans without accepting arbitrary truthy strings."""
    normalized = str(value).lower()
    require(normalized in ("true", "false"), f"Invalid boolean {label}")
    return normalized == "true"


def rows_by_unit(rows, suffix=()):
    """Index unique unit records with any explicitly supplied additional identity fields."""
    indexed = {}
    for row in rows:
        key = (token(row["seed"]), token(row["fold"]), *(row[name] for name in suffix))
        require(key not in indexed, f"Duplicate metadata key: {key}")
        indexed[key] = row
    return indexed


def array_hash(value):
    """Independently reproduce the documented shape/dtype/content array fingerprint."""
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256(json.dumps([list(array.shape), array.dtype.str], separators=(",", ":")).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def mapping_hash(value):
    """Fingerprint a canonical mapping of transform-array identities."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def ordered_hash(values):
    """Fingerprint the ordered screened CpG names using the declared JSON encoding."""
    return hashlib.sha256(json.dumps(list(map(str, values)), separators=(",", ":")).encode()).hexdigest()


def graph_checks(arrays, records, support, seed, fold):
    """Recompute simple bipartite topology, exact degrees, duplicate counts and overlaps."""
    graph_rows = {row["graph_kind"]: row for row in records}
    require(len(records) == 3 and set(graph_rows) == {"real", "rew0", "rew1"}, "Incomplete graph records")
    sets, source_degrees, target_degrees = {}, {}, {}
    output = []
    for kind in ("real", "rew0", "rew1"):
        row = graph_rows[kind]
        edges = arrays["edges_" + kind]
        require(edges.dtype == np.int64 and edges.ndim == 2 and edges.shape[1] == 2
                and len(edges) >= 2 and edges.min() >= 0 and edges.max() < 2000, "Invalid edge array")
        pairs_set = set(map(tuple, edges.tolist()))
        require(len(pairs_set) == len(edges), "Duplicate graph edge")
        require(not np.isin(edges[:, 0], support).any() and np.isin(edges[:, 1], support).all(),
                "Graph is not exclusively outside-S to S")
        src = np.bincount(edges[:, 0], minlength=2000)
        dst = np.bincount(edges[:, 1], minlength=2000)
        for name, calculated in (("source_degree", src), ("target_degree", dst)):
            saved = arrays[name + "_" + kind]
            require(saved.dtype == np.int64 and np.array_equal(saved, calculated), "Incorrect saved degree vector")
            require(row[name + "_sha256"] == array_hash(saved), "Incorrect degree hash")
        require(row["edges_sha256"] == array_hash(edges), "Incorrect edge hash")
        require(integer(row["edge_count"], "edge count") == integer(row["distinct_pairs"], "distinct pairs") == len(edges)
                and number(row["duplicate_fraction"], "duplicates") == 0, "Incorrect edge-count diagnostics")
        require(integer(row["isolated_anchors"], "isolates") == int((dst[support] == 0).sum()), "Incorrect isolate count")
        require(boolean(row["source_usage_preserved"], "source preservation")
                and boolean(row["target_degree_preserved"], "target preservation"), "Failed recorded graph invariant")
        sets[kind], source_degrees[kind], target_degrees[kind] = pairs_set, src, dst
    for kind in ("real", "rew0", "rew1"):
        row = graph_rows[kind]
        require(len(sets[kind]) == len(sets["real"])
                and np.array_equal(source_degrees[kind], source_degrees["real"])
                and np.array_equal(target_degrees[kind], target_degrees["real"]), "Degree-preserving control failed")
        overlap = len(sets[kind] & sets["real"]) / len(sets["real"])
        require(abs(number(row["real_edge_overlap_frac"], "real overlap") - overlap) < 1e-12, "Incorrect real-edge overlap")
        tried, accepted = integer(row["swaps_tried"], "swaps tried"), integer(row["swaps_accepted"], "swaps accepted")
        if kind == "real":
            require(tried == accepted == 0 and integer(row["rewire_seed"], "seed") == -1, "Real graph has rewiring metadata")
        else:
            expected_seed = (70000 if kind == "rew0" else 80000) + 1000 * int(seed) + int(fold)
            require(integer(row["rewire_seed"], "rewire seed") == expected_seed
                    and tried == 10 * len(sets["real"]) and 1 <= accepted <= tried
                    and sets[kind] != sets["real"], "Ineffective or wrongly seeded rewired control")
        require(sets["rew0"] != sets["rew1"], "The rewired controls are identical")
        between = len(sets["rew0"] & sets["rew1"]) / len(sets["real"])
        require(abs(number(row["rew0_rew1_overlap_frac"], "between-control overlap") - between) < 1e-12,
                "Incorrect rewired-control overlap")
        output.append({"seed": seed, "fold": fold, "graph_kind": kind, "edge_count": len(sets[kind]),
                       "real_edge_overlap_frac": overlap, "rew0_rew1_overlap_frac": between,
                       "swaps_tried": tried, "swaps_accepted": accepted,
                       "isolated_anchors": int((target_degrees[kind][support] == 0).sum())})
    return output


def ridge_checks(arrays, context, path, row, baseline, score_predictions, baseline_predictions, n_support):
    """Check fixed-grid selection, saved coefficients, objective terms and exact off behavior."""
    kind = context["context_kind"]
    path = sorted(path, key=lambda item: integer(item["candidate_index"], "candidate index"))
    require([integer(item["candidate_index"], "index") for item in path] == list(range(10)), "Incomplete ridge grid")
    coefficients = arrays[kind + "__coefficient_path"]
    selected_coefficients = arrays[kind + "__selected_coefficients"]
    require(coefficients.dtype == np.float64 and coefficients.shape == (10, n_support)
            and np.isfinite(coefficients).all() and selected_coefficients.dtype == np.float64
            and selected_coefficients.shape == (n_support,) and np.isfinite(selected_coefficients).all(),
            "Invalid full-rank coefficient path")
    require(np.count_nonzero(coefficients[0]) == 0, "Off candidate has nonzero coefficients")
    losses = [number(item["val_mae_pooled"], "validation MAE") for item in path]
    chosen = int(np.argmin(losses))
    require([boolean(item["selected"], "selected") for item in path] == [i == chosen for i in range(10)],
            "Ridge selection is not the fixed off-first validation argmin")
    require(integer(context["selected_candidate_index"], "context choice") == chosen
            and integer(row["ridge_candidate_index"], "unit choice") == chosen
            and np.array_equal(selected_coefficients, coefficients[chosen]), "Selected coefficient mismatch")
    require(context["coefficient_path_sha256"] == array_hash(coefficients)
            and context["selected_coefficients_sha256"] == array_hash(selected_coefficients), "Coefficient hash mismatch")
    for index, (item, penalty) in enumerate(zip(path, LAMBDAS)):
        if penalty is None:
            require(item["candidate"] == "off" and item["ridge_lambda"] in (None, "")
                    and item["stationarity_max_abs"] in (None, "") and item["stationarity_relative_l2"] in (None, ""),
                    "Off candidate mislabeled as an optimized ridge solution")
        else:
            require(item["candidate"] == f"ridge_{penalty:g}" and number(item["ridge_lambda"], "ridge lambda") == penalty
                    and 0 <= number(item["stationarity_relative_l2"], "stationarity") <= 1e-7
                    and number(item["stationarity_max_abs"], "gradient maximum") >= 0, "Wrong lambda or failed stationarity certificate")
        beta_norm = float(np.linalg.norm(coefficients[index]))
        require(abs(number(item["coefficient_l2"], "coefficient norm") - beta_norm) <= 1e-10 * max(1, beta_norm),
                "Coefficient norm does not match saved solution")
        expected_penalty = 0.0 if penalty is None else penalty * float(np.square(coefficients[index]).sum()) / 2
        data_loss = number(item["fit_data_loss"], "data loss")
        require(data_loss >= 0 and abs(number(item["fit_penalty"], "penalty") - expected_penalty) <= 1e-10 * max(1, expected_penalty)
                and abs(number(item["fit_objective"], "objective") - data_loss - expected_penalty) <= 1e-10 * max(1, data_loss + expected_penalty),
                "Ridge objective decomposition differs from half-MSE plus lambda/2 times L2 squared")
        for field in ("fit_correction_rms", "val_correction_rms", "val_mae_pooled"):
            require(number(item[field], field) >= 0, "Negative ridge diagnostic")
        for field in ("gram_min_eigenvalue", "gram_max_eigenvalue", "residual_fit_mean"):
            number(item[field], field)
    require(losses[0] == number(baseline["val_mae_pooled"], "baseline validation MAE"), "Off validation does not reproduce baseline")
    require(boolean(row["correction_enabled"], "enabled") == (chosen != 0), "Correction engagement flag disagrees with choice")
    selected = path[chosen]
    require(number(row["val_mae"], "selected validation MAE") == losses[chosen], "Validation alias differs from selected path")
    for field in ("val_mae_cohort", "score_correction_rms", "val_prediction_change_mae_years"):
        require(number(row[field], field) >= 0, "Negative or nonfinite selected-head diagnostic")
    for field in ("val_mae_pooled", "fit_data_loss", "fit_penalty", "fit_objective", "coefficient_l2", "fit_correction_rms", "val_correction_rms"):
        require(number(row[field], field) == number(selected[field], field), "Selected path/unit diagnostic mismatch")
    for field in ("stationarity_max_abs", "stationarity_relative_l2"):
        require(row[field] in (None, "") if chosen == 0 else number(row[field], field) == number(selected[field], field),
                "Selected stationarity certificate mismatch")
    require(row["ridge_lambda"] in (None, "") if chosen == 0 else number(row["ridge_lambda"], "selected lambda") == LAMBDAS[chosen],
            "Selected lambda mismatch")
    changes = [abs(score_predictions[s] - baseline_predictions[s]) for s in baseline_predictions]
    require(abs(number(row["score_prediction_change_mae_years"], "prediction change") - statistics.fmean(changes)) <= 1e-8
            and abs(number(row["score_prediction_change_max_abs_years"], "maximum change") - max(changes)) <= 1e-8,
            "Recorded scoring engagement differs from predictions")
    if chosen == 0:
        require(score_predictions == baseline_predictions
                and all(number(row[field], field) == 0 for field in ("fit_correction_rms", "val_correction_rms", "score_correction_rms", "val_prediction_change_mae_years")),
                "Off candidate does not reproduce the unchanged baseline exactly")
    return {"selected_candidate_index": chosen, "enabled": chosen != 0,
            "recorded_stationarity_max": max(number(item["stationarity_relative_l2"], "stationarity") for item in path[1:])}


def transform_checks(arrays, context, n_support):
    """Validate saved fitting scales and empirical own-square projection parameters."""
    kind = context["context_kind"]
    names = ["column_center", "column_raw_sd", "column_scale"]
    projected = "resid_product" in kind
    if projected:
        names += ["product_center", "square_center", "projection_slope", "projection_intercept"]
    values = {name: arrays[kind + "__" + name] for name in names}
    require(all(value.dtype == np.float64 and value.shape == (n_support,) and np.isfinite(value).all()
                for value in values.values()), "Invalid correction transform arrays")
    raw_sd = values["column_raw_sd"]
    require((raw_sd >= 0).all() and np.array_equal(values["column_scale"], np.maximum(raw_sd, 1e-6)), "Wrong feature scale floor")
    for name, expected in (("column_constant", raw_sd == 0), ("column_floored", raw_sd < 1e-6)):
        flags = arrays[kind + "__" + name]
        require(flags.dtype == np.uint8 and flags.shape == (n_support,) and np.array_equal(flags, expected),
                "Incorrect saved constant/floor flags")
        values[name] = flags
    require(integer(context["source_dim"], "source dimension") == n_support
            and integer(context["constant_columns"], "constant columns") == int((raw_sd == 0).sum())
            and integer(context["floored_columns"], "floored columns") == int((raw_sd < 1e-6).sum()), "Incorrect transform counts")
    require(context["transform_sha256"] == mapping_hash({name: array_hash(value) for name, value in values.items()})
            and re.fullmatch(r"[0-9a-f]{64}", context["fit_features_sha256"]), "Transform hash mismatch")
    require(number(context["fit_score_max_abs_mean"], "fitting mean") >= 0, "Invalid fitting mean diagnostic")
    require(context["projection"] == ("own_intercept_and_square" if projected else "none"), "Wrong projection label")
    if "product" in kind:
        corr = arrays[kind + "__raw_product_square_corr"]
        valid = arrays[kind + "__raw_product_square_corr_valid"]
        require(corr.dtype == np.float64 and corr.shape == (n_support,) and np.isfinite(corr).all()
                and (np.abs(corr) <= 1 + 1e-10).all() and valid.dtype == np.uint8
                and valid.shape == (n_support,) and np.isin(valid, [0, 1]).all(), "Invalid product/square diagnostics")
        require(integer(context["raw_product_square_valid_columns"], "valid product columns") == int(valid.sum()),
                "Incorrect product/square eligible-column count")
        if valid.any():
            expected = float(np.abs(corr[valid.astype(bool)]).mean())
            require(abs(number(context["raw_product_square_mean_abs_corr"], "mean product/square correlation") - expected) < 1e-12,
                    "Incorrect product/square mean correlation")
        else:
            require(context["raw_product_square_mean_abs_corr"] is None, "Undefined correlation must be null")
    if projected:
        require(np.array_equal(values["projection_intercept"], values["product_center"] - values["projection_slope"] * values["square_center"]),
                "Projection intercept does not match centered fitting formula")
        require(0 <= number(context["projection_max_abs_square_corr"], "own-square orthogonality") <= 1e-8
                and number(context["projection_max_abs_residual_mean"], "residual mean") >= 0, "Invalid projection diagnostic")
        for name in ("projection_constant_square_columns", "projection_valid_correlation_columns"):
            require(0 <= integer(context[name], name) <= n_support, "Invalid projection eligible-column count")


def membership_checks(arrays, member, rows, predictions):
    """Check ordered identities, disjoint roles and exact saved scoring membership."""
    names = arrays["screen_cpgs"]
    require(names.dtype.kind == "U" and names.shape == (2000,) and len(set(names)) == 2000
            and member["screen_cpgs"] == names.tolist() and member["screen_sha256"] == ordered_hash(names), "Invalid screen identity")
    require(integer(member["n_screen"], "screen size") == 2000
            and all(row["screen_sha256"] == member["screen_sha256"] for row in rows), "Screen metadata mismatch")
    for key in ("screen_global_columns", "support_positions", "outside_positions"):
        value = arrays[key]
        require(value.dtype == np.int64 and value.ndim == 1 and (value >= 0).all()
                and len(set(value)) == len(value) and member[key] == value.tolist(), "Invalid screened/support positions")
    support, outside = arrays["support_positions"], arrays["outside_positions"]
    require(len(arrays["screen_global_columns"]) == 2000 and len(support) > 0
            and set(support).isdisjoint(outside) and set(support) | set(outside) == set(range(2000)), "Invalid S/O partition")
    for label, positions in (("S", support), ("O", outside)):
        expected = hashlib.sha256("\n".join(names[positions]).encode()).hexdigest()[:16]
        require(member["cpg_sha256_" + label] == expected and all(row["cpg_sha256_" + label] == expected
                and integer(row["n_" + label], "subset count") == len(positions) for row in rows), "Support identity mismatch")
    roles = {}
    for role, count, cohort_count in (("fit", "n_fit", None), ("validation", "n_val", "n_val_cohorts"), ("scoring", "n_score", "n_score_cohorts")):
        indices = arrays[role + "_rows"]
        ids, cohorts = member[role + "_sample_ids"], member[role + "_cohorts"]
        require(indices.dtype == np.int64 and indices.ndim == 1 and (indices >= 0).all()
                and len(indices) == len(set(indices)) == len(ids) == len(set(ids)) == len(cohorts), "Invalid row membership")
        require(member[role + "_rows"] == indices.tolist() and member[role + "_rows_sha256"] == array_hash(indices)
                and all(integer(row[count], count) == len(indices) for row in rows), "Row identity/count mismatch")
        if cohort_count:
            require(all(integer(row[cohort_count], cohort_count) == len(set(cohorts)) for row in rows), "Cohort count mismatch")
        roles[role] = (set(indices), set(ids), set(cohorts))
    for a, b in (("fit", "validation"), ("fit", "scoring"), ("validation", "scoring")):
        require(all(left.isdisjoint(right) for left, right in zip(roles[a], roles[b])), "Overlapping fit/validation/scoring roles")
    expected_score = dict(zip(member["scoring_sample_ids"], member["scoring_cohorts"]))
    require({row["SampleID"] for row in predictions} == set(expected_score)
            and all(expected_score[row["SampleID"]] == row["cohort"] for row in predictions), "Scoring membership differs from predictions")
    require(number(member["target_sd"], "target SD") > 0, "Invalid target normalization")
    number(member["target_mean"], "target mean")
    return support


def artifact_checks(run, members, graphs, contexts, paths, units, predictions, expected_units):
    """Reconstruct graph invariants and verify eight saved correction paths per unit."""
    mi, gi, ci = rows_by_unit(members), rows_by_unit(graphs, ("graph_kind",)), rows_by_unit(contexts, ("context_kind",))
    ui = rows_by_unit(units, ("arm",))
    require(set(mi) == expected_units and set(gi) == {(s, f, k) for s, f in expected_units for k in ("real", "rew0", "rew1")}
            and set(ci) == {(s, f, k) for s, f in expected_units for _, k in HEADS}, "Incomplete graph/context/membership metadata")
    require(len(paths) == len(expected_units) * 80, "Incomplete ridge-path table")
    graph_report, corrections, bindings = [], [], {}
    for seed, fold in sorted(expected_units):
        member = mi[seed, fold]
        gs = [gi[seed, fold, kind] for kind in ("real", "rew0", "rew1")]
        cs = [ci[seed, fold, kind] for _, kind in HEADS]
        rows = [ui[seed, fold, arm] for arm in ARMS]
        pred = [row for row in predictions if (token(row["seed"]), token(row["fold"])) == (seed, fold)]
        unit_paths = [row for row in paths if (token(row["seed"]), token(row["fold"])) == (seed, fold)]
        relative = f"artifacts/unit_s{seed}_f{fold}.npz"
        path = safe_path(Path(run) / relative)
        actual, size = sha(path), path.stat().st_size
        for record in [member, *gs, *cs, *rows]:
            require(record["artifact_path"] == relative and record["artifact_sha256"] == actual
                    and integer(record["artifact_bytes"], "artifact bytes") == size, "Artifact binding mismatch")
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        require(all(array.dtype.kind in "iufUS" and (array.dtype.kind not in "iuf" or np.isfinite(array).all())
                    for array in arrays.values()), "Unsafe or nonfinite saved array")
        support = membership_checks(arrays, member, rows, pred)
        graph_report.extend(graph_checks(arrays, gs, support, seed, fold))
        baseline = ui[seed, fold, "mlp_S__sel_pooled"]
        pred_index = {arm: {r["SampleID"]: number(r["pred"], "pred") for r in pred if r["arm"] == arm} for arm in ARMS}
        off_losses = []
        for name, kind in HEADS:
            arm = name + "__sel_pooled"
            row, context = ui[seed, fold, arm], ci[seed, fold, kind]
            block_path = [r for r in unit_paths if r["arm"] == arm]
            require(all(r["context_kind"] == kind for r in block_path), "Path/context label mismatch")
            transform_checks(arrays, context, len(support))
            check = ridge_checks(arrays, context, block_path, row, baseline, pred_index[arm], pred_index[baseline["arm"]], len(support))
            off_losses.append(number(next(r for r in block_path if integer(r["candidate_index"], "index") == 0)["fit_data_loss"], "off loss"))
            graph_kind = "none" if kind == "square" else "rew0" if kind.endswith("rew0") else "rew1" if kind.endswith("rew1") else "real"
            require(row["context_kind"] == kind and row["selector"] == "sel_pooled"
                    and row["backbone_arm"] == "mlp_S__sel_pooled" and row["backbone_sha256"] == member["backbone_sha256"]
                    and re.fullmatch(r"[0-9a-f]{64}", row["backbone_sha256"]), "Wrong fixed backbone/context identity")
            require(integer(row["trainable_backbone_params"], "trainable backbone") == 0
                    and integer(row["q"], "rank") == 0 and row["basis_sha256"] == "none"
                    and integer(row["n_correction_features"], "correction dimension") == len(support)
                    and integer(row["n_params"], "parameters") == integer(baseline["n_params"], "backbone parameters") + len(support),
                    "Incorrect full-rank correction capacity")
            require(row["trajectory"] == "fixed_mlp_S_plus_ridge"
                    and integer(row["n_inputs"], "head inputs") == len(support)
                    and integer(row["backbone_n_params"], "backbone capacity") == integer(baseline["n_params"], "MLP capacity")
                    and integer(row["mseed"], "model seed") == integer(baseline["mseed"], "MLP seed"), "Incorrect fixed-backbone metadata")
            require(integer(row["base_best_epoch"], "base epoch") == integer(baseline["best_epoch"], "base epoch")
                    and integer(row["base_epochs_run"], "base epochs") == integer(baseline["epochs_run"], "base epochs"),
                    "Correction uses a different baseline checkpoint")
            require(row["graph_kind"] == graph_kind and row["edges_sha256"] == ("none" if graph_kind == "none" else gi[seed, fold, graph_kind]["edges_sha256"]),
                    "Incorrect correction graph binding")
            for key in ("transform_sha256", "selected_coefficients_sha256", "coefficient_path_sha256", "fit_features_sha256"):
                require(row[key] == context[key], "Unit/context identity mismatch")
            corrections.append({"seed": seed, "fold": fold, "arm": arm, **check,
                                "prediction_change_mae_years": number(row["score_prediction_change_mae_years"], "engagement")})
        require(len(set(off_losses)) == 1, "Correction blocks do not share the same baseline fitting residual loss")
        bindings[relative] = actual
    return {"valid": True, "artifacts": bindings, "graph_diagnostics": graph_report, "corrections": corrections,
            "limits": "Saved graph invariants, coefficients, penalty terms and validation argmin are recomputed. Data-loss and gradient certificates are recorded diagnostics checked against the reviewed solver; no raw fitting matrices or Gram matrices are loaded to reconstruct them."}


def paired_checks(recomputed, reported):
    """Recompute fixed contrasts, equal-unit summaries and three descriptive seed effects."""
    values = {(row["arm"], token(row["seed"]), token(row["fold"])): row for row in recomputed}
    unit_keys = sorted({key[1:] for key in values})
    saved = {(r["arm"], r["reference"], r["scale"]): r for r in reported}
    require(len(saved) == len(reported) == 48, "Wrong reported paired-comparison coverage")
    summaries, differences = [], []
    for candidate in ("mlp_S_ridge_neigh_resid_product__sel_pooled", "mlp_S_ridge_neigh_product__sel_pooled"):
        for reference in ARMS:
            if reference == candidate:
                continue
            for metric in ("score_mae_cohort", "score_mae"):
                row = saved[candidate, reference, metric]
                deltas = [values[candidate, *unit][metric] - values[reference, *unit][metric] for unit in unit_keys]
                require(integer(row["n_units"], "paired units") == len(unit_keys), "Wrong paired unit count")
                for name, value in (("mean_diff", statistics.fmean(deltas)), ("median_diff", statistics.median(deltas))):
                    require(abs(number(row[name], name) - value) <= 1e-7, "Paired summary arithmetic mismatch")
                if len(deltas) > 1:
                    require(abs(number(row["sd_diff"], "descriptive SD") - statistics.stdev(deltas)) <= 1e-7, "Paired descriptive SD mismatch")
                require(integer(row["units_arm_better"], "wins") == sum(d < 0 for d in deltas)
                        and integer(row["units_exact_tie"], "ties") == sum(d == 0 for d in deltas), "Paired sign count mismatch")
                seed_means = [statistics.fmean(d for unit, d in zip(unit_keys, deltas) if unit[0] == seed)
                              for seed in sorted({unit[0] for unit in unit_keys})]
                if len(seed_means) > 1:
                    require(abs(number(row["sd_across_seed_means"], "seed mean SD") - statistics.stdev(seed_means)) <= 1e-7,
                            "Incorrect descriptive SD across seed means")
                for unit, value in zip(unit_keys, deltas):
                    differences.append({"candidate": candidate, "reference": reference, "metric": metric,
                                        "seed": unit[0], "fold": unit[1], "difference": value})
                for seed in (None, *sorted({unit[0] for unit in unit_keys})):
                    subset = [d for unit, d in zip(unit_keys, deltas) if seed is None or unit[0] == seed]
                    mean = statistics.fmean(subset)
                    if seed is not None:
                        require(abs(number(row[f"seed_{seed}_mean_diff"], "seed effect") - mean) <= 1e-7, "Seed effect mismatch")
                    summaries.append({"candidate": candidate, "reference": reference, "metric": metric,
                                      "scope": "all" if seed is None else "fold_seed", "seed": "all" if seed is None else seed,
                                      "n_units": len(subset), "mean_difference": mean, "median_difference": statistics.median(subset),
                                      "sd_across_seed_means": statistics.stdev(seed_means) if len(seed_means) > 1 else None,
                                      "units_lower": sum(d < 0 for d in subset), "units_higher": sum(d > 0 for d in subset)})
    return summaries, differences


def extended_parity(tables, reference):
    """Check five original references plus available E4 support/capacity identity fields."""
    result = reference_checks(tables, reference)
    require(result["valid"], "Five E4 references failed exact prediction/selector parity")
    current, old = rows_by_unit(tables[1], ("arm",)), rows_by_unit(reference[1], ("arm",))
    checked = 0
    for key, row in current.items():
        if key[-1] not in REFERENCES:
            continue
        for field in ("n_O", "n_inputs", "n_params", "q", "source_dim"):
            require(number(row[field], field) == number(old[key][field], field), "E4 reference capacity mismatch")
            checked += 1
        for field in ("cpg_sha256_S", "cpg_sha256_O", "context_kind", "basis_sha256", "transform_sha256"):
            require(row[field] == old[key][field], "E4 reference support/identity mismatch")
            checked += 1
    result["extra_support_capacity_fields_checked"] = checked
    result["note"] = "Five historical E4 references match exact numeric predictions and available selector/support/capacity metadata; runtime is excluded. Unsaved historical initial weights cannot be compared."
    for row in result["metadata"]:
        row["candidate_value"], row["historical_e4_value"] = row.pop("e4_value"), row.pop("e2_value")
    return result


def cohort_contributions(predictions):
    """Decompose paired cohort-MAE gaps with the same equal-unit weighting as the target."""
    errors, cohorts_by_unit = {}, {}
    for row in predictions:
        unit = (token(row["seed"]), token(row["fold"]))
        cohort = row["cohort"]
        cohorts_by_unit.setdefault(unit, set()).add(cohort)
        errors.setdefault((*unit, row["arm"], cohort), []).append(abs(number(row["pred"], "prediction") - number(row["age"], "age")))
    means = {key: statistics.fmean(values) for key, values in errors.items()}
    total_units = len(cohorts_by_unit)
    seed_units = {seed: sum(unit[0] == seed for unit in cohorts_by_unit) for seed, _ in cohorts_by_unit}
    rows = []
    for candidate in ("mlp_S_ridge_neigh_resid_product__sel_pooled", "mlp_S_ridge_neigh_product__sel_pooled"):
        for reference in ARMS:
            if candidate == reference:
                continue
            for unit, cohorts in sorted(cohorts_by_unit.items()):
                for cohort in sorted(cohorts):
                    difference = means[*unit, candidate, cohort] - means[*unit, reference, cohort]
                    unit_contribution = difference / len(cohorts)
                    rows.append({"candidate": candidate, "reference": reference, "seed": unit[0], "fold": unit[1],
                                 "cohort": cohort, "n_samples": len(errors[*unit, candidate, cohort]),
                                 "n_unit_cohorts": len(cohorts), "paired_cohort_mae_difference": difference,
                                 "unit_cohort_mae_contribution": unit_contribution,
                                 "overall_mean_unit_contribution": unit_contribution / total_units,
                                 "seed_mean_unit_contribution": unit_contribution / seed_units[unit[0]]})
    return rows


def execute(opts):
    """Audit a completed run before emitting descriptive, noninferential comparisons."""
    output = safe_path(opts.output_dir)
    require(not output.exists(), "Audit output already exists")
    run = safe_path(opts.run)
    require(output != run and run not in output.parents, "Audit output must be outside the run")
    config, expected_units, evidence = provenance(opts)
    historical = reference_evidence(opts)
    inputs = {name: sha(run / name) for name in RUN_FILES}
    require(inputs["config.json"] == evidence["config_sha256"], "Config changed after completion check")
    tables = tuple(csv_rows(run / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    report, recomputed, _ = audit_metrics(config, tables)
    require(report["valid"], "Prediction/metric audit failed")
    require(set(rows_by_unit(tables[1], ("arm",))) == {(s, f, arm) for s, f in expected_units for arm in ARMS},
            "Wrong completed arm-unit coverage")
    require(integer(config["prediction_rows"], "prediction rows") == len(tables[0]), "Prediction count differs from completion marker")
    members, graphs, contexts = (jsonl_rows(run / name) for name in ("memberships.jsonl", "graphs.jsonl", "contexts.jsonl"))
    paths = csv_rows(run / "ridge_path.csv")
    require(integer(config["ridge_path_rows"], "path rows") == len(paths) == len(expected_units) * 80,
            "Wrong completed path coverage")
    saved = artifact_checks(run, members, graphs, contexts, paths, tables[1], tables[0], expected_units)
    reference = tuple(csv_rows(Path(opts.e4_run) / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    parity = extended_parity(tables, reference)
    effects, differences = paired_checks(recomputed, csv_rows(run / "paired.csv"))
    contributions = cohort_contributions(tables[0])
    for effect in effects:
        if effect["scope"] == "all" and effect["metric"] == "score_mae_cohort":
            total = math.fsum(row["overall_mean_unit_contribution"] for row in contributions
                              if row["candidate"] == effect["candidate"] and row["reference"] == effect["reference"])
            require(abs(total - effect["mean_difference"]) <= 1e-8, "Cohort decomposition changed target weighting")
    for name, expected in {**inputs, **saved["artifacts"]}.items():
        require(sha(run / name) == expected, "Run artifact changed during audit")
    for name, expected in historical["input_sha256"].items():
        require(sha(Path(opts.e4_run) / name) == expected, "E4 reference changed during audit")
    for name, expected in evidence["source_sha256"].items():
        require(sha(Path(opts.source_root) / name) == expected, "Source changed during audit")
    require(sha(opts.launcher_status) == evidence["launcher_status_sha256"]
            and sha(opts.source_manifest) == evidence["source_manifest_sha256"], "Provenance evidence changed during audit")
    output.mkdir(parents=True)
    final = {"valid": True, "scope": opts.scope, "run": str(run), "note": NOTE,
             "arm_units": len(tables[1]), "prediction_rows": len(tables[0]), "ridge_path_rows": len(paths),
             "input_sha256": {**inputs, **saved["artifacts"]}, "provenance": evidence,
             "auditor_sha256": sha(__file__), "historical_e4_manifest_sha256": E4_MANIFEST_SHA,
             "metrics": report, "references": parity, "artifact_limits": saved["limits"]}
    (output / "audit.json").write_text(json.dumps(final, indent=2, allow_nan=False) + "\n")
    for name, rows in (("recomputed_units.csv", recomputed), ("paired_effects.csv", effects),
                       ("paired_unit_differences.csv", differences), ("graph_diagnostics.csv", saved["graph_diagnostics"]),
                       ("correction_engagement.csv", saved["corrections"]), ("cohort_contributions.csv", contributions)):
        write_csv(output / name, rows)
    print(json.dumps({"valid": True, "arm_units": len(tables[1]), "prediction_rows": len(tables[0]),
                      "ridge_path_rows": len(paths), "output_dir": str(output)}))
    return final


def main(argv=None):
    """Parse explicit provenance pins and audit only completed permitted artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--scope", choices=("smoke", "full"), default="full")
    for name in ("launcher-status", "source-manifest", "source-root", "launcher-source", "e4-run", "e4-manifest", "e4-audit", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("launcher-status-sha256", "source-manifest-sha256", "expected-script-sha256"):
        parser.add_argument("--" + name, required=True)
    try:
        execute(parser.parse_args(argv))
    except (AuditError, OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        print(json.dumps({"valid": False, "error": str(error)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
