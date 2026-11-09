#!/usr/bin/env python3
"""Independently audit completed E10 artifacts; no model imports or data fitting."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
E8_AUDITOR = HERE.parent / "ac_graph_interaction_20261108/audit.py"
E8_AUDITOR_SHA = "ce590c21bbe199f0a14f743dba8d301d8ed6d04ad0b1c4b71265b2c25da253b8"
E8_RUNNER_SHA = "cf9eaad931e25f32af504ed635d85db664d0d6602cd9120f14de3e3dd1c86849"
E8_AUDIT_SHA = "1e02710b4121c8abfd5afa8458630bb1166111ed5b64bf98942f41e50cd4cbdd"
PLAN_SHA = "a5075a8e5c442ac97e58f1daaf86b4a5eb23e2b285412585ca6e913d9a799040"
if hashlib.sha256(E8_AUDITOR.read_bytes()).hexdigest() != E8_AUDITOR_SHA:
    raise RuntimeError("Frozen E8 auditor changed")
_spec = importlib.util.spec_from_file_location("e10_frozen_e8_audit", E8_AUDITOR)
e8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e8)

AuditError, require, number, integer = e8.AuditError, e8.require, e8.number, e8.integer
safe_path, sha, read_json, csv_rows, jsonl_rows = e8.safe_path, e8.sha, e8.read_json, e8.csv_rows, e8.jsonl_rows
token, rows_by_unit, write_csv = e8.token, e8.rows_by_unit, e8.write_csv
HEADS = (("mlp_S_comp_ridge_additive", "additive"), ("mlp_S_comp_ridge_outside", "out_selected"),
         ("mlp_S_comp_ridge_outside_rew0", "out_rew0"), ("mlp_S_comp_ridge_outside_rew1", "out_rew1"),
         ("mlp_S_comp_ridge_endpoint_squares", "endpoint_squares"), ("mlp_S_comp_ridge_within_S", "within_s"))
SQUARE = "mlp_S_ridge_square__sel_pooled"
REFERENCES = e8.REFERENCES + (SQUARE,)
ARMS = REFERENCES + tuple(name + "__sel_pooled" for name, _ in HEADS)
KINDS = tuple(kind for _, kind in HEADS)
ARM_BY_KIND = {kind: name + "__sel_pooled" for name, kind in HEADS}
PRIMARY = ARM_BY_KIND["out_selected"]
BASELINE = "mlp_S__sel_pooled"
COMPARATORS = (BASELINE, ARM_BY_KIND["additive"], ARM_BY_KIND["out_rew0"], ARM_BY_KIND["out_rew1"],
               ARM_BY_KIND["endpoint_squares"], ARM_BY_KIND["within_s"])
RUN_FILES = e8.RUN_FILES + ("discovery.jsonl",)
NOTE = ("Supervised product-feature development screen on reused overlapping units. Discovery and solver "
        "certificates are checked for saved consistency, not reconstructed from unsaved fitting matrices. "
        "No causal-interaction, independent conditional-information, untouched-test or universal-failure claim.")


def close(actual, expected, label, tolerance=1e-10):
    """Compare finite saved arithmetic with a stated relative/absolute allowance."""
    actual, expected = number(actual, label), number(expected, label)
    require(abs(actual - expected) <= tolerance * max(1.0, abs(expected)), label)


def finite_array(arrays, key, shape=None, dtype=np.float64):
    """Require an explicitly typed numeric array with a fixed optional shape."""
    value = arrays[key]
    require(value.dtype == dtype and (shape is None or value.shape == shape)
            and np.isfinite(value).all(), "Invalid array: " + key)
    return value


def provenance(opts):
    """Require successful bound completion and immutable sources before reading predictions."""
    run = safe_path(opts.run)
    config, config_sha = read_json(run / "config.json")
    require(config.get("status") == "complete", "Run incomplete; predictions were not read")
    status, status_sha = read_json(opts.launcher_status, opts.launcher_status_sha256)
    require(status.get("state") == "completed" and status.get("returncode") == 0
            and status.get("timed_out") is False, "Launcher did not complete successfully")
    manifest, manifest_sha = read_json(opts.source_manifest, opts.source_manifest_sha256)
    require(sha(HERE / "PLAN.md") == PLAN_SHA, "E10 plan changed")
    sources = config.get("source_sha256")
    require(isinstance(sources, dict) and sources
            and config.get("script_sha256") == opts.expected_script_sha256
            and sources.get("complementary_graph_context_ac.py") == opts.expected_script_sha256
            and sources.get("graph_interaction_context_ac.py") == E8_RUNNER_SHA
            and "complementary_products_ac.py" in sources
            and sources.get("outside_pc_context_ac.py") == e8.E4_SHA
            and sources.get("selection_metric_ac.py") == e8.E2_SHA, "Frozen source lineage mismatch")
    for name, expected in sources.items():
        require(Path(name).name == name and name.endswith(".py") and re.fullmatch(r"[0-9a-f]{64}", expected), "Invalid source map")
        require(manifest.get("files", {}).get("src/" + name) == expected
                and sha(Path(opts.source_root) / name) == expected, "Dependency drift: " + name)
    require(sha(opts.launcher_source) == manifest["launcher_sha256"], "Launcher source drift")
    launched = [item for item in status.get("command", []) if item != "-u"]
    recorded = [item for item in shlex.split(config.get("command", "")) if item != "-u"]
    require(launched == recorded and len(launched) >= 2 and Path(launched[1]).name == "complementary_graph_context_ac.py",
            "Launcher/config command mismatch")
    require("--out-tag" in launched and launched[launched.index("--out-tag") + 1] == config.get("out_tag"), "Output tag mismatch")
    require(e8.utc(status["started_at"]) <= e8.utc(config["created_at"]) <= e8.utc(config["completed_at"])
            <= e8.utc(status["finished_at"]) <= e8.utc(status["deadline"]), "Invalid completion chronology")
    require(number(status["elapsed_seconds"], "elapsed") >= 0, "Invalid elapsed time")
    seeds, folds = ([0], [0]) if opts.scope == "smoke" else ([0, 1, 2], list(range(5)))
    count = len(seeds) * len(folds)
    require(config.get("seeds") == seeds and config.get("folds") == folds, "Wrong execution axes")
    require(config.get("arms") == list(ARMS) and config.get("output_arms") == list(ARMS), "Wrong arm declarations")
    require(config.get("completed_arm_units") == count * 12 and config.get("ridge_path_rows") == count * 115,
            "Incomplete arm/path completion markers")
    require(config.get("prediction_rows") == (9900 if opts.scope == "smoke" else 177588), "Wrong prediction count")
    for key, expected in (("plan_sha256", PLAN_SHA), ("e8_runner_sha256", E8_RUNNER_SHA), ("k", 2000),
                          ("blas_threads", 4), ("column_scale_floor", 1e-6), ("ridge_grid", list(e8.LAMBDAS)),
                          ("primary_arm", PRIMARY), ("primary_selector", "sel_pooled"), ("neural_trajectories_per_unit", 1),
                          ("candidate_pool_size", 32), ("discovery_rank_tolerance", 1e-10), ("product_batch_size", 256),
                          ("discovery_seed_bases", [91000, 92000]), ("rewire_seed_bases", [70000, 80000]),
                          ("swaps_per_edge", 10), ("minimum_accepted_swaps", 1), ("require_mutually_distinct_graphs", True),
                          ("ridge_path_rows_per_unit", 115), ("context_records_per_unit", 7), ("discovery_rows", count)):
        require(config.get(key) == expected, "Changed fixed recipe: " + key)
    dependencies = {name: value for name, value in sources.items() if name != "complementary_graph_context_ac.py"}
    require(config.get("dependencies_sha256") == e8.mapping_hash(dependencies), "Dependency digest mismatch")
    require(config.get("helper_sha256") == sources["complementary_products_ac.py"], "Helper digest differs")
    require(run.name == "complementary_graph_context" + config["out_tag"], "Run basename mismatch")
    require(isinstance(config.get("environment"), dict) and config["environment"], "Missing runtime environment")
    return config, {(str(s), str(f)) for s in seeds for f in folds}, {
        "config_sha256": config_sha, "launcher_status_sha256": status_sha,
        "source_manifest_sha256": manifest_sha, "source_sha256": sources,
        "launcher_sha256": manifest["launcher_sha256"], "plan_sha256": PLAN_SHA,
        "completed_before_prediction_read": True}


def e8_evidence(opts):
    """Bind historical references to the already completed, pinned E8 full audit."""
    previous, _ = read_json(opts.e8_audit, E8_AUDIT_SHA)
    require(previous.get("valid") is True and previous.get("scope") == "full" and previous.get("arm_units") == 195,
            "Historical E8 full audit invalid")
    require(previous["provenance"]["source_sha256"]["graph_interaction_context_ac.py"] == E8_RUNNER_SHA,
            "Historical E8 runner changed")
    expected = set(e8.RUN_FILES) | {f"artifacts/unit_s{s}_f{f}.npz" for s in range(3) for f in range(5)}
    require(set(previous["input_sha256"]) == expected, "Wrong historical E8 artifact coverage")
    for relative, expected_sha in previous["input_sha256"].items():
        require(sha(Path(opts.e8_run) / relative) == expected_sha, "Historical E8 artifact drift: " + relative)
    return previous


def historical_parity(tables, previous):
    """Check all six unchanged predictions and every applicable legacy square field."""
    result = e8.extended_parity(tables, previous)
    current_units, old_units = rows_by_unit(tables[1], ("arm",)), rows_by_unit(previous[1], ("arm",))
    axes = {key[:2] for key in current_units}
    def index_predictions(rows):
        """Index only the unchanged square predictions in currently evaluated units."""
        return {(token(r["seed"]), token(r["fold"]), r["SampleID"]): r for r in rows
                if r["arm"] == SQUARE and (token(r["seed"]), token(r["fold"])) in axes}
    current, old = index_predictions(tables[0]), index_predictions(previous[0])
    require(set(current) == set(old) and current, "Square scoring coverage differs")
    for key, row in current.items():
        require(row["cohort"] == old[key]["cohort"] and number(row["age"], "age") == number(old[key]["age"], "age")
                and number(row["pred"], "prediction") == number(old[key]["pred"], "prediction"), "Legacy square prediction differs")
    checked = 0
    ignored = {"artifact_path", "artifact_sha256", "artifact_bytes"}
    for seed, fold in sorted(axes):
        row, before = current_units[seed, fold, SQUARE], old_units[seed, fold, SQUARE]
        for key, value in before.items():
            if key in ignored:
                continue
            require(row.get(key) in (None, "") if value in (None, "") else row.get(key) == value,
                    "Legacy square metadata changed: " + key)
            checked += 1
        for arm in (BASELINE, "mlp_S__sel_cohort"):
            require(current_units[seed, fold, arm]["initial_state_sha256"] == old_units[seed, fold, arm]["initial_state_sha256"],
                    "MLP initial state differs from E8")
    return {"valid": True, "five_references": result, "square_prediction_rows": len(current), "square_metadata_fields": checked}


def discovery_checks(arrays, record, support, seed, fold):
    """Replay candidate pools, gains from certificates, exact winners and monomial identities."""
    names = arrays["screen_cpgs"]
    n, p, ns = integer(record["n_fit"], "n_fit"), len(names), len(support)
    require(n > 0 and integer(record["n_screen"], "panel") == p and integer(record["n_S"], "support") == ns,
            "Discovery dimensions differ")
    canonical = np.argsort(names, kind="stable").astype(np.int64)
    canonical_s = canonical[np.isin(canonical, support)]
    outside = canonical[~np.isin(canonical, support)]
    require(integer(record["n_O"], "outside size") == len(outside), "Discovery outside count differs")
    for key, expected in (("anchor_positions", support), ("canonical_anchor_positions", canonical_s), ("canonical_outside_positions", outside)):
        require(np.array_equal(finite_array(arrays, "discovery_" + key, expected.shape, np.int64), expected), "Discovery anchor/population order changed")
    center = finite_array(arrays, "discovery_d0_column_center", (ns + 1,))
    norms = finite_array(arrays, "discovery_d0_column_l2", (ns + 1,))
    singular = finite_array(arrays, "discovery_d0_singular_values", (min(n, ns + 2),))
    retained = finite_array(arrays, "discovery_d0_singular_retained", singular.shape, np.uint8)
    require((norms >= 0).all() and (singular >= 0).all() and singular[0] > 0
            and (np.diff(singular) <= 0).all() and np.array_equal(retained, singular > 1e-10 * singular[0]), "Invalid discovery rank rule")
    require(integer(record["conditioning_columns"], "conditioning width") == ns + 2
            and integer(record["conditioning_rank"], "rank") == int(retained.sum())
            and integer(record["conditioning_zero_columns"], "zero columns") == int((norms == 0).sum())
            and number(record["rank_relative_tolerance"], "rank tolerance") == 1e-10
            and 0 <= number(record["conditioning_orthogonality_max_abs"], "orthogonality") <= 1e-8,
            "Discovery conditioning certificate differs")
    require(integer(record["product_batch_size"], "batch size") == 256, "Product batch cap changed")
    chosen, candidate_rows = {}, []
    float_fields = ("gain", "product_norm", "residual_product_norm", "residual_dot", "source_norm", "source_incremental_norm")
    for family, base in (("outside", 91000), ("within_s", 92000)):
        budget = min(32, len(outside) if family == "outside" else ns - 1)
        rng = np.random.default_rng(base + 1000 * int(seed) + int(fold))
        targets, sources, positions = [], [], []
        for anchor in support:
            pool = outside if family == "outside" else canonical_s[canonical_s != anchor]
            draw = rng.choice(pool, size=budget, replace=False)
            targets.extend([int(anchor)] * budget)
            sources.extend(map(int, draw))
            positions.extend(range(budget))
        prefix = "discovery_" + family + "__"
        total = len(targets)
        for key, expected in (("target_positions", targets), ("source_positions", sources), ("candidate_position", positions)):
            value = finite_array(arrays, prefix + key, (total,), np.int64)
            require(np.array_equal(value, np.asarray(expected, dtype=np.int64)), "Candidate pool or iteration order differs")
        for key, indexes in (("target_ids", targets), ("source_ids", sources)):
            value = arrays[prefix + key]
            require(value.dtype.kind == "U" and np.array_equal(value, names[indexes]), "Candidate CpG identity differs")
        values = {key: finite_array(arrays, prefix + key, (total,)) for key in float_fields}
        flags = {key: finite_array(arrays, prefix + key, (total,), np.uint8) for key in ("valid", "source_direction_used", "selected")}
        require(all(np.isin(v, [0, 1]).all() for v in flags.values()), "Invalid discovery Boolean flag")
        require(all((values[key] >= 0).all() for key in float_fields if key != "residual_dot"), "Negative discovery norm/gain")
        valid = (values["product_norm"] > 0) & (values["residual_product_norm"] > 1e-10 * values["product_norm"])
        used = values["source_incremental_norm"] > 1e-10 * values["source_norm"] if family == "outside" else np.zeros(total, bool)
        require(np.array_equal(flags["valid"], valid) and np.array_equal(flags["source_direction_used"], used), "Discovery validity/rank-one rule differs")
        expected_gain = np.zeros(total)
        expected_gain[valid] = (values["residual_dot"][valid] / values["residual_product_norm"][valid]) ** 2 / (2 * n)
        require(np.array_equal(values["gain"][~valid], np.zeros((~valid).sum()))
                and np.allclose(values["gain"], expected_gain, rtol=1e-10, atol=1e-14), "Discovery gain does not match recorded projection statistics")
        selected = np.zeros(total, np.uint8)
        edges = []
        for anchor_index, anchor in enumerate(support):
            rows = np.arange(anchor_index * budget, (anchor_index + 1) * budget)
            eligible = rows[valid[rows]]
            if len(eligible):
                winner = min(eligible, key=lambda k: (-float(values["gain"][k]), str(names[sources[k]])))
                selected[winner] = 1
                edges.append((sources[winner], int(anchor)))
        require(np.array_equal(flags["selected"], selected), "Discovery winner is not exact valid gain/ID argmax")
        chosen[family] = np.asarray(edges, np.int64).reshape(-1, 2)
        for key, expected in (("candidate_seed", base + 1000 * int(seed) + int(fold)), ("candidates_per_anchor", budget),
                              ("candidate_rows", total), ("valid_candidates", int(valid.sum())),
                              ("selected_directed_pairs", len(edges)), ("no_valid_anchors", ns - len(edges))):
            require(integer(record[family + "_" + key], key) == expected, "Discovery count/seed differs: " + key)
        for k in range(total):
            row = {"family": family, "candidate_position": positions[k], "target_position": targets[k],
                   "source_position": sources[k], "target_id": str(names[targets[k]]), "source_id": str(names[sources[k]]),
                   **{key: float(value[k]) for key, value in values.items()}, **{key: bool(value[k]) for key, value in flags.items()}}
            candidate_rows.append(row)
    real = np.asarray(sorted(map(tuple, chosen["outside"].tolist())), np.int64).reshape(-1, 2)
    within = np.asarray(sorted({tuple(sorted(pair)) for pair in chosen["within_s"].tolist()}), np.int64).reshape(-1, 2)
    used = np.asarray(sorted(set(real[:, 0].tolist()), key=lambda j: str(names[j])), np.int64)
    for key, expected in (("outside_edges", real), ("within_directed_pairs", chosen["within_s"]), ("within_pairs", within), ("outside_sources", used)):
        require(np.array_equal(finite_array(arrays, "discovery_" + key, expected.shape, np.int64), expected), "Selected graph/pair identities differ")
    require(np.array_equal(arrays["edges_real"], real) and np.array_equal(arrays["selected_outside_sources"], used), "Predictor graph/U differs from discovery")
    source_degree, target_degree = np.bincount(real[:, 0], minlength=p), np.bincount(real[:, 1], minlength=p)
    for key, expected in (("source", source_degree), ("target", target_degree)):
        require(np.array_equal(finite_array(arrays, "discovery_selected_" + key + "_degree", (p,), np.int64), expected), "Discovery degrees differ")
    require((target_degree <= 1).all() and integer(record["maximum_selected_source_usage"], "source maximum") == int(source_degree.max()), "Discovery degree bound differs")
    require(integer(record["within_unique_pairs"], "unique pairs") == len(within)
            and integer(record["within_duplicate_unordered_pairs_removed"], "duplicate pairs") == len(chosen["within_s"]) - len(within)
            and integer(record["n_selected_outside_sources"], "unique sources") == len(used)
            and integer(record["n_U"], "U") == len(used) and record["selected_outside_sources"] == used.tolist(), "Discovery endpoint counts differ")
    for key, value in (("outside_edges_sha256", real), ("within_pairs_sha256", within)):
        require(record[key] == e8.array_hash(value), "Discovery identity digest differs")
    require(record["screen_cpgs_sha256"] == e8.ordered_hash(names), "Discovery screen digest differs")
    saved_json = arrays["candidate_records_json"]
    require(saved_json.dtype.kind == "U" and saved_json.shape == (len(candidate_rows),)
            and integer(record["candidate_record_count"], "candidate records") == len(candidate_rows)
            and record["candidate_records_sha256"] == e8.array_hash(saved_json), "Candidate record binding differs")
    require([json.loads(value) for value in saved_json] == candidate_rows, "Candidate JSON disagrees with numeric arrays")
    for key in ("conditioning_basis_sha256", "conditioning_design_sha256", "fitting_design_sha256", "fitting_backbone_sha256", "fitting_residual_sha256"):
        require(re.fullmatch(r"[0-9a-f]{64}", record[key]), "Invalid discovery certificate digest")
    return {"seed": seed, "fold": fold, "candidate_rows": len(candidate_rows), "outside_edges": len(real),
            "unique_outside_sources": len(used), "within_pairs": len(within), "conditioning_rank": int(retained.sum()),
            "maximum_selected_source_usage": int(source_degree.max())}


def feature_checks(arrays, contexts, support):
    """Check common unique inputs, raw pairing columns and variable feature dimensions."""
    names, used = arrays["screen_cpgs"], arrays["discovery_outside_sources"]
    endpoints = np.concatenate((support, used))
    positions = np.concatenate((endpoints, [-1])).astype(np.int64)
    require(np.array_equal(arrays["additive__feature_positions"], positions)
            and np.array_equal(arrays["additive__feature_ids"], np.concatenate((names[endpoints], ["__frozen_transformed_B__"]))),
            "Shared additive block has wrong/duplicated endpoint or backbone columns")
    require(np.array_equal(arrays["endpoint_squares__feature_positions"], endpoints)
            and np.array_equal(arrays["endpoint_squares__feature_ids"], names[endpoints]), "Endpoint-square basis changed")
    for graph_kind, kind in (("real", "out_selected"), ("rew0", "out_rew0"), ("rew1", "out_rew1")):
        edge_map = {int(target): int(source) for source, target in arrays["edges_" + graph_kind]}
        expected = np.asarray([edge_map.get(int(target), -1) for target in support], np.int64)
        require(np.array_equal(arrays[kind + "__feature_source_positions"], expected)
                and np.array_equal(arrays[kind + "__feature_target_positions"], support), "Product basis differs from graph endpoints")
    require(np.array_equal(arrays["within_s__feature_pairs"], arrays["discovery_within_pairs"]), "Within-S basis is not deduplicated discovery")
    widths = {"additive": len(endpoints) + 1, "endpoint_squares": len(endpoints), "within_s": len(arrays["discovery_within_pairs"]),
              "out_selected": len(support), "out_rew0": len(support), "out_rew1": len(support), "square": len(support)}
    for kind, width in widths.items():
        e8.transform_checks(arrays, contexts[kind], width)
        if kind != "square":
            require(integer(contexts[kind]["n_additive_features"], "A width") == widths["additive"]
                    and integer(contexts[kind]["n_selected_outside_sources"], "U width") == len(used), "Feature context width mismatch")
    return widths


def nested_path_checks(arrays, context, path, row, baseline, predictions, baseline_predictions, widths, member):
    """Recompute nested validation selection, exact caches and restricted-space certificates."""
    kind = context["context_kind"]
    width_a, width_e = widths["additive"], 0 if kind == "additive" else widths[kind]
    count, width = (10 if kind == "additive" else 19), width_a + width_e
    path = sorted(path, key=lambda r: integer(r["candidate_index"], "candidate index"))
    require([integer(r["candidate_index"], "candidate index") for r in path] == list(range(count)), "Incomplete nested path")
    coefficients = finite_array(arrays, kind + "__coefficient_path", (count, width))
    selected_beta = finite_array(arrays, kind + "__selected_coefficients", (width,))
    ages = finite_array(arrays, "validation_age", (len(member["validation_rows"]),))
    off = finite_array(arrays, "validation_base_age", ages.shape)
    cached = finite_array(arrays, kind + "__validation_prediction_path", (count, len(ages)))
    additive_coef, additive_pred = arrays["additive__coefficient_path"], arrays["additive__validation_prediction_path"]
    require(np.count_nonzero(coefficients[0]) == 0 and np.array_equal(cached[0], off), "Original-off path differs")
    require(np.array_equal(coefficients[:10, :width_a], additive_coef)
            and np.count_nonzero(coefficients[:10, width_a:]) == 0
            and np.array_equal(cached[:10], additive_pred), "Shared A path is not cached identically")
    losses = np.abs(cached - ages).mean(axis=1)
    selected = int(np.argmin(losses))
    require([e8.boolean(r["selected"], "selected") for r in path] == [i == selected for i in range(count)], "Nested selector is not off-first validation argmin")
    require(integer(context["selected_candidate_index"], "context choice") == integer(row["ridge_candidate_index"], "unit choice") == selected
            and np.array_equal(selected_beta, coefficients[selected]), "Selected nested coefficient mismatch")
    for key, value in (("coefficient_path_sha256", coefficients), ("selected_coefficients_sha256", selected_beta), ("validation_prediction_path_sha256", cached)):
        require(context[key] == e8.array_hash(value), "Nested path hash mismatch")
    for i, item in enumerate(path):
        source = i if i < 10 else i - 9
        family = "off" if i == 0 else "additive" if i < 10 else "joint"
        penalty = e8.LAMBDAS[source]
        name = "off" if i == 0 else ("" if kind == "additive" else family + "_") + f"ridge_{penalty:g}"
        require(item["candidate_family"] == family and item["candidate"] == name
                and integer(item["source_candidate_index"], "source index") == source
                and item["stationarity_space"] == ("none" if i == 0 else family)
                and integer(item["n_additive_features"], "A width") == width_a
                and integer(item["n_extension_features"], "extension width") == width_e, "Nested mode/grid dimensions differ")
        close(item["val_mae_pooled"], losses[i], "Cached validation MAE differs", 1e-12)
        if i == 0:
            require(item["ridge_lambda"] in (None, "") and item["stationarity_max_abs"] in (None, "")
                    and item["stationarity_relative_l2"] in (None, ""), "Off mislabeled as stationary fit")
        else:
            require(number(item["ridge_lambda"], "lambda") == penalty
                    and 0 <= number(item["stationarity_relative_l2"], "stationarity") <= 1e-7
                    and number(item["stationarity_max_abs"], "stationarity max") >= 0, "Invalid restricted-space solver certificate")
        norm = float(np.linalg.norm(coefficients[i]))
        close(item["coefficient_l2"], norm, "Coefficient norm mismatch")
        expected_penalty = 0.0 if penalty is None else penalty * float(np.square(coefficients[i]).sum()) / 2
        close(item["fit_penalty"], expected_penalty, "Ridge coefficient penalty mismatch")
        data_loss = number(item["fit_data_loss"], "data loss")
        require(data_loss >= 0, "Negative data loss")
        close(item["fit_objective"], data_loss + expected_penalty, "Ridge objective decomposition mismatch")
        for field in ("fit_correction_rms", "val_correction_rms"):
            require(number(item[field], field) >= 0, "Negative correction diagnostic")
        for field in ("gram_min_eigenvalue", "gram_max_eigenvalue", "residual_fit_mean"):
            number(item[field], field)
    close(losses[0], baseline["val_mae_pooled"], "Off validation differs from original MLP", 1e-12)
    chosen = path[selected]
    family = chosen["candidate_family"]
    for field in ("candidate_family", "stationarity_space"):
        require(row[field] == chosen[field], "Selected mode alias mismatch")
    require(integer(row["source_candidate_index"], "source index") == integer(chosen["source_candidate_index"], "source index")
            and e8.boolean(row["correction_enabled"], "enabled") == (selected != 0)
            and integer(row["selected_fitted_parameters"], "fitted parameters") == (0 if selected == 0 else width_a if family == "additive" else width),
            "Selected fitted-subspace metadata mismatch")
    for field in ("val_mae_pooled", "fit_data_loss", "fit_penalty", "fit_objective", "coefficient_l2", "fit_correction_rms", "val_correction_rms"):
        close(row[field], chosen[field], "Selected path/unit mismatch: " + field, 1e-12)
    close(row["val_mae"], losses[selected], "Validation alias mismatch", 1e-12)
    require(row["ridge_lambda"] in (None, "") if selected == 0 else number(row["ridge_lambda"], "selected lambda") == number(chosen["ridge_lambda"], "path lambda"), "Selected lambda mismatch")
    for field in ("stationarity_max_abs", "stationarity_relative_l2"):
        require(row[field] in (None, "") if selected == 0 else number(row[field], field) == number(chosen[field], field), "Selected stationarity mismatch")
    by_cohort = {}
    for cohort, error in zip(member["validation_cohorts"], np.abs(cached[selected] - ages)):
        by_cohort.setdefault(cohort, []).append(float(error))
    close(row["val_mae_cohort"], statistics.fmean(statistics.fmean(v) for v in by_cohort.values()), "Validation cohort MAE mismatch")
    close(row["val_prediction_change_mae_years"], float(np.abs(cached[selected] - off).mean()), "Validation prediction change mismatch")
    changes = [abs(predictions[s] - baseline_predictions[s]) for s in baseline_predictions]
    close(row["score_prediction_change_mae_years"], statistics.fmean(changes), "Scoring prediction change mismatch")
    close(row["score_prediction_change_max_abs_years"], max(changes), "Maximum scoring prediction change mismatch")
    require(number(row["score_correction_rms"], "score correction") >= 0, "Negative score correction")
    if selected == 0:
        require(predictions == baseline_predictions and all(number(row[k], k) == 0 for k in
                ("fit_correction_rms", "val_correction_rms", "score_correction_rms", "val_prediction_change_mae_years")), "Off output does not exactly reproduce MLP")
    if width_e == 0 and kind != "additive":
        require(selected < 10 and np.array_equal(cached[10:], cached[1:10]), "Zero-width extension changed selection")
    return {"selected_index": selected, "candidate_family": family, "source_index": integer(chosen["source_candidate_index"], "source index"),
            "recorded_stationarity_max": max(number(r["stationarity_relative_l2"], "stationarity") for r in path[1:])}


def artifact_checks(run, members, graphs, contexts, paths, discovery, units, predictions, axes):
    """Audit every bound numeric archive, selection record and final prediction identity."""
    mi, gi, ci, di = (rows_by_unit(members), rows_by_unit(graphs, ("graph_kind",)),
                      rows_by_unit(contexts, ("context_kind",)), rows_by_unit(discovery))
    ui = rows_by_unit(units, ("arm",))
    require(set(mi) == set(di) == axes
            and set(gi) == {(s, f, k) for s, f in axes for k in ("real", "rew0", "rew1")}
            and set(ci) == {(s, f, k) for s, f in axes for k in (*KINDS, "square")}
            and set(ui) == {(s, f, arm) for s, f in axes for arm in ARMS}, "Incomplete artifact metadata axes")
    require(len(paths) == len(axes) * 115, "Wrong total path coverage")
    bindings, graph_report, discovery_report, corrections = {}, [], [], []
    for seed, fold in sorted(axes):
        member, record = mi[seed, fold], di[seed, fold]
        gs = [gi[seed, fold, kind] for kind in ("real", "rew0", "rew1")]
        cs = {kind: ci[seed, fold, kind] for kind in (*KINDS, "square")}
        rows = [ui[seed, fold, arm] for arm in ARMS]
        pred = [r for r in predictions if (token(r["seed"]), token(r["fold"])) == (seed, fold)]
        unit_paths = [r for r in paths if (token(r["seed"]), token(r["fold"])) == (seed, fold)]
        require(len(unit_paths) == 115 and {r["arm"] for r in unit_paths} == {SQUARE, *ARM_BY_KIND.values()}, "Wrong unit path coverage")
        relative = f"artifacts/unit_s{seed}_f{fold}.npz"
        path = safe_path(Path(run) / relative)
        actual, size = sha(path), path.stat().st_size
        for bound in (member, record, *gs, *cs.values(), *rows):
            require(bound["artifact_path"] == relative and bound["artifact_sha256"] == actual
                    and integer(bound["artifact_bytes"], "artifact bytes") == size, "Artifact binding mismatch")
        with np.load(path, allow_pickle=False) as archive:
            require(len(archive.files) == len(set(archive.files)), "Duplicate NPZ field")
            arrays = {name: archive[name] for name in archive.files}
        require(all(v.dtype.kind in "iufUS" and (v.dtype.kind not in "iuf" or np.isfinite(v).all())
                    for v in arrays.values()), "Unsafe or nonfinite saved array")
        support = e8.membership_checks(arrays, member, rows, pred)
        graph_report.extend(e8.graph_checks(arrays, gs, support, seed, fold))
        discovery_report.append(discovery_checks(arrays, record, support, seed, fold))
        widths = feature_checks(arrays, cs, support)
        for key in ("fit_rows_sha256", "validation_rows_sha256", "scoring_rows_sha256", "screen_sha256",
                    "cpg_sha256_S", "cpg_sha256_O", "target_mean", "target_sd", "backbone_sha256", "base_best_epoch"):
            require(record[key] == member[key], "Discovery/member provenance differs: " + key)
        require(record["fitting_residual_sha256"] == record["normalized_fitting_residual_sha256"]
                and record["fitting_backbone_sha256"] == record["base_transformed_fit_sha256"], "Discovery target/backbone binding differs")
        baseline = ui[seed, fold, BASELINE]
        pred_index = {arm: {r["SampleID"]: number(r["pred"], "prediction") for r in pred if r["arm"] == arm} for arm in ARMS}
        old_square_path = [r for r in unit_paths if r["arm"] == SQUARE]
        require(all(r["context_kind"] == "square" for r in old_square_path), "Legacy square context differs")
        e8.ridge_checks(arrays, cs["square"], old_square_path, ui[seed, fold, SQUARE], baseline,
                        pred_index[SQUARE], pred_index[BASELINE], len(support))
        used, n_additive = arrays["discovery_outside_sources"], widths["additive"]
        u_hash = hashlib.sha256("\n".join(arrays["screen_cpgs"][used]).encode()).hexdigest()[:16]
        require(record["cpg_sha256_U"] == u_hash, "Discovery U digest differs")
        outcomes, by_kind = {}, {}
        for name, kind in HEADS:
            arm = name + "__sel_pooled"
            row, context = ui[seed, fold, arm], cs[kind]
            block_path = sorted([r for r in unit_paths if r["arm"] == arm], key=lambda r: integer(r["candidate_index"], "candidate"))
            require(all(r["context_kind"] == kind for r in block_path), "Path context mismatch")
            by_kind[kind] = block_path
            result = nested_path_checks(arrays, context, block_path, row, baseline, pred_index[arm], pred_index[BASELINE], widths, member)
            outcomes[kind] = result
            extension = 0 if kind == "additive" else widths[kind]
            total = n_additive + extension
            for field, expected in (("n_additive_features", n_additive), ("n_extension_features", extension),
                                    ("n_inputs", total), ("n_correction_features", total),
                                    ("n_U", len(used)), ("n_predictor_cpgs", len(support) + len(used)),
                                    ("trainable_backbone_params", 0), ("q", 0)):
                require(integer(row[field], field) == expected, "Selected head capacity mismatch: " + field)
            require(integer(row["n_params"], "parameter count") == integer(row["backbone_n_params"], "backbone parameters") + total
                    and integer(row["backbone_n_params"], "backbone parameters") == integer(baseline["n_params"], "baseline parameters"), "Frozen backbone capacity differs")
            require(row["backbone_sha256"] == member["backbone_sha256"] and row["cpg_sha256_U"] == u_hash
                    and row["additive_transform_sha256"] == cs["additive"]["transform_sha256"]
                    and integer(row["base_best_epoch"], "best epoch") == integer(baseline["best_epoch"], "baseline best epoch")
                    and integer(row["base_epochs_run"], "epochs") == integer(baseline["epochs_run"], "baseline epochs"), "Head backbone/shared context identity differs")
            graph_kind = {"out_selected": "real", "out_rew0": "rew0", "out_rew1": "rew1"}.get(kind, "none")
            require(row["graph_kind"] == graph_kind and row["edges_sha256"] == ("none" if graph_kind == "none" else e8.array_hash(arrays["edges_" + graph_kind])), "Head graph binding differs")
            corrections.append({"seed": seed, "fold": fold, "arm": arm, "n_additive_features": n_additive,
                                "n_extension_features": extension, **result,
                                "score_prediction_change_mae_years": number(row["score_prediction_change_mae_years"], "change")})
        for kind in KINDS[1:]:
            # Restricted A certificates must be the cached A fit, not merely plausible numbers.
            for current, common in zip(by_kind[kind][:10], by_kind["additive"]):
                for field in ("ridge_lambda", "fit_data_loss", "fit_penalty", "fit_objective", "stationarity_max_abs", "stationarity_relative_l2",
                              "val_mae_pooled", "coefficient_l2", "fit_correction_rms", "val_correction_rms", "gram_min_eigenvalue", "gram_max_eigenvalue", "residual_fit_mean"):
                    require(current[field] == common[field], "Common candidate certificate was not reused exactly")
            if outcomes[kind]["candidate_family"] == "additive":
                require(outcomes[kind]["source_index"] == outcomes["additive"]["selected_index"]
                        and pred_index[ARM_BY_KIND[kind]] == pred_index[ARM_BY_KIND["additive"]], "A fallback differs from standalone A output")
        bindings[relative] = actual
    return {"artifacts": bindings, "graph_diagnostics": graph_report, "discovery_diagnostics": discovery_report,
            "corrections": corrections, "limits": {
                "discovery_gain_recomputed_from_saved_dot_and_norm": True,
                "fitting_projection_or_solver_stationarity_independently_reconstructed": False,
                "reason": "Fitting matrices and conditioning basis are not saved; projection/solver values are recorded certificates."}}


def continuity_checks(run, previous_run, members, previous_members, discovery, paths, previous_paths, axes):
    """Match ordered membership, old raw graph, target/backbone and complete legacy square artifacts."""
    current, old, records = rows_by_unit(members), rows_by_unit(previous_members), rows_by_unit(discovery)
    ignored = {"artifact_path", "artifact_sha256", "artifact_bytes"}
    checked = 0
    for unit in sorted(axes):
        member, before = current[unit], old[unit]
        require({k: v for k, v in member.items() if k not in ignored} == {k: v for k, v in before.items() if k not in ignored}, "E8 ordered membership/support/target/backbone continuity failed")
        with np.load(safe_path(Path(run) / member["artifact_path"]), allow_pickle=False) as new_archive, \
                np.load(safe_path(Path(previous_run) / before["artifact_path"]), allow_pickle=False) as old_archive:
            keys = ["screen_cpgs", "screen_global_columns", "support_positions", "outside_positions", "fit_rows", "validation_rows", "scoring_rows"]
            keys += [key for key in old_archive.files if key.startswith("square__")]
            for key in keys:
                require(np.array_equal(new_archive[key], old_archive[key]), "E8 numeric continuity changed: " + key)
                checked += 1
            for new_key, old_key in (("edges_raw_e8", "edges_real"), ("source_degree_raw_e8", "source_degree_real"), ("target_degree_raw_e8", "target_degree_real")):
                value = new_archive[new_key]
                require(np.array_equal(value, old_archive[old_key]), "Original raw graph differs from E8")
                record_key = {"edges_raw_e8": "raw_e8_edges_sha256", "source_degree_raw_e8": "raw_e8_source_degree_sha256", "target_degree_raw_e8": "raw_e8_target_degree_sha256"}[new_key]
                require(records[unit][record_key] == e8.array_hash(value), "Original raw graph digest mismatch")
                checked += 1
    key = lambda r: (token(r["seed"]), token(r["fold"]), integer(r["candidate_index"], "candidate index"))
    new_square = {key(r): r for r in paths if r["arm"] == SQUARE}
    old_square = {key(r): r for r in previous_paths if r["arm"] == SQUARE and key(r)[:2] in axes}
    require(set(new_square) == set(old_square), "Legacy square path coverage changed")
    for identity, before in old_square.items():
        row = new_square[identity]
        require(all(row.get(k) == v for k, v in before.items()) and all(row[k] in (None, "") for k in row.keys() - before.keys()), "Legacy square path differs from E8")
    return {"valid": True, "units": len(axes), "numeric_arrays_compared": checked, "legacy_square_path_rows": len(new_square)}


def paired_checks(recomputed, reported):
    """Recompute the sole primary candidate's complete paired and seed-level summaries."""
    values = {(r["arm"], token(r["seed"]), token(r["fold"])): r for r in recomputed}
    units = sorted({key[1:] for key in values})
    saved = {(r["arm"], r["reference"], r["scale"]): r for r in reported}
    expected = {(PRIMARY, arm, metric) for arm in ARMS if arm != PRIMARY for metric in ("score_mae", "score_mae_cohort")}
    require(len(saved) == len(reported) and set(saved) == expected, "Wrong paired comparison coverage")
    effects, differences = [], []
    seeds = sorted({unit[0] for unit in units})
    for candidate, reference, metric in sorted(expected):
        row = saved[candidate, reference, metric]
        deltas = [values[candidate, *unit][metric] - values[reference, *unit][metric] for unit in units]
        require(integer(row["n_units"], "paired units") == len(units), "Wrong paired unit count")
        close(row["mean_diff"], statistics.fmean(deltas), "Paired mean mismatch", 1e-7)
        close(row["median_diff"], statistics.median(deltas), "Paired median mismatch", 1e-7)
        if len(deltas) > 1:
            close(row["sd_diff"], statistics.stdev(deltas), "Paired SD mismatch", 1e-7)
        require(integer(row["units_arm_better"], "wins") == sum(d < 0 for d in deltas)
                and integer(row["units_exact_tie"], "ties") == sum(d == 0 for d in deltas), "Paired sign count mismatch")
        seed_means = [statistics.fmean(d for unit, d in zip(units, deltas) if unit[0] == seed) for seed in seeds]
        if len(seeds) > 1:
            close(row["sd_across_seed_means"], statistics.stdev(seed_means), "Seed SD mismatch", 1e-7)
        for unit, difference in zip(units, deltas):
            differences.append({"candidate": candidate, "reference": reference, "metric": metric, "seed": unit[0], "fold": unit[1], "difference": difference})
        for seed in (None, *seeds):
            subset = [d for unit, d in zip(units, deltas) if seed is None or unit[0] == seed]
            mean = statistics.fmean(subset)
            if seed is not None:
                close(row[f"seed_{seed}_mean_diff"], mean, "Seed mean mismatch", 1e-7)
            effects.append({"candidate": candidate, "reference": reference, "metric": metric, "scope": "all" if seed is None else "fold_seed",
                            "seed": "all" if seed is None else seed, "n_units": len(subset), "mean_difference": mean,
                            "median_difference": statistics.median(subset), "sd_across_seed_means": statistics.stdev(seed_means) if len(seeds) > 1 else None,
                            "units_lower": sum(d < 0 for d in subset), "units_higher": sum(d > 0 for d in subset)})
    return effects, differences


def decision_screen(effects, scope):
    """Apply exactly six fixed comparisons on all three seeds; never select from a smoke."""
    if scope != "full":
        return []
    lookup = {(r["reference"], r["metric"], str(r["seed"])): r for r in effects if r["candidate"] == PRIMARY}
    sample = lookup[BASELINE, "score_mae", "all"]["mean_difference"]
    output = []
    for reference in COMPARATORS:
        mean = lookup[reference, "score_mae_cohort", "all"]["mean_difference"]
        seeds = [lookup[reference, "score_mae_cohort", str(seed)]["mean_difference"] for seed in range(3)]
        output.append({"candidate": PRIMARY, "reference": reference, "mean_cohort_difference": mean,
                       **{f"seed_{i}_difference": value for i, value in enumerate(seeds)},
                       "mean_lower": mean < 0, "all_three_seed_means_lower": all(value < 0 for value in seeds),
                       "mean_sample_difference_vs_MLP": sample, "sample_MAE_not_worse_vs_MLP": sample <= 0})
    passes = all(r["mean_lower"] and r["all_three_seed_means_lower"] and r["sample_MAE_not_worse_vs_MLP"] for r in output)
    for row in output:
        row["candidate_passes_fixed_development_screen"] = passes
    return output


def cohort_contributions(predictions):
    """Decompose cohort differences while retaining the equal-unit primary weighting."""
    errors, cohorts = {}, {}
    for row in predictions:
        unit = token(row["seed"]), token(row["fold"])
        cohorts.setdefault(unit, set()).add(row["cohort"])
        errors.setdefault((*unit, row["arm"], row["cohort"]), []).append(abs(number(row["pred"], "prediction") - number(row["age"], "age")))
    means = {key: statistics.fmean(value) for key, value in errors.items()}
    seed_counts = {seed: sum(unit[0] == seed for unit in cohorts) for seed, _ in cohorts}
    output = []
    for reference in ARMS:
        if reference == PRIMARY:
            continue
        for unit, labels in sorted(cohorts.items()):
            for label in sorted(labels):
                delta = means[*unit, PRIMARY, label] - means[*unit, reference, label]
                contribution = delta / len(labels)
                output.append({"candidate": PRIMARY, "reference": reference, "seed": unit[0], "fold": unit[1], "cohort": label,
                               "n_samples": len(errors[*unit, PRIMARY, label]), "n_unit_cohorts": len(labels),
                               "paired_cohort_mae_difference": delta, "unit_cohort_mae_contribution": contribution,
                               "overall_mean_unit_contribution": contribution / len(cohorts), "seed_mean_unit_contribution": contribution / seed_counts[unit[0]]})
    return output


def execute(opts):
    """Audit only successfully completed, independently bound current and historical files."""
    output, run = safe_path(opts.output_dir), safe_path(opts.run)
    require(not output.exists() and output != run and run not in output.parents, "Audit output must be a new path outside the run")
    config, axes, evidence = provenance(opts)
    e4_manifest, previous_audit = e8.reference_evidence(opts), e8_evidence(opts)
    hashes = {name: sha(run / name) for name in RUN_FILES}
    require(hashes["config.json"] == evidence["config_sha256"], "Config changed after completion gate")
    tables = tuple(csv_rows(run / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    metrics, recomputed, _ = e8.audit_metrics(config, tables)
    require(metrics["valid"] and len(tables[0]) == config["prediction_rows"], "Incomplete metrics or prediction coverage")
    members, graphs, contexts, discovery = (jsonl_rows(run / name) for name in ("memberships.jsonl", "graphs.jsonl", "contexts.jsonl", "discovery.jsonl"))
    paths = csv_rows(run / "ridge_path.csv")
    require(len(paths) == config["ridge_path_rows"], "Path completion marker differs")
    saved = artifact_checks(run, members, graphs, contexts, paths, discovery, tables[1], tables[0], axes)
    historical = tuple(csv_rows(Path(opts.e8_run) / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    e4_tables = tuple(csv_rows(Path(opts.e4_run) / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    e4_parity, parity = e8.extended_parity(tables, e4_tables), historical_parity(tables, historical)
    continuity = continuity_checks(run, opts.e8_run, members, jsonl_rows(Path(opts.e8_run) / "memberships.jsonl"), discovery,
                                   paths, csv_rows(Path(opts.e8_run) / "ridge_path.csv"), axes)
    effects, differences = paired_checks(recomputed, csv_rows(run / "paired.csv"))
    contributions, decisions = cohort_contributions(tables[0]), decision_screen(effects, opts.scope)
    for effect in effects:
        if effect["scope"] == "all" and effect["metric"] == "score_mae_cohort":
            total = math.fsum(r["overall_mean_unit_contribution"] for r in contributions if r["reference"] == effect["reference"])
            close(total, effect["mean_difference"], "Cohort decomposition changed weighting", 1e-8)
    for name, expected in {**hashes, **saved["artifacts"]}.items():
        require(sha(run / name) == expected, "Current artifact changed during audit")
    for name, expected in previous_audit["input_sha256"].items():
        require(sha(Path(opts.e8_run) / name) == expected, "E8 artifact changed during audit")
    for name, expected in e4_manifest["input_sha256"].items():
        require(sha(Path(opts.e4_run) / name) == expected, "E4 reference changed during audit")
    for name, expected in evidence["source_sha256"].items():
        require(sha(Path(opts.source_root) / name) == expected, "Source changed during audit")
    require(sha(opts.launcher_status) == evidence["launcher_status_sha256"] and sha(opts.source_manifest) == evidence["source_manifest_sha256"]
            and sha(opts.e8_audit) == E8_AUDIT_SHA and sha(E8_AUDITOR) == E8_AUDITOR_SHA, "Provenance changed during audit")
    result = {"valid": True, "scope": opts.scope, "run": str(run), "note": NOTE,
              "arm_units": len(tables[1]), "prediction_rows": len(tables[0]), "ridge_path_rows": len(paths),
              "input_sha256": {**hashes, **saved["artifacts"]}, "provenance": evidence,
              "auditor_sha256": sha(__file__), "inherited_auditor_sha256": E8_AUDITOR_SHA,
              "historical_E8_audit_sha256": E8_AUDIT_SHA, "metrics": metrics, "E4_references": e4_parity,
              "E8_references": parity, "continuity": continuity, "artifact_limits": saved["limits"],
              "fixed_screen_evaluated": opts.scope == "full"}
    output.mkdir(parents=True)
    (output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, rows in (("recomputed_units.csv", recomputed), ("paired_effects.csv", effects), ("paired_unit_differences.csv", differences),
                       ("cohort_contributions.csv", contributions), ("graph_diagnostics.csv", saved["graph_diagnostics"]),
                       ("discovery_diagnostics.csv", saved["discovery_diagnostics"]), ("correction_engagement.csv", saved["corrections"]),
                       ("decision_screen.csv", decisions)):
        if rows:
            write_csv(output / name, rows)
    print(json.dumps({"valid": True, "arm_units": len(tables[1]), "prediction_rows": len(tables[0]), "ridge_path_rows": len(paths), "output_dir": str(output)}))
    return result


def main(argv=None):
    """Accept explicit provenance pins and create only a new audit output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--scope", choices=("smoke", "full"), default="full")
    for name in ("launcher-status", "source-manifest", "source-root", "launcher-source", "e4-run", "e4-manifest", "e4-audit", "e8-run", "e8-audit", "output-dir"):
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
