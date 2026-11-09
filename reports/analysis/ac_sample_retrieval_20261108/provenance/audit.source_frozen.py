#!/usr/bin/env python3
"""Independently audit completed E14 artifacts; no training imports or fitting."""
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
E10_AUDITOR = HERE.parent / "ac_complementary_graph_20261108/audit.py"
E10_AUDITOR_SHA = "f024f0c26a5352a6b7f3afafc371522ea2d281f12d894c865fc2b8c45bfaecd8"
if hashlib.sha256(E10_AUDITOR.read_bytes()).hexdigest() != E10_AUDITOR_SHA:
    raise RuntimeError("Frozen E10 auditor changed")
_spec = importlib.util.spec_from_file_location("e14_frozen_e10_audit", E10_AUDITOR)
e10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e10)
e8 = e10.e8
E8_AUDITOR, E8_AUDITOR_SHA = e10.E8_AUDITOR, e10.E8_AUDITOR_SHA
E8_RUNNER_SHA, E8_AUDIT_SHA = e10.E8_RUNNER_SHA, e10.E8_AUDIT_SHA
AuditError, require, number, integer = e10.AuditError, e10.require, e10.number, e10.integer
safe_path, sha, read_json, csv_rows, jsonl_rows = e10.safe_path, e10.sha, e10.read_json, e10.csv_rows, e10.jsonl_rows
token, rows_by_unit = e10.token, e10.rows_by_unit
close, finite_array = e10.close, e10.finite_array
e8_evidence, historical_parity = e10.e8_evidence, e10.historical_parity
PLAN_SHA = "b35d68385e76f005744de4943d75639f4a992e0c8073f05e1655005466a9ae8f"
E13_AUDITOR_SHA = "7e49898c9bbae9e8996f9988c5188b823ebae3d1032fb0c43255e9a48ff367fc"
E13_RUNNER_SHA = "6937ddb099d5fd729198b09e4f4258af340d855d69a065c468218f9916f0a5a8"
E13_PLAN_SHA = "5518ba8ba9e374aec624d72ae815e88ee857388a35a9b87e8533d59102093d1b"
ALPHAS = (0., .02, .05, .10, .15, .20, .30, .50, 1.)
K = 32
HEADS = (("mlp_S_knn32_target", "target"), ("mlp_S_knn32_mlp_pred", "mlp_pred"),
         ("mlp_S_knn32_scalar_b_target", "scalar_b_target"), ("mlp_S_knn32_cohort_mean_target", "cohort_mean_target"),
         ("mlp_S_knn32_target_perm0", "perm0"), ("mlp_S_knn32_target_perm1", "perm1"),
         ("mlp_S_global_target_mean", "global_target_mean"))
KINDS = tuple(kind for _, kind in HEADS)
SQUARE, REFERENCES = e10.SQUARE, e10.REFERENCES
ARMS = REFERENCES + tuple(name + "__sel_pooled" for name, _ in HEADS)
ARM_BY_KIND = {kind: name + "__sel_pooled" for name, kind in HEADS}
PRIMARY, BASELINE = ARM_BY_KIND["target"], e10.BASELINE
COMPARATORS = (BASELINE, *(ARM_BY_KIND[k] for k in KINDS[1:]))
RUN_FILES = tuple(name for name in e10.RUN_FILES if name != "graphs.jsonl") + ("alpha_path.csv",)
E13_RUN_FILES = e10.RUN_FILES + ("alpha_path.csv",)
NOTE = ("Fixed inductive sample-retrieval screen on reused overlapping development units. "
        "Distances, lexicographic neighbors, cohort assignments, permutation maps, retrieved values, "
        "validation blends, selected scoring blends and metrics are independently recomputed from saved inputs. "
        "Saved prepared inputs do not independently establish upstream fitting-only preparation or reproduce neural training.")


def provenance(opts):
    """Gate bound successful execution and frozen sources before reading metrics."""
    run = safe_path(opts.run)
    config, config_sha = read_json(run / "config.json")
    require(config.get("status") == "complete", "Run incomplete; predictions were not read")
    status, status_sha = read_json(opts.launcher_status, opts.launcher_status_sha256)
    require(status.get("state") == "completed" and status.get("returncode") == 0
            and status.get("timed_out") is False, "Launcher did not complete successfully")
    manifest, manifest_sha = read_json(opts.source_manifest, opts.source_manifest_sha256)
    require(sha(HERE / "PLAN.md") == PLAN_SHA, "E14 plan changed")
    sources = config.get("source_sha256")
    require(isinstance(sources, dict) and sources
            and config.get("script_sha256") == opts.expected_script_sha256
            and sources.get("sample_retrieval_context_ac.py") == opts.expected_script_sha256
            and sources.get("graph_interaction_context_ac.py") == E8_RUNNER_SHA
            and sources.get("outside_pc_context_ac.py") == e8.E4_SHA
            and sources.get("selection_metric_ac.py") == e8.E2_SHA
            and "sample_retrieval_ac.py" in sources, "Frozen source lineage mismatch")
    for name, expected in sources.items():
        require(Path(name).name == name and name.endswith(".py") and re.fullmatch(r"[0-9a-f]{64}", expected), "Invalid source map")
        require(manifest.get("files", {}).get("src/" + name) == expected
                and sha(Path(opts.source_root) / name) == expected, "Dependency drift: " + name)
    require(sha(opts.launcher_source) == manifest["launcher_sha256"], "Launcher source drift")
    launched = [x for x in status.get("command", []) if x != "-u"]
    recorded = [x for x in shlex.split(config.get("command", "")) if x != "-u"]
    require(launched == recorded and len(launched) >= 2 and Path(launched[1]).name == "sample_retrieval_context_ac.py", "Launcher/config command mismatch")
    require("--out-tag" in launched and launched[launched.index("--out-tag") + 1] == config.get("out_tag"), "Output tag mismatch")
    require(e8.utc(status["started_at"]) <= e8.utc(config["created_at"]) <= e8.utc(config["completed_at"])
            <= e8.utc(status["finished_at"]) <= e8.utc(status["deadline"]), "Invalid completion chronology")
    require(0 <= number(status["elapsed_seconds"], "elapsed") <= 2400
            and e8.utc(status["deadline"]) <= e8.utc("2026-11-09T08:58:46+00:00"), "Execution exceeds fixed time bounds")
    seeds, folds = ([0], [0]) if opts.scope == "smoke" else ([0, 1, 2], list(range(5)))
    count = len(seeds) * len(folds)
    require(config.get("seeds") == seeds and config.get("folds") == folds, "Wrong execution axes")
    require(config.get("arms") == list(ARMS) and config.get("output_arms") == list(ARMS), "Wrong arm declarations")
    require(config.get("completed_arm_units") == count * 13 and config.get("ridge_path_rows") == count * 10
            and config.get("alpha_path_rows") == count * 63, "Incomplete arm/path completion markers")
    require(config.get("prediction_rows") == (10725 if opts.scope == "smoke" else 192387), "Wrong prediction count")
    for key, expected in (("plan_sha256", PLAN_SHA), ("e8_runner_sha256", E8_RUNNER_SHA),
                          ("e8_completed_audit_sha256", E8_AUDIT_SHA), ("k", 2000), ("blas_threads", 4),
                          ("ridge_grid", list(e8.LAMBDAS)), ("alpha_grid", list(ALPHAS)), ("retrieval_k", K),
                          ("permutation_seed_bases", [91000, 92000]), ("primary_arm", PRIMARY),
                          ("primary_selector", "sel_pooled"), ("neural_trajectories_per_unit", 1),
                          ("ridge_path_rows_per_unit", 10), ("alpha_path_rows_per_unit", 63),
                          ("context_records_per_unit", 8), ("discovery_rows", count)):
        require(config.get(key) == expected, "Changed fixed recipe: " + key)
    dependencies = {key: value for key, value in sources.items() if key != "sample_retrieval_context_ac.py"}
    require(config.get("dependencies_sha256") == e8.mapping_hash(dependencies), "Dependency digest mismatch")
    require(config.get("helper_sha256") == sources["sample_retrieval_ac.py"], "Helper digest differs")
    require(run.name == "sample_retrieval_context" + config["out_tag"], "Run basename mismatch")
    require(isinstance(config.get("environment"), dict) and config["environment"], "Missing runtime environment")
    return config, {(str(s), str(f)) for s in seeds for f in folds}, {
        "config_sha256": config_sha, "launcher_status_sha256": status_sha,
        "source_manifest_sha256": manifest_sha, "source_sha256": sources,
        "launcher_sha256": manifest["launcher_sha256"], "plan_sha256": PLAN_SHA,
        "completed_before_prediction_read": True}


def parent_evidence(opts, config):
    """Bind the completed E13 parent without parsing its candidate predictions."""
    digest(opts.e13_audit_sha256, "explicit E13 audit pin")
    report, report_sha = read_json(opts.e13_audit, opts.e13_audit_sha256)
    require(report.get("valid") is True and report.get("scope") == "full"
            and report.get("arm_units") == 165 and report.get("prediction_rows") == 162789
            and report.get("alpha_path_rows") == 600 and report.get("ridge_path_rows") == 150
            and report.get("auditor_sha256") == E13_AUDITOR_SHA, "E13 parent is not the complete reviewed full audit")
    require(report["provenance"].get("completed_before_prediction_read") is True
            and report["provenance"].get("plan_sha256") == E13_PLAN_SHA
            and report["provenance"]["source_sha256"].get("input_denoise_context_ac.py") == E13_RUNNER_SHA,
            "E13 parent frozen provenance differs")
    expected = set(E13_RUN_FILES) | {f"artifacts/unit_s{s}_f{f}.npz" for s in range(3) for f in range(5)}
    require(set(report.get("input_sha256", {})) == expected, "Wrong parent artifact coverage")
    root = safe_path(opts.e13_run)
    for name, expected_sha in report["input_sha256"].items():
        require(sha(root / name) == expected_sha, "Parent artifact drift: " + name)
    parent, _ = read_json(root / "config.json", report["input_sha256"]["config.json"])
    require(parent.get("status") == "complete" and parent.get("seeds") == [0, 1, 2]
            and parent.get("folds") == list(range(5)) and parent.get("completed_arm_units") == 165
            and parent.get("plan_sha256") == E13_PLAN_SHA
            and parent.get("script_sha256") == report["provenance"]["source_sha256"].get("input_denoise_context_ac.py"), "Parent completion/source identity differs")
    require(config.get("e13_audit_sha256") == report_sha, "Current run did not bind this completed E13 audit")
    declared = config["parent_e13"]
    require(declared["audit_sha256"] == report_sha and declared["input_sha256"] == report["input_sha256"]
            and declared["recorded_audit_run"] == report["run"]
            and declared["source_sha256"] == report["provenance"]["source_sha256"], "Current parent manifest differs from audited evidence")
    report["audited_sha256"] = report_sha
    report["audited_parent_root"] = str(root)
    report["run_time_parent_root"] = declared["run"]
    return report


def write_csv(path, rows):
    """Write a new report using the ordered union of all heterogeneous row fields."""
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mask(arrays, key, shape):
    """Require a finite explicit binary mask rather than arbitrary truthiness."""
    value = arrays[key]
    require(value.dtype == np.uint8 and value.shape == shape and np.isin(value, [0, 1]).all(), "Invalid mask: " + key)
    return value.astype(bool)


def array_close(actual, expected, label, tolerance=1e-10):
    """Compare finite numeric arrays with explicit shape and numerical allowance."""
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a, b, rtol=tolerance, atol=tolerance), label)


def digest(value, label):
    """Require a complete hexadecimal SHA-256 identity."""
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "Invalid digest: " + label)
    return value


def transform_age(values):
    """Replay the exact frozen Horvath target arithmetic without model imports."""
    values = np.asarray(values, dtype=np.float64)
    require(np.isfinite(values).all() and (values > -1).all(), "Invalid fitting ages")
    return np.where(values <= 20, np.log(values + 1.0) - np.log(21.0), (values - 20.0) / 21.0)


def numeric_matrix(arrays, key, shape):
    """Require finite lossless prepared matrices with an inherited numeric dtype."""
    value = arrays[key]
    require(value.shape == shape and value.dtype in (np.dtype("float32"), np.dtype("float64"))
            and np.isfinite(value).all(), "Invalid prepared matrix: " + key)
    return value


def int_array(arrays, key, shape):
    """Require a precisely shaped signed64 index array."""
    value = arrays[key]
    require(value.dtype == np.int64 and value.shape == shape, "Invalid index array: " + key)
    return value


def strings(arrays, key, expected):
    """Compare ordered identifiers without converting non-string stored values."""
    value = arrays[key]
    require(value.dtype.kind == "U" and value.ndim == 1 and value.tolist() == list(map(str, expected)), "Identifier order differs: " + key)
    return value


def bank_checks(arrays, member, seed, fold):
    """Recompute cohort targets, global mean and both deterministic assignment maps."""
    nfit, width = len(member["fit_rows"]), len(member["support_positions"])
    require(nfit >= K, "Bank is smaller than fixed k32")
    require(np.array_equal(int_array(arrays, "retrieval_k", (1,)), [K])
            and np.array_equal(finite_array(arrays, "alpha_grid", (9,)), ALPHAS), "Bank k/grid differs")
    matrix = numeric_matrix(arrays, "bank__prepared_S", (nfit, width))
    rows = int_array(arrays, "bank__global_rows", (nfit,))
    require(np.array_equal(rows, member["fit_rows"]) and len(set(rows)) == nfit, "Wrong or duplicate fitting bank rows")
    cohorts = strings(arrays, "bank__cohorts", member["fit_cohorts"])
    ages = finite_array(arrays, "fit_age", (nfit,))
    target = finite_array(arrays, "bank__transformed_target", (nfit,))
    baseline = finite_array(arrays, "bank__baseline_transformed", (nfit,))
    require(np.array_equal(target, transform_age(ages)), "Stored bank targets differ from fitting ages")
    labels, codes = np.unique(cohorts, return_inverse=True)
    strings(arrays, "bank__cohort_labels", labels)
    require(np.array_equal(int_array(arrays, "bank__cohort_codes", (nfit,)), codes), "Wrong bank cohort codes")
    means = np.asarray([np.mean(target[codes == i], dtype=np.float64) for i in range(len(labels))])
    require(np.array_equal(finite_array(arrays, "bank__cohort_mean_target", means.shape), means), "Wrong cohort mean target")
    assignment = means[codes]
    require(np.array_equal(finite_array(arrays, "bank__cohort_target_assignment", (nfit,)), assignment), "Wrong cohort target assignment")
    global_mean = float(np.mean(target, dtype=np.float64))
    require(np.array_equal(finite_array(arrays, "bank__global_target_mean", (1,)), [global_mean]), "Global target mean is not sample weighted")
    permuted = []
    for repeat, seed_base in enumerate((91000, 92000)):
        expected_seed = seed_base + 1000 * int(seed) + int(fold)
        rng = np.random.Generator(np.random.PCG64(expected_seed))
        mapping = np.arange(nfit, dtype=np.int64)
        for label in sorted(labels.tolist()):
            positions = np.flatnonzero(cohorts == label)
            mapping[positions] = rng.permutation(positions)
        prefix = f"bank__permutation_{repeat}_"
        saved = int_array(arrays, prefix + "source_local", (nfit,))
        require(np.array_equal(saved, mapping) and np.array_equal(np.sort(saved), np.arange(nfit))
                and np.array_equal(cohorts[saved], cohorts), "Wrong permutation or cohort membership")
        require(np.array_equal(int_array(arrays, prefix + "source_global", (nfit,)), rows[mapping])
                and np.array_equal(int_array(arrays, prefix + "seed", (1,)), [expected_seed]), "Wrong permutation global identity/seed")
        value = finite_array(arrays, prefix + "target", (nfit,))
        require(np.array_equal(value, target[mapping]), "Permuted target differs from stored map")
        permuted.append(value)
    return {"matrix": matrix, "rows": rows, "cohorts": cohorts, "codes": codes, "labels": labels,
            "target": target, "baseline": baseline, "cohort_values": assignment,
            "global_mean": global_mean, "permuted": permuted}


def replay_neighbors(bank, query, bank_rows):
    """Recompute k32 from direct float64 distances and global-row tie breaking."""
    bank = np.ascontiguousarray(bank, dtype=np.float64)
    query = np.ascontiguousarray(query, dtype=np.float64)
    require(bank.ndim == query.ndim == 2 and bank.shape[1] == query.shape[1]
            and len(bank) >= K and np.isfinite(bank).all() and np.isfinite(query).all(), "Invalid direct-distance inputs")
    indices = np.empty((len(query), K), dtype=np.int64)
    distances = np.empty((len(query), K), dtype=np.float64)
    boundary, total, selected, strict = (np.empty(len(query), dtype=dtype) for dtype in (np.float64, np.int64, np.int64, np.int64))
    for i, row in enumerate(query):
        delta = bank - row
        full = np.sum(delta * delta, axis=1, dtype=np.float64)
        require(np.isfinite(full).all(), "Nonfinite direct squared distance")
        order = np.lexsort((bank_rows, full))[:K]
        indices[i], distances[i] = order, full[order]
        boundary[i] = full[order[-1]]
        total[i] = int(np.count_nonzero(full == boundary[i]))
        selected[i] = int(np.count_nonzero(full[order] == boundary[i]))
        strict[i] = int(np.count_nonzero(full < boundary[i]))
    return {"local": indices, "global": bank_rows[indices], "squared_distance": distances,
            "weights": np.full((len(query), K), 1 / K, dtype=np.float64), "boundary_distance": boundary,
            "boundary_tie_total": total, "boundary_tie_selected": selected, "n_strictly_nearer": strict}


def query_checks(arrays, member, role, bank):
    """Replay both saved query graphs and all seven retrieved value assignments."""
    prefix = role + "__"
    nquery, width = len(member[role + "_rows"]), len(member["support_positions"])
    matrix = numeric_matrix(arrays, prefix + "prepared_S", (nquery, width))
    rows = int_array(arrays, prefix + "global_rows", (nquery,))
    require(np.array_equal(rows, member[role + "_rows"]) and len(set(rows)) == nquery
            and set(rows).isdisjoint(bank["rows"]), "Invalid query/bank row membership")
    cohorts = strings(arrays, prefix + "cohorts", member[role + "_cohorts"])
    require(set(cohorts).isdisjoint(bank["cohorts"]), "Query cohort occurs in bank")
    base = finite_array(arrays, prefix + "baseline_transformed", (nquery,))
    reports, indices = [], {}
    for geometry, features, bank_features in (("S", matrix, bank["matrix"]), ("B", base[:, None], bank["baseline"][:, None])):
        expected = replay_neighbors(bank_features, features, bank["rows"])
        local = expected["local"]
        shares = np.asarray([np.bincount(bank["codes"][row], minlength=len(bank["labels"])) / K for row in local])
        expected["max_cohort_share"] = shares.max(axis=1)
        expected["effective_cohorts"] = 1 / np.sum(shares ** 2, axis=1)
        expected["represented_cohorts"] = np.count_nonzero(shares, axis=1).astype(np.int64)
        for key, value in expected.items():
            saved = arrays[prefix + "neighbors_" + geometry + "__" + key]
            require(saved.dtype == value.dtype and np.array_equal(saved, value), "Neighbor replay differs: " + role + "/" + geometry + "/" + key)
        indices[geometry] = local
        reports.append({"role": role, "geometry": geometry, "n_queries": nquery,
                        "mean_max_cohort_share_equal_query": float(expected["max_cohort_share"].mean()),
                        "mean_effective_cohorts_equal_query": float(expected["effective_cohorts"].mean()),
                        "queries_with_boundary_ties": int(np.sum(expected["boundary_tie_total"] > 1)),
                        "queries_with_ties_crossing_boundary": int(np.sum(expected["boundary_tie_total"] > expected["boundary_tie_selected"]))})
    s, b = indices["S"], indices["B"]
    values = {"target": np.mean(bank["target"][s], axis=1), "mlp_pred": np.mean(bank["baseline"][s], axis=1),
              "scalar_b_target": np.mean(bank["target"][b], axis=1), "cohort_mean_target": np.mean(bank["cohort_values"][s], axis=1),
              "perm0": np.mean(bank["permuted"][0][s], axis=1), "perm1": np.mean(bank["permuted"][1][s], axis=1),
              "global_target_mean": np.full(nquery, bank["global_mean"], dtype=np.float64)}
    for kind, expected in values.items():
        require(np.array_equal(finite_array(arrays, prefix + "value__" + kind, (nquery,)), expected), "Retrieved value differs: " + role + "/" + kind)
    message = np.mean((bank["target"] - bank["baseline"])[s], axis=1)
    require(np.array_equal(finite_array(arrays, prefix + "neighbor_target_minus_mlp_pred", (nquery,)), message), "Target-minus-prediction message differs")
    return values, reports


def diagnostics_checks(arrays, record, member, seed, fold):
    """Recompute all saved bank/query diagnostic counts, quantiles and array bindings."""
    bank = record["bank_diagnostics"]
    nfit, width = len(member["fit_rows"]), len(member["support_positions"])
    labels, cohorts = arrays["bank__cohort_labels"], arrays["bank__cohorts"]
    for key, expected in (("n_fit", nfit), ("n_S", width), ("n_cohorts", len(labels)), ("k", K),
                          ("seed", int(seed)), ("fold", int(fold)), ("blas_threads", 4), ("math_dtype", "float64"),
                          ("prepared_dtype", arrays["bank__prepared_S"].dtype.str), ("alpha_grid", list(ALPHAS)),
                          ("value_scale", "Horvath transformed age")):
        require(bank[key] == expected, "Bank diagnostic differs: " + key)
    bank_keys = {key for key in arrays if key.startswith("bank__")} | {"retrieval_k", "alpha_grid"}
    require(bank["arrays_sha256"] == e8.mapping_hash({key: e8.array_hash(arrays[key]) for key in bank_keys}), "Bank array binding differs")
    require(len(bank["permutations"]) == 2, "Missing permutation diagnostics")
    target = arrays["bank__transformed_target"]
    for repeat, item in enumerate(bank["permutations"]):
        mapping = arrays[f"bank__permutation_{repeat}_source_local"]
        changed = target[mapping] != target
        require(item["repeat"] == repeat and item["seed"] == (91000 + 1000 * repeat + 1000 * int(seed) + int(fold))
                and item["fixed_indices"] == int(np.sum(mapping == np.arange(nfit)))
                and item["changed_targets"] == int(changed.sum())
                and item["identity_permutation"] == bool(np.array_equal(mapping, np.arange(nfit))), "Permutation diagnostic differs")
        close(item["changed_target_fraction"], changed.mean(), "Changed-target fraction differs")
        require(len(item["cohorts"]) == len(labels), "Permutation cohort diagnostic coverage differs")
        for label, saved in zip(labels, item["cohorts"]):
            local = np.flatnonzero(cohorts == label)
            require(saved == {"cohort": str(label), "n_rows": len(local), "fixed_indices": int(np.sum(mapping[local] == local)),
                              "changed_targets": int(changed[local].sum())}, "Permutation cohort diagnostic differs")
        if repeat == 1:
            require(item["same_map_as_perm0"] == bool(np.array_equal(mapping, arrays["bank__permutation_0_source_local"]))
                    and item["same_values_as_perm0"] == bool(np.array_equal(target[mapping], arrays["bank__permutation_0_target"])), "Between-permutation identity differs")
    for role in ("validation", "scoring"):
        prefix, saved = role + "__", record["query_diagnostics"][role]
        count = len(member[role + "_rows"])
        for key, expected in (("n_queries", count), ("n_fit", nfit), ("n_S", width), ("k", K),
                              ("prepared_dtype", arrays[prefix + "prepared_S"].dtype.str), ("math_dtype", "float64"), ("query_ages_received", False)):
            require(saved[key] == expected, "Query diagnostic differs: " + key)
        query_arrays = {key[len(prefix):]: value for key, value in arrays.items() if key.startswith(prefix)}
        require(saved["arrays_sha256"] == e8.mapping_hash({key: e8.array_hash(value) for key, value in query_arrays.items()}), "Query array binding differs")
        message = arrays[prefix + "neighbor_target_minus_mlp_pred"]
        close(saved["target_minus_mlp_message_mean"], message.mean(), "Message mean differs")
        close(saved["target_minus_mlp_message_rms"], np.sqrt(np.mean(message ** 2)), "Message RMS differs")
        require(set(saved["geometry"]) == {"S", "B"}, "Geometry diagnostic coverage differs")
        for geometry in ("S", "B"):
            gp = "neighbors_" + geometry + "__"
            ga = {key[len(gp):]: value for key, value in query_arrays.items() if key.startswith(gp)}
            diag = saved["geometry"][geometry]
            require(diag["arrays_sha256"] == e8.mapping_hash({key: e8.array_hash(value) for key, value in ga.items()})
                    and diag["n_queries"] == count and diag["k"] == K
                    and diag["distance_weighting"] == "equal selected edges; fixed32 edges per query"
                    and diag["cohort_concentration_weighting"] == "equal queries", "Geometry diagnostic binding/weighting differs")
            for key in ("squared_distance", "boundary_distance", "max_cohort_share", "effective_cohorts"):
                expected = np.quantile(ga[key], [0, .25, .5, .75, 1], method="linear")
                require(set(diag[key + "_quantiles"]) == {"minimum", "q25", "median", "q75", "maximum"}, "Wrong quantile schema")
                for name, value in zip(("minimum", "q25", "median", "q75", "maximum"), expected):
                    close(diag[key + "_quantiles"][name], value, "Geometry quantile differs")
            close(diag["mean_max_cohort_share"], ga["max_cohort_share"].mean(), "Cohort share mean differs")
            close(diag["mean_effective_cohorts"], ga["effective_cohorts"].mean(), "Effective cohort mean differs")
            require(diag["queries_with_boundary_ties"] == int(np.sum(ga["boundary_tie_total"] > 1))
                    and diag["queries_with_excluded_boundary_ties"] == int(np.sum(ga["boundary_tie_total"] > ga["boundary_tie_selected"]))
                    and diag["maximum_boundary_tie_count"] == int(ga["boundary_tie_total"].max()), "Boundary tie diagnostic differs")


def alpha_checks(arrays, context, path, row, baseline, score_predictions, baseline_predictions, member, values):
    """Recompute every validation blend, exact first-minimum choice and selected score."""
    kind = context["context_kind"]
    require(kind in KINDS and len(path) == 9
            and [integer(r["alpha_index"], "alpha index") for r in path] == list(range(9)), "Incomplete alpha path")
    nval, nscore = len(member["validation_rows"]), len(member["scoring_rows"])
    age = finite_array(arrays, "validation_age", (nval,))
    off = finite_array(arrays, "validation_base_age", (nval,))
    base_val = finite_array(arrays, "base_transformed_validation", (nval,))
    base_score = finite_array(arrays, "base_transformed_scoring", (nscore,))
    require(np.array_equal(off, inverse_age(base_val)), "Cached validation baseline differs from transformed output")
    expected = np.stack([off.copy() if alpha == 0 else inverse_age((1 - alpha) * base_val + alpha * values["validation"][kind]) for alpha in ALPHAS])
    stored = finite_array(arrays, kind + "__validation_prediction_path", (9, nval))
    require(np.array_equal(stored, expected), "Validation blend replay differs")
    metrics = np.mean(np.abs(expected - age[None, :]), axis=1)
    selected = int(np.argmin(metrics))
    ties = int(np.count_nonzero(metrics == metrics[selected]))
    require(np.array_equal(int_array(arrays, kind + "__selected_alpha_index", (1,)), [selected]), "Selected index is not first pooled-validation minimum")
    for target in (row, context):
        require(integer(target["selected_alpha_index"], "selected alpha") == selected
                and number(target["selected_alpha"], "alpha") == ALPHAS[selected]
                and integer(target["minimum_tie_count"], "ties") == ties
                and e8.boolean(target["selected_alpha_zero"], "selected off") == (selected == 0), "Wrong selected alpha metadata")
    for index, record in enumerate(path):
        require(number(record["alpha"], "alpha") == ALPHAS[index] and record["context_kind"] == kind
                and record["arm"] == ARM_BY_KIND[kind] and e8.boolean(record["selected"], "selected") == (index == selected)
                and integer(record["minimum_tie_count"], "ties") == ties, "Wrong alpha candidate metadata")
        close(record["val_mae_pooled"], metrics[index], "Validation MAE differs", 1e-12)
        close(record["val_mae_cohort"], cohort_mae(expected[index] - age, member["validation_cohorts"]), "Validation cohort MAE differs", 1e-12)
        require(record["val_prediction_sha256"] == e8.array_hash(expected[index])
                and record["retrieved_value_sha256"] == e8.array_hash(values["validation"][kind])
                and e8.boolean(record["val_prediction_exact_baseline"], "validation identity") == bool(np.array_equal(expected[index], off)), "Validation prediction identity differs")
        close(record["val_prediction_change_mae_years"], np.abs(expected[index] - off).mean(), "Validation prediction change differs", 1e-12)
        close(record["val_prediction_change_max_abs_years"], np.abs(expected[index] - off).max(), "Validation maximum change differs", 1e-12)
    before = np.asarray([baseline_predictions[sid] for sid in member["scoring_sample_ids"]], dtype=np.float64)
    require(np.array_equal(before, inverse_age(base_score)), "Original scoring baseline differs from saved transformed output")
    alpha = ALPHAS[selected]
    score = before.copy() if selected == 0 else inverse_age((1 - alpha) * base_score + alpha * values["scoring"][kind])
    published = np.asarray([score_predictions[sid] for sid in member["scoring_sample_ids"]], dtype=np.float64)
    require(np.array_equal(score, finite_array(arrays, kind + "__selected_scoring_predictions", (nscore,)))
            and np.array_equal(score, published), "Selected scoring blend replay differs")
    score_exact, val_exact = bool(np.array_equal(score, before)), bool(np.array_equal(expected[selected], off))
    for target in (row, context):
        require(target["validation_prediction_path_sha256"] == e8.array_hash(expected)
                and target["selected_scoring_predictions_sha256"] == e8.array_hash(score), "Selected output hashes differ")
        for field, value in (("val_prediction_exact_baseline", val_exact), ("score_prediction_exact_baseline", score_exact),
                             ("nonzero_alpha_exact_scoring_baseline", selected != 0 and score_exact)):
            require(e8.boolean(target[field], field) == value, "Wrong engagement flag: " + field)
        for role, prefix, base in (("validation", "val", base_val), ("scoring", "score", base_score)):
            require(target[role + "_retrieved_value_sha256"] == e8.array_hash(values[role][kind]), "Selected retrieved value digest differs")
            change = values[role][kind] - base
            close(target[prefix + "_retrieved_minus_base_mean_transformed"], change.mean(), "Retrieved mean change differs", 1e-12)
            close(target[prefix + "_retrieved_minus_base_rms_transformed"], np.sqrt(np.mean(change ** 2)), "Retrieved RMS differs", 1e-12)
    close(row["val_mae"], metrics[selected], "Selected validation MAE differs", 1e-12)
    close(row["val_mae_pooled"], metrics[selected], "Selected pooled validation MAE differs", 1e-12)
    close(row["val_mae_cohort"], path[selected]["val_mae_cohort"], "Selected cohort validation MAE differs", 1e-12)
    close(row["val_prediction_change_mae_years"], np.abs(expected[selected] - off).mean(), "Selected validation change differs", 1e-12)
    close(row["score_prediction_change_mae_years"], np.abs(score - before).mean(), "Scoring change differs", 1e-12)
    close(row["score_prediction_change_max_abs_years"], np.abs(score - before).max(), "Scoring maximum change differs", 1e-12)
    close(baseline["val_mae_pooled"], metrics[0], "Off differs from original selector", 1e-12)
    if selected == 0:
        require(score_exact and val_exact, "Selected off is not exactly cached")
    return {"context_kind": kind, "selected_alpha_index": selected, "selected_alpha": alpha,
            "minimum_tie_count": ties, "selected_off": selected == 0,
            "validation_prediction_exact_baseline": val_exact, "scoring_prediction_exact_baseline": score_exact}


def continuity_checks(run, previous_run, members, previous_members, paths, previous_paths, axes):
    """Match E8 membership, support, targets, backbone and square without CpG graph requirements."""
    current, old = rows_by_unit(members), rows_by_unit(previous_members)
    ignored = {"artifact_path", "artifact_sha256", "artifact_bytes"}
    checked = 0
    for unit in sorted(axes):
        member, before = current[unit], old[unit]
        require({key: value for key, value in member.items() if key not in ignored}
                == {key: value for key, value in before.items() if key not in ignored}, "E8 ordered membership/support/target/backbone continuity failed")
        with np.load(safe_path(Path(run) / member["artifact_path"]), allow_pickle=False) as new, \
                np.load(safe_path(Path(previous_run) / before["artifact_path"]), allow_pickle=False) as previous:
            keys = ["screen_cpgs", "screen_global_columns", "support_positions", "outside_positions", "fit_rows", "validation_rows", "scoring_rows"]
            keys += [key for key in previous.files if key.startswith("square__")]
            for key in keys:
                require(new[key].dtype == previous[key].dtype and np.array_equal(new[key], previous[key]), "E8 numeric continuity changed: " + key)
                checked += 1
    new_square = {(token(r["seed"]), token(r["fold"]), integer(r["candidate_index"], "candidate")): r for r in paths}
    old_square = {(token(r["seed"]), token(r["fold"]), integer(r["candidate_index"], "candidate")): r for r in previous_paths
                  if r["arm"] == SQUARE and (token(r["seed"]), token(r["fold"])) in axes}
    require(set(new_square) == set(old_square) and len(new_square) == len(paths), "Square path coverage changed")
    for key, before in old_square.items():
        row = new_square[key]
        require(all(row.get(k) == value for k, value in before.items())
                and all(row[k] in (None, "") for k in row.keys() - before.keys()), "Square path changed")
    return {"valid": True, "units": len(axes), "numeric_arrays_compared": checked, "legacy_square_path_rows": len(new_square),
            "historical_CpG_graphs_required": False}


def parent_unit_checks(arrays, member, parent_root, parent_member, parent_discovery):
    """Compare only original E13 inputs/baseline arrays, without parsing its candidate performance."""
    ignored = {"artifact_path", "artifact_sha256", "artifact_bytes"}
    require({key: value for key, value in member.items() if key not in ignored}
            == {key: value for key, value in parent_member.items() if key not in ignored}, "Parent membership/backbone differs")
    with np.load(safe_path(Path(parent_root) / parent_member["artifact_path"]), allow_pickle=False) as previous:
        for role in ("fit", "validation", "scoring"):
            matrix = arrays["prepared_S_" + role]
            require(e8.array_hash(np.asarray(matrix, dtype=np.float64)) == parent_discovery["baseline_input_sha256"][role]
                    and e8.array_hash(np.asarray(matrix, dtype=np.float32)) == parent_discovery["baseline_input_float32_sha256"][role], "Parent S input identity differs")
            key = "base_transformed_" + role
            require(arrays[key].dtype == previous[key].dtype and np.array_equal(arrays[key], previous[key]), "Parent transformed baseline differs")
    require(e8.array_hash(arrays["fit_transformed_target"]) == parent_discovery["target_fit_sha256"], "Parent fitting target differs")
    return {"valid": True, "roles": 3, "only_baseline_arrays_and_memberships_parsed": True}


def backbone_checks(arrays, record, member, baseline):
    """Recompute the selected parameter hash from saved numeric state tensors."""
    names, parameters = arrays["backbone__names"], arrays["backbone__parameter_names"]
    require(names.dtype.kind == parameters.dtype.kind == "U" and names.ndim == parameters.ndim == 1
            and len(set(names)) == len(names) and len(set(parameters)) == len(parameters)
            and set(parameters).issubset(names), "Invalid saved backbone names")
    expected = {f"backbone__tensor_{i:03d}" for i in range(len(names))}
    require({key for key in arrays if key.startswith("backbone__tensor_")} == expected, "Missing/extra backbone tensors")
    state = dict(zip(names.tolist(), [arrays[f"backbone__tensor_{i:03d}"] for i in range(len(names))]))
    require(all(value.dtype.kind in "iuf" and np.isfinite(value).all() for value in state.values()), "Invalid backbone tensor")
    actual = e8.mapping_hash({name: e8.array_hash(state[name]) for name in parameters})
    require(actual == member["backbone_sha256"] == record["backbone_before_inference_sha256"]
            == record["backbone_after_inference_sha256"], "Frozen backbone parameter identity differs")
    require(sum(state[name].size for name in parameters) == integer(baseline["n_params"], "baseline params"), "Backbone parameter count differs")
    require(e8.boolean(record["selected_state_saved_as_numeric_arrays"], "saved state")
            and e8.boolean(record["all_alpha_choices_before_selected_scoring"], "selection ordering"), "Missing frozen-inference certificates")
    return actual


def inverse_age(values):
    """Replay the frozen inverse Horvath transform without importing model code."""
    values = np.asarray(values, dtype=np.float64)
    return np.where(values <= 0, 21.0 * np.exp(values) - 1.0, values * 21.0 + 20.0)


def cohort_mae(errors, cohorts):
    """Compute equal-cohort MAE on one aligned role."""
    cohorts = np.asarray(cohorts)
    return float(np.mean([np.mean(np.abs(errors[cohorts == value])) for value in np.unique(cohorts)]))


def artifact_checks(run, parent_root, parent_report, members, contexts, paths, alpha_paths, discovery, units, predictions, axes):
    """Replay complete saved retrieval artifacts and independently verify all choices."""
    mi, ci, di, ui = (rows_by_unit(members), rows_by_unit(contexts, ("context_kind",)), rows_by_unit(discovery), rows_by_unit(units, ("arm",)))
    require(set(mi) == set(di) == axes
            and set(ci) == {(s, f, kind) for s, f in axes for kind in (*KINDS, "square")}
            and set(ui) == {(s, f, arm) for s, f in axes for arm in ARMS}, "Incomplete artifact axes")
    require(len(paths) == len(axes) * 10 and len(alpha_paths) == len(axes) * 63, "Incomplete candidate path coverage")
    parent_members = rows_by_unit(jsonl_rows(Path(parent_root) / "memberships.jsonl"))
    parent_discoveries = rows_by_unit(jsonl_rows(Path(parent_root) / "discovery.jsonl"))
    require(set(parent_members) == set(parent_discoveries) == {(str(s), str(f)) for s in range(3) for f in range(5)}, "Parent membership coverage differs")
    bindings, queries, engagement = {}, [], []
    for seed, fold in sorted(axes):
        member, record = mi[seed, fold], di[seed, fold]
        cs = {kind: ci[seed, fold, kind] for kind in (*KINDS, "square")}
        rows = [ui[seed, fold, arm] for arm in ARMS]
        pred = [row for row in predictions if (token(row["seed"]), token(row["fold"])) == (seed, fold)]
        square_path = [row for row in paths if (token(row["seed"]), token(row["fold"])) == (seed, fold)]
        candidates = [row for row in alpha_paths if (token(row["seed"]), token(row["fold"])) == (seed, fold)]
        require(len(square_path) == 10 and all(row["arm"] == SQUARE and row["context_kind"] == "square" for row in square_path)
                and len(candidates) == 63 and {row["arm"] for row in candidates} == set(ARM_BY_KIND.values()), "Wrong unit candidate coverage")
        relative = f"artifacts/unit_s{seed}_f{fold}.npz"
        artifact = safe_path(Path(run) / relative)
        actual, size = sha(artifact), artifact.stat().st_size
        for bound in (member, record, *cs.values(), *rows):
            require(bound["artifact_path"] == relative and bound["artifact_sha256"] == actual
                    and integer(bound["artifact_bytes"], "artifact size") == size, "Artifact binding differs")
        with np.load(artifact, allow_pickle=False) as archive:
            require(len(archive.files) == len(set(archive.files)), "Duplicate archive fields")
            arrays = {key: archive[key] for key in archive.files}
        require(all(value.dtype.kind in "iufUS" and (value.dtype.kind not in "iuf" or np.isfinite(value).all()) for value in arrays.values()), "Unsafe or nonfinite archive value")
        support = e8.membership_checks(arrays, member, rows, pred)
        bank = bank_checks(arrays, member, seed, fold)
        require(np.array_equal(finite_array(arrays, "retrieval_alpha_grid", (9,)), ALPHAS), "Stored alpha grid differs")
        require(np.array_equal(finite_array(arrays, "fit_transformed_target", (len(member["fit_rows"]),)), bank["target"]), "Bank/fitting target differs")
        values = {}
        for role in ("fit", "validation", "scoring"):
            count = len(member[role + "_rows"])
            source_key = "bank__" if role == "fit" else role + "__"
            matrix = numeric_matrix(arrays, "prepared_S_" + role, (count, len(support)))
            require(matrix.dtype == np.float32 and matrix.dtype == arrays[source_key + "prepared_S"].dtype
                    and np.array_equal(matrix, arrays[source_key + "prepared_S"]), "Lossless prepared S copies differ")
            strings(arrays, role + "_sample_ids", member[role + "_sample_ids"])
            baseline_role = finite_array(arrays, "base_transformed_" + role, (count,))
            require(np.array_equal(baseline_role, arrays[source_key + "baseline_transformed"]), "Bank/query baseline copy differs")
            require(record["base_transformed_" + role + "_sha256"] == e8.array_hash(baseline_role)
                    and record["baseline_input_sha256"][role] == e8.array_hash(matrix.astype(np.float64))
                    and record["baseline_input_float32_sha256"][role] == e8.array_hash(matrix), "Saved baseline/input digest differs")
            if role != "fit":
                values[role], report = query_checks(arrays, member, role, bank)
                queries.extend({"seed": seed, "fold": fold, **item} for item in report)
        diagnostics_checks(arrays, record, member, seed, fold)
        parent_unit_checks(arrays, member, parent_root, parent_members[seed, fold], parent_discoveries[seed, fold])
        parent_check = record["parent_e13_continuity"]
        require(parent_check["valid"] is True and parent_check["parent_audit_sha256"] == parent_report["audited_sha256"]
                and parent_check["parent_unit_artifact_sha256"] == parent_report["input_sha256"][relative]
                and parent_check["prepared_role_hashes_matched"] == 6 and parent_check["transformed_prediction_arrays_matched"] == 3,
                "Parent continuity record differs")
        for field in ("fit_rows_sha256", "validation_rows_sha256", "scoring_rows_sha256", "screen_sha256", "cpg_sha256_S", "cpg_sha256_O",
                      "target_mean", "target_sd", "backbone_sha256", "base_best_epoch"):
            require(record[field] == member[field], "Discovery/member identity differs: " + field)
        require(record["target_fit_sha256"] == e8.array_hash(bank["target"])
                and integer(record["new_alpha_path_rows"], "alpha rows") == 63 and integer(record["legacy_ridge_path_rows"], "square rows") == 10
                and record["prepared_S_saved_losslessly"] is True, "Target/coverage/lossless-input certificate differs")
        baseline = ui[seed, fold, BASELINE]
        backbone_checks(arrays, record, member, baseline)
        require(record["initial_state_sha256"] == baseline["initial_state_sha256"], "Initial backbone identity differs")
        pred_index = {arm: {r["SampleID"]: number(r["pred"], "prediction") for r in pred if r["arm"] == arm} for arm in ARMS}
        e8.ridge_checks(arrays, cs["square"], square_path, ui[seed, fold, SQUARE], baseline, pred_index[SQUARE], pred_index[BASELINE], len(support))
        for kind in KINDS:
            arm, context = ARM_BY_KIND[kind], cs[kind]
            row = ui[seed, fold, arm]
            path = sorted([r for r in candidates if r["context_kind"] == kind], key=lambda r: integer(r["alpha_index"], "alpha"))
            selected = alpha_checks(arrays, context, path, row, baseline, pred_index[arm], pred_index[BASELINE], member, values)
            for field, expected in (("n_inputs", len(support)), ("source_dim", len(support)), ("retrieval_k", K), ("bank_size", len(member["fit_rows"])),
                                    ("n_params", integer(baseline["n_params"], "parameters")), ("backbone_n_params", integer(baseline["n_params"], "parameters")),
                                    ("trainable_backbone_params", 0), ("n_age_residual_correction_parameters", 0), ("q", 0)):
                require(integer(row[field], field) == expected, "Retrieval capacity differs: " + field)
            require(row["backbone_sha256"] == member["backbone_sha256"]
                    and integer(row["base_best_epoch"], "epoch") == integer(baseline["best_epoch"], "epoch")
                    and integer(row["base_epochs_run"], "epochs") == integer(baseline["epochs_run"], "epochs"), "Retrieval backbone selector differs")
            engagement.append({"seed": seed, "fold": fold, "arm": arm, **selected})
        bindings[relative] = actual
    return {"artifacts": bindings, "query_diagnostics": queries, "engagement": engagement,
            "limits": {"neighbors_permutations_values_validation_and_selected_scoring_independently_replayed": True,
                       "upstream_preparation_and_neural_training_independently_reproduced": False,
                       "source_and_continuity_provide_separate_upstream_evidence": True,
                       "no_historical_CpG_graph_continuity_required": True}}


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
    """Apply exactly seven fixed comparisons on all three seeds; never select from a smoke."""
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


def residual_accounting(predictions):
    """Compute descriptive exact cohort accounting; this never participates in the screen."""
    errors, labels = {}, {}
    for row in predictions:
        unit = (token(row["seed"]), token(row["fold"]))
        labels.setdefault(unit, set()).add(row["cohort"])
        errors.setdefault((*unit, row["arm"], row["cohort"]), []).append(number(row["pred"], "prediction") - number(row["age"], "age"))
    output = []
    for (seed, fold, arm, cohort), residuals in sorted(errors.items()):
        center = statistics.fmean(residuals)
        mae = statistics.fmean(abs(value) for value in residuals)
        centered = statistics.fmean(abs(value - center) for value in residuals)
        weight = 1 / len(labels[seed, fold]) / len(labels)
        output.append({"seed": seed, "fold": fold, "arm": arm, "cohort": cohort, "n_samples": len(residuals),
                       "mae": mae, "mean_centered_mae": centered, "additive_remainder": mae - centered,
                       "absolute_cohort_mean_residual": abs(center), "overall_equal_unit_cohort_weight": weight})
    return output


def execute(opts):
    """Audit only successfully completed and independently bound saved artifacts."""
    auditor_paths = [Path(__file__), E10_AUDITOR, E8_AUDITOR,
                     e8.HELPERS / "analyze_run.py", e8.HELPERS / "audit_e4.py"]
    auditor_hashes = {str(path): sha(path) for path in auditor_paths}
    output, run = safe_path(opts.output_dir), safe_path(opts.run)
    require(not output.exists() and output != run and run not in output.parents, "Audit output must be a new path outside the run")
    config, axes, evidence = provenance(opts)
    parent_report = parent_evidence(opts, config)
    e4_manifest, previous_audit = e8.reference_evidence(opts), e8_evidence(opts)
    for name, expected in previous_audit["provenance"]["source_sha256"].items():
        require(evidence["source_sha256"].get(name) == expected, "Inherited E8 dependency differs: " + name)
    hashes = {name: sha(run / name) for name in RUN_FILES}
    require(hashes["config.json"] == evidence["config_sha256"], "Config changed after completion gate")
    tables = tuple(csv_rows(run / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    metrics, recomputed, _ = e8.audit_metrics(config, tables)
    require(metrics["valid"] and len(tables[0]) == config["prediction_rows"], "Incomplete metrics or prediction coverage")
    members, contexts, discovery = (jsonl_rows(run / name) for name in ("memberships.jsonl", "contexts.jsonl", "discovery.jsonl"))
    paths, alpha_paths = csv_rows(run / "ridge_path.csv"), csv_rows(run / "alpha_path.csv")
    require(len(paths) == config["ridge_path_rows"] and len(alpha_paths) == config["alpha_path_rows"], "Path completion markers differ")
    saved = artifact_checks(run, opts.e13_run, parent_report, members, contexts, paths, alpha_paths, discovery, tables[1], tables[0], axes)
    historical = tuple(csv_rows(Path(opts.e8_run) / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    e4_tables = tuple(csv_rows(Path(opts.e4_run) / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    e4_parity, parity = e8.extended_parity(tables, e4_tables), historical_parity(tables, historical)
    continuity = continuity_checks(run, opts.e8_run, members, jsonl_rows(Path(opts.e8_run) / "memberships.jsonl"),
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
        require(sha(Path(opts.e4_run) / name) == expected, "E4 artifact changed during audit")
    for name, expected in evidence["source_sha256"].items():
        require(sha(Path(opts.source_root) / name) == expected, "Source changed during audit")
    require(sha(opts.launcher_status) == evidence["launcher_status_sha256"] and sha(opts.source_manifest) == evidence["source_manifest_sha256"]
            and sha(opts.launcher_source) == evidence["launcher_sha256"] and sha(HERE / "PLAN.md") == PLAN_SHA
            and sha(opts.e8_audit) == E8_AUDIT_SHA, "Provenance changed during audit")
    for name, expected in parent_report["input_sha256"].items():
        require(sha(Path(opts.e13_run) / name) == expected, "E13 parent artifact changed during audit")
    require(sha(opts.e13_audit) == opts.e13_audit_sha256, "Parent audit changed during audit")
    for path, expected in auditor_hashes.items():
        require(sha(path) == expected, "Auditor dependency changed during audit")
    result = {"valid": True, "scope": opts.scope, "run": str(run), "note": NOTE,
              "arm_units": len(tables[1]), "prediction_rows": len(tables[0]), "ridge_path_rows": len(paths), "alpha_path_rows": len(alpha_paths),
              "input_sha256": {**hashes, **saved["artifacts"]}, "provenance": evidence,
              "auditor_sha256": auditor_hashes[str(Path(__file__))], "auditor_dependency_sha256": auditor_hashes,
              "historical_E8_audit_sha256": E8_AUDIT_SHA, "metrics": metrics, "E4_references": e4_parity,
              "E8_references": parity, "continuity": continuity, "artifact_limits": saved["limits"],
              "fixed_screen_evaluated": opts.scope == "full",
              "E13_parent_audit_sha256": parent_report["audited_sha256"],
              "E13_parent_recorded_root": parent_report["run"],
              "E13_parent_runtime_root": parent_report["run_time_parent_root"],
              "E13_parent_audited_root": parent_report["audited_parent_root"],
              "execution_budget_limit": "Individual launcher duration checked; cumulative 2400-second smoke/full/retry cap requires the launcher's separate shared-budget evidence."}
    output.mkdir(parents=True)
    for name, rows in (("recomputed_units.csv", recomputed), ("paired_effects.csv", effects), ("paired_unit_differences.csv", differences),
                       ("cohort_contributions.csv", contributions), ("query_diagnostics.csv", saved["query_diagnostics"]),
                       ("retrieval_engagement.csv", saved["engagement"]),
                       ("decision_screen.csv", decisions),
                       ("cohort_residual_accounting.csv", residual_accounting(tables[0]) if opts.scope == "full" else [])):
        if rows:
            write_csv(output / name, rows)
    # This is the completion marker: no success JSON exists if any CSV fails.
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with (output / "audit.json").open("x") as handle:
        handle.write(serialized)
    print(json.dumps({"valid": True, "arm_units": len(tables[1]), "prediction_rows": len(tables[0]),
                      "alpha_path_rows": len(alpha_paths), "output_dir": str(output)}))
    return result


def main(argv=None):
    """Accept explicit provenance pins and write only a new audit directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--scope", choices=("smoke", "full"), default="full")
    for name in ("launcher-status", "source-manifest", "source-root", "launcher-source", "e4-run", "e4-manifest", "e4-audit", "e8-run", "e8-audit", "e13-run", "e13-audit", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("launcher-status-sha256", "source-manifest-sha256", "expected-script-sha256", "e13-audit-sha256"):
        parser.add_argument("--" + name, required=True)
    try:
        execute(parser.parse_args(argv))
    except (AuditError, OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        print(json.dumps({"valid": False, "error": str(error)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
