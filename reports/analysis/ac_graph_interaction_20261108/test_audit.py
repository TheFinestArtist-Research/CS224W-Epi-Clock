"""Generated-only checks for the E8 completed-result auditor; no model imports."""
import copy
import contextlib
import csv
import gzip
import io
import json
from pathlib import Path
import statistics
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import audit as a


def graph_fixture():
    """Make three distinct simple bipartite graphs with exactly matched degrees."""
    support = np.arange(16, dtype=np.int64)
    sources = np.arange(16, 48, dtype=np.int64)
    targets = np.tile(support, 2)
    arrays, records = {}, []
    for index, kind in enumerate(("real", "rew0", "rew1")):
        edges = np.column_stack((sources, np.roll(targets, index * 2)))
        src, dst = (np.bincount(edges[:, col], minlength=2000) for col in (0, 1))
        arrays.update({"edges_" + kind: edges, "source_degree_" + kind: src, "target_degree_" + kind: dst})
        records.append({"graph_kind": kind, "edge_count": len(edges), "distinct_pairs": len(edges),
                        "duplicate_fraction": 0, "isolated_anchors": 0, "source_usage_preserved": True,
                        "target_degree_preserved": True, "real_edge_overlap_frac": 1 if index == 0 else 0,
                        "rew0_rew1_overlap_frac": 0, "swaps_tried": 0 if index == 0 else 320,
                        "swaps_accepted": 0 if index == 0 else 16,
                        "rewire_seed": -1 if index == 0 else (70000 if index == 1 else 80000),
                        "edges_sha256": a.array_hash(edges), "source_degree_sha256": a.array_hash(src),
                        "target_degree_sha256": a.array_hash(dst)})
    return arrays, records, support


def ridge_fixture(kind="out_resid_product", selected=0):
    """Construct an exactly known coefficient path without solving or fitting a model."""
    n = 16
    beta = np.zeros((10, n), dtype=np.float64)
    if selected:
        beta[selected, 0] = 0.25
    arrays = {kind + "__coefficient_path": beta,
              kind + "__selected_coefficients": beta[selected].copy()}
    context = {"context_kind": kind, "selected_candidate_index": selected,
               "coefficient_path_sha256": a.array_hash(beta),
               "selected_coefficients_sha256": a.array_hash(beta[selected])}
    path = []
    for i, lam in enumerate(a.LAMBDAS):
        norm = float(np.linalg.norm(beta[i]))
        penalty = 0 if lam is None else lam * norm * norm / 2
        path.append({"candidate_index": i, "candidate": "off" if i == 0 else f"ridge_{lam:g}",
                     "ridge_lambda": lam, "fit_data_loss": 0.5, "fit_penalty": penalty,
                     "fit_objective": 0.5 + penalty, "stationarity_max_abs": None if i == 0 else 0.0,
                     "stationarity_relative_l2": None if i == 0 else 0.0,
                     "val_mae_pooled": 1.0 if i == selected and selected else 2.0,
                     "coefficient_l2": norm, "fit_correction_rms": norm, "val_correction_rms": norm,
                     "gram_min_eigenvalue": 0.0, "gram_max_eigenvalue": 2.0,
                     "residual_fit_mean": 0.5, "selected": i == selected})
    row = dict(path[selected], ridge_candidate_index=selected, correction_enabled=selected != 0,
               val_mae=path[selected]["val_mae_pooled"], val_mae_cohort=2.0,
               score_correction_rms=0.0 if not selected else 0.25,
               val_prediction_change_mae_years=0.0 if not selected else 1.0,
               score_prediction_change_mae_years=0.0 if not selected else 1.0,
               score_prediction_change_max_abs_years=0.0 if not selected else 1.0)
    baseline = {"val_mae_pooled": 2.0}
    baseline_predictions = {"one": 20.0, "two": 30.0}
    predictions = {key: value + (1 if selected else 0) for key, value in baseline_predictions.items()}
    return arrays, context, path, row, baseline, predictions, baseline_predictions, n


def transform_fixture(kind="out_resid_product"):
    """Build finite saved scales, projection parameters and measured-correlation metadata."""
    n = 16
    values = {"column_center": np.zeros(n), "column_raw_sd": np.ones(n), "column_scale": np.ones(n),
              "column_constant": np.zeros(n, dtype=np.uint8), "column_floored": np.zeros(n, dtype=np.uint8)}
    projected = "resid_product" in kind
    if projected:
        values.update({name: np.zeros(n) for name in ("product_center", "square_center", "projection_slope", "projection_intercept")})
    arrays = {kind + "__" + name: value for name, value in values.items()}
    context = {"context_kind": kind, "source_dim": n, "projection": "own_intercept_and_square" if projected else "none",
               "constant_columns": 0, "floored_columns": 0, "fit_score_max_abs_mean": 0.0,
               "transform_sha256": a.mapping_hash({name: a.array_hash(value) for name, value in values.items()}),
               "fit_features_sha256": "a" * 64}
    if projected:
        context.update(projection_constant_square_columns=0, projection_valid_correlation_columns=n,
                       projection_max_abs_square_corr=0.0, projection_max_abs_residual_mean=0.0)
    if "product" in kind:
        arrays[kind + "__raw_product_square_corr"] = np.full(n, 0.5)
        arrays[kind + "__raw_product_square_corr_valid"] = np.ones(n, dtype=np.uint8)
        context.update(raw_product_square_valid_columns=n, raw_product_square_mean_abs_corr=0.5)
    return arrays, context, n


def metric_fixture():
    """Create all195 arm-units with deliberately unequal cohort/sample weights."""
    predictions, units, summaries = [], [], []
    for seed in range(3):
        for fold in range(5):
            for index, arm in enumerate(a.ARMS):
                shift = index / 100 + seed / 10 + fold / 1000
                errors = [1 + shift, 1 + shift, 4 + shift]
                predictions.extend({"seed": seed, "fold": fold, "arm": arm, "SampleID": str(i),
                                    "cohort": "small" if i == 2 else "large", "age": 20 + i, "pred": 20 + i + error}
                                   for i, error in enumerate(errors))
                units.append({"seed": seed, "fold": fold, "arm": arm, "score_mae": 2 + shift,
                              "score_mae_cohort": 2.5 + shift, "n_score": 3, "n_score_cohorts": 2})
    for arm in a.ARMS:
        rows = [row for row in units if row["arm"] == arm]
        row = {"arm": arm, "n_units": 15}
        for metric in ("score_mae", "score_mae_cohort"):
            values = [r[metric] for r in rows]
            row.update({metric + "_mean": statistics.fmean(values), metric + "_std": statistics.stdev(values)})
        summaries.append(row)
    return {"arms": list(a.ARMS), "seeds": [0, 1, 2], "folds": list(range(5))}, (predictions, units, summaries)


def paired_fixture(units):
    """Create the frozen48 candidate comparisons from generated unit records."""
    lookup = {(r["arm"], str(r["seed"]), str(r["fold"])): r for r in units}
    keys = sorted({(str(r["seed"]), str(r["fold"])) for r in units})
    seeds = sorted({unit[0] for unit in keys})
    rows = []
    for candidate in ("mlp_S_ridge_neigh_resid_product__sel_pooled", "mlp_S_ridge_neigh_product__sel_pooled"):
        for reference in a.ARMS:
            if candidate == reference:
                continue
            for scale in ("score_mae_cohort", "score_mae"):
                values = [lookup[candidate, *u][scale] - lookup[reference, *u][scale] for u in keys]
                means = [statistics.fmean(value for u, value in zip(keys, values) if u[0] == seed) for seed in seeds]
                rows.append({"arm": candidate, "reference": reference, "scale": scale, "n_units": len(keys),
                             "mean_diff": statistics.fmean(values), "median_diff": statistics.median(values),
                             "sd_diff": statistics.stdev(values) if len(values) > 1 else None, "units_arm_better": sum(v < 0 for v in values),
                             "units_exact_tie": sum(v == 0 for v in values), "sd_across_seed_means": statistics.stdev(means) if len(means) > 1 else None,
                             **{f"seed_{seed}_mean_diff": mean for seed, mean in zip(seeds, means)}})
    return rows


def saved_unit_fixture(root):
    """Save one complete generated unit, including all graphs and eight numeric blocks."""
    config, tables = metric_fixture()
    pred, units = ([row for row in rows if row["seed"] == row["fold"] == 0] for rows in tables[:2])
    baseline_arm = "mlp_S__sel_pooled"
    baseline_predictions = {r["SampleID"]: r["pred"] for r in pred if r["arm"] == baseline_arm}
    for row in pred:
        if row["arm"] not in a.REFERENCES:
            row["pred"] = baseline_predictions[row["SampleID"]]
    graph_arrays, graphs, support = graph_fixture()
    names = np.array([f"cg{i:05d}" for i in range(2000)])
    outside = np.arange(16, 2000, dtype=np.int64)
    arrays = {**graph_arrays, "screen_cpgs": names, "screen_global_columns": np.arange(2000, dtype=np.int64),
              "support_positions": support, "outside_positions": outside}
    member = {"seed": 0, "fold": 0, "screen_cpgs": names.tolist(), "n_screen": 2000,
              "screen_sha256": a.ordered_hash(names), "target_mean": 1.0, "target_sd": 0.5,
              "backbone_sha256": "b" * 64, "base_best_epoch": -1}
    for key in ("screen_global_columns", "support_positions", "outside_positions"):
        member[key] = arrays[key].tolist()
    for label, positions in (("S", support), ("O", outside)):
        member["cpg_sha256_" + label] = a.hashlib.sha256("\n".join(names[positions]).encode()).hexdigest()[:16]
    role_rows = {"fit": np.arange(4, dtype=np.int64), "validation": np.arange(4, 6, dtype=np.int64),
                 "scoring": np.arange(6, 9, dtype=np.int64)}
    for role, rows in role_rows.items():
        arrays[role + "_rows"] = rows
        member.update({role + "_rows": rows.tolist(), role + "_rows_sha256": a.array_hash(rows),
                       role + "_sample_ids": [str(i) for i in range(3)] if role == "scoring" else [role + str(i) for i in rows],
                       role + "_cohorts": ["large", "large", "small"] if role == "scoring" else [role] * len(rows)})
    common = {"n_fit": 4, "n_val": 2, "n_score": 3, "n_val_cohorts": 1, "n_score_cohorts": 2,
              "n_S": 16, "n_O": 1984, "cpg_sha256_S": member["cpg_sha256_S"],
              "cpg_sha256_O": member["cpg_sha256_O"], "screen_sha256": member["screen_sha256"]}
    for row in units:
        row.update(common, val_mae_pooled=2.0, n_params=100, n_inputs=16, best_epoch=-1, epochs_run=2)
    contexts, paths = [], []
    for name, kind in a.HEADS:
        transform, context, _ = transform_fixture(kind)
        coefficient, selected_context, path, selected, _, _, _, _ = ridge_fixture(kind)
        arrays.update(transform)
        arrays.update(coefficient)
        context.update(selected_context, seed=0, fold=0)
        contexts.append(context)
        arm = name + "__sel_pooled"
        for row in path:
            row.update(seed=0, fold=0, arm=arm, context_kind=kind)
        paths.extend(path)
        row = next(r for r in units if r["arm"] == arm)
        row.update(selected)
        row.update(context)
        graph_kind = "none" if kind == "square" else "rew0" if kind.endswith("rew0") else "rew1" if kind.endswith("rew1") else "real"
        row.update(base_model=name, trajectory="fixed_mlp_S_plus_ridge", selector="sel_pooled", numerical_repeat=0,
                   backbone_arm=baseline_arm, backbone_sha256=member["backbone_sha256"], trainable_backbone_params=0,
                   q=0, basis_sha256="none", n_correction_features=16, n_params=116, backbone_n_params=100, base_best_epoch=-1, base_epochs_run=2,
                   graph_kind=graph_kind, edges_sha256="none" if graph_kind == "none" else a.array_hash(arrays["edges_" + graph_kind]),
                   score_mae=2.03, score_mae_cohort=2.53)
    for row in graphs:
        row.update(seed=0, fold=0)
    relative = "artifacts/unit_s0_f0.npz"
    destination = root / relative
    destination.parent.mkdir()
    np.savez_compressed(destination, **arrays)
    for row in [member, *graphs, *contexts, *units]:
        row.update(artifact_path=relative, artifact_sha256=a.sha(destination), artifact_bytes=destination.stat().st_size)
    for row in units:
        for field in ("mseed", "numerical_repeat", "val_mae_cohort", "best_alpha_index", "alpha", "n_nonzero",
                      "chosen_rel_gap", "chosen_iters", "path_not_converged", "path_max_rel_gap", "val_mse_transformed",
                      "best_epoch_pooled", "best_epoch_cohort", "val_mae", "q", "source_dim"):
            row.setdefault(field, 0)
        for field in ("chosen_converged", "index_changed_vs_mse", "epoch_changed"):
            row.setdefault(field, False)
        for field in ("base_model", "trajectory", "selector", "context_kind", "basis_sha256", "transform_sha256"):
            row.setdefault(field, "none")
    return [member], graphs, contexts, paths, units, pred


def save_table(path, rows):
    """Write generated records with a union header, matching the runner's wide CSVs."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class AuditTests(unittest.TestCase):
    """Check narrowly scoped scientific and completion invariants on generated records."""

    def test_graph_success_and_corruptions(self):
        """Reject duplicate, nonbipartite, wrong-degree and ineffective controls."""
        arrays, rows, support = graph_fixture()
        self.assertEqual(len(a.graph_checks(arrays, rows, support, "0", "0")), 3)
        for defect in ("duplicate", "inside_source", "degree", "overlap", "no_swaps", "same_rewire"):
            with self.subTest(defect=defect):
                aa, rr = copy.deepcopy((arrays, rows))
                if defect == "duplicate":
                    aa["edges_rew0"][1] = aa["edges_rew0"][0]
                elif defect == "inside_source":
                    aa["edges_real"][0, 0] = 0
                elif defect == "degree":
                    aa["source_degree_real"][16] += 1
                elif defect == "overlap":
                    rr[1]["real_edge_overlap_frac"] = 0.5
                elif defect == "no_swaps":
                    rr[1]["swaps_accepted"] = 0
                else:
                    aa["edges_rew1"] = aa["edges_rew0"].copy()
                    rr[2]["edges_sha256"] = a.array_hash(aa["edges_rew1"])
                with self.assertRaises(a.AuditError):
                    a.graph_checks(aa, rr, support, "0", "0")

    def test_ridge_off_and_enabled(self):
        """Accept exact off and nonzero selected paths with the defined penalty scale."""
        for index in (0, 5):
            with self.subTest(index=index):
                result = a.ridge_checks(*ridge_fixture(selected=index))
                self.assertEqual(result["enabled"], index != 0)

    def test_ridge_corruptions(self):
        """Reject wrong ties, penalties, certificates, coefficients and off predictions."""
        for defect in ("off_tie", "penalty", "stationarity", "selected_certificate", "coefficient", "off_prediction", "missing_grid"):
            with self.subTest(defect=defect):
                data = list(ridge_fixture())
                arrays, context, path, row, baseline, predictions, previous, n = data
                if defect == "off_tie":
                    path[0]["selected"], path[1]["selected"] = False, True
                elif defect == "penalty":
                    path[1]["fit_penalty"] = 1
                elif defect == "stationarity":
                    path[1]["stationarity_relative_l2"] = float("nan")
                elif defect == "selected_certificate":
                    row["stationarity_relative_l2"] = 0
                elif defect == "coefficient":
                    arrays[context["context_kind"] + "__selected_coefficients"][0] = 1
                elif defect == "off_prediction":
                    predictions["one"] += 1
                else:
                    path.pop()
                with self.assertRaises(a.AuditError):
                    a.ridge_checks(*data)

    def test_transform_corruptions(self):
        """Check projection centering, explicit constant flags and defined correlations."""
        for kind in ("out_linear", "out_product", "out_resid_product", "square"):
            a.transform_checks(*transform_fixture(kind))
        for defect in ("intercept", "scale", "flags", "hash", "correlation", "finite"):
            with self.subTest(defect=defect):
                arrays, context, n = transform_fixture()
                prefix = "out_resid_product__"
                if defect == "intercept":
                    arrays[prefix + "projection_intercept"][0] = 1
                elif defect == "scale":
                    arrays[prefix + "column_scale"][0] = 0
                elif defect == "flags":
                    arrays[prefix + "column_constant"][0] = 1
                elif defect == "hash":
                    context["transform_sha256"] = "b" * 64
                elif defect == "correlation":
                    context["raw_product_square_mean_abs_corr"] = 0.4
                else:
                    arrays[prefix + "column_center"][0] = float("inf")
                with self.assertRaises(a.AuditError):
                    a.transform_checks(arrays, context, n)

    def test_full_coverage_metrics_and_pairs(self):
        """Keep equal-cohort and equal-unit arithmetic distinct from pooled sample MAE."""
        config, tables = metric_fixture()
        report, recomputed, _ = a.audit_metrics(config, tables)
        self.assertEqual(report["validated_arm_units"], 195)
        self.assertAlmostEqual(recomputed[0]["score_mae_cohort"] - recomputed[0]["score_mae"], 0.5)
        effects, differences = a.paired_checks(recomputed, paired_fixture(tables[1]))
        self.assertEqual(len(effects), 192)
        self.assertEqual(len(differences), 720)
        contributions = a.cohort_contributions(tables[0])
        for effect in effects:
            if effect["scope"] == "all" and effect["metric"] == "score_mae_cohort":
                total = sum(row["overall_mean_unit_contribution"] for row in contributions
                            if row["candidate"] == effect["candidate"] and row["reference"] == effect["reference"])
                self.assertAlmostEqual(total, effect["mean_difference"])
        for defect in ("missing_arm_unit", "duplicate", "nonfinite", "cohort", "metric"):
            with self.subTest(defect=defect):
                broken = copy.deepcopy(tables)
                if defect == "missing_arm_unit":
                    broken[1].pop()
                elif defect == "duplicate":
                    broken[0].append(broken[0][0].copy())
                elif defect == "nonfinite":
                    broken[0][0]["pred"] = float("nan")
                elif defect == "cohort":
                    broken[0][3]["cohort"] = "wrong"
                else:
                    broken[1][0]["score_mae_cohort"] = broken[1][0]["score_mae"]
                with self.assertRaises(a.AuditError):
                    a.audit_metrics(config, broken)
        rows = paired_fixture(tables[1])
        rows[0]["seed_0_mean_diff"] += 1
        with self.assertRaises(a.AuditError):
            a.paired_checks(recomputed, rows)

    def test_completion_gate_precedes_scores(self):
        """Incomplete config or failed launcher must stop before opening predictions."""
        with tempfile.TemporaryDirectory(prefix="e8_audit_test_") as temporary:
            root = Path(temporary)
            run = root / "run"
            run.mkdir()
            config = run / "config.json"
            status = root / "status.json"
            opts = SimpleNamespace(run=run, output_dir=root / "audit", launcher_status=status)
            config.write_text(json.dumps({"status": "running"}))
            with patch.object(a, "csv_rows", side_effect=AssertionError("Score file opened")):
                with self.assertRaisesRegex(a.AuditError, "incomplete"):
                    a.execute(opts)
            config.write_text(json.dumps({"status": "complete"}))
            status.write_text(json.dumps({"state": "failed", "returncode": 1, "timed_out": False}))
            opts.launcher_status_sha256 = a.sha(status)
            with patch.object(a, "csv_rows", side_effect=AssertionError("Score file opened")):
                with self.assertRaisesRegex(a.AuditError, "Launcher"):
                    a.execute(opts)

    def test_saved_artifact_roundtrip(self):
        """Read numeric NPZ artifacts and reject changed membership or content bindings."""
        with tempfile.TemporaryDirectory(prefix="e8_arrays_") as temporary:
            root = Path(temporary)
            data = saved_unit_fixture(root)
            report = a.artifact_checks(root, *data, {("0", "0")})
            self.assertEqual(len(report["corrections"]), 8)
            self.assertEqual(len(report["graph_diagnostics"]), 3)
            for defect in ("binding", "membership", "path", "backbone"):
                with self.subTest(defect=defect):
                    broken = copy.deepcopy(data)
                    if defect == "binding":
                        broken[0][0]["artifact_sha256"] = "c" * 64
                    elif defect == "membership":
                        broken[0][0]["scoring_cohorts"][0] = "wrong"
                    elif defect == "path":
                        broken[3].pop()
                    else:
                        broken[4][-1]["base_best_epoch"] = 0
                    with self.assertRaises(a.AuditError):
                        a.artifact_checks(root, *broken, {("0", "0")})

    def test_completed_pipeline_generated_only(self):
        """Exercise completed CSV/NPZ auditing and all reports using injected provenance."""
        with tempfile.TemporaryDirectory(prefix="e8_completed_") as temporary:
            root = Path(temporary)
            run, reference = root / "run", root / "reference"
            run.mkdir()
            reference.mkdir()
            members, graphs, contexts, paths, units, predictions = saved_unit_fixture(run)
            config = {"arms": list(a.ARMS), "seeds": [0], "folds": [0], "prediction_rows": len(predictions), "ridge_path_rows": 80}
            (run / "config.json").write_text(json.dumps(config))
            summaries = [{"arm": row["arm"], "n_units": 1,
                          "score_mae_mean": row["score_mae"], "score_mae_cohort_mean": row["score_mae_cohort"],
                          "score_mae_std": None, "score_mae_cohort_std": None} for row in units]
            for name, rows in (("units.csv", units), ("predictions.csv.gz", predictions), ("summary.csv", summaries),
                               ("paired.csv", paired_fixture(units)), ("ridge_path.csv", paths)):
                save_table(run / name, rows)
            for name, rows in (("memberships.jsonl", members), ("graphs.jsonl", graphs), ("contexts.jsonl", contexts)):
                (run / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
            ref_hashes = {}
            for name in ("config.json", "units.csv", "predictions.csv.gz", "summary.csv"):
                (reference / name).write_bytes((run / name).read_bytes())
                ref_hashes[name] = a.sha(reference / name)
            status, manifest = root / "status.json", root / "manifest.json"
            status.write_text("{}")
            manifest.write_text("{}")
            evidence = {"config_sha256": a.sha(run / "config.json"), "source_sha256": {},
                        "launcher_status_sha256": a.sha(status), "source_manifest_sha256": a.sha(manifest)}
            opts = SimpleNamespace(run=run, output_dir=root / "audit", scope="smoke", e4_run=reference,
                                   launcher_status=status, source_manifest=manifest, source_root=root)
            with patch.object(a, "provenance", return_value=(config, {("0", "0")}, evidence)), \
                    patch.object(a, "reference_evidence", return_value={"input_sha256": ref_hashes}), \
                    contextlib.redirect_stdout(io.StringIO()):
                result = a.execute(opts)
            self.assertEqual(result["arm_units"], 13)
            self.assertTrue(result["references"]["valid"])
            self.assertEqual(len(a.csv_rows(opts.output_dir / "paired_effects.csv")), 96)
            self.assertEqual(len(a.csv_rows(opts.output_dir / "cohort_contributions.csv")), 48)
            wrong = copy.deepcopy(units)
            wrong[0]["n_params"] += 1
            with self.assertRaises(a.AuditError):
                a.extended_parity((predictions, wrong, summaries), (predictions, units, summaries))


if __name__ == "__main__":
    unittest.main()
