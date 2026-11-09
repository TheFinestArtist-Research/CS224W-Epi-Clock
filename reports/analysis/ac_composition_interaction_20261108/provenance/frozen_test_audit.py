"""Generated E11 artifact and adversarial tests; no model imports or data fits."""
import copy
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import audit as a


def metric_fixture():
    """Generate all195 outputs with intentionally unequal cohort and sample weights."""
    predictions, units, summaries, paired = [], [], [], []
    for seed in range(3):
        for fold in range(5):
            for index, arm in enumerate(a.ARMS):
                shift = index / 100 + seed / 10 + fold / 1000
                for i, error in enumerate((1 + shift, 1 + shift, 4 + shift)):
                    predictions.append({"seed": seed, "fold": fold, "arm": arm, "SampleID": str(i), "cohort": "small" if i == 2 else "large", "age": 20 + i, "pred": 20 + i + error})
                units.append({"seed": seed, "fold": fold, "arm": arm, "score_mae": 2 + shift, "score_mae_cohort": 2.5 + shift, "n_score": 3, "n_score_cohorts": 2})
    for arm in a.ARMS:
        rows = [r for r in units if r["arm"] == arm]
        summary = {"arm": arm, "n_units": 15}
        for metric in ("score_mae", "score_mae_cohort"):
            values = [r[metric] for r in rows]
            summary.update({metric + "_mean": statistics.fmean(values), metric + "_std": statistics.stdev(values)})
        summaries.append(summary)
    lookup = {(r["arm"], r["seed"], r["fold"]): r for r in units}
    axes = [(s, f) for s in range(3) for f in range(5)]
    comparisons = [(a.PRIMARY, reference, "primary") for reference in a.ARMS if reference != a.PRIMARY] + list(a.SECONDARIES)
    for candidate, reference, family in comparisons:
        for metric in ("score_mae", "score_mae_cohort"):
            deltas = [lookup[candidate, *unit][metric] - lookup[reference, *unit][metric] for unit in axes]
            means = [statistics.fmean(d for unit, d in zip(axes, deltas) if unit[0] == seed) for seed in range(3)]
            paired.append({"arm": candidate, "reference": reference, "family": family, "scale": metric, "n_units": 15, "mean_diff": statistics.fmean(deltas),
                           "median_diff": statistics.median(deltas), "sd_diff": statistics.stdev(deltas), "units_arm_better": sum(d < 0 for d in deltas),
                           "units_exact_tie": sum(d == 0 for d in deltas), "sd_across_seed_means": statistics.stdev(means),
                           **{f"seed_{i}_mean_diff": mean for i, mean in enumerate(means)}})
    return {"arms": list(a.ARMS), "seeds": [0, 1, 2], "folds": list(range(5))}, (predictions, units, summaries), paired


def provenance_fixture(root):
    """Create explicit harmless source/completion documents without prediction files."""
    source = root / "src"; source.mkdir()
    sources = {}
    for name in ("graph_interaction_context_ac.py", "outside_pc_context_ac.py", "selection_metric_ac.py", "cell_composition.py"):
        (source / name).write_bytes((a.e8.REPO / "src" / name).read_bytes())
        sources[name] = a.sha(source / name)
    for name in ("composition_interaction_ac.py", "composition_ridge_ac.py"):
        (source / name).write_text("# Generated provenance fixture; never executed.\n")
        sources[name] = a.sha(source / name)
    launcher = root / "gpu_job.py"; launcher.write_text("# Generated launcher fixture; never executed.\n")
    run = root / "composition_interaction_ac_generated"; run.mkdir()
    command = ["python", str(source / "composition_interaction_ac.py"), "--out-tag", "_ac_generated"]
    config = {"status": "complete", "script_sha256": sources["composition_interaction_ac.py"], "source_sha256": sources,
              "helper_sha256": sources["composition_ridge_ac.py"], "command": a.shlex.join(command), "out_tag": "_ac_generated",
              "created_at": "2026-11-08T23:00:01+00:00", "completed_at": "2026-11-08T23:00:02+00:00",
              "seeds": [0], "folds": [0], "arms": list(a.ARMS), "output_arms": list(a.ARMS), "completed_arm_units": 13,
              "ridge_path_rows": 215, "prediction_rows": 10725, "plan_sha256": a.PLAN_SHA, "e8_runner_sha256": a.E8_RUNNER_SHA,
              "k": 2000, "blas_threads": 4, "column_scale_floor": 1e-6, "ridge_grid": list(a.e8.LAMBDAS),
              "primary_arm": a.PRIMARY, "primary_selector": "sel_pooled", "neural_trajectories_per_unit": 1,
              "fraction_columns": list(a.FRACTION_COLUMNS), "quality_columns": list(a.QUALITY_COLUMNS),
              "fraction_sum_tolerance": 1e-6, "fraction_renormalization": False, "context_imputation": False,
              "product_scale": 1 / np.sqrt(5), "permutation_seed_bases": [101000, 102000],
              "pc_components": 5, "pc_relative_rank_threshold": 1e-10, "ridge_path_rows_per_unit": 215,
              "context_records_per_unit": 8, "composition_rows": 1, "context_input_sha256": a.INPUT_SHA256,
              "context_sample_ids_sha256": a.SAMPLE_ORDER_SHA, "environment": {"generated": True},
              "dependencies_sha256": a.e8.mapping_hash({k: v for k, v in sources.items() if k != "composition_interaction_ac.py"})}
    (run / "config.json").write_text(json.dumps(config))
    status = root / "status.json"
    status.write_text(json.dumps({"state": "completed", "returncode": 0, "timed_out": False, "command": command,
                                 "started_at": "2026-11-08T23:00:00+00:00", "finished_at": "2026-11-08T23:00:03+00:00",
                                 "deadline": "2026-11-09T00:00:00+00:00", "elapsed_seconds": 3.0}))
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"files": {"src/" + k: v for k, v in sources.items()}, "launcher_sha256": a.sha(launcher)}))
    return SimpleNamespace(run=run, scope="smoke", launcher_status=status, launcher_status_sha256=a.sha(status),
                           source_manifest=manifest, source_manifest_sha256=a.sha(manifest), source_root=source,
                           launcher_source=launcher, expected_script_sha256=sources["composition_interaction_ac.py"])


class E11AuditTests(unittest.TestCase):
    """Reject changed context, hierarchy, weighting and completion evidence."""

    def test_complete_metrics_and_weighting(self):
        """Recompute all195 outputs and equal-cohort contributions with unequal cohort sizes."""
        config, tables, reported = metric_fixture()
        metrics, recomputed, _ = a.e8.audit_metrics(config, tables)
        self.assertTrue(metrics["valid"]); self.assertEqual(len(recomputed), 195)
        effects, differences = a.paired_checks(recomputed, reported)
        self.assertEqual(len(differences), 420)
        contributions = a.cohort_contributions(tables[0])
        for effect in effects:
            if effect["scope"] == "all" and effect["metric"] == "score_mae_cohort":
                total = sum(r["overall_mean_unit_contribution"] for r in contributions if r["candidate"] == effect["candidate"] and r["reference"] == effect["reference"])
                self.assertAlmostEqual(total, effect["mean_difference"], places=12)
        broken = copy.deepcopy(tables); broken[0].pop()
        with self.assertRaises(a.AuditError): a.e8.audit_metrics(config, broken)
        changed = copy.deepcopy(reported); changed[0]["mean_diff"] += 1
        with self.assertRaises(a.AuditError): a.paired_checks(recomputed, changed)

    def test_fixed_five_comparator_screen(self):
        """All five controls and all seeds are mandatory; legacy square is not a sixth."""
        effects = [{"candidate": a.PRIMARY, "reference": reference, "metric": metric, "seed": seed, "mean_difference": -0.1}
                   for reference in a.ARMS if reference != a.PRIMARY for metric in ("score_mae", "score_mae_cohort") for seed in ("all", "0", "1", "2")]
        for row in effects:
            if row["reference"] in (a.SQUARE, a.ARM_BY_KIND["A0"], a.ARM_BY_KIND["Ac"]): row["mean_difference"] = 1.0
        result = a.decision_screen(effects, "full")
        self.assertEqual({r["reference"] for r in result}, set(a.COMPARATORS))
        self.assertEqual(len(result), 5)
        self.assertTrue(all(r["candidate_passes_fixed_development_screen"] for r in result))
        self.assertEqual(a.decision_screen(effects, "smoke"), [])
        for reference in a.COMPARATORS:
            changed = copy.deepcopy(effects)
            next(r for r in changed if r["reference"] == reference and r["metric"] == "score_mae_cohort" and r["seed"] == "1")["mean_difference"] = 0.0
            self.assertFalse(any(r["candidate_passes_fixed_development_screen"] for r in a.decision_screen(changed, "full")))
        changed = copy.deepcopy(effects)
        next(r for r in changed if r["reference"] == a.BASELINE and r["metric"] == "score_mae" and r["seed"] == "all")["mean_difference"] = 0.01
        self.assertFalse(any(r["candidate_passes_fixed_development_screen"] for r in a.decision_screen(changed, "full")))

    def test_provenance_completion_and_drift(self):
        """Completion/source/recipe gates work before any prediction reader is called."""
        for defect in (None, "incomplete", "wrong_count", "wrong_scale", "source_drift", "wrong_command"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory(prefix="e11_audit_test_") as tmp:
                opts = provenance_fixture(Path(tmp))
                config = json.loads((opts.run / "config.json").read_text())
                if defect == "incomplete": config["status"] = "running"
                elif defect == "wrong_count": config["ridge_path_rows"] = 114
                elif defect == "wrong_scale": config["product_scale"] = 1
                elif defect == "source_drift": (opts.source_root / "composition_ridge_ac.py").write_text("# changed\n")
                elif defect == "wrong_command": config["command"] += " --new-option"
                (opts.run / "config.json").write_text(json.dumps(config))
                with patch.object(a, "csv_rows", side_effect=AssertionError("prediction read before completion")):
                    if defect is None:
                        result = a.provenance(opts); self.assertEqual(result[1], {("0", "0")})
                    else:
                        with self.assertRaises(a.AuditError): a.provenance(opts)

    def test_closed_paths_refused(self):
        """The inherited closed-file guards apply before hash/open operations."""
        for name in ("/tmp/Data/runs_with_test_metrics/anything.csv", "/tmp/results/third_party/x/train_log_test.csv", "/tmp/q_hidden.log"):
            with self.subTest(name=name), self.assertRaises(a.AuditError): a.safe_path(name)

    def test_secondary_comparisons_stay_descriptive(self):
        """Validate all four secondary rows while excluding them from primary decisions."""
        config, tables, reported = metric_fixture()
        _, recomputed, _ = a.e8.audit_metrics(config, tables)
        effects, differences = a.paired_checks(recomputed, reported)
        self.assertEqual(len(reported), 28)
        self.assertEqual(sum(row["family"] != "primary" for row in reported), 4)
        before = a.decision_screen(effects, "full")
        altered = copy.deepcopy(effects)
        for row in altered:
            if row["family"] != "primary": row["mean_difference"] = 1e6
        self.assertEqual(a.decision_screen(altered, "full"), before)
        for defect in ("missing", "family", "seed_mean"):
            with self.subTest(defect=defect):
                changed = copy.deepcopy(reported)
                index = next(i for i, row in enumerate(changed) if row["family"] == "additive_quality")
                if defect == "missing": changed.pop(index)
                elif defect == "family": changed[index]["family"] = "primary"
                else: changed[index]["seed_1_mean_diff"] += 0.1
                with self.assertRaises(a.AuditError): a.paired_checks(recomputed, changed)

    def test_many_identical_rows_use_exact_constant_moments(self):
        """Accept 3000 repeated fraction rows despite nonzero naive floating-point SD."""
        fixture = context_fixture(constant=True, n_fit=3000)
        arrays = fixture[0]
        raw_contrasts = arrays["context_fit__fractions"] @ arrays["helmert_matrix"]
        self.assertGreater(float(raw_contrasts.std(axis=0).max()), 1e-14)
        np.testing.assert_array_equal(arrays["contrast_fit_center"], raw_contrasts[0])
        np.testing.assert_array_equal(arrays["Afull__column_raw_sd"][-10:-5], np.zeros(5))
        widths, diagnostics = a.context_checks(*fixture)
        self.assertEqual(widths["Afull"], 17)
        self.assertEqual(len(diagnostics), 6)

    def test_context_alignment_and_invalid_inputs(self):
        """Bind IDs, reject invalid fractions and preserve raw quality values exactly."""
        import pandas as pd
        ids = np.array(["third", "first", "second"])
        values = np.column_stack((np.full((3, 6), 1 / 6), np.arange(15).reshape(3, 5)))
        table = pd.DataFrame(values, index=ids, columns=a.FRACTION_COLUMNS + a.QUALITY_COLUMNS)
        got = a.aligned_context(table.iloc[::-1], ids)
        np.testing.assert_array_equal(got[1], values[:, :6]); np.testing.assert_array_equal(got[2], values[:, 6:])
        for defect in ("duplicate_ids", "duplicate_table", "duplicate_columns", "missing_id", "missing_field", "nan", "negative", "sum"):
            with self.subTest(defect=defect):
                copy_table, copy_ids = table.copy(), ids.copy()
                if defect == "duplicate_ids": copy_ids[0] = copy_ids[1]
                elif defect == "duplicate_table": copy_table.index = ["first", "first", "second"]
                elif defect == "duplicate_columns": copy_table.columns = [*copy_table.columns[:-1], copy_table.columns[0]]
                elif defect == "missing_id": copy_table.index = ["absent", "first", "second"]
                elif defect == "missing_field": copy_table = copy_table.drop(columns=a.QUALITY_COLUMNS[0])
                elif defect == "nan": copy_table.iloc[0, -1] = np.nan
                elif defect == "negative": copy_table.iloc[0, 0] = -0.1
                elif defect == "sum": copy_table.iloc[0, 0] += 0.01
                with self.assertRaises(a.AuditError): a.aligned_context(copy_table, copy_ids)

    def test_permutation_small_groups_and_helmert(self):
        """Use an uninterrupted role stream, preserve whole rows and accept fixed points."""
        h = a.helmert()
        np.testing.assert_allclose(h.T @ h, np.eye(5), atol=3e-16)
        np.testing.assert_allclose(h.sum(axis=0), 0, atol=2e-16)
        rows = np.array([21, 5, 7, 9, 12], np.int64)
        groups = np.array(["b", "a", "a", "singleton", "b"])
        rng = np.random.default_rng(101000)
        mapped = a.permutation_map(rows, groups, rng)
        self.assertEqual(mapped[3], 3)
        np.testing.assert_array_equal(groups[mapped], groups)
        self.assertEqual(set(mapped), set(range(5)))
        repeated = np.full((5, 6), 1 / 6)
        np.testing.assert_array_equal(repeated[mapped], repeated)
        # A singleton still consumes the specified permutation call, with no redraw.
        np.testing.assert_array_equal(a.permutation_map(rows, groups, np.random.default_rng(101000)), mapped)

    def test_residual_accounting_is_additive_not_absolute_bias(self):
        """Mean centering can increase MAE; the signed remainder still accounts exactly."""
        rows = [{"seed": 0, "fold": 0, "arm": "a", "cohort": "one", "age": 20, "pred": 20 + error}
                for error in (0, 0, 9)]
        result = a.residual_accounting(rows)[0]
        self.assertEqual(result["mae"], 3)
        self.assertEqual(result["mean_centered_mae"], 4)
        self.assertEqual(result["additive_remainder"], -1)
        self.assertEqual(result["absolute_cohort_mean_residual"], 3)
        self.assertEqual(result["overall_equal_unit_cohort_weight"], 1)

    def test_all_hierarchical_modes_and_exact_caches(self):
        """Accept off and each of four containing-subspace choices, including dual fits."""
        for mode, selected in (("off", 0), ("A0", 4), ("Ac", 13), ("Afull", 22), ("cell_products", 31)):
            with self.subTest(mode=mode):
                self.assertEqual(a.nested_path_checks(*nested_fixture(mode))["selected_index"], selected)

    def test_hierarchy_corruptions(self):
        """Reject altered fallbacks, selection, solver capacity, penalties and score identity."""
        for defect in ("padding", "cached_prediction", "selection", "family", "source", "space", "solver", "solver_dimension", "width", "lambda", "penalty", "objective", "denominator", "validation_age", "nan"):
            with self.subTest(defect=defect):
                fixture = list(copy.deepcopy(nested_fixture("A0")))
                arrays, context, path, row = fixture[:4]
                if defect == "padding": arrays["cell_products__coefficient_path"][4, -1] = 0.1
                elif defect == "cached_prediction": arrays["cell_products__validation_prediction_path"][4, 0] += 0.1
                elif defect == "selection": path[4]["selected"] = False
                elif defect == "family": path[4]["candidate_family"] = "joint"
                elif defect == "source": path[4]["source_candidate_index"] = 3
                elif defect == "space": path[4]["stationarity_space"] = "cell_products"
                elif defect == "solver": path[31]["solver_mode"] = "primal"
                elif defect == "solver_dimension": path[31]["solver_dimension"] = 47
                elif defect == "width": row["selected_fitted_parameters"] = 47
                elif defect == "lambda": path[4]["ridge_lambda"] = 3.0
                elif defect == "penalty": path[4]["fit_penalty"] *= 5
                elif defect == "objective": path[4]["fit_objective"] += 1
                elif defect == "denominator": path[4]["gram_min_eigenvalue"] = -1.0
                elif defect == "validation_age": arrays["validation_age"][0] += 1
                elif defect == "nan": path[4]["stationarity_relative_l2"] = float("nan")
                with self.assertRaises(a.AuditError): a.nested_path_checks(*fixture)
        fixture = list(nested_fixture("off")); fixture[5]["first"] += 1e-6
        with self.assertRaises(a.AuditError): a.nested_path_checks(*fixture)


    def test_context_replay_and_corruptions(self):
        """Replay raw context, small-cohort permutations, prefix scales and PCA certificates."""
        for constant in (False, True):
            with self.subTest(constant=constant):
                widths, diagnostics = a.context_checks(*context_fixture(constant))
                self.assertEqual(widths["cell_products"], 47)
                self.assertEqual(len(diagnostics), 6)
        for defect in ("sample_order", "columns", "raw_fraction", "raw_quality", "role", "helmert", "center", "prefix", "scale", "permutation", "whole_vector", "group_count", "product_order", "pca_sign", "pca_rank", "pca_scores"):
            with self.subTest(defect=defect):
                fixture = list(copy.deepcopy(context_fixture()))
                arrays, record = fixture[:2]
                if defect == "sample_order": arrays["context_sample_ids"][[0, 1]] = arrays["context_sample_ids"][[1, 0]]
                elif defect == "columns": arrays["fraction_column_names"][[0, 1]] = arrays["fraction_column_names"][[1, 0]]
                elif defect == "raw_fraction": arrays["context_val__fractions"][0, :2] = arrays["context_val__fractions"][0, 1::-1]
                elif defect == "raw_quality": arrays["context_fit__quality"][0, 0] += 1
                elif defect == "role": arrays["context_val__global_rows"][0] = 0
                elif defect == "helmert": arrays["helmert_matrix"][:, 0] *= -1
                elif defect == "center": arrays["contrast_fit_center"][0] += 0.01
                elif defect == "prefix": arrays["Ac__column_center"][0] += 0.01
                elif defect == "scale": arrays["cell_products__output_scale"][0] = 1.0
                elif defect == "permutation": arrays["permutation_0_fit__source_local"][:2] = [1, 0]
                elif defect == "whole_vector": arrays["cell_perm0_val__centered_contrasts"][0, 0] += 0.1
                elif defect == "group_count": record["permutation_groups"][0]["moved_indices"] += 1
                elif defect == "product_order": arrays["product_component_indices"][[0, 1]] = [1, 0]
                elif defect == "pca_sign": arrays["pca_loadings"][:, 0] *= -1
                elif defect == "pca_rank": arrays["pca_singular_values"][4:] = 0
                elif defect == "pca_scores": arrays["pca_scores_fit"][0, 0] += 0.1
                with self.assertRaises(a.AuditError): a.context_checks(*fixture)


def nested_fixture(mode="off"):
    """Generate hierarchical numerical certificates without importing or fitting models."""
    kind, widths, nfit = "cell_products", a.widths_for(6), 30
    ages, off = np.array([10.0, 20.0]), np.array([12.0, 22.0])
    arrays = {"validation_age": ages, "validation_base_age": off}
    for primitive in a.KINDS:
        coefs = np.zeros((10, widths[primitive]))
        preds = np.repeat(off[None, :], 10, axis=0)
        if primitive == mode:
            coefs[4, 0] = 0.25
            preds[4] = ages + 1
        arrays["primitive_" + primitive + "__coefficient_path"] = coefs
        arrays["primitive_" + primitive + "__validation_prediction_path"] = preds
    candidates = a.hierarchy(kind)
    coefficients = np.zeros((len(candidates), widths[kind]))
    predicted, path = [], []
    for i, (family, primitive, source) in enumerate(candidates):
        p = "A0" if primitive == "off" else primitive
        b = arrays["primitive_" + p + "__coefficient_path"][source]
        coefficients[i, :len(b)] = b
        pred = arrays["primitive_" + p + "__validation_prediction_path"][source]
        predicted.append(pred)
        penalty, norm = a.e8.LAMBDAS[source], float(np.linalg.norm(b))
        cost = 0.0 if penalty is None else penalty * float(np.square(b).sum()) / 2
        path.append({"candidate_index": i, "candidate": "off" if not i else primitive + f"_ridge_{penalty:g}",
                     "candidate_family": family, "primitive_kind": primitive, "source_candidate_index": source,
                     "stationarity_space": "none" if not i else primitive, "ridge_lambda": penalty,
                     "fit_data_loss": 0.5, "fit_penalty": cost, "fit_objective": 0.5 + cost,
                     "stationarity_max_abs": None if not i else 0.0, "stationarity_relative_l2": None if not i else 0.0,
                     "val_mae_pooled": float(np.abs(pred - ages).mean()), "coefficient_l2": norm,
                     "fit_correction_rms": norm, "val_correction_rms": norm, "gram_min_eigenvalue": 0.0,
                     "gram_max_eigenvalue": 2.0, "residual_fit_mean": 0.5, "n_additive_features": widths["Afull"],
                     "n_extension_features": 30, "solver_mode": "off" if not i else "primal" if len(b) <= nfit else "dual",
                     "solver_dimension": min(nfit, len(b)), "primitive_design_width": len(b), "design_width": widths[kind],
                     "selected_fitted_parameters": 0 if not i else len(b)})
    predicted = np.asarray(predicted)
    chosen = int(np.argmin(np.abs(predicted - ages).mean(axis=1)))
    for i, row in enumerate(path): row["selected"] = i == chosen
    arrays.update({kind + "__coefficient_path": coefficients, kind + "__selected_coefficients": coefficients[chosen].copy(),
                   kind + "__validation_prediction_path": predicted})
    context = {"context_kind": kind, "selected_candidate_index": chosen,
               "coefficient_path_sha256": a.e8.array_hash(coefficients), "selected_coefficients_sha256": a.e8.array_hash(coefficients[chosen]),
               "validation_prediction_path_sha256": a.e8.array_hash(predicted)}
    change = float(np.abs(predicted[chosen] - off).mean())
    row = {**path[chosen], "ridge_candidate_index": chosen, "correction_enabled": chosen != 0,
           "val_mae": path[chosen]["val_mae_pooled"], "val_mae_cohort": path[chosen]["val_mae_pooled"],
           "score_correction_rms": path[chosen]["fit_correction_rms"], "val_prediction_change_mae_years": change,
           "score_prediction_change_mae_years": change, "score_prediction_change_max_abs_years": change}
    baseline, base_pred = {"val_mae_pooled": 2.0}, {"first": 12.0, "second": 22.0}
    pred = {key: value + change for key, value in base_pred.items()}
    member = {"fit_rows": list(range(nfit)), "validation_rows": [0, 1], "validation_cohorts": ["cohort", "cohort"]}
    return arrays, context, path, row, baseline, pred, base_pred, widths, member


def context_fixture(constant=False, n_fit=20):
    """Construct small raw-context and feature certificates without importing models."""
    rng = np.random.default_rng(571)
    sizes = (n_fit, 7, 6)
    ids = np.asarray([f"sample_{i}" for i in range(sum(sizes))])
    fractions = rng.dirichlet(np.ones(6), len(ids)); fractions[:4] = fractions[0]
    if constant: fractions[:n_fit] = [1, 0, 0, 0, 0, 0]
    quality = rng.normal(size=(len(ids), 5)); quality[:, -1] = 0.2
    inputs = {"ids": ids, "fractions": fractions, "quality": quality}
    config = {"context_sample_ids_sha256": a.e8.ordered_hash(ids), "context_fractions_sha256": a.e8.array_hash(fractions),
              "context_quality_sha256": a.e8.array_hash(quality)}
    support = np.array([4, 1, 7, 0, 3, 6], np.int64)
    h = a.helmert()
    arrays = {"context_sample_ids": ids.copy(), "fraction_column_names": np.asarray(a.FRACTION_COLUMNS), "quality_column_names": np.asarray(a.QUALITY_COLUMNS),
              "helmert_matrix": h, "context_support_positions": support.copy(), "product_anchor_positions": np.repeat(support, 5),
              "product_component_indices": np.tile(np.arange(5, dtype=np.int64), 6)}
    member, roles, start = {}, {}, 0
    for role, full, n in zip(("fit", "val", "score"), ("fit", "validation", "scoring"), sizes):
        rows = np.arange(start, start + n, dtype=np.int64); start += n
        groups = np.asarray([f"{role}_group_{i // 4}" for i in range(n)]); groups[-1] = role + "_singleton"
        f, q = fractions[rows].copy(), quality[rows].copy()
        member.update({full + "_rows": rows.tolist(), full + "_sample_ids": ids[rows].tolist(), full + "_cohorts": groups.tolist()})
        arrays.update({f"context_{role}__global_rows": rows, f"context_{role}__cohorts": groups,
                       f"context_{role}__fractions": f, f"context_{role}__quality": q})
        roles[role] = (rows, groups, f, q, f @ h)
    fitc = roles["fit"][4]
    center, constant_flags = fitc.mean(axis=0), np.all(fitc == fitc[0], axis=0)
    center[constant_flags] = fitc[0, constant_flags]
    arrays.update(contrast_fit_center=center, contrast_fit_constant=constant_flags.astype(np.uint8))
    for role, values in roles.items(): arrays[f"context_{role}__centered_contrasts"] = values[4] - center
    qr, _ = np.linalg.qr(np.column_stack((np.ones(n_fit), rng.normal(size=(n_fit, 6)))))
    singular = np.arange(7, 1, -1, dtype=float)
    fitx = qr[:, 1:] * singular
    loadings = np.eye(6, 5)
    arrays.update(pca_center=np.zeros(6), pca_loadings=loadings, pca_singular_values=singular,
                  pca_sign_pivots=np.arange(5, dtype=np.int64), pca_applied_signs=np.ones(5))
    arrays["pca_scores_fit"] = fitx[:, :5].copy()
    arrays["pca_scores_val"] = rng.normal(size=(7, 5)); arrays["pca_scores_score"] = rng.normal(size=(6, 5))
    additive_raw = np.column_stack((fitx, np.zeros(n_fit), fitc, roles["fit"][3]))
    contexts = {}
    def save_transform(prefix, raw, scale):
        """Save generated population transforms and their exact bindings."""
        center, sd = raw.mean(axis=0), raw.std(axis=0)
        fixed = np.all(raw == raw[0], axis=0)
        center[fixed], sd[fixed] = raw[0, fixed], 0.0
        values = {"column_center": center, "column_raw_sd": sd, "column_scale": np.maximum(sd, 1e-6),
                  "column_constant": fixed.astype(np.uint8), "column_floored": (sd < 1e-6).astype(np.uint8), "output_scale": np.array([scale])}
        arrays.update({prefix + "__" + key: value for key, value in values.items()})
        contexts[prefix] = {"context_kind": prefix, "source_dim": len(center), "projection": "none", "output_scale": scale, "constant_columns": int(fixed.sum()),
                            "floored_columns": int((sd < 1e-6).sum()), "fit_features_sha256": "a" * 64, "fit_score_max_abs_mean": 0.0,
                            "transform_sha256": a.e8.mapping_hash({key: a.e8.array_hash(value) for key, value in values.items()})}
    save_transform("additive_full", additive_raw, 1.0)
    for kind in a.KINDS[:3]:
        width = a.widths_for(6)[kind]
        keys = ("column_center", "column_raw_sd", "column_scale", "column_constant", "column_floored", "output_scale")
        values = {key: arrays["additive_full__" + key].copy() if key == "output_scale" else arrays["additive_full__" + key][:width].copy() for key in keys}
        arrays.update({kind + "__" + key: value for key, value in values.items()})
        contexts[kind] = {"context_kind": kind, "source_dim": width, "projection": "none", "output_scale": 1.0, "constant_columns": int(values["column_constant"].sum()),
                          "floored_columns": int(values["column_floored"].sum()), "fit_features_sha256": "a" * 64, "fit_score_max_abs_mean": 0.0,
                          "transform_sha256": a.e8.mapping_hash({key: a.e8.array_hash(value) for key, value in values.items()})}
    group_records = []
    for repeat, seed in enumerate((101000, 102000)):
        stream = np.random.default_rng(seed)
        for role, (rows, groups, f, q, c) in roles.items():
            mapping = np.arange(len(rows), dtype=np.int64)
            for label in sorted(set(groups)):
                indices = np.flatnonzero(groups == label)
                mapping[indices] = stream.permutation(indices)
            moved, changed = mapping != np.arange(len(rows)), np.any(f[mapping] != f, axis=1)
            prefix = f"permutation_{repeat}_{role}__"
            arrays.update({prefix + "source_local": mapping, prefix + "source_global": rows[mapping], prefix + "destination_global": rows,
                           prefix + "moved": moved.astype(np.uint8), prefix + "vector_changed": changed.astype(np.uint8),
                           f"cell_perm{repeat}_{role}__centered_contrasts": f[mapping] @ h - center})
            for label in sorted(set(groups)):
                ix = groups == label
                group_records.append({"repeat": repeat, "permutation_seed": seed, "role": role, "cohort": str(label), "n_rows": int(ix.sum()),
                                      "moved_indices": int(moved[ix].sum()), "fixed_indices": int((~moved[ix]).sum()), "changed_vectors": int(changed[ix].sum())})
    for kind in a.EXTENSIONS:
        c = arrays["pca_scores_fit"] if kind == "pc_products" else arrays[("context_fit" if kind == "cell_products" else kind + "_fit") + "__centered_contrasts"]
        raw = (fitx[:, :, None] * c[:, None, :]).reshape(n_fit, 30)
        save_transform(kind, raw, 1 / np.sqrt(5))
    record = {"context_input_sha256": a.INPUT_SHA256, "sample_ids_sha256": config["context_sample_ids_sha256"],
              "all_fractions_sha256": config["context_fractions_sha256"], "all_quality_sha256": config["context_quality_sha256"],
              "prefix_widths": {kind: a.widths_for(6)[kind] for kind in a.KINDS[:3]}, "product_width": 30, "joint_width": 47,
              "product_output_scale": 1 / np.sqrt(5), "effective_product_penalty_ratio": 5, "constant_fitting_contrasts": int(constant_flags.sum()),
              "helmert_sha256": a.e8.array_hash(h), "contrast_fit_center_sha256": a.e8.array_hash(center),
              "permutation_groups": group_records, "permutation_seeds": [101000, 102000]}
    record.update(pca_components=5, pca_rank_tolerance=1e-10,
                  pca_center_sha256=a.e8.array_hash(arrays["pca_center"]), pca_loadings_sha256=a.e8.array_hash(loadings),
                  pca_fifth_to_first_singular_ratio=singular[4] / singular[0], pca_orthogonality_max_abs=0.0,
                  pca_fit_max_abs_score_mean=float(np.abs(arrays["pca_scores_fit"].mean(axis=0)).max()))
    return arrays, record, contexts, member, support, "0", "0", inputs, config


if __name__ == "__main__":
    unittest.main()
