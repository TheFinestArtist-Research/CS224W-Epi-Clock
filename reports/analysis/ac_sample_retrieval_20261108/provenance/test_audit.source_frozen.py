"""Generated-only E14 audit tests; no project inputs, model imports or fitting."""
import ast
import copy
import csv
from contextlib import ExitStack, redirect_stdout
import importlib.util
import inspect
import io
import json
from pathlib import Path
import statistics
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

_spec = importlib.util.spec_from_file_location("e14_audit_under_test", Path(__file__).with_name("audit.py"))
a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a)

def provenance_fixture(root):
    """Create harmless pinned completion/source records without any prediction files."""
    source = root / "src"
    source.mkdir()
    sources = {}
    for name in ("graph_interaction_context_ac.py", "outside_pc_context_ac.py", "selection_metric_ac.py"):
        (source / name).write_bytes((a.e8.REPO / "src" / name).read_bytes())
        sources[name] = a.sha(source / name)
    for name in ("sample_retrieval_context_ac.py", "sample_retrieval_ac.py"):
        (source / name).write_text("# Generated fixture source; never executed.\n")
        sources[name] = a.sha(source / name)
    launcher = root / "launcher.py"
    launcher.write_text("# Generated launcher; never executed.\n")
    run = root / "sample_retrieval_context_ac_generated"
    run.mkdir()
    command = ["python", str(source / "sample_retrieval_context_ac.py"), "--out-tag", "_ac_generated"]
    config = {"status": "complete", "script_sha256": sources["sample_retrieval_context_ac.py"], "source_sha256": sources,
              "helper_sha256": sources["sample_retrieval_ac.py"], "command": a.shlex.join(command), "out_tag": "_ac_generated",
              "created_at": "2026-11-09T00:30:01+00:00", "completed_at": "2026-11-09T00:30:02+00:00",
              "seeds": [0], "folds": [0], "arms": list(a.ARMS), "output_arms": list(a.ARMS), "completed_arm_units": 13,
              "ridge_path_rows": 10, "alpha_path_rows": 63, "prediction_rows": 10725, "plan_sha256": a.PLAN_SHA,
              "e8_runner_sha256": a.E8_RUNNER_SHA, "e8_completed_audit_sha256": a.E8_AUDIT_SHA,
              "k": 2000, "blas_threads": 4, "column_scale_floor": 1e-6, "ridge_grid": list(a.e8.LAMBDAS),
              "alpha_grid": list(a.ALPHAS), "retrieval_k": 32, "permutation_seed_bases": [91000, 92000], "pca_rank": 16, "pca_minimum_relative_singular_value": 1e-10,
              "new_age_residual_fits": 0, "representation_dtype": "float64", "inference_input_dtype": "float32",
              "primary_arm": a.PRIMARY, "primary_selector": "sel_pooled", "neural_trajectories_per_unit": 1,
              "rewire_seed_bases": [70000, 80000], "swaps_per_edge": 10, "minimum_accepted_swaps": 1,
              "require_mutually_distinct_graphs": True, "ridge_path_rows_per_unit": 10, "alpha_path_rows_per_unit": 63,
              "context_records_per_unit": 8, "discovery_rows": 1, "environment": {"generated": True},
              "dependencies_sha256": a.e8.mapping_hash({k: v for k, v in sources.items() if k != "sample_retrieval_context_ac.py"})}
    (run / "config.json").write_text(json.dumps(config))
    status = root / "status.json"
    status.write_text(json.dumps({"state": "completed", "returncode": 0, "timed_out": False, "command": command,
                                 "started_at": "2026-11-09T00:30:00+00:00", "finished_at": "2026-11-09T00:30:03+00:00",
                                 "deadline": "2026-11-09T01:00:00+00:00", "elapsed_seconds": 3.0}))
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"files": {"src/" + k: v for k, v in sources.items()}, "launcher_sha256": a.sha(launcher)}))
    return SimpleNamespace(run=run, scope="smoke", launcher_status=status, launcher_status_sha256=a.sha(status),
                           source_manifest=manifest, source_manifest_sha256=a.sha(manifest), source_root=source,
                           launcher_source=launcher, expected_script_sha256=sources["sample_retrieval_context_ac.py"])

def retrieval_fixture(tied=False):
    """Build a generated fitting bank and independently calculated neighbor/value evidence."""
    rng = np.random.default_rng(123)
    nfit, nquery, width = 40, 3, 4
    rows = rng.permutation(np.arange(100, 140)).astype(np.int64)
    cohort = np.asarray(["b"] * 19 + ["a"] * 20 + ["singleton"])
    matrix = rng.normal(size=(nfit, width)).astype(np.float32)
    query = rng.normal(size=(nquery, width)).astype(np.float32)
    baseline = rng.normal(size=nfit)
    query_baseline = np.asarray([0., .2, 1.])
    if tied:
        matrix.fill(0); query.fill(0); baseline.fill(0); query_baseline.fill(0)
    ages = np.linspace(0, 80, nfit)
    target = np.where(ages <= 20, np.log(ages + 1) - np.log(21), (ages - 20) / 21)
    labels = np.unique(cohort)
    codes = np.asarray([list(labels).index(value) for value in cohort], dtype=np.int64)
    means = np.asarray([target[cohort == label].mean() for label in labels])
    arrays = {"bank__prepared_S": matrix, "bank__global_rows": rows, "bank__cohorts": cohort,
              "bank__transformed_target": target, "bank__baseline_transformed": baseline, "fit_age": ages,
              "bank__cohort_labels": labels, "bank__cohort_codes": codes, "bank__cohort_mean_target": means,
              "bank__cohort_target_assignment": means[codes], "bank__global_target_mean": np.asarray([target.mean()]),
              "retrieval_k": np.asarray([32], dtype=np.int64), "alpha_grid": np.asarray(a.ALPHAS)}
    for repeat, seed in enumerate((91000, 92000)):
        permutation = np.arange(nfit, dtype=np.int64)
        prng = np.random.Generator(np.random.PCG64(seed))
        for label in sorted(labels):
            indices = np.flatnonzero(cohort == label)
            permutation[indices] = prng.permutation(indices)
        prefix = f"bank__permutation_{repeat}_"
        arrays.update({prefix + "source_local": permutation, prefix + "source_global": rows[permutation],
                       prefix + "target": target[permutation], prefix + "seed": np.asarray([seed], dtype=np.int64)})
    member = {"fit_rows": rows.tolist(), "fit_cohorts": cohort.tolist(), "support_positions": list(range(width)),
              "validation_rows": [200, 201, 202], "validation_cohorts": ["held"] * nquery}
    prefix = "validation__"
    arrays.update({prefix + "prepared_S": query, prefix + "baseline_transformed": query_baseline,
                   prefix + "global_rows": np.asarray(member["validation_rows"], dtype=np.int64),
                   prefix + "cohorts": np.asarray(member["validation_cohorts"])})
    nearest = {}
    for geometry, bank_values, queries in (("S", matrix, query), ("B", baseline[:, None], query_baseline[:, None])):
        entries = {key: [] for key in ("local", "global", "squared_distance", "weights", "boundary_distance", "boundary_tie_total",
                   "boundary_tie_selected", "n_strictly_nearer", "max_cohort_share", "effective_cohorts", "represented_cohorts")}
        for value in queries:
            delta = np.asarray(bank_values, dtype=np.float64) - np.asarray(value, dtype=np.float64)
            distance = np.add.reduce(delta * delta, axis=1)
            chosen = np.asarray(sorted(range(nfit), key=lambda index: (distance[index], rows[index]))[:32], dtype=np.int64)
            boundary = distance[chosen[-1]]
            counts = np.asarray([np.sum(cohort[chosen] == label) for label in labels])
            shares = counts / 32
            for key, item in {"local": chosen, "global": rows[chosen], "squared_distance": distance[chosen], "weights": np.full(32, 1/32),
                              "boundary_distance": boundary, "boundary_tie_total": int(np.sum(distance == boundary)),
                              "boundary_tie_selected": int(np.sum(distance[chosen] == boundary)), "n_strictly_nearer": int(np.sum(distance < boundary)),
                              "max_cohort_share": shares.max(), "effective_cohorts": 1 / np.sum(shares ** 2),
                              "represented_cohorts": int(np.count_nonzero(counts))}.items():
                entries[key].append(item)
        arrays.update({prefix + "neighbors_" + geometry + "__" + key: np.asarray(value) for key, value in entries.items()})
        nearest[geometry] = arrays[prefix + "neighbors_" + geometry + "__local"]
    s, b = nearest["S"], nearest["B"]
    values = {"target": target[s].mean(axis=1), "mlp_pred": baseline[s].mean(axis=1), "scalar_b_target": target[b].mean(axis=1),
              "cohort_mean_target": means[codes][s].mean(axis=1), "perm0": arrays["bank__permutation_0_target"][s].mean(axis=1),
              "perm1": arrays["bank__permutation_1_target"][s].mean(axis=1), "global_target_mean": np.full(nquery, target.mean())}
    arrays.update({prefix + "value__" + key: value for key, value in values.items()})
    arrays[prefix + "neighbor_target_minus_mlp_pred"] = (target[s] - baseline[s]).mean(axis=1)
    return arrays, member


def alpha_fixture(kind="target", selected=4, all_tied=False):
    """Build a fixed transformed-scale path whose chosen target selects a specified alpha."""
    base = np.asarray([0., .5])
    retrieved = base.copy() if all_tied else base + np.asarray([1., 2.])
    off = a.inverse_age(base)
    values = {"validation": {kind: retrieved}, "scoring": {kind: retrieved + .1}}
    cache = np.stack([off.copy() if alpha == 0 else a.inverse_age((1-alpha)*base + alpha*retrieved) for alpha in a.ALPHAS])
    age = cache[selected].copy()
    chosen = 0 if all_tied else selected
    ties = 9 if all_tied else 1
    score = off.copy() if chosen == 0 else a.inverse_age((1-a.ALPHAS[chosen])*base + a.ALPHAS[chosen]*values["scoring"][kind])
    arrays = {"validation_age": age, "validation_base_age": off, "base_transformed_validation": base, "base_transformed_scoring": base,
              kind + "__validation_prediction_path": cache, kind + "__selected_alpha_index": np.asarray([chosen], dtype=np.int64),
              kind + "__selected_scoring_predictions": score}
    path = []
    for i, alpha in enumerate(a.ALPHAS):
        path.append({"alpha_index": i, "alpha": alpha, "context_kind": kind, "arm": a.ARM_BY_KIND[kind], "selected": i == chosen,
                     "minimum_tie_count": ties, "val_mae_pooled": float(np.abs(cache[i]-age).mean()), "val_mae_cohort": float(np.abs(cache[i]-age).mean()),
                     "val_prediction_sha256": a.e8.array_hash(cache[i]), "retrieved_value_sha256": a.e8.array_hash(retrieved),
                     "val_prediction_exact_baseline": bool(np.array_equal(cache[i], off)),
                     "val_prediction_change_mae_years": float(np.abs(cache[i]-off).mean()),
                     "val_prediction_change_max_abs_years": float(np.abs(cache[i]-off).max())})
    context = {"context_kind": kind, "selected_alpha_index": chosen, "selected_alpha": a.ALPHAS[chosen], "minimum_tie_count": ties,
               "selected_alpha_zero": chosen == 0, "validation_prediction_path_sha256": a.e8.array_hash(cache),
               "selected_scoring_predictions_sha256": a.e8.array_hash(score), "val_prediction_exact_baseline": bool(np.array_equal(cache[chosen], off)),
               "score_prediction_exact_baseline": bool(np.array_equal(score, off)), "nonzero_alpha_exact_scoring_baseline": False}
    for role, short in (("validation", "val"), ("scoring", "score")):
        change = values[role][kind] - base
        context.update({role + "_retrieved_value_sha256": a.e8.array_hash(values[role][kind]),
                        short + "_retrieved_minus_base_mean_transformed": float(change.mean()),
                        short + "_retrieved_minus_base_rms_transformed": float(np.sqrt(np.mean(change**2)))})
    row = {**context, "val_mae": path[chosen]["val_mae_pooled"], "val_mae_pooled": path[chosen]["val_mae_pooled"], "val_mae_cohort": path[chosen]["val_mae_cohort"],
           "val_prediction_change_mae_years": path[chosen]["val_prediction_change_mae_years"],
           "score_prediction_change_mae_years": float(np.abs(score-off).mean()), "score_prediction_change_max_abs_years": float(np.abs(score-off).max())}
    member = {"validation_rows": [1, 2], "scoring_rows": [3, 4], "validation_cohorts": ["held", "held"], "scoring_sample_ids": ["x", "y"]}
    return arrays, context, path, row, {"val_mae_pooled": path[0]["val_mae_pooled"]}, dict(zip(("x", "y"), score)), dict(zip(("x", "y"), off)), member, values


def parent_fixture(root):
    """Create a harmless relocated full-parent manifest with no real result contents."""
    run = root / "relocated_parent"
    run.mkdir()
    names = set(a.E13_RUN_FILES) | {f"artifacts/unit_s{s}_f{f}.npz" for s in range(3) for f in range(5)}
    for name in names:
        path = run / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("generated binding: " + name)
    source = {"input_denoise_context_ac.py": a.E13_RUNNER_SHA}
    config = {"status": "complete", "seeds": [0, 1, 2], "folds": list(range(5)), "completed_arm_units": 165,
              "script_sha256": a.E13_RUNNER_SHA, "plan_sha256": a.E13_PLAN_SHA, "source_sha256": source}
    (run / "config.json").write_text(json.dumps(config))
    hashes = {name: a.sha(run / name) for name in names}
    report = {"valid": True, "scope": "full", "arm_units": 165, "prediction_rows": 162789, "alpha_path_rows": 600,
              "ridge_path_rows": 150, "auditor_sha256": a.E13_AUDITOR_SHA, "input_sha256": hashes,
              "run": "/recorded/earlier/runtime/root", "provenance": {"completed_before_prediction_read": True,
              "plan_sha256": a.E13_PLAN_SHA, "source_sha256": source}}
    audit = root / "parent_audit.json"
    audit.write_text(json.dumps(report))
    digest = a.sha(audit)
    opts = SimpleNamespace(e13_run=run, e13_audit=audit, e13_audit_sha256=digest)
    current = {"e13_audit_sha256": digest, "parent_e13": {"audit_sha256": digest, "input_sha256": hashes,
               "recorded_audit_run": report["run"], "run": "/another/explicit/runtime/root", "source_sha256": source}}
    return opts, current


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
    for reference in a.ARMS:
        if reference == a.PRIMARY:
            continue
        for metric in ("score_mae", "score_mae_cohort"):
            deltas = [lookup[a.PRIMARY, *unit][metric] - lookup[reference, *unit][metric] for unit in axes]
            means = [statistics.fmean(d for unit, d in zip(axes, deltas) if unit[0] == seed) for seed in range(3)]
            paired.append({"arm": a.PRIMARY, "reference": reference, "scale": metric, "n_units": 15, "mean_diff": statistics.fmean(deltas),
                           "median_diff": statistics.median(deltas), "sd_diff": statistics.stdev(deltas), "units_arm_better": sum(d < 0 for d in deltas),
                           "units_exact_tie": sum(d == 0 for d in deltas), "sd_across_seed_means": statistics.stdev(means),
                           **{f"seed_{i}_mean_diff": mean for i, mean in enumerate(means)}})
    return {"arms": list(a.ARMS), "seeds": [0, 1, 2], "folds": list(range(5))}, (predictions, units, summaries), paired


class E14AuditTests(unittest.TestCase):
    """Independently reject corrupted retrieval evidence, parent bindings and decisions."""

    def test_bank_and_both_query_geometries(self):
        """Replay ordinary and fully tied neighborhoods without calling model helpers."""
        for tied in (False, True):
            arrays, member = retrieval_fixture(tied)
            bank = a.bank_checks(arrays, member, 0, 0)
            values, reports = a.query_checks(arrays, member, 'validation', bank)
            self.assertEqual(set(values), set(a.KINDS))
            self.assertEqual(len(reports), 2)
            if tied:
                expected = np.argsort(arrays['bank__global_rows'])[:32]
                self.assertTrue(np.array_equal(arrays['validation__neighbors_S__local'][0], expected))
                self.assertEqual(reports[0]['queries_with_ties_crossing_boundary'], 3)

    def test_direct_distance_layout_and_ties(self):
        """Require bit-identical distance output for C/F layouts and tie by global row."""
        rng = np.random.default_rng(42)
        bank, query = rng.normal(size=(40, 11)), rng.normal(size=(4, 11))
        rows = np.arange(40, 0, -1, dtype=np.int64)
        first = a.replay_neighbors(np.ascontiguousarray(bank), np.ascontiguousarray(query), rows)
        second = a.replay_neighbors(np.asfortranarray(bank), np.asfortranarray(query), rows)
        for key in first: self.assertTrue(np.array_equal(first[key], second[key]), key)
        tied = a.replay_neighbors(np.zeros((40, 1)), np.zeros((2, 1)), rows)
        self.assertTrue(np.array_equal(tied['global'][0], np.arange(1, 33)))
        self.assertTrue(np.all(tied['boundary_tie_total'] == 40))
        self.assertTrue(np.all(tied['boundary_tie_selected'] == 32))

    def test_bank_corruptions(self):
        """Reject altered counts, ages, targets, permutations, cohort means and memberships."""
        for key in ('retrieval_k', 'alpha_grid', 'bank__global_rows', 'fit_age', 'bank__cohort_mean_target',
                    'bank__cohort_target_assignment', 'bank__global_target_mean', 'bank__permutation_0_source_local',
                    'bank__permutation_1_source_global', 'bank__permutation_1_seed', 'bank__permutation_0_target', 'bank__cohort_codes'):
            arrays, member = retrieval_fixture()
            arrays[key].flat[0] += 1
            with self.subTest(key=key), self.assertRaises(a.AuditError): a.bank_checks(arrays, member, 0, 0)
        arrays, member = retrieval_fixture()
        member['fit_rows'] = member['fit_rows'][:31]
        with self.assertRaises(a.AuditError): a.bank_checks(arrays, member, 0, 0)

    def test_query_corruptions(self):
        """Reject swapped/invalid neighbors, wrong distances/weights/values and query leakage."""
        for key in ('validation__prepared_S', 'validation__global_rows', 'validation__baseline_transformed',
                    'validation__neighbors_S__local', 'validation__neighbors_B__global', 'validation__neighbors_S__squared_distance',
                    'validation__neighbors_S__weights', 'validation__neighbors_B__boundary_tie_total',
                    'validation__neighbors_S__max_cohort_share', 'validation__neighbors_B__effective_cohorts',
                    'validation__value__target', 'validation__value__cohort_mean_target', 'validation__value__perm0',
                    'validation__neighbor_target_minus_mlp_pred'):
            arrays, member = retrieval_fixture()
            bank = a.bank_checks(arrays, member, 0, 0)
            arrays[key].flat[0] += 1
            with self.subTest(key=key), self.assertRaises(a.AuditError): a.query_checks(arrays, member, 'validation', bank)
        arrays, member = retrieval_fixture()
        bank = a.bank_checks(arrays, member, 0, 0)
        arrays['validation__cohorts'][0] = 'a'; member['validation_cohorts'][0] = 'a'
        with self.assertRaises(a.AuditError): a.query_checks(arrays, member, 'validation', bank)

    def test_all_alpha_choices_and_cached_off(self):
        """Recompute all63 paths, each endpoint and exact off ties from arithmetic."""
        for kind in a.KINDS:
            for selected in range(9):
                result = a.alpha_checks(*alpha_fixture(kind, selected))
                self.assertEqual(result['selected_alpha_index'], selected)
        tied = a.alpha_checks(*alpha_fixture(all_tied=True))
        self.assertEqual(tied['selected_alpha_index'], 0)
        self.assertEqual(tied['minimum_tie_count'], 9)
        args = list(alpha_fixture(selected=7))
        cache = args[0]['target__validation_prediction_path']
        args[0]['validation_age'] = (cache[7] + cache[8]) / 2
        errors = np.abs(cache - args[0]['validation_age']).mean(axis=1)
        for index, row in enumerate(args[2]):
            row['minimum_tie_count'] = 2
            row['val_mae_pooled'] = row['val_mae_cohort'] = float(errors[index])
        for target in (args[1], args[3]): target['minimum_tie_count'] = 2
        args[3]['val_mae'] = args[3]['val_mae_pooled'] = args[3]['val_mae_cohort'] = float(errors[7])
        args[4]['val_mae_pooled'] = float(errors[0])
        self.assertEqual(a.alpha_checks(*args)['selected_alpha_index'], 7)
        args = list(alpha_fixture())
        args[0]['target__validation_prediction_path'][0, 0] += .1
        with self.assertRaises(a.AuditError): a.alpha_checks(*args)
        args = list(alpha_fixture()); args[0]['target__selected_scoring_predictions'][0] += .1
        with self.assertRaises(a.AuditError): a.alpha_checks(*args)
        args = list(alpha_fixture()); args[3]['minimum_tie_count'] += 1
        with self.assertRaises(a.AuditError): a.alpha_checks(*args)

    def test_parent_gate_relocation_and_corruption(self):
        """Accept explicit content-bound relocation and reject unsafe/incomplete/stale parents."""
        for defect in (None, 'incomplete', 'coverage', 'hash', 'changed_input', 'source', 'symlink', 'closed', 'escape'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); opts, config = parent_fixture(root)
                report = json.loads(opts.e13_audit.read_text())
                if defect == 'incomplete': report['valid'] = False
                elif defect == 'coverage': report['arm_units'] = 164
                elif defect == 'source': report['provenance']['source_sha256']['input_denoise_context_ac.py'] = 'a' * 64
                elif defect == 'escape': report['input_sha256']['../escape'] = 'a' * 64
                elif defect == 'changed_input': (opts.e13_run / 'units.csv').write_text('changed generated bytes')
                elif defect == 'symlink':
                    alias = root / 'symlinked_parent'; alias.symlink_to(opts.e13_run, target_is_directory=True); opts.e13_run = alias
                elif defect == 'closed': opts.e13_run = root / 'runs_with_test_metrics' / 'generated'
                opts.e13_audit.write_text(json.dumps(report))
                opts.e13_audit_sha256 = a.sha(opts.e13_audit)
                config['e13_audit_sha256'] = opts.e13_audit_sha256
                config['parent_e13']['audit_sha256'] = opts.e13_audit_sha256
                if defect == 'hash': opts.e13_audit_sha256 = 'f' * 64
                if defect is None:
                    verified = a.parent_evidence(opts, config)
                    self.assertNotEqual(verified['audited_parent_root'], verified['run'])
                else:
                    with self.assertRaises(a.AuditError): a.parent_evidence(opts, config)

    def test_parent_baseline_inputs_and_arrays(self):
        """Reject matrix, target or baseline mutation using generated parent-only arrays."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, member = retrieval_fixture()
            arrays = {'fit_transformed_target': original['bank__transformed_target'].copy()}
            before = {}
            discovery = {'baseline_input_sha256': {}, 'baseline_input_float32_sha256': {},
                         'target_fit_sha256': a.e8.array_hash(arrays['fit_transformed_target'])}
            for role in ('fit', 'validation', 'scoring'):
                prefix = 'bank__' if role == 'fit' else 'validation__'
                matrix = original[prefix + 'prepared_S'].copy()
                base = original[prefix + 'baseline_transformed'].copy()
                arrays['prepared_S_' + role] = matrix
                arrays['base_transformed_' + role] = base
                before['base_transformed_' + role] = base.copy()
                discovery['baseline_input_sha256'][role] = a.e8.array_hash(matrix.astype(np.float64))
                discovery['baseline_input_float32_sha256'][role] = a.e8.array_hash(matrix)
            np.savez_compressed(root / 'unit.npz', **before)
            member['artifact_path'] = 'current.npz'
            previous_member = {**member, 'artifact_path': 'unit.npz'}
            self.assertTrue(a.parent_unit_checks(arrays, member, root, previous_member, discovery)['valid'])
            for key in ('prepared_S_fit', 'prepared_S_validation', 'prepared_S_scoring',
                        'base_transformed_fit', 'base_transformed_validation', 'base_transformed_scoring', 'fit_transformed_target'):
                changed = copy.deepcopy(arrays)
                changed[key].flat[0] += 1
                with self.subTest(key=key), self.assertRaises(a.AuditError):
                    a.parent_unit_checks(changed, member, root, previous_member, discovery)

    def test_completion_and_source_gates(self):
        """Reject incomplete execution and count drift without any prediction file present."""
        for defect in (None, 'incomplete', 'count', 'failed', 'timeout', 'deadline', 'source'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary:
                opts = provenance_fixture(Path(temporary))
                config = json.loads((opts.run / 'config.json').read_text())
                status = json.loads(opts.launcher_status.read_text())
                if defect == 'incomplete': config['status'] = 'running'
                elif defect == 'count': config['alpha_path_rows'] = 62
                elif defect == 'failed': status['returncode'] = 1
                elif defect == 'timeout': status['timed_out'] = True
                elif defect == 'deadline': status['elapsed_seconds'] = 2401
                elif defect == 'source': (opts.source_root / 'sample_retrieval_ac.py').write_text('changed')
                (opts.run / 'config.json').write_text(json.dumps(config))
                opts.launcher_status.write_text(json.dumps(status)); opts.launcher_status_sha256 = a.sha(opts.launcher_status)
                if defect is None: self.assertEqual(a.provenance(opts)[1], {('0', '0')})
                else:
                    with self.assertRaises(a.AuditError): a.provenance(opts)

    def test_metrics_and_seven_comparator_screen(self):
        """Keep unequal cohort/sample weights and require every strict seed contrast."""
        config, tables, paired = metric_fixture()
        result, recomputed, _ = a.e8.audit_metrics(config, tables)
        self.assertTrue(result['valid'])
        effects, differences = a.paired_checks(recomputed, paired)
        self.assertEqual(len(differences), 15 * 12 * 2)
        for item in effects: item['mean_difference'] = -.1
        self.assertEqual(len(a.decision_screen(effects, 'full')), 7)
        self.assertTrue(all(row['candidate_passes_fixed_development_screen'] for row in a.decision_screen(effects, 'full')))
        next(row for row in effects if row['reference'] == a.ARM_BY_KIND['global_target_mean'] and row['metric'] == 'score_mae_cohort' and row['seed'] == '2')['mean_difference'] = 0
        self.assertFalse(any(row['candidate_passes_fixed_development_screen'] for row in a.decision_screen(effects, 'full')))
        self.assertEqual(a.decision_screen(effects, 'smoke'), [])

    @unittest.skipUnless(Path('/tmp/e14_runner_generated_final').is_dir(), 'Optional generated runner capture is unavailable')
    def test_actual_generated_runner_pipeline(self):
        """Replay actual saved generated artifacts with only an explicit toy panel-width substitution."""
        run = Path('/tmp/e14_runner_generated_final')
        parent_root = Path('/tmp/e14_runner_generated_final_parent/input_denoise_context_ac_generated_parent')
        parent_path = parent_root.parent / 'audit.json'
        parent = json.loads(parent_path.read_text())
        self.assertTrue(parent['generated_only'])
        parent['audited_sha256'] = a.sha(parent_path)
        config = json.loads((run / 'config.json').read_text())
        self.assertEqual(config['prediction_rows'], 520)
        tables = tuple(a.csv_rows(run / name) for name in ('predictions.csv.gz', 'units.csv', 'summary.csv'))
        members, contexts, discovery = (a.jsonl_rows(run / name) for name in ('memberships.jsonl', 'contexts.jsonl', 'discovery.jsonl'))
        paths, alpha_paths = a.csv_rows(run / 'ridge_path.csv'), a.csv_rows(run / 'alpha_path.csv')
        result, recomputed, _ = a.e8.audit_metrics(config, tables)
        self.assertTrue(result['valid'])
        a.paired_checks(recomputed, a.csv_rows(run / 'paired.csv'))

        class ToyPanel(ast.NodeTransformer):
            """Substitute only the production panel width in the frozen membership checker."""
            def visit_Constant(self, node):
                """Retain every other identity/disjointness check unchanged."""
                return ast.copy_location(ast.Constant(80), node) if node.value == 2000 else node

        tree = ast.fix_missing_locations(ToyPanel().visit(ast.parse(inspect.getsource(a.e8.membership_checks))))
        namespace = dict(a.e8.membership_checks.__globals__)
        exec(compile(tree, '<explicit generated80-column membership>', 'exec'), namespace)
        with patch.object(a.e8, 'membership_checks', namespace['membership_checks']):
            saved = a.artifact_checks(run, parent_root, parent, members, contexts, paths, alpha_paths, discovery, tables[1], tables[0], {('0', '0')})
        self.assertEqual(len(saved['query_diagnostics']), 4)
        self.assertEqual(len(saved['engagement']), 7)
        a.historical_parity(tables, tables)
        a.continuity_checks(run, run, members, members, paths, paths, {('0', '0')})
        with np.load(run / 'artifacts/unit_s0_f0.npz', allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        changed = copy.deepcopy(discovery[0])
        changed['bank_diagnostics']['permutations'][1]['seed'] += 1
        with self.assertRaises(a.AuditError): a.diagnostics_checks(arrays, changed, members[0], 0, 0)
        changed = copy.deepcopy(discovery[0])
        changed['query_diagnostics']['scoring']['geometry']['S']['squared_distance_quantiles']['median'] += 1
        with self.assertRaises(a.AuditError): a.diagnostics_checks(arrays, changed, members[0], 0, 0)


    def test_execute_report_serialization_and_completion_marker(self):
        """Write actual heterogeneous reports, and leave no success marker on CSV failure."""
        for fail in (False, True):
            with self.subTest(serialization_failure=fail), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                run, output = root / "generated_run", root / "new_audit"
                config, tables, paired = metric_fixture()
                config.update(prediction_rows=len(tables[0]), ridge_path_rows=0, alpha_path_rows=0)
                evidence = {"config_sha256": "a" * 64, "source_sha256": {}, "launcher_status_sha256": "a" * 64,
                            "source_manifest_sha256": "a" * 64, "launcher_sha256": "a" * 64}
                previous = {"provenance": {"source_sha256": {}}, "input_sha256": {}}
                options = SimpleNamespace(run=run, output_dir=output, scope="full", e8_run=root / "e8_generated",
                                          e4_run=root / "e4_generated", source_root=root / "generated_sources",
                                          launcher_status=root / "status.json", source_manifest=root / "manifest.json",
                                          launcher_source=root / "launcher.py", e8_audit=root / "e8_audit.json", e13_run=root / "parent_generated",
                                          e13_audit=root / "e13_audit.json", e13_audit_sha256="b" * 64)
                transformed = [{"context_kind": "real", "edge_count": 10, "defined_edges": 9},
                               {"context_kind": "pca16", "pca_components": 16,
                                "pca_sixteenth_minus_seventeenth_relative_gap": .02,
                                "pca_sixteenth_minus_seventeenth_singular_gap": .1,
                                "pca_sixteenth_to_first_singular_ratio": .5,
                                "pca_orthogonality_max_abs": 1e-15},
                               {"context_kind": "shrink", "n_inputs": 20}]

                class InvalidCSVValue:
                    """Fail during the real CSV writer's field conversion."""
                    def __str__(self):
                        """Simulate a serialization error after earlier reports were written."""
                        raise ValueError("injected serialization failure")

                if fail:
                    transformed[1]["pca_components"] = InvalidCSVValue()
                saved = {"artifacts": {}, "query_diagnostics": transformed, "engagement": [{"context_kind": "real", "selected_alpha": .1}],
                         "limits": {"synthetic_output_boundary_test": True}}
                by_name = dict(zip(("predictions.csv.gz", "units.csv", "summary.csv"), tables))
                by_name.update({"paired.csv": paired, "ridge_path.csv": [], "alpha_path.csv": []})

                def generated_hash(path):
                    """Supply explicit synthetic bindings; this test targets serialization only."""
                    if Path(path) == a.HERE / "PLAN.md":
                        return a.PLAN_SHA
                    if Path(path) == options.e13_audit:
                        return "b" * 64
                    if Path(path) == options.e8_audit:
                        return a.E8_AUDIT_SHA
                    return "a" * 64

                def generated_rows(path):
                    """Return generated in-memory tables without opening any result files."""
                    return by_name[Path(path).name]

                original_writer, written = a.write_csv, []

                def checked_writer(path, rows):
                    """Require every report write to precede the success marker."""
                    self.assertFalse((output / "audit.json").exists())
                    original_writer(path, rows)
                    written.append(Path(path).name)

                # Completion/alignment checks have their own tests. Patch only
                # their inputs/results here, and exercise execute's real writers.
                with ExitStack() as stack:
                    for target, name, kwargs in (
                        (a, "sha", {"side_effect": generated_hash}),
                        (a, "provenance", {"return_value": (config, {(str(s), str(f)) for s in range(3) for f in range(5)}, evidence)}),
                        (a.e8, "reference_evidence", {"return_value": {"input_sha256": {}}}),
                        (a, "e8_evidence", {"return_value": previous}),
                        (a, "parent_evidence", {"return_value": {"input_sha256": {}, "audited_sha256": "b" * 64,
                           "run": "/recorded/generated", "run_time_parent_root": "/runtime/generated", "audited_parent_root": str(options.e13_run)}}),
                        (a, "csv_rows", {"side_effect": generated_rows}),
                        (a, "jsonl_rows", {"return_value": []}),
                        (a, "artifact_checks", {"return_value": saved}),
                        (a.e8, "extended_parity", {"return_value": {"valid": True}}),
                        (a, "historical_parity", {"return_value": {"valid": True}}),
                        (a, "continuity_checks", {"return_value": {"valid": True}}),
                        (a, "write_csv", {"side_effect": checked_writer}),
                    ):
                        stack.enter_context(patch.object(target, name, **kwargs))
                    stack.enter_context(redirect_stdout(io.StringIO()))
                    if fail:
                        with self.assertRaisesRegex(ValueError, "injected serialization failure"):
                            a.execute(options)
                    else:
                        result = a.execute(options)
                        self.assertTrue(result["valid"])
                self.assertTrue(written)
                if fail:
                    self.assertFalse((output / "audit.json").exists())
                else:
                    self.assertTrue(json.loads((output / "audit.json").read_text())["valid"])
                    with (output / "query_diagnostics.csv").open(newline="") as handle:
                        reader = csv.DictReader(handle)
                        rows = list(reader)
                        self.assertEqual(reader.fieldnames, list(dict.fromkeys(key for item in transformed for key in item)))
                    self.assertEqual([row["context_kind"] for row in rows], ["real", "pca16", "shrink"])
                    self.assertEqual(rows[0]["edge_count"], "10")
                    self.assertEqual(rows[0]["pca_components"], "")
                    self.assertEqual(rows[1]["edge_count"], "")
                    self.assertEqual(rows[1]["pca_components"], "16")
                    self.assertEqual(rows[2]["n_inputs"], "20")

if __name__ == '__main__':
    unittest.main()
