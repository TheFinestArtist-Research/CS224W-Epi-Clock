"""Generated-only checks for E14 reporting; no project result access or fitting."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

REPO = Path('/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock')
SOURCE = REPO / 'reports/analysis/ac_sample_retrieval_20261108/reporting/build_tables.py'
spec = importlib.util.spec_from_file_location('e14_reporting_generated', SOURCE)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
testspec = importlib.util.spec_from_file_location('e14_audit_generated_tests', SOURCE.parents[1] / 'test_audit.py')
generated = importlib.util.module_from_spec(testspec)
testspec.loader.exec_module(generated)


def gate_fixture(root):
    report = root / 'repo/reports/analysis/ac_sample_retrieval_20261108'
    report.mkdir(parents=True)
    for name in ('PLAN.md', 'audit.py'):
        shutil.copyfile(SOURCE.parents[1] / name, report / name)
    run = root / 'repo/results/sample_retrieval_context_ac_generated_full'
    run.mkdir(parents=True)
    names = {'config.json', 'units.csv', 'predictions.csv.gz', 'summary.csv', 'paired.csv',
             'memberships.jsonl', 'contexts.jsonl', 'discovery.jsonl', 'ridge_path.csv', 'alpha_path.csv'}
    names.update(f'artifacts/unit_s{s}_f{f}.npz' for s in range(3) for f in range(5))
    for name in names:
        path = run / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b'opaque generated gate-only evidence; not a prediction file')
    sources = {'sample_retrieval_context_ac.py': r.RUNNER_SHA256, 'sample_retrieval_ac.py': r.HELPER_SHA256}
    config = {'status': 'complete', 'seeds': [0, 1, 2], 'folds': list(range(5)),
              'arms': list(r.ARMS), 'output_arms': list(r.ARMS), 'completed_arm_units': 195,
              'prediction_rows': 192387, 'ridge_path_rows': 150, 'alpha_path_rows': 945,
              'plan_sha256': r.PLAN_SHA256, 'script_sha256': r.RUNNER_SHA256,
              'source_sha256': sources, 'e13_audit_sha256': r.PARENT_AUDIT_SHA256}
    (run / 'config.json').write_text(json.dumps(config))
    audit = {'valid': True, 'scope': 'full', 'fixed_screen_evaluated': True,
             'arm_units': 195, 'prediction_rows': 192387, 'ridge_path_rows': 150, 'alpha_path_rows': 945,
             'run': str(run), 'auditor_sha256': r.AUDITOR_SHA256,
             'E13_parent_audit_sha256': r.PARENT_AUDIT_SHA256,
             'provenance': {'completed_before_prediction_read': True, 'plan_sha256': r.PLAN_SHA256, 'source_sha256': sources},
             **{key: {'valid': True} for key in ('metrics', 'E4_references', 'E8_references', 'continuity')},
             'input_sha256': {name: r.sha256(run / name) for name in sorted(names)}}
    (report / 'full_audit').mkdir()
    path = report / 'full_audit/audit.json'
    path.write_text(json.dumps(audit))
    return report, run, path, config, audit


def full_generated_tables():
    """Repeat only a generated prototype across axes to exercise report serialization."""
    run = Path('/tmp/e14_runner_generated_final')
    units = pd.read_csv(run / 'units.csv', float_precision='round_trip')
    predictions = pd.read_csv(run / 'predictions.csv.gz', float_precision='round_trip', dtype={'cohort': str, 'SampleID': str})
    prototype = json.loads((run / 'discovery.jsonl').read_text().splitlines()[0])
    repeated_units, repeated_predictions, discoveries = [], [], []
    for seed in range(3):
        for fold in range(5):
            repeated_units.append(units.assign(seed=seed, fold=fold))
            repeated_predictions.append(predictions.assign(seed=seed, fold=fold))
            discoveries.append({**copy.deepcopy(prototype), 'seed': seed, 'fold': fold})
    return r.build_tables(run, pd.concat(repeated_units, ignore_index=True),
                          pd.concat(repeated_predictions, ignore_index=True), discoveries)


class ReportingTests(unittest.TestCase):
    def test_completed_gate_before_parsing_and_corruption(self):
        for defect in (None, 'missing', 'invalid', 'smoke', 'coverage', 'parent', 'auditor', 'source', 'input', 'config', 'symlink'):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as name:
                report, run, audit_path, config, audit = gate_fixture(Path(name))
                if defect == 'invalid': audit['valid'] = False
                elif defect == 'smoke': audit['scope'] = 'smoke'
                elif defect == 'coverage': audit['alpha_path_rows'] -= 1
                elif defect == 'parent': audit['E13_parent_audit_sha256'] = 'a' * 64
                elif defect == 'auditor': (report / 'audit.py').write_text('changed generated source')
                elif defect == 'source': audit['provenance']['source_sha256']['sample_retrieval_context_ac.py'] = 'a' * 64
                elif defect == 'input': (run / 'predictions.csv.gz').write_bytes(b'changed')
                elif defect == 'config':
                    config['status'] = 'running'
                    (run / 'config.json').write_text(json.dumps(config))
                    audit['input_sha256']['config.json'] = r.sha256(run / 'config.json')
                elif defect == 'symlink':
                    alias = run.parent / 'sample_retrieval_context_ac_symlink'
                    alias.symlink_to(run, target_is_directory=True)
                    audit['run'] = str(alias)
                audit_path.write_text(json.dumps(audit))
                expected = r.sha256(audit_path)
                if defect == 'missing': audit_path.unlink()
                with patch.object(r.pd, 'read_csv', side_effect=AssertionError('premature prediction parse')), \
                     patch.object(r.np, 'load', side_effect=AssertionError('premature artifact parse')):
                    if defect is None:
                        self.assertEqual(r.bound_full_run(report, expected)[0], run)
                    else:
                        with self.assertRaises(ValueError): r.bound_full_run(report, expected)

    def test_unequal_cohort_weights_sd_and_fixed_screen(self):
        _, (predictions, units, _), _ = generated.metric_fixture()
        units, predictions = pd.DataFrame(units), pd.DataFrame(predictions)
        summary, _ = r.summarize_arms(units)
        baseline = summary[(summary.arm == r.BASELINE) & (summary.scale == 'score_mae_cohort')].iloc[0]
        self.assertAlmostEqual(baseline['mean'], 2.632)
        self.assertAlmostEqual(baseline.sd_3_seed_means, .1)
        expected_sd = np.sqrt((5 * sum((seed / 10 - .1) ** 2 for seed in range(3))
                               + 3 * sum((fold / 1000 - .002) ** 2 for fold in range(5))) / 14)
        self.assertAlmostEqual(baseline.sd_15_unit_values, expected_sd)
        cohorts, residuals, means = r.cohort_error_tables(predictions)
        self.assertAlmostEqual(means.set_index('arm').loc[r.BASELINE, 'mae'], 2.632)
        self.assertAlmostEqual(units[units.arm == r.BASELINE].score_mae.mean(), 2.132)
        comparisons, differences, fixed, passes = r.primary_comparisons(units)
        self.assertEqual((len(comparisons), len(differences), len(fixed)), (24, 360, 7))
        self.assertFalse(passes)
        check = units.copy()
        check.loc[:, list(r.SCALES)] = 10.
        check.loc[check.arm == r.PRIMARY, list(r.SCALES)] = 9.
        self.assertTrue(r.primary_comparisons(check)[3])
        check.loc[(check.arm == r.COMPARATORS[-1]) & (check.seed == 2), 'score_mae_cohort'] = 9.
        self.assertFalse(r.primary_comparisons(check)[3])
        check.loc[(check.arm == r.COMPARATORS[-1]) & (check.seed == 2), 'score_mae_cohort'] = 10.
        check.loc[check.arm == r.PRIMARY, 'score_mae'] = 10.1
        self.assertFalse(r.primary_comparisons(check)[3])
        negative = pd.DataFrame({'arm': ['toy'] * 3, 'seed': [0] * 3, 'fold': [0] * 3,
                                 'cohort': ['one'] * 3, 'age': [20.] * 3, 'pred': [19., 19., 24.]})
        row = r.cohort_error_tables(negative)[0].iloc[0]
        self.assertAlmostEqual(row.remainder, -2 / 9)
        self.assertAlmostEqual(row.absolute_cohort_mean_residual, 2 / 3)
        self.assertAlmostEqual(row.mae, row.mean_centered_mae + row.remainder)

    def test_actual_generated_runner_reporting_schema(self):
        tables, passes = full_generated_tables()
        self.assertEqual(len(tables), 20)
        expected = {'arm_summary.csv': 26, 'seed_means.csv': 39, 'fixed_screen.csv': 7,
                    'selected_retrieval.csv': 105, 'alpha_selection_summary.csv': 7,
                    'neighbor_diagnostics_by_unit.csv': 120, 'neighbor_diagnostics_summary.csv': 64,
                    'neighbor_distance_quantiles_by_unit.csv': 120, 'retrieved_messages_by_unit.csv': 60,
                    'retrieved_messages_summary.csv': 8, 'permutation_diagnostics_by_unit.csv': 30}
        for name, count in expected.items(): self.assertEqual(len(tables[name]), count, name)
        self.assertTrue(np.allclose(tables['neighbor_diagnostics_summary.csv'].sd_3_seed_means, 0))
        for _, row in tables['alpha_selection_summary.csv'].iterrows():
            self.assertEqual(sum(row[f'selected_alpha_{a:g}_units'] for a in r.ALPHAS), 15)

    def test_neighbor_cohort_weights_and_message_rms(self):
        with tempfile.TemporaryDirectory() as name:
            run = Path(name)
            arrays = {}
            for role in ('validation', 'scoring'):
                arrays[role + '__cohorts'] = np.array(['large', 'large', 'small'])
                arrays[role + '__neighbor_target_minus_mlp_pred'] = np.array([-1., 1., 6.])
                for geometry in ('S', 'B'):
                    prefix = role + '__neighbors_' + geometry + '__'
                    arrays.update({prefix + 'squared_distance': np.repeat(np.array([[1.], [3.], [10.]]), 32, axis=1),
                                   prefix + 'boundary_distance': np.array([1., 3., 10.]),
                                   prefix + 'boundary_tie_total': np.array([1, 2, 4]),
                                   prefix + 'boundary_tie_selected': np.array([1, 1, 2]),
                                   prefix + 'max_cohort_share': np.array([.5, .5, 1.]),
                                   prefix + 'effective_cohorts': np.array([2., 2., 1.]),
                                   prefix + 'represented_cohorts': np.array([2, 2, 1])})
            np.savez_compressed(run / 'toy.npz', **arrays)
            discoveries = [{'seed': s, 'fold': f, 'artifact_path': 'toy.npz', 'bank_diagnostics': {'permutations': []}}
                           for s in range(3) for f in range(5)]
            tables = r.retrieval_tables(run, discoveries)
            values = tables['neighbor_diagnostics_by_unit.csv']
            sample = values[values.weighting == 'equal_query'].iloc[0]
            cohort = values[values.weighting == 'equal_query_cohort'].iloc[0]
            self.assertAlmostEqual(sample.mean_max_fitting_cohort_share, 2 / 3)
            self.assertAlmostEqual(cohort.mean_max_fitting_cohort_share, .75)
            self.assertAlmostEqual(sample.mean_selected_squared_distance, 14 / 3)
            self.assertAlmostEqual(cohort.mean_selected_squared_distance, 6)
            self.assertAlmostEqual(sample.crossing_boundary_tie_fraction, 2 / 3)
            self.assertAlmostEqual(cohort.crossing_boundary_tie_fraction, .75)
            values = tables['retrieved_messages_by_unit.csv']
            sample = values[values.weighting == 'equal_query'].iloc[0]
            cohort = values[values.weighting == 'equal_query_cohort'].iloc[0]
            self.assertAlmostEqual(sample[r.MESSAGE_METRICS[0]], 2.)
            self.assertAlmostEqual(cohort[r.MESSAGE_METRICS[0]], 3.)
            self.assertAlmostEqual(sample[r.MESSAGE_METRICS[1]], np.sqrt(38 / 3))
            self.assertAlmostEqual(cohort[r.MESSAGE_METRICS[1]], np.sqrt(18.5))

    def test_manifest_last_idempotence_and_collision(self):
        with tempfile.TemporaryDirectory() as name:
            output = Path(name) / 'report'
            tables = {'one.csv': pd.DataFrame({'x': [1., 2.]}), 'two.csv': pd.DataFrame({'label': ['same']})}
            manifest = r.write_outputs(output, tables, {'generated_only': True}, {'generated_only': True})
            r.write_outputs(output, tables, {'generated_only': True}, {'generated_only': True})
            self.assertEqual(json.loads((output / 'manifest.json').read_text()), manifest)
            for path, digest in manifest['outputs_sha256'].items(): self.assertEqual(r.sha256(output / path), digest)
            tables['two.csv'] = pd.DataFrame({'label': ['changed']})
            with self.assertRaises(ValueError): r.write_outputs(output, tables, {'generated_only': True}, {'generated_only': True})
            self.assertEqual(json.loads((output / 'manifest.json').read_text()), manifest)
            fresh = Path(name) / 'failure'
            original = r.put
            def fail(path, raw):
                self.assertFalse((fresh / 'manifest.json').exists())
                if path.name == 'two.csv': raise OSError('injected generated write failure')
                original(path, raw)
            with patch.object(r, 'put', side_effect=fail), self.assertRaises(OSError):
                r.write_outputs(fresh, tables, {}, {})
            self.assertFalse((fresh / 'manifest.json').exists())


if __name__ == '__main__':
    unittest.main()
