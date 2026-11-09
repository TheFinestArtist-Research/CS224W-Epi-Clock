"""Generated-only independent E16 audit tests; no project matrix or model imports."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import shutil
import datetime as dt
from types import SimpleNamespace
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import numpy as np

_spec = importlib.util.spec_from_file_location('e16_audit_under_test', Path(__file__).with_name('audit.py'))
a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a)


class NumericalChecks(unittest.TestCase):
    """Exercise the audit's independently derived numerical and weighting rules."""

    def test_observed_target_rows_and_moments(self):
        """Missing outcomes never become imputed fitting labels or eligibility."""
        raw = np.asarray([[.1, .2, .3], [.3, np.nan, .3], [.8, .6, .3], [np.nan, .9, .3]], np.float32)
        moments = a.observed_moments(raw)
        self.assertEqual(moments['count'].tolist(), [3, 3, 4])
        self.assertTrue(moments['constant'][2])
        self.assertEqual(moments['scale'][2], 1.)
        rows, X, y, xm, ym = a.target_problem(raw, moments, np.asarray([0, 2]), 1)
        self.assertEqual(rows.tolist(), [0, 2, 3])
        self.assertEqual(X.shape, (3, 2))
        self.assertTrue(np.isfinite(X).all())
        self.assertLess(abs(y.mean()), 1e-14)
        bad = raw.copy(); bad[:, 1] = np.nan
        with self.assertRaises(a.AuditError):
            a.observed_moments(bad)

    def test_ridge_and_elastic_dual_gap(self):
        """Closed-form one-variable optima give zero KKT and primal-dual gaps."""
        X = np.asarray([[-1.], [1.]])
        y = np.asarray([-2., 2.])
        ridge = a.optimality(X, y, np.asarray([2 / 1.3]), .3)
        self.assertLess(ridge['kkt_max_abs'], 1e-14)
        alpha = .2
        beta = np.asarray([(2 - alpha / 2) / (1 + alpha / 2)])
        en = a.optimality(X, y, beta, alpha, elastic=True)
        self.assertLess(en['kkt_max_abs'], 1e-14)
        self.assertLess(abs(en['dual_gap']), 1e-14)
        corrupted = a.optimality(X, y, beta + .01, alpha, elastic=True)
        self.assertGreater(corrupted['dual_gap'], en['dual_gap_upper'])
        self.assertGreater(corrupted['kkt_max_abs'], 1e-6)
        zero = a.optimality(X, y * 0, np.zeros(1), 0, elastic=True)
        self.assertEqual(zero['dual_gap'], 0.)

    def test_masks_rewires_and_target_order(self):
        """Fixed masks exclude all masked columns and swaps preserve incidence exactly."""
        support = np.asarray([19, 5, 2, 9, 12, 1, 0, 16, 11, 17, 18, 3, 4, 6, 7, 8, 10, 13, 14, 15])
        mask, available, targets = a.fixed_mask(0, 0, 0, support, 20, 6)
        self.assertEqual(targets.tolist(), [x for x in support if x in mask])
        self.assertEqual(set(available) & set(mask), set())
        edges = np.asarray([[0, 10], [1, 11], [2, 12], [3, 13]], np.int64)
        rewired, accepted = a.rewire_edges(edges, 20, 301000)
        self.assertGreater(accepted, 0)
        self.assertEqual(len(set(map(tuple, rewired))), len(edges))
        for axis in range(2):
            np.testing.assert_array_equal(np.bincount(edges[:, axis], minlength=20), np.bincount(rewired[:, axis], minlength=20))
        self.assertTrue(np.array_equal(rewired, a.rewire_edges(edges, 20, 301000)[0]))
        empty, count = a.rewire_edges(np.empty((0, 2), np.int64), 20, 1)
        self.assertEqual(empty.shape, (0, 2)); self.assertEqual(count, 0)

    def test_hierarchical_metrics_and_missing_truth(self):
        """Unequal cohort/target sizes cannot silently turn into pooled sample error."""
        truth = np.zeros((4, 2), np.float32)
        truth[0, 1] = np.nan
        truth[1:3, 1] = np.nan
        cohorts = np.asarray(['small', 'large', 'large', 'large'])
        pred = np.asarray([[1., .5], [0., .9], [0., .9], [0., 0.]])
        panel, targets, cells = a.recovery_metrics(truth, pred, cohorts, [2, 8])
        self.assertEqual(targets[0]['mse'], .5)
        self.assertEqual(targets[1]['mse'], 0.)
        self.assertEqual(panel['mse'], .25)
        self.assertEqual(panel['n_missing_truth'], 3)
        self.assertEqual(len([cell for cell in cells if not cell['scorable']]), 1)
        self.assertNotEqual(panel['mse'], float(np.nanmean((pred - truth) ** 2)))
        altered = pred.copy(); altered[:3, 1] = 999
        self.assertEqual(a.recovery_metrics(truth, altered, cohorts, [2, 8])[0]['mse'], panel['mse'])
        with self.assertRaises(a.AuditError):
            a.recovery_metrics(np.full((4, 2), np.nan, np.float32), pred, cohorts, [2, 8])

    def test_pca_observed_only_and_empty_query(self):
        """PCA uses observed A entries; empty queries and constant targets return means."""
        rng = np.random.default_rng(3)
        V, _ = np.linalg.qr(rng.normal(size=(20, 16)))
        moments = {'mean': np.full(20, .4), 'scale': np.full(20, .2), 'low': np.zeros(20, bool)}
        moments['low'][19] = True
        available, targets = np.arange(18), np.asarray([18, 19])
        query = np.full((3, 18), .5, np.float32)
        query[0] = np.nan; query[1, :15] = np.nan
        output, detail = a.pca_predict(query, available, targets, moments, np.zeros(20), V, .1)
        np.testing.assert_array_equal(output[0], [.4, .4])
        np.testing.assert_array_equal(output[:, 1], [.4, .4, .4])
        self.assertEqual([row['n_observed'] for row in detail], [0, 3, 18])
        zero_tau, _ = a.pca_predict(query, available, targets, moments, np.zeros(20), V, 0.)
        self.assertTrue(np.isfinite(zero_tau).all())

    def test_first_minimum_and_fixed_screen(self):
        """Ties select means, while every fixed comparator and seed gate must pass."""
        self.assertEqual(a.choose_candidate([.2, .2, .3]), (0, 2))
        scores = {(s, f): {m: (1. if m == 'real' else 1.1) for m in a.METHODS} for s in range(3) for f in range(5)}
        self.assertTrue(a.fixed_screen(scores)['advance'])
        scores[(2, 0)]['dense'] = 0.
        self.assertFalse(a.fixed_screen(scores)['advance'])
        for value in scores.values():
            value['mean'] = 0.
        self.assertIsNone(a.fixed_screen(scores)['comparisons'][-1]['relative_reduction'])

    def test_source_block_nan_bytes_and_mutation(self):
        """Selected-block checks include order, original missingness and exact values."""
        raw = np.arange(60, dtype=np.float32).reshape(10, 6) / 60
        raw[1, 2] = np.nan
        rows, columns = np.asarray([4, 1, 8], np.int64), np.asarray([2, 0, 3], np.int64)
        saved = np.ascontiguousarray(raw[np.ix_(rows, columns)])
        a.compare_original_block(raw, saved, rows, columns)
        changed = saved.copy(); changed[1, 0] = .2
        with self.assertRaises(a.AuditError):
            a.compare_original_block(raw, changed, rows, columns)
        with self.assertRaises(a.AuditError):
            a.compare_original_block(raw, saved, rows[::-1], columns)

    def test_report_union_and_success_marker_last(self):
        """Actual report serialization cannot leave success after any CSV failure."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a.write_report(root / 'good', {'valid': True}, {'heterogeneous.csv': [{'x': 1}, {'x': 2, 'extra': .1}]})
            self.assertEqual(json.loads((root / 'good/audit.json').read_text()), {'valid': True})
            self.assertIn('extra', (root / 'good/heterogeneous.csv').read_text())
            with patch.object(a, 'write_csv', side_effect=OSError('generated serialization failure')):
                with self.assertRaises(OSError):
                    a.write_report(root / 'bad', {'valid': True}, {'table.csv': [{'x': 1}]})
            self.assertFalse((root / 'bad/audit.json').exists())



def retained_fixture(root):
    """Relocate a generated-only runner capture and bind explicit synthetic launcher/source evidence."""
    origin = Path('/tmp/e16_runner_generated_final/masked_probe_context_ac_generated_full')
    if not origin.exists():
        raise unittest.SkipTest('Retained generated E16 fixture absent; no project fallback')
    run = root / 'generated_run'
    shutil.copytree(origin, run)
    config = json.loads((run / 'config.json').read_text())
    source = root / 'src'; source.mkdir()
    for name in config['source_sha256']:
        shutil.copyfile(a.e8.REPO / 'src' / name, source / name)
    config['source_sha256'] = {name: a.sha(source / name) for name in config['source_sha256']}
    config['dependencies_sha256'] = a.e8.mapping_hash({k: v for k, v in config['source_sha256'].items() if k != 'masked_probe_context_ac.py'})
    command = ['python', str(source / 'masked_probe_context_ac.py'), '--scope', 'full', '--out', str(run),
               '--expected-script-sha256', config['source_sha256']['masked_probe_context_ac.py'],
               '--expected-dependencies-sha256', config['dependencies_sha256']]
    config['command'], config['run'] = a.shlex.join(command), str(run)
    (run / 'config.json').write_text(json.dumps(config))
    completion = json.loads((run / 'completion.json').read_text())
    completion['source_sha256'] = config['source_sha256']
    completion['config_sha256'] = a.sha(run / 'config.json')
    manifest = json.loads((run / 'manifest.json').read_text())
    manifest['files']['config.json'] = {'bytes': (run / 'config.json').stat().st_size, 'sha256': a.sha(run / 'config.json')}
    (run / 'manifest.json').write_text(json.dumps(manifest))
    completion['manifest_sha256'] = a.sha(run / 'manifest.json')
    (run / 'completion.json').write_text(json.dumps(completion))
    launcher = root / 'launcher.py'; launcher.write_text('# Synthetic completion evidence; never executed.\n')
    status = root / 'launcher_status.json'
    start = (a.e8.utc(config['created_at']) - dt.timedelta(seconds=1)).isoformat()
    end = (a.e8.utc(completion['completed_at']) + dt.timedelta(seconds=1)).isoformat()
    status.write_text(json.dumps({'state': 'completed', 'returncode': 0, 'timed_out': False, 'command': command,
                                 'started_at': start, 'finished_at': end, 'deadline': '2026-11-09T08:58:46+00:00',
                                 'elapsed_seconds': (a.e8.utc(end) - a.e8.utc(start)).total_seconds()}))
    source_manifest = root / 'source_manifest.json'
    source_manifest.write_text(json.dumps({'files': {'src/' + k: v for k, v in config['source_sha256'].items()}, 'launcher_sha256': a.sha(launcher)}))
    parent = config['parent_e14']; original = config['original_input_metadata']
    return SimpleNamespace(run=run, scope='full', output=root / 'audit_output', max_seconds=120., source_root=source,
                           expected_script_sha256=config['source_sha256']['masked_probe_context_ac.py'], launcher_source=launcher,
                           launcher_status=status, launcher_status_sha256=a.sha(status), source_manifest=source_manifest,
                           source_manifest_sha256=a.sha(source_manifest), e14_run=Path(parent['runtime_root']),
                           e14_audit=Path(parent['audit_path']), e14_audit_sha256=parent['audit_sha256'],
                           e14_launcher_status=Path(parent['launcher_status_path']), input_metadata=Path(original['metadata_path']),
                           input_metadata_sha256=original['metadata_sha256'], processed_dir=Path(original['runtime_root']))


def generated_overrides(opts):
    """Replace only explicit generated provenance/count constants, never audit mathematics."""
    stack = ExitStack()
    for key, value in {'PARENT_AUDIT_SHA': opts.e14_audit_sha256, 'INPUT_METADATA_SHA': opts.input_metadata_sha256,
                       'N_SCREEN': 24, 'N_MASK': 3, 'TARGET_TOTAL': {'full': 135, 'smoke': 9},
                       'SCORING_VALUES': {'full': 6300, 'smoke': 420}}.items():
        stack.enter_context(patch.object(a, key, value))
    return stack


class RetainedRunnerChecks(unittest.TestCase):
    """Replay actual generated runner artifacts without importing model implementations."""

    def test_actual_generated_complete_pipeline(self):
        """All15 units,525 choices paths and every coefficient/query/metric pass independent replay."""
        with tempfile.TemporaryDirectory() as temp:
            opts = retained_fixture(Path(temp))
            with generated_overrides(opts), a.threadpool_limits(limits=4):
                report = a.execute(opts)
            self.assertTrue(report['valid'])
            self.assertEqual(report['counts']['selection_path_rows'], 525)
            self.assertEqual(report['counts']['selections'], 105)
            self.assertEqual(report['counts']['scoring_prediction_values'], 6300)
            self.assertTrue((opts.output / 'audit.json').exists())
            self.assertGreater(report['independently_replayed_solver_coefficients'], 0)



class CorruptionChecks(unittest.TestCase):
    """Reject changed states, labels, topology and provenance using generated captures only."""

    def test_regression_graph_and_missing_target_corruptions(self):
        """Direct numerical replay detects corrupt coefficients, gaps, row masks and graph degrees."""
        root = Path('/tmp/e16_runner_generated_final/masked_probe_context_ac_generated_full')
        if not root.exists():
            self.skipTest('Generated fixture absent; no project fallback')
        folder = root / 'artifacts/s0_f0'
        raw = a.load_npz(folder / 'raw_fit.npz', permit_raw=True)['raw_beta_F']
        reference = a.load_npz(folder / 'reference.npz')
        panel = a.load_npz(folder / 'panel_0.npz')
        mask = a.jsonl_rows(root / 'masks.jsonl')[0]
        moments = a.observed_moments(raw)
        mutations = [
            ('panel__target_observed', (0, 0), 1 - panel['panel__target_observed'][0, 0]),
            ('panel__dense__coefficient', (1, 0, 0), panel['panel__dense__coefficient'][1, 0, 0] + .01),
            ('panel__enet__certificate', (1, 0, 5), 1.),
            ('panel__enet__alpha', (1, 0), panel['panel__enet__alpha'][1, 0] * 2),
            ('panel__real__source_degree', (0,), panel['panel__real__source_degree'][0] + 1),
            ('panel__rew0__edges', (0, 0), int(mask['target_positions'][0])),
            ('panel__source_center', (0, 0), panel['panel__source_center'][0, 0] + .01),
            ('panel__target_group', (0,), 999),
        ]
        with a.threadpool_limits(limits=4):
            a.panel_checks(raw, moments, reference, panel, mask)
            for name, location, value in mutations:
                changed = {key: array.copy() for key, array in panel.items()}
                changed[name][location] = value
                with self.subTest(field=name), self.assertRaises(a.AuditError):
                    a.panel_checks(raw, moments, reference, changed, mask)
        changed = {key: array.copy() for key, array in reference.items()}
        changed['ref__pca_loadings'][0, 0] += .01
        with self.assertRaises(a.AuditError):
            a.reference_checks(raw, changed, reference['ref__global_columns'], reference['ref__fit_rows'])

    def test_completion_manifest_parent_and_selection_barrier(self):
        """Missing completion, stale files, bad source pins and early scoring fail before replay."""
        with tempfile.TemporaryDirectory() as temp:
            opts = retained_fixture(Path(temp))
            with generated_overrides(opts):
                config, completion, manifest, axes, _ = a.basic_completion(opts)
                a.manifest_checks(opts.run, manifest, completion, config, axes)
                a.parent_checks(opts, config)
                a.barrier_checks(opts.run, config, completion, axes)
                source = opts.source_root / 'masked_probe_ac.py'
                previous = source.read_bytes(); source.write_bytes(previous + b'\n# Changed\n')
                with self.assertRaises(a.AuditError):
                    a.basic_completion(opts)
                source.write_bytes(previous)
                target = opts.run / 'selections.csv'
                before = target.read_bytes(); target.write_bytes(before + b'\n')
                with self.assertRaises(a.AuditError):
                    a.manifest_checks(opts.run, manifest, completion, config, axes)
                target.write_bytes(before)
                events_file = opts.run / 'events.jsonl'
                events = a.jsonl_rows(events_file)
                events[0]['stage'] = 'scoring_prediction'
                events[0].update(seed=0, fold=0, panel=1, method='real', candidate_index=0)
                events_file.write_text(''.join(json.dumps(row) + '\n' for row in events))
                with self.assertRaises(a.AuditError):
                    a.barrier_checks(opts.run, config, completion, axes)
                parent_copy = Path(temp) / 'relocated_parent'
                shutil.copytree(opts.e14_run, parent_copy)
                opts.e14_run = parent_copy
                a.parent_checks(opts, config)
                (parent_copy / 'alpha_path.csv').write_text('changed synthetic parent')
                with self.assertRaises(a.AuditError):
                    a.parent_checks(opts, config)
                (opts.run / 'completion.json').unlink()
                with patch.object(a, 'original_inputs', side_effect=AssertionError('must not read originals')):
                    with self.assertRaises(FileNotFoundError):
                        a.execute(opts)

    def test_query_diagnostics_table_counts_and_unsafe_inputs(self):
        """Changed query evidence, malformed CSV coverage and unsafe archives fail."""
        expected = [{'method': 'real', 'count': 2, 'eligible': True, 'mse': .2, 'undefined': None}]
        actual = [{'method': 'real', 'count': '2', 'eligible': 'True', 'mse': '.2', 'undefined': ''}]
        a.compare_table(actual, expected, ('method',), 'generated')
        for mutate in (lambda rows: rows.append(dict(rows[0])), lambda rows: rows[0].update(count='2.1'),
                       lambda rows: rows[0].update(eligible='yes'), lambda rows: rows[0].update(mse='nan'),
                       lambda rows: rows[0].update(undefined='0')):
            bad = copy.deepcopy(actual); mutate(bad)
            with self.assertRaises(a.AuditError):
                a.compare_table(bad, expected, ('method',), 'generated')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = root / 'bad.npz'
            np.savez(path, unsafe=np.asarray([{'x': 1}], object))
            with self.assertRaises(ValueError):
                a.load_npz(path)
            np.savez(path, derived=np.asarray([np.nan]))
            with self.assertRaises(a.AuditError):
                a.load_npz(path, permit_raw=True)
            link = root / 'link.npz'; link.symlink_to(path)
            with self.assertRaises(a.AuditError):
                a.load_npz(link)
        evidence = {'query__pca_cutoff': np.asarray([.1]), 'query__available_observed_count': np.asarray([2])}
        for name in evidence:
            changed = {key: value.copy() for key, value in evidence.items()}; changed[name][0] += 1
            with self.assertRaises(a.AuditError):
                a.query_evidence(changed, evidence)

    def test_actual_execute_serialization_failure_has_no_success_marker(self):
        """A late CSV failure after numerical replay cannot leave a success marker."""
        with tempfile.TemporaryDirectory() as temp:
            opts = retained_fixture(Path(temp))
            with generated_overrides(opts), a.threadpool_limits(limits=4), patch.object(a, 'write_csv', side_effect=OSError('generated late failure')):
                with self.assertRaises(OSError):
                    a.execute(opts)
            self.assertFalse((opts.output / 'audit.json').exists())


if __name__ == '__main__':
    unittest.main()
