"""Generated-only tests for the separately bound E16 numerical-revision auditor."""
import copy
import datetime as dt
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

_spec = importlib.util.spec_from_file_location('polished_e16_audit_test', Path(__file__).with_name('audit.py'))
a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a)
_oldspec = importlib.util.spec_from_file_location('polished_e16_frozen_tests', a.ORIGINAL_AUDITOR.with_name('test_audit.py'))
oldtests = importlib.util.module_from_spec(_oldspec)
_oldspec.loader.exec_module(oldtests)


class InheritedNumericalChecks(oldtests.NumericalChecks):
    """Retain all eight frozen independent scientific/serialization regression groups."""


def trace_fixture(mode='reject'):
    """Build tiny exact quadratic cases with independently constructed numerical traces."""
    x0 = np.asarray([-1., -1., 1., 1.] * 2)
    x1 = np.asarray([-1., 1., -1., 1.] * 2)
    raw = np.column_stack([.5 + .25*x0, .5 + .25*x1, .5 + .125*x0 + .125*x1]).astype(np.float32)
    moments = a.observed_moments(raw)
    _, X, y, _, _ = a.original.target_problem(raw, moments, np.asarray([0, 1]), 2)
    gram, cross = X.T @ X / len(y), X.T @ y / len(y)
    amax = float(np.max(np.abs(cross))) / .5
    panel = {'panel__available_positions': np.asarray([0, 1]), 'panel__target_positions': np.asarray([2]),
             'panel__enet__coefficient': np.zeros((5, 1, 2)), 'panel__enet__certificate': np.zeros((5, 1, 8)),
             'panel__enet__alpha': np.zeros((5, 1)), 'panel__enet__route': np.full((5, 1), 'solver', dtype='U16'),
             'panel__enet__solver_route': np.full((5, 1), 'analytic', dtype='U16')}
    panel['panel__enet__route'][0] = 'mean'
    for name in ('accepted_cd_index', 'accepted_polish_index'):
        panel['panel__enet__' + name] = np.full((5, 1), -1, np.int64)
    for name in ('stage_count', 'total_iterations'):
        panel['panel__enet__' + name] = np.zeros((5, 1), np.int64)
    panel['panel__enet__last_sklearn_gap'] = np.zeros((5, 1))
    cds, polishes, previous = [], [], np.zeros(2)
    for ci, fraction in enumerate(a.EN, 1):
        alpha = fraction * amax
        panel['panel__enet__alpha'][ci, 0] = alpha
        optimum = np.linalg.solve(gram + .5*alpha*np.eye(2), cross - .5*alpha)
        first = optimum.copy()
        if ci == 1 and mode != 'cd':
            first = .9 * optimum if mode == 'polish' else np.asarray([.8*optimum[0], 0.])
            if mode == 'sign_reject':
                first = np.asarray([-.8*optimum[0], 0.])
            if mode == 'empty':
                first = np.zeros(2)
        initial, cumulative, block_count = previous.copy(), 0, 0
        for block, beta in enumerate((first, optimum), 1):
            block_count += 1
            index = len(cds)
            iterations = 3 if np.array_equal(beta, optimum) else 1000
            cumulative += iterations
            cert, passed = a.direct_certificate(X, y, beta, alpha, cumulative)
            cd = {'target_index': 0, 'candidate_index': ci, 'block_index': block, 'iterations': iterations,
                  'cumulative_iterations': cumulative, 'reported_dual_gap': float(cert[5]),
                  'warning_count': int(not passed), 'warning_text': '' if passed else 'Generated ConvergenceWarning',
                  'input_coefficient_sha256': a.e8.array_hash(initial), 'coefficient': beta.copy(), 'certificate': cert,
                  'pass': passed, 'polish_index': -1, 'empty_support_skipped': False}
            cds.append(cd)
            accepted_kind, accepted_beta, accepted_cert, accepted_polish = None, None, None, -1
            if passed:
                accepted_kind, accepted_beta, accepted_cert = 'cd', beta, cert
            elif not np.any(beta):
                cd['empty_support_skipped'] = True
            else:
                active = np.flatnonzero(beta)
                trial = np.zeros(2)
                trial[active] = np.linalg.solve(gram[np.ix_(active, active)] + .5*alpha*np.eye(len(active)),
                                                 cross[active] - .5*alpha*np.sign(beta[active]))
                tc, cp = a.direct_certificate(X, y, trial, alpha, cumulative)
                sign = bool(np.all(np.sign(beta[active]) * trial[active] > 0))
                allowance = 1e-12 * max(1., abs(float(cert[2])))
                op = bool(tc[2] <= cert[2] + allowance)
                take = sign and cp and op
                child = len(polishes); cd['polish_index'] = child
                polishes.append({'target_index': 0, 'candidate_index': ci, 'parent_cd_index': index,
                                 'coefficient': trial, 'certificate': tc, 'sign_preserved': sign,
                                 'inactive_zero': True, 'objective_delta': float(tc[2] - cert[2]),
                                 'objective_allowance': allowance, 'objective_pass': op,
                                 'certificate_pass': cp, 'accepted': take})
                if take:
                    accepted_kind, accepted_beta, accepted_cert, accepted_polish = 'polish', trial, tc, child
            if accepted_kind:
                for name, value in (('solver_route', accepted_kind), ('accepted_cd_index', index),
                                    ('accepted_polish_index', accepted_polish), ('stage_count', block_count),
                                    ('total_iterations', cumulative), ('last_sklearn_gap', cd['reported_dual_gap'])):
                    panel['panel__enet__' + name][ci, 0] = value
                panel['panel__enet__coefficient'][ci, 0] = accepted_beta
                panel['panel__enet__certificate'][ci, 0] = accepted_cert
                previous = accepted_beta.copy()
                break
            initial = beta.copy()
    names = {'cd': ('target_index', 'candidate_index', 'block_index', 'iterations', 'cumulative_iterations',
                    'reported_dual_gap', 'warning_count', 'warning_text', 'input_coefficient_sha256',
                    'coefficient', 'certificate', 'pass', 'polish_index', 'empty_support_skipped'),
             'polish': ('target_index', 'candidate_index', 'parent_cd_index', 'coefficient', 'certificate',
                        'sign_preserved', 'inactive_zero', 'objective_delta', 'objective_allowance',
                        'objective_pass', 'certificate_pass', 'accepted')}
    flags = {'pass', 'empty_support_skipped', 'sign_preserved', 'inactive_zero', 'objective_pass', 'certificate_pass', 'accepted'}
    integer_fields = {'target_index', 'candidate_index', 'block_index', 'iterations', 'cumulative_iterations',
                      'warning_count', 'polish_index', 'parent_cd_index'}
    for kind, rows in (('cd', cds), ('polish', polishes)):
        for name in names[kind]:
            dtype = np.uint8 if name in flags else np.int64 if name in integer_fields else np.str_ if name in ('warning_text', 'input_coefficient_sha256') else np.float64
            values = np.asarray([row[name] for row in rows], dtype=dtype)
            if name == 'coefficient':
                values = values.reshape(-1, 2)
            elif name == 'certificate':
                values = values.reshape(-1, 8)
            panel['panel__enet__stage__' + kind + '_' + name] = values
    return raw, moments, panel


class TraceChecks(unittest.TestCase):
    """Reject misleading numerical acceptance/state evidence independently of the solver."""

    def test_all_numerical_routes(self):
        """CD, accepted polish, rejected polish/signs and empty-support continuation pass."""
        for mode in ('cd', 'polish', 'reject', 'sign_reject', 'empty'):
            with self.subTest(route=mode):
                raw, moments, panel = trace_fixture(mode)
                rows = a.solver_trace_checks(raw, moments, panel)
                self.assertEqual(len(rows), 4)
                self.assertEqual(rows[0]['accepted_method'], 'polish' if mode == 'polish' else 'cd')

    def test_corrupted_continuation_acceptance_and_bounds(self):
        """Changing input state, support, flags, certificates or block links is rejected."""
        raw, moments, panel = trace_fixture('reject')
        mutations = [
            ('stage__cd_input_coefficient_sha256', (1,), a.e8.array_hash(panel['panel__enet__stage__polish_coefficient'][0])),
            ('stage__cd_iterations', (0,), 1001), ('stage__cd_cumulative_iterations', (0,), 50001),
            ('stage__cd_block_index', (1,), 3), ('stage__cd_warning_count', (0,), 0),
            ('stage__cd_pass', (0,), 1), ('stage__cd_certificate', (0, 5), 0.),
            ('stage__polish_parent_cd_index', (0,), 1), ('stage__polish_accepted', (0,), 1),
            ('stage__polish_coefficient', (0, 1), .01), ('accepted_cd_index', (1, 0), 0),
            ('total_iterations', (1, 0), 1), ('coefficient', (1, 0, 0), 0.),
        ]
        for name, location, value in mutations:
            changed = {key: array.copy() for key, array in panel.items()}
            changed['panel__enet__' + name][location] = value
            with self.subTest(field=name), self.assertRaises(a.AuditError):
                a.solver_trace_checks(raw, moments, changed)
        raw, moments, panel = trace_fixture('polish')
        panel['panel__enet__stage__cd_input_coefficient_sha256'][1] = a.e8.array_hash(panel['panel__enet__stage__cd_coefficient'][0])
        with self.assertRaises(a.AuditError):
            a.solver_trace_checks(raw, moments, panel)

    def test_direct_signed_dual_is_independent_and_uncertified_trial_rejected(self):
        """Augmented dual agrees with the frozen formula at both optimum and off optimum."""
        X, y = np.asarray([[-1.], [1.]]), np.asarray([-2., 2.])
        for beta in (np.asarray([1.9/1.1]), np.asarray([.7]), np.zeros(1)):
            cert, valid = a.direct_certificate(X, y, beta, .2, 3)
            old = a.original.optimality(X, y, beta, .2, elastic=True)
            self.assertAlmostEqual(cert[5], old['dual_gap'], places=13)
            self.assertEqual(valid, bool(old['dual_gap'] <= old['dual_gap_upper'] and old['kkt_max_abs'] <= 1e-6))
        raw, moments, panel = trace_fixture('reject')
        panel['panel__enet__stage__polish_coefficient'][0, 0] += .001
        with self.assertRaisesRegex(a.AuditError, 'single signed active-support solve'):
            a.solver_trace_checks(raw, moments, panel)


def retained_fixture(root):
    """Relocate only generated runner artifacts and synthesize explicit launch provenance."""
    origin = Path('/tmp/e16_polished_runner_generated_initial/masked_probe_polished_context_ac_generated_full')
    if not origin.exists():
        raise unittest.SkipTest('Generated revised fixture absent; no project fallback')
    run = root / 'generated_run'; shutil.copytree(origin, run)
    config = json.loads((run / 'config.json').read_text())
    source = root / 'src'; source.mkdir()
    for name in config['source_sha256']:
        shutil.copyfile(a.REPO / 'src' / name, source / name)
    config['source_sha256'] = {name: a.sha(source / name) for name in config['source_sha256']}
    config['dependencies_sha256'] = a.e8.mapping_hash({k: v for k, v in config['source_sha256'].items() if k != a.RUNNER})
    command = ['python', str(source / a.RUNNER), '--scope', 'full', '--out', str(run),
               '--expected-script-sha256', config['source_sha256'][a.RUNNER],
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
    launcher = root / 'launcher.py'; launcher.write_text('# Generated evidence only; never executed.\n')
    status = root / 'launcher_status.json'
    start = (a.e8.utc(config['created_at']) - dt.timedelta(seconds=1)).isoformat()
    end = (a.e8.utc(completion['completed_at']) + dt.timedelta(seconds=1)).isoformat()
    status.write_text(json.dumps({'state': 'completed', 'returncode': 0, 'timed_out': False, 'command': command,
                                 'started_at': start, 'finished_at': end, 'deadline': '2026-11-09T08:58:46+00:00',
                                 'elapsed_seconds': (a.e8.utc(end) - a.e8.utc(start)).total_seconds()}))
    source_manifest = root / 'source_manifest.json'
    files = a.import_closure()
    files.update({'src/' + k: v for k, v in config['source_sha256'].items()})
    source_manifest.write_text(json.dumps({'files': files, 'launcher_sha256': a.sha(launcher)}))
    parent, original = config['parent_e14'], config['original_input_metadata']
    return SimpleNamespace(run=run, scope='full', output=root / 'audit_output', max_seconds=55., source_root=source,
                           expected_script_sha256=config['source_sha256'][a.RUNNER], launcher_source=launcher,
                           launcher_status=status, launcher_status_sha256=a.sha(status), source_manifest=source_manifest,
                           source_manifest_sha256=a.sha(source_manifest), e14_run=Path(parent['runtime_root']),
                           e14_audit=Path(parent['audit_path']), e14_audit_sha256=parent['audit_sha256'],
                           e14_launcher_status=Path(parent['launcher_status_path']), input_metadata=Path(original['metadata_path']),
                           input_metadata_sha256=original['metadata_sha256'], processed_dir=Path(original['runtime_root']))


def generated_overrides(opts):
    """Override only the new auditor's explicitly synthetic provenance/count constants."""
    stack = ExitStack()
    for key, value in {'PARENT_AUDIT_SHA': opts.e14_audit_sha256, 'INPUT_METADATA_SHA': opts.input_metadata_sha256,
                       'N_SCREEN': 24, 'N_MASK': 3, 'TARGET_TOTAL': {'full': 135, 'smoke': 9},
                       'SCORING_VALUES': {'full': 6300, 'smoke': 420}}.items():
        stack.enter_context(patch.object(a, key, value))
    return stack


class RetainedRunnerChecks(unittest.TestCase):
    """Replay real serialization of the generated revised runner without model imports."""

    def test_actual_complete_pipeline_and_original_unchanged(self):
        """All original scientific checks plus every numerical stage pass on15 generated units."""
        constants = (a.original.PLAN_SHA, a.original.PARENT_AUDIT_SHA, a.original.N_SCREEN, a.original.N_MASK)
        with tempfile.TemporaryDirectory() as temp:
            opts = retained_fixture(Path(temp))
            with generated_overrides(opts), a.threadpool_limits(limits=4):
                report = a.execute(opts)
            self.assertTrue(report['valid'])
            self.assertEqual(report['counts']['selection_path_rows'], 525)
            self.assertEqual(report['counts']['selections'], 105)
            self.assertEqual(report['counts']['scoring_prediction_values'], 6300)
            self.assertEqual(len(a.csv_rows(opts.output / 'solver_trace_diagnostics.csv')), 516)
            self.assertTrue((opts.output / 'audit.json').exists())
        self.assertEqual(constants, (a.original.PLAN_SHA, a.original.PARENT_AUDIT_SHA, a.original.N_SCREEN, a.original.N_MASK))
        self.assertEqual(a.sha(a.ORIGINAL_AUDITOR), a.ORIGINAL_AUDITOR_SHA)

    def test_completion_provenance_closure_and_stale_parent(self):
        """Missing completion, original lineage, transitive imports and stale parent all fail closed."""
        with tempfile.TemporaryDirectory() as temp:
            opts = retained_fixture(Path(temp))
            with generated_overrides(opts):
                config, completion, manifest, axes, _ = a.basic_completion(opts)
                a.manifest_checks(opts.run, manifest, completion, config, axes)
                a.parent_checks(opts, config)
                a.barrier_checks(opts.run, config, completion, axes)
                sm = json.loads(opts.source_manifest.read_text())
                key = next(k for k in sm['files'] if k.endswith('ac_masked_probe_recovery_20261108/audit.py'))
                removed = sm['files'].pop(key)
                opts.source_manifest.write_text(json.dumps(sm)); opts.source_manifest_sha256 = a.sha(opts.source_manifest)
                with self.assertRaisesRegex(a.AuditError, 'import closure'):
                    a.basic_completion(opts)
                sm['files'][key] = removed
                opts.source_manifest.write_text(json.dumps(sm)); opts.source_manifest_sha256 = a.sha(opts.source_manifest)
                original_config = (opts.run / 'config.json').read_bytes()
                config['original_e16_complete'] = True
                (opts.run / 'config.json').write_text(json.dumps(config))
                with self.assertRaisesRegex(a.AuditError, 'lineage'):
                    a.basic_completion(opts)
                (opts.run / 'config.json').write_bytes(original_config)
                parent_copy = Path(temp) / 'parent'; shutil.copytree(opts.e14_run, parent_copy)
                opts.e14_run = parent_copy
                a.parent_checks(opts, config)
                (parent_copy / 'alpha_path.csv').write_text('changed generated parent')
                with self.assertRaises(a.AuditError):
                    a.parent_checks(opts, config)
                (opts.run / 'completion.json').unlink()
                with patch.object(a, 'original_inputs', side_effect=AssertionError('original source must stay unread')):
                    with self.assertRaises(FileNotFoundError):
                        a.execute(opts)

    def test_actual_execute_failure_has_no_success_marker(self):
        """An actual late output failure after complete replay cannot publish success."""
        with tempfile.TemporaryDirectory() as temp:
            opts = retained_fixture(Path(temp))
            # The frozen pure writer uses its own namespace; intercept its I/O only in this test.
            with generated_overrides(opts), a.threadpool_limits(limits=4), patch.object(a.original, 'write_csv', side_effect=OSError('generated serialization failure')):
                with self.assertRaisesRegex(OSError, 'generated serialization'):
                    a.execute(opts)
            self.assertFalse((opts.output / 'audit.json').exists())

    def test_saved_generated_polish_assembly(self):
        """Production ragged assembly retains every finite trial, global link and warm start."""
        path = Path('/tmp/e16_polish_assembly_fixture/assembly_fixture.npz')
        if not path.exists():
            self.skipTest('Generated targeted assembly absent; no project fallback')
        arrays = a.load_npz(path)
        X, y = arrays['fixture__X_centered'], arrays['fixture__y_centered']
        prefix = 'panel__enet__stage__'
        self.assertEqual(len(arrays[prefix + 'cd_coefficient']), 6)
        self.assertEqual(len(arrays[prefix + 'polish_coefficient']), 6)
        for index, beta in enumerate(arrays[prefix + 'cd_coefficient']):
            target, ci = int(arrays[prefix + 'cd_target_index'][index]), int(arrays[prefix + 'cd_candidate_index'][index])
            alpha = float(arrays['panel__enet__alpha'][ci, target])
            cert, passed = a.direct_certificate(X, y, beta, alpha, int(arrays[prefix + 'cd_cumulative_iterations'][index]))
            a.check_certificate(arrays[prefix + 'cd_certificate'][index], cert, 'targeted generated CD')
            self.assertEqual(passed, bool(arrays[prefix + 'cd_pass'][index]))
            child = int(arrays[prefix + 'cd_polish_index'][index])
            self.assertEqual(int(arrays[prefix + 'polish_parent_cd_index'][child]), index)
            trial = arrays[prefix + 'polish_coefficient'][child]
            tc, cp = a.direct_certificate(X, y, trial, alpha, int(cert[6]))
            a.check_certificate(arrays[prefix + 'polish_certificate'][child], tc, 'targeted generated polish')
            active = np.flatnonzero(beta)
            residual = X[:, active].T @ (X[:, active] @ trial[active] - y) / len(y) + .5*alpha*trial[active] + .5*alpha*np.sign(beta[active])
            self.assertLess(float(np.max(np.abs(residual))), 1e-12)
            self.assertEqual(cp, bool(arrays[prefix + 'polish_certificate_pass'][child]))
            if not arrays[prefix + 'polish_accepted'][child]:
                self.assertEqual(arrays[prefix + 'cd_input_coefficient_sha256'][index+1], a.e8.array_hash(beta))
                self.assertNotEqual(arrays[prefix + 'cd_input_coefficient_sha256'][index+1], a.e8.array_hash(trial))
        self.assertEqual(int(arrays[prefix + 'polish_accepted'].sum()), 3)


if __name__ == '__main__':
    unittest.main()
