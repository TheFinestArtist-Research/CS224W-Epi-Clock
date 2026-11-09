"""Generated-only tests for the independent active-set E16 auditor."""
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

_spec = importlib.util.spec_from_file_location('active_e16_audit_test', Path(__file__).with_name('audit.py'))
a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a)
_oldspec = importlib.util.spec_from_file_location('polished_e16_frozen_tests', a.ORIGINAL_AUDITOR.with_name('test_audit.py'))
oldtests = importlib.util.module_from_spec(_oldspec)
_oldspec.loader.exec_module(oldtests)


class InheritedNumericalChecks(oldtests.NumericalChecks):
    """Retain all eight frozen independent scientific/serialization regression groups."""


def retained_fixture(root):
    """Relocate only generated runner artifacts and synthesize explicit launch provenance."""
    origin = Path('/tmp/e16_active_runner_generated_1/masked_probe_active_context_ac_generated_full')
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
            self.assertGreater(len(a.csv_rows(opts.output / 'solver_trace_diagnostics.csv')), 0)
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



def active_fixture(stationary=False):
    """Construct a closed-form orthogonal toy with tied removal, admission and exact optima."""
    x0 = np.asarray([-1., -1., 1., 1.] * 2)
    x1 = np.asarray([-1., 1., -1., 1.] * 2)
    raw = np.column_stack([.5+.25*x0, .5+.25*x1, .5+.125*(x0+x1)]).astype(np.float32)
    moments = a.observed_moments(raw)
    _, _, X, Y, gram, cross = next(a.grouped_problems(raw, moments, np.asarray([0, 1]), np.asarray([2])))
    y = Y[:, 0]; q = cross[:, 0]/len(y); source_ids = np.asarray([90, 10, 120], np.int64)
    alpha_max = float(np.max(np.abs(cross[:, 0])))/(len(y)*.5)
    alpha = a.EN[0]*alpha_max
    diagonal = np.diag(gram)/len(y)+.5*alpha
    optimum = (q-.5*alpha)/diagonal
    cd_beta = np.asarray([0., optimum[1]]) if stationary else np.asarray([-.2, -.2])
    rows = []

    def add(before, W, S, proposed, after, AW, AS, action, entrant=-1, entering=-1, hit=(), step=0.):
        """Encode one analytically specified transition without running any model helper."""
        W, S, AW, AS = map(np.asarray, (W, S, AW, AS))
        W, AW = W.astype(np.int64), AW.astype(np.int64)
        S, AS = S.astype(np.int8), AS.astype(np.int8)
        bc, bp, bg = a.direct_state(X, y, before, alpha, 1000)
        ac, ap, ag = a.direct_state(X, y, after, alpha, 1000)
        crossing = W[(before[W] != 0.) & (S*proposed[W] <= 0.)] if len(W) else np.empty(0, np.int64)
        ratios = before[crossing]/(before[crossing]-proposed[crossing])
        direction = proposed[W]-before[W]
        sub = gram[np.ix_(W, W)]/len(y)+.5*alpha*np.eye(len(W))
        decrement = float(step*((sub@before[W]-q[W]+.5*alpha*S)@direction)+.5*step*step*(direction@(sub@direction))) if step else 0.
        residual = float(np.max(np.abs(sub@proposed[W]-(q[W]-.5*alpha*S)), initial=0.)) if len(W) else 0.
        allowance = 1e-12*max(1., abs(float(bc[2])))
        record = {'target_index': 0, 'candidate_index': 1, 'parent_cd_index': 0, 'iteration': len(rows)+1,
                  'action': action, 'coefficient_before': before.copy(), 'coefficient_after': after.copy(),
                  'proposed': proposed.copy(), 'solve_defined': bool(len(W)), 'before_certificate': bc,
                  'after_certificate': ac, 'before_certificate_reused': 1,
                  'after_certificate_reused': int(a.bytes_equal(before, after)), 'entrant_before': entrant,
                  'entering_index': entering, 'entering_gradient': float(ag[entering]) if entering >= 0 else 0.,
                  'entering_violation': float(abs(ag[entering])-.5*alpha) if entering >= 0 else 0.,
                  'step_length': step, 'quadratic_decrement': decrement, 'objective_delta': float(ac[2]-bc[2]),
                  'objective_allowance': allowance, 'objective_pass': bool(ac[2] <= bc[2]+allowance),
                  'certificate_pass': ap, 'accepted': ap, 'state_sha256': a.state_hash(before, W, S),
                  'after_state_sha256': a.state_hash(after, AW, AS), 'solve_residual_inf': residual,
                  'working_before_indices': W, 'working_before_signs': S, 'working_after_indices': AW,
                  'working_after_signs': AS, 'crossing_indices': crossing, 'crossing_ratios': ratios,
                  'hit_indices': np.asarray(hit, np.int64)}
        rows.append(record)

    if not stationary:
        proposed = (q+.5*alpha)/diagonal
        t = float(cd_beta[0]/(cd_beta[0]-proposed[0]))
        add(cd_beta, [0, 1], [-1, -1], proposed, np.zeros(2), [], [], 'boundary', hit=[1, 0], step=t)
        add(np.zeros(2), [], [], np.zeros(2), np.zeros(2), [1], [1], 'activate_empty', entering=1)
        add(np.zeros(2), [1], [1], np.asarray([0., optimum[1]]), np.asarray([0., optimum[1]]),
            [0, 1], [1, 1], 'conditional_activate', entrant=1, entering=0, step=1.)
    else:
        add(cd_beta, [1], [1], cd_beta.copy(), cd_beta.copy(), [0, 1], [1, 1],
            'conditional_activate', entering=0, step=0.)
    add(np.asarray([0., optimum[1]]), [0, 1], [1, 1], optimum, optimum,
        [0, 1], [1, 1], 'conditional_accept', entrant=0, step=1.)
    panel = {'panel__available_positions': np.asarray([0, 1], np.int64), 'panel__target_positions': np.asarray([2], np.int64),
             'panel__enet__grouped_Xty': cross.T.copy(), 'panel__enet__coefficient': np.zeros((5, 1, 2)),
             'panel__enet__certificate': np.zeros((5, 1, 8)), 'panel__enet__alpha': np.zeros((5, 1)),
             'panel__enet__route': np.full((5, 1), 'solver', dtype='U16'),
             'panel__enet__solver_route': np.full((5, 1), 'cd', dtype='U16')}
    panel['panel__enet__route'][0] = 'mean'; panel['panel__enet__solver_route'][0] = 'analytic'
    panel['panel__enet__solver_route'][1] = 'active'
    for name in ('accepted_cd_index', 'accepted_active_index'):
        panel['panel__enet__'+name] = np.full((5, 1), -1, np.int64)
    for name in ('stage_count', 'active_step_count', 'total_iterations'):
        panel['panel__enet__'+name] = np.zeros((5, 1), np.int64)
    panel['panel__enet__last_sklearn_gap'] = np.zeros((5, 1))
    cd_rows = []; previous = np.zeros(2)
    for ci, fraction in enumerate(a.EN, 1):
        lam = fraction*alpha_max; opt = (q-.5*lam)/(np.diag(gram)/len(y)+.5*lam)
        beta = cd_beta.copy() if ci == 1 else opt.copy(); iterations = 1000 if ci == 1 else 4
        cert, passed = a.direct_certificate(X, y, beta, lam, iterations)
        cd_rows.append({'target_index': 0, 'candidate_index': ci, 'iterations': iterations,
                        'reported_dual_gap': cert[5], 'warning_count': int(not passed),
                        'warning_text': '' if passed else 'Generated convergence warning',
                        'input_coefficient_sha256': a.e8.array_hash(previous), 'coefficient': beta,
                        'certificate': cert, 'pass': passed})
        final_cert = rows[-1]['after_certificate'] if ci == 1 else cert
        panel['panel__enet__coefficient'][ci, 0] = opt
        panel['panel__enet__certificate'][ci, 0] = final_cert
        panel['panel__enet__alpha'][ci, 0] = lam
        for name, value in (('accepted_cd_index', ci-1), ('accepted_active_index', len(rows)-1 if ci == 1 else -1),
                            ('stage_count', 1), ('active_step_count', len(rows) if ci == 1 else 0),
                            ('total_iterations', iterations), ('last_sklearn_gap', cert[5])):
            panel['panel__enet__'+name][ci, 0] = value
        previous = opt.copy()
    flags = {'pass', 'solve_defined', 'before_certificate_reused', 'after_certificate_reused', 'objective_pass', 'certificate_pass', 'accepted'}
    ints = {'target_index', 'candidate_index', 'iterations', 'warning_count', 'parent_cd_index', 'iteration', 'entrant_before', 'entering_index'}
    text = {'warning_text', 'input_coefficient_sha256', 'action', 'state_sha256', 'after_state_sha256'}
    ragged_names = {stem+'_'+field for stem, fields in (('working_before', ('indices', 'signs')), ('working_after', ('indices', 'signs')), ('crossing', ('indices', 'ratios')), ('hit', ('indices',))) for field in fields}
    for kind, records in (('cd', cd_rows), ('active', rows)):
        for field in records[0]:
            if field in ragged_names:
                continue
            dtype = np.uint8 if field in flags else np.int64 if field in ints else np.str_ if field in text else np.float64
            panel['panel__enet__stage__'+kind+'_'+field] = np.asarray([r[field] for r in records], dtype=dtype)
    for stem, fields in (('working_before', ('indices', 'signs')), ('working_after', ('indices', 'signs')), ('crossing', ('indices', 'ratios')), ('hit', ('indices',))):
        lengths = [len(r[stem+'_indices']) for r in rows]
        panel['panel__enet__stage__active_'+stem+'_offsets'] = np.r_[0, np.cumsum(lengths)].astype(np.int64)
        for field in fields:
            dtype = np.float64 if field == 'ratios' else np.int8 if field == 'signs' else np.int64
            panel['panel__enet__stage__active_'+stem+'_'+field] = np.concatenate([r[stem+'_'+field] for r in rows]).astype(dtype)
    return raw, moments, panel, source_ids


class ActiveTraceChecks(unittest.TestCase):
    """Independently constructed analytic traces exercise active-set decisions and corruption."""

    def test_tied_boundary_zero_entrant_global_tie_and_stationary_admission(self):
        """Simultaneous removal and zero-motion conditional entry both reach certified optima."""
        for stationary in (False, True):
            raw, moments, panel, ids = active_fixture(stationary)
            rows = a.solver_trace_checks(raw, moments, panel, ids)
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]['accepted_method'], 'active')
            self.assertEqual(rows[0]['refinement_iterations'], 2 if stationary else 4)

    def test_state_boundary_global_id_cache_and_certificate_corruption(self):
        """Changed decisions cannot be rescued by a correct final coefficient vector."""
        raw, moments, panel, ids = active_fixture()
        mutations = [('stage__active_hit_indices', (0,), 0),
                     ('stage__active_entering_index', (1,), 0),
                     ('stage__active_entering_gradient', (1,), .5),
                     ('stage__active_step_length', (0,), .9),
                     ('stage__active_quadratic_decrement', (0,), 1.),
                     ('stage__active_proposed', (0, 0), 0.),
                     ('stage__active_after_certificate_reused', (0,), 1),
                     ('stage__active_before_certificate', (0, 5), 0.),
                     ('stage__active_accepted', (0,), 1),
                     ('stage__active_parent_cd_index', (0,), 1),
                     ('stage__active_entrant_before', (2,), -1),
                     ('stage__active_iteration', (0,), 257),
                     ('stage__cd_input_coefficient_sha256', (1,), '0'*64),
                     ('active_step_count', (1, 0), 3),
                     ('grouped_Xty', (0, 0), 0.)]
        for field, location, value in mutations:
            changed = {k: v.copy() for k, v in panel.items()}
            changed['panel__enet__'+field][location] = value
            with self.subTest(field=field), self.assertRaises(a.AuditError):
                a.solver_trace_checks(raw, moments, changed, ids)
        with self.assertRaises(a.AuditError):
            a.solver_trace_checks(raw, moments, panel, np.asarray([10, 90, 120]))

    def test_direct_certificate_algebra_and_iteration_cap(self):
        """Direct signed gap matches the frozen independent formula and256 is a hard bound."""
        X, y, beta = np.asarray([[-1.], [1.]]), np.asarray([-2., 2.]), np.asarray([.7])
        cert, valid = a.direct_certificate(X, y, beta, .2, 1000)
        old = a.original.optimality(X, y, beta, .2, elastic=True)
        self.assertAlmostEqual(cert[5], old['dual_gap'], places=13)
        self.assertFalse(valid)
        raw, moments, panel, ids = active_fixture()
        _, active, _ = a.trace_arrays(panel, 2, 1)
        with self.assertRaisesRegex(a.AuditError, 'iteration count'):
            a.refinement_checks(active, np.zeros(257, np.int64), X, y, X.T@X, X.T@y, .2, np.asarray([1]), beta, cert, 0, 1000)


class ProductionActiveFixtureChecks(unittest.TestCase):
    """Replay generated production panel serialization with actual nonempty refinement."""

    def test_production_nonempty_active_panel(self):
        """All saved working states and final regression certificates replay independently."""
        folder = Path('/tmp/e16_active_helper_fixture_final')
        if not (folder / 'panel.npz').exists():
            self.skipTest('Generated nonempty active fixture absent; no project fallback')
        with np.load(folder / 'raw_fit.npz', allow_pickle=False) as saved:
            raw = saved['beta']
        reference = a.load_npz(folder / 'reference.npz')
        panel = a.load_npz(folder / 'panel.npz')
        moments = a.observed_moments(raw)
        seed, fold, number = map(int, panel['panel__seed_fold_id'])
        mask = {'seed': seed, 'fold': fold, 'panel': number,
                'available_positions': panel['panel__available_positions'].tolist(),
                'target_positions': panel['panel__target_positions'].tolist()}
        a.original.panel_checks(raw, moments, reference, panel, mask)
        rows = a.solver_trace_checks(raw, moments, panel, reference['ref__global_columns'])
        self.assertGreater(sum(r['refinement_iterations'] for r in rows), 0)
        self.assertTrue(any(r['accepted_method'] == 'active' for r in rows))
        changed = {key: value.copy() for key, value in panel.items()}
        changed['panel__enet__stage__active_parent_cd_index'][0] += 1
        with self.assertRaises(a.AuditError):
            a.solver_trace_checks(raw, moments, changed, reference['ref__global_columns'])

    def test_first_party_closure_excludes_virtual_environment(self):
        """Functional dependency traversal keeps all guards without binding installed packages."""
        closure = a.import_closure()
        self.assertTrue(closure)
        self.assertTrue(all(name.startswith('src/') or name.startswith('reports/analysis/') for name in closure))
        self.assertTrue(any(name.endswith('ac_masked_probe_recovery_20261108/audit.py') for name in closure))
        self.assertFalse(any('.venv' in name for name in closure))


if __name__ == '__main__':
    unittest.main()
