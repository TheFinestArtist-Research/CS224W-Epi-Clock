"""Focused generated provenance/resource tests; no new fits or numerical recipe changes."""
import ast
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

_spec = importlib.util.spec_from_file_location('e16_budget_auditor_test', Path(__file__).with_name('audit.py'))
a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a)


def generated_metadata(root):
    """Adapt only metadata from the earlier generated fixture; never read prediction files."""
    prior = Path('/tmp/e16_active_runner_generated_1/masked_probe_active_context_ac_generated_full')
    if not prior.exists():
        raise unittest.SkipTest('Generated active metadata absent; no project fallback')
    run = root / 'run'; run.mkdir()
    for name in ('config.json', 'completion.json', 'manifest.json'):
        shutil.copyfile(prior / name, run / name)
    config = json.loads((run / 'config.json').read_text())
    source = root / 'src'; source.mkdir()
    names = {'config.py', 'masked_probe_ac.py', 'masked_probe_polished_ac.py', 'masked_probe_active_ac.py', a.RUNNER}
    for name in names:
        shutil.copyfile(a.REPO / 'src' / name, source / name)
    config['source_sha256'] = {name: a.sha(source / name) for name in names}
    config['dependencies_sha256'] = a.e8.mapping_hash({k: v for k, v in config['source_sha256'].items() if k != a.RUNNER})
    command = ['python', str(source / a.RUNNER), '--scope', 'full', '--out', str(run),
               '--expected-script-sha256', config['source_sha256'][a.RUNNER],
               '--expected-dependencies-sha256', config['dependencies_sha256']]
    config.update(resource_amendment_sha256=a.RESOURCE_SHA, execution_cap_seconds=17000,
                  prior_execution_cap_seconds=5400, intermediate_execution_cap_seconds=12000,
                  prior_resource_amendment_sha256=a.PRIOR_RESOURCE_SHA, continuity_parent_runner_sha256=a.ACTIVE_RUNNER_SHA,
                  execution_budget_includes_original_and_revisions=True, absolute_deadline_utc='2026-11-09T08:58:46+00:00',
                  command=a.shlex.join(command), run=str(run), created_at='2026-11-09T04:00:01+00:00',
                  completed_at='2026-11-09T05:39:58+00:00')
    (run / 'config.json').write_text(json.dumps(config))
    completion = json.loads((run / 'completion.json').read_text())
    completion.update(source_sha256=config['source_sha256'], resource_amendment_sha256=a.RESOURCE_SHA,
                      execution_cap_seconds=17000, prior_execution_cap_seconds=5400, intermediate_execution_cap_seconds=12000,
                  prior_resource_amendment_sha256=a.PRIOR_RESOURCE_SHA,
                      continuity_parent_runner_sha256=a.ACTIVE_RUNNER_SHA,
                      absolute_deadline_utc='2026-11-09T08:58:46+00:00',
                      completed_at='2026-11-09T05:39:59+00:00', config_sha256=a.sha(run / 'config.json'))
    result_manifest = json.loads((run / 'manifest.json').read_text())
    result_manifest['files']['config.json'] = {'bytes': (run / 'config.json').stat().st_size, 'sha256': a.sha(run / 'config.json')}
    (run / 'manifest.json').write_text(json.dumps(result_manifest))
    completion['manifest_sha256'] = a.sha(run / 'manifest.json')
    (run / 'completion.json').write_text(json.dumps(completion))
    launcher = root / 'launcher.py'; launcher.write_text('# Generated metadata only; never executed.\n')
    status = root / 'launcher_status.json'
    status.write_text(json.dumps({'state': 'completed', 'returncode': 0, 'timed_out': False, 'command': command,
                                 'started_at': '2026-11-09T04:00:00+00:00', 'finished_at': '2026-11-09T05:40:00+00:00',
                                 'deadline': '2026-11-09T08:58:46+00:00', 'elapsed_seconds': 6000.}))
    source_manifest = root / 'source_manifest.json'
    files = a.import_closure()
    files.update({'src/'+k: v for k, v in config['source_sha256'].items()})
    files[str(a.ACTIVE_AUDITOR.relative_to(a.REPO))] = a.ACTIVE_AUDITOR_SHA
    files[str((a.HERE / 'BUDGET.md').relative_to(a.REPO))] = a.PRIOR_RESOURCE_SHA
    files[str((a.HERE / 'RESOURCE_WINDOW.md').relative_to(a.REPO))] = a.RESOURCE_SHA
    source_manifest.write_text(json.dumps({'files': files, 'launcher_sha256': a.sha(launcher)}))
    return SimpleNamespace(run=run, scope='full', output=root / 'output', max_seconds=6000., source_root=source,
                           expected_script_sha256=config['source_sha256'][a.RUNNER], launcher_source=launcher,
                           launcher_status=status, launcher_status_sha256=a.sha(status), source_manifest=source_manifest,
                           source_manifest_sha256=a.sha(source_manifest))


def generated_counts():
    """Override only known small-fixture counts while retaining all resource/scientific guards."""
    stack = ExitStack()
    stack.enter_context(patch.object(a, 'TARGET_TOTAL', {'full': 135, 'smoke': 9}))
    stack.enter_context(patch.object(a, 'SCORING_VALUES', {'full': 6300, 'smoke': 420}))
    return stack


def change_status(opts, **fields):
    """Change only synthetic launcher evidence and update its supplied hash."""
    status = json.loads(opts.launcher_status.read_text()); status.update(fields)
    opts.launcher_status.write_text(json.dumps(status)); opts.launcher_status_sha256 = a.sha(opts.launcher_status)


class BudgetAuditChecks(unittest.TestCase):
    """Check identical mathematical functions and the strictly prospective larger allocation."""

    def test_all_scientific_asts_and_plan_bytes_identical(self):
        """Every inherited function except provenance/runtime gates remains exact AST identity."""
        result = a.continuity_checks()
        self.assertTrue(result['scientific_function_ASTs_identical'])
        for name in ('direct_state', 'refinement_checks', 'solver_trace_checks', 'audit_unit', 'execute', 'manifest_checks', 'parent_checks'):
            self.assertIn(name, result['unchanged_function_names'])
        self.assertEqual((a.HERE / 'PLAN.md').read_bytes(), a.ACTIVE_AUDITOR.with_name('PLAN.md').read_bytes())
        self.assertEqual(a.sha(a.HERE / 'BUDGET.md'), a.PRIOR_RESOURCE_SHA)
        self.assertEqual(a.sha(a.HERE / 'RESOURCE_WINDOW.md'), a.RESOURCE_SHA)

    def test_modified_scientific_ast_rejected(self):
        """A changed scientific function cannot pass the continuity guard."""
        tree = ast.parse((a.HERE / 'audit.py').read_text())
        target = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'direct_state')
        target.body.append(ast.Pass())
        with tempfile.TemporaryDirectory() as temp:
            altered = Path(temp) / 'altered.py'; altered.write_text(ast.unparse(tree))
            actual = a.safe_path
            def redirect(value):
                """Redirect only the candidate AST read to generated changed source."""
                return altered if Path(value) == a.HERE / 'audit.py' else actual(value)
            with patch.object(a, 'safe_path', side_effect=redirect), self.assertRaisesRegex(a.AuditError, 'scientific function'):
                a.continuity_checks()

    def test_6000_and_17000_seconds_accepted_but_larger_or_late_rejected(self):
        """The amendment extends cumulative allowance while preserving the absolute deadline."""
        with tempfile.TemporaryDirectory() as temp, generated_counts():
            opts = generated_metadata(Path(temp))
            _, _, _, _, proof = a.basic_completion(opts)
            self.assertEqual(proof['execution_cap_seconds'], 17000)
            self.assertEqual(proof['resource_amendment_sha256'], a.RESOURCE_SHA)
            change_status(opts, elapsed_seconds=17000., finished_at='2026-11-09T08:43:20+00:00')
            a.basic_completion(opts)
            change_status(opts, elapsed_seconds=17000.01)
            with self.assertRaisesRegex(a.AuditError, 'shared bounds'):
                a.basic_completion(opts)
            change_status(opts, elapsed_seconds=6000., deadline='2026-11-09T08:58:47+00:00')
            with self.assertRaisesRegex(a.AuditError, 'shared bounds'):
                a.basic_completion(opts)

    def test_budget_reset_wrong_helper_and_missing_provenance_rejected(self):
        """Budget metadata cannot relax helper identity or omit historical accounting."""
        with tempfile.TemporaryDirectory() as temp, generated_counts():
            opts = generated_metadata(Path(temp))
            cfg_path = opts.run / 'config.json'; original = cfg_path.read_text()
            for field, value in (('execution_cap_seconds', 5400), ('prior_execution_cap_seconds', 0),
                                  ('execution_budget_includes_original_and_revisions', False),
                                  ('resource_amendment_sha256', '0'*64), ('continuity_parent_runner_sha256', '0'*64)):
                config = json.loads(original); config[field] = value; cfg_path.write_text(json.dumps(config))
                with self.subTest(field=field), self.assertRaisesRegex(a.AuditError, 'Resource amendment'):
                    a.basic_completion(opts)
            cfg_path.write_text(original)
            helper = opts.source_root / a.HELPER; before = helper.read_bytes(); helper.write_bytes(before+b'\n# altered generated copy\n')
            with self.assertRaisesRegex(a.AuditError, 'Scientific source changed'):
                a.basic_completion(opts)
            helper.write_bytes(before)
            manifest = json.loads(opts.source_manifest.read_text())
            manifest['files'].pop(str(a.ACTIVE_AUDITOR.relative_to(a.REPO)))
            opts.source_manifest.write_text(json.dumps(manifest)); opts.source_manifest_sha256 = a.sha(opts.source_manifest)
            with self.assertRaisesRegex(a.AuditError, 'evidence unbound'):
                a.basic_completion(opts)

    def test_incomplete_and_failed_launcher_stop_before_original_inputs(self):
        """No budget extension permits reading outcomes from an incomplete or failed run."""
        with tempfile.TemporaryDirectory() as temp, generated_counts():
            opts = generated_metadata(Path(temp))
            change_status(opts, state='failed', returncode=1)
            with patch.object(a, 'original_inputs', side_effect=AssertionError('source read forbidden')):
                with self.assertRaisesRegex(a.AuditError, 'Launcher'):
                    a.execute(opts)
                (opts.run / 'completion.json').unlink()
                with self.assertRaises(FileNotFoundError):
                    a.execute(opts)

    def test_cli_bound_acceptance_without_scientific_execution(self):
        """CLI permits the new bound but rejects larger requests before execution."""
        opts = SimpleNamespace(max_seconds=6000., output=Path('/tmp/generated_no_output'))
        fake_parser = SimpleNamespace(parse_args=lambda argv: opts)
        report = {'valid': True, 'counts': {}, 'elapsed_seconds': 0.}
        with patch.object(a, 'parser', return_value=fake_parser), patch.object(a, 'execute', return_value=report) as execute:
            a.main([]); self.assertEqual(execute.call_count, 1)
            opts.max_seconds = 17000.01
            with self.assertRaisesRegex(a.AuditError, 'runtime bound'):
                a.main([])
            self.assertEqual(execute.call_count, 1)


if __name__ == '__main__':
    unittest.main()
