#!/usr/bin/env python3
"""Independent revised E16 auditor: frozen scientific replay plus solver-state checks."""
import argparse
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import shlex
import sys
import time
import types

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ORIGINAL_AUDITOR = HERE.parent / 'ac_masked_probe_recovery_20261108/audit.py'
ORIGINAL_AUDITOR_SHA = 'e0a9673b7f8db4d98d230af7c076e001f588a49d05d0dfc419400ec196d0aeb0'
if hashlib.sha256(ORIGINAL_AUDITOR.read_bytes()).hexdigest() != ORIGINAL_AUDITOR_SHA:
    raise RuntimeError('Frozen original E16 auditor changed')
_spec = importlib.util.spec_from_file_location('polished_e16_original_audit', ORIGINAL_AUDITOR)
original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(original)
AuditError, require, number, integer = original.AuditError, original.require, original.number, original.integer
safe_path, sha, read_json, csv_rows, jsonl_rows = original.safe_path, original.sha, original.read_json, original.csv_rows, original.jsonl_rows
array_close, close, digest, e8 = original.array_close, original.close, original.digest, original.e8
METHODS, RIDGE, EN, PCA, CANDIDATES = original.METHODS, original.RIDGE, original.EN, original.PCA, original.CANDIDATES
parent_checks, original_inputs = original.parent_checks, original.original_inputs
member_checks, fixed_mask, barrier_checks = original.member_checks, original.fixed_mask, original.barrier_checks
compare_table, aggregate_tables = original.compare_table, original.aggregate_tables
load_npz, verify_artifact, observed_moments = original.load_npz, original.verify_artifact, original.observed_moments
write_report, write_csv = original.write_report, original.write_csv
PLAN_SHA = 'b69d91ccea9f230d367198d13b34a41d477c362b7126cd0bb414bb255f4d0c18'
ORIGINAL_PLAN_SHA = 'd9fa3e8633430ac9b0da8444dd1cc0be5b5e591ecbac9692f28c569e39631043'
ORIGINAL_HELPER_SHA = 'b5588673049a618caa13dfde69ce82221d8310149da8259cc4d79c676a34d0ed'
ORIGINAL_RUNNER_SHA = '3b76a97915b0d575d8a4cdfef6aaa3152f654619a97d5d93a2e4f5c6faafa690'
CONFIG_SHA = original.CONFIG_SHA
INPUT_METADATA_SHA = original.INPUT_METADATA_SHA
N_SCREEN, N_MASK = 2000, 200
TARGET_TOTAL, SCORING_VALUES = original.TARGET_TOTAL.copy(), original.SCORING_VALUES.copy()
NOTE = original.NOTE + ' This is a separately named numerical revision; original E16 remains incomplete.'
RUNNER = 'masked_probe_polished_context_ac.py'
HELPER = 'masked_probe_polished_ac.py'


def import_closure():
    """Identify reachable first-party auditor dependencies, including unregistered modules."""
    paths, visited = {Path(__file__).resolve()}, set()

    def include(path):
        """Keep only Python sources inside the explicit repository tree."""
        if not path:
            return False
        value = Path(path).resolve()
        if value.suffix != '.py' or REPO not in value.parents:
            return False
        paths.add(value)
        return True

    def visit(namespace):
        """Traverse module/function namespaces without executing imported functions."""
        if id(namespace) in visited:
            return
        visited.add(id(namespace))
        for value in list(namespace.values()):
            if isinstance(value, types.ModuleType) and include(getattr(value, '__file__', None)):
                visit(vars(value))
            elif inspect.isfunction(value) and include(value.__code__.co_filename):
                visit(value.__globals__)
            elif isinstance(value, type):
                for method in vars(value).values():
                    if isinstance(method, (staticmethod, classmethod)):
                        method = method.__func__
                    if inspect.isfunction(method) and include(method.__code__.co_filename):
                        visit(method.__globals__)
    visit(vars(original))
    return {str(path.relative_to(REPO)): sha(path) for path in sorted(paths)}


def basic_completion(opts):
    """Require revised/original provenance before reading any score or source matrix."""
    root = safe_path(opts.run)
    completion, completion_sha = read_json(root / 'completion.json')
    config, config_sha = read_json(root / 'config.json')
    require(config.get('status') == 'complete', 'Revised run incomplete; no matrices or metrics read')
    status, status_sha = read_json(opts.launcher_status, opts.launcher_status_sha256)
    require(status.get('state') == 'completed' and status.get('returncode') == 0 and status.get('timed_out') is False, 'Launcher not successfully complete')
    manifest, manifest_sha = read_json(opts.source_manifest, opts.source_manifest_sha256)
    require(sha(HERE / 'PLAN.md') == PLAN_SHA and config.get('plan_sha256') == PLAN_SHA
            and config.get('original_plan_sha256') == ORIGINAL_PLAN_SHA, 'Revised/original plan identity differs')
    sources = config.get('source_sha256', {})
    require(set(sources) == {RUNNER, HELPER, 'masked_probe_ac.py', 'config.py'}
            and sources.get(RUNNER) == opts.expected_script_sha256 and sources.get('masked_probe_ac.py') == ORIGINAL_HELPER_SHA
            and sources.get('config.py') == CONFIG_SHA and config.get('original_runner_sha256') == ORIGINAL_RUNNER_SHA
            and config.get('original_helper_sha256') == ORIGINAL_HELPER_SHA
            and config.get('original_e16_complete') is False, 'Scientific source lineage differs')
    for name, expected in sources.items():
        digest(expected, name)
        require(manifest.get('files', {}).get('src/' + name) == expected
                and sha(safe_path(opts.source_root) / name) == expected, 'Scientific source changed: ' + name)
    closure = import_closure()
    for name, expected in closure.items():
        require(manifest.get('files', {}).get(name) == expected, 'Auditor import closure unbound: ' + name)
    require(sha(opts.launcher_source) == manifest['launcher_sha256'], 'Launcher source changed')
    command = [part for part in status.get('command', []) if part != '-u']
    require(command == [part for part in shlex.split(config['command']) if part != '-u']
            and len(command) > 1 and Path(command[1]).name == RUNNER, 'Launcher/config command mismatch')
    dependencies = {name: value for name, value in sources.items() if name != RUNNER}
    require(config.get('dependencies_sha256') == e8.mapping_hash(dependencies), 'Complete dependency digest differs')
    for flag, expected in (('--expected-script-sha256', opts.expected_script_sha256), ('--expected-dependencies-sha256', config['dependencies_sha256'])):
        require(flag in command and command[command.index(flag) + 1] == expected, 'Explicit source launch pin differs')
    require(e8.utc(status['started_at']) <= e8.utc(config['created_at']) <= e8.utc(config['completed_at'])
            <= e8.utc(completion['completed_at']) <= e8.utc(status['finished_at']) <= e8.utc(status['deadline']), 'Completion chronology differs')
    require(0 <= float(status['elapsed_seconds']) <= 5400 and e8.utc(status['deadline']) <= e8.utc('2026-11-09T08:58:46+00:00'), 'Execution exceeds original shared bounds')
    axes = [(0, 0)] if opts.scope == 'smoke' else [(s, f) for s in range(3) for f in range(5)]
    require(config.get('scope') == opts.scope and config.get('methods') == list(METHODS), 'Execution scope/procedures differ')
    for key, value in (('units', len(axes)), ('panels', 3 * len(axes)), ('target_panel_tasks', TARGET_TOTAL[opts.scope]),
                       ('selection_path_rows', 35 * len(axes)), ('selections', 7 * len(axes)),
                       ('scoring_prediction_values', SCORING_VALUES[opts.scope]), ('units.csv', 7 * len(axes)),
                       ('panel_metrics.csv', 21 * len(axes)), ('summary.csv', 7), ('paired.csv', 6),
                       ('target_metrics.csv.gz', 7 * TARGET_TOTAL[opts.scope])):
        require(config.get('counts', {}).get(key) == value, 'Incomplete declared scientific scope: ' + key)
    result_manifest, result_manifest_sha = read_json(root / 'manifest.json')
    require(completion.get('manifest_sha256') == result_manifest_sha and completion.get('config_sha256') == config_sha, 'Completion does not bind final artifacts')
    return config, completion, result_manifest, axes, {'config_sha256': config_sha, 'completion_sha256': completion_sha,
        'manifest_sha256': result_manifest_sha, 'source_manifest_sha256': manifest_sha, 'source_sha256': sources,
        'auditor_import_closure': closure, 'original_auditor_sha256': ORIGINAL_AUDITOR_SHA,
        'launcher_status_sha256': status_sha, 'launcher_sha256': manifest['launcher_sha256'],
        'plan_sha256': PLAN_SHA, 'original_plan_sha256': ORIGINAL_PLAN_SHA, 'completed_before_prediction_read': True}


def direct_certificate(X, y, beta, alpha, iterations):
    """Independently evaluate the frozen normalized primal/augmented-Lasso dual."""
    value = original.optimality(X, y, beta, alpha, elastic=True)
    n = len(y)
    r = y - X @ beta
    ell, eta = alpha * .5, alpha * .5
    d = X.T @ r / n - eta * beta
    maximum = float(np.max(np.abs(d), initial=0.))
    scale = min(1., ell / maximum) if maximum > 0 else 1.
    dual = scale * float(y @ r) / n - scale * scale * (float(r @ r) + n * eta * float(beta @ beta)) / (2 * n)
    gap = value['fit_objective'] - dual
    certificate = np.asarray([value['fit_data_loss'], value['fit_penalty'], value['fit_objective'], value['kkt_max_abs'],
                              value['intercept_gradient_abs'], gap, iterations, value['nonzero_count']], dtype=np.float64)
    require(np.isfinite(certificate).all(), 'Nonfinite independently replayed certificate')
    passed = bool(-1e-12 <= gap <= value['dual_gap_upper'] and value['kkt_max_abs'] <= 1e-6 and value['intercept_gradient_abs'] <= 1e-10)
    return certificate, passed


def check_certificate(saved, expected, label):
    """Compare stage arithmetic and exact discrete counts without trusting saved flags."""
    array_close(saved, expected, 'Direct stage certificate differs: ' + label, 1e-10)
    require(integer(saved[6], label + ':iterations') == int(expected[6])
            and integer(saved[7], label + ':nonzeros') == int(expected[7]), 'Stage certificate discrete count differs')


def trace_arrays(panel, width, targets):
    """Validate numeric actual-attempt shapes and return explicit stage/final dictionaries."""
    prefix = 'panel__enet__stage__'
    cd_fields = ('target_index', 'candidate_index', 'block_index', 'iterations', 'cumulative_iterations',
                 'reported_dual_gap', 'warning_count', 'warning_text', 'input_coefficient_sha256',
                 'coefficient', 'certificate', 'pass', 'polish_index', 'empty_support_skipped')
    polish_fields = ('target_index', 'candidate_index', 'parent_cd_index', 'coefficient', 'certificate',
                     'sign_preserved', 'inactive_zero', 'objective_delta', 'objective_allowance',
                     'objective_pass', 'certificate_pass', 'accepted')
    cd = {name: panel[prefix + 'cd_' + name] for name in cd_fields}
    polish = {name: panel[prefix + 'polish_' + name] for name in polish_fields}
    for records, kind in ((cd, 'CD'), (polish, 'polish')):
        count = len(records['target_index'])
        for name, value in records.items():
            shape = (count, width) if name == 'coefficient' else (count, 8) if name == 'certificate' else (count,)
            require(value.shape == shape, kind + ' stage shape differs: ' + name)
            if name in ('warning_text', 'input_coefficient_sha256'):
                require(value.dtype.kind == 'U', 'Non-string stage metadata')
            else:
                require(value.dtype.kind in 'iufb' and np.isfinite(value).all(), 'Invalid stage numeric array: ' + name)
        require(np.all((records['target_index'] >= 0) & (records['target_index'] < targets))
                and np.all((records['candidate_index'] >= 1) & (records['candidate_index'] <= 4)), 'Stage target/candidate outside fixed path')
    for records, names in ((cd, ('pass', 'empty_support_skipped')), (polish, ('sign_preserved', 'inactive_zero', 'objective_pass', 'certificate_pass', 'accepted'))):
        for name in names:
            require(records[name].dtype == np.uint8 and np.isin(records[name], [0, 1]).all(), 'Invalid explicit stage flag: ' + name)
    final_names = ('solver_route', 'accepted_cd_index', 'accepted_polish_index', 'stage_count', 'total_iterations', 'last_sklearn_gap')
    final = {name: panel['panel__enet__' + name] for name in final_names}
    require(all(value.shape == (5, targets) for value in final.values()), 'Final numerical route shape differs')
    require(final['solver_route'].dtype.kind == 'U' and np.isin(final['solver_route'], ['analytic', 'cd', 'polish']).all(), 'Unknown final numerical route')
    for name, value in final.items():
        if name != 'solver_route':
            require(value.dtype.kind in 'iuf' and np.isfinite(value).all(), 'Invalid final route metadata')
    return cd, polish, final


def solver_trace_checks(raw, moments, panel):
    """Replay every CD/polish certificate and exact continuation from saved states."""
    available, targets = panel['panel__available_positions'], panel['panel__target_positions']
    cd, polish, final = trace_arrays(panel, len(available), len(targets))
    visited_cd, visited_polish, details = set(), set(), []
    for j, target in enumerate(targets):
        _, X, y, _, _ = original.target_problem(raw, moments, available, int(target))
        previous_alpha = np.zeros(len(available), dtype=np.float64)
        for ci in range(5):
            selected = np.flatnonzero((cd['target_index'] == j) & (cd['candidate_index'] == ci))
            legacy_route = panel['panel__enet__route'][ci, j]
            if legacy_route != 'solver':
                require(not len(selected) and final['solver_route'][ci, j] == 'analytic'
                        and final['accepted_cd_index'][ci, j] == final['accepted_polish_index'][ci, j] == -1
                        and final['stage_count'][ci, j] == final['total_iterations'][ci, j] == final['last_sklearn_gap'][ci, j] == 0,
                        'Analytic mean route contains optimizer evidence')
                previous_alpha = panel['panel__enet__coefficient'][ci, j].copy()
                continue
            require(1 <= len(selected) <= 50 and np.array_equal(np.diff(selected), np.ones(max(0, len(selected) - 1), dtype=np.int64)), 'CD block sequence/cap differs')
            alpha = float(panel['panel__enet__alpha'][ci, j])
            require(alpha > 0, 'Nonanalytic alpha is not positive')
            expected_input = previous_alpha.copy()
            cumulative, accepted_kind, accepted_beta, accepted_cert, accepted_polish = 0, None, None, None, -1
            polish_system_residual = 0.
            for block, index in enumerate(selected, 1):
                index = int(index)
                require(index not in visited_cd, 'Duplicate CD stage')
                visited_cd.add(index)
                require(integer(cd['block_index'][index], 'block') == block, 'CD block order differs')
                iteration = integer(cd['iterations'][index], 'block iterations')
                require(1 <= iteration <= 1000, 'CD block exceeds fixed sweep bound')
                cumulative += iteration
                require(cumulative <= 50000 and integer(cd['cumulative_iterations'][index], 'cumulative') == cumulative, 'Cumulative CD sweeps differ')
                require(cd['input_coefficient_sha256'][index] == e8.array_hash(expected_input), 'Rejected-polish/previous-alpha warm-start identity differs')
                beta = cd['coefficient'][index]
                cert, passed = direct_certificate(X, y, beta, alpha, cumulative)
                check_certificate(cd['certificate'][index], cert, 'CD')
                require(bool(cd['pass'][index]) == passed, 'CD acceptance flag differs')
                warning_count = integer(cd['warning_count'][index], 'warning count')
                require(warning_count in (0, 1) and (warning_count == 0) == (cd['warning_text'][index] == '')
                        and (warning_count == 0 or iteration == 1000), 'Sklearn warning/iteration report inconsistent')
                child = integer(cd['polish_index'][index], 'polish link')
                if passed:
                    require(child == -1 and cd['empty_support_skipped'][index] == 0, 'Unnecessary polish after certified CD')
                    accepted_kind, accepted_beta, accepted_cert = 'cd', beta, cd['certificate'][index]
                else:
                    active = np.flatnonzero(beta != 0)
                    if not len(active):
                        require(child == -1 and cd['empty_support_skipped'][index] == 1, 'Empty-support no-solve route differs')
                    else:
                        require(cd['empty_support_skipped'][index] == 0 and 0 <= child < len(polish['coefficient'])
                                and child not in visited_polish, 'Missing/duplicate finite polish stage')
                        visited_polish.add(child)
                        require(integer(polish['parent_cd_index'][child], 'polish parent') == index
                                and polish['target_index'][child] == j and polish['candidate_index'][child] == ci, 'Polish parent identity differs')
                        trial = polish['coefficient'][child]
                        sign_ok = bool(np.all(np.sign(beta[active]) * trial[active] > 0))
                        inactive_ok = bool(np.all(trial[beta == 0] == 0))
                        require(inactive_ok, 'Polish changed an inactive coefficient')
                        xa = X[:, active]
                        right = xa.T @ y / len(y) - .5 * alpha * np.sign(beta[active])
                        left = xa.T @ (xa @ trial[active]) / len(y) + .5 * alpha * trial[active]
                        system_error = float(np.max(np.abs(left - right), initial=0.))
                        require(system_error <= 1e-9 * max(1., float(np.max(np.abs(right), initial=0.))),
                                'Saved polish is not the single signed active-support solve')
                        polish_system_residual = max(polish_system_residual, system_error)
                        trial_cert, cert_ok = direct_certificate(X, y, trial, alpha, cumulative)
                        check_certificate(polish['certificate'][child], trial_cert, 'polish')
                        delta = float(trial_cert[2] - cert[2])
                        allowance = 1e-12 * max(1., abs(float(cert[2])))
                        objective_ok = bool(trial_cert[2] <= cert[2] + allowance)
                        accepted = sign_ok and inactive_ok and cert_ok and objective_ok
                        close(polish['objective_delta'][child], delta, 'Polish objective delta differs', 1e-12)
                        close(polish['objective_allowance'][child], allowance, 'Polish objective allowance differs', 1e-15)
                        for name, wanted in (('sign_preserved', sign_ok), ('inactive_zero', inactive_ok), ('objective_pass', objective_ok), ('certificate_pass', cert_ok), ('accepted', accepted)):
                            require(bool(polish[name][child]) == wanted, 'Polish decision flag differs: ' + name)
                        if accepted:
                            accepted_kind, accepted_beta, accepted_cert, accepted_polish = 'polish', trial, polish['certificate'][child], child
                if accepted_kind is not None:
                    require(index == int(selected[-1]), 'CD continued after first acceptance')
                    break
                expected_input = beta.copy()
            require(accepted_kind is not None and accepted_beta is not None, 'Exhausted uncertified candidate in completed run')
            require(final['solver_route'][ci, j] == accepted_kind and integer(final['accepted_cd_index'][ci, j], 'accepted CD') == int(selected[-1])
                    and integer(final['accepted_polish_index'][ci, j], 'accepted polish') == accepted_polish
                    and integer(final['stage_count'][ci, j], 'stage count') == len(selected)
                    and integer(final['total_iterations'][ci, j], 'total iterations') == cumulative
                    and final['last_sklearn_gap'][ci, j] == cd['reported_dual_gap'][selected[-1]], 'Final route/link/count differs')
            require(np.array_equal(panel['panel__enet__coefficient'][ci, j], accepted_beta)
                    and np.array_equal(panel['panel__enet__certificate'][ci, j], accepted_cert), 'Final accepted coefficients/certificate differ')
            previous_alpha = accepted_beta.copy()
            details.append({'target_index': j, 'candidate_index': ci, 'cd_blocks': len(selected), 'total_iterations': cumulative,
                            'accepted_method': accepted_kind, 'accepted_cd_index': int(selected[-1]), 'accepted_polish_index': accepted_polish,
                            'warnings': int(cd['warning_count'][selected].sum()), 'final_gap': float(accepted_cert[5]),
                            'polish_system_residual_max_abs': polish_system_residual})
    require(visited_cd == set(range(len(cd['coefficient']))) and visited_polish == set(range(len(polish['coefficient']))), 'Orphan solver/polish stages')
    return details


PARENT_AUDIT_SHA = original.PARENT_AUDIT_SHA
e14, e15 = original.e14, original.e15

def parent_checks(opts, config):
    """Bind the complete E14 ancestor without reading its prediction or age outcomes."""
    require(opts.e14_audit_sha256 == PARENT_AUDIT_SHA, 'Wrong fixed E14 audit pin')
    report, report_sha = read_json(opts.e14_audit, opts.e14_audit_sha256)
    require(report.get('valid') is True and report.get('scope') == 'full'
            and report.get('auditor_sha256') == e15.E14_AUDITOR_SHA
            and (report.get('arm_units'), report.get('prediction_rows'), report.get('alpha_path_rows'), report.get('ridge_path_rows'))
            == (195, 192387, 945, 150), 'Parent audit incomplete or incompatible')
    proof = report['provenance']
    require(proof.get('completed_before_prediction_read') is True and proof.get('plan_sha256') == e14.PLAN_SHA
            and proof['source_sha256'].get('sample_retrieval_context_ac.py') == e15.PARENT_RUNNER_SHA
            and proof['source_sha256'].get('sample_retrieval_ac.py') == e15.PARENT_HELPER_SHA, 'Parent scientific/source identity differs')
    status, _ = read_json(opts.e14_launcher_status, proof['launcher_status_sha256'])
    require(status.get('state') == 'completed' and status.get('returncode') == 0 and status.get('timed_out') is False, 'Parent launcher not successful')
    expected = set(e14.RUN_FILES) | {f'artifacts/unit_s{s}_f{f}.npz' for s in range(3) for f in range(5)}
    require(set(report['input_sha256']) == expected and len(expected) == 25, 'Parent artifact inventory differs')
    root = safe_path(opts.e14_run)
    for name, expected_hash in report['input_sha256'].items():
        require(sha(root / name) == expected_hash, 'Parent artifact drift: ' + name)
    parent, _ = read_json(root / 'config.json', report['input_sha256']['config.json'])
    require(parent.get('status') == 'complete' and parent.get('seeds') == [0, 1, 2] and parent.get('folds') == list(range(5))
            and parent.get('script_sha256') == e15.PARENT_RUNNER_SHA and parent.get('plan_sha256') == e14.PLAN_SHA
            and parent.get('source_sha256') == proof['source_sha256'], 'Parent configuration differs')
    require(parent.get('dependencies_sha256') == e8.mapping_hash({k: v for k, v in proof['source_sha256'].items() if k != 'sample_retrieval_context_ac.py'}), 'Parent dependencies differ')
    require([x for x in status['command'] if x != '-u'] == [x for x in shlex.split(parent['command']) if x != '-u'], 'Parent command differs')
    require(e8.utc(status['started_at']) <= e8.utc(parent['created_at']) <= e8.utc(parent['completed_at']) <= e8.utc(status['finished_at']), 'Parent chronology differs')
    declared = config['parent_e14']
    for key, expected_value in (('audit_sha256', report_sha), ('input_sha256', report['input_sha256']),
                                ('source_sha256', proof['source_sha256']), ('launcher_status_sha256', proof['launcher_status_sha256']),
                                ('recorded_root', report['run']), ('plan_sha256', e14.PLAN_SHA)):
        require(declared.get(key) == expected_value, 'Current parent binding differs: ' + key)
    members = {}
    for member in jsonl_rows(root / 'memberships.jsonl'):
        key = (int(member['seed']), int(member['fold']))
        require(key not in members, 'Duplicate parent membership')
        members[key] = member
    require(set(members) == {(s, f) for s in range(3) for f in range(5)}, 'Parent membership axes differ')
    return members, {'audit_sha256': report_sha, 'recorded_root': report['run'], 'actual_root': str(root),
                     'input_sha256': report['input_sha256'], 'launcher_status_sha256': proof['launcher_status_sha256']}


def manifest_checks(root, manifest, completion, config, axes):
    """Require all declared artifacts and hash them before any matrix or error reads."""
    files = manifest.get('files', {})
    top = {'config.json', 'memberships.jsonl', 'masks.jsonl', 'inputs.json', 'discovery.jsonl', 'events.jsonl',
           'selection_path.csv', 'selections.csv', 'selection_barrier.json', 'coverage.csv.gz',
           'target_cohort_metrics.csv.gz', 'target_metrics.csv.gz', 'panel_metrics.csv', 'units.csv', 'summary.csv', 'paired.csv'}
    required = set(top)
    for seed, fold in axes:
        prefix = f'artifacts/s{seed}_f{fold}/'
        names = [f'raw_{role}.npz' for role in ('fit', 'validation', 'scoring')] + ['reference.npz']
        names += [f'panel_{b}.npz' for b in range(3)] + [f'validation_{method}.npz' for method in METHODS]
        names += [f'scoring_{b}_{method}.npz' for b in (1, 2) for method in METHODS]
        required.update(prefix + name for name in names)
    require(set(files) == required or set(files) == required | {'progress.json'}, 'Completed artifact inventory differs')
    require(manifest.get('schema_version') == 1 and manifest.get('scope') == config['scope']
            and manifest.get('counts') == config.get('counts') == completion.get('counts'), 'Final scope/count records differ')
    require(completion.get('status') == 'complete' and completion.get('scope') == config['scope']
            and completion.get('source_sha256') == config['source_sha256'] and completion.get('plan_sha256') == PLAN_SHA and completion.get('original_plan_sha256') == ORIGINAL_PLAN_SHA, 'Completion marker identity differs')
    hashes = {}
    for name, record in files.items():
        path = safe_path(root / name)
        require(root in path.parents and path.stat().st_size == record['bytes'] and sha(path) == record['sha256'], 'Completed artifact changed: ' + name)
        hashes[name] = record['sha256']
    require(config.get('preflight_only') is False and config.get('beta_values_extracted') is True
            and config.get('original_selected_inputs_rechecked') is True and config.get('parent_rechecked') is True
            and config.get('source_rechecked') is True and config.get('completed_units') == len(axes), 'Missing complete input/source scope certificates')
    return hashes



def audit_unit(root, member, masks, discovery, input_records, original_matrix):
    """Reuse frozen scientific checks, then audit each panel's numerical trace."""
    result = original.audit_unit(root, member, masks, discovery, input_records, original_matrix)
    key = int(member['seed']), int(member['fold']), 'fit'
    fitting = verify_artifact(root, input_records[key], permit_raw=True)['raw_beta_F']
    moments = observed_moments(fitting)
    records = []
    for panel_record in discovery['panels']:
        panel = verify_artifact(root, panel_record)
        rows = solver_trace_checks(fitting, moments, panel)
        records.extend({'seed': key[0], 'fold': key[1], 'panel': panel_record['panel'], **row} for row in rows)
    result['solver_trace_diagnostics'] = records
    return result


def execute(opts):
    """Run complete-artifact gates and bounded independent replay, then serialize success last."""
    started = time.monotonic()
    own_hash = sha(HERE / 'audit.py')
    root = safe_path(opts.run)
    config, completion, manifest, axes, provenance = basic_completion(opts)
    input_hashes = manifest_checks(root, manifest, completion, config, axes)
    parent_members, parent = parent_checks(opts, config)
    barrier = barrier_checks(root, config, completion, axes)
    require(opts.input_metadata_sha256 == INPUT_METADATA_SHA, 'Wrong fixed original input metadata pin')
    original, samples, cpgs, source_identity = original_inputs(opts)
    require(config['original_input_metadata']['metadata_sha256'] == opts.input_metadata_sha256
            and config['original_input_metadata'].get('whole_beta_file_sha256_claimed') is False, 'Original input lineage differs')
    require(config['environment'].get('device') == 'cpu' and config['environment'].get('blas_threads') == 4, 'CPU/thread recipe differs')
    require(e8.utc(config['completed_at']) <= e8.utc(completion['completed_at']), 'Final marker precedes config completion')
    inputs, inputs_sha = read_json(root / 'inputs.json')
    require(inputs.get('bitorder') == 'little' and inputs.get('selected_cells_only') is True
            and inputs.get('source_equality_independent_audit_required') is True
            and inputs.get('original_input_metadata') == config['original_input_metadata'], 'Saved original input contract differs')
    input_records = {(int(r['seed']), int(r['fold']), r['role']): r for r in inputs['selected_blocks']}
    require(len(input_records) == len(inputs['selected_blocks']) == len(axes) * 3
            and set(input_records) == {(s, f, role) for s, f in axes for role in ('fit', 'validation', 'scoring')}, 'Original role block coverage differs')
    members = jsonl_rows(root / 'memberships.jsonl')
    members_by_key = {(int(row['seed']), int(row['fold'])): row for row in members}
    require(len(members_by_key) == len(members) == len(axes) and set(members_by_key) == set(axes), 'Current membership axes differ')
    masks = jsonl_rows(root / 'masks.jsonl')
    masks_by_key = {(int(row['seed']), int(row['fold']), int(row['panel'])): row for row in masks}
    require(len(masks_by_key) == len(masks) == len(axes) * 3
            and set(masks_by_key) == {(s, f, b) for s, f in axes for b in range(3)}, 'Mask coverage differs')
    for key in axes:
        member = members_by_key[key]
        columns, support = member_checks(member, parent_members[key], samples, cpgs, N_SCREEN)
        for b in range(3):
            mask = masks_by_key[key + (b,)]
            omitted, available, targets = fixed_mask(*key, b, support, N_SCREEN, N_MASK)
            expected = {'seed': key[0], 'fold': key[1], 'panel': b, 'role': 'validation' if b == 0 else 'scoring',
                        'rng_seed': 251000 + 1000 * key[0] + 100 * key[1] + b, 'masked_positions': omitted.tolist(),
                        'available_positions': available.tolist(), 'target_positions': targets.tolist(),
                        'target_global_columns': columns[targets].tolist(), 'target_cpgs': [cpgs[index] for index in columns[targets]], 'target_count': len(targets)}
            require(mask == expected, 'Fixed complete-panel mask or inherited target order differs')
    require(sum(row['target_count'] for row in masks) == TARGET_TOTAL[opts.scope], 'Fixed total target scope differs')
    discoveries = jsonl_rows(root / 'discovery.jsonl')
    discovery_by_key = {(int(row['seed']), int(row['fold'])): row for row in discoveries}
    require(len(discovery_by_key) == len(discoveries) == len(axes) and set(discovery_by_key) == set(axes), 'Discovery artifact coverage differs')
    collected = {name: [] for name in ('selection_path', 'selections', 'coverage', 'cells', 'target_metrics', 'panels', 'source_blocks', 'reference_diagnostics', 'graph_diagnostics', 'coefficient_diagnostics', 'solver_trace_diagnostics')}
    scored = 0
    unit_times = []
    for key in axes:
        require(time.monotonic() - started < opts.max_seconds, 'Independent audit time budget exhausted')
        unit_started = time.monotonic()
        replay = audit_unit(root, members_by_key[key], {b: masks_by_key[key + (b,)] for b in range(3)}, discovery_by_key[key], input_records, original)
        for name in collected:
            collected[name].extend(replay[name])
        scored += replay['scoring_prediction_values']
        unit_times.append({'seed': key[0], 'fold': key[1], 'audit_seconds': time.monotonic() - unit_started})
    require(scored == SCORING_VALUES[opts.scope], 'Selected scoring prediction count differs')
    identities = ('seed', 'fold', 'panel', 'role', 'method', 'candidate_index')
    tables = {'selection_path.csv': (collected['selection_path'], identities),
              'selections.csv': (collected['selections'], ('seed', 'fold', 'method')),
              'coverage.csv.gz': (collected['coverage'], ('seed', 'fold', 'panel', 'role', 'target_index', 'cohort')),
              'target_cohort_metrics.csv.gz': (collected['cells'], identities + ('target_index', 'cohort')),
              'target_metrics.csv.gz': (collected['target_metrics'], identities + ('target_index',)),
              'panel_metrics.csv': (collected['panels'], identities)}
    units, summary, paired, screen = aggregate_tables(collected['panels'], collected['selections'], axes, opts.scope)
    tables.update({'units.csv': (units, ('seed', 'fold', 'method')), 'summary.csv': (summary, ('method',)), 'paired.csv': (paired, ('control',))})
    for filename, (expected, keys) in tables.items():
        compare_table(csv_rows(root / filename), expected, keys, filename)
    counts = {'units': len(axes), 'panels': len(masks), 'target_panel_tasks': TARGET_TOTAL[opts.scope],
              'selection_path_rows': len(collected['selection_path']), 'selections': len(collected['selections']),
              'scoring_prediction_values': scored,
              **{name: len(rows) for name, (rows, _) in tables.items() if name not in ('selection_path.csv', 'selections.csv')}}
    require(config['counts'] == counts and completion['counts'] == counts, 'Completed scalar/table counts differ')
    require(config['metrics'].get('fixed_screen_evaluated') == (opts.scope == 'full')
            and config['metrics'].get('fixed_screen_passed') == screen['advance'], 'Reported fixed screen differs')
    require(time.monotonic() - started < opts.max_seconds, 'Independent audit time budget exhausted')
    for name, expected_sha in input_hashes.items():
        require(sha(root / name) == expected_sha, 'Run artifact changed during audit: ' + name)
    require(sha(root / 'completion.json') == provenance['completion_sha256'] and sha(root / 'manifest.json') == provenance['manifest_sha256'], 'Completion binding changed during audit')
    for name, expected_sha in config['source_sha256'].items():
        require(sha(safe_path(opts.source_root) / name) == expected_sha, 'Source changed during audit')
    for name, expected_sha in parent['input_sha256'].items():
        require(sha(safe_path(opts.e14_run) / name) == expected_sha, 'Parent changed during audit')
    for name, identity in source_identity['actual_files'].items():
        info = safe_path(identity['path']).stat()
        require((info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino) == (identity['bytes'], identity['mtime_ns'], identity['device'], identity['inode']), 'Original input identity changed during audit')
        if not name.endswith('.npy'):
            require(sha(identity['path']) == source_identity['recorded_files'][name]['sha256'], 'Original index changed during audit')
    require(sha(HERE / 'audit.py') == own_hash and sha(opts.input_metadata) == opts.input_metadata_sha256
            and sha(opts.e14_audit) == opts.e14_audit_sha256, 'Auditor/input/parent evidence changed during replay')
    require(import_closure() == provenance['auditor_import_closure'], 'Auditor import closure changed during replay')
    elapsed = time.monotonic() - started
    report = {'valid': True, 'run': str(root), 'scope': opts.scope, 'auditor_sha256': own_hash, 'original_auditor_sha256': ORIGINAL_AUDITOR_SHA,
              'provenance': provenance, 'parent': parent, 'original_input_comparison': source_identity,
              'input_sha256': input_hashes, 'selection_boundary': barrier, 'counts': counts,
              'independently_replayed_solver_coefficients': sum(row['checked_solver_coefficients'] for row in collected['coefficient_diagnostics']),
              'fixed_screen_evaluated': opts.scope == 'full', 'fixed_screen': screen, 'elapsed_seconds': elapsed,
              'audit_threads': 4, 'original_e16_complete': False, 'numerical_revision': True, 'cumulative_model_budget_independently_reconstructed': False, 'interpretation': NOTE,
              'limitations': ['Historical upstream preprocessing and biological meaning are not audited.',
                              'No complete 5GB source-matrix hash is claimed; only all permitted saved blocks plus metadata identities are checked.',
                              'Every saved CD/polish certificate and continuation hash is independently replayed; actual sklearn sweeps/warnings and execution chronology remain bound source/metadata evidence, not a literal trace.',
                              'PCA full spectrum, leading-basis covariance/eigen equations and observed-only query solves are replayed; a particular basis inside an exactly tied eigenspace is not uniquely identifiable.',
                              'Numerically replayed predictions are compared at 1e-9 relative/absolute tolerance; original raw blocks and means remain exact, and saved verified values preserve exact validation tie decisions.']}
    report_tables = {name + '.csv': collected[name] for name in ('source_blocks', 'reference_diagnostics', 'graph_diagnostics', 'coefficient_diagnostics', 'solver_trace_diagnostics')}
    report_tables['audit_runtime.csv'] = unit_times
    if opts.scope == 'full':
        report_tables.update(recomputed_units=units, recomputed_summary=summary, recomputed_paired=paired)
        report_tables = {name if name.endswith('.csv') else name + '.csv': rows for name, rows in report_tables.items()}
    write_report(opts.output, report, report_tables)
    return report


def parser():
    """Expose explicit immutable execution, ancestor and relocated-original-source bindings."""
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--run', type=Path, required=True)
    result.add_argument('--scope', choices=('smoke', 'full'), required=True)
    result.add_argument('--output', type=Path, required=True)
    result.add_argument('--source-root', type=Path, required=True)
    result.add_argument('--expected-script-sha256', required=True)
    for name in ('launcher-status', 'source-manifest'):
        result.add_argument('--' + name, type=Path, required=True)
        result.add_argument('--' + name + '-sha256', required=True)
    result.add_argument('--launcher-source', type=Path, required=True)
    result.add_argument('--e14-run', type=Path, required=True)
    result.add_argument('--e14-audit', type=Path, required=True)
    result.add_argument('--e14-audit-sha256', required=True)
    result.add_argument('--e14-launcher-status', type=Path, required=True)
    result.add_argument('--input-metadata', type=Path, required=True)
    result.add_argument('--input-metadata-sha256', required=True)
    result.add_argument('--processed-dir', type=Path, required=True)
    result.add_argument('--max-seconds', type=float, default=1800.)
    return result


def main(argv=None):
    """Audit within four numerical threads and emit only final status/counts to stdout."""
    opts = parser().parse_args(argv)
    require(math.isfinite(opts.max_seconds) and 0 < opts.max_seconds <= 5400, 'Invalid audit runtime bound')
    with threadpool_limits(limits=4):
        report = execute(opts)
    print(json.dumps({'valid': report['valid'], 'counts': report['counts'], 'elapsed_seconds': report['elapsed_seconds'], 'output': str(opts.output)}, allow_nan=False))
    return report


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(json.dumps({'valid': False, 'error_type': type(error).__name__, 'error': str(error)}, allow_nan=False), file=sys.stderr)
        sys.exit(2)
