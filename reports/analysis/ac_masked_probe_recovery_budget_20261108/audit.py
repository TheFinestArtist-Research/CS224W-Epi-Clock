#!/usr/bin/env python3
"""Budget-amended E16 audit with unchanged scientific and active-set replay."""
import argparse
import ast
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
PLAN_SHA = 'cb07f1215e479842b2b4a1e373c654c1d0bd70e78ba36af5ca83acbde20173f9'
PRIOR_PLAN_SHA = 'b69d91ccea9f230d367198d13b34a41d477c362b7126cd0bb414bb255f4d0c18'
PRIOR_HELPER_SHA = '85ed4a8d540e0c26a855fa90a40f6f10b53a86a9f9de00b6d28078a7d6cf742d'
ORIGINAL_PLAN_SHA = 'd9fa3e8633430ac9b0da8444dd1cc0be5b5e591ecbac9692f28c569e39631043'
ORIGINAL_HELPER_SHA = 'b5588673049a618caa13dfde69ce82221d8310149da8259cc4d79c676a34d0ed'
ORIGINAL_RUNNER_SHA = '3b76a97915b0d575d8a4cdfef6aaa3152f654619a97d5d93a2e4f5c6faafa690'
CONFIG_SHA = original.CONFIG_SHA
INPUT_METADATA_SHA = original.INPUT_METADATA_SHA
N_SCREEN, N_MASK = 2000, 200
TARGET_TOTAL, SCORING_VALUES = original.TARGET_TOTAL.copy(), original.SCORING_VALUES.copy()
NOTE = original.NOTE + ' This is a separately named numerical revision; original E16 remains incomplete.'
RUNNER = 'masked_probe_budget_context_ac.py'
HELPER = 'masked_probe_active_ac.py'


RESOURCE_SHA = 'b0b730a6d510e27cbecc779475e832a62b5f64dddd16793b8066b35d6b4d490d'
PRIOR_RESOURCE_SHA = '09be63b068fbfe5e134840158b14257caf1409b77a234f507a50c1f4b0c7d449'
EXECUTION_CAP_SECONDS = 17000
ACTIVE_HELPER_SHA = 'de7115992250a93175cbcac26fe8cbab5df7704693b8999bf599fece5082faa7'
ACTIVE_RUNNER_SHA = '32dedb23d2189860c759bbb1e2fb6bf5e50bbe676c2243b5e744a4aaf6d8dbb0'
ACTIVE_AUDITOR = HERE.parent / 'ac_masked_probe_recovery_active_20261108/audit.py'
ACTIVE_AUDITOR_SHA = '7592c9330c35f22ecad6385af2862eba6cb403199f62ef47e19fb57163b7e6f9'


def continuity_checks():
    """Verify all inherited function ASTs except declared provenance/resource gates."""
    require(sha(ACTIVE_AUDITOR) == ACTIVE_AUDITOR_SHA, 'Active scientific auditor changed')
    before = ast.parse(safe_path(ACTIVE_AUDITOR).read_text())
    after = ast.parse(safe_path(HERE / 'audit.py').read_text())
    old = {node.name: node for node in before.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    new = {node.name: node for node in after.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    allowed = {'basic_completion', 'main'}
    require(set(new) == set(old) | {'continuity_checks'}, 'Budget auditor function inventory differs')
    unchanged = sorted(set(old) - allowed)
    for name in unchanged:
        require(ast.dump(old[name], include_attributes=False) == ast.dump(new[name], include_attributes=False),
                'Budget amendment changed scientific function: ' + name)
    return {'parent_auditor_sha256': ACTIVE_AUDITOR_SHA, 'unchanged_function_names': unchanged,
            'allowed_resource_provenance_function_changes': sorted(allowed),
            'new_guard_functions': ['continuity_checks'], 'scientific_function_ASTs_identical': True}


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
        relative = value.relative_to(REPO).parts
        if not (relative[:1] == ('src',) or relative[:2] == ('reports', 'analysis')):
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
    continuity = continuity_checks()
    require(sha(HERE / 'RESOURCE_WINDOW.md') == RESOURCE_SHA
            and sha(HERE / 'BUDGET.md') == PRIOR_RESOURCE_SHA, 'Frozen resource amendment differs')
    root = safe_path(opts.run)
    completion, completion_sha = read_json(root / 'completion.json')
    config, config_sha = read_json(root / 'config.json')
    require(config.get('status') == 'complete', 'Revised run incomplete; no matrices or metrics read')
    status, status_sha = read_json(opts.launcher_status, opts.launcher_status_sha256)
    require(status.get('state') == 'completed' and status.get('returncode') == 0 and status.get('timed_out') is False, 'Launcher not successfully complete')
    manifest, manifest_sha = read_json(opts.source_manifest, opts.source_manifest_sha256)
    require(sha(HERE / 'PLAN.md') == PLAN_SHA and config.get('plan_sha256') == PLAN_SHA
            and config.get('original_plan_sha256') == ORIGINAL_PLAN_SHA
            and config.get('prior_polished_plan_sha256') == PRIOR_PLAN_SHA, 'Revised/original plan identity differs')
    require(config.get('resource_amendment_sha256') == RESOURCE_SHA
            and config.get('prior_resource_amendment_sha256') == PRIOR_RESOURCE_SHA
            and config.get('intermediate_execution_cap_seconds') == 12000
            and completion.get('resource_amendment_sha256') == RESOURCE_SHA
            and completion.get('prior_resource_amendment_sha256') == PRIOR_RESOURCE_SHA
            and completion.get('intermediate_execution_cap_seconds') == 12000
            and completion.get('execution_cap_seconds') == EXECUTION_CAP_SECONDS
            and completion.get('prior_execution_cap_seconds') == 5400
            and completion.get('continuity_parent_runner_sha256') == ACTIVE_RUNNER_SHA
            and e8.utc(completion['absolute_deadline_utc']) == e8.utc('2026-11-09T08:58:46+00:00')
            and config.get('execution_cap_seconds') == EXECUTION_CAP_SECONDS
            and config.get('prior_execution_cap_seconds') == 5400
            and config.get('continuity_parent_runner_sha256') == ACTIVE_RUNNER_SHA
            and config.get('execution_budget_includes_original_and_revisions') is True
            and e8.utc(config['absolute_deadline_utc']) == e8.utc('2026-11-09T08:58:46+00:00'),
            'Resource amendment, cumulative accounting or deadline differs')
    sources = config.get('source_sha256', {})
    require(set(sources) == {RUNNER, HELPER, 'masked_probe_ac.py', 'masked_probe_polished_ac.py', 'config.py'}
            and sources.get(HELPER) == ACTIVE_HELPER_SHA
            and sources.get(RUNNER) == opts.expected_script_sha256 and sources.get('masked_probe_ac.py') == ORIGINAL_HELPER_SHA
            and sources.get('masked_probe_polished_ac.py') == PRIOR_HELPER_SHA
            and sources.get('config.py') == CONFIG_SHA and config.get('original_runner_sha256') == ORIGINAL_RUNNER_SHA
            and config.get('original_helper_sha256') == ORIGINAL_HELPER_SHA
            and config.get('prior_polished_helper_sha256') == PRIOR_HELPER_SHA
            and config.get('original_e16_complete') is False, 'Scientific source lineage differs')
    for name, expected in sources.items():
        digest(expected, name)
        require(manifest.get('files', {}).get('src/' + name) == expected
                and sha(safe_path(opts.source_root) / name) == expected, 'Scientific source changed: ' + name)
    for path, expected in ((ACTIVE_AUDITOR, ACTIVE_AUDITOR_SHA), (HERE / 'BUDGET.md', PRIOR_RESOURCE_SHA),
                           (HERE / 'RESOURCE_WINDOW.md', RESOURCE_SHA)):
        require(manifest.get('files', {}).get(str(path.relative_to(REPO))) == expected, 'Budget continuity/amendment evidence unbound')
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
    require(0 <= float(status['elapsed_seconds']) <= EXECUTION_CAP_SECONDS and e8.utc(status['deadline']) <= e8.utc('2026-11-09T08:58:46+00:00'), 'Execution exceeds amended shared bounds')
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
        'plan_sha256': PLAN_SHA, 'original_plan_sha256': ORIGINAL_PLAN_SHA,
        'prior_polished_plan_sha256': PRIOR_PLAN_SHA, 'resource_amendment_sha256': RESOURCE_SHA,
        'execution_cap_seconds': EXECUTION_CAP_SECONDS, 'prior_execution_cap_seconds': 5400,
        'intermediate_execution_cap_seconds': 12000, 'prior_resource_amendment_sha256': PRIOR_RESOURCE_SHA,
        'scientific_continuity': continuity, 'completed_before_prediction_read': True}


def direct_state(X, y, beta, alpha, iterations):
    """Recompute full-X objective, gradient, KKT and signed dual in one pass."""
    n = len(y)
    residual = y - X @ beta
    ell, eta = .5 * alpha, .5 * alpha
    norm_squared = float(residual @ residual)
    beta_squared = float(beta @ beta)
    gradient = -(X.T @ residual) / n + eta * beta
    data = norm_squared / (2 * n)
    penalty = ell * float(np.sum(np.abs(beta), dtype=np.float64)) + .5 * eta * beta_squared
    objective = data + penalty
    maximum = float(np.max(np.abs(gradient), initial=0.))
    scale = min(1., ell / maximum) if maximum > 0. else 1.
    dual = scale * float(y @ residual) / n - scale * scale * (norm_squared + n * eta * beta_squared) / (2 * n)
    nonzero = beta != 0.
    violation = np.maximum(np.abs(gradient) - ell, 0.)
    violation[nonzero] = np.abs(gradient[nonzero] + ell * np.sign(beta[nonzero]))
    certificate = np.asarray([data, penalty, objective, float(np.max(violation, initial=0.)),
                              abs(float(np.mean(residual, dtype=np.float64))), objective - dual,
                              iterations, np.count_nonzero(nonzero)], dtype=np.float64)
    require(np.isfinite(certificate).all() and np.isfinite(gradient).all(), 'Nonfinite full-X audit certificate')
    passed = bool(-1e-12 <= certificate[5] <= 1.01e-8 * float(np.mean(y * y, dtype=np.float64)) + 1e-12
                  and certificate[3] <= 1e-6 and certificate[4] <= 1e-10)
    return certificate, passed, gradient


def direct_certificate(X, y, beta, alpha, iterations):
    """Expose certificate/pass compatibility without a second numerical pass."""
    certificate, passed, _ = direct_state(X, y, beta, alpha, iterations)
    return certificate, passed


def check_certificate(saved, expected, label):
    """Compare stage arithmetic and exact discrete counts without trusting saved flags."""
    array_close(saved, expected, 'Direct stage certificate differs: ' + label, 1e-10)
    require(integer(saved[6], label + ':iterations') == int(expected[6])
            and integer(saved[7], label + ':nonzeros') == int(expected[7]), 'Stage certificate discrete count differs')


def center_finite(values):
    """Center each contiguous column with exact-constant handling independently."""
    values = np.ascontiguousarray(values, dtype=np.float64)
    constant = np.all(values == values[0], axis=0)
    means = np.asarray([values[0, j] if constant[j] else
                        np.mean(np.ascontiguousarray(values[:, j]), dtype=np.float64)
                        for j in range(values.shape[1])])
    centered = np.ascontiguousarray(values - means)
    centered[:, constant] = 0.
    return centered


def grouped_problems(raw, moments, available, targets, include_gram=True):
    """Yield full observed-mask groups, preserving fallback columns in grouped cross."""
    z = original.standardize(raw, moments['mean'], moments['scale'])
    groups = {}
    for j, target in enumerate(targets):
        groups.setdefault(moments['observed'][:, target].tobytes(), []).append(j)
    for group_id, members in enumerate(groups.values()):
        rows = moments['observed'][:, targets[members[0]]]
        X = center_finite(np.ascontiguousarray(z[rows][:, available]))
        Y = center_finite(np.ascontiguousarray(z[rows][:, targets[members]]))
        cross = X.T @ Y
        gram = np.ascontiguousarray(X.T @ X) if include_gram else None
        yield group_id, members, X, Y, gram, cross


def admission(gradient, working, source_ids, ell):
    """Choose one largest positive inactive violation with exact global-ID ties."""
    outside = np.ones(len(gradient), dtype=bool)
    outside[working] = False
    violations = np.maximum(np.abs(gradient) - ell, 0.)
    violations[~outside] = 0.
    largest = float(np.max(violations, initial=0.))
    require(largest > 0., 'Uncertified state has no positive inactive violation')
    tied = np.flatnonzero(outside & (violations == largest))
    entrant = int(tied[np.argmin(source_ids[tied])])
    return entrant, -int(np.sign(gradient[entrant])), largest


def trace_arrays(panel, width, targets):
    """Read actual CD/refinement records and verify finite shapes and ragged offsets."""
    prefix = 'panel__enet__stage__'
    cd_fields = ('target_index', 'candidate_index', 'iterations', 'reported_dual_gap', 'warning_count',
                 'warning_text', 'input_coefficient_sha256', 'coefficient', 'certificate', 'pass')
    active_fields = ('target_index', 'candidate_index', 'parent_cd_index', 'iteration', 'action',
                     'coefficient_before', 'coefficient_after', 'proposed', 'solve_defined',
                     'before_certificate', 'after_certificate', 'before_certificate_reused',
                     'after_certificate_reused', 'entrant_before', 'entering_index', 'entering_gradient',
                     'entering_violation', 'step_length', 'quadratic_decrement', 'objective_delta',
                     'objective_allowance', 'objective_pass', 'certificate_pass', 'accepted', 'state_sha256',
                     'after_state_sha256', 'solve_residual_inf')
    records = {}
    flag_fields = {'pass', 'solve_defined', 'before_certificate_reused', 'after_certificate_reused',
                   'objective_pass', 'certificate_pass', 'accepted'}
    integer_fields = {'target_index', 'candidate_index', 'parent_cd_index', 'iteration', 'iterations',
                      'warning_count', 'entrant_before', 'entering_index'}
    for kind, fields in (('cd', cd_fields), ('active', active_fields)):
        group = {field: panel[prefix + kind + '_' + field] for field in fields}
        count = len(group['target_index'])
        for field, array in group.items():
            expected = (count, width) if field in {'coefficient', 'coefficient_before', 'coefficient_after', 'proposed'} else (count, 8) if field in {'certificate', 'before_certificate', 'after_certificate'} else (count,)
            require(array.shape == expected, 'Optimizer record shape differs: ' + kind + '_' + field)
            if field in {'warning_text', 'input_coefficient_sha256', 'action', 'state_sha256', 'after_state_sha256'}:
                require(array.dtype.kind == 'U', 'Optimizer text is not Unicode')
            else:
                require(array.dtype.kind in 'iufb' and np.isfinite(array).all(), 'Nonfinite optimizer evidence')
                if field in integer_fields:
                    require(array.dtype.kind in 'iu', 'Noninteger optimizer index/count')
                if field in flag_fields:
                    require(array.dtype == np.uint8 and np.isin(array, [0, 1]).all(), 'Invalid optimizer flag')
        require(np.all((group['target_index'] >= 0) & (group['target_index'] < targets))
                and np.all((group['candidate_index'] >= 1) & (group['candidate_index'] <= 4)), 'Invalid optimizer target/candidate')
        records[kind] = group
    active = records['active']
    count = len(active['target_index'])
    for stem, fields in (('working_before', ('indices', 'signs')), ('working_after', ('indices', 'signs')),
                         ('crossing', ('indices', 'ratios')), ('hit', ('indices',))):
        offsets = panel[prefix + 'active_' + stem + '_offsets']
        require(offsets.dtype.kind in 'iu' and offsets.shape == (count+1,) and offsets[0] == 0
                and np.all(np.diff(offsets) >= 0), 'Invalid ragged active offsets: ' + stem)
        active[stem + '_offsets'] = offsets
        for field in fields:
            array = panel[prefix + 'active_' + stem + '_' + field]
            require(array.ndim == 1 and len(array) == offsets[-1] and np.isfinite(array).all(), 'Invalid ragged payload: ' + stem)
            if field == 'indices':
                require(array.dtype.kind in 'iu' and np.all((array >= 0) & (array < width)), 'Invalid ragged source positions')
            elif field == 'signs':
                require(array.dtype.kind in 'iu' and np.isin(array, [-1, 1]).all(), 'Invalid working signs')
            else:
                require(array.dtype.kind == 'f' and np.all((array > 0.) & (array <= 1.)), 'Invalid boundary ratios')
            active[stem + '_' + field] = array
    names = ('solver_route', 'accepted_cd_index', 'accepted_active_index', 'stage_count',
             'active_step_count', 'total_iterations', 'last_sklearn_gap')
    final = {name: panel['panel__enet__' + name] for name in names}
    require(all(value.shape == (5, targets) for value in final.values()), 'Final active route shape differs')
    require(final['solver_route'].dtype.kind == 'U'
            and np.isin(final['solver_route'], ['analytic', 'cd', 'active']).all(), 'Unknown active final route')
    for name, value in final.items():
        if name != 'solver_route':
            require(value.dtype.kind in 'iuf' and np.isfinite(value).all(), 'Invalid final active metadata')
            if name != 'last_sklearn_gap':
                require(value.dtype.kind in 'iu', 'Noninteger final active count')
    return records['cd'], active, final


def ragged(active, stem, index):
    """Return one actual step's ragged indices and associated signs or ratios."""
    start, end = active[stem + '_offsets'][index:index+2]
    indices = active[stem + '_indices'][start:end]
    require(len(np.unique(indices)) == len(indices), 'Duplicate active-set/boundary index')
    if stem in ('working_before', 'working_after'):
        return indices, active[stem + '_signs'][start:end]
    if stem == 'crossing':
        return indices, active[stem + '_ratios'][start:end]
    return indices


def working_matches(indices, signs, expected, expected_signs):
    """Compare working membership and signs without confusing order with selection."""
    require(len(indices) == len(expected) and set(map(int, indices)) == set(map(int, expected)), 'Working membership differs')
    wanted = dict(zip(map(int, expected), map(int, expected_signs)))
    require(all(int(sign) == wanted[int(index)] for index, sign in zip(indices, signs)), 'Working sign differs')


def bytes_equal(left, right):
    """Require exact floating state identity including signed zero and dtype."""
    return e8.array_hash(left) == e8.array_hash(right)





def state_hash(beta, working, signs):
    """Reproduce the documented concatenated coefficient/index/sign hash."""
    values = (np.ascontiguousarray(beta, dtype=np.float64), np.ascontiguousarray(working, dtype=np.int64),
              np.ascontiguousarray(signs, dtype=np.int8))
    return hashlib.sha256(''.join(e8.array_hash(value) for value in values).encode('ascii')).hexdigest()


def refinement_checks(active, indices, X, y, gram, cross, alpha, source_ids, cd_beta, cd_cert, cd_index, iterations, initial_evaluation=None):
    """Replay actual working states, signed equations, boundaries and one-at-a-time entries."""
    require(1 <= len(indices) <= 256, 'Active iteration count outside frozen bound')
    beta = cd_beta.copy()
    working = np.flatnonzero(beta != 0.).astype(np.int64)
    signs = np.sign(beta[working]).astype(np.int8)
    entrant = -1
    previous_certificate = cd_cert
    visited = set()
    maximum_residual = 0.
    cached_beta = cd_beta.copy() if initial_evaluation is not None else None
    cached_value = initial_evaluation
    q = cross / len(y)

    def direct(value):
        """Reuse only the immediately preceding independently computed identical state."""
        nonlocal cached_beta, cached_value
        if cached_beta is None or not bytes_equal(cached_beta, value):
            cached_value = direct_state(X, y, value, alpha, iterations)
            cached_beta = value.copy()
        return cached_value

    for step, index in enumerate(indices, 1):
        index = int(index)
        require(integer(active['iteration'][index], 'active iteration') == step
                and integer(active['parent_cd_index'][index], 'CD parent') == cd_index, 'Active iteration/parent linkage differs')
        before = active['coefficient_before'][index]
        after = active['coefficient_after'][index]
        require(bytes_equal(before, beta), 'Active coefficient continuation differs')
        W, S = ragged(active, 'working_before', index)
        require(np.all(np.diff(W) > 0), 'Working columns not in deterministic local order')
        working_matches(W, S, working, signs)
        require(integer(active['entrant_before'][index], 'entrant before') == entrant, 'Deliberate zero entrant differs')
        zeros = W[beta[W] == 0.]
        require((entrant < 0 and not len(zeros)) or (entrant >= 0 and np.array_equal(zeros, [entrant])), 'Unexplained zero working member')
        require(np.all(S[beta[W] != 0.] * beta[W][beta[W] != 0.] > 0.), 'Current working sign differs')
        require(np.all(beta[np.setdiff1d(np.arange(len(beta)), W)] == 0.), 'Nonzero coefficient outside working set')
        wanted_hash = state_hash(beta, W, S)
        require(active['state_sha256'][index] == wanted_hash and wanted_hash not in visited, 'Repeated or incorrect complete state hash')
        visited.add(wanted_hash)
        before_cert, before_pass, gradient = direct(beta)
        check_certificate(active['before_certificate'][index], before_cert, 'active before')
        require(not before_pass, 'Continued refinement after first direct certification')
        if active['before_certificate_reused'][index]:
            require(bytes_equal(active['before_certificate'][index], previous_certificate), 'Cached before-certificate differs')
        expected_entrant, expected_gradient, expected_violation = -1, 0., 0.
        expected_cross = np.empty(0, np.int64)
        expected_ratios = np.empty(0)
        expected_hit = np.empty(0, np.int64)
        expected_step, decrement, residual_error = 0., 0., 0.
        proposed = active['proposed'][index]
        if not len(W):
            require(active['solve_defined'][index] == 0 and np.all(proposed == 0.), 'Empty working set contains a solve')
            expected_beta = beta.copy()
            after_cert, after_pass, after_gradient = before_cert, False, gradient
            chosen, sign, violation = admission(gradient, W, source_ids, .5*alpha)
            expected_W, expected_S = np.asarray([chosen], np.int64), np.asarray([sign], np.int8)
            expected_entrant, expected_gradient, expected_violation = chosen, float(gradient[chosen]), violation
            action, new_entrant = 'activate_empty', chosen
        else:
            require(active['solve_defined'][index] == 1 and np.all(proposed[np.setdiff1d(np.arange(len(beta)), W)] == 0.), 'Signed solution scope differs')
            sub = np.array(gram[np.ix_(W, W)] / len(y), copy=True)
            sub.flat[::len(W)+1] += .5*alpha
            right = q[W] - .5*alpha*S
            residual_error = float(np.max(np.abs(sub @ proposed[W] - right), initial=0.))
            require(residual_error <= 1e-9*max(1., float(np.max(np.abs(right), initial=0.))), 'Signed active solve residual too large')
            maximum_residual = max(maximum_residual, residual_error)
            if entrant >= 0:
                at = int(np.flatnonzero(W == entrant)[0])
                require(S[at]*proposed[entrant] > 0., 'New zero entrant has no correctly signed direction')
            crossing = (beta[W] != 0.) & (S*proposed[W] <= 0.)
            expected_cross = W[crossing]
            expected_ratios = beta[expected_cross] / (beta[expected_cross] - proposed[expected_cross])
            require(np.isfinite(expected_ratios).all() and np.all((expected_ratios > 0.) & (expected_ratios <= 1.)), 'Invalid reconstructed boundary ratio')
            step_length = float(np.min(expected_ratios)) if len(expected_ratios) else 1.
            expected_hit = expected_cross[expected_ratios == step_length] if len(expected_ratios) else np.empty(0, np.int64)
            expected_hit = expected_hit[np.argsort(source_ids[expected_hit], kind='stable')]
            direction = proposed[W] - beta[W]
            moving = bool(np.any(direction != 0.))
            expected_beta = beta.copy()
            if moving:
                signed_gradient = sub @ beta[W] - q[W] + .5*alpha*S
                decrement = float(step_length*(signed_gradient @ direction) + .5*step_length*step_length*(direction @ (sub @ direction)))
                require(np.isfinite(decrement) and decrement < 0., 'Movement lacks strict signed quadratic descent')
                expected_beta[W] = beta[W] + step_length*direction if len(expected_hit) else proposed[W]
                expected_beta[expected_hit] = 0.
                expected_step = step_length
            else:
                require(not len(expected_hit), 'Boundary claims a zero movement')
            array_close(after, expected_beta, 'Active movement differs', 1e-12)
            # Use verified saved bytes for exact reuse/tie decisions after numerical replay.
            after_cert, after_pass, after_gradient = direct(after)
            remaining = ~np.isin(W, expected_hit)
            require(np.all(S[remaining]*after[W[remaining]] > 0.), 'Unexplained non-hitting sign crossing')
            expected_W, expected_S = W[remaining], S[remaining]
            new_entrant = -1
            if after_pass:
                action = 'boundary' if len(expected_hit) else 'conditional_accept'
            elif len(expected_hit):
                action = 'boundary'
            else:
                chosen, sign, violation = admission(after_gradient, expected_W, source_ids, .5*alpha)
                expected_W = np.append(expected_W, chosen)
                expected_S = np.append(expected_S, np.int8(sign))
                order = np.argsort(expected_W, kind='stable')
                expected_W, expected_S = expected_W[order], expected_S[order]
                expected_entrant, expected_gradient, expected_violation = chosen, float(after_gradient[chosen]), violation
                action, new_entrant = 'conditional_activate', chosen
        array_close(after, expected_beta, 'Step coefficient arithmetic differs', 1e-12)
        C, R = ragged(active, 'crossing', index)
        require(np.array_equal(C, expected_cross) and np.array_equal(ragged(active, 'hit', index), expected_hit), 'Boundary membership/global-ID order differs')
        array_close(R, expected_ratios, 'Saved boundary ratios differ', 1e-13)
        AW, AS = ragged(active, 'working_after', index)
        require(np.array_equal(AW, expected_W) and np.array_equal(AS, expected_S), 'Working update or single admission differs')
        require(active['action'][index] == action and active['after_state_sha256'][index] == state_hash(after, AW, AS), 'Active action/final state hash differs')
        require(integer(active['entering_index'][index], 'entry') == expected_entrant, 'Inactive entry differs from maximum/global-ID tie rule')
        for field, value, tolerance in (('entering_gradient', expected_gradient, 1e-12), ('entering_violation', expected_violation, 1e-12),
                                         ('step_length', expected_step, 1e-13), ('quadratic_decrement', decrement, 1e-11),
                                         ('solve_residual_inf', residual_error, 1e-10)):
            close(active[field][index], value, 'Active scalar differs: '+field, tolerance)
        allowance = 1e-12*max(1., abs(float(before_cert[2])))
        delta = float(after_cert[2] - before_cert[2])
        objective_pass = bool(after_cert[2] <= before_cert[2] + allowance)
        require(objective_pass and active['objective_pass'][index] == 1, 'Direct primal objective increased')
        close(active['objective_delta'][index], delta, 'Direct active objective difference', 1e-11)
        close(active['objective_allowance'][index], allowance, 'Direct objective allowance', 1e-15)
        check_certificate(active['after_certificate'][index], after_cert, 'active after')
        if active['after_certificate_reused'][index]:
            require(bytes_equal(before, after) and bytes_equal(active['before_certificate'][index], active['after_certificate'][index]), 'Certificate reused at a changed vector')
        require(bool(active['certificate_pass'][index]) == after_pass and bool(active['accepted'][index]) == after_pass, 'Active acceptance differs')
        if after_pass:
            require(index == int(indices[-1]), 'Refinement continued after first accepted state')
            return after.copy(), active['after_certificate'][index].copy(), maximum_residual
        beta, working, signs, entrant = after.copy(), AW.copy(), AS.copy(), new_entrant
        previous_certificate = active['after_certificate'][index]
    raise AuditError('Completed candidate exhausted active iterations without certification')


def solver_trace_checks(raw, moments, panel, global_columns):
    """Replay all actual candidates in production group/target/alpha order."""
    available, targets = panel['panel__available_positions'], panel['panel__target_positions']
    source_ids = np.asarray(global_columns, np.int64)[available]
    require(panel['panel__enet__grouped_Xty'].shape == (len(targets), len(available)), 'Grouped cross-product shape differs')
    require(len(np.unique(source_ids)) == len(source_ids), 'Source global identifiers not unique')
    cd, active, final = trace_arrays(panel, len(available), len(targets))
    visited_cd, visited_active, details = set(), set(), []
    for group_id, members, X, Y, gram, cross in grouped_problems(raw, moments, available, targets, include_gram=False):
        for local, j in enumerate(members):
            y = np.ascontiguousarray(Y[:, local])
            array_close(panel['panel__enet__grouped_Xty'][j], cross[:, local], 'Saved grouped cross-product differs', 1e-10)
            previous_alpha = np.zeros(len(available), dtype=np.float64)
            for ci in range(5):
                indices = np.flatnonzero((cd['target_index'] == j) & (cd['candidate_index'] == ci))
                steps = np.flatnonzero((active['target_index'] == j) & (active['candidate_index'] == ci))
                if panel['panel__enet__route'][ci, j] != 'solver':
                    require(not len(indices) and not len(steps) and final['solver_route'][ci, j] == 'analytic', 'Analytic candidate contains optimizer records')
                    for name, value in (('accepted_cd_index', -1), ('accepted_active_index', -1), ('stage_count', 0), ('active_step_count', 0), ('total_iterations', 0), ('last_sklearn_gap', 0)):
                        require(final[name][ci, j] == value, 'Analytic candidate has numerical route metadata')
                    previous_alpha = panel['panel__enet__coefficient'][ci, j].copy()
                    continue
                require(len(indices) == 1, 'Candidate must use exactly one CD call')
                index = int(indices[0])
                require(index == len(visited_cd), 'Production group/target/alpha CD order differs')
                visited_cd.add(index)
                iterations = int(cd['iterations'][index])
                require(1 <= iterations <= 1000 and cd['input_coefficient_sha256'][index] == e8.array_hash(previous_alpha), 'CD sweep bound or accepted-alpha warm start differs')
                warning_count = int(cd['warning_count'][index])
                require(warning_count in (0, 1) and (warning_count == 0) == (cd['warning_text'][index] == '')
                        and (warning_count == 0 or iterations == 1000), 'CD warning/iteration metadata differs')
                alpha = float(panel['panel__enet__alpha'][ci, j])
                wanted_alpha = EN[ci-1] * float(np.max(np.abs(cross[:, local]))) / (len(y)*.5)
                close(alpha, wanted_alpha, 'Grouped alpha differs', 1e-13)
                beta = cd['coefficient'][index]
                certificate, passed, gradient = direct_state(X, y, beta, alpha, iterations)
                check_certificate(cd['certificate'][index], certificate, 'CD')
                require(bool(cd['pass'][index]) == passed, 'CD direct acceptance differs')
                residual = 0.
                if passed:
                    require(not len(steps), 'Active solver ran after certified CD')
                    route, last_active = 'cd', -1
                    accepted_beta, accepted_certificate = beta, cd['certificate'][index]
                else:
                    require(len(steps) > 0 and np.array_equal(steps, np.arange(len(visited_active), len(visited_active)+len(steps))), 'Active record order differs')
                    if gram is None:
                        gram = np.ascontiguousarray(X.T @ X)
                    accepted_beta, accepted_certificate, residual = refinement_checks(active, steps, X, y, gram, cross[:, local], alpha, source_ids, beta, cd['certificate'][index], index, iterations, (certificate, passed, gradient))
                    route, last_active = 'active', int(steps[-1])
                    visited_active.update(map(int, steps))
                for name, wanted in (('solver_route', route), ('accepted_cd_index', index), ('accepted_active_index', last_active),
                                      ('stage_count', 1), ('active_step_count', len(steps)), ('total_iterations', iterations),
                                      ('last_sklearn_gap', cd['reported_dual_gap'][index])):
                    require(final[name][ci, j] == wanted, 'Final active acceptance linkage differs: '+name)
                require(bytes_equal(panel['panel__enet__coefficient'][ci, j], accepted_beta)
                        and bytes_equal(panel['panel__enet__certificate'][ci, j], accepted_certificate), 'Final accepted coefficient/certificate changed')
                previous_alpha = accepted_beta.copy()
                details.append({'target_index': j, 'candidate_index': ci, 'group_id': group_id, 'cd_iterations': iterations,
                                'refinement_iterations': len(steps), 'accepted_method': route, 'accepted_cd_index': index,
                                'accepted_active_index': last_active, 'warnings': warning_count, 'final_gap': float(accepted_certificate[5]),
                                'signed_system_residual_max_abs': residual})
    require(visited_cd == set(range(len(cd['coefficient']))) and visited_active == set(range(len(active['iteration']))), 'Orphan optimizer records')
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
        rows = solver_trace_checks(fitting, moments, panel, member['screen_global_columns'])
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
              'audit_threads': 4, 'original_e16_complete': False, 'numerical_revision': True, 'active_set_refinement': True, 'cumulative_model_budget_independently_reconstructed': False, 'interpretation': NOTE,
              'limitations': ['Historical upstream preprocessing and biological meaning are not audited.',
                              'No complete 5GB source-matrix hash is claimed; only all permitted saved blocks plus metadata identities are checked.',
                              'Saved CD/active-state certificates, signed-system residuals, support decisions and continuation hashes are independently replayed; actual sklearn sweeps/warnings, factorization execution and chronology remain bound source/metadata evidence, not a literal trace.',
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
    require(math.isfinite(opts.max_seconds) and 0 < opts.max_seconds <= EXECUTION_CAP_SECONDS, 'Invalid audit runtime bound')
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
