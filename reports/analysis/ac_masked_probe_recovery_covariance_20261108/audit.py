#!/usr/bin/env python3
"""Inactive draft E16 covariance amendment; full frozen audit replay is retained."""
import argparse
import ast
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import sys
import types

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BUDGET_PATH = HERE.parent / 'ac_masked_probe_recovery_budget_20261108/audit.py'
BUDGET_SHA = '18709cb41b993cb3cdb7a1a23bf2a10bb9b2a3ae43fe7fed8472ed80f8faf224'
MODEL_MANIFEST_SHA = '18aba20051392ae40342ac7a64173100a5824f8bccf950c98820d9491e01ede4'
if hashlib.sha256(BUDGET_PATH.read_bytes()).hexdigest() != BUDGET_SHA:
    raise RuntimeError('Frozen budget auditor changed')
_spec = importlib.util.spec_from_file_location('covariance_frozen_budget_audit', BUDGET_PATH)
budget = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(budget)
original = budget.original
require, AuditError = budget.require, budget.AuditError
sha, safe_path, read_json = budget.sha, budget.safe_path, budget.read_json
array_close = budget.array_close
observed_moments, standardize = original.observed_moments, original.standardize
MAX_AUDIT_SECONDS = 6300.


def clone_function(function, replacements):
    """Copy a function namespace and replace only explicitly named global bindings."""
    require(set(replacements) <= set(function.__globals__), 'Unknown cloned global')
    namespace = dict(function.__globals__)
    namespace.update(replacements)
    clone = types.FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    clone.__kwdefaults__ = function.__kwdefaults__
    clone.__annotations__ = dict(function.__annotations__)
    clone.__doc__ = function.__doc__
    return clone


def covariance_certificate(centered, V, singular, projected):
    """Retain raw diagonal accuracy and check covariance on the leading-energy scale."""
    gram = projected.T @ projected
    expected = np.diag(singular[:16] ** 2)
    array_close(np.diag(gram), np.diag(expected), 'PCA fitting diagonal covariance differs', 1e-8)
    raw_delta = gram - expected
    raw_pass = bool(np.allclose(gram, expected, rtol=1e-8, atol=1e-8))
    if singular[0] == 0.:
        require(np.all(singular == 0.) and np.all(centered == 0.), 'Zero PCA spectrum requires exact-zero fitting input')
        normalized_delta = np.zeros((16, 16), dtype=np.float64)
        zero = True
    else:
        require(singular[0] > 0., 'Invalid leading PCA singular value')
        normalized = projected / singular[0]
        expected_normalized = np.diag((singular[:16] / singular[0]) ** 2)
        actual_normalized = normalized.T @ normalized
        array_close(actual_normalized, expected_normalized, 'PCA normalized fitting covariance differs', 1e-8)
        normalized_delta = actual_normalized - expected_normalized
        zero = False
    off = ~np.eye(16, dtype=bool)
    return {'pca_covariance_certificate_amended': True, 'pca_zero_spectrum_exact_input': zero,
            'pca_original_raw_covariance_passed': raw_pass,
            'pca_raw_covariance_max_abs': float(np.max(np.abs(raw_delta))),
            'pca_raw_covariance_diagonal_max_abs': float(np.max(np.abs(np.diag(raw_delta)))),
            'pca_raw_covariance_offdiagonal_max_abs': float(np.max(np.abs(raw_delta[off]))),
            'pca_normalized_covariance_max_abs': float(np.max(np.abs(normalized_delta))),
            'pca_normalized_covariance_offdiagonal_max_abs': float(np.max(np.abs(normalized_delta[off]))),
            'pca_leading_singular_value': float(singular[0])}


def reference_checks(raw, arrays, global_columns, fit_rows):
    """Keep every original fitting/PCA check except the declared covariance replacement."""
    moments = observed_moments(raw)
    for name, value in (('global_columns', global_columns), ('fit_rows', fit_rows), ('mean', moments['mean']),
                        ('sd', moments['sd']), ('scale', moments['scale']), ('constant', moments['constant'].astype(np.uint8)),
                        ('small', moments['low'].astype(np.uint8)), ('observed_count', moments['count'])):
        require(np.array_equal(arrays['ref__' + name], value), 'Fitting reference differs: ' + name)
    z = standardize(raw, moments['mean'], moments['scale'])
    constant = np.all(z == z[0], axis=0)
    center = np.asarray([z[0, j] if constant[j] else np.mean(np.ascontiguousarray(z[:, j]), dtype=np.float64) for j in range(z.shape[1])])
    centered = np.ascontiguousarray(z - center)
    centered[:, constant] = 0.
    require(np.array_equal(arrays['ref__pca_center'], center), 'PCA fitting center differs')
    V, singular, pivots = (arrays['ref__' + key] for key in ('pca_loadings', 'pca_singular_values', 'pca_sign_pivots'))
    require(V.shape == (raw.shape[1], 16) and np.isfinite(V).all(), 'PCA rank/basis shape differs')
    require(np.array_equal(pivots, np.argmax(np.abs(V), axis=0)) and np.all(V[pivots, np.arange(16)] > 0), 'PCA sign convention differs')
    array_close(V.T @ V, np.eye(16), 'PCA basis not orthonormal', 1e-10)
    require(singular.shape == (min(raw.shape),) and np.isfinite(singular).all() and np.all(singular >= 0)
            and np.all(singular[:-1] >= singular[1:]), 'Invalid full PCA spectrum')
    actual = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    array_close(singular, actual, 'PCA full fitting spectrum differs', 1e-9)
    projected = centered @ V
    covariance = covariance_certificate(centered, V, singular, projected)
    residual = centered.T @ projected - V * singular[:16] ** 2
    require(np.linalg.norm(residual) <= 1e-8 * max(1., float(singular[0] ** 2)), 'PCA eigenvector equation differs')
    return moments, {'constant_columns': int(moments['constant'].sum()), 'small_columns': int(moments['low'].sum()),
                     'orthogonality_max_abs': float(np.max(np.abs(V.T @ V - np.eye(16)))),
                     'pca_eigen_residual_l2': float(np.linalg.norm(residual)), **covariance}


SCIENTIFIC_UNIT = clone_function(original.audit_unit, {'reference_checks': reference_checks})
ORIGINAL_PROXY = types.SimpleNamespace(**vars(original))
ORIGINAL_PROXY.audit_unit = SCIENTIFIC_UNIT
AUDIT_UNIT = clone_function(budget.audit_unit, {'original': ORIGINAL_PROXY})


def substitution_checks():
    """Verify copied namespaces leave frozen functions/modules untouched."""
    require(sha(BUDGET_PATH) == BUDGET_SHA, 'Frozen budget auditor changed')
    require(SCIENTIFIC_UNIT.__code__ is original.audit_unit.__code__ and AUDIT_UNIT.__code__ is budget.audit_unit.__code__, 'Unit audit code changed')
    for function, prior, changed in ((SCIENTIFIC_UNIT, original.audit_unit, {'reference_checks'}), (AUDIT_UNIT, budget.audit_unit, {'original'})):
        require(function.__globals__ is not prior.__globals__ and set(function.__globals__) == set(prior.__globals__), 'Cloned namespace not isolated')
        require({key for key in function.__globals__ if function.__globals__[key] is not prior.__globals__[key]} == changed, 'Undeclared scientific substitution')
    require(original.audit_unit.__globals__['reference_checks'] is original.reference_checks
            and budget.audit_unit.__globals__['original'] is original, 'Frozen module was mutated')
    return {'original_unit_code_identical': True, 'budget_unit_code_identical': True,
            'only_scientific_substitution': 'reference_checks', 'frozen_modules_unmodified': True}


def import_closure():
    """Extend the frozen first-party closure with only this new auditor source."""
    files = budget.import_closure()
    files[str((HERE / 'audit.py').relative_to(REPO))] = sha(HERE / 'audit.py')
    return files


def basic_completion(opts):
    """Bind a separately adopted amendment, then apply every frozen model-run gate."""
    require(opts.scope == 'full', 'Covariance amendment requires all15 complete units')
    amendment = safe_path(HERE / 'AUDIT_AMENDMENT.md')
    require(amendment.exists(), 'Draft amendment is inactive')
    require(sha(amendment) == opts.audit_amendment_sha256 and '**Status: adopted' in amendment.read_text(), 'Amendment not explicitly adopted/pinned')
    require(opts.source_manifest_sha256 == MODEL_MANIFEST_SHA, 'Original model snapshot manifest differs')
    manifest, manifest_sha = read_json(opts.audit_amendment_manifest, opts.audit_amendment_manifest_sha256)
    require(manifest.get('original_model_source_manifest_sha256') == MODEL_MANIFEST_SHA
            and manifest.get('original_auditor_sha256') == BUDGET_SHA
            and manifest.get('audit_amendment_sha256') == opts.audit_amendment_sha256, 'Amendment lineage differs')
    closure = import_closure()
    required = dict(closure)
    required[str(amendment.relative_to(REPO))] = opts.audit_amendment_sha256
    required[str((HERE / 'test_audit.py').relative_to(REPO))] = sha(HERE / 'test_audit.py')
    require(all(manifest.get('files', {}).get(name) == digest for name, digest in required.items()), 'Amended audit source closure unbound')
    failed_status, failed_sha = read_json(opts.prior_audit_status, opts.prior_audit_status_sha256)
    require(failed_status.get('state') == 'failed' and failed_status.get('returncode') not in (0, None)
            and failed_status.get('timed_out') is False, 'Original failed audit evidence missing')
    require(manifest.get('prior_audit_status_sha256') == failed_sha, 'Prior failed audit status unbound')
    command = [part for part in failed_status.get('command', []) if part != '-u']
    require('--run' in command and safe_path(command[command.index('--run') + 1]) == safe_path(opts.run)
            and '--scope' in command and command[command.index('--scope') + 1] == 'full', 'Failed audit belongs to another run/scope')
    require('--output' in command and safe_path(command[command.index('--output') + 1]) != safe_path(opts.output)
            and not safe_path(opts.output).exists(), 'Fresh audit output required; preserve failed audit')
    config, completion, model_manifest, axes, provenance = budget.basic_completion(opts)
    provenance['original_auditor_import_closure'] = provenance['auditor_import_closure']
    provenance['auditor_import_closure'] = closure
    provenance['covariance_audit_amendment'] = {'document_sha256': opts.audit_amendment_sha256,
        'manifest_sha256': manifest_sha, 'manifest_path': str(safe_path(opts.audit_amendment_manifest)),
        'prior_audit_status_sha256': failed_sha, 'prior_audit_status_path': str(safe_path(opts.prior_audit_status)),
        'original_model_source_manifest_sha256': MODEL_MANIFEST_SHA, 'parent_auditor_sha256': BUDGET_SHA,
        'certificate_changed': True, **substitution_checks()}
    return config, completion, model_manifest, axes, provenance


def write_report(output, report, tables):
    """Recheck amendment bindings and write success only after all report tables."""
    proof = report['provenance']['covariance_audit_amendment']
    require(sha(HERE / 'AUDIT_AMENDMENT.md') == proof['document_sha256']
            and sha(proof['manifest_path']) == proof['manifest_sha256']
            and sha(proof['prior_audit_status_path']) == proof['prior_audit_status_sha256'], 'Amendment evidence changed during replay')
    report['covariance_certificate_amended'] = True
    report['parent_frozen_auditor_sha256'] = BUDGET_SHA
    report['limitations'].append('This separately amended audit replaces the absolute off-diagonal PCA covariance certificate with a leading-spectrum-normalized certificate; the original failed audit remains preserved.')
    budget.write_report(output, report, tables)


EXECUTE = clone_function(budget.execute, {'HERE': HERE, 'basic_completion': basic_completion,
    'audit_unit': AUDIT_UNIT, 'import_closure': import_closure, 'write_report': write_report})


def parser():
    """Add explicit amendment/failed-audit bindings to unchanged original model arguments."""
    result = budget.parser()
    for name in ('audit-amendment-manifest', 'prior-audit-status'):
        result.add_argument('--' + name, type=Path, required=True)
        result.add_argument('--' + name + '-sha256', required=True)
    result.add_argument('--audit-amendment-sha256', required=True)
    return result


def main(argv=None):
    """Require explicit adoption and preserve the remaining whole-audit runtime ceiling."""
    opts = parser().parse_args(argv)
    require(math.isfinite(opts.max_seconds) and 0 < opts.max_seconds <= MAX_AUDIT_SECONDS, 'Invalid6300s audit bound')
    with threadpool_limits(limits=4):
        report = EXECUTE(opts)
    print(json.dumps({'valid': report['valid'], 'counts': report['counts'], 'elapsed_seconds': report['elapsed_seconds'], 'output': str(opts.output)}, allow_nan=False))
    return report


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(json.dumps({'valid': False, 'error_type': type(error).__name__, 'error': str(error)}, allow_nan=False), file=sys.stderr)
        sys.exit(2)
