#!/usr/bin/env python3
"""Independent E16 original-beta, coefficient, prediction and weighted-metric audit."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shlex
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
E15_FILE = HERE.parent / 'ac_learned_retrieval_20261108/audit.py'
E15_SHA = '0cee5ea3a33889e85593d590642b6d5669a0334124019936fb1a7b5afc9cf2e2'
if hashlib.sha256(E15_FILE.read_bytes()).hexdigest() != E15_SHA:
    raise RuntimeError('Frozen utility auditor changed')
_spec = importlib.util.spec_from_file_location('e16_frozen_e15_audit', E15_FILE)
e15 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e15)
e14, e8 = e15.e14, e15.e8
AuditError, require, number, integer = e15.AuditError, e15.require, e15.number, e15.integer
safe_path, sha, read_json, csv_rows, jsonl_rows = e15.safe_path, e15.sha, e15.read_json, e15.csv_rows, e15.jsonl_rows
array_close, close, digest, int_array = e15.array_close, e15.close, e15.digest, e15.int_array
PLAN_SHA = 'd9fa3e8633430ac9b0da8444dd1cc0be5b5e591ecbac9692f28c569e39631043'
METHODS = ('real', 'rew0', 'rew1', 'dense', 'enet', 'pca', 'mean')
RIDGE = (.001, .03, 1., 30., 300.)
EN = (.9, .5, .1, .01)
PCA = (0., .01, .1, 1.)
CANDIDATES = {method: tuple(range(6 if method in METHODS[:4] else 5 if method in ('enet', 'pca') else 1)) for method in METHODS}
PARENT_AUDIT_SHA = e15.PARENT_AUDIT_SHA
CONFIG_SHA = '23ecb2aa9c1d57dcdb917de11f7dc55c6a81b87b39680cb24ebf948d0ff64bf7'
NOTE = ('Masked observed-beta recovery on reused overlapping development units. Independent source-block, '
        'coefficient optimality, prediction and weighting replay does not establish natural missingness, '
        'cross-platform transfer, biological regulation or improved chronological-age prediction. '
        'Selection chronology is supported by bound artifacts and reviewed source, not a literal execution trace.')


def raw_matrix(value, label):
    """Require an original float32 beta block, allowing NaNs but never infinities."""
    value = np.asarray(value)
    require(value.ndim == 2 and value.dtype == np.float32 and len(value) > 0, 'Invalid original beta block: ' + label)
    observed = np.isfinite(value)
    require(not np.isinf(value).any() and np.all((value[observed] >= 0) & (value[observed] <= 1)), 'Invalid original beta values: ' + label)
    return value, observed


def observed_moments(raw):
    """Independently compute population moments using original observed fitting entries."""
    raw, observed = raw_matrix(raw, 'fitting')
    count = observed.sum(axis=0)
    require(np.all(count > 0), 'An F column has no observed fitting entries')
    mean, sd, constant = np.empty(raw.shape[1]), np.empty(raw.shape[1]), np.empty(raw.shape[1], bool)
    for column in range(raw.shape[1]):
        values = np.ascontiguousarray(raw[observed[:, column], column], dtype=np.float64)
        constant[column] = bool(np.all(values == values[0]))
        mean[column] = values[0] if constant[column] else np.mean(values, dtype=np.float64)
        sd[column] = 0. if constant[column] else np.sqrt(np.mean((values - mean[column]) ** 2, dtype=np.float64))
    low = constant | (sd < 1e-6)
    return {'mean': mean, 'sd': sd, 'constant': constant, 'low': low, 'scale': np.where(low, 1., sd), 'count': count, 'observed': observed}


def standardize(raw, mean, scale):
    """Fill only predictor NaNs with fitting means and apply fitting scales."""
    raw, observed = raw_matrix(raw, 'predictors')
    result = (np.asarray(raw, dtype=np.float64) - mean) / scale
    result[~observed] = 0.
    require(np.isfinite(result).all(), 'Nonfinite standardized predictors')
    return np.ascontiguousarray(result)


def fixed_mask(seed, fold, panel, support, width=2000, size=200):
    """Reproduce the fixed mask and inherited-order targets independently."""
    rng = np.random.Generator(np.random.PCG64(251000 + 1000 * seed + 100 * fold + panel))
    mask = rng.permutation(width)[:size].astype(np.int64)
    available = np.flatnonzero(~np.isin(np.arange(width), mask)).astype(np.int64)
    targets = np.asarray([position for position in support if position in set(mask.tolist())], dtype=np.int64)
    require(len(targets) > 0, 'Empty target panel')
    return mask, available, targets


def target_problem(raw, moments, available, target):
    """Construct only the observed-target fitting rows and centered regression problem."""
    rows = np.flatnonzero(moments['observed'][:, target])
    X = standardize(raw[np.ix_(rows, available)], moments['mean'][available], moments['scale'][available])
    y = (np.asarray(raw[rows, target], dtype=np.float64) - moments['mean'][target]) / moments['scale'][target]
    constant = np.all(X == X[0], axis=0)
    xmean = np.asarray([X[0, j] if constant[j] else np.mean(np.ascontiguousarray(X[:, j]), dtype=np.float64) for j in range(X.shape[1])])
    Xc = np.ascontiguousarray(X - xmean)
    Xc[:, constant] = 0.
    ymean = float(y[0] if np.all(y == y[0]) else np.mean(y, dtype=np.float64))
    return rows, Xc, y - ymean, xmean, ymean


def target_correlations(X, y, eligible):
    """Calculate target-observed-row Pearson correlations with explicit zero exclusions."""
    xn = np.sqrt(np.sum(X * X, axis=0, dtype=np.float64))
    yn = float(np.sqrt(np.sum(y * y, dtype=np.float64)))
    defined = eligible & (xn > 0) & (yn > 0)
    values = np.zeros(X.shape[1], dtype=np.float64)
    values[defined] = (X[:, defined].T @ y) / (xn[defined] * yn)
    require(np.isfinite(values).all() and np.all(np.abs(values) <= 1. + 1e-12), 'Invalid fitting correlation')
    return values, defined


def real_edges(raw, moments, available, targets, global_columns):
    """Reconstruct up to16 Pearson-ranked sources per target, with global-index ties."""
    edges, values, masks = [], [], []
    eligible = ~moments['low'][available]
    for target in targets:
        if moments['low'][target]:
            corr, defined = np.zeros(len(available)), np.zeros(len(available), bool)
        else:
            _, X, y, _, _ = target_problem(raw, moments, available, int(target))
            corr, defined = target_correlations(X, y, eligible)
        valid = np.flatnonzero(defined & (corr != 0))
        order = valid[np.lexsort((global_columns[available[valid]], -np.abs(corr[valid])))][:16]
        edges.extend((int(available[position]), int(target)) for position in order)
        values.append(corr); masks.append(defined)
    return np.asarray(edges, dtype=np.int64).reshape(-1, 2), np.asarray(values), np.asarray(masks)


def optimality(X, y, beta, penalty, elastic=False):
    """Replay objective, intercept/KKT residuals and normalized ElasticNet dual gap."""
    X, y, beta = (np.asarray(value, dtype=np.float64) for value in (X, y, beta))
    require(X.ndim == 2 and y.shape == (len(X),) and beta.shape == (X.shape[1],)
            and len(X) > 0 and all(np.isfinite(v).all() for v in (X, y, beta)), 'Invalid coefficient problem')
    residual = X @ beta - y
    l1 = penalty * .5 if elastic else 0.
    l2 = penalty * .5 if elastic else penalty
    gradient = X.T @ residual / len(X) + l2 * beta
    if elastic:
        error = np.where(beta != 0, np.abs(gradient + l1 * np.sign(beta)), np.maximum(np.abs(gradient) - l1, 0.))
    else:
        error = np.abs(gradient)
    loss = float(np.mean(residual ** 2, dtype=np.float64) / 2.)
    penalized = float(l1 * np.sum(np.abs(beta)) + .5 * l2 * np.sum(beta ** 2))
    result = {'fit_data_loss': loss, 'fit_penalty': penalized, 'fit_objective': loss + penalized,
              'kkt_max_abs': float(np.max(error, initial=0)), 'intercept_gradient_abs': float(abs(np.mean(residual))),
              'nonzero_count': int(np.count_nonzero(beta))}
    if elastic:
        R = -residual
        n = len(X)
        dual_norm = float(np.max(np.abs(X.T @ R - n * l2 * beta), initial=0.))
        factor = n * l1 / dual_norm if dual_norm > n * l1 else 1.
        rnorm = float(R @ R)
        gap = (.5 * rnorm * (1 + factor ** 2) + n * l1 * np.sum(np.abs(beta))
               - factor * (R @ y) + .5 * n * l2 * (1 + factor ** 2) * (beta @ beta)) / n
        result['dual_gap'] = float(gap)
        result['dual_gap_upper'] = float(1.01e-8 * np.mean(y * y) + 1e-12)
    return result


def pca_predict(raw_A, available, targets, moments, center, loadings, tau, basis_cache=None):
    """Solve each observed-source latent problem independently using the frozen rank16 basis."""
    raw_A, observed = raw_matrix(raw_A, 'PCA query')
    require(loadings.shape == (len(moments['mean']), 16) and center.shape == moments['mean'].shape, 'PCA basis shape differs')
    output = np.empty((len(raw_A), len(targets)), dtype=np.float64)
    details = []
    basis_cache = {} if basis_cache is None else basis_cache
    for row in range(len(raw_A)):
        local = np.flatnonzero(observed[row])
        if not len(local):
            output[row] = moments['mean'][targets]
            details.append({'n_observed': 0, 'rank': 0, 'cutoff': 0., 'singular': np.empty(0), 'latent': np.zeros(16)})
            continue
        source = available[local]
        values = (raw_A[row, local].astype(np.float64) - moments['mean'][source]) / moments['scale'][source] - center[source]
        cache_key = source.tobytes()
        if cache_key not in basis_cache:
            V = np.ascontiguousarray(loadings[source])
            basis_cache[cache_key] = np.linalg.svd(V, full_matrices=False)
        u, singular, vt = basis_cache[cache_key]
        cutoff = float(np.finfo(np.float64).eps * max(len(source), 16) * singular[0]) if len(singular) else 0.
        factors = np.zeros_like(singular)
        if tau == 0:
            valid = singular > cutoff
            factors[valid] = 1. / singular[valid]
        else:
            factors = singular / (singular * singular + tau)
        latent = vt.T @ (factors * (u.T @ values))
        prediction = center[targets] + loadings[targets] @ latent
        output[row] = moments['mean'][targets] + moments['scale'][targets] * prediction
        output[row, moments['low'][targets]] = moments['mean'][targets[moments['low'][targets]]]
        details.append({'n_observed': len(source), 'rank': int(np.sum(singular > cutoff)), 'cutoff': cutoff, 'singular': singular, 'latent': latent})
    require(np.isfinite(output).all(), 'Nonfinite independent PCA prediction')
    return output, details


def recovery_metrics(truth, prediction, cohorts, targets):
    """Apply participant→cohort→target weighting using only original observed truths."""
    truth, observed = raw_matrix(truth, 'query truth')
    prediction = np.asarray(prediction, dtype=np.float64)
    require(prediction.shape == truth.shape and np.isfinite(prediction).all()
            and len(cohorts) == len(truth) and len(targets) == truth.shape[1], 'Invalid recovery metric arrays')
    clipped = np.clip(prediction, 0., 1.)
    cells, target_rows = [], []
    for column, target in enumerate(targets):
        eligible_cells = []
        for cohort in sorted(set(cohorts.tolist())):
            rows = (cohorts == cohort) & observed[:, column]
            count = int(rows.sum())
            entry = {'target_position': int(target), 'cohort': str(cohort), 'n_observed': count, 'scorable': bool(count)}
            if count:
                error = clipped[rows, column] - truth[rows, column].astype(np.float64)
                raw_error = prediction[rows, column] - truth[rows, column].astype(np.float64)
                entry.update(mse=float(np.mean(error ** 2)), unclipped_mse=float(np.mean(raw_error ** 2)),
                             mae=float(np.mean(np.abs(error))), outside_fraction=float(np.mean((prediction[rows, column] < 0) | (prediction[rows, column] > 1))))
                eligible_cells.append(entry)
            else:
                entry.update(mse=None, unclipped_mse=None, mae=None, outside_fraction=None)
            cells.append(entry)
        row = {'target_position': int(target), 'n_observed': int(observed[:, column].sum()), 'n_cohorts': len(eligible_cells), 'scorable': bool(eligible_cells)}
        for key in ('mse', 'unclipped_mse', 'mae', 'outside_fraction'):
            row[key] = float(np.mean([entry[key] for entry in eligible_cells])) if eligible_cells else None
        target_rows.append(row)
    eligible = [row for row in target_rows if row['scorable']]
    require(eligible, 'Entire query panel unscorable')
    panel = {key: float(np.mean([row[key] for row in eligible])) for key in ('mse', 'unclipped_mse', 'mae', 'outside_fraction')}
    panel.update(n_targets=len(targets), n_scorable_targets=len(eligible), n_observed=int(observed.sum()),
                 n_predictions=int(prediction.size), n_missing_truth=int((~observed).sum()))
    return panel, target_rows, cells


def choose_candidate(losses):
    """Select the first minimum without tolerances or post-result fallback."""
    values = np.asarray(losses, dtype=np.float64)
    require(values.ndim == 1 and len(values) and np.isfinite(values).all(), 'Invalid selection values')
    best = int(np.argmin(values))
    return best, int(np.sum(values == values[best]))


def fixed_screen(unit_scores):
    """Evaluate only the six predeclared comparisons on equal-panel/equal-unit MSE."""
    keys = sorted(unit_scores)
    require(keys == [(s, f) for s in range(3) for f in range(5)], 'Primary screen needs all15 units')
    comparisons = []
    for method in METHODS[1:]:
        real = np.asarray([unit_scores[key]['real'] for key in keys])
        control = np.asarray([unit_scores[key][method] for key in keys])
        relative = float((control.mean() - real.mean()) / control.mean()) if control.mean() > 0 else None
        seed_differences = [float(np.mean((real - control)[s * 5:(s + 1) * 5])) for s in range(3)]
        wins = int(np.sum(real < control))
        passed = bool(control.mean() > 0 and real.mean() < control.mean() and relative >= .02 and all(v < 0 for v in seed_differences) and wins >= 12)
        comparisons.append({'comparator': method, 'real_mse': float(real.mean()), 'comparator_mse': float(control.mean()),
                            'candidate_minus_control': float((real - control).mean()), 'relative_reduction': relative,
                            'seed_candidate_minus_control': seed_differences, 'unit_wins': wins, 'passed': passed})
    return {'advance': all(row['passed'] for row in comparisons), 'comparisons': comparisons,
            'scope': 'Fixed descriptive development screen; overlapping units are not independent replicates.'}


def reference_checks(raw, arrays, global_columns, fit_rows):
    """Check all fitting moments and saved PCA against the original fitting block."""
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
    array_close(projected.T @ projected, np.diag(singular[:16] ** 2), 'PCA fitting covariance differs', 1e-8)
    residual = centered.T @ projected - V * singular[:16] ** 2
    require(np.linalg.norm(residual) <= 1e-8 * max(1., float(singular[0] ** 2)), 'PCA eigenvector equation differs')
    return moments, {'constant_columns': int(moments['constant'].sum()), 'small_columns': int(moments['low'].sum()),
                     'orthogonality_max_abs': float(np.max(np.abs(V.T @ V - np.eye(16)))),
                     'pca_eigen_residual_l2': float(np.linalg.norm(residual))}


def rewire_edges(edges, width, seed):
    """Independently reproduce the fixed simple bipartite double-edge swaps."""
    output = np.array(edges, dtype=np.int64, copy=True).reshape(-1, 2)
    edge_set = set(map(tuple, output.tolist()))
    require(len(edge_set) == len(output), 'Duplicate original edges')
    rng = np.random.Generator(np.random.PCG64(seed))
    accepted = 0
    for _ in range(10 * len(output)):
        first, second = rng.integers(0, len(output), size=2)
        if first == second:
            continue
        source_a, target_a = map(int, output[first])
        source_b, target_b = map(int, output[second])
        if source_a == source_b or target_a == target_b or (source_a, target_b) in edge_set or (source_b, target_a) in edge_set:
            continue
        edge_set.remove((source_a, target_a)); edge_set.remove((source_b, target_b))
        edge_set.add((source_a, target_b)); edge_set.add((source_b, target_a))
        output[first, 1], output[second, 1] = target_b, target_a
        accepted += 1
    if len(output):
        output = output[np.lexsort((output[:, 1], output[:, 0]))]
    for axis in range(2):
        require(np.array_equal(np.bincount(edges[:, axis], minlength=width), np.bincount(output[:, axis], minlength=width)), 'Replayed degree changed')
    return output, accepted


def original_inputs(opts):
    """Bind only original metadata/header now; block values are checked unit by unit later."""
    metadata, metadata_sha = read_json(opts.input_metadata, opts.input_metadata_sha256)
    root = safe_path(opts.processed_dir)
    filenames = ('train_common_betas.npy', 'train_common_samples.tsv', 'train_common_cpgs.txt')
    require(set(metadata.get('files', {})) == set(filenames), 'Original input metadata coverage differs')
    identities = {}
    for name in filenames:
        path = safe_path(root / name)
        record = metadata['files'][name]
        info = path.stat()
        require(info.st_size == record['bytes'], 'Original source size drift: ' + name)
        if str(path) == record['path']:
            require((info.st_mtime_ns, info.st_dev, info.st_ino) == (record['mtime_ns'], record['device'], record['inode']), 'Original file identity drift: ' + name)
        if name.endswith('.npy'):
            with path.open('rb') as handle:
                header_hash = hashlib.sha256(handle.read(128)).hexdigest()
            require(header_hash == record['first_128_bytes_sha256'], 'Original NPY header changed')
        else:
            require(sha(path) == record['sha256'], 'Original metadata index changed: ' + name)
        identities[name] = {'path': str(path), 'bytes': info.st_size, 'mtime_ns': info.st_mtime_ns,
                            'device': info.st_dev, 'inode': info.st_ino}
    matrix = np.load(root / filenames[0], mmap_mode='r', allow_pickle=False)
    require(matrix.ndim == 2 and matrix.dtype == np.float32, 'Original NPY dtype/shape differs')
    cpgs = (root / filenames[2]).read_text().splitlines()
    with (root / filenames[1]).open(newline='') as handle:
        reader = csv.reader(handle, delimiter='\t')
        next(reader)
        samples = [row[0] for row in reader]
    require(len(cpgs) == matrix.shape[1] and len(samples) == matrix.shape[0], 'Original row/CpG index lengths differ')
    require(len(set(cpgs)) == len(cpgs), 'Duplicate original CpG IDs')
    return matrix, samples, cpgs, {'metadata_sha256': metadata_sha, 'recorded_files': metadata['files'],
                                 'actual_files': identities, 'matrix_shape': list(matrix.shape), 'whole_matrix_hash_performed': False}


def load_npz(path, permit_raw=False):
    """Read only pickle-disabled numeric/string artifacts and reject unexpected nonfinite values."""
    with np.load(safe_path(path), allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    require(all(value.dtype.kind in 'biufU' for value in arrays.values()), 'Unsafe NPZ dtype')
    for key, value in arrays.items():
        if value.dtype.kind in 'f':
            require(not np.isinf(value).any(), 'Infinite artifact array: ' + key)
            require((permit_raw and key == 'raw_beta_F') or np.isfinite(value).all(), 'Nonfinite derived artifact array: ' + key)
    return arrays


def compare_original_block(original, raw, rows, columns):
    """Compare just the allowed two-axis block, including original NaN masks and exact bytes."""
    raw_matrix(raw, 'saved role')
    rows, columns = np.asarray(rows), np.asarray(columns)
    require(rows.dtype == columns.dtype == np.int64 and rows.ndim == columns.ndim == 1
            and len(np.unique(rows)) == len(rows) and len(np.unique(columns)) == len(columns)
            and np.all((rows >= 0) & (rows < original.shape[0])) and np.all((columns >= 0) & (columns < original.shape[1])), 'Invalid source-block identities')
    extracted = np.ascontiguousarray(original[np.ix_(rows, columns)])
    require(raw.shape == extracted.shape and raw.dtype == extracted.dtype
            and e8.array_hash(raw) == e8.array_hash(extracted), 'Original selected beta block differs from saved cache')
    return e8.array_hash(extracted)


def write_csv(path, rows):
    """Serialize heterogeneous report rows using the complete ordered union of fields."""
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(output, report, tables):
    """Write the success marker only after every report table has been serialized."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        require(Path(name).name == name and name.endswith('.csv'), 'Unsafe report table name')
        write_csv(output / name, rows)
    with (output / 'audit.json').open('x') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')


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


def basic_completion(opts):
    """Reject incomplete/unbound executions before opening any candidate score or matrix."""
    root = safe_path(opts.run)
    completion, completion_sha = read_json(root / 'completion.json')
    config, config_sha = read_json(root / 'config.json')
    require(config.get('status') == 'complete', 'Run incomplete; no scores or matrices read')
    status, status_sha = read_json(opts.launcher_status, opts.launcher_status_sha256)
    require(status.get('state') == 'completed' and status.get('returncode') == 0 and status.get('timed_out') is False, 'Launcher incomplete or failed')
    source_manifest, source_manifest_sha = read_json(opts.source_manifest, opts.source_manifest_sha256)
    require(sha(HERE / 'PLAN.md') == PLAN_SHA and config.get('plan_sha256') == PLAN_SHA, 'Frozen E16 plan differs')
    sources = config.get('source_sha256', {})
    require(set(sources) == {'masked_probe_context_ac.py', 'masked_probe_ac.py', 'config.py'}
            and sources.get('masked_probe_context_ac.py') == opts.expected_script_sha256
            and sources.get('config.py') == CONFIG_SHA, 'Frozen runner/helper source map differs')
    for name, value in sources.items():
        digest(value, name)
        require(source_manifest.get('files', {}).get('src/' + name) == value and sha(safe_path(opts.source_root) / name) == value, 'Source drift: ' + name)
    require(sha(opts.launcher_source) == source_manifest['launcher_sha256'], 'Launcher source differs')
    command = [part for part in status.get('command', []) if part != '-u']
    require(command == [part for part in shlex.split(config['command']) if part != '-u']
            and len(command) > 1 and Path(command[1]).name == 'masked_probe_context_ac.py', 'Launcher command differs')
    require(e8.utc(status['started_at']) <= e8.utc(config['created_at']) <= e8.utc(config['completed_at'])
            <= e8.utc(status['finished_at']) <= e8.utc(status['deadline']), 'Completion chronology differs')
    require(0 <= float(status['elapsed_seconds']) <= 5400 and e8.utc(status['deadline']) <= e8.utc('2026-11-09T08:58:46+00:00'), 'Execution exceeds fixed bounds')
    expected_axes = [(0, 0)] if opts.scope == 'smoke' else [(s, f) for s in range(3) for f in range(5)]
    require(config.get('scope') == opts.scope, 'Execution scope differs')
    require(config.get('dependencies_sha256') == e8.mapping_hash({name: value for name, value in sources.items() if name != 'masked_probe_context_ac.py'}), 'Dependency identity differs')
    for flag, expected in (('--expected-script-sha256', opts.expected_script_sha256), ('--expected-dependencies-sha256', config['dependencies_sha256'])):
        require(flag in command and command[command.index(flag) + 1] == expected, 'Required launch source pin differs')
    require(config.get('methods') == list(METHODS), 'Methods differ')
    for key, value in (('units', len(expected_axes)), ('panels', 3 * len(expected_axes)),
                       ('target_panel_tasks', TARGET_TOTAL[opts.scope]), ('selection_path_rows', 35 * len(expected_axes)),
                       ('selections', 7 * len(expected_axes)), ('scoring_prediction_values', SCORING_VALUES[opts.scope]),
                       ('units.csv', 7 * len(expected_axes)), ('panel_metrics.csv', 21 * len(expected_axes)),
                       ('summary.csv', 7), ('paired.csv', 6), ('target_metrics.csv.gz', 7 * TARGET_TOTAL[opts.scope])):
        require(config.get('counts', {}).get(key) == value, 'Incomplete fixed count before matrix access: ' + key)
    manifest, manifest_sha = read_json(root / 'manifest.json')
    require(completion.get('manifest_sha256') == manifest_sha and completion.get('config_sha256') == config_sha, 'Completion does not bind final artifacts')
    return config, completion, manifest, expected_axes, {'config_sha256': config_sha, 'completion_sha256': completion_sha,
            'manifest_sha256': manifest_sha, 'source_manifest_sha256': source_manifest_sha,
            'launcher_status_sha256': status_sha, 'source_sha256': sources, 'plan_sha256': PLAN_SHA,
            'completed_before_prediction_read': True, 'launcher_sha256': source_manifest['launcher_sha256']}


def weighted_tables(truth, predictions, cohorts, targets, sd, small, identity):
    """Independently expand fixed clipped/raw errors and eligibility into every output level."""
    panel, target_rows, cells = recovery_metrics(truth, predictions, cohorts, targets)
    observed = np.isfinite(truth)
    clipped = np.clip(predictions, 0, 1)
    error2 = (clipped - truth.astype(np.float64)) ** 2
    raw_error2 = (predictions - truth.astype(np.float64)) ** 2
    outside = (predictions < 0) | (predictions > 1)
    coverage, metrics, targets_out = [], [], []
    target_position_index = {int(position): index for index, position in enumerate(targets)}
    for cell in cells:
        index = target_position_index[cell['target_position']]
        group = cohorts == cell['cohort']
        defined = bool(not small[index] and sd[index] > 0)
        common = {**identity, 'target_index': index, 'cohort': cell['cohort'], 'participant_count': int(group.sum()),
                  'observed_truth_count': cell['n_observed'], 'eligible': cell['scorable']}
        coverage.append(common)
        metrics.append({**common, 'clipped_beta_mse': cell['mse'], 'unclipped_beta_mse': cell['unclipped_mse'],
                        'standardized_defined': defined, 'standardized_mse': cell['mse'] / sd[index] ** 2 if defined and cell['scorable'] else None,
                        'out_of_range_all_predictions': int(outside[group, index].sum()),
                        'out_of_range_observed_truth': int(outside[group & observed[:, index], index].sum())})
    standard = []
    for index, row in enumerate(target_rows):
        defined = bool(not small[index] and sd[index] > 0)
        value = row['mse'] / sd[index] ** 2 if defined and row['scorable'] else None
        if value is not None:
            standard.append(value)
        targets_out.append({**identity, 'target_index': index, 'eligible': row['scorable'], 'eligible_cohorts': row['n_cohorts'],
                            'total_cohorts': len(np.unique(cohorts)), 'observed_truth_count': row['n_observed'],
                            'clipped_beta_mse': row['mse'], 'unclipped_beta_mse': row['unclipped_mse'],
                            'sample_weighted_mse': float(np.mean(error2[observed[:, index], index])) if row['n_observed'] else None,
                            'standardized_defined': defined, 'standardized_mse': value,
                            'out_of_range_all_predictions': int(outside[:, index].sum())})
    summary = {**identity, 'primary_mse': panel['mse'], 'unclipped_primary_mse': panel['unclipped_mse'],
               'sample_weighted_mse': float(np.mean(error2[observed])), 'unclipped_sample_weighted_mse': float(np.mean(raw_error2[observed])),
               'standardized_mse': float(np.mean(standard)) if standard else None, 'standardized_eligible_targets': len(standard),
               'participants': len(truth), 'targets': len(targets), 'eligible_targets': panel['n_scorable_targets'],
               'unscorable_targets': len(targets) - panel['n_scorable_targets'], 'eligible_participants': int(np.sum(observed.any(axis=1))),
               'observed_truth_count': panel['n_observed'], 'out_of_range_all_predictions': int(outside.sum())}
    return summary, coverage, metrics, targets_out


def attach_target_ids(rows, mask):
    """Bind every target-level row to its position, original global column and CpG ID."""
    for row in rows:
        index = row['target_index']
        row.update(target_position=mask['target_positions'][index], target_global_column=mask['target_global_columns'][index], target_cpg=mask['target_cpgs'][index])


def compare_table(actual, expected, keys, label):
    """Require complete unique coverage and compare every independently expected field."""
    def row_key(row):
        """Normalize only identity tokens for CSV/JSON interoperability."""
        return tuple(str(row[key]) for key in keys)
    observed = {row_key(row): row for row in actual}
    wanted = {row_key(row): row for row in expected}
    require(len(observed) == len(actual) and len(wanted) == len(expected) and set(observed) == set(wanted), 'Table coverage differs: ' + label)
    for key, row in wanted.items():
        for field, value in row.items():
            require(field in observed[key], 'Missing field ' + label + ':' + field)
            saved = observed[key][field]
            if value is None:
                require(saved is None or saved == '', 'Undefined field invented: ' + label + ':' + field)
            elif isinstance(value, (bool, np.bool_)):
                require(str(saved).lower() == str(bool(value)).lower(), 'Boolean differs: ' + label + ':' + field)
            elif isinstance(value, (int, np.integer)):
                require(integer(saved, label + ':' + field) == int(value), 'Count differs: ' + label + ':' + field)
            elif isinstance(value, (float, np.floating)):
                close(saved, value, label + ':' + field, 1e-10)
            else:
                require(saved == value or str(saved) == str(value), 'Field differs: ' + label + ':' + field)


def member_checks(member, parent, samples, cpgs, width=2000):
    """Enforce exact inherited role/F/S identities and original metadata alignment."""
    fields = ['seed', 'fold', 'screen_cpgs', 'screen_global_columns', 'support_positions']
    fields += [role + suffix for role in ('fit', 'validation', 'scoring') for suffix in ('_rows', '_sample_ids', '_cohorts')]
    for key in fields:
        require(member.get(key) == parent[key], 'Inherited membership differs: ' + key)
    require(member.get('parent_artifact_path') == parent['artifact_path'] and member.get('parent_artifact_sha256') == parent['artifact_sha256'], 'Parent membership artifact differs')
    columns = np.asarray(member['screen_global_columns'], dtype=np.int64)
    require(len(columns) == width and len(np.unique(columns)) == width and np.all((columns >= 0) & (columns < len(cpgs)))
            and [cpgs[index] for index in columns] == member['screen_cpgs'], 'Original ordered F identity differs')
    support = np.asarray(member['support_positions'], dtype=np.int64)
    require(len(support) and len(np.unique(support)) == len(support) and np.all((support >= 0) & (support < width)), 'Invalid inherited support')
    roles = []
    cohort_sets = []
    sample_ids = samples
    for role in ('fit', 'validation', 'scoring'):
        rows = np.asarray(member[role + '_rows'], dtype=np.int64)
        require(len(rows) and len(np.unique(rows)) == len(rows) and np.all((rows >= 0) & (rows < len(samples)))
                and [sample_ids[index] for index in rows] == member[role + '_sample_ids']
                and len(member[role + '_cohorts']) == len(rows), 'Role index/ID/cohort shape differs')
        roles.append(set(rows.tolist())); cohort_sets.append(set(member[role + '_cohorts']))
    require(all(not roles[i] & roles[j] and not cohort_sets[i] & cohort_sets[j] for i in range(3) for j in range(i)), 'Held-role rows/cohorts overlap')
    return columns, support


def raw_cache_checks(arrays, original, member, role):
    """Verify original raw bytes, original finite mask and all role identities."""
    rows = np.asarray(member[role + '_rows'], dtype=np.int64)
    columns = np.asarray(member['screen_global_columns'], dtype=np.int64)
    for name, expected in (('rows', rows), ('screen_global_columns', columns), ('sample_ids', np.asarray(member[role + '_sample_ids'])),
                           ('cohorts', np.asarray(member[role + '_cohorts']))):
        require(np.array_equal(arrays[name], expected), 'Raw role identity differs: ' + role + ':' + name)
    raw = arrays['raw_beta_F']
    require(np.array_equal(arrays['observed_shape'], np.asarray(raw.shape, dtype=np.int64)), 'Packed original mask shape differs')
    packed = np.packbits(np.isfinite(raw).reshape(-1), bitorder='little')
    require(np.array_equal(arrays['observed_packed'], packed), 'Original observation mask differs')
    identity = compare_original_block(original, raw, rows, columns)
    return raw, identity


def panel_checks(raw, moments, reference, panel, mask):
    """Reconstruct graph discovery and certify every saved regression without optimizing."""
    available = np.asarray(mask['available_positions'], dtype=np.int64)
    targets = np.asarray(mask['target_positions'], dtype=np.int64)
    width, nt, na = raw.shape[1], len(targets), len(available)
    columns = reference['ref__global_columns']
    for name, expected in (('available_positions', available), ('target_positions', targets),
                           ('seed_fold_id', np.asarray([mask['seed'], mask['fold'], mask['panel']], np.int64)),
                           ('target_observed', moments['observed'][:, targets].astype(np.uint8)),
                           ('target_observed_count', moments['count'][targets]), ('target_fallback', moments['low'][targets].astype(np.uint8))):
        require(np.array_equal(panel['panel__' + name], expected), 'Panel identity/original-target mask differs: ' + name)
    cert_names = ('data_loss', 'penalty', 'objective', 'kkt_inf', 'intercept_gradient_abs', 'dual_gap', 'n_iter', 'nonzero_count')
    require(panel['panel__certificate_columns'].tolist() == list(cert_names), 'Certificate column schema differs')
    problems, graph_edges, row_groups = [], [], {}
    for j, target in enumerate(targets):
        rows, X, y, xm, ym = target_problem(raw, moments, available, int(target))
        problems.append((rows, y, xm, ym))
        mask_bytes = moments['observed'][:, target].tobytes()
        if mask_bytes not in row_groups:
            row_groups[mask_bytes] = len(row_groups)
        require(int(panel['panel__target_group'][j]) == row_groups[mask_bytes], 'Target observed-row grouping differs')
        array_close(panel['panel__source_center'][j], xm, 'Target-specific source centers differ', 1e-12)
        close(panel['panel__target_center'][j], ym, 'Target center differs', 1e-12)
        xs, ys = np.sum(X * X, axis=0), float(np.sum(y * y))
        array_close(panel['panel__source_squared_norm'][j], xs, 'Source row-specific norms differ', 1e-11)
        close(panel['panel__target_squared_norm'][j], ys, 'Target norm differs', 1e-11)
        defined = (xs > 0) & (ys > 0)
        corr = np.zeros(na)
        corr[defined] = (X[:, defined].T @ y) / np.sqrt(xs[defined] * ys)
        array_close(panel['panel__correlation'][j], corr, 'Observed-target correlations differ', 1e-11)
        require(np.array_equal(panel['panel__correlation_defined'][j], defined.astype(np.uint8)), 'Correlation defined mask differs')
        # Use the verified stored floating arithmetic for its exact-zero/tie ordering.
        saved_corr = panel['panel__correlation'][j]
        eligible = defined & (saved_corr != 0) & ~moments['low'][available]
        if moments['low'][target]:
            eligible[:] = False
        require(np.array_equal(panel['panel__correlation_eligible'][j], eligible.astype(np.uint8)), 'Correlation eligibility differs')
        eligible_indices = np.flatnonzero(eligible)
        chosen = eligible_indices[np.lexsort((columns[available[eligible_indices]], -np.abs(saved_corr[eligible_indices])))][:16]
        graph_edges.extend((int(available[k]), int(target)) for k in chosen)
    real = np.asarray(sorted(graph_edges), dtype=np.int64).reshape(-1, 2)
    graph_stats = []
    expected_graphs = {'real': real}
    for repeat in range(2):
        seed = 301000 + 1000 * repeat + 1000 * int(mask['seed']) + 100 * int(mask['fold']) + int(mask['panel'])
        graph, accepted = rewire_edges(real, width, seed)
        method = f'rew{repeat}'
        expected_graphs[method] = graph
        overlap = len(set(map(tuple, real.tolist())) & set(map(tuple, graph.tolist())))
        expected_counts = np.asarray([seed, 10 * len(real), accepted, overlap, len(real), int(np.array_equal(graph, real))], np.int64)
        require(np.array_equal(panel[f'panel__{method}__rewire_counts'], expected_counts), 'Fixed rewiring replay/counts differ')
    for method, graph in expected_graphs.items():
        prefix = 'panel__' + method + '__'
        require(np.array_equal(panel[prefix + 'edges'], graph), 'Graph identity differs: ' + method)
        require(len(set(map(tuple, graph.tolist()))) == len(graph) and np.isin(graph[:, 0], available).all() and np.isin(graph[:, 1], targets).all(), 'Invalid graph endpoints/duplicates')
        for axis, name in ((0, 'source_degree'), (1, 'target_degree')):
            expected_degree = np.bincount(graph[:, axis], minlength=width)
            require(np.array_equal(panel[prefix + name], expected_degree), 'Graph degree differs')
        expected_positions = np.full((nt, 16), -1, dtype=np.int64)
        for j, target in enumerate(targets):
            sources = graph[graph[:, 1] == target, 0]
            require(len(sources) <= 16, 'Local degree exceeds16')
            expected_positions[j, :len(sources)] = sources
        require(np.array_equal(panel[prefix + 'source_positions'], expected_positions), 'Local source order/padding differs')
        graph_stats.append({**{k: mask[k] for k in ('seed', 'fold', 'panel')}, 'method': method, 'edge_count': len(graph),
                            'isolated_targets': int(np.sum(panel[prefix + 'target_degree'][targets] == 0)),
                            'overlap_real': len(set(map(tuple, real.tolist())) & set(map(tuple, graph.tolist())))})
    fitting_z = standardize(raw, moments['mean'], moments['scale'])
    checked = 0
    maxima = {key: 0. for key in ('ridge_kkt', 'enet_kkt', 'intercept', 'dual_gap_difference')}
    for method in METHODS:
        prefix = 'panel__' + method + '__'
        expected_values = [-1.] + list(RIDGE if method in METHODS[:4] else EN if method == 'enet' else PCA if method == 'pca' else [])
        require(np.array_equal(panel[prefix + 'candidate_values'], expected_values), 'Candidate values/order differ')
        if method in ('mean', 'pca'):
            continue
        local = method in METHODS[:3]
        nc, p = len(CANDIDATES[method]), 16 if local else na
        for name, shape in (('coefficient', (nc, nt, p)), ('intercept', (nc, nt)), ('certificate', (nc, nt, 8)),
                            ('certificate_defined', (nc, nt)), ('dual_gap_defined', (nc, nt)), ('route', (nc, nt))):
            require(panel[prefix + name].shape == shape, 'Regression array shape differs: ' + method + ':' + name)
        if not local:
            require(np.array_equal(panel[prefix + 'source_positions'], available), 'Dense/EN source set differs')
        for j, target in enumerate(targets):
            rows, y, xm, ym = problems[j]
            Xraw = np.ascontiguousarray(fitting_z[np.ix_(rows, available)])
            X = Xraw - xm
            X[:, np.all(Xraw == Xraw[0], axis=0)] = 0.
            if local:
                sources = panel[prefix + 'source_positions'][j]
                degree = int(np.sum(sources >= 0))
                use = np.searchsorted(available, sources[:degree])
            else:
                degree, use = na, np.arange(na)
            Xused, xused_mean = np.ascontiguousarray(X[:, use]), xm[use]
            alpha_max = 0. if moments['low'][target] else float(np.max(np.abs(X.T @ y), initial=0.) / (len(X) * .5))
            if method == 'enet':
                close(panel[prefix + 'alpha_max'][j], alpha_max, 'EN alpha_max differs', 1e-11)
                array_close(panel[prefix + 'alpha'][:, j], np.r_[0., np.asarray(EN) * alpha_max], 'EN alpha fractions differ', 1e-11)
            for ci in CANDIDATES[method]:
                fallback = 'mean' if ci == 0 else 'target_mean' if moments['low'][target] else 'isolated' if degree == 0 else 'alpha_max_zero' if method == 'enet' and alpha_max == 0 else 'solver'
                require(panel[prefix + 'route'][ci, j] == fallback, 'Analytic/solver route differs')
                beta = panel[prefix + 'coefficient'][ci, j, :degree]
                require(np.all(panel[prefix + 'coefficient'][ci, j, degree:] == 0), 'Nonzero padded coefficients')
                require(int(panel[prefix + 'certificate_defined'][ci, j]) == int(fallback == 'solver')
                        and int(panel[prefix + 'dual_gap_defined'][ci, j]) == int(fallback == 'solver' and method == 'enet'), 'Certificate defined flags differ')
                cert = panel[prefix + 'certificate'][ci, j]
                if fallback != 'solver':
                    require(np.all(beta == 0) and panel[prefix + 'intercept'][ci, j] == 0 and np.all(cert == 0), 'Mean-route state is not exactly zero')
                    continue
                close(panel[prefix + 'intercept'][ci, j], ym - xused_mean @ beta, 'Unpenalized intercept differs', 1e-11)
                penalty = float(panel[prefix + 'alpha'][ci, j]) if method == 'enet' else RIDGE[ci - 1]
                stats = optimality(Xused, y, beta, penalty, elastic=method == 'enet')
                for index, key in enumerate(('fit_data_loss', 'fit_penalty', 'fit_objective', 'kkt_max_abs', 'intercept_gradient_abs')):
                    close(cert[index], stats[key], 'Direct residual certificate differs: ' + key, 1e-10)
                require(int(cert[7]) == stats['nonzero_count'], 'Saved coefficient support differs')
                tolerance = 1e-6 if method == 'enet' else 1e-8
                require(stats['kkt_max_abs'] <= tolerance and cert[3] <= tolerance and stats['intercept_gradient_abs'] <= 1e-10 and cert[4] <= 1e-10, 'Independent regression optimality fails')
                maxima['enet_kkt' if method == 'enet' else 'ridge_kkt'] = max(maxima['enet_kkt' if method == 'enet' else 'ridge_kkt'], stats['kkt_max_abs'])
                maxima['intercept'] = max(maxima['intercept'], stats['intercept_gradient_abs'])
                if method == 'enet':
                    require(-1e-12 <= cert[5] <= stats['dual_gap_upper'] and -1e-12 <= stats['dual_gap'] <= stats['dual_gap_upper'], 'Independent ElasticNet dual-gap guard fails')
                    close(cert[5], stats['dual_gap'], 'Recomputed ElasticNet dual gap differs', 1e-11)
                    require(1 <= integer(cert[6], 'EN iterations') <= 50000, 'Invalid EN iteration certificate')
                    maxima['dual_gap_difference'] = max(maxima['dual_gap_difference'], abs(cert[5] - stats['dual_gap']))
                else:
                    require(cert[5] == cert[6] == 0, 'Ridge EN-only fields not zero')
                checked += 1
    return graph_stats, {**{k: mask[k] for k in ('seed', 'fold', 'panel')}, 'checked_solver_coefficients': checked,
                          'observed_row_groups': len(row_groups), **maxima}


def model_prediction(raw_A, rows, moments, reference, panel, method, candidate, basis_cache=None):
    """Independently replay only permissible A inputs from numeric fitted state."""
    available, targets = panel['panel__available_positions'], panel['panel__target_positions']
    raw_A, observed = raw_matrix(raw_A, 'query A')
    require(raw_A.shape[1] == len(available) and candidate in CANDIDATES[method], 'Invalid prediction request')
    require(not np.intersect1d(rows, reference['ref__fit_rows']).size, 'Query overlaps fitting rows')
    standardized = standardize(raw_A, moments['mean'][available], moments['scale'][available])
    prediction = np.broadcast_to(moments['mean'][targets], (len(raw_A), len(targets))).copy()
    arrays = {'query__rows': rows, 'query__available_observed_count': observed.sum(axis=1, dtype=np.int64),
              'query__candidate_index': np.asarray([candidate], np.int64)}
    if method in METHODS[:3]:
        counts = np.zeros(prediction.shape, dtype=np.int64)
        for j, positions in enumerate(panel[f'panel__{method}__source_positions']):
            positions = positions[positions >= 0]
            local = np.searchsorted(available, positions)
            require(np.array_equal(available[local], positions), 'Forbidden source in inference')
            counts[:, j] = observed[:, local].sum(axis=1)
        arrays['query__graph_observed_source_count'] = counts
    if candidate > 0 and method in METHODS[:5]:
        prefix = f'panel__{method}__'
        for j, target in enumerate(targets):
            if panel[prefix + 'route'][candidate, j] != 'solver':
                continue
            if method in METHODS[:3]:
                sources = panel[prefix + 'source_positions'][j]
                sources = sources[sources >= 0]
                used = np.searchsorted(available, sources)
                beta = panel[prefix + 'coefficient'][candidate, j, :len(sources)]
            else:
                used = np.arange(len(available))
                beta = panel[prefix + 'coefficient'][candidate, j]
            for i in range(len(raw_A)):
                value = np.sum(np.ascontiguousarray(standardized[i, used] * beta), dtype=np.float64) + panel[prefix + 'intercept'][candidate, j]
                prediction[i, j] = moments['mean'][target] + moments['sd'][target] * value
    if method == 'pca':
        keys = {'singular_values': np.zeros((len(raw_A), 16)), 'singular_count': np.zeros(len(raw_A), np.int64),
                'cutoff': np.zeros(len(raw_A)), 'retained_rank': np.zeros(len(raw_A), np.int64),
                'latent': np.zeros((len(raw_A), 16)), 'solve_defined': np.zeros(len(raw_A), np.uint8),
                'empty_observed': (~observed.any(axis=1)).astype(np.uint8)}
        if candidate > 0:
            prediction, detail = pca_predict(raw_A, available, targets, moments, reference['ref__pca_center'], reference['ref__pca_loadings'], PCA[candidate - 1], basis_cache)
            for i, record in enumerate(detail):
                if not record['n_observed']:
                    continue
                length = len(record['singular'])
                keys['singular_values'][i, :length] = record['singular']
                keys['singular_count'][i] = length
                keys['cutoff'][i], keys['retained_rank'][i], keys['latent'][i], keys['solve_defined'][i] = record['cutoff'], record['rank'], record['latent'], 1
        arrays.update({'query__pca_' + key: value for key, value in keys.items()})
    require(np.isfinite(prediction).all(), 'Nonfinite replayed prediction')
    arrays['query__prediction_unclipped'] = prediction
    return prediction, arrays


def query_evidence(saved, expected, prefix=''):
    """Compare all saved source-observation and conditional-PCA replay diagnostics."""
    for key, value in expected.items():
        require(prefix + key in saved, 'Missing query evidence: ' + prefix + key)
        actual = saved[prefix + key]
        if value.dtype.kind in 'iub':
            require(np.array_equal(actual, value), 'Query counts/masks/rows differ: ' + key)
        else:
            array_close(actual, value, 'Query numerical replay differs: ' + key, 1e-9)


def verify_artifact(root, descriptor, permit_raw=False):
    """Bind an allowlisted relative NPZ and every contained array identity."""
    relative = Path(descriptor['path'])
    require(not relative.is_absolute() and '..' not in relative.parts and relative.suffix == '.npz', 'Unsafe artifact path')
    path = safe_path(root / relative)
    require(root in path.parents and path.stat().st_size == descriptor['bytes'] and sha(path) == descriptor['sha256'], 'Artifact bytes/hash differ')
    arrays = load_npz(path, permit_raw)
    require(set(arrays) == set(descriptor['arrays']), 'Artifact array inventory differs')
    for key, value in arrays.items():
        expected = descriptor['arrays'][key]
        require(expected == {'shape': list(value.shape), 'dtype': value.dtype.str, 'sha256': e8.array_hash(value)}, 'Contained array hash/shape differs: ' + key)
    return arrays


def audit_unit(root, member, masks, discovery, input_records, original):
    """Audit one unit at a time, retaining no full study matrix or fitted optimizer."""
    seed, fold = int(member['seed']), int(member['fold'])
    unit_prefix = f'artifacts/s{seed}_f{fold}/'
    require(discovery['reference']['path'] == unit_prefix + 'reference.npz', 'Reference artifact path differs')
    for record in discovery['panels']:
        require(record['path'] == unit_prefix + f"panel_{record['panel']}.npz", 'Panel artifact path differs')
    for record in discovery['validation_predictions']:
        require(record['path'] == unit_prefix + f"validation_{record['method']}.npz", 'Validation artifact path differs')
    for record in discovery['scoring_predictions']:
        require(record['path'] == unit_prefix + f"scoring_{record['panel']}_{record['method']}.npz", 'Scoring artifact path differs')
    roles, source_blocks = {}, []
    for role in ('fit', 'validation', 'scoring'):
        require(input_records[(seed, fold, role)]['path'] == unit_prefix + f'raw_{role}.npz', 'Raw role artifact path differs')
        cache = verify_artifact(root, input_records[(seed, fold, role)], permit_raw=True)
        raw, block_sha = raw_cache_checks(cache, original, member, role)
        roles[role] = cache
        source_blocks.append({'seed': seed, 'fold': fold, 'role': role, 'raw_beta_sha256': block_sha,
                              'rows': raw.shape[0], 'columns': raw.shape[1], 'original_block_equal': True})
    fitting = roles['fit']['raw_beta_F']
    reference = verify_artifact(root, discovery['reference'])
    moments, ref_diagnostics = reference_checks(fitting, reference, np.asarray(member['screen_global_columns'], np.int64), roles['fit']['rows'])
    ref_diagnostics.update(seed=seed, fold=fold)
    panel_states, graph_rows, coefficient_rows = {}, [], []
    require(len(discovery['panels']) == 3 and {r['panel'] for r in discovery['panels']} == {0, 1, 2}, 'Panel state coverage differs')
    for record in discovery['panels']:
        b = record['panel']
        state = verify_artifact(root, record)
        graphs, certificates = panel_checks(fitting, moments, reference, state, masks[b])
        panel_states[b] = state
        graph_rows.extend(graphs); coefficient_rows.append(certificates)
    validation_by_method = {r['method']: r for r in discovery['validation_predictions']}
    require(len(validation_by_method) == len(discovery['validation_predictions']) == 7 and set(validation_by_method) == set(METHODS), 'Validation artifact coverage differs')
    validation = roles['validation']
    p = masks[0]
    target = np.asarray(p['target_positions'], np.int64)
    query = np.ascontiguousarray(validation['raw_beta_F'][:, p['available_positions']])
    truth = np.ascontiguousarray(validation['raw_beta_F'][:, target])
    mean_archive = verify_artifact(root, validation_by_method['mean'])
    require(np.array_equal(mean_archive['candidate_indices'], [0]), 'Shared mean path differs')
    mean_prediction, mean_query = model_prediction(query, validation['rows'], moments, reference, panel_states[0], 'mean', 0)
    require(np.array_equal(mean_archive['prediction_unclipped'], mean_prediction[None]), 'Mean predictions not exact fitting means')
    query_evidence(mean_archive, mean_query, 'c0__')
    paths, selections, selected_validation = [], [], {}
    basis_cache = {}
    for method in METHODS:
        archive = mean_archive if method == 'mean' else verify_artifact(root, validation_by_method[method])
        indices = CANDIDATES[method] if method == 'mean' else CANDIDATES[method][1:]
        require(np.array_equal(archive['candidate_indices'], indices)
                and archive['prediction_unclipped'].shape == (len(indices), len(query), len(target)), 'Validation path dimensions/order differ')
        losses, cached_predictions = [], []
        for candidate in CANDIDATES[method]:
            if candidate == 0:
                prediction = mean_prediction
            else:
                prediction, extra = model_prediction(query, validation['rows'], moments, reference, panel_states[0], method, candidate, basis_cache)
                saved_prediction = archive['prediction_unclipped'][candidate - 1]
                array_close(saved_prediction, prediction, 'Validation prediction replay differs', 1e-9)
                query_evidence(archive, extra, f'c{candidate}__')
                prediction = saved_prediction
            identity = {'seed': seed, 'fold': fold, 'panel': 0, 'role': 'validation', 'method': method, 'candidate_index': candidate}
            score = weighted_tables(truth, prediction, validation['cohorts'], target, moments['sd'][target], moments['low'][target], identity)[0]
            paths.append(score); losses.append(score['primary_mse']); cached_predictions.append(prediction)
        best, ties = choose_candidate(losses)
        selections.append({'seed': seed, 'fold': fold, 'method': method, 'candidate_index': best,
                           'validation_primary_mse': losses[best], 'exact_tie_count': ties,
                           'candidate_count': len(CANDIDATES[method]), 'tie_order': 'means_then_listed_numeric_order'})
        selected_validation[method] = cached_predictions[best]
    choice = {row['method']: row['candidate_index'] for row in selections}
    saved_scoring = {(r['panel'], r['method']): r for r in discovery['scoring_predictions']}
    require(len(saved_scoring) == len(discovery['scoring_predictions']) == 14
            and set(saved_scoring) == {(b, method) for b in (1, 2) for method in METHODS}, 'Scoring artifact coverage differs')
    coverage, cells, target_metrics, panels = [], [], [], []
    score_count = 0
    for b in range(3):
        role = 'validation' if b == 0 else 'scoring'
        cache, p = roles[role], masks[b]
        target = np.asarray(p['target_positions'], np.int64)
        query = np.ascontiguousarray(cache['raw_beta_F'][:, p['available_positions']])
        truth = np.ascontiguousarray(cache['raw_beta_F'][:, target])
        basis_cache = {}
        for method in METHODS:
            candidate = choice[method]
            if b == 0:
                prediction = selected_validation[method]
            else:
                archive = verify_artifact(root, saved_scoring[b, method])
                require(np.array_equal(archive['candidate_index'], [candidate]), 'Scoring choice differs from frozen validation choice')
                prediction, extra = model_prediction(query, cache['rows'], moments, reference, panel_states[b], method, candidate, basis_cache)
                if candidate == 0:
                    require(np.array_equal(archive['prediction_unclipped'], prediction), 'Selected mean fallback differs exactly')
                else:
                    array_close(archive['prediction_unclipped'], prediction, 'Selected scoring replay differs', 1e-9)
                require(np.array_equal(archive['prediction_clipped'], np.clip(archive['prediction_unclipped'], 0, 1)), 'Saved clipping differs')
                query_evidence(archive, extra)
                prediction = archive['prediction_unclipped']
                score_count += prediction.size
            identity = {'seed': seed, 'fold': fold, 'panel': b, 'role': role, 'method': method, 'candidate_index': candidate}
            summary, cov, cell, target_rows = weighted_tables(truth, prediction, cache['cohorts'], target, moments['sd'][target], moments['low'][target], identity)
            for rows in (cov, cell, target_rows):
                attach_target_ids(rows, p)
            if method == 'mean':
                coverage.extend({key: value for key, value in row.items() if key not in ('method', 'candidate_index')} for row in cov)
            cells.extend(cell); target_metrics.extend(target_rows); panels.append(summary)
    return {'selection_path': paths, 'selections': selections, 'coverage': coverage, 'cells': cells,
            'target_metrics': target_metrics, 'panels': panels, 'source_blocks': source_blocks,
            'reference_diagnostics': [ref_diagnostics], 'graph_diagnostics': graph_rows,
            'coefficient_diagnostics': coefficient_rows, 'scoring_prediction_values': score_count}


def aggregate_tables(panel_rows, selections, axes, scope):
    """Rebuild two equal panel weights, seed/unit summaries and all fixed comparisons."""
    choices = {(r['seed'], r['fold'], r['method']): r['candidate_index'] for r in selections}
    by_key = {(r['seed'], r['fold'], r['panel'], r['method']): r for r in panel_rows}
    require(len(by_key) == len(panel_rows) == len(axes) * 21, 'Panel metric coverage differs')
    units = []
    for seed, fold in axes:
        for method in METHODS:
            pair = [by_key[seed, fold, b, method] for b in (1, 2)]
            row = {'seed': seed, 'fold': fold, 'method': method, 'candidate_index': choices[seed, fold, method]}
            for field in ('primary_mse', 'unclipped_primary_mse', 'sample_weighted_mse', 'unclipped_sample_weighted_mse'):
                row[field] = (pair[0][field] + pair[1][field]) / 2.
            for field in ('observed_truth_count', 'out_of_range_all_predictions'):
                row[field] = sum(item[field] for item in pair)
            units.append(row)
    summary = []
    seed_means = {}
    for method in METHODS:
        rows = [row for row in units if row['method'] == method]
        seed_values = {s: float(np.mean([row['primary_mse'] for row in rows if row['seed'] == s])) for s in sorted({s for s, _ in axes})}
        seed_means[method] = seed_values
        summary.append({'method': method, 'unit_count': len(rows), 'primary_mse': float(np.mean([row['primary_mse'] for row in rows])),
                        'seed_mean_sd': float(np.std(list(seed_values.values()), ddof=1)) if len(seed_values) > 1 else None,
                        'descriptive_unit_sd': float(np.std([row['primary_mse'] for row in rows], ddof=1)) if len(rows) > 1 else None,
                        'sample_weighted_mse': float(np.mean([row['sample_weighted_mse'] for row in rows])),
                        'unclipped_primary_mse': float(np.mean([row['unclipped_primary_mse'] for row in rows])),
                        **{f'seed{s}_primary_mse': seed_values.get(s) for s in range(3)}})
    unit_scores = {key: {method: next(row['primary_mse'] for row in units if (row['seed'], row['fold']) == key and row['method'] == method) for method in METHODS} for key in axes}
    screen = fixed_screen(unit_scores) if scope == 'full' else {'advance': None, 'comparisons': [], 'scope': 'Smoke correctness only; performance screen not evaluated.'}
    means = {row['method']: row['primary_mse'] for row in summary}
    paired = []
    for control in METHODS[1:]:
        relative = (means[control] - means['real']) / means[control] if means[control] > 0 else None
        wins = sum(value['real'] < value[control] for value in unit_scores.values())
        comparison = next((row for row in screen['comparisons'] if row['comparator'] == control), None)
        paired.append({'primary': 'real', 'control': control, 'primary_minus_control_mse': means['real'] - means[control],
                       'relative_reduction': relative, 'relative_reduction_defined': relative is not None, 'strict_unit_wins': wins,
                       'unit_count': len(axes), 'fixed_screen_evaluated': scope == 'full', 'contrast_passed': comparison['passed'] if comparison else None,
                       **{f'seed{s}_strict_win': seed_means['real'][s] < seed_means[control][s] if s in seed_means['real'] else None for s in range(3)},
                       **{f'seed{s}_primary_minus_control': seed_means['real'][s] - seed_means[control][s] if s in seed_means['real'] else None for s in range(3)}})
    return units, summary, paired, screen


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
            and completion.get('source_sha256') == config['source_sha256'] and completion.get('plan_sha256') == PLAN_SHA, 'Completion marker identity differs')
    hashes = {}
    for name, record in files.items():
        path = safe_path(root / name)
        require(root in path.parents and path.stat().st_size == record['bytes'] and sha(path) == record['sha256'], 'Completed artifact changed: ' + name)
        hashes[name] = record['sha256']
    require(config.get('preflight_only') is False and config.get('beta_values_extracted') is True
            and config.get('original_selected_inputs_rechecked') is True and config.get('parent_rechecked') is True
            and config.get('source_rechecked') is True and config.get('completed_units') == len(axes), 'Missing complete input/source scope certificates')
    return hashes


def barrier_checks(root, config, completion, axes):
    """Bind the global frozen choice artifact and its structural event chronology."""
    barrier, barrier_sha = read_json(root / 'selection_barrier.json')
    require(barrier_sha == config.get('selection_barrier_sha256') == completion.get('selection_barrier_sha256')
            and barrier == config.get('selection_barrier'), 'Selection barrier drift')
    require(barrier.get('scope') == config['scope'] and barrier.get('unit_count') == len(axes)
            and barrier.get('selection_count') == len(axes) * 7
            and barrier.get('selections_sha256') == sha(root / 'selections.csv')
            and barrier.get('selection_path_sha256') == sha(root / 'selection_path.csv'), 'Selection barrier coverage/choice hashes differ')
    events = jsonl_rows(root / 'events.jsonl')
    times = [e8.utc(row['utc']) for row in events]
    require(times == sorted(times), 'Event timestamps not ordered')
    barriers = [i for i, row in enumerate(events) if row['stage'] == 'global_selection_barrier']
    require(len(barriers) == 1, 'Missing/duplicate global selection barrier')
    boundary = barriers[0]
    for key, value in barrier.items():
        require(events[boundary].get(key) == value, 'Barrier event differs')
    require(e8.utc(barrier['all_choices_frozen_at']) <= times[boundary], 'Choice barrier time differs')
    starts = [(int(row['seed']), int(row['fold'])) for row in events[:boundary] if row['stage'] == 'unit_fitting_start']
    choices = [(int(row['seed']), int(row['fold'])) for row in events[:boundary] if row['stage'] == 'unit_validation_choices_complete']
    require(starts == axes and choices == axes, 'Not all inherited units completed choices before scoring')
    scored = [row for row in events if row['stage'] == 'scoring_prediction']
    keys = [(int(row['seed']), int(row['fold']), int(row['panel']), row['method']) for row in scored]
    expected = [(s, f, b, m) for s, f in axes for b in (1, 2) for m in METHODS]
    require(keys == expected and all(i > boundary for i, row in enumerate(events) if row['stage'] == 'scoring_prediction'), 'Scoring occurred before global choices or has incomplete coverage')
    require(all(i < boundary for i, row in enumerate(events) if row['stage'] in ('validation_prediction', 'unit_fitting_start', 'unit_validation_choices_complete')), 'Fitting/validation occurred after global barrier')
    finished = [i for i, row in enumerate(events) if row['stage'] == 'all_scoring_predictions_complete']
    require(len(finished) == 1 and finished[0] > max(i for i, row in enumerate(events) if row['stage'] == 'scoring_prediction')
            and events[-1]['stage'] == 'completion_checks_passed', 'Scoring/complete event ordering differs')
    require(events[0]['stage'] == 'all_masks_saved' and events[1]['stage'] == 'all_inputs_saved', 'Masks/input artifacts were not declared before fitting')
    return {'selection_barrier_sha256': barrier_sha, 'all_choices_before_scoring_artifact_consistent': True,
            'literal_execution_trace_verified': False, 'structural_event_count': len(events)}


INPUT_METADATA_SHA = '77e6aeb1b45e843a064f5f04eba6e2910b20f5d0725009693831c9069353b2c8'
N_SCREEN, N_MASK = 2000, 200
TARGET_TOTAL = {'full': 2037, 'smoke': 277}
SCORING_VALUES = {'full': 8949640, 'smoke': (96 + 86) * 825 * 7}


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
    collected = {name: [] for name in ('selection_path', 'selections', 'coverage', 'cells', 'target_metrics', 'panels', 'source_blocks', 'reference_diagnostics', 'graph_diagnostics', 'coefficient_diagnostics')}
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
    elapsed = time.monotonic() - started
    report = {'valid': True, 'run': str(root), 'scope': opts.scope, 'auditor_sha256': own_hash, 'utility_auditor_sha256': E15_SHA,
              'provenance': provenance, 'parent': parent, 'original_input_comparison': source_identity,
              'input_sha256': input_hashes, 'selection_boundary': barrier, 'counts': counts,
              'independently_replayed_solver_coefficients': sum(row['checked_solver_coefficients'] for row in collected['coefficient_diagnostics']),
              'fixed_screen_evaluated': opts.scope == 'full', 'fixed_screen': screen, 'elapsed_seconds': elapsed,
              'audit_threads': 4, 'cumulative_model_budget_independently_reconstructed': False, 'interpretation': NOTE,
              'limitations': ['Historical upstream preprocessing and biological meaning are not audited.',
                              'No complete 5GB source-matrix hash is claimed; only all permitted saved blocks plus metadata identities are checked.',
                              'Solver objectives, KKT and dual gaps are independently recomputed; optimizer iterations, warnings and global execution chronology remain bound source/metadata evidence.',
                              'PCA full spectrum, leading-basis covariance/eigen equations and observed-only query solves are replayed; a particular basis inside an exactly tied eigenspace is not uniquely identifiable.',
                              'Numerically replayed predictions are compared at 1e-9 relative/absolute tolerance; original raw blocks and means remain exact, and saved verified values preserve exact validation tie decisions.']}
    report_tables = {name + '.csv': collected[name] for name in ('source_blocks', 'reference_diagnostics', 'graph_diagnostics', 'coefficient_diagnostics')}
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
