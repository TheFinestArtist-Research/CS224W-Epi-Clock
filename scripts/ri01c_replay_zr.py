"""Independent continuation certificates, coefficient identity and prediction replay."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ri13_stability_zr import load_cache, publish, sha


def certificate(c, groups, state):
    """Derive a dual lower bound via the equivalent augmented-design Lasso."""
    x = c['x_fit'].numpy().astype(float)
    y = c['y_fit'].numpy().astype(float)
    b = state['coef'].numpy()
    n = len(y)
    _, inv, count = np.unique(groups, return_inverse=True, return_counts=True)
    w = n / (len(count) * count[inv]) if state['cfg']['weighted'] else np.ones(n)
    w *= n / w.sum()
    xm, ym = np.average(x, axis=0, weights=w), np.average(y, weights=w)
    xc = (x - xm) * np.sqrt(w[:, None])
    yc = (y - ym) * np.sqrt(w)
    residual = yc - xc @ b
    cfg = state['cfg']['config']
    ridge = n * cfg['alpha'] * (1 - cfg['l1_ratio'])
    lasso = n * cfg['alpha'] * cfg['l1_ratio']
    # Augment X by sqrt(n*lambda2) I and residual by -sqrt(n*lambda2)b.
    correlation = xc.T @ residual - ridge * b
    scale = min(1., lasso / max(float(np.max(np.abs(correlation))), 1e-300))
    primal = (residual @ residual + ridge * (b @ b)) / (2 * n) + lasso * np.abs(b).sum() / n
    dual = scale * (residual @ yc) / n - scale ** 2 * (residual @ residual + ridge * (b @ b)) / (2 * n)
    gap = float(primal - dual)
    threshold = state['cfg']['tol'] * float(np.average((y - ym) ** 2, weights=w))
    gradient = -correlation / n
    kkt = float(np.max(np.where(b != 0, np.abs(gradient + lasso / n * np.sign(b)),
                               np.maximum(np.abs(gradient) - lasso / n, 0))))
    assert abs(state['intercept'] - (ym - xm @ b)) < 1e-8
    assert abs(gap - state['dual_gap']) < 1e-8 + 1e-6 * abs(gap)
    if state['converged']:
        assert gap <= threshold + 1e-8
    return dict(independent_dual_gap=gap, threshold=threshold, kkt_residual=kkt)


def replay(unit, run, registration, groups):
    """Verify all four fixed results without choosing or altering a model."""
    rows = json.loads((unit / 'ri01c_results.json').read_text())
    assert len(rows) == 4
    records = []
    for entry in [e for e in registration['entries'] if e['unit'] == unit.name]:
        origin, cachepath = run / entry['origin'], run / entry['cache']
        for path in [origin, cachepath]:
            assert sha(path) == registration['inputs'][str(path.relative_to(run))]
        parent = torch.load(origin, weights_only=True, map_location='cpu')
        label = 'RI01C_' + entry['origin_model'][len('RI01B_'):]
        folder = unit / label
        state = torch.load(folder / 'last.pt', weights_only=True, map_location='cpu')
        done = json.loads((folder / 'done.json').read_text())
        assert state['finished'] and done['converged'] == state['converged']
        assert state['cfg']['config'] == parent['config'] and state['cfg']['weighted'] == parent['weighted']
        identifier = hashlib.sha256(json.dumps(dict(entry=entry, origin=sha(origin), cache=sha(cachepath),
            samples=registration['samples_sha256'], folds=registration['folds_sha256']), sort_keys=True).encode()).hexdigest()
        assert state['cfg']['input_id'] == identifier and done['input_id'] == identifier
        assert state['cfg']['max_blocks'] == 80 and state['cfg']['iterations'] == 5000 and state['cfg']['tol'] == 1e-6
        assert bool(state['inherited_converged']) == bool(parent['converged'])
        if parent['converged']:
            assert torch.equal(state['coef'], parent['coef']) and state['intercept'] == parent['intercept']
            assert state['extra_iterations'] == 0 and state['extra_block'] == -1
        else:
            assert 0 <= state['extra_block'] < 80 and state['extra_iterations'] > 0
            last_iterations = state['extra_iterations'] - state['extra_block'] * 5000
            assert 0 < last_iterations <= 5000
            if state['converged']:
                assert last_iterations < 5000
            else:
                assert state['extra_block'] == 79 and last_iterations == 5000
        loaded = load_cache(cachepath)
        c = loaded['pooled2000'] if cachepath.name == 'ri21_prepared.pt' else loaded
        numeric = certificate(c, groups[c['rows']['fit']], state)
        saved = torch.load(folder / 'predictions.pt', weights_only=True, map_location='cpu')
        row = next(v for v in rows if v['model'] == label)
        assert row['selected'] == parent['config'] and row['converged'] == state['converged']
        assert row['extra_iterations'] == state['extra_iterations']
        for role in ['va', 'sc']:
            prediction = c['x_' + role].numpy().astype(float) @ state['coef'].numpy() + state['intercept']
            np.testing.assert_allclose(prediction, saved[role].numpy(), rtol=1e-12, atol=1e-11)
            age = np.where(prediction <= 0, 21 * np.exp(prediction) - 1, 21 * prediction + 20)
            error = np.abs(age - c['age_' + role])
            cohorts = c['cohorts_' + role]
            values = dict(cohort_mae=float(np.mean([error[cohorts == g].mean() for g in np.unique(cohorts)])),
                          pooled_mae=float(error.mean()))
            for key, value in values.items():
                assert abs(row['val' if role == 'va' else 'score'][key] - value) < 1e-10
        records.append(dict(model=label, converged=state['converged'], inherited=state['inherited_converged'],
                            checkpoint_sha256=sha(folder / 'last.pt'), **numeric))
    result = dict(unit=unit.name, passed=True, models=records, result_sha256=sha(unit / 'ri01c_results.json'))
    publish(result, unit / 'ri01c_replay_audit.json')
    return result


def main():
    """Follow finished unit exports while independent CPU/GPU training continues."""
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--follow', action='store_true')
    a = p.parse_args()
    run, data = Path(a.run), Path(a.data_root)
    manifest = run / 'ri01c_manifest.json'
    registration = json.loads(manifest.read_text())
    assert sha(Path(__file__).with_name('ri01c_convergence_zr.py')) == registration['source_sha256']
    assert sha(Path(load_cache.__code__.co_filename)) == registration['loader_sha256']
    samplepath = data / 'processed/train_common_samples.tsv'
    foldpath = Path(__file__).resolve().parents[1] / 'results/splits/outer_folds.csv'
    assert sha(samplepath) == registration['samples_sha256'] and sha(foldpath) == registration['folds_sha256']
    samples = pd.read_csv(samplepath, sep='\t', index_col=0)
    groups = pd.read_csv(foldpath, index_col=0).loc[samples.index, 'cohort'].to_numpy()
    reports = {}
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        while not (run / 'STOP').exists():
            for i in range(15):
                name = f's{i // 5}_f{i % 5}'
                if name not in reports and (run / name / 'ri01c_results.json').exists():
                    reports[name] = replay(run / name, run, registration, groups)
            publish(dict(completed_units=len(reports), expected_units=15, all_passed=len(reports) == 15,
                         units=list(reports.values()), auditor_sha256=sha(Path(__file__)),
                         manifest_sha256=sha(manifest)), run / 'ri01c_replay_audits.json')
            if not a.follow or len(reports) == 15:
                return
            time.sleep(20)


if __name__ == '__main__':
    main()
