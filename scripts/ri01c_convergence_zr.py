"""Continue capped RI01B fixed EN configurations; preserve converged parents exactly."""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri13_stability_zr import load_cache, publish, sha
from data import horvath_inverse
from config import ADULT_AGE


_CACHE_LOAD_LOCK = Lock()


def load_panel(path):
    """Serialize process-global safe-globals contexts; solvers remain parallel."""
    with _CACHE_LOAD_LOCK:
        return load_cache(path)


def refine(c, groups, parent, folder, stop, input_id, max_blocks=80,
           iterations=5000, tol=1e-6, hook=None):
    """Checkpoint every extra solver block; never select blocks on validation."""
    if stop.exists():
        return None
    folder.mkdir(exist_ok=True)
    cfg = dict(input_id=input_id, config=parent['config'], weighted=parent['weighted'],
               max_blocks=max_blocks, iterations=iterations, tol=tol)
    cp = folder / 'last.pt'
    if cp.exists():
        state = torch.load(cp, weights_only=True, map_location='cpu')
        assert state['cfg'] == cfg, 'Continuation checkpoint/input drift'
    else:
        state = dict(cfg=cfg, extra_block=-1, coef=parent['coef'].clone(),
                     intercept=parent['intercept'], dual_gap=parent['dual_gap'],
                     converged=parent['converged'], finished=parent['converged'],
                     extra_iterations=0, inherited_converged=parent['converged'])
        runner.atomic(state, cp)
    if not state['finished']:
        x = np.asfortranarray(c['x_fit'].numpy(), dtype=np.float64)
        y = c['y_fit'].numpy().astype(np.float64)
        _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
        weights = len(x) / (len(counts) * counts[inverse]) if cfg['weighted'] else np.ones(len(x))
        threshold = tol * float(np.average((y - np.average(y, weights=weights)) ** 2, weights=weights))
        for block in range(state['extra_block'] + 1, max_blocks):
            if stop.exists():
                return None
            model = ElasticNet(**cfg['config'], fit_intercept=True, warm_start=True,
                               max_iter=iterations, tol=tol, selection='cyclic')
            model.coef_ = state['coef'].numpy().copy()
            model.intercept_ = state['intercept']
            start = time.perf_counter()
            model.fit(x, y, sample_weight=weights)
            converged = bool(model.n_iter_ < iterations and model.dual_gap_ <= threshold)
            state = dict(cfg=cfg, extra_block=block,
                         coef=torch.tensor(model.coef_, dtype=torch.float64),
                         intercept=float(model.intercept_), dual_gap=float(model.dual_gap_),
                         dual_gap_threshold=threshold, converged=converged,
                         finished=converged or block == max_blocks - 1,
                         extra_iterations=state['extra_iterations'] + int(model.n_iter_),
                         inherited_converged=False)
            runner.atomic(state, cp)
            if hook is not None:
                hook(state)
            runner.event(folder, extra_block=block, extra_iterations=state['extra_iterations'],
                         dual_gap=state['dual_gap'], dual_gap_threshold=threshold,
                         converged=converged, seconds=time.perf_counter() - start)
            if state['finished']:
                break
    if stop.exists():
        return None
    publish(dict(converged=state['converged'], extra_blocks=state['extra_block'] + 1,
                 input_id=input_id, inherited_converged=state['inherited_converged']), folder / 'done.json')
    return state


def metric(pred, c, role):
    """Evaluate one fixed transformed-age prediction; selection is already frozen."""
    error = np.abs(horvath_inverse(pred, ADULT_AGE) - c['age_' + role])
    groups = c['cohorts_' + role]
    return dict(cohort_mae=float(np.mean([error[groups == g].mean() for g in np.unique(groups)])),
                pooled_mae=float(error.mean()))


def registry(run, data):
    """Pin all 60 origins, panel caches and cohort metadata before continuation."""
    entries = []
    inputs = {}
    converged_origins = 0
    for i in range(15):
        unit = run / f's{i // 5}_f{i % 5}'
        rows = json.loads((unit / 'ri01b_results.json').read_text())
        assert len(rows) == 4 and len({v['model'] for v in rows}) == 4
        for row in rows:
            name = row['model']
            assert name.startswith('RI01B_') and '/' not in name and '\\' not in name
            origin = unit / name / 'last.pt'
            parent = torch.load(origin, weights_only=True, map_location='cpu')
            assert parent['finished']
            converged_origins += int(parent['converged'])
            cache = unit / ('ri21_prepared.pt' if name.endswith('pooled2000') else 'prepared.pt')
            for path in [origin, cache, unit / 'ri01b_results.json']:
                key = str(path.relative_to(run))
                if key not in inputs:
                    inputs[key] = sha(path)
            entries.append(dict(unit=unit.name, origin_model=name,
                                origin=str(origin.relative_to(run)), cache=str(cache.relative_to(run))))
    samples = data / 'processed/train_common_samples.tsv'
    folds = runner.ROOT / 'results/splits/outer_folds.csv'
    assert len(entries) == 60 and converged_origins == 52
    return dict(source_sha256=sha(Path(__file__)), loader_sha256=sha(Path(load_cache.__code__.co_filename)),
                checkpoint_helper_sha256=sha(Path(runner.__file__)),
                inverse_helper_sha256=sha(Path(horvath_inverse.__code__.co_filename)),
                config_sha256=sha(runner.ROOT / 'src/config.py'),
                parent_manifest_sha256=sha(run / 'ri01b_manifest.json'),
                samples_sha256=sha(samples), folds_sha256=sha(folds), inputs=inputs, entries=entries,
                extra_blocks=80, iterations_per_block=5000, tol=1e-6, methods=4, units=15,
                role='Fixed-selected-configuration continuation, not a converged grid reranking',
                inheritance='52 previously converged parents unchanged; only8 capped parents receive extra fits',
                exposure='Late numerical extension after all RI01B and RI04D internal outcomes',
                selection='No new alpha/support/weight/epoch selection; final converged or capped state retained',
                stopping='n_iter < 5000 and dual_gap <= tol * weighted fitting-target variance; up to400000 extra coordinate-descent iterations',
                scoring='Same15 internal units; no external-test or benchmark predictions')


def run_arm(entry, run, groups, registration):
    """Continue one isolated solver and retain a distinct output directory."""
    if (run / 'STOP').exists():
        return None
    origin, path = run / entry['origin'], run / entry['cache']
    for p in [origin, path]:
        assert sha(p) == registration['inputs'][str(p.relative_to(run))]
    parent = torch.load(origin, weights_only=True, map_location='cpu')
    assert parent['finished'] and torch.isfinite(parent['coef']).all()
    loaded = load_panel(path)
    c = loaded['pooled2000'] if path.name == 'ri21_prepared.pt' else loaded
    assert c['x_fit'].shape[1] == len(parent['coef'])
    identifier = hashlib.sha256(json.dumps(dict(entry=entry, origin=sha(origin), cache=sha(path),
        samples=registration['samples_sha256'], folds=registration['folds_sha256']), sort_keys=True).encode()).hexdigest()
    label = 'RI01C_' + entry['origin_model'][len('RI01B_'):]
    folder = run / entry['unit'] / label
    state = refine(c, groups[c['rows']['fit']], parent, folder, run / 'STOP', identifier)
    if state is None or (run / 'STOP').exists():
        return None
    pred = {role: c['x_' + role].numpy() @ state['coef'].numpy() + state['intercept'] for role in ['va', 'sc']}
    runner.atomic({k: torch.tensor(v) for k, v in pred.items()}, folder / 'predictions.pt')
    return dict(model=label, parent=entry['origin_model'], selected=parent['config'],
                converged=state['converged'], inherited_converged=state['inherited_converged'],
                extra_iterations=state['extra_iterations'],
                val=metric(pred['va'], c, 'va'), score=metric(pred['sc'], c, 'sc'))


def main():
    """Run four bounded CPU tasks alongside the existing independent GPU queue."""
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--register-only', action='store_true')
    args = p.parse_args()
    run, data = Path(args.run), Path(args.data_root)
    registration = registry(run, data)
    manifest = run / 'ri01c_manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == registration, 'RI01C registration drift'
    else:
        publish(registration, manifest)
    if args.register_only:
        return
    torch.set_num_threads(2)
    samples = pd.read_csv(data / 'processed/train_common_samples.tsv', sep='\t', index_col=0)
    groups = pd.read_csv(runner.ROOT / 'results/splits/outer_folds.csv', index_col=0).loc[samples.index, 'cohort'].to_numpy()
    grouped = {}
    with threadpool_limits(limits=2), ThreadPoolExecutor(max_workers=4) as pool:
        futures = [(entry, pool.submit(run_arm, entry, run, groups, registration)) for entry in registration['entries']]
        for entry, future in futures:
            row = future.result()
            if row is not None:
                grouped.setdefault(entry['unit'], []).append(row)
    for unit, rows in grouped.items():
        if len(rows) == 4 and not (run / 'STOP').exists():
            publish(rows, run / unit / 'ri01c_results.json')
    if len(grouped) == 15 and all(len(v) == 4 for v in grouped.values()) and not (run / 'STOP').exists():
        publish(dict(all_passed=True, meaning='All60 fixed continuations terminal; convergence is reported per method, not asserted',
                     manifest_sha256=sha(manifest)), run / 'ri01c_complete.json')


if __name__ == '__main__':
    main()
