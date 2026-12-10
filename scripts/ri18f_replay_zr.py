"""Independent PLE raw-year checkpoint, LR/gate selection and ensemble replay."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import ri18b_embeddings_zr as embedding
from ri13_stability_zr import load_cache, publish, sha
from final_push_common_ac import ROTATION_VAL_GROUPS


def metric(pred, c, role):
    """Reconstruct raw-year errors without the producer's metric helper."""
    f = np.asarray(pred, dtype=float)
    age = np.empty_like(f)
    young = f <= 0
    age[young] = 21 * np.exp(f[young]) - 1
    age[~young] = 21 * f[~young] + 20
    error = np.abs(age - c['age_' + role])
    groups = c['cohorts_' + role]
    return dict(cohort_mae=float(np.mean([error[groups == g].mean() for g in np.unique(groups)])),
                pooled_mae=float(error.mean()))


def member(c, bins, folder, expected_cfg, seed):
    """Rebuild one validation-best official model from its atomic full state."""
    last = torch.load(folder / 'last.pt', weights_only=True, map_location='cpu')
    best = torch.load(folder / 'best.pt', weights_only=True, map_location='cpu')
    done = torch.load(folder / 'done.pt', weights_only=True, map_location='cpu')
    assert last['cfg'] == best['cfg'] == done['cfg'] == expected_cfg
    assert last['seed'] == best['seed'] == done['seed'] == seed
    assert last['epoch'] + 1 == expected_cfg['epochs'] or last['stale'] >= expected_cfg['patience']
    assert done['epochs'] == last['epoch'] + 1 and done['best_epoch'] == best['epoch'] == last['best_epoch']
    assert best['role'] == 'validation_best_inference'
    assert all(torch.equal(value, last['best_model'][key]) for key, value in best['model'].items())
    rng = last['numpy_rng']
    assert rng[0] == 'MT19937' and rng[1].shape == (624,) and rng[1].dtype == torch.int64
    assert bool(((rng[1] >= 0) & (rng[1] < 2 ** 32)).all())
    model = embedding.make_embedded(c['x_fit'].shape[1], expected_cfg, bins).cuda()
    for name, value in model.named_buffers():
        assert torch.equal(value.cpu(), best['model'][name]), 'Changed fitting-only model buffer'
    model.load_state_dict(best['model'])
    model.eval()
    preds = {}
    with torch.no_grad():
        for role in ['va', 'sc']:
            values = torch.cat([model(batch.cuda()).squeeze(-1).mean(1)
                                for batch in c['x_' + role].split(256)]).cpu().numpy()
            preds[role] = values * c['sd'] + c['mean']
            assert np.isfinite(preds[role]).all()
    assert abs(metric(preds['va'], c, 'va')['cohort_mae'] - last['best']) < 2e-4
    return preds


def replay(unit, run, samples, registration):
    """Independently select all rotation candidates, gates and fixed frozen blends."""
    u = int(unit.name.split('_')[0][1:]) * 5 + int(unit.name.split('_')[1][1:])
    parts, fingerprints = [], {}
    maximum = 0.
    losses = ['year_huber3', 'year_mae']
    for index, group in enumerate(ROTATION_VAL_GROUPS):
        cp = unit / ('prepared.pt' if group == 0 else f'RI16_rotation_{group}/prepared.pt')
        bp = unit / ('ri18b_fit_bins.pt' if group == 0 else f'RI16B_rotation_{group}/fit_bins.pt')
        for path in [cp, bp]:
            assert sha(path) == registration['inputs'][str(path.relative_to(run))]
        c, bins = load_cache(cp), torch.load(bp, weights_only=True, map_location='cpu')
        fresh = embedding.embeddings.compute_bins(c['x_fit'], n_bins=16)
        assert len(bins) == len(fresh) and all(torch.equal(a, b) for a, b in zip(bins, fresh))
        ages = samples.iloc[c['rows']['fit']].Age.to_numpy(dtype=np.float32)
        fages = np.where(ages.astype(float) <= 20, np.log(ages.astype(float) + 1) - np.log(21),
                        (ages.astype(float) - 20) / 21)
        np.testing.assert_allclose(fages, c['y_fit'].numpy(), rtol=2e-6, atol=2e-6)
        digest = hashlib.sha256((sha(cp) + sha(bp)).encode() + ages.tobytes()).hexdigest()
        folder = unit / f'RI18F_rotation_{group}'
        selection = json.loads((folder / 'selection.json').read_text())
        assert selection['input_sha256'] == digest and selection['cache_sha256'] == sha(cp) and selection['bins_sha256'] == sha(bp)
        exported = load_cache(folder / 'predictions.pt')
        chosen = {}
        for loss in losses:
            candidates = []
            for lr in [.001, .0003]:
                cfg = dict(id=f'{loss}_{lr}', kind='tabm', embedding='ple8', width=128, k=8,
                           lr=lr, wd=.0001, loss=loss, epochs=500, patience=40, input_sha256=digest)
                members = []
                for rep in range(3):
                    memberdir = folder / f'{cfg["id"]}_r{rep}'
                    members.append(member(c, bins, memberdir, cfg, 82000 + u * 100 + index * 100000 + rep))
                    for name in ['best.pt', 'last.pt', 'done.pt']:
                        path = memberdir / name
                        fingerprints[str(path.relative_to(unit))] = sha(path)
                p = {role: np.mean([m[role] for m in members], axis=0) for role in ['va', 'sc']}
                candidates.append((metric(p['va'], c, 'va')['cohort_mae'], cfg['id'], p))
            _, selected, p = min(candidates, key=lambda v: v[0])
            assert selection['choices'][loss] == selected
            for role in ['va', 'sc']:
                np.testing.assert_allclose(p[role], exported[loss][role], rtol=1e-5, atol=2e-5)
                maximum = max(maximum, float(np.max(np.abs(p[role] - exported[loss][role]))))
            chosen[loss] = p
        parts.append((c, chosen))
    base = parts[0][0]
    parentpath = unit / 'ri16_predictions.pt'
    auditpath = unit / 'ri16_replay_audit.json'
    assert sha(parentpath) == registration['inputs'][str(parentpath.relative_to(run))]
    assert sha(auditpath) == registration['inputs'][str(auditpath.relative_to(run))] and json.loads(auditpath.read_text())['passed']
    parent = load_cache(parentpath)['HuberMLP']
    metadata = json.loads((unit / 'ri18f_selection.json').read_text())
    assert metadata['frozen_HuberMLP_sha256'] == sha(parentpath) and metadata['zero_weight_bitwise_parent']
    assert metadata['fixed_half_not_validation_selected']
    saved = load_cache(unit / 'ri18f_predictions.pt')
    rows = json.loads((unit / 'ri18f_results.json').read_text())
    assert len(rows) == len(saved) == 8
    for loss in losses:
        pure, mixed, vals, mixvals, weights = [], [], [], [], []
        for c, pred in parts:
            np.testing.assert_array_equal(c['rows']['sc'], base['rows']['sc'])
            p = pred[loss]
            weight = min(np.linspace(0, 1, 11), key=lambda w: metric((1 - w) * c['enet_va'] + w * p['va'], c, 'va')['cohort_mae'])
            weights.append(float(weight))
            pure.append(p['sc'])
            mixed.append((1 - weight) * c['enet_sc'] + weight * p['sc'])
            vals.append(metric(p['va'], c, 'va'))
            mixvals.append(metric((1 - weight) * c['enet_va'] + weight * p['va'], c, 'va'))
        assert metadata['enet_gates'][loss] == weights
        pure, mixed = np.mean(pure, axis=0), np.mean(mixed, axis=0)
        expected = {
            loss: (pure, {k: float(np.mean([v[k] for v in vals])) for k in ['cohort_mae', 'pooled_mae']}),
            loss + '_EN_rotation_mix': (mixed, {k: float(np.mean([v[k] for v in mixvals])) for k in ['cohort_mae', 'pooled_mae']}),
            loss + '_rotation0': (parts[0][1][loss]['sc'], metric(parts[0][1][loss]['va'], base, 'va')),
            loss + '_fixed_half_HuberMLP': ((parent + pure) / 2, dict(cohort_mae=None, pooled_mae=None))}
        for name, (prediction, validation) in expected.items():
            np.testing.assert_allclose(prediction, saved[name], rtol=1e-5, atol=2e-5)
            row = next(v for v in rows if v['model'] == 'RI18F_' + name)
            maximum = max(maximum, float(np.max(np.abs(prediction - saved[name]))))
            for key, value in validation.items():
                assert row['val'][key] is None if value is None else abs(row['val'][key] - value) < 2e-4
            for key, value in metric(prediction, base, 'sc').items():
                assert abs(row['score'][key] - value) < 2e-4
    result = dict(unit=unit.name, passed=True, members=60,
                  max_transformed_prediction_difference=maximum, fitting_bins_recomputed=True,
                  checkpoint_selection_and_fixed_blends_reproduced=True,
                  scope='Independent inference/selection/input replay, not a rerun of production optimization trajectories',
                  files=fingerprints, output_sha256=sha(unit / 'ri18f_results.json'))
    publish(result, unit / 'ri18f_replay_audit.json')
    print(unit.name + ' raw-year PLE checkpoints/selection/ensemble replay PASS', flush=True)
    return result


def main():
    """Follow complete units after the predecessor GPU auditor releases its work."""
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--follow', action='store_true')
    a = p.parse_args()
    run = Path(a.run)
    mp = run / 'ri18f_manifest.json'
    registration = json.loads(mp.read_text())
    root = Path(embedding.runner.ROOT)
    checks = {'source_sha256': Path(__file__).with_name('ri18f_year_ple_zr.py'),
              'trainer_sha256': Path(embedding.runner.__file__), 'embedding_helper_sha256': Path(embedding.__file__),
              'loader_sha256': Path(load_cache.__code__.co_filename),
              'metric_helper_sha256': root / 'scripts/ri_cpu_zr.py',
              'age_helper_sha256': root / 'src/data.py', 'config_sha256': root / 'src/config.py',
              'cohort_metric_sha256': root / 'src/final_push_common_ac.py',
              'tabm_sha256': Path(embedding.tabm.__file__), 'embeddings_sha256': Path(embedding.embeddings.__file__),
              'samples_sha256': root.parent / 'data/processed/train_common_samples.tsv'}
    assert all(sha(path) == registration[key] for key, path in checks.items())
    assert registration['rotations'] == list(ROTATION_VAL_GROUPS)
    assert registration['torch_version'] == str(torch.__version__)
    assert registration['numpy_version'] == np.__version__ and registration['python_version'] == sys.version.split()[0]
    preflight = json.loads((run / 'ri18f_input_audit.json').read_text())
    assert preflight['passed'] and preflight['manifest_sha256'] == sha(mp)
    torch.set_num_threads(2)
    samples = pd.read_csv(checks['samples_sha256'], sep='\t', index_col=0)
    while a.follow and not (run / 'STOP').exists():
        predecessor = run / 'ri05e_replay_audits.json'
        if predecessor.exists() and json.loads(predecessor.read_text())['all_passed']:
            break
        time.sleep(20)
    reports = {}
    configured = False
    while not (run / 'STOP').exists():
        for i in range(15):
            name = f's{i // 5}_f{i % 5}'
            if name not in reports and (run / name / 'ri18f_results.json').exists():
                if not configured:
                    torch.cuda.set_per_process_memory_fraction(.08)
                    configured = True
                reports[name] = replay(run / name, run, samples, registration)
        publish(dict(completed_units=len(reports), expected_units=15, all_passed=len(reports) == 15,
                     units=list(reports.values()), auditor_sha256=sha(Path(__file__)),
                     manifest_sha256=sha(mp)), run / 'ri18f_replay_audits.json')
        if not a.follow or len(reports) == 15:
            return
        time.sleep(20)


if __name__ == '__main__':
    main()
