"""Paired PLE-TabM raw-year Huber/MAE losses on the existing five rotation caches."""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
import ri_continuous_zr as runner
import ri18b_embeddings_zr as embedding
from ri13_stability_zr import load_cache, publish as write_json, sha
from ri_cpu_zr import metrics
from final_push_common_ac import ROTATION_VAL_GROUPS
from data import horvath_transform

LOSSES = ['year_huber3', 'year_mae']


def inverse_years(f):
    """Use a differentiable finite Horvath inverse without positive exponentiation."""
    assert bool(torch.isfinite(f).all()), 'Nonfinite transformed age'
    safe = torch.where(f <= 0, f, torch.zeros_like(f))
    return torch.where(f <= 0, 21 * torch.expm1(safe) + 20, 21 * f + 20)


def member_loss(pred, ages, mean, sd, loss):
    """Optimize individual members, preserving the official ensemble dimension."""
    assert pred.ndim == 2 and pred.shape[1] == 8
    values = inverse_years(pred * sd + mean)
    targets = ages[:, None].expand_as(values)
    if loss == 'year_huber3':
        return nn.functional.huber_loss(values, targets, delta=3.)
    if loss == 'year_mae':
        return nn.functional.l1_loss(values, targets)
    raise ValueError(loss)


def predict(model, x):
    """Retain the paired control's transformed-member mean before year conversion."""
    model.eval()
    with torch.no_grad():
        result = torch.cat([model(b.cuda()).squeeze(-1).mean(1) for b in x.split(256)]).cpu().numpy()
    assert np.isfinite(result).all(), 'Nonfinite PLE prediction'
    return result


def finish(state, folder):
    """Reconstruct both derived artifacts from the atomic full-state checkpoint."""
    runner.atomic(runner.best_snapshot(state, state['best_model']), folder / 'best.pt')
    runner.atomic(dict(cfg=state['cfg'], seed=state['seed'], epochs=state['epoch'] + 1,
                       best_epoch=state['best_epoch']), folder / 'done.pt')


def fit(c, cfg, bins, folder, seed, stop, hook=None):
    """Resume complete model/optimizer/RNG state; this interface excludes scoring data."""
    assert not any('sc' in key for key in c)
    if stop.exists():
        return False
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = embedding.make_embedded(c['x_fit'].shape[1], cfg, bins).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    cp = folder / 'last.pt'
    state = None
    start, best, stale, best_epoch, best_model = 0, float('inf'), 0, -1, None
    if cp.exists():
        state = torch.load(cp, weights_only=True, map_location='cpu')
        assert state['cfg'] == cfg and state['seed'] == seed, 'Raw-year PLE checkpoint/input drift'
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        start, best, stale = state['epoch'] + 1, state['best'], state['stale']
        best_epoch, best_model = state['best_epoch'], state['best_model']
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        name, values, position, has_gauss, cached = state['numpy_rng']
        np.random.set_state((name, values.numpy().astype(np.uint32), position, has_gauss, cached))
        random.setstate(state['python_rng'])
    else:
        assert not (folder / 'done.pt').exists(), 'Completion without resumable state'
    if start >= cfg['epochs'] or stale >= cfg['patience']:
        finish(state, folder)
        return True
    assert not (folder / 'done.pt').exists(), 'Premature completion marker'
    x, ages = c['x_fit'].cuda(), c['age_fit'].cuda()
    for epoch in range(start, cfg['epochs']):
        if stop.exists():
            return False
        begin = time.perf_counter()
        model.train()
        losses = []
        for ids in torch.randperm(len(x), device='cuda').split(128):
            opt.zero_grad(set_to_none=True)
            loss = member_loss(model(x[ids]).squeeze(-1), ages[ids], c['mean'], c['sd'], cfg['loss'])
            assert bool(torch.isfinite(loss)), 'Nonfinite raw-year PLE loss'
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 10.)
            assert bool(torch.isfinite(norm)), 'Nonfinite PLE gradient norm'
            opt.step()
            losses.append(float(loss.detach()))
        transformed = predict(model, c['x_va']) * c['sd'] + c['mean']
        value = runner.cohort_mean_mae(runner.horvath_inverse(transformed, runner.ADULT_AGE) - c['age_va'], c['cohorts_va'])
        assert np.isfinite(value)
        if value < best - 1e-7:
            best, stale, best_epoch = value, 0, epoch
            best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        rng = np.random.get_state()
        # Numeric MT19937 state is represented as a tensor, keeping weights_only=True.
        state = dict(model=model.state_dict(), optimizer=opt.state_dict(), cfg=cfg, seed=seed,
                     epoch=epoch, best=best, stale=stale, best_epoch=best_epoch, best_model=best_model,
                     torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                     numpy_rng=(rng[0], torch.tensor(rng[1].astype(np.int64)), *rng[2:]),
                     python_rng=random.getstate())
        runner.atomic(state, cp)
        if hook is not None:
            hook(state)
        runner.event(folder, epoch=epoch, mean_raw_year_loss=float(np.mean(losses)),
                     validation_cohort_mae=value, best=best, seconds=time.perf_counter() - begin)
        if stale >= cfg['patience']:
            break
    if stop.exists():
        return False
    finish(state, folder)
    return True


def blend(parent, new, weight):
    """Keep the unchanged frozen neural baseline as an exact zero-weight endpoint."""
    return parent.copy() if weight == 0 else (1 - weight) * parent + weight * new


def locations(unit, group):
    """Return only the pre-existing immutable fitting cache and fitting-only bins."""
    return ((unit / 'prepared.pt', unit / 'ri18b_fit_bins.pt') if group == 0 else
            (unit / f'RI16_rotation_{group}/prepared.pt', unit / f'RI16B_rotation_{group}/fit_bins.pt'))


def input_cache(unit, group, samples, registration):
    """Validate frozen bins, disjoint row roles and the fitting-age positional join."""
    cachepath, binpath = locations(unit, group)
    for p in [cachepath, binpath]:
        assert sha(p) == registration['inputs'][str(p.relative_to(unit.parent))]
    c, bins = load_cache(cachepath), torch.load(binpath, weights_only=True, map_location='cpu')
    rebuilt = embedding.embeddings.compute_bins(c['x_fit'], n_bins=16)
    assert len(bins) == len(rebuilt) and all(torch.equal(a, b) for a, b in zip(bins, rebuilt))
    ages = samples.iloc[c['rows']['fit']].Age.to_numpy(dtype=np.float32)
    assert np.isfinite(ages).all() and runner.ADULT_AGE == 20
    for a, b in [('fit', 'va'), ('fit', 'sc'), ('va', 'sc')]:
        assert not np.intersect1d(c['rows'][a], c['rows'][b]).size
    np.testing.assert_allclose(horvath_transform(ages, runner.ADULT_AGE), c['y_fit'].numpy(), rtol=2e-6, atol=2e-6)
    digest = hashlib.sha256((sha(cachepath) + sha(binpath)).encode() + ages.tobytes()).hexdigest()
    return c, bins, ages, digest


def rotation(unit, group, samples, registration, stop):
    """Train all12 paired candidates, then choose each loss's LR on own validation."""
    cachepath, binpath = locations(unit, group)
    c, bins, ages, digest = input_cache(unit, group, samples, registration)
    fitting = {k: c[k] for k in ['x_fit', 'mean', 'sd', 'x_va', 'age_va', 'cohorts_va']}
    fitting['age_fit'] = torch.tensor(ages)
    folder = unit / f'RI18F_rotation_{group}'
    folder.mkdir(exist_ok=True)
    u = int(unit.name.split('_')[0][1:]) * 5 + int(unit.name.split('_')[1][1:])
    index = list(ROTATION_VAL_GROUPS).index(group)
    configs = [dict(id=f'{loss}_{lr}', kind='tabm', embedding='ple8', width=128, k=8,
                    lr=lr, wd=.0001, loss=loss, epochs=500, patience=40, input_sha256=digest)
               for loss in LOSSES for lr in [.001, .0003]]
    for cfg in configs:
        for rep in range(3):
            if not fit(fitting, cfg, bins, folder / f'{cfg["id"]}_r{rep}',
                       82000 + u * 100 + index * 100000 + rep, stop):
                return None
    choices, output = {}, {}
    for loss in LOSSES:
        candidates = []
        for cfg in [v for v in configs if v['loss'] == loss]:
            members = {r: [] for r in ['va', 'sc']}
            for rep in range(3):
                best = torch.load(folder / f'{cfg["id"]}_r{rep}/best.pt', weights_only=True, map_location='cpu')
                assert best['cfg'] == cfg and best['seed'] == 82000 + u * 100 + index * 100000 + rep
                model = embedding.make_embedded(c['x_fit'].shape[1], cfg, bins).cuda()
                model.load_state_dict(best['model'])
                for role in members:
                    members[role].append(predict(model, c['x_' + role]) * c['sd'] + c['mean'])
                del model
            pred = {r: np.mean(v, axis=0) for r, v in members.items()}
            candidates.append((metrics(pred['va'], c, 'va')['cohort_mae'], cfg['id'], pred))
        _, selected, pred = min(candidates, key=lambda v: v[0])
        choices[loss], output[loss] = selected, pred
    runner.atomic(output, folder / 'predictions.pt')
    write_json(dict(group=group, choices=choices, input_sha256=digest,
                    cache_sha256=sha(cachepath), bins_sha256=sha(binpath)), folder / 'selection.json')
    return c, output


def run_unit(unit, samples, registration, stop):
    """Publish all losses/rotations and fixed half blends only after all60 fits."""
    if (unit / 'ri18f_results.json').exists():
        return
    parts = []
    for group in ROTATION_VAL_GROUPS:
        if stop.exists():
            return
        result = rotation(unit, group, samples, registration, stop)
        if result is None:
            return
        parts.append(result)
    base = parts[0][0]
    parentpath = unit / 'ri16_predictions.pt'
    assert sha(parentpath) == registration['inputs'][str(parentpath.relative_to(unit.parent))]
    parent_audit = unit / 'ri16_replay_audit.json'
    assert sha(parent_audit) == registration['inputs'][str(parent_audit.relative_to(unit.parent))]
    assert json.loads(parent_audit.read_text())['passed']
    parent = load_cache(parentpath)['HuberMLP']
    assert parent.shape == (len(base['rows']['sc']),) and np.isfinite(parent).all()
    prepared, exports, gates = [], {}, {}
    for loss in LOSSES:
        pure, mixed, values, weights = [], [], [], []
        for group, (c, predictions) in zip(ROTATION_VAL_GROUPS, parts):
            np.testing.assert_array_equal(c['rows']['sc'], base['rows']['sc'])
            p = predictions[loss]
            pure.append(p['sc'])
            values.append(metrics(p['va'], c, 'va'))
            weight = min(np.linspace(0, 1, 11), key=lambda w: metrics((1 - w) * c['enet_va'] + w * p['va'], c, 'va')['cohort_mae'])
            mixed.append((1 - weight) * c['enet_sc'] + weight * p['sc'])
            weights.append(float(weight))
        own_validation = {key: float(np.mean([v[key] for v in values])) for key in ['cohort_mae', 'pooled_mae']}
        # Select every EN gate before any scoring-age metric is computed.
        mix_validation = {key: float(np.mean([metrics((1 - w) * c['enet_va'] + w * p[loss]['va'], c, 'va')[key]
            for w, (c, p) in zip(weights, parts)])) for key in ['cohort_mae', 'pooled_mae']}
        pure, mixed = np.mean(pure, axis=0), np.mean(mixed, axis=0)
        assert np.array_equal(blend(parent, pure, 0), parent)
        items = [(loss, pure, own_validation, 'Mean separate own-rotation validations; not final-ensemble validation'),
                 (loss + '_EN_rotation_mix', mixed, mix_validation, 'Mean own-rotation gated validations; not final-ensemble validation'),
                 (loss + '_rotation0', parts[0][1][loss]['sc'], metrics(parts[0][1][loss]['va'], base, 'va'), 'Original rotation only'),
                 (loss + '_fixed_half_HuberMLP', blend(parent, pure, .5), dict(cohort_mae=None, pooled_mae=None),
                  'Unavailable whole-ensemble validation; fixed weight.5, no weight search')]
        for name, pred, val, scope in items:
            prepared.append((name, pred, val, scope))
            exports[name] = pred
        gates[loss] = weights
    if stop.exists():
        return
    rows = [dict(model='RI18F_' + name, val=val, val_scope=scope, score=metrics(pred, base, 'sc'))
            for name, pred, val, scope in prepared]
    runner.atomic(exports, unit / 'ri18f_predictions.pt')
    write_json(dict(rotation_groups=list(ROTATION_VAL_GROUPS), enet_gates=gates,
                    frozen_HuberMLP_sha256=sha(parentpath), zero_weight_bitwise_parent=True,
                    fixed_half_not_validation_selected=True), unit / 'ri18f_selection.json')
    write_json(rows, unit / 'ri18f_results.json')


def registry(run):
    """Pin all75 caches/bins and frozen neural parents before scientific fitting."""
    paths = []
    for i in range(15):
        unit = run / f's{i // 5}_f{i % 5}'
        for group in ROTATION_VAL_GROUPS:
            paths.extend(locations(unit, group))
        paths.extend([unit / 'ri16_predictions.pt', unit / 'ri16_replay_audit.json'])
    return dict(units=15, rotations=list(ROTATION_VAL_GROUPS), losses=LOSSES, fits=900,
                python_version=sys.version.split()[0], torch_version=str(torch.__version__), numpy_version=np.__version__,
                lrs=[.001, .0003], replicas=3, epochs=500, patience=40, batch=128, wd=.0001, clip=10.,
                model='Official TabM width128/k8/two blocks/dropout.2; versionB PLE width8/activationFalse/16 fitting-only bins',
                paired='Exact RI16B/RI18D caches, bins, seeds, architecture, LR grid and transformed-mean aggregation; change member loss units/recipe',
                seed='82000 + unit_index*100 + rotation_index*100000 + replica',
                exposure='Late exploratory extension after prior full outcomes, complete RI04D and ongoing RI05E/RI06E; no RI18F outcomes',
                support='Legacy EN support depends on validation-selected alpha; own-rotation epoch/LR/EN gate reuses validation',
                fixed_blend='Each new5rotation predictor paired with unchanged5rotation HuberMLP at fixed weight.5; parent chosen after prior outcomes, no ensemble validation or weight selection; weight0 preserves parent exactly',
                scoring='All15 internal units; never-fitted scoring group; no external-test/benchmark predictions or independent confirmation',
                scheduling='Wait assigned RI05E result units and old matching shard process retirement before CUDA initialization',
                source_sha256=sha(Path(__file__)), trainer_sha256=sha(Path(runner.__file__)),
                embedding_helper_sha256=sha(Path(embedding.__file__)), loader_sha256=sha(Path(load_cache.__code__.co_filename)),
                metric_helper_sha256=sha(Path(metrics.__code__.co_filename)), age_helper_sha256=sha(Path(horvath_transform.__code__.co_filename)),
                cohort_metric_sha256=sha(Path(runner.cohort_mean_mae.__code__.co_filename)), config_sha256=sha(runner.ROOT / 'src/config.py'),
                tabm_sha256=sha(Path(embedding.tabm.__file__)), embeddings_sha256=sha(Path(embedding.embeddings.__file__)),
                samples_sha256=sha(runner.ROOT.parent / 'data/processed/train_common_samples.tsv'),
                control_manifest_sha256=sha(run / 'ri18d_manifest.json'),
                inputs={str(p.relative_to(run)): sha(p) for p in paths})


def slot_released(run, index):
    """Wait for retirement of the predecessor, including its venv launcher."""
    for process in psutil.process_iter(['name', 'cmdline']):
        try:
            args = process.info['cmdline'] or []
            if 'python' not in (process.info['name'] or '').lower() or str(run) not in args:
                continue
            if not any(Path(v).name == 'ri05e_year_loss_zr.py' for v in args):
                continue
            if '--shard-index' in args and args[args.index('--shard-index') + 1] == str(index):
                return False
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return True


def main():
    """Queue two successors behind their assigned year-loss graph/MLP units."""
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--shards', type=int, default=2)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--register-only', action='store_true')
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args()
    assert 0 <= a.shard_index < a.shards
    run = Path(a.run)
    registration = registry(run)
    manifest = run / 'ri18f_manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == registration, 'RI18F source/input registration drift'
    else:
        write_json(registration, manifest)
    if a.register_only:
        return
    torch.set_num_threads(2)
    samples = pd.read_csv(runner.ROOT.parent / 'data/processed/train_common_samples.tsv', sep='\t', index_col=0)
    if a.preflight_only:
        assert not torch.cuda.is_initialized(), 'Preflight must remain CPU-only'
        reports = []
        for i in range(15):
            for group in ROTATION_VAL_GROUPS:
                if (run / 'STOP').exists():
                    return
                unit = run / f's{i // 5}_f{i % 5}'
                c, _, _, digest = input_cache(unit, group, samples, registration)
                reports.append(dict(unit=unit.name, group=group, fitting_rows=len(c['x_fit']),
                                    features=c['x_fit'].shape[1], input_sha256=digest))
        assert not torch.cuda.is_initialized(), 'Preflight initialized CUDA'
        write_json(dict(passed=True, rotations=75, fitting_bins_and_targets_verified=True,
                        cuda_initialized=torch.cuda.is_initialized(), units=reports,
                        manifest_sha256=sha(manifest)), run / 'ri18f_input_audit.json')
        print('All75 raw-year PLE frozen-cache/bin/fitting-target audits PASS; CPU-only', flush=True)
        return
    preflight = json.loads((run / 'ri18f_input_audit.json').read_text())
    assert preflight['passed'] and preflight['rotations'] == 75 and not preflight['cuda_initialized']
    assert preflight['manifest_sha256'] == sha(manifest), 'Preflight registration drift'
    configured = False
    while not (run / 'STOP').exists():
        assigned = [run / f's{i // 5}_f{i % 5}' for i in range(15) if i % a.shards == a.shard_index]
        if all((u / 'ri05e_results.json').exists() for u in assigned) and slot_released(run, a.shard_index):
            if not configured:
                torch.cuda.set_per_process_memory_fraction(.16)
                configured = True
            for unit in assigned:
                run_unit(unit, samples, registration, run / 'STOP')
        time.sleep(10)


if __name__ == '__main__':
    main()
