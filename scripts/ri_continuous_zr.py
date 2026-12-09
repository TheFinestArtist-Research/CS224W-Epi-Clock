"""Resumable internal-development RI-18/RI-05/RI-19 experiments; no outer-test evaluation."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '8')
import sys, json, time, hashlib, random, argparse, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT.parent / 'dependencies'))
from final_push_common_ac import prepare_inner_unit, cohort_mean_mae
from data import donor_ids, study_groups, horvath_inverse
from gnn_models import MLPClock
from config import ADULT_AGE
import tabm


def atomic(obj, path):
    """Publish a complete checkpoint, retrying transient Windows destination locks."""
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    torch.save(obj, tmp)
    for attempt in range(16):
        try:
            os.replace(tmp, path)
            if attempt:
                print(json.dumps(dict(status='checkpoint_replace_recovered',path=str(path),
                                      retries=attempt)),file=sys.stderr,flush=True)
            return
        except PermissionError:
            if attempt==15:
                raise  # Keep the previous checkpoint and complete candidate for diagnosis.
            if attempt==0:
                print(json.dumps(dict(status='checkpoint_replace_retry',path=str(path),
                                      max_attempts=16)),file=sys.stderr,flush=True)
            time.sleep(min(.01*2**attempt,.2))


def install_once(obj, path):
    """Atomically publish an immutable cache without replacing another producer's result."""
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    torch.save(obj, tmp)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
    finally:
        tmp.unlink(missing_ok=True)


def prepare_cache(X, cpgs, samples, cohorts, donors, folds, seed, fold, unitdir, events_dir):
    """Prepare the registered fitting-only design and publish it exactly once."""
    unitdir.mkdir(parents=True, exist_ok=True)
    cp = unitdir / 'prepared.pt'
    if cp.exists():
        return cp
    event(events_dir, status='preparing', seed=seed, fold=fold)
    prep, parts = prepare_inner_unit(X, cpgs, samples, cohorts, donors, folds, seed, fold, device='cuda')
    support = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0)
    if len(support) == 0:
        raise RuntimeError('Empty ElasticNet support')
    idx = torch.as_tensor(support, device=prep.A_tr.device)
    cache = {f'x_{role}': a[:, idx].cpu() for role, a in
             [('fit', prep.A_tr), ('va', prep.A_va), ('sc', prep.A_t['sc'])]}
    cache.update(y_fit=torch.tensor(prep.y_tr, dtype=torch.float32), mean=prep.y_mean, sd=prep.y_sd,
                 age_va=parts['age_va'], cohorts_va=parts['cohorts_va'],
                 age_sc=parts['age_sc'], cohorts_sc=parts['cohorts_sc'],
                 rows={k: parts[k] for k in ['fit','va','sc']}, cols=prep.cols[support],
                 enet_va=prep.base['va'], enet_sc=prep.base['sc'])
    install_once(cache, cp)
    del prep
    torch.cuda.empty_cache()
    event(events_dir, status='prepared', seed=seed, fold=fold, n_support=len(support))
    return cp


def event(folder, **record):
    """Append an immediately flushed structured research log."""
    record['time'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    with (folder / 'events.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(record) + '\n')
        f.flush()
    print(json.dumps(record), flush=True)


def prediction(model, x, kind):
    """Return individual member outputs, retaining the ensemble dimension."""
    return model(x).squeeze(-1) if kind == 'tabm' else model(x)[:, None]


def best_snapshot(state, weights):
    """Save truthful best-epoch metadata with inference weights; resume uses last.pt."""
    epoch=state.get('best_epoch',state['epoch']-state['stale'])
    return dict(model=weights,cfg=state['cfg'],seed=state['seed'],best=state['best'],
                epoch=epoch,best_epoch=epoch,role='validation_best_inference',resume_checkpoint='last.pt')


def make_model(n, cfg):
    """Construct a preregistered neural candidate."""
    if cfg['kind'] == 'tabm':
        return tabm.TabM.make(n_num_features=n, cat_cardinalities=None, d_out=1,
                             n_blocks=2, d_block=cfg['width'], dropout=0.2, k=cfg['k'])
    return MLPClock(n)


def fit_candidate(cache, cfg, directory, seed, max_epochs, stop):
    """Resume exact epoch-boundary optimizer/model/RNG state and select only on validation."""
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / 'done.pt'
    if done.exists():
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = make_model(cache['x_fit'].shape[1], cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    last = directory / 'last.pt'
    start, best, stale = 0, float('inf'), 0
    best_weights, best_epoch = None, -1
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=False)
        if saved['cfg'] != cfg or saved['seed'] != seed:
            raise RuntimeError('Checkpoint configuration mismatch')
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        start, best, stale = saved['epoch'] + 1, saved['best'], saved['stale']
        best_epoch = saved.get('best_epoch',saved['epoch']-stale)
        best_weights = saved.get('best_model')
        if best_weights is None:
            previous = torch.load(directory / 'best.pt', map_location='cpu', weights_only=False)
            if previous['best'] != best:
                raise RuntimeError('Inconsistent legacy best checkpoint; inspect before continuing')
            best_weights = previous['model']
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        np.random.set_state(saved['numpy_rng'])
        random.setstate(saved['python_rng'])
        # Recreate a missing/stale derived best checkpoint from the atomic resume state.
        best_state = best_snapshot(saved,best_weights)
        atomic(best_state, directory / 'best.pt')
        if start >= max_epochs or stale >= 40:
            atomic(dict(best=best, best_epoch=best_epoch, epochs=start, cfg=cfg), done)
            return
    x = cache['x_fit'].cuda()
    xv = cache['x_va'].cuda()
    y = ((cache['y_fit'] - cache['mean']) / cache['sd']).cuda()
    for epoch in range(start, max_epochs):
        if stop.exists():
            return
        model.train()
        order = torch.randperm(len(x), device='cuda')
        losses = []
        for ids in order.split(128):
            opt.zero_grad(set_to_none=True)
            p = prediction(model, x[ids], cfg['kind'])
            residual = p - y[ids, None]
            if cfg['loss'] == 'huber':
                loss = nn.functional.huber_loss(p, y[ids, None].expand_as(p), delta=1.)
            else:
                loss = residual.square().mean()
            if cfg['loss'] == 'pairwise':
                j = torch.randperm(len(ids), device='cuda')
                loss = loss + 0.25 * ((p - p[j]) - (y[ids] - y[ids[j]])[:, None]).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.)
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            pv = torch.cat([prediction(model, a, cfg['kind']).mean(1) for a in xv.split(256)]).cpu().numpy()
        pv = pv * cache['sd'] + cache['mean']
        metric = cohort_mean_mae(horvath_inverse(pv, ADULT_AGE) - cache['age_va'], cache['cohorts_va'])
        if not np.isfinite(metric):
            raise RuntimeError('Nonfinite validation metric')
        improved = metric < best - 1e-7
        best, stale = (metric, 0) if improved else (best, stale + 1)
        if improved:
            best_weights = {k:v.detach().clone() for k,v in model.state_dict().items()}
            best_epoch = epoch
        state = dict(epoch=epoch, model=model.state_dict(), optimizer=opt.state_dict(),
                     cfg=cfg, seed=seed, best=best, stale=stale, best_epoch=best_epoch, best_model=best_weights,
                     torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all(), numpy_rng=np.random.get_state(),
                     python_rng=random.getstate())
        atomic(state, last)
        if improved:
            atomic(best_snapshot(state,best_weights), directory / 'best.pt')
        event(directory, epoch=epoch, loss=float(np.mean(losses)), val_cohort_mae=metric, best=best)
        if stale >= 40:
            break
    atomic(dict(best=best, best_epoch=best_epoch, epochs=epoch + 1, cfg=cfg), done)
    del model, opt, x, xv, y
    torch.cuda.empty_cache()


def main():
    """Run a bounded registered queue that safely resumes completed units and candidates."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--units', type=int, default=15)
    args = parser.parse_args()
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    lock = run / 'runner.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        torch.set_num_threads(8)
        configs = [dict(id=f'RI18_tabm_{w}_{k}_{lr}', kind='tabm', width=w, k=k, lr=lr, wd=1e-4, loss='mse')
                   for w, k, lr in [(128, 8, .001), (128, 16, .0003)]]
        configs += [dict(id=f'{ri}_mlp_{loss}_{lr}', kind='mlp', lr=lr, wd=1e-4, loss=loss)
                    for ri, loss in [('RI02', 'mse'), ('RI05', 'huber'), ('RI19', 'pairwise')]
                    for lr in [.001, .0003]]
        manifest = dict(configs=configs, units=args.units, epochs=args.epochs,
                        scoring='No outer-test predictions; internal cohort scoring only after configuration selection.',
                        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        mp = run / 'manifest.json'
        if mp.exists() and json.loads(mp.read_text()) != manifest:
            raise RuntimeError('Run manifest differs; use a new run directory')
        mp.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        folder = Path(os.environ['CS224W_DATA']) / 'processed'
        X = np.load(folder / 'train_common_betas.npy', mmap_mode='r')
        cpgs = (folder / 'train_common_cpgs.txt').read_text().split()
        samples = pd.read_csv(folder / 'train_common_samples.tsv', sep='\t', index_col=0)
        folds = pd.read_csv(ROOT / 'results/splits/outer_folds.csv', index_col=0).loc[samples.index]
        assert X.shape == (len(samples), len(cpgs))
        cohorts, donors = study_groups(samples), donor_ids(samples)
        assert np.array_equal(folds['cohort'].to_numpy(), cohorts)
        event(run, status='started', gpu=torch.cuda.get_device_name(), matrix_shape=list(X.shape))
        for unit in range(args.units):
            if (run / 'STOP').exists():
                break
            seed, fold = divmod(unit, 5)
            unitdir = run / f's{seed}_f{fold}'
            if all((unitdir / f'{cfg["id"]}_r{rep}' / 'done.pt').exists() for cfg in configs for rep in range(3)):
                continue
            event(run, status='unit_started', unit=unit)
            cp = prepare_cache(X, cpgs, samples, cohorts, donors, folds, seed, fold, unitdir, run)
            cache = torch.load(cp, weights_only=False)
            for cfg in configs:
                for rep in range(3):
                    if (run / 'STOP').exists():
                        return
                    event(run, status='training', unit=unit, candidate=cfg['id'], rep=rep)
                    fit_candidate(cache, cfg, unitdir / f'{cfg["id"]}_r{rep}',
                                  42000 + unit * 100 + rep, args.epochs, run / 'STOP')
            event(run, status='unit_training_complete', unit=unit)
        event(run, status='queue_complete_or_stopped')
    except BaseException:
        event(run, status='failed', traceback=traceback.format_exc())
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
