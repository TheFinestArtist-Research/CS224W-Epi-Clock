"""Fixed-epoch, resumable full and cohort-crossfit parents for RI09-D/RI10-D."""
import argparse,hashlib,json,random,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import write_json
from gnn_models import MLPClock
from data import horvath_inverse,study_groups,donor_ids
from config import ADULT_AGE


def publish_final(state,folder):
    """Publish final fixed-epoch weights; this snapshot is not validation-selected."""
    weights={k:v.detach().cpu().clone() for k,v in state['model'].items()}
    runner.atomic(dict(model=weights,cfg=state['cfg'],seed=state['seed'],epoch=state['epoch'],
        role='fixed_epoch_final'),folder/'inference.pt')
    runner.atomic(dict(cfg=state['cfg'],seed=state['seed'],epochs=state['epoch']+1),folder/'done.pt')


def fit_fixed(c,cfg,folder,seed,stop,device='cuda'):
    """Use fitting inputs/targets only; no held-row metric or early-stopping input exists."""
    folder.mkdir(parents=True,exist_ok=True)
    done=folder/'done.pt'
    if done.exists():
        saved=torch.load(done,weights_only=True)
        assert saved['cfg']==cfg and saved['seed']==seed and saved['epochs']==cfg['epochs']
        if (folder/'inference.pt').exists():
            return True
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model=MLPClock(c['x_fit'].shape[1],hidden=tuple(cfg['hidden']),dropout=cfg['dropout']).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'])
    cp=folder/'last.pt'
    start=0
    state=None
    if cp.exists():
        state=torch.load(cp,weights_only=False,map_location='cpu')
        if state['cfg']!=cfg or state['seed']!=seed:
            raise RuntimeError('Fixed-parent checkpoint configuration/input mismatch')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        start=state['epoch']+1
        torch.set_rng_state(state['torch_rng'])
        if str(device).startswith('cuda'):
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
    if start>=cfg['epochs']:
        publish_final(state,folder)
        return True
    x=c['x_fit'].to(device)
    y=((c['y_fit']-c['mean'])/c['sd']).to(device)
    model.train()
    for epoch in range(start,cfg['epochs']):
        if stop.exists():
            return False
        losses=[]
        order=torch.randperm(len(x),device=device)
        for rows in order.split(cfg['batch']):
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.mse_loss(model(x[rows]),y[rows])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite fixed-parent training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),10.)
            opt.step()
            losses.append(float(loss.detach()))
        state=dict(model=model.state_dict(),optimizer=opt.state_dict(),cfg=cfg,seed=seed,epoch=epoch,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else [],
            numpy_rng=np.random.get_state(),python_rng=random.getstate())
        runner.atomic(state,cp)
        runner.event(folder,stage='fixed_parent',unit=cfg.get('unit','synthetic'),
            part=cfg.get('part','synthetic'),epoch=epoch,epochs=cfg['epochs'],
            batch_mean_training_mse=float(np.mean(losses)))
    if stop.exists():
        return False
    publish_final(state,folder)
    return True


def predict_part(c,cfg,folder,roles):
    """Freeze each saved final parent and average transformed-age predictions."""
    members={r:[] for r in roles}
    fingerprints=[]
    for rep in range(3):
        path=folder/'models'/f'r{rep}'/'inference.pt'
        fingerprint=hashlib.sha256(path.read_bytes()).hexdigest()
        saved=torch.load(path,weights_only=True,map_location='cpu')
        assert saved['cfg']==cfg and saved['epoch']==99
        model=MLPClock(c['x_fit'].shape[1],hidden=(256,64),dropout=.2).cuda()
        model.load_state_dict(saved['model'])
        model.eval().requires_grad_(False)
        with torch.no_grad():
            for role in roles:
                p=torch.cat([model(x.cuda()) for x in c['x_'+role].split(256)]).cpu().numpy()
                members[role].append(p*c['sd']+c['mean'])
        assert all(not p.requires_grad and p.grad is None for p in model.parameters())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==fingerprint
        fingerprints.append(fingerprint)
        del model
    result={}
    for role,values in members.items():
        transformed=np.mean(values,axis=0)
        result[role]=dict(transformed=transformed,age=np.asarray(horvath_inverse(transformed,ADULT_AGE),dtype=np.float64))
    return result,fingerprints


def run_unit(unit,samples,cohorts,donors,stop):
    """Construct exact-coverage OOF residuals only after all parent predictions are fixed."""
    marker=unit/'ri09d_parent_complete.json'
    if marker.exists() or not (unit/'ri09d_prepared.json').exists():
        return
    base=torch.load(unit/'prepared.pt',weights_only=False)
    fit=base['rows']['fit']
    index={int(row):i for i,row in enumerate(fit)}
    oof=np.empty(len(fit),dtype=np.float64)
    transformed_oof=np.empty(len(fit),dtype=np.float32)
    coverage=np.zeros(len(fit),dtype=np.int64)
    records=[]
    seed,fold=[int(v[1:]) for v in unit.name.split('_')]
    full_predictions=None
    for part_index,part in enumerate(['cf0','cf1','cf2','full']):
        folder=unit/'RI09D'/part
        path=folder/'prepared.pt'
        c=torch.load(path,weights_only=False)
        assert c['target_labels_used_for_preparation'] is False
        cfg=dict(kind='mlp',hidden=[256,64],dropout=.2,lr=.001,wd=.0001,batch=128,epochs=100,
            unit=unit.name,part=part,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for rep in range(3):
            if stop.exists():
                return
            out=folder/'models'/f'r{rep}'
            complete=fit_fixed(c,cfg,out,142000+(seed*5+fold)*1000+part_index*100+rep,stop)
            if stop.exists() or not complete:
                return
        roles=['va','sc'] if part=='full' else ['pred']
        predictions,weights=predict_part(c,cfg,folder,roles)
        runner.atomic(predictions,folder/'parent_predictions.pt')
        records.append(dict(part=part,inference_sha256=weights,input_sha256=cfg['input_sha256']))
        if part=='full':
            for role in ['fit','va','sc']:
                np.testing.assert_array_equal(c['rows'][role],base['rows'][role])
            full_predictions=predictions
        else:
            held=c['rows']['pred']
            train=c['rows']['fit']
            np.testing.assert_array_equal(np.sort(np.r_[train,held]),np.sort(fit))
            for labels in [np.arange(len(samples)),cohorts,donors.astype(str)]:
                assert not np.intersect1d(labels[train],labels[held]).size
            positions=np.array([index[int(row)] for row in held])
            coverage[positions]+=1
            oof[positions]=predictions['pred']['age']
            transformed_oof[positions]=predictions['pred']['transformed']
    np.testing.assert_array_equal(coverage,np.ones(len(fit),dtype=np.int64))
    # Held-row ages are first consumed here, after prediction/support/epoch choices are fixed.
    residual=samples['Age'].to_numpy(dtype=np.float64)[fit]-oof
    runner.atomic(dict(rows=base['rows'],full=full_predictions,oof_age=oof,
        oof_transformed=transformed_oof,coverage=coverage,residual_years=residual),unit/'ri09d_parent_artifacts.pt')
    write_json(dict(unit=unit.name,parents=records,coverage_exactly_once=True,
        role='Frozen new fit-only-support parent; no validation early stopping and no correction fit yet'),marker)
    print(unit.name+' fixed parent/OOF coverage complete',flush=True)


def main():
    """Wait for current GPU capacity, then train a stable disjoint parent shard."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--shards',type=int,default=2)
    parser.add_argument('--shard-index',type=int,default=0)
    parser.add_argument('--wait-for-ri16',action='store_true')
    parser.add_argument('--register-only',action='store_true')
    args=parser.parse_args()
    if not 0<=args.shard_index<args.shards:
        raise ValueError('Invalid parent shard')
    run=Path(args.run)
    manifest=dict(units=15,parts=['cf0','cf1','cf2','full'],reps=3,neural_fits=180,
        hidden=[256,64],dropout=.2,lr=.001,wd=.0001,batch=128,epochs=100,clip=10,
        stopping='Exactly 100 epochs; no target/validation metric is available to fit_fixed',
        targets='Normalized fitting Horvath ages; OOF means in transformed space then inverted to years',
        seed='142000 + unit_index*1000 + part_index*100 + rep',
        preparation_manifest_sha256=hashlib.sha256((run/'ri09d_preparation_manifest.json').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        checkpoint_helper_sha256=hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest(),
        exposure='Later development recipe; earlier complete and partial RI outcomes existed before registration')
    mp=run/'ri09d_parent_manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise RuntimeError('RI09D parent manifest mismatch')
    if not mp.exists():
        write_json(manifest,mp)
    if args.register_only:
        return
    torch.set_num_threads(2)
    samples=pd.read_csv(runner.ROOT.parent/'data/processed/train_common_samples.tsv',sep='\t',index_col=0)
    cohorts,donors=study_groups(samples),donor_ids(samples)
    configured=False
    while not (run/'STOP').exists():
        ready=not args.wait_for_ri16 or all((run/f's{u//5}_f{u%5}'/'ri16_results.json').exists() for u in range(15) if u%args.shards==args.shard_index)
        if ready:
            if not configured:
                torch.cuda.set_per_process_memory_fraction(.24)
                configured=True
            for u in range(15):
                if u%args.shards==args.shard_index:
                    run_unit(run/f's{u//5}_f{u%5}',samples,cohorts,donors,run/'STOP')
        time.sleep(10)


if __name__=='__main__':
    main()
