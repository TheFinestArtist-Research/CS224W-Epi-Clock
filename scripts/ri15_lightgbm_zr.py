"""RI-15 actual LightGBM with deterministic, resumable 25-tree training blocks."""
import sys,json,time,argparse
from pathlib import Path
import numpy as np
import torch
import lightgbm as lgb
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import metrics,write_json


def fit(c,cfg,rep,out,stop,max_blocks=40):
    """Resume complete boosting blocks using fixed block-specific random seeds."""
    out.mkdir(parents=True,exist_ok=True)
    done=out/'done.pt'
    if done.exists():
        return
    cp=out/'last.pt'
    state=torch.load(cp,weights_only=True) if cp.exists() else dict(block=-1,best=float('inf'),stale=0,model=None,best_model=None)
    if 'cfg' in state and (state['cfg']!=cfg or state['rep']!=rep):
        raise RuntimeError('RI15 checkpoint configuration mismatch')
    model=lgb.Booster(model_str=state['model']) if state['model'] else None
    train=lgb.Dataset(c['x_fit'].numpy(),label=c['y_fit'].numpy(),params={'max_bin':63},free_raw_data=False)
    for block in range(state['block']+1,max_blocks):
        if stop.exists():
            return
        if state['stale']>=4:
            break
        seed=72000+rep*1000+block
        params=dict(objective='regression',metric='None',num_leaves=cfg['leaves'],learning_rate=cfg['lr'],
                    min_data_in_leaf=20,lambda_l2=10.,feature_fraction=.8,bagging_fraction=.8,
                    bagging_freq=1,max_bin=63,num_threads=8,verbosity=-1,deterministic=True,
                    force_col_wise=True,seed=seed,feature_fraction_seed=seed,bagging_seed=seed,data_random_seed=72000)
        model=lgb.train(params,train,num_boost_round=25,init_model=model,keep_training_booster=True)
        pv=model.predict(c['x_va'].numpy(),num_threads=8)
        value=metrics(pv,c,'va')['cohort_mae']
        if not np.isfinite(value):
            raise RuntimeError('Nonfinite RI15 validation metric')
        improved=value<state['best']-1e-7
        text=model.model_to_string()
        state=dict(block=block,best=value if improved else state['best'],stale=0 if improved else state['stale']+1,
                   model=text,best_model=text if improved else state['best_model'],cfg=cfg,rep=rep)
        runner.atomic(state,cp)
        runner.event(out,block=block,trees=model.current_iteration(),val_cohort_mae=value,best=state['best'])
    runner.atomic(dict(best=state['best'],cfg=cfg,blocks=state['block']+1),done)


def unit_run(unit,stop):
    """Compare fixed LightGBM configurations on support and pooled-2000 inputs."""
    if (unit/'ri15_results.json').exists():
        return
    base=torch.load(unit/'prepared.pt',weights_only=False)
    panels={'support':base}
    extended=torch.load(unit/'ri21_prepared.pt',weights_only=False)
    panels['pooled2000']=extended['pooled2000']
    rows=[]
    configs=[dict(id=f'l{leaves}_lr{lr}',leaves=leaves,lr=lr) for leaves in [15,31] for lr in [.03,.1]]
    for panel,c in panels.items():
        candidates=[]
        for cfg in configs:
            pred={role:[] for role in ['va','sc']}
            for rep in range(3):
                if stop.exists():
                    return
                out=unit/f'RI15_lgbm_{panel}_{cfg["id"]}_r{rep}'
                fit(c,cfg,rep,out,stop)
                if not (out/'done.pt').exists():
                    return
                ck=torch.load(out/'last.pt',weights_only=True)
                model=lgb.Booster(model_str=ck['best_model'])
                for role in pred:
                    pred[role].append(model.predict(c['x_'+role].numpy(),num_threads=8))
            p={role:np.mean(v,axis=0) for role,v in pred.items()}
            candidates.append((metrics(p['va'],c,'va')['cohort_mae'],cfg['id'],p))
        _,chosen,p=min(candidates,key=lambda a:a[0])
        # No scoring metric is used for configuration selection.
        rows.append(dict(model='RI15_LightGBM_'+panel,selected=chosen,
                         val=metrics(p['va'],c,'va'),score=metrics(p['sc'],c,'sc')))
        runner.atomic(p,unit/f'ri15_{panel}_predictions.pt')
    write_json(rows,unit/'ri15_results.json')


def main():
    """Consume prepared panels on the CPU without competing for CUDA memory."""
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--shard-index',type=int,default=0)
    args=p.parse_args()
    if args.shards<1 or not 0<=args.shard_index<args.shards:
        raise ValueError('Invalid RI15 shard assignment')
    run=Path(args.run)
    manifest=dict(library=lgb.__version__,panels=['support','pooled2000'],leaves=[15,31],lr=[.03,.1],
                  reps=3,block_trees=25,max_blocks=40,patience_blocks=4,seed_base=72000,
                  selection='cohort-mean validation MAE in years; score only after configuration selection')
    mp=run/'ri15_manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise RuntimeError('RI15 manifest mismatch')
    write_json(manifest,mp)
    torch.set_num_threads(2)
    while not (run/'STOP').exists():
        for unit in sorted(run.glob('s*_f*')):
            seed,fold=[int(x[1:]) for x in unit.name.split('_')]
            index=seed*5+fold
            if index%args.shards!=args.shard_index:
                continue
            if (unit/'ri21_prepared.pt').exists():
                unit_run(unit,run/'STOP')
        time.sleep(10)


if __name__=='__main__':
    main()
