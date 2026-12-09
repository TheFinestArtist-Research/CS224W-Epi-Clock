"""RI-01 tuned ElasticNet and RI-06 cohort-weighted ElasticNet, with resumable paths."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys,json,time,argparse,warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import ElasticNet
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import metrics,write_json


def fit_path(c,groups,weighted,out,stop,n_alphas=16):
    """Checkpoint every converged-or-capped path fit and choose only on validation."""
    out.mkdir(parents=True,exist_ok=True)
    cp=out/'last.pt'
    if (out/'done.pt').exists():
        return torch.load(cp,weights_only=True)
    x=np.asfortranarray(c['x_fit'].numpy(),dtype=np.float64)
    y=c['y_fit'].numpy().astype(np.float64)
    _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True)
    weight=len(x)/(len(counts)*counts[inverse]) if weighted else np.ones(len(x))
    assert abs(weight.mean()-1.)<1e-10
    xmean=np.average(x,axis=0,weights=weight)
    ymean=float(np.average(y,weights=weight))
    covariance=(x-xmean).T@(weight*(y-ymean))/len(x)
    ratios=[.1,.5,.9]
    state=torch.load(cp,weights_only=True) if cp.exists() else dict(step=-1,best=float('inf'),best_coef=None,
                  best_intercept=None,coef=None,intercept=0.,ratio_index=-1)
    if 'weighted' in state and (state['weighted']!=weighted or state['n_alphas']!=n_alphas):
        raise RuntimeError('EN path checkpoint configuration mismatch')
    for step in range(state['step']+1,len(ratios)*n_alphas):
        if stop.exists():
            return None
        ratio_index,alpha_index=divmod(step,n_alphas)
        ratio=ratios[ratio_index]
        alpha_max=max(float(np.max(np.abs(covariance)))/ratio,1e-8)
        alpha=float(alpha_max*np.geomspace(1.,1e-4,n_alphas)[alpha_index])
        model=ElasticNet(alpha=alpha,l1_ratio=ratio,fit_intercept=True,warm_start=True,
                         max_iter=5000,tol=1e-4,selection='cyclic')
        if state['coef'] is not None and state['ratio_index']==ratio_index:
            model.coef_=state['coef'].numpy().copy()
            model.intercept_=state['intercept']
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            model.fit(x,y,sample_weight=weight)
        pv=model.predict(c['x_va'].numpy())
        value=metrics(pv,c,'va')['cohort_mae']
        if not np.isfinite(value):
            raise RuntimeError('Nonfinite EN validation metric')
        improved=value<state['best']-1e-7
        coef=torch.tensor(model.coef_,dtype=torch.float64)
        state=dict(step=step,ratio_index=ratio_index,coef=coef,intercept=float(model.intercept_),
                   best=value if improved else state['best'],best_coef=coef if improved else state['best_coef'],
                   best_intercept=float(model.intercept_) if improved else state['best_intercept'],
                   best_config=dict(alpha=alpha,l1_ratio=ratio) if improved else state['best_config'],
                   weighted=weighted,n_alphas=n_alphas)
        runner.atomic(state,cp)
        runner.event(out,step=step,alpha=alpha,l1_ratio=ratio,iterations=int(model.n_iter_),
                     dual_gap=float(model.dual_gap_),convergence_warnings=len(caught),
                     val_cohort_mae=value,best=state['best'])
    runner.atomic(dict(best=state['best'],config=state['best_config']),out/'done.pt')
    return state


def unit_run(unit,groups,stop):
    """Compare ordinary versus cohort-balanced penalties on matching feature panels."""
    if (unit/'ri01_results.json').exists():
        return
    base=torch.load(unit/'prepared.pt',weights_only=False)
    extended=torch.load(unit/'ri21_prepared.pt',weights_only=False)
    panels=dict(support=base,pooled2000=extended['pooled2000'])
    def run_arm(item):
        """Fit one independent panel/weighting path using private solver arrays."""
        panel,c,weighted=item
        name=('RI06_EN_weighted_' if weighted else 'RI01_EN_')+panel
        state=fit_path(c,groups[base['rows']['fit']],weighted,unit/name,stop)
        if state is None:
            return None
        coef=state['best_coef'].numpy()
        pred={role:c['x_'+role].numpy()@coef+state['best_intercept'] for role in ['va','sc']}
        runner.atomic(pred,unit/f'{name}_predictions.pt')
        return dict(model=name,selected=state['best_config'],weighted=weighted,
                    val=metrics(pred['va'],c,'va'),score=metrics(pred['sc'],c,'sc'))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(run_arm,[(panel,c,w) for panel,c in panels.items() for w in [False,True]]))
    if any(row is None for row in rows):
        return
    write_json(rows,unit/'ri01_results.json')


def main():
    """Wait for primary CPU boosting, then consume a stable disjoint unit shard."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--shard-index',type=int,default=0)
    args=parser.parse_args()
    if args.shards<1 or not 0<=args.shard_index<args.shards:
        raise ValueError('Invalid EN shard assignment')
    run=Path(args.run)
    manifest=dict(panels=['support','pooled2000'],weighting=['uniform','inverse_cohort_size_mean_one'],
         l1_ratio=[.1,.5,.9],alpha_max='max absolute centered weighted covariance / l1_ratio',
         alpha_fractions='16 log-spaced values from 1 to 1e-4',max_iter=5000,tol=1e-4,
         selection='validation cohort-mean year MAE',model_seed='deterministic cyclic coordinate descent',
         split_seeds=[0,1,2],checkpoint='after each alpha fit; warm coefficients preserved')
    mp=run/'ri01_manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise RuntimeError('RI01 manifest mismatch')
    write_json(manifest,mp)
    folder=Path(os.environ['CS224W_DATA'])/'processed'
    samples=pd.read_csv(folder/'train_common_samples.tsv',sep='\t',index_col=0)
    folds=pd.read_csv(runner.ROOT/'results/splits/outer_folds.csv',index_col=0).loc[samples.index]
    groups=folds['cohort'].to_numpy()
    original=json.loads((run/'manifest.json').read_text())
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        while not (run/'STOP').exists():
            ready=all((run/f's{u//5}_f{u%5}'/'ri15_results.json').exists() for u in range(original['units']))
            if ready:
                for unit in sorted(run.glob('s*_f*')):
                    seed,fold=[int(x[1:]) for x in unit.name.split('_')]
                    if (seed*5+fold)%args.shards==args.shard_index:
                        unit_run(unit,groups,run/'STOP')
            time.sleep(10)


if __name__=='__main__':
    main()
