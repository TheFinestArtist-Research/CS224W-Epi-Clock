"""Fixed-selected-configuration EN solver refinement; separate from original searches."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import argparse,hashlib,json,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import metrics,write_json


def refine(c,groups,parent,folder,stop):
    """Continue a fixed parent's best coefficients with resumable 5000-step blocks."""
    folder.mkdir(exist_ok=True)
    cp=folder/'last.pt'
    state=torch.load(cp,weights_only=True) if cp.exists() else dict(block=-1,
        coef=parent['best_coef'],intercept=parent['best_intercept'],finished=False,
        config=parent['best_config'],weighted=parent['weighted'])
    assert state['config']==parent['best_config'] and state['weighted']==parent['weighted']
    if state['finished']:
        runner.atomic(dict(converged=state['converged'],blocks=state['block']+1),folder/'done.pt')
        return state
    x=np.asfortranarray(c['x_fit'].numpy(),dtype=np.float64)
    y=c['y_fit'].numpy().astype(np.float64)
    _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True)
    weights=len(x)/(len(counts)*counts[inverse]) if parent['weighted'] else np.ones(len(x))
    threshold=1e-6*float(np.average((y-np.average(y,weights=weights))**2,weights=weights))
    for block in range(state['block']+1,20):
        if stop.exists():
            return None
        model=ElasticNet(**state['config'],fit_intercept=True,warm_start=True,
                         max_iter=5000,tol=1e-6,selection='cyclic')
        model.coef_=state['coef'].numpy().copy()
        model.intercept_=state['intercept']
        model.fit(x,y,sample_weight=weights)
        converged=bool(model.n_iter_<5000 and model.dual_gap_<=threshold)
        state=dict(block=block,coef=torch.tensor(model.coef_,dtype=torch.float64),
            intercept=float(model.intercept_),config=parent['best_config'],weighted=parent['weighted'],
            iterations=int(model.n_iter_),dual_gap=float(model.dual_gap_),dual_gap_threshold=threshold,
            converged=converged,finished=converged or block==19)
        runner.atomic(state,cp)
        runner.event(folder,block=block,iterations=state['iterations'],dual_gap=state['dual_gap'],
                     dual_gap_threshold=threshold,converged=converged)
        if state['finished']:
            runner.atomic(dict(converged=converged,blocks=block+1),folder/'done.pt')
            return state


def unit_run(unit,groups,stop):
    """Export all four refined parents without a fresh validation hyperparameter search."""
    if (unit/'ri01b_results.json').exists() or not (unit/'ri01_results.json').exists():
        return
    base=torch.load(unit/'prepared.pt',weights_only=False)
    panels={'support':base,'pooled2000':torch.load(unit/'ri21_prepared.pt',weights_only=False)['pooled2000']}
    def run_arm(parent_row):
        """Refine one independent parent using private float64 design/solver arrays."""
        if stop.exists():
            return None
        name=parent_row['model']
        parent=torch.load(unit/name/'last.pt',weights_only=True)
        c=panels['pooled2000' if name.endswith('pooled2000') else 'support']
        label='RI01B_'+name
        state=refine(c,groups[base['rows']['fit']],parent,unit/label,stop)
        if state is None or stop.exists():
            return None
        pred={r:c['x_'+r].numpy()@state['coef'].numpy()+state['intercept'] for r in ['va','sc']}
        runner.atomic(pred,unit/f'{label}_predictions.pt')
        return dict(model=label,parent=name,selected=state['config'],converged=state['converged'],
            selection='Inherited parent validation-selected configuration; no new selection',
            val=metrics(pred['va'],c,'va'),score=metrics(pred['sc'],c,'sc'))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(run_arm,json.loads((unit/'ri01_results.json').read_text())))
    if any(row is None for row in rows):
        return
    write_json(rows,unit/'ri01b_results.json')


def main():
    """Refine disjoint units and wait for unfinished parent searches without repeating work."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--shards',type=int,default=2)
    parser.add_argument('--shard-index',type=int,default=0)
    parser.add_argument('--register-only',action='store_true')
    args=parser.parse_args()
    if not 0<=args.shard_index<args.shards:
        raise ValueError('Invalid shard')
    run=Path(args.run)
    manifest=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        role='Numerical refinement of fixed selected configurations, not a new hyperparameter search',
        exposure='Registered after convergence audit of 12 completed parent units and their development outcomes',
        parent='RI01/RI06 selected configuration, selected coefficients, unchanged fitting rows and weights',
        tol=1e-6,iterations_per_block=5000,max_blocks=20,units=15,methods=4,
        stopping='n_iter < 5000 and dual_gap <= tol * weighted fitting-target variance',
        checkpoint='Coefficients/intercept after every block; no validation-based block selection',
        scoring='Same internal development rows, never outer-test')
    mp=run/'ri01b_manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise RuntimeError('RI01B manifest mismatch')
    if not mp.exists():
        write_json(manifest,mp)
    if args.register_only:
        return
    torch.set_num_threads(2)
    samples=pd.read_csv(runner.ROOT.parent/'data/processed/train_common_samples.tsv',sep='\t',index_col=0)
    groups=pd.read_csv(runner.ROOT/'results/splits/outer_folds.csv',index_col=0).loc[samples.index,'cohort'].to_numpy()
    with threadpool_limits(limits=2):
        while not (run/'STOP').exists():
            for u in range(15):
                if u%args.shards==args.shard_index:
                    unit_run(run/f's{u//5}_f{u%5}',groups,run/'STOP')
            time.sleep(10)


if __name__=='__main__':
    main()
