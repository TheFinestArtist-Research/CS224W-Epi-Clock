"""RI-21 fitting-only within-cohort feature screening, followed by matched neural fits."""
import sys,os,json,time,argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from data import horvath_transform
from baseline_elasticnet import top_k,prepare_design
from ri_cpu_zr import metrics,write_json


def moments(b,y):
    """Compute featurewise missing-aware centered cross products."""
    observed=np.isfinite(b)
    a=np.where(observed,b,0.)
    n=observed.sum(0).clip(1)
    sx=a.sum(0)
    sy=observed.T@y
    return (a.T@y-sx*sy/n, (a*a).sum(0)-sx*sx/n,
            observed.T@(y*y)-sy*sy/n)


def screen(X,fit,y,cohorts):
    """Rank CpGs by pooled and within-cohort correlations on fitting rows only."""
    p=X.shape[1]
    pooled,within,missing,fill=(np.zeros(p) for _ in range(4))
    groups=[np.flatnonzero(cohorts==g) for g in np.unique(cohorts)]
    for lo in range(0,p,2048):
        hi=min(lo+2048,p)
        b=np.asarray(X[np.ix_(fit,np.arange(lo,hi))],dtype=np.float64)
        missing[lo:hi]=np.isnan(b).mean(0)
        fill[lo:hi]=np.nanmean(b,axis=0)
        xy,xx,yy=moments(b,y)
        pooled[lo:hi]=np.where((xx>1e-10)&(yy>1e-10),xy/np.sqrt((xx*yy).clip(1e-24)),0.)
        xyw,xxw,yyw=(np.zeros(hi-lo) for _ in range(3))
        for rows in groups:
            a,d,e=moments(b[rows],y[rows])
            xyw+=a
            xxw+=d
            yyw+=e
        within[lo:hi]=np.where((xxw>1e-10)&(yyw>1e-10),xyw/np.sqrt((xxw*yyw).clip(1e-24)),0.)
    return pooled,within,missing,fill


def prepare(unit, X, folds):
    """Persist three fixed 2000-CpG panels with training-only imputation and scaling."""
    target=unit/'ri21_prepared.pt'
    if target.exists():
        return
    base=torch.load(unit/'prepared.pt',weights_only=False)
    fit=base['rows']['fit']
    groups=folds['cohort'].to_numpy()[fit]
    y=base['y_fit'].numpy().astype(np.float64)
    pooled,within,missing,fill=screen(X,fit,y,groups)
    a=top_k(missing,pooled,2000,.10)
    b=top_k(missing,within,2000,.10)
    # Fill duplicates in the equal-budget union with the next within-cohort ranks.
    union=list(np.unique(np.r_[top_k(missing,pooled,1000,.10),top_k(missing,within,1000,.10)]))
    eligible=np.flatnonzero(missing<=.10)
    for j in eligible[np.argsort(-np.abs(within[eligible]),kind='stable')]:
        if len(union)>=2000:
            break
        if int(j) not in union:
            union.append(int(j))
    panels={}
    for name,cols in [('pooled2000',a),('within2000',b),('union2000',np.sort(union))]:
        atr,center,scale=prepare_design(X,fit,cols,fill[cols])
        cache={k:v for k,v in base.items() if not k.startswith('x_')}
        cache.update(x_fit=torch.tensor(atr,dtype=torch.float32),cols=cols,
                     fill=fill[cols],center=center,scale=scale)
        for role in ['va','sc']:
            ar=prepare_design(X,base['rows'][role],cols,fill[cols],center,scale)[0]
            cache['x_'+role]=torch.tensor(ar,dtype=torch.float32)
        panels[name]=cache
    runner.atomic(panels,target)
    print('RI21 prepared '+unit.name,flush=True)


def train(unit,stop):
    """Apply fixed TabM/MLP candidates to each panel, selecting only on validation."""
    if (unit/'ri21_results.json').exists():
        return
    panels=torch.load(unit/'ri21_prepared.pt',weights_only=False)
    cfgs=[dict(id='tabm',kind='tabm',width=128,k=8,lr=.001,wd=.0001,loss='mse'),
          dict(id='mlp',kind='mlp',lr=.001,wd=.0001,loss='mse')]
    rows=[]
    for name,c in panels.items():
        for cfg in cfgs:
            out=unit/f'RI21_{name}_{cfg["id"]}'
            for rep in range(3):
                if stop.exists():
                    return
                runner.fit_candidate(c,cfg,out/f'r{rep}',62000+rep,500,stop)
            pred={role:[] for role in ['va','sc']}
            for rep in range(3):
                ck=torch.load(out/f'r{rep}'/'best.pt',weights_only=False,map_location='cpu')
                model=runner.make_model(c['x_fit'].shape[1],cfg).cuda()
                model.load_state_dict(ck['model'])
                model.eval()
                with torch.no_grad():
                    for role in pred:
                        p=torch.cat([runner.prediction(model,x.cuda(),cfg['kind']).mean(1)
                                     for x in c['x_'+role].split(256)]).cpu().numpy()
                        pred[role].append(p*c['sd']+c['mean'])
                del model
            p={role:np.mean(values,axis=0) for role,values in pred.items()}
            runner.atomic(p,out/'predictions.pt')
            rows.append(dict(model=f'RI21_{name}_{cfg["id"]}',val=metrics(p['va'],c,'va'),score=metrics(p['sc'],c,'sc')))
    write_json(rows,unit/'ri21_results.json')


def main():
    """Prepare on CPU now; consume GPU after the first registered neural queue completes."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    run=Path(args.run)
    manifest=dict(panels=['pooled2000','within2000','union2000'],max_missing=.10,
                  models=['TabM width128 k8 lr.001','MLP256/64 lr.001'],reps=3,epochs=500,
                  seed_base=62000,goal='within-cohort covariance reduces study-level confounding',
                  scoring='development only; no outer-test rows')
    mp=run/'ri21_manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise RuntimeError('RI21 manifest mismatch')
    write_json(manifest,mp)
    torch.set_num_threads(4)
    X=np.load(Path(os.environ['CS224W_DATA'])/'processed/train_common_betas.npy',mmap_mode='r')
    samples=pd.read_csv(Path(os.environ['CS224W_DATA'])/'processed/train_common_samples.tsv',sep='\t',index_col=0)
    folds=pd.read_csv(runner.ROOT/'results/splits/outer_folds.csv',index_col=0).loc[samples.index]
    with threadpool_limits(limits=4):
        while not (run/'STOP').exists():
            for unit in sorted(run.glob('s*_f*')):
                if (unit/'prepared.pt').exists():
                    prepare(unit,X,folds)
            original=json.loads((run/'manifest.json').read_text())
            complete=all((run/f's{u//5}_f{u%5}'/f'{cfg["id"]}_r{rep}'/'done.pt').exists()
                         for u in range(original['units']) for cfg in original['configs'] for rep in range(3))
            if complete:
                for unit in sorted(run.glob('s*_f*')):
                    train(unit,run/'STOP')
            time.sleep(10)


if __name__=='__main__':
    main()
