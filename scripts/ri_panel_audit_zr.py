"""Compare pooled pairwise-complete screening with the team's imputed-correlation rule."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys,json,argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from data import horvath_transform
from config import ADULT_AGE
from baseline_elasticnet import top_k
from ri_cpu_zr import write_json


def canonical_panel(X,rows,y):
    """Reproduce the original fit-only mean-imputed correlation ranking in CPU blocks."""
    corr=np.zeros(X.shape[1])
    missing=np.zeros(X.shape[1])
    variance_y=float(np.sum((y-y.mean())**2))
    for lo in range(0,X.shape[1],2048):
        hi=min(lo+2048,X.shape[1])
        b=np.asarray(X[np.ix_(rows,np.arange(lo,hi))],dtype=np.float64)
        obs=np.isfinite(b)
        a=np.where(obs,b,0.)
        n=obs.sum(0)
        sx=a.sum(0)
        sxx=(a*a).sum(0)
        mean=sx/n.clip(1)
        covariance=a.T@y-mean*(obs.T@y)
        variance_x=sxx-n*mean*mean
        with np.errstate(divide='ignore',invalid='ignore'):
            r=covariance/np.sqrt(variance_x*variance_y)
        r[~np.isfinite(r)|(variance_x<=1e-12*np.maximum(sxx,1e-300))]=0.
        corr[lo:hi]=r
        missing[lo:hi]=1.-n/len(rows)
    return top_k(missing,corr,2000,.10)


def main():
    """Audit all fixed unit panels using fitting rows only, without rescoring any model."""
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    args=p.parse_args()
    run=Path(args.run)
    folder=Path(os.environ['CS224W_DATA'])/'processed'
    X=np.load(folder/'train_common_betas.npy',mmap_mode='r')
    samples=pd.read_csv(folder/'train_common_samples.tsv',sep='\t',index_col=0)
    reports=[]
    with threadpool_limits(limits=2):
        for unit in sorted(run.glob('s*_f*')):
            base=torch.load(unit/'prepared.pt',weights_only=False)
            panels=torch.load(unit/'ri21_prepared.pt',weights_only=False)
            rows=base['rows']['fit']
            y=horvath_transform(samples['Age'].to_numpy()[rows],ADULT_AGE)
            canonical=canonical_panel(X,rows,y)
            current=panels['pooled2000']['cols']
            common=len(np.intersect1d(canonical,current))
            report=dict(unit=unit.name,canonical_features=len(canonical),pairwise_features=len(current),
                common=common,jaccard=common/len(np.union1d(canonical,current)),
                support_features_outside_canonical=len(np.setdiff1d(base['cols'],canonical)))
            np.save(unit/'canonical_mean_imputed_cols.npy',canonical)
            reports.append(report)
            print(json.dumps(report),flush=True)
    write_json(dict(definition='Existing RI21 pooled2000 uses pairwise-complete Pearson; canonical baseline uses fitting-mean-imputed correlation and full fitting-target variance.',
                    scientific_results_changed=False,units=reports),run/'panel_definition_audit.json')


if __name__=='__main__':
    main()
