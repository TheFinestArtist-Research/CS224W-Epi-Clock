"""Training-only inputs for a new frozen-MLP/cross-fitted-correction development study."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import write_json
from data import horvath_transform,study_groups,donor_ids
from splits import make_folds
from config import ADULT_AGE


def screen(X,rows,y,stop,chunk=2048):
    """Mean-imputed Pearson screening using fitting rows/targets exclusively."""
    p=X.shape[1]
    fill=np.empty(p)
    missing=np.empty(p)
    corr=np.zeros(p)
    yc=y-y.mean()
    yy=float(yc@yc)
    if yy<=0:
        raise RuntimeError('Constant fitting ages')
    for lo in range(0,p,chunk):
        if stop.exists():
            return None
        hi=min(p,lo+chunk)
        b=np.asarray(X[np.ix_(rows,np.arange(lo,hi))],dtype=np.float64)
        ok=np.isfinite(b)
        count=ok.sum(0)
        b=np.where(ok,b,0.)
        sums=b.sum(0)
        mean=sums/np.maximum(count,1)
        xx=np.maximum((b*b).sum(0)-sums*mean,0.)
        xy=b.T@yc-mean*(ok.T@yc)
        fill[lo:hi]=mean
        missing[lo:hi]=1-count/len(rows)
        corr[lo:hi]=np.where(xx>1e-10,xy/np.sqrt(np.maximum(xx*yy,1e-24)),0.)
    eligible=np.flatnonzero(missing<=.10)
    cols=np.sort(eligible[np.argsort(-np.abs(corr[eligible]),kind='stable')[:2000]])
    if not len(cols):
        raise RuntimeError('No fitting-eligible CpGs')
    return cols,fill[cols]


def design(X,rows,cols,fill,center=None,scale=None):
    """Gather selected columns directly; never read entire 180k-column rows."""
    b=np.asarray(X[np.ix_(rows,cols)],dtype=np.float64)
    b=np.where(np.isfinite(b),b,fill)
    if center is None:
        center=b.mean(0)
        scale=b.std(0)
        scale=np.where(scale>0,scale,1.)
    return ((b-center)/scale).astype(np.float32),center,scale


def prepare_one(X,ages,fit,targets,folder,stop):
    """No target-row age enters screening, EN support, imputation or scaling."""
    folder.mkdir(parents=True,exist_ok=True)
    cp=folder/'prepared.pt'
    if cp.exists():
        return torch.load(cp,weights_only=False)
    y=horvath_transform(ages[fit],ADULT_AGE).astype(np.float64)
    selected=screen(X,fit,y,stop)
    if selected is None:
        return None
    cols,fill=selected
    x,center,scale=design(X,fit,cols,fill)
    xd=np.asfortranarray(x,dtype=np.float64)
    covariance=(xd-xd.mean(0)).T@(y-y.mean())/len(y)
    alpha_max=float(np.max(np.abs(covariance))/.5)
    if alpha_max<=0:
        raise RuntimeError('Zero training-only alpha maximum')
    if stop.exists():
        return None
    model=ElasticNet(alpha=alpha_max*.01,l1_ratio=.5,max_iter=20000,tol=1e-5,
                     fit_intercept=True,selection='cyclic').fit(xd,y)
    support=np.flatnonzero(model.coef_!=0)
    if not len(support):
        raise RuntimeError('Empty fixed-penalty support; no unregistered fallback')
    c=dict(x_fit=torch.tensor(x[:,support]),y_fit=torch.tensor(y,dtype=torch.float32),
        mean=float(y.mean()),sd=float(y.std()),cols=cols[support],fill=fill[support],
        center=center[support],scale=scale[support],rows={'fit':np.asarray(fit)},
        enet=dict(alpha=float(model.alpha),alpha_fraction=.01,l1_ratio=.5,
            iterations=int(model.n_iter_),dual_gap=float(model.dual_gap_),
            iteration_cap_reached=bool(model.n_iter_>=20000)),
        target_labels_used_for_preparation=False)
    for role,rows in targets.items():
        assert not np.intersect1d(fit,rows).size
        c['rows'][role]=np.asarray(rows)
        c['x_'+role]=torch.tensor(design(X,rows,c['cols'],c['fill'],c['center'],c['scale'])[0])
    runner.install_once(c,cp)
    print(folder.parent.name+'/'+folder.name+' fit-only preparation complete',flush=True)
    return c


def prepare_unit(unit,X,samples,cohorts,donors,stop):
    """Build one full-fit parent and three strictly cohort-excluded parent input maps."""
    marker=unit/'ri09d_prepared.json'
    if marker.exists():
        return
    base=torch.load(unit/'prepared.pt',weights_only=False)
    fit=base['rows']['fit']
    ages=samples['Age'].to_numpy(dtype=np.float64)
    seed,fold=[int(v[1:]) for v in unit.name.split('_')]
    root=unit/'RI09D'
    root.mkdir(exist_ok=True)
    assignment_path=root/'crossfit_assignment.pt'
    if not assignment_path.exists():
        parts=make_folds('lso',cohorts[fit],donors[fit],3,seed=91000+(seed*5+fold))
        runner.install_once(dict(rows=fit,parts=parts),assignment_path)
    assignment=torch.load(assignment_path,weights_only=False)
    np.testing.assert_array_equal(assignment['rows'],fit)
    parts=assignment['parts']
    specifications=[('full',fit,{r:base['rows'][r] for r in ['va','sc']})]
    for part in range(3):
        train,held=fit[parts!=part],fit[parts==part]
        assert not np.intersect1d(cohorts[train],cohorts[held]).size
        assert not np.intersect1d(donors[train].astype(str),donors[held].astype(str)).size
        specifications.append((f'cf{part}',train,{'pred':held}))
    artifacts=[]
    for name,train,targets in specifications:
        if stop.exists():
            return
        c=prepare_one(X,ages,train,targets,root/name,stop)
        if c is None:
            return
        for role in ['va','sc']:
            if name!='full':
                assert not np.intersect1d(c['rows']['fit'],base['rows'][role]).size
        path=root/name/'prepared.pt'
        artifacts.append(dict(part=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            fitting_rows=len(train),targets={r:len(v) for r,v in targets.items()},features=len(c['cols'])))
    write_json(dict(unit=unit.name,prepared=artifacts,strict_cohort_crossfit=True,
        note='Fresh fit-only-support parent recipe; distinct from validation-selected-support RI02 parent'),marker)


def main():
    """Prepare CPU inputs continuously; no parent/correction model is trained here."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--register-only',action='store_true')
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--shard-index',type=int,default=0)
    args=parser.parse_args()
    if args.shards<1 or not 0<=args.shard_index<args.shards:
        raise ValueError('Invalid preparation shard')
    run=Path(args.run)
    manifest=dict(units=15,crossfit_parts=3,prepared_caches=60,screen_k=2000,max_missing=.10,
        support='Fitting-only fixed alpha_fraction .01 of alpha_max, l1_ratio .5; no validation targets',
        solver='sklearn cyclic, max_iter20000 tol1e-5; capped status retained',
        targets='Crossfit inputs contain no held-row ages; only fit ages enter preparation',
        role='Preparation for fresh frozen MLP recipe, not reuse of validation-selected-support RI02',
        exposure='Original and PLE/EN development outcomes and partial rotation outputs existed before registration',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_registry_sha256=hashlib.sha256((run/'input_hashes.json').read_bytes()).hexdigest())
    mp=run/'ri09d_preparation_manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise RuntimeError('RI09D preparation manifest mismatch')
    if not mp.exists():
        write_json(manifest,mp)
    if args.register_only:
        return
    torch.set_num_threads(2)
    data=runner.ROOT.parent/'data/processed'
    X=np.load(data/'train_common_betas.npy',mmap_mode='r')
    samples=pd.read_csv(data/'train_common_samples.tsv',sep='\t',index_col=0)
    cohorts,donors=study_groups(samples),donor_ids(samples)
    with threadpool_limits(limits=2):
        for u in range(15):
            if u%args.shards!=args.shard_index:
                continue
            prepare_unit(run/f's{u//5}_f{u%5}',X,samples,cohorts,donors,run/'STOP')
            if (run/'STOP').exists():
                return


if __name__=='__main__':
    main()
