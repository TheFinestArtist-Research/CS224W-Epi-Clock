"""Audit development split isolation and export verified fitting-only preprocessors."""
import sys,os,json,argparse,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import write_json
from data import horvath_transform,donor_ids,study_groups
from config import ADULT_AGE


def verify(unit, X, samples, folds, donors, cohorts, cpgs):
    """Check all row identities and reconstruct selected inputs from fitting rows alone."""
    c=torch.load(unit/'prepared.pt',weights_only=False)
    seed,fold=[int(x[1:]) for x in unit.name.split('_')]
    outer=np.flatnonzero(folds[f'lso_s{seed}'].to_numpy()==fold)
    roles=['fit','va','sc']
    for i,role in enumerate(roles):
        rows=c['rows'][role]
        assert len(rows)==len(np.unique(rows))
        assert not np.intersect1d(rows,outer).size
        assert not np.intersect1d(cohorts[rows],cohorts[outer]).size
        assert not np.intersect1d(donors[rows].astype(str),donors[outer].astype(str)).size
        for other in roles[i+1:]:
            otherrows=c['rows'][other]
            assert not np.intersect1d(rows,otherrows).size
            assert not np.intersect1d(cohorts[rows],cohorts[otherrows]).size
            assert not np.intersect1d(donors[rows].astype(str),donors[otherrows].astype(str)).size
        if role!='fit':
            np.testing.assert_array_equal(c['age_'+role],samples['Age'].to_numpy()[rows])
            np.testing.assert_array_equal(c['cohorts_'+role],cohorts[rows])
    y=horvath_transform(samples['Age'].to_numpy()[c['rows']['fit']],ADULT_AGE)
    np.testing.assert_allclose(c['y_fit'].numpy(),y,rtol=1e-6,atol=1e-6)
    assert abs(float(y.mean())-c['mean'])<1e-10
    assert abs(float(y.std())-c['sd'])<1e-10
    cols=c['cols']
    raw=np.asarray(X[np.ix_(c['rows']['fit'],cols)],dtype=np.float64)
    fill=np.nanmean(raw,axis=0)
    imputed=np.where(np.isnan(raw),fill,raw)
    center=imputed.mean(0)
    scale=imputed.std(0)
    scale=np.where(scale==0,1.,scale)
    differences={}
    for role in roles:
        b=np.asarray(X[np.ix_(c['rows'][role],cols)],dtype=np.float64)
        reconstructed=((np.where(np.isnan(b),fill,b)-center)/scale).astype(np.float32)
        actual=c['x_'+role].numpy()
        np.testing.assert_allclose(reconstructed,actual,rtol=1e-5,atol=1e-5)
        differences[role]=float(np.max(np.abs(reconstructed-actual)))
    # Plain arrays and scalar values can be used without loading the optimizer/RNG checkpoint.
    artifact=unit/'preprocessing_verified.npz'
    tmp=artifact.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,cols=cols,cpgs=np.asarray(cpgs)[cols],fill=fill,center=center,
                            scale=scale,y_mean=c['mean'],y_sd=c['sd'],adult_age=ADULT_AGE)
    os.replace(tmp,artifact)
    report=dict(unit=unit.name,rows={r:len(c['rows'][r]) for r in roles},outer_rows_excluded=len(outer),
                donor_and_cohort_disjoint=True,selected_features=len(cols),
                preprocessing_max_abs_error=differences,
                artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
    write_json(report,unit/'integrity_audit.json')
    return report


def main():
    """Audit all currently prepared units without reading outer-test methylation values."""
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    args=p.parse_args()
    folder=Path(os.environ['CS224W_DATA'])/'processed'
    X=np.load(folder/'train_common_betas.npy',mmap_mode='r')
    samples=pd.read_csv(folder/'train_common_samples.tsv',sep='\t',index_col=0)
    cpgs=(folder/'train_common_cpgs.txt').read_text().split()
    folds=pd.read_csv(runner.ROOT/'results/splits/outer_folds.csv',index_col=0).loc[samples.index]
    donors,cohorts=donor_ids(samples),study_groups(samples)
    reports=[]
    for unit in sorted(Path(args.run).glob('s*_f*')):
        if (unit/'prepared.pt').exists():
            reports.append(verify(unit,X,samples,folds,donors,cohorts,cpgs))
            print(unit.name+' isolation and preprocessing PASS',flush=True)
    write_json(reports,Path(args.run)/'integrity_audits.json')


if __name__=='__main__':
    main()
