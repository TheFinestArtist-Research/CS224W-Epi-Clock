"""Audit available RI16 rotation isolation and reconstruct fitting-only transforms."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import write_json
from data import donor_ids,study_groups,horvath_transform
from config import ADULT_AGE


def verify(folder,X,samples,folds,donors,cohorts):
    """Verify a published immutable rotation cache without evaluating outer rows."""
    unit=folder.parent
    cp=folder/'prepared.pt'
    digest=hashlib.sha256(cp.read_bytes()).hexdigest()
    report=folder/'rotation_integrity_audit.json'
    if report.exists():
        old=json.loads(report.read_text())
        if old['cache_sha256']==digest:
            return old
    c=torch.load(cp,weights_only=False)
    base=torch.load(unit/'prepared.pt',weights_only=False)
    seed,fold=[int(v[1:]) for v in unit.name.split('_')]
    outer=np.flatnonzero(folds[f'lso_s{seed}'].to_numpy()==fold)
    roles=['fit','va','sc']
    np.testing.assert_array_equal(c['rows']['sc'],base['rows']['sc'])
    np.testing.assert_array_equal(np.sort(np.concatenate([c['rows'][r] for r in roles])),
                                  np.sort(np.concatenate([base['rows'][r] for r in roles])))
    for i,role in enumerate(roles):
        rows=c['rows'][role]
        assert len(rows)==len(np.unique(rows))
        for labels in [np.arange(len(samples)),cohorts,donors.astype(str)]:
            assert not np.intersect1d(labels[rows],labels[outer]).size
            for other in roles[i+1:]:
                assert not np.intersect1d(labels[rows],labels[c['rows'][other]]).size
        if role!='fit':
            np.testing.assert_array_equal(c['age_'+role],samples['Age'].to_numpy()[rows])
            np.testing.assert_array_equal(c['cohorts_'+role],cohorts[rows])
    y=horvath_transform(samples['Age'].to_numpy()[c['rows']['fit']],ADULT_AGE)
    np.testing.assert_allclose(c['y_fit'].numpy(),y,rtol=1e-6,atol=1e-6)
    assert abs(y.mean()-c['mean'])<1e-10 and abs(y.std()-c['sd'])<1e-10
    raw=np.asarray(X[np.ix_(c['rows']['fit'],c['cols'])],dtype=np.float64)
    fill=np.nanmean(raw,axis=0)
    imputed=np.where(np.isnan(raw),fill,raw)
    center=imputed.mean(0)
    scale=imputed.std(0)
    scale=np.where(scale==0,1.,scale)
    for key,value in [('fill',fill),('center',center),('scale',scale)]:
        np.testing.assert_allclose(np.asarray(c[key]),value,rtol=1e-5,atol=1e-6)
    errors={}
    for role in roles:
        b=np.asarray(X[np.ix_(c['rows'][role],c['cols'])],dtype=np.float64)
        reconstructed=((np.where(np.isnan(b),fill,b)-center)/scale).astype(np.float32)
        np.testing.assert_allclose(reconstructed,c['x_'+role].numpy(),rtol=1e-5,atol=1e-5)
        errors[role]=float(np.max(np.abs(reconstructed-c['x_'+role].numpy())))
    result=dict(unit=unit.name,rotation=int(c['validation_group']),cache_sha256=digest,
        rows={r:len(c['rows'][r]) for r in roles},selected_features=len(c['cols']),
        scoring_rows_identical=True,donor_cohort_outer_isolation=True,
        fitting_only_preprocessing_max_error=errors,
        limitation='Reconstructs selected-feature transforms, not full-panel feature ranking or EN fitting')
    write_json(result,report)
    print(unit.name+'/'+folder.name+' integrity PASS',flush=True)
    return result


def main():
    """Check available rotation inputs while supervised training continues."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    run=Path(args.run)
    data=runner.ROOT.parent/'data'/'processed'
    X=np.load(data/'train_common_betas.npy',mmap_mode='r')
    samples=pd.read_csv(data/'train_common_samples.tsv',sep='\t',index_col=0)
    folds=pd.read_csv(runner.ROOT/'results/splits/outer_folds.csv',index_col=0).loc[samples.index]
    donors,cohorts=donor_ids(samples),study_groups(samples)
    reports=[verify(cp.parent,X,samples,folds,donors,cohorts)
             for cp in sorted(run.glob('s*_f*/RI16_rotation_*/prepared.pt'))]
    write_json(dict(available_rotations=len(reports),expected_new_rotations=60,reports=reports),
               run/'ri16_integrity_audits.json')


if __name__=='__main__':
    main()
