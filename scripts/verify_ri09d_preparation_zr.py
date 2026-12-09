"""Verify held-row labels/features cannot select a crossfit parent's input map."""
import sys,tempfile
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).parent))
import ri09d_prepare_zr as preparation


def equal_fit(a,b):
    """Compare the full fitting dependency surface, not just selected CpG indices."""
    for key in ['x_fit','y_fit']:
        assert torch.equal(a[key],b[key]),key
    for key in ['cols','fill','center','scale']:
        np.testing.assert_array_equal(a[key],b[key])
    assert a['mean']==b['mean'] and a['sd']==b['sd'] and a['enet']==b['enet']


def main():
    """Use synthetic data only; no production labels or model scores are inspected."""
    torch.set_num_threads(2)
    rng=np.random.default_rng(72)
    X=rng.normal(size=(96,64)).astype(np.float32)
    X[:,63]=np.nan
    ages=40+5*X[:,0]-2*X[:,1]+rng.normal(0,.2,96)
    fit=np.arange(64)
    held=np.arange(64,96)
    with tempfile.TemporaryDirectory(prefix='ri09d-boundary-') as directory,threadpool_limits(limits=2):
        root=Path(directory)
        stop=root/'STOP'
        a=preparation.prepare_one(X,ages,fit,{'pred':held},root/'a',stop)
        changed=ages.copy()
        changed[held]=rng.uniform(1,1000,len(held))
        b=preparation.prepare_one(X,changed,fit,{'pred':held},root/'b',stop)
        equal_fit(a,b)
        assert torch.equal(a['x_pred'],b['x_pred'])
        assert 'age_pred' not in a and not a['target_labels_used_for_preparation']
        other=X.copy()
        other[held,:63]+=1000
        c=preparation.prepare_one(other,ages,fit,{'pred':held},root/'c',stop)
        equal_fit(a,c)
        assert not torch.equal(a['x_pred'],c['x_pred'])
        raw=X[np.ix_(fit,a['cols'])].astype(np.float64)
        raw=np.where(np.isfinite(raw),raw,a['fill'])
        np.testing.assert_allclose(((raw-a['center'])/a['scale']).astype(np.float32),a['x_fit'].numpy(),atol=1e-6)
        assert 63 not in a['cols']
        print('RI09D held labels/features excluded from support and fitting transforms PASS',flush=True)
        stop.touch()
        assert preparation.prepare_one(X,ages,fit,{'pred':held},root/'interrupted',stop) is None
        assert not (root/'interrupted'/'prepared.pt').exists()
        print('RI09D preparation interruption prevents partial-cache publication PASS',flush=True)
    cohorts=np.repeat(np.arange(12),8)
    donors=np.arange(96).astype(str)
    parts=preparation.make_folds('lso',cohorts,donors,3,seed=91000)
    covered=[]
    for part in range(3):
        train,held=np.flatnonzero(parts!=part),np.flatnonzero(parts==part)
        assert not np.intersect1d(cohorts[train],cohorts[held]).size
        assert not np.intersect1d(donors[train],donors[held]).size
        covered.extend(held)
    np.testing.assert_array_equal(np.sort(covered),np.arange(96))
    print('RI09D three-part whole-cohort exclusion and exact coverage PASS',flush=True)


if __name__=='__main__':
    main()
