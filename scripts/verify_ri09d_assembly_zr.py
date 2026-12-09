"""Verify OOF row mapping, label-access order and incomplete-unit rejection."""
import sys,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri09d_parent_zr as parent
from data import horvath_transform
from config import ADULT_AGE


def main():
    """Use synthetic cached partitions and mock only already-tested neural fitting."""
    fits=[]
    predictions=[]
    ages=np.arange(16,dtype=np.float64)+30
    cohorts=np.repeat(np.arange(8),2)
    donors=np.arange(16).astype(str)
    class Samples:
        """Reject reading any ages before every parent prediction is finalized."""
        def __len__(self):
            return 16
        def __getitem__(self,key):
            assert key=='Age' and len(predictions)==4
            return pd.Series(ages)
    def create(root):
        unit=root/'s0_f0'
        unit.mkdir(parents=True)
        rows=dict(fit=np.arange(12),va=np.arange(12,14),sc=np.arange(14,16))
        parent.runner.atomic(dict(rows=rows),unit/'prepared.pt')
        (unit/'ri09d_prepared.json').write_text('{}')
        for index,name in enumerate(['cf0','cf1','cf2','full']):
            held=np.arange(index*4,(index+1)*4)[::-1] if index<3 else None
            roles={'fit':np.setdiff1d(rows['fit'],held),'pred':held} if index<3 else rows
            folder=unit/'RI09D'/name
            folder.mkdir(parents=True)
            parent.runner.atomic(dict(rows=roles,x_fit=torch.zeros(len(roles['fit']),6),
                target_labels_used_for_preparation=False),folder/'prepared.pt')
        return unit
    def fake_fit(c,cfg,folder,seed,stop,device='cuda'):
        """Check the production recipe is fixed before recording completed fits."""
        assert cfg['epochs']==100 and cfg['hidden']==[256,64] and cfg['lr']==.001
        fits.append((cfg['part'],seed))
        return True
    def fake_predict(c,cfg,folder,roles):
        """Return nonuniform held-row predictions in deliberately reversed row order."""
        predictions.append(cfg['part'])
        out={}
        for role in roles:
            age=10+c['rows'][role].astype(np.float64)
            out[role]=dict(age=age,transformed=horvath_transform(age,ADULT_AGE))
        return out,['synthetic']*3
    original_fit,original_predict=parent.fit_fixed,parent.predict_part
    parent.fit_fixed,parent.predict_part=fake_fit,fake_predict
    try:
        with tempfile.TemporaryDirectory(prefix='ri09d-assembly-') as directory:
            root=Path(directory)
            unit=create(root/'valid')
            parent.run_unit(unit,Samples(),cohorts,donors,root/'STOP')
            result=torch.load(unit/'ri09d_parent_artifacts.pt',weights_only=False)
            np.testing.assert_array_equal(result['oof_age'],10+np.arange(12))
            np.testing.assert_array_equal(result['residual_years'],np.full(12,20.))
            np.testing.assert_array_equal(result['coverage'],np.ones(12))
            assert len(fits)==12 and len(set(seed for _,seed in fits))==12
            assert (unit/'ri09d_parent_complete.json').exists()
            print('RI09D OOF mapping/coverage and post-prediction-only age access PASS',flush=True)
            fits.clear();predictions.clear()
            unit=create(root/'duplicate')
            path=unit/'RI09D/cf0/prepared.pt'
            c=torch.load(path,weights_only=False)
            c['rows']['pred'][0]=c['rows']['pred'][1]
            parent.runner.atomic(c,path)
            try:
                parent.run_unit(unit,Samples(),cohorts,donors,root/'STOP')
                raise RuntimeError('Duplicate held row accepted')
            except AssertionError:
                pass
            assert not (unit/'ri09d_parent_complete.json').exists()
            fits.clear();predictions.clear()
            unit=create(root/'lastfit')
            def incomplete(*args,**kwargs):
                """Interrupt the last required parent fit before aggregation."""
                fake_fit(*args,**kwargs)
                return len(fits)<12
            parent.fit_fixed=incomplete
            parent.run_unit(unit,Samples(),cohorts,donors,root/'STOP')
            assert not (unit/'ri09d_parent_artifacts.pt').exists()
            assert not (unit/'ri09d_parent_complete.json').exists()
            print('RI09D duplicate coverage and last-fit interruption guards PASS',flush=True)
    finally:
        parent.fit_fixed,parent.predict_part=original_fit,original_predict


if __name__=='__main__':
    main()
