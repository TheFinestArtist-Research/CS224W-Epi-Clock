"""CPU solver checkpoint recovery and warm-start serialization verification."""
import sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri11d_linear_parent_zr as study
from sklearn.linear_model import ElasticNet

def main():
    rng=np.random.default_rng(4);x=rng.normal(size=(64,12));y=x[:,0]*2+rng.normal(size=64)*.1
    c=dict(x_fit=torch.tensor(x,dtype=torch.float32),enet=dict(alpha=.01))
    with tempfile.TemporaryDirectory(prefix='ri11d-check-') as directory:
        root=Path(directory);stop=root/'STOP';stop.touch();assert study.fit(c,y,root/'stopped',stop,'test') is None;stop.unlink()
        expected=study.fit(c,y,root/'full',stop,'test');original=study.runner.event
        def interrupt(*args,**kwargs):raise InterruptedError('after durable solver block')
        study.runner.event=interrupt
        try:
            try:study.fit(c,y,root/'resume',stop,'test')
            except InterruptedError:pass
        finally:study.runner.event=original
        actual=study.fit(c,y,root/'resume',stop,'test');np.testing.assert_array_equal(actual['coef'],expected['coef']);assert actual['intercept']==expected['intercept']
        try:study.fit(c,y,root/'resume',stop,'wrong')
        except AssertionError:pass
        else:raise AssertionError('input digest mismatch accepted')
    a=ElasticNet(alpha=.01,max_iter=3,tol=1e-14,warm_start=True).fit(x,y)
    b=ElasticNet(alpha=.01,max_iter=3,tol=1e-14,warm_start=True);b.coef_=a.coef_.copy();b.intercept_=a.intercept_
    a.fit(x,y);b.fit(x,y);np.testing.assert_array_equal(a.coef_,b.coef_);assert a.intercept_==b.intercept_
    print('RI11D stopped-fit guard, committed-block recovery, input binding and actual sklearn warm-start serialization PASS',flush=True)

if __name__=='__main__':main()
