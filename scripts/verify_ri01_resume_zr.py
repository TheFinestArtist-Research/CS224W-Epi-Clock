"""Verify exact ordinary and cohort-weighted ElasticNet path recovery."""
import sys,tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri01_enet_zr as ri01
from data import horvath_inverse
from config import ADULT_AGE


def main():
    """Compare saved coefficients after interruption, including weighted warm starts."""
    rng=np.random.default_rng(15)
    x=rng.normal(size=(80,12)).astype(np.float32)
    y=.2*x[:,0]+.1*x[:,1]+1.+rng.normal(0,.03,80)
    c=dict(x_fit=torch.tensor(x[:64]),y_fit=torch.tensor(y[:64],dtype=torch.float32),
           x_va=torch.tensor(x[64:]),age_va=horvath_inverse(y[64:],ADULT_AGE),
           cohorts_va=np.repeat(['a','b'],8))
    groups=np.repeat(['a','b','c'],[32,16,16])
    expected={}
    for weighted in [False,True]:
        with tempfile.TemporaryDirectory(prefix='ri-en-resume-') as tmp:
            root=Path(tmp)
            stop=root/'STOP'
            a=ri01.fit_path(c,groups,weighted,root/'full',stop,n_alphas=3)
            expected[weighted]=a
            original=ri01.runner.event
            def interrupt(folder,**record):
                """Stop immediately after an intermediate-alpha checkpoint."""
                original(folder,**record)
                if record.get('step')==1:
                    stop.touch()
            ri01.runner.event=interrupt
            assert ri01.fit_path(c,groups,weighted,root/'resume',stop,n_alphas=3) is None
            stop.unlink()
            ri01.runner.event=original
            b=ri01.fit_path(c,groups,weighted,root/'resume',stop,n_alphas=3)
            assert torch.equal(a['coef'],b['coef']) and torch.equal(a['best_coef'],b['best_coef'])
            assert a['best_config']==b['best_config'] and a['best']==b['best']
            (root/'resume'/'done.pt').unlink()
            ri01.fit_path(c,groups,weighted,root/'resume',stop,n_alphas=3)
            assert (root/'resume'/'done.pt').exists()
            print(f'ElasticNet weighted={weighted} exact path resume PASS',flush=True)
    with tempfile.TemporaryDirectory(prefix='ri-en-concurrent-') as tmp:
        root=Path(tmp)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures={w:pool.submit(ri01.fit_path,c,groups,w,root/str(w),root/'STOP',3) for w in [False,True]}
            for weighted,future in futures.items():
                result=future.result()
                assert torch.equal(expected[weighted]['best_coef'],result['best_coef'])
                assert expected[weighted]['best_config']==result['best_config']
        print('Concurrent independent ElasticNet paths match serial fits PASS',flush=True)


if __name__=='__main__':
    main()
