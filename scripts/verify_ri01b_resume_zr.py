"""Exercise solver-refinement recovery after checkpoint publication and before done."""
import sys,tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri01b_convergence_zr as extension


def main():
    """Compare interrupted and uninterrupted coefficients for both cohort weightings."""
    rng=np.random.default_rng(11)
    x=rng.normal(size=(100,20)).astype(np.float32)
    y=(x[:,0]+.3*x[:,1]+rng.normal(0,.1,100)).astype(np.float32)
    c=dict(x_fit=torch.tensor(x),y_fit=torch.tensor(y))
    groups=np.repeat(['a','b','c'],[50,30,20])
    expected={}
    for weighted in [False,True]:
        parent=dict(best_coef=torch.zeros(20,dtype=torch.float64),best_intercept=0.,
                    best_config=dict(alpha=.01,l1_ratio=.5),weighted=weighted)
        with tempfile.TemporaryDirectory(prefix='ri01b-resume-') as directory:
            root=Path(directory)
            a=extension.refine(c,groups,parent,root/'full',root/'STOP')
            expected[weighted]=a
            original=extension.runner.event
            def crash(*args,**kwargs):
                """Model an interruption after the atomic state is durable."""
                raise InterruptedError('synthetic checkpoint-boundary interruption')
            extension.runner.event=crash
            try:
                extension.refine(c,groups,parent,root/'resume',root/'STOP')
                raise AssertionError('interruption was not triggered')
            except InterruptedError:
                pass
            finally:
                extension.runner.event=original
            b=extension.refine(c,groups,parent,root/'resume',root/'STOP')
            assert torch.equal(a['coef'],b['coef']) and a['intercept']==b['intercept']
            assert a['dual_gap']==b['dual_gap'] and a['converged']==b['converged']
            assert (root/'resume'/'done.pt').exists()
            print(f'RI01B weighted={weighted} checkpoint-boundary recovery PASS',flush=True)


    with tempfile.TemporaryDirectory(prefix='ri01b-parallel-') as directory:
        root=Path(directory)
        def run(weighted):
            """Use an isolated solver and output folder for each cohort weighting."""
            parent=dict(best_coef=torch.zeros(20,dtype=torch.float64),best_intercept=0.,
                        best_config=dict(alpha=.01,l1_ratio=.5),weighted=weighted)
            return extension.refine(c,groups,parent,root/str(weighted),root/'STOP')
        with ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(run,[False,True]))
        for weighted,result in zip([False,True],results):
            assert torch.equal(expected[weighted]['coef'],result['coef'])
            assert expected[weighted]['intercept']==result['intercept']
            assert expected[weighted]['dual_gap']==result['dual_gap']
        print('RI01B parallel independent fits reproduce serial coefficients PASS',flush=True)


if __name__=='__main__':
    main()
