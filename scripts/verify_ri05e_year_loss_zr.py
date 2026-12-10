"""Verify raw-year Huber arithmetic/gradients and actual CUDA checkpoint recovery."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri05e_year_loss_zr as study
from verify_ri09d_parent_zr import same

def main():
    f=torch.tensor([-2.,-.2,0.,.2,2.,1000.],dtype=torch.float64,requires_grad=True)
    expected_values=np.r_[study.runner.horvath_inverse(f.detach().numpy()[:-1],20),21020.]
    np.testing.assert_allclose(study.inverse_years(f).detach().numpy(),expected_values,rtol=1e-12,atol=1e-12)
    gradient=torch.autograd.grad(study.inverse_years(f).sum(),f)[0];expected=torch.where(f<=0,21*torch.exp(f.clamp_max(0)),torch.full_like(f,21))
    torch.testing.assert_close(gradient,expected);assert torch.isfinite(gradient).all()
    years=np.array([10.,20.,30.]);transformed=np.where(years<=20,np.log(years+1)-np.log(21),(years-20)/21)
    loss=study.year_loss(torch.tensor(transformed),torch.tensor([11.,24.,30.],dtype=torch.float64),torch.tensor([1.,2.,1.],dtype=torch.float64),0.,1.)
    assert abs(float(loss)-(0.5+15)/3)<1e-10
    np.testing.assert_allclose(study.cohort_weights(np.array(['a','b','b','b','b'])),[5/3,5/6,5/6,5/6,5/6],rtol=1e-6)
    q=torch.tensor([-.5,.5],dtype=torch.float64,requires_grad=True)
    assert torch.autograd.gradcheck(lambda p:study.year_loss(p,torch.tensor([14.,37.],dtype=torch.float64),torch.ones(2,dtype=torch.float64),.2,.7),(q,))
    print('Raw-year inverse/boundary gradients/nonoverflow/Huber delta3 hand calculation/fitting-only cohort weights PASS',flush=True)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.15);torch.manual_seed(53)
    c=dict(x_fit=torch.randn(70,12),age_fit=30+torch.randn(70)*3,weights=torch.tensor(study.cohort_weights(np.repeat(['a','b'],[20,50]))),mean=0.,sd=1.,x_va=torch.randn(24,12),age_va=np.full(24,30.),cohorts_va=np.repeat(['a','b'],12))
    positive=torch.tensor([[0,1,1,2],[1,0,2,1]]);negative=torch.tensor([[0,2],[2,0]]);graphs=dict(signed=(positive,negative),mlp=(positive,negative))
    with tempfile.TemporaryDirectory(prefix='ri05e-resume-') as directory:
        root=Path(directory);stop=root/'STOP'
        for arm in ['signed','mlp']:
            for weighted in [False,True]:
                cfg=dict(arm=arm,lr=.001,epochs=3,patience=15,weighted=weighted,input_sha256='synthetic');out=root/(arm+str(weighted));assert study.fit(c,cfg,graphs,out/'full',12,stop)
                expected=torch.load(out/'full/last.pt',weights_only=False,map_location='cpu')
                for epoch in [0,2]:
                    folder=out/('resume'+str(epoch));event=study.runner.event
                    def interrupt(folder,**record):
                        if record['epoch']==epoch:stop.touch()
                    study.runner.event=interrupt
                    try:assert not study.fit(c,cfg,graphs,folder,12,stop)
                    finally:study.runner.event=event
                    assert not (folder/'done.pt').exists();stop.unlink();assert study.fit(c,cfg,graphs,folder,12,stop)
                    actual=torch.load(folder/'last.pt',weights_only=False,map_location='cpu');assert same(expected,actual)
                    (folder/'best.pt').unlink();(folder/'done.pt').unlink();assert study.fit(c,cfg,graphs,folder,12,stop)
                    best=torch.load(folder/'best.pt',weights_only=True,map_location='cpu');assert same(best['model'],expected['best_model'])
                    try:study.fit(c,dict(cfg,input_sha256='wrong'),graphs,folder,12,stop)
                    except AssertionError:pass
                    else:raise AssertionError('Changed input accepted')
                print(arm+' weighted='+str(weighted)+' actual CUDA intermediate/final full-state resume and input guard PASS',flush=True)

if __name__=='__main__':main()
