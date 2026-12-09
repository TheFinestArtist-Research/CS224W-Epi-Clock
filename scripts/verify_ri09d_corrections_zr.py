"""Verify zero gates, trainable corrections, frozen parents and complete-state recovery."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri09d_corrections_zr as correction
from verify_ri09d_parent_zr import same


class FixedOnly(dict):
    """A matched control cannot read validation inputs or labels while fitting."""
    def __getitem__(self,key):
        if key not in ['x_fit','residual_years']:
            raise AssertionError('Fixed control accessed validation: '+key)
        return super().__getitem__(key)


def main():
    """Exercise real/MLP selection and fixed-control paths using synthetic data only."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.10)
    torch.manual_seed(81)
    edge=torch.tensor([[0,1,1,2],[1,0,2,1]],dtype=torch.long)
    x=torch.randn(64,12,device='cuda')
    parent=correction.MLPClock(12).cuda().eval().requires_grad_(False)
    frozen={k:v.detach().clone() for k,v in parent.state_dict().items()}
    with torch.no_grad():
        p=30+parent(x)
    parameter_counts={}
    for arm in ['real','mlp']:
        branch=correction.Correction(12,arm,edge).cuda()
        parameter_counts[arm]=sum(v.numel() for v in branch.parameters())
        branch.train()
        initial=branch(x)
        assert torch.equal(initial,torch.zeros_like(initial))
        assert torch.equal(p+initial,p)
        opt=torch.optim.AdamW(branch.parameters(),lr=.001)
        target=2*x[:,0]-.7*x[:,1]+1
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            loss=(branch(x)-target).square().mean()
            loss.backward()
            if step==1:
                parameters=branch.clock.net[0].parameters() if arm=='mlp' else branch.clock.convs[0].parameters()
                assert any(v.grad is not None and torch.count_nonzero(v.grad) for v in parameters)
            opt.step()
        assert all(v.grad is None and not v.requires_grad for v in parent.parameters())
        assert all(torch.equal(v,parent.state_dict()[k]) for k,v in frozen.items())
        assert not set(map(id,parent.parameters())) & set(map(id,branch.parameters()))
    assert abs(parameter_counts['real']-parameter_counts['mlp'])==257
    base=np.array([20.,30.]);effect=np.array([1.,-2.])
    np.testing.assert_array_equal(correction.combine(base,effect,0),base)
    assert correction.select_gate(base,np.zeros(2),base,np.array(['a','b']))==0
    assert correction.age_metrics(base+effect,base,np.array(['a','b']))['pooled_mae']==1.5
    print('RI09D zero initial output/off gate, parent freeze, upstream learning and raw-year metric PASS',flush=True)
    print('Correction parameter counts '+str(parameter_counts),flush=True)
    c=dict(x_fit=x.cpu(),residual_years=target.cpu(),x_va=x[:24].cpu(),parent_va=p[:24].cpu().numpy(),
           age_va=(p[:24]+target[:24]).cpu().numpy(),cohorts_va=np.repeat(['a','b'],12))
    with tempfile.TemporaryDirectory(prefix='ri09d-correction-resume-') as directory:
        root=Path(directory);stop=root/'STOP'
        for arm,early in [('real',True),('mlp',True),('rewired',False)]:
            cache=c if early else FixedOnly(x_fit=c['x_fit'],residual_years=c['residual_years'])
            cfg=dict(arm=arm,early_stopping=early,epochs=3,input_sha256='synthetic',loss_units='residual_years')
            assert correction.fit_correction(cache,cfg,edge,root/(arm+'full'),93,stop)
            reference=torch.load(root/(arm+'full')/'last.pt',weights_only=False,map_location='cpu')
            event=correction.runner.event
            for boundary in [0,2]:
                folder=root/f'{arm}resume{boundary}'
                def interrupt(path,**record):
                    """Interrupt immediately after the checkpoint and derived snapshot are durable."""
                    event(path,**record)
                    if record['epoch']==boundary:
                        stop.touch()
                correction.runner.event=interrupt
                try:
                    assert not correction.fit_correction(cache,cfg,edge,folder,93,stop)
                finally:
                    correction.runner.event=event
                assert not (folder/'done.pt').exists()
                stop.unlink()
                assert correction.fit_correction(cache,cfg,edge,folder,93,stop)
                resumed=torch.load(folder/'last.pt',weights_only=False,map_location='cpu')
                assert same(reference,resumed)
                inference=torch.load(folder/'best.pt',weights_only=True)
                assert inference['role']==('validation_best_correction_years' if early else 'fixed_real_epoch_control')
                assert inference['epoch']==(resumed['best_epoch'] if early else 2)
                (folder/'best.pt').unlink()
                assert correction.fit_correction(cache,cfg,edge,folder,93,stop)
                restored=torch.load(folder/'best.pt',weights_only=True)
                assert same(inference,restored)
            print(arm+' correction intermediate/final full-state resume and inference reconstruction PASS',flush=True)


if __name__=='__main__':
    main()
