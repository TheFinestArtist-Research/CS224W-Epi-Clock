"""Verify paired PLE-Huber member loss, full resume and rotation publication guards."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri18d_robust_rotations_zr as robust
from verify_ri09d_parent_zr import same


def main():
    """Use synthetic data only, with actual official PLE-TabM optimization."""
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.10);torch.manual_seed(91)
    c=dict(x_fit=torch.randn(64,12),x_va=torch.randn(24,12),y_fit=torch.randn(64),
        mean=0.,sd=1.,age_va=np.full(24,30.),cohorts_va=np.repeat(['a','b'],12))
    bins=robust.embedding.embeddings.compute_bins(c['x_fit'],n_bins=16)
    cfg=dict(kind='tabm',embedding='ple8',width=128,k=8,lr=.001,wd=.0001,loss='huber')
    factory=robust.runner.make_model;loss_fn=robust.runner.nn.functional.huber_loss
    observed=[]
    def spy(pred,target,*args,**kwargs):
        """Require individual-member loss rather than loss of the ensemble mean."""
        assert pred.ndim==2 and pred.shape[1]==8 and target.shape==pred.shape
        assert kwargs['delta']==1.
        observed.append(tuple(pred.shape))
        return loss_fn(pred,target,*args,**kwargs)
    robust.runner.make_model=lambda n,cfg:robust.embedding.make_embedded(n,cfg,bins)
    robust.runner.nn.functional.huber_loss=spy
    try:
        with tempfile.TemporaryDirectory(prefix='ri18d-resume-') as directory:
            root=Path(directory);stop=root/'STOP'
            robust.runner.fit_candidate(c,cfg,root/'full',94,3,stop)
            event=robust.runner.event
            def interrupt(folder,**record):
                event(folder,**record)
                if record.get('epoch')==0:
                    stop.touch()
            robust.runner.event=interrupt
            try:
                robust.runner.fit_candidate(c,cfg,root/'resume',94,3,stop)
            finally:
                robust.runner.event=event
            assert not (root/'resume/done.pt').exists();stop.unlink()
            robust.runner.fit_candidate(c,cfg,root/'resume',94,3,stop)
            a=torch.load(root/'full/last.pt',weights_only=False,map_location='cpu')
            b=torch.load(root/'resume/last.pt',weights_only=False,map_location='cpu')
            assert same(a,b) and observed
            (root/'resume/best.pt').unlink();(root/'resume/done.pt').unlink()
            robust.runner.fit_candidate(c,cfg,root/'resume',94,3,stop)
            best=torch.load(root/'resume/best.pt',weights_only=True)
            assert best['epoch']==b['best_epoch'] and same(best['model'],b['best_model'])
            print('RI18D member-wise Huber/full-state resume/best reconstruction PASS',flush=True)
    finally:
        robust.runner.make_model=factory;robust.runner.nn.functional.huber_loss=loss_fn
    with tempfile.TemporaryDirectory(prefix='ri18d-aggregate-') as directory:
        root=Path(directory);unit=root/'s0_f0';unit.mkdir()
        target=np.array([.2,.6,1.1],dtype=np.float32)
        base=dict(rows={'sc':np.arange(3)},enet_va=target,enet_sc=target,
            age_va=robust.runner.horvath_inverse(target,robust.runner.ADULT_AGE),
            age_sc=robust.runner.horvath_inverse(target,robust.runner.ADULT_AGE),
            cohorts_va=np.array(['a','b','b']),cohorts_sc=np.array(['a','b','b']))
        original=robust.rotation
        def fake(unit,group,configs,stop):
            index=list(robust.ROTATION_VAL_GROUPS).index(group)
            return base,{r:target+.1*(index+1) for r in ['va','sc']}
        robust.rotation=fake
        try:
            robust.run_unit(unit,[],root/'STOP')
        finally:
            robust.rotation=original
        p=torch.load(unit/'ri18d_predictions.pt',weights_only=False)
        np.testing.assert_allclose(p['PLE_Huber'],target+.3,atol=1e-6)
        np.testing.assert_array_equal(p['PLE_Huber_rotation_mix'],target)
        print('RI18D transformed aggregation and exact EN-off endpoint PASS',flush=True)
    with tempfile.TemporaryDirectory(prefix='ri18d-lastfit-') as directory:
        root=Path(directory);unit=root/'s0_f0';unit.mkdir()
        robust.runner.atomic(c,unit/'prepared.pt')
        robust.runner.atomic(bins,unit/'ri18b_fit_bins.pt')
        fit=robust.runner.fit_candidate;calls=[]
        def incomplete(c,cfg,folder,seed,epochs,stop):
            calls.append(folder);folder.mkdir(parents=True,exist_ok=True)
            if len(calls)<6:
                (folder/'done.pt').touch()
        robust.runner.fit_candidate=incomplete
        try:
            assert robust.rotation(unit,0,[{'id':'a'},{'id':'b'}],root/'STOP') is None
        finally:
            robust.runner.fit_candidate=fit;robust.runner.make_model=factory
        assert len(calls)==6 and not (unit/'RI18D_rotation_0/selection.json').exists()
        print('RI18D final-fit interruption prevents incomplete publication PASS',flush=True)


if __name__=='__main__':
    main()
