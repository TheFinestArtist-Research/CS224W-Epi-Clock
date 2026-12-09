"""Verify fixed-epoch parents never consult targets and recover complete training state."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,tempfile,hashlib
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri09d_parent_zr as parent


class FittingOnly(dict):
    """Raise if a training path tries to request validation or target data."""
    def __getitem__(self,key):
        if key not in ['x_fit','y_fit','mean','sd']:
            raise AssertionError('Forbidden held-data training access: '+key)
        return super().__getitem__(key)


def same(a,b):
    """Check every optimizer/model/RNG field recursively, not just final loss."""
    if isinstance(a,torch.Tensor):
        return torch.equal(a,b)
    if isinstance(a,np.ndarray):
        return np.array_equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def main():
    """Compare fixed training and both intermediate/final-epoch interruption boundaries."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.10)
    torch.manual_seed(71)
    c=FittingOnly(x_fit=torch.randn(64,12),y_fit=torch.randn(64),mean=.3,sd=.8)
    cfg=dict(hidden=[32,16],dropout=.2,lr=.001,wd=.0001,batch=16,epochs=3,input_sha256='synthetic')
    with tempfile.TemporaryDirectory(prefix='ri09d-parent-resume-') as directory:
        root=Path(directory)
        stop=root/'STOP'
        assert parent.fit_fixed(c,cfg,root/'full',66,stop)
        reference=torch.load(root/'full/last.pt',weights_only=False,map_location='cpu')
        event=parent.runner.event
        for boundary in [0,2]:
            folder=root/f'resume{boundary}'
            def interrupt(path,**record):
                """Request interruption immediately after a durable epoch checkpoint."""
                event(path,**record)
                if record['epoch']==boundary:
                    stop.touch()
            parent.runner.event=interrupt
            try:
                assert not parent.fit_fixed(c,cfg,folder,66,stop)
            finally:
                parent.runner.event=event
            assert not (folder/'done.pt').exists()
            stop.unlink()
            assert parent.fit_fixed(c,cfg,folder,66,stop)
            state=torch.load(folder/'last.pt',weights_only=False,map_location='cpu')
            assert same(reference,state)
            saved=torch.load(folder/'inference.pt',weights_only=True)
            assert saved['role']=='fixed_epoch_final' and saved['epoch']==2
            assert all(torch.equal(v,saved['model'][k]) for k,v in state['model'].items())
            (folder/'inference.pt').unlink()
            assert parent.fit_fixed(c,cfg,folder,66,stop)
            assert (folder/'inference.pt').exists()
            altered=dict(cfg,input_sha256='different-input')
            try:
                parent.fit_fixed(c,altered,folder,66,stop)
                raise RuntimeError('Mismatched input fingerprint accepted')
            except AssertionError:
                pass
            print(f'RI09D parent epoch{boundary} full-state recovery/final snapshot/input guard PASS',flush=True)
        assert reference['epoch']==2
        print('RI09D fixed epoch budget and held-data access prohibition PASS',flush=True)
        folder=root/'ensemble'
        cfg100=dict(cfg,hidden=[256,64],epochs=100)
        cache=dict(x_fit=torch.randn(64,12),x_pred=torch.randn(24,12),mean=.3,sd=.8)
        before=[]
        for rep,bias in enumerate([-1.,0.,1.]):
            model=parent.MLPClock(12,hidden=(256,64),dropout=.2)
            for parameter in model.parameters():
                torch.nn.init.zeros_(parameter)
            torch.nn.init.constant_(model.skip.bias,bias)
            path=folder/'models'/f'r{rep}'/'inference.pt'
            path.parent.mkdir(parents=True)
            parent.runner.atomic(dict(model=model.state_dict(),cfg=cfg100,epoch=99),path)
            before.append(hashlib.sha256(path.read_bytes()).hexdigest())
        predictions,fingerprints=parent.predict_part(cache,cfg100,folder,['pred'])
        assert fingerprints==before
        expected_transformed=np.full(24,.3,dtype=np.float32)
        expected_age=parent.horvath_inverse(expected_transformed,parent.ADULT_AGE)
        np.testing.assert_allclose(predictions['pred']['transformed'],expected_transformed,atol=1e-6)
        np.testing.assert_allclose(predictions['pred']['age'],expected_age,atol=1e-6)
        naive=np.mean(parent.horvath_inverse(np.array([-.5,.3,1.1],dtype=np.float32),parent.ADULT_AGE))
        assert abs(float(expected_age[0])-float(naive))>.1
        print('RI09D frozen inference hashes and transformed-space ensemble order PASS',flush=True)


if __name__=='__main__':
    main()
