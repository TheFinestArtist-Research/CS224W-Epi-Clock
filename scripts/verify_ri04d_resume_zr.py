"""Actual signed/MLP optimizer and RNG recovery at intermediate and final epochs."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri04d_train_zr as study
from verify_ri09d_parent_zr import same

def main():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.15);torch.manual_seed(51)
    c=dict(x_fit=torch.randn(70,12),y_fit=torch.randn(70),mean=0.,sd=1.,x_va=torch.randn(24,12),age_va=np.full(24,30.),cohorts_va=np.repeat(['a','b'],12))
    pos=torch.tensor([[0,1,1,2],[1,0,2,1]]);neg=torch.tensor([[0,2],[2,0]]);graphs=dict(signed=(pos,neg),mlp=(pos,neg))
    with tempfile.TemporaryDirectory(prefix='ri04d-resume-') as directory:
        root=Path(directory);stop=root/'STOP'
        for arm in ['signed','mlp']:
            cfg=dict(arm=arm,lr=.001,epochs=3,patience=15,input_sha256='synthetic');full=root/arm/'full';assert study.fit(c,cfg,graphs,full,12,stop)
            reference=torch.load(full/'last.pt',weights_only=False,map_location='cpu')
            for epoch in [0,2]:
                folder=root/arm/('resume'+str(epoch));event=study.runner.event
                def interrupt(folder,**record):
                    if record['epoch']==epoch:stop.touch()
                study.runner.event=interrupt
                try:assert not study.fit(c,cfg,graphs,folder,12,stop)
                finally:study.runner.event=event
                assert not (folder/'done.pt').exists();stop.unlink();assert study.fit(c,cfg,graphs,folder,12,stop)
                actual=torch.load(folder/'last.pt',weights_only=False,map_location='cpu');assert same(reference,actual)
                (folder/'best.pt').unlink();(folder/'done.pt').unlink();assert study.fit(c,cfg,graphs,folder,12,stop)
                best=torch.load(folder/'best.pt',weights_only=True,map_location='cpu');assert same(best['model'],reference['best_model']) and best['epoch']==reference['best_epoch']
                digest=study.sha(folder/'last.pt')
                try:study.fit(c,dict(cfg,input_sha256='wrong'),graphs,folder,12,stop)
                except AssertionError:pass
                else:raise AssertionError('Changed input accepted')
                assert study.sha(folder/'last.pt')==digest
            print(arm+' actual CUDA full-state intermediate/final resume, missing-snapshot reconstruction and input guard PASS',flush=True)

if __name__=='__main__':main()
