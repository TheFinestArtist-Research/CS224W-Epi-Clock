"""Check exact epoch-boundary resume against uninterrupted CUDA training."""
import sys, tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_graph_zr import GraphClock
from ri18b_embeddings_zr import make_embedded
import rtdl_num_embeddings as embeddings


def main():
    """Compare final parameters after interruption and resume, for both architectures."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(12)
    c=dict(x_fit=torch.randn(64,12),x_va=torch.randn(24,12),y_fit=torch.randn(64),
           mean=0.,sd=1.,age_va=np.full(24,30.),cohorts_va=np.repeat(['a','b'],12))
    original_factory=runner.make_model
    for kind in ['mlp','tabm','gnn','ple']:
        runner.make_model=original_factory
        if kind=='gnn':
            edge=torch.tensor([[0,1,1,2],[1,0,2,1]],dtype=torch.long)
            runner.make_model=lambda n,cfg:GraphClock(n,edge)
        cfg=dict(kind=kind,width=16,k=4,lr=.001,wd=.0001,loss='mse')
        if kind=='ple':
            cfg.update(kind='tabm',k=8,embedding='ple8')
            bins=embeddings.compute_bins(c['x_fit'],n_bins=16)
            runner.make_model=lambda n,cfg:make_embedded(n,cfg,bins)
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            stop=base/'STOP'
            runner.fit_candidate(c,cfg,base/'full',10,3,stop)
            original=runner.event
            def interrupt(folder,**record):
                """Request an orderly interruption immediately after the first checkpoint."""
                original(folder,**record)
                if record.get('epoch')==0:
                    stop.touch()
            runner.event=interrupt
            runner.fit_candidate(c,cfg,base/'resume',10,3,stop)
            assert not (base/'resume'/'done.pt').exists()
            stop.unlink()
            runner.event=original
            runner.fit_candidate(c,cfg,base/'resume',10,3,stop)
            a=torch.load(base/'full'/'last.pt',weights_only=False)
            b=torch.load(base/'resume'/'last.pt',weights_only=False)
            assert all(torch.equal(a['model'][k],b['model'][k]) for k in a['model'])
            (base/'resume'/'done.pt').unlink()
            (base/'resume'/'best.pt').unlink()
            runner.fit_candidate(c,cfg,base/'resume',10,3,stop)
            assert (base/'resume'/'done.pt').exists()
            repaired=torch.load(base/'resume'/'best.pt',weights_only=True)
            assert all(torch.equal(b['best_model'][k].cpu(),repaired['model'][k].cpu()) for k in b['best_model'])
            assert repaired['epoch']==b['epoch']-b['stale']==b['best_epoch']
            print(kind+' exact resume PASS',flush=True)


if __name__=='__main__':
    main()
