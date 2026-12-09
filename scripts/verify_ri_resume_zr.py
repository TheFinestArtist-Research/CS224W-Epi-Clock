"""Check exact epoch-boundary resume against uninterrupted CUDA training."""
import sys, tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent))
import ri_continuous_zr as runner


def main():
    """Compare final parameters after interruption and resume, for both architectures."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(12)
    c=dict(x_fit=torch.randn(64,12),x_va=torch.randn(24,12),y_fit=torch.randn(64),
           mean=0.,sd=1.,age_va=np.full(24,30.),cohorts_va=np.repeat(['a','b'],12))
    for kind in ['mlp','tabm']:
        cfg=dict(kind=kind,width=16,k=4,lr=.001,wd=.0001,loss='mse')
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
            repaired=torch.load(base/'resume'/'best.pt',weights_only=False)
            assert all(torch.equal(b['best_model'][k].cpu(),repaired['model'][k].cpu()) for k in b['best_model'])
            print(kind+' exact resume PASS',flush=True)


if __name__=='__main__':
    main()
