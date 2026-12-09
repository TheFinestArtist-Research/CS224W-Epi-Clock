"""Verify exact LightGBM block-checkpoint recovery on synthetic data."""
import sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri15_lightgbm_zr as ri15


def main():
    """Compare uninterrupted and interrupted blockwise stochastic boosting."""
    rng=np.random.default_rng(42)
    x=rng.normal(size=(160,12)).astype(np.float32)
    y=x[:,0]*.5+x[:,1]*.2+rng.normal(0,.05,160)
    c=dict(x_fit=torch.tensor(x[:120]),x_va=torch.tensor(x[120:]),
           y_fit=torch.tensor(y[:120],dtype=torch.float32),
           age_va=np.full(40,30.),cohorts_va=np.repeat(['a','b'],20))
    cfg=dict(id='test',leaves=7,lr=.1)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        stop=root/'STOP'
        ri15.fit(c,cfg,0,root/'full',stop,max_blocks=3)
        original=ri15.runner.event
        def interrupt(folder,**record):
            """Interrupt after one complete checkpoint."""
            original(folder,**record)
            if record.get('block')==0:
                stop.touch()
        ri15.runner.event=interrupt
        ri15.fit(c,cfg,0,root/'resume',stop,max_blocks=3)
        assert not (root/'resume'/'done.pt').exists()
        stop.unlink()
        ri15.runner.event=original
        ri15.fit(c,cfg,0,root/'resume',stop,max_blocks=3)
        a=torch.load(root/'full'/'last.pt',weights_only=True)
        b=torch.load(root/'resume'/'last.pt',weights_only=True)
        assert a['model']==b['model']
        assert a['best_model']==b['best_model']
        (root/'resume'/'done.pt').unlink()
        ri15.fit(c,cfg,0,root/'resume',stop,max_blocks=3)
        assert (root/'resume'/'done.pt').exists()
        print('LightGBM exact boosting-block resume PASS',flush=True)


if __name__=='__main__':
    main()
