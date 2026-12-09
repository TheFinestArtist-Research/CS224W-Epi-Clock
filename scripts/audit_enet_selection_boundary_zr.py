"""Demonstrate the integrated EN path fits on train rows but selects alpha on validation."""
import argparse,hashlib,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
import train_gnn
from ri_cpu_zr import write_json


def main():
    """Use only synthetic data and contrast validation targets with identical fitted paths."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    rng=np.random.default_rng(54)
    x=torch.tensor(rng.normal(size=(80,6)),dtype=torch.float32)
    xv=torch.tensor(rng.normal(size=(24,6)),dtype=torch.float32)
    y=(1.2*x[:,0]-.7*x[:,1]+torch.tensor(rng.normal(0,.1,80))).numpy()
    crossfit=np.arange(80)%5
    original=train_gnn.enet_path_multi
    snapshots=[]
    def capture(A,yt,masks,*args,**kwargs):
        """Record that every validation row is excluded from every fitted path."""
        assert torch.count_nonzero(masks[80:]).item()==0
        result=original(A,yt,masks,*args,**kwargs)
        snapshots.append((result[0].clone(),result[1].clone()))
        return result
    train_gnn.enet_path_multi=capture
    try:
        train_gnn.fit_enet(x,y,xv,np.zeros(24),crossfit,SimpleNamespace())
        coef,intercept=snapshots[0]
        prediction=xv@coef[-1].T+intercept[-1]
        first,_,a=train_gnn.fit_enet(x,y,xv,prediction[:,0].numpy(),crossfit,SimpleNamespace())
        last,_,b=train_gnn.fit_enet(x,y,xv,prediction[:,-1].numpy(),crossfit,SimpleNamespace())
    finally:
        train_gnn.enet_path_multi=original
    assert all(torch.equal(coef,c) and torch.equal(intercept,i) for c,i in snapshots)
    assert a['best_alpha_index']==0 and b['best_alpha_index']==prediction.shape[1]-1
    result=dict(synthetic_only=True,actual_outer_data_read=False,
        source_file='src/train_gnn.py',source_sha256=hashlib.sha256(Path(train_gnn.__file__).read_bytes()).hexdigest(),
        train_path_unchanged_under_validation_target_change=True,validation_fit_masks_all_zero=True,
        selected_alpha_indices=[a['best_alpha_index'],b['best_alpha_index']],
        selected_support_sizes=[int(torch.count_nonzero(first.coef_)),int(torch.count_nonzero(last.coef_))],
        actual_preparation=dict(screen='Top-2000 mean-imputed correlation fitted on fitting rows',
            imputation_scaling='Fitting rows only',enet_coefficients='Fitting rows only',
            enet_alpha='Minimum inner-validation transformed-age MSE over 40 alphas',
            random_parts='Training-row crossfit predictions, not alpha selection by random CV',
            support='Nonzero coefficients at validation-selected alpha; indirectly depends on validation labels',
            neural_selection='Same inner validation also selects checkpoints/LR/mixtures',
            scoring='Fixed scoring group remains excluded from fitting and selection'),
        limitation='Transform/isolation audits condition on the selected columns; they do not establish support selection independent of validation',
        consequence='Exploratory scoring remains separate, validation scores reflect repeated selection; crossfit residual parents must not use held-row labels for support/epoch selection')
    write_json(result,Path(args.run)/'preparation_selection_boundary_audit.json')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
