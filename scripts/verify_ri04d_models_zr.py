"""Hand-calculated signed aggregation, gradient and real2000-node CUDA smoke checks."""
import sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
from ri04d_models_zr import relation_mean,SignedFactorClock,CompactMLPClock

def main():
    torch.set_num_threads(2)
    positive=torch.tensor([[0,1,1,2],[1,0,2,1]]);negative=torch.tensor([[0,2],[2,0]])
    h=torch.tensor([[[2.],[4.],[8.],[16.]]],requires_grad=True)
    np.testing.assert_array_equal(relation_mean(h,positive).detach().numpy().ravel(),[4.,5.,4.,0.])
    np.testing.assert_array_equal(relation_mean(h,negative).detach().numpy().ravel(),[8.,0.,2.,0.])
    empty=torch.empty((2,0),dtype=torch.long);assert torch.equal(relation_mean(h,empty),torch.zeros_like(h))
    torch.manual_seed(18);model=SignedFactorClock(4,positive,negative,rank=2,dropout=0.)
    x=torch.randn(8,4);initial=model(x);torch.testing.assert_close(initial,model.skip(x).squeeze(-1),rtol=0,atol=0)
    opt=torch.optim.AdamW(model.parameters(),lr=.01);target=torch.arange(8,dtype=torch.float32)
    for _ in range(3):
        opt.zero_grad();loss=(model(x)-target).square().mean();loss.backward();opt.step()
    for name in ['readout_nodes','readout_channels','positive_update.weight','negative_update.weight','node_identity']:
        grad=dict(model.named_parameters())[name].grad;assert grad is not None and float(grad.abs().sum())>0,name
    explicit=torch.einsum('nr,rh->nh',model.readout_nodes,model.readout_channels)
    assert torch.linalg.matrix_rank(explicit.detach())<=2
    off=SignedFactorClock(4,empty,empty,rank=2,dropout=0.);assert sum(p.numel() for p in off.parameters())==sum(p.numel() for p in model.parameters())
    # A hand-computed self update exists once; no neighbor or hidden self-loop is inserted.
    calls=[];handle=off.self_update.register_forward_hook(lambda *args:calls.append(1));off(x);handle.remove();assert calls==[1]
    print('RI04D signed relation means/isolates/no implicit loops/rank/initial skip/upstream gradients/empty parameter retention PASS',flush=True)
    torch.cuda.set_per_process_memory_fraction(.20);torch.manual_seed(20)
    n=2000;src=torch.arange(n).repeat_interleave(10);dst=(src+torch.arange(1,11).repeat(n))%n
    edge=torch.cat([torch.stack([src,dst]),torch.stack([dst,src])],dim=1)
    negmask=(torch.arange(edge.shape[1])%100)==0
    model=SignedFactorClock(n,edge[:,~negmask],edge[:,negmask]).cuda();x=torch.randn(64,n,device='cuda');y=torch.randn(64,device='cuda');opt=torch.optim.AdamW(model.parameters(),lr=.001)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    for _ in range(3):
        opt.zero_grad();loss=(model(x)-y).square().mean();assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    torch.cuda.synchronize();print('RI04D2000-node/40000-edge/batch64 CUDA smoke PASS '+str(dict(seconds_three_steps=time.perf_counter()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),gnn_parameters=sum(p.numel() for p in model.parameters()),mlp_parameters=sum(p.numel() for p in CompactMLPClock(n).parameters()))),flush=True)
    elapsed=[]
    for _ in range(10):
        torch.cuda.synchronize();start=time.perf_counter();opt.zero_grad();loss=(model(x)-y).square().mean();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();torch.cuda.synchronize();elapsed.append(time.perf_counter()-start)
    print('RI04D steady synthetic step seconds under concurrent current research load '+str(dict(median=float(np.median(elapsed)),minimum=min(elapsed),maximum=max(elapsed))),flush=True)

if __name__=='__main__':main()
