"""Synthetic-only runtime/memory probe for a preregisterable RI-18B extension."""
import sys,json,time,argparse
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
import tabm
import rtdl_num_embeddings as embeddings


def main():
    """Measure three model sizes on synthetic inputs; do not read scoring outcomes."""
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    args=p.parse_args()
    run=Path(args.run)
    audits=json.loads((run/'integrity_audits.json').read_text())
    n=max(r['selected_features'] for r in audits)
    nfit=max(r['rows']['fit'] for r in audits)
    torch.set_num_threads(2)
    torch.manual_seed(92000)
    synthetic=torch.randn(nfit,n)
    bins=embeddings.compute_bins(synthetic,n_bins=16)
    x=synthetic[:128].cuda()
    y=torch.randn(128,device='cuda')
    results=[]
    for name,width,use_ple in [('plain128',128,False),('plain512',512,False),('ple8_128',128,True)]:
        torch.cuda.reset_peak_memory_stats()
        module=embeddings.PiecewiseLinearEmbeddings(bins,8,activation=False,version='B') if use_ple else None
        model=tabm.TabM.make(n_num_features=n,cat_cardinalities=None,d_out=1,n_blocks=2,
                           d_block=width,dropout=.2,k=8,num_embeddings=module).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        durations=[]
        for step in range(10):
            torch.cuda.synchronize()
            start=time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            pred=model(x).squeeze(-1)
            assert pred.shape==(128,8)
            loss=((pred-y[:,None])**2).mean()
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            if step>=3:
                durations.append(time.perf_counter()-start)
        seconds=sum(durations)/len(durations)
        report=dict(model=name,parameters=sum(p.numel() for p in model.parameters()),
                    step_seconds=seconds,peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9,
                    synthetic_n_features=n,synthetic_n_fit=nfit,
                    training_steps_only_cap500_minutes=seconds*((nfit+127)//128)*500/60,
                    scope='Synthetic training-step timing under shared GPU load; excludes validation, clipping, checkpoints, data preparation and CUDA context. Not accuracy or exclusive GPU-hours.')
        results.append(report)
        print(json.dumps(report),flush=True)
        del model,optimizer,module,pred,loss
        torch.cuda.empty_cache()
    (run/'ri18b_synthetic_benchmark.json').write_text(json.dumps(results,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
