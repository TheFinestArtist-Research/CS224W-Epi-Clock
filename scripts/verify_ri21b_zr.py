"""Actual 2000-feature PLE memory/resume smoke and interrupted-publication check."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri21b_ple_zr as study
from verify_ri09d_parent_zr import same

def main():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.20);torch.manual_seed(91)
    c=dict(x_fit=torch.randn(128,2000),x_va=torch.randn(24,2000),y_fit=torch.randn(128),mean=0.,sd=1.,age_va=np.full(24,30.),cohorts_va=np.repeat(['a','b'],12))
    bins=study.embeddings.compute_bins(c['x_fit'],n_bins=16);factory=study.runner.make_model;event=study.runner.event
    study.runner.make_model=lambda n,cfg:study.make_embedded(n,cfg,bins)
    try:
        with tempfile.TemporaryDirectory(prefix='ri21b-') as directory:
            root=Path(directory);stop=root/'STOP'
            study.runner.fit_candidate(c,study.CONFIG,root/'full',62000,2,stop)
            def interrupt(folder,**record):
                event(folder,**record)
                if record.get('epoch')==0:stop.touch()
            study.runner.event=interrupt
            try:study.runner.fit_candidate(c,study.CONFIG,root/'resume',62000,2,stop)
            finally:study.runner.event=event
            assert not (root/'resume/done.pt').exists();stop.unlink()
            study.runner.fit_candidate(c,study.CONFIG,root/'resume',62000,2,stop)
            a=torch.load(root/'full/last.pt',weights_only=False,map_location='cpu');b=torch.load(root/'resume/last.pt',weights_only=False,map_location='cpu');assert same(a,b)
            print('RI21B actual 2000-feature PLE full-state resume PASS; peak CUDA allocated bytes '+str(torch.cuda.max_memory_allocated()),flush=True)
        with tempfile.TemporaryDirectory(prefix='ri21b-incomplete-') as directory:
            root=Path(directory);unit=root/'s0_f0';unit.mkdir();study.runner.atomic({n:c for n in study.PANELS},unit/'ri21_prepared.pt')
            fit=study.runner.fit_candidate;calls=[]
            def incomplete(c,cfg,folder,seed,epochs,stop):
                calls.append(folder);folder.mkdir(parents=True,exist_ok=True)
                if len(calls)<3:(folder/'done.pt').touch()
            study.runner.fit_candidate=incomplete
            try:study.run_unit(unit,root/'STOP')
            finally:study.runner.fit_candidate=fit
            assert len(calls)==3 and not (unit/'ri21b_results.json').exists()
            print('RI21B incomplete final member prevents result publication PASS',flush=True)
    finally:study.runner.make_model=factory;study.runner.event=event

if __name__=='__main__':main()
