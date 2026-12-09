"""Fresh fixed-penalty linear parents on strict cohort-crossfit maps; CPU resumable."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,hashlib,json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import write_json
from data import study_groups,donor_ids

def age(f):return np.where(f<=0,21*np.exp(f)-1,21*f+20)
def transform(y):return np.where(y<=20,np.log(y+1)-np.log(21),(y-20)/21)

def fit(c,y,folder,stop,input_sha):
    folder.mkdir(parents=True,exist_ok=True);cp=folder/'last.pt'
    cfg=dict(alpha=c['enet']['alpha'],l1_ratio=.5,tol=1e-5,block=2000,cap=20000,input_sha256=input_sha)
    model=ElasticNet(alpha=cfg['alpha'],l1_ratio=.5,tol=1e-5,max_iter=2000,warm_start=True,selection='cyclic')
    iterations=0
    if cp.exists():
        state=torch.load(cp,weights_only=False,map_location='cpu');assert state['cfg']==cfg
        if state['terminal']:return state
        model.coef_=state['coef'].copy();model.intercept_=state['intercept'];iterations=state['iterations']
    x=np.asfortranarray(c['x_fit'].numpy(),dtype=float)
    while iterations<20000:
        if stop.exists():return None
        model.fit(x,y);iterations+=int(model.n_iter_);converged=model.n_iter_<2000
        state=dict(cfg=cfg,coef=model.coef_.copy(),intercept=float(model.intercept_),iterations=iterations,
            dual_gap=float(model.dual_gap_),converged=bool(converged),terminal=bool(converged or iterations>=20000))
        runner.atomic(state,cp);runner.event(folder,stage='fixed_linear_parent',iterations=iterations,dual_gap=state['dual_gap'],converged=state['converged'])
        if state['terminal']:return state

def unit_job(unit,ages,groups,donors,stop):
    if (unit/'ri11d_parent_complete.json').exists():return
    base=torch.load(unit/'prepared.pt',weights_only=False,map_location='cpu');fitrows=base['rows']['fit'];index={int(r):i for i,r in enumerate(fitrows)}
    oof=np.empty(len(fitrows));ooff=np.empty(len(fitrows));coverage=np.zeros(len(fitrows),int);records=[];full=None
    for part in ['cf0','cf1','cf2','full']:
        path=unit/'RI09D'/part/'prepared.pt';c=torch.load(path,weights_only=False,map_location='cpu');tr=c['rows']['fit']
        roles=['va','sc'] if part=='full' else ['pred'];folder=unit/'RI11D'/part
        state=fit(c,transform(ages[tr]),folder,stop,hashlib.sha256(path.read_bytes()).hexdigest())
        if state is None or stop.exists():return
        predictions={}
        for role in roles:
            rr=c['rows'][role]
            for labels in [np.arange(len(ages)),groups,donors]:assert not np.intersect1d(labels[tr],labels[rr]).size
            f=c['x_'+role].numpy().astype(float)@state['coef']+state['intercept'];predictions[role]=dict(transformed=f,age=age(f))
        runner.atomic(predictions,folder/'predictions.pt');records.append(dict(part=part,iterations=state['iterations'],converged=state['converged'],dual_gap=state['dual_gap']))
        if part=='full':full=predictions
        else:
            np.testing.assert_array_equal(np.sort(np.r_[tr,c['rows']['pred']]),np.sort(fitrows));pos=np.array([index[int(r)] for r in c['rows']['pred']]);coverage[pos]+=1
            oof[pos]=predictions['pred']['age'];ooff[pos]=predictions['pred']['transformed']
    np.testing.assert_array_equal(coverage,np.ones(len(fitrows)))
    runner.atomic(dict(rows=base['rows'],full=full,oof_age=oof,oof_transformed=ooff,coverage=coverage,residual_years=ages[fitrows]-oof),unit/'ri11d_parent_artifacts.pt')
    write_json(dict(unit=unit.name,parts=records,coverage_exactly_once=True),unit/'ri11d_parent_complete.json')
    print(unit.name+' strict-crossfit fixed linear parents complete',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--register-only',action='store_true');a=p.parse_args();run=Path(a.run)
    manifest=dict(units=15,parts=['cf0','cf1','cf2','full'],fits=60,
        recipe='Refit fixed EN alpha inherited from fit-only RI09D preparation on its selected support; raw transformed ages/f64 solver; distinct two-stage EN, not original 2000-feature parent',
        solver='Cyclic l1_ratio .5 tol1e-5; warm-start 2000-iteration blocks to cap20000, checkpoint every block, convergence/cap retained',
        selection='No validation labels select alpha, support, iterations or crossfit parent; no scoring metric is computed in this preparation',
        purpose='CPU preparation for frozen-linear-parent residual-correction comparisons RI11-D/RI12-D',
        exposure='Late exploratory registration after RI09D complete and earlier rotation results',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs={str(p.relative_to(run)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(run.glob('s*_f*/RI09D/*/prepared.pt'))})
    assert len(manifest['inputs'])==60;mp=run/'ri11d_parent_manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest
    else:write_json(manifest,mp)
    if a.register_only:return
    torch.set_num_threads(1);samples=pd.read_csv(runner.ROOT.parent/'data/processed/train_common_samples.tsv',sep='\t',index_col=0)
    ages=samples.Age.to_numpy(dtype=float);groups=study_groups(samples);donors=donor_ids(samples).astype(str)
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(unit_job,run/f's{i//5}_f{i%5}',ages,groups,donors,run/'STOP') for i in range(15)]
        for j in jobs:j.result()

if __name__=='__main__':main()
