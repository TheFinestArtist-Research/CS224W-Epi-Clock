"""RI05-E/RI06-E raw-year Huber and fitting-cohort-weighted Huber extensions."""
import argparse,hashlib,json,random,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).parent))
import ri04d_train_zr as core
from ri04d_train_zr import runner,make_model,predict,publish,sha
from ri_cpu_zr import metrics,write_json
from data import study_groups

def inverse_years(f):
    """Stable differentiable Horvath inverse: exponentiate only nonpositive values."""
    assert bool(torch.isfinite(f).all()),'Nonfinite transformed age'
    safe=torch.where(f<=0,f,torch.zeros_like(f))
    return torch.where(f<=0,21*torch.expm1(safe)+20,21*f+20)

def year_loss(pred,target,weights,mean,sd):
    values=nn.functional.huber_loss(inverse_years(pred*sd+mean),target,delta=3.,reduction='none')
    return (values*weights).mean()

def cohort_weights(groups):
    _,index,count=np.unique(groups,return_inverse=True,return_counts=True)
    values=1/np.sqrt(count[index]);return (values/values.mean()).astype(np.float32)

def fit(c,cfg,graphs,folder,seed,stop):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'done.pt').exists() and (folder/'best.pt').exists():
        done=torch.load(folder/'done.pt',weights_only=True);assert done['cfg']==cfg and done['seed']==seed;return True
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    model=make_model(c['x_fit'].shape[1],cfg,graphs).cuda();opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.001)
    start=0;best=float('inf');stale=0;bestepoch=-1;bestmodel=None;state=None;cp=folder/'last.pt'
    if cp.exists():
        state=torch.load(cp,weights_only=False,map_location='cpu');assert state['cfg']==cfg and state['seed']==seed,'Year-loss config/input mismatch'
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);start=state['epoch']+1;best=state['best'];stale=state['stale'];bestepoch=state['best_epoch'];bestmodel=state['best_model']
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
    if start>=cfg['epochs'] or stale>=cfg['patience']:publish(state,folder);return True
    x=c['x_fit'].cuda();y=c['age_fit'].cuda();weights=(c['weights'] if cfg['weighted'] else torch.ones_like(c['age_fit'])).cuda()
    for epoch in range(start,cfg['epochs']):
        if stop.exists():return False
        begin=time.perf_counter();model.train();losses=[]
        for rows in torch.randperm(len(x),device='cuda').split(64):
            opt.zero_grad(set_to_none=True);loss=year_loss(model(x[rows]),y[rows],weights[rows],c['mean'],c['sd']);assert torch.isfinite(loss),'Nonfinite year Huber loss';loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        transformed=predict(model,c['x_va'])*c['sd']+c['mean'];age=runner.horvath_inverse(transformed,runner.ADULT_AGE);value=runner.cohort_mean_mae(age-c['age_va'],c['cohorts_va']);assert np.isfinite(value)
        if value<best-1e-7:best=value;stale=0;bestepoch=epoch;bestmodel={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:stale+=1
        state=dict(model=model.state_dict(),optimizer=opt.state_dict(),cfg=cfg,seed=seed,epoch=epoch,best=best,stale=stale,best_epoch=bestepoch,best_model=bestmodel,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),python_rng=random.getstate())
        runner.atomic(state,cp);runner.event(folder,epoch=epoch,batch_mean_weighted_huber_years=float(np.mean(losses)),validation_cohort_mae=value,best=best,stale=stale,seconds=time.perf_counter()-begin)
        if stale>=cfg['patience']:break
    if stop.exists():return False
    publish(state,folder);return True

def run_unit(unit,samples,groups,stop):
    if (unit/'ri05e_results.json').exists():return
    path=unit/'ri21_prepared.pt';gp=unit/'RI04D_union2000/controls.pt';bundle=torch.load(gp,weights_only=False,map_location='cpu');graphs=bundle['arms'];c=torch.load(path,weights_only=False,map_location='cpu')['union2000']
    expected=json.loads((unit.parent/'ri05e_manifest.json').read_text())['inputs'][unit.name];assert sha(path)==expected['cache'] and sha(gp)==expected['controls']
    rows=c['rows']['fit'];age=samples.iloc[rows].Age.to_numpy(dtype=np.float32);weights=cohort_weights(groups[rows])
    fitting={k:c[k] for k in ['x_fit','mean','sd','x_va','age_va','cohorts_va']};fitting.update(age_fit=torch.tensor(age),weights=torch.tensor(weights))
    digest=hashlib.sha256(path.read_bytes()+gp.read_bytes()+age.tobytes()+weights.tobytes()).hexdigest();u=int(unit.name.split('_')[0][1:])*5+int(unit.name.split('_')[1][1:]);configs=[]
    for family,weighted in [('RI05E',False),('RI06E',True)]:
        for arm in core.ARMS:
            for lr in [.001,.0003]:
                cfg=dict(id=f'{family}_{arm}_{lr}',family=family,arm=arm,lr=lr,epochs=100,patience=15,weighted=weighted,input_sha256=digest);configs.append(cfg)
                for rep in range(3):
                    if stop.exists() or not fit(fitting,cfg,graphs,unit/cfg['id']/f'r{rep}',342000+u*100+rep,stop):return
    selected={};exports={};choices=[]
    for family in ['RI05E','RI06E']:
        for arm in core.ARMS:
            candidates=[]
            for cfg in [v for v in configs if v['family']==family and v['arm']==arm]:
                members={r:[] for r in ['va','sc']}
                for rep in range(3):
                    best=torch.load(unit/cfg['id']/f'r{rep}'/'best.pt',weights_only=True,map_location='cpu');assert best['cfg']==cfg;model=make_model(c['x_fit'].shape[1],cfg,graphs).cuda();model.load_state_dict(best['model'])
                    for role in members:members[role].append(predict(model,c['x_'+role])*c['sd']+c['mean'])
                    del model
                p={r:np.mean(v,axis=0) for r,v in members.items()};candidates.append((metrics(p['va'],c,'va')['cohort_mae'],cfg['id'],p))
            _,chosen,p=min(candidates,key=lambda a:a[0]);name=family+'_'+arm;selected[name]=chosen;exports[name]=p;choices.append((name,chosen,p))
    if stop.exists():return
    results=[dict(model=name,selected=chosen,val=metrics(p['va'],c,'va'),score=metrics(p['sc'],c,'sc')) for name,chosen,p in choices]
    runner.atomic(exports,unit/'ri05e_predictions.pt');write_json(selected,unit/'ri05e_selection.json');write_json(results,unit/'ri05e_results.json');print(unit.name+' raw-year Huber/cohort-weighted study complete',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--shards',type=int,default=2);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--register-only',action='store_true');a=p.parse_args();assert 0<=a.shard_index<a.shards;run=Path(a.run)
    samplepath=runner.ROOT.parent/'data/processed/train_common_samples.tsv'
    manifest=dict(units=15,families=['RI05E','RI06E'],arms=core.ARMS,reps=3,neural_fits=1080,lrs=[.001,.0003],epochs=100,patience=15,batch=64,wd=.001,clip=1.,
        loss='Differentiable inverse Horvath prediction -> raw-age Huber delta3 years; target raw fitting ages float32',
        weights='RI05E all ones; RI06E 1/sqrt(fitting merged-cohort count), normalized fitting mean1; evaluation weights unchanged',
        paired='Exact RI04D input panels, graph/control bundles, model architectures, seeds and validation choices; new loss recipes, no modification of active RI04D trainer',
        seed='342000 + unit_index*100 + rep',exposure='Late exploratory extension after prior full outcomes and ongoing RI04D fits; RI04D scoring outputs may already exist at registration; no RI05E/RI06E outcomes yet',
        scoring='All15 fixed internal units; scores read after all unit training and LR choices. No external-test or benchmark predictions',
        source_sha256=sha(Path(__file__)),core_sha256=sha(Path(core.__file__)),models_sha256=sha(Path(core.models.__file__)),checkpoint_helper_sha256=sha(Path(runner.__file__)),samples_sha256=sha(samplepath),
        inputs={f's{i//5}_f{i%5}':dict(cache=sha(run/f's{i//5}_f{i%5}'/'ri21_prepared.pt'),controls=sha(run/f's{i//5}_f{i%5}'/'RI04D_union2000/controls.pt')) for i in range(15)})
    mp=run/'ri05e_manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest,'Year-loss manifest mismatch'
    else:write_json(manifest,mp)
    if a.register_only:return
    torch.set_num_threads(2);samples=pd.read_csv(samplepath,sep='\t',index_col=0);groups=study_groups(samples);configured=False
    while not (run/'STOP').exists():
        ready=all((run/f's{i//5}_f{i%5}'/'ri04d_results.json').exists() for i in range(15) if i%a.shards==a.shard_index)
        if ready:
            if not configured:torch.cuda.set_per_process_memory_fraction(.24);configured=True
            for i in range(15):
                if i%a.shards==a.shard_index:run_unit(run/f's{i//5}_f{i%5}',samples,groups,run/'STOP')
        time.sleep(10)

if __name__=='__main__':main()
