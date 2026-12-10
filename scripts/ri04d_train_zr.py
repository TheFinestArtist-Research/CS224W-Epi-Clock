"""Resumable compact signed-GNN and matched structural-control development study."""
import argparse,hashlib,json,random,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
import ri04d_models_zr as models
from ri_cpu_zr import write_json,metrics
from graphs import rewire_degree_preserving

ARMS=['signed','unsigned','signshuffle','rewired','empty','mlp']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def expand(pairs,negative):
    def both(e):return torch.cat([e,e.flip(0)],dim=1)
    return both(pairs[:,~negative]),both(pairs[:,negative])

def prepare_graph(unit):
    folder=unit/'RI04D_union2000';source=folder/'correlation_graph.pt';out=folder/'controls.pt'
    if out.exists():
        saved=torch.load(out,weights_only=False,map_location='cpu');assert saved['source_sha256']==sha(source)
        write_json(dict(passed=True,graph_sha256=sha(out),source_sha256=sha(source)),unit/'ri04d_graph_ready.json');return
    saved=torch.load(source,weights_only=False,map_location='cpu');edge=saved['edge_index'];mask=edge[0]<edge[1];pairs=edge[:,mask];negative=saved['edge_weight'][mask]<0
    empty=torch.empty((2,0),dtype=torch.long);generator=torch.Generator().manual_seed(811)
    shuffled=negative[torch.randperm(len(negative),generator=generator)]
    rewired=rewire_degree_preserving(edge,2000,seed=811);rewpairs=rewired[:,rewired[0]<rewired[1]]
    assert rewpairs.shape==pairs.shape
    torch.testing.assert_close(torch.bincount(rewired[0],minlength=2000),torch.bincount(edge[0],minlength=2000),rtol=0,atol=0)
    assigned=negative[torch.randperm(len(negative),generator=generator)]
    arms=dict(signed=expand(pairs,negative),unsigned=(edge,empty),signshuffle=expand(pairs,shuffled),rewired=expand(rewpairs,assigned),empty=(empty,empty),mlp=(empty,empty))
    for name,(positive,neg) in arms.items():
        for e in [positive,neg]:
            assert e.shape[0]==2 and not bool(torch.any(e[0]==e[1]))
            keys=e[0]*2000+e[1];assert len(torch.unique(keys))==len(keys)
            torch.testing.assert_close(torch.sort(keys).values,torch.sort(e[1]*2000+e[0]).values,rtol=0,atol=0)
        if name in ['signed','signshuffle','rewired']:assert neg.shape[1]==int(negative.sum())*2
    runner.install_once(dict(arms=arms,source_sha256=sha(source)),out)
    write_json(dict(passed=True,graph_sha256=sha(out),source_sha256=sha(source)),unit/'ri04d_graph_ready.json')
    print(unit.name+' signed/control graphs ready',flush=True)

def make_model(n,cfg,graphs):
    return models.CompactMLPClock(n) if cfg['arm']=='mlp' else models.SignedFactorClock(n,*graphs[cfg['arm']])

def publish(state,folder):
    runner.atomic(dict(model=state['best_model'],cfg=state['cfg'],seed=state['seed'],epoch=state['best_epoch'],role='validation_best'),folder/'best.pt')
    runner.atomic(dict(cfg=state['cfg'],seed=state['seed'],epochs=state['epoch']+1),folder/'done.pt')

def predict(model,x):
    model.eval()
    with torch.no_grad():return torch.cat([model(b.cuda()) for b in x.split(128)]).cpu().numpy()

def fit(c,cfg,graphs,folder,seed,stop):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'done.pt').exists() and (folder/'best.pt').exists():
        done=torch.load(folder/'done.pt',weights_only=True);assert done['cfg']==cfg and done['seed']==seed;return True
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    model=make_model(c['x_fit'].shape[1],cfg,graphs).cuda();opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.001)
    start=0;best=float('inf');stale=0;bestepoch=-1;bestmodel=None;state=None;cp=folder/'last.pt'
    if cp.exists():
        state=torch.load(cp,weights_only=False,map_location='cpu');assert state['cfg']==cfg and state['seed']==seed,'RI04D config/input mismatch'
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);start=state['epoch']+1;best=state['best'];stale=state['stale'];bestepoch=state['best_epoch'];bestmodel=state['best_model']
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
    if start>=cfg['epochs'] or stale>=cfg['patience']:publish(state,folder);return True
    x=c['x_fit'].cuda();y=((c['y_fit']-c['mean'])/c['sd']).cuda()
    for epoch in range(start,cfg['epochs']):
        if stop.exists():return False
        begin=time.perf_counter();model.train();losses=[]
        for rows in torch.randperm(len(x),device='cuda').split(64):
            opt.zero_grad(set_to_none=True);loss=nn.functional.mse_loss(model(x[rows]),y[rows]);assert torch.isfinite(loss),'Nonfinite RI04D loss';loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        transformed=predict(model,c['x_va'])*c['sd']+c['mean'];age=runner.horvath_inverse(transformed,runner.ADULT_AGE);value=runner.cohort_mean_mae(age-c['age_va'],c['cohorts_va']);assert np.isfinite(value)
        if value<best-1e-7:best=value;stale=0;bestepoch=epoch;bestmodel={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:stale+=1
        state=dict(model=model.state_dict(),optimizer=opt.state_dict(),cfg=cfg,seed=seed,epoch=epoch,best=best,stale=stale,best_epoch=bestepoch,best_model=bestmodel,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=np.random.get_state(),python_rng=random.getstate())
        runner.atomic(state,cp);runner.event(folder,epoch=epoch,batch_mean_training_mse=float(np.mean(losses)),validation_cohort_mae= value,best=best,stale=stale,seconds=time.perf_counter()-begin)
        if stale>=cfg['patience']:break
    if stop.exists():return False
    publish(state,folder);return True

def run_unit(unit,stop):
    if (unit/'ri04d_results.json').exists() or not (unit/'ri04d_graph_ready.json').exists():return
    path=unit/'ri21_prepared.pt';gp=unit/'RI04D_union2000/controls.pt';graphs=torch.load(gp,weights_only=False,map_location='cpu')['arms'];c=torch.load(path,weights_only=False,map_location='cpu')['union2000']
    expected=json.loads((unit.parent/'ri04d_manifest.json').read_text())['inputs'][unit.name]
    assert sha(path)==expected['cache'] and sha(unit/'RI04D_union2000/correlation_graph.pt')==expected['graph']
    assert json.loads((unit/'ri04d_graph_ready.json').read_text())['graph_sha256']==sha(gp)
    digest=hashlib.sha256(path.read_bytes()+gp.read_bytes()).hexdigest();u=int(unit.name.split('_')[0][1:])*5+int(unit.name.split('_')[1][1:]);configs=[]
    # Fit interface deliberately receives no scoring ages or scoring methylation.
    fitting={k:c[k] for k in ['x_fit','y_fit','mean','sd','x_va','age_va','cohorts_va']}
    for arm in ARMS:
        for lr in [.001,.0003]:
            cfg=dict(id=f'RI04D_{arm}_{lr}',arm=arm,lr=lr,epochs=100,patience=15,input_sha256=digest)
            configs.append(cfg)
            for rep in range(3):
                if stop.exists() or not fit(fitting,cfg,graphs,unit/cfg['id']/f'r{rep}',342000+u*100+rep,stop):return
    choices={};allpredictions={}
    for arm in ARMS:
        candidates=[]
        for cfg in [v for v in configs if v['arm']==arm]:
            values={r:[] for r in ['va','sc']}
            for rep in range(3):
                best=torch.load(unit/cfg['id']/f'r{rep}'/'best.pt',weights_only=True,map_location='cpu');assert best['cfg']==cfg
                model=make_model(c['x_fit'].shape[1],cfg,graphs).cuda();model.load_state_dict(best['model'])
                for role in values:values[role].append(predict(model,c['x_'+role])*c['sd']+c['mean'])
                del model
            p={r:np.mean(v,axis=0) for r,v in values.items()};candidates.append((metrics(p['va'],c,'va')['cohort_mae'],cfg['id'],p))
        _,selected,p=min(candidates,key=lambda a:a[0]);choices[arm]=selected;allpredictions[arm]=p
    if stop.exists():return
    rows=[dict(model='RI04D_'+arm,selected=choices[arm],val=metrics(p['va'],c,'va'),score=metrics(p['sc'],c,'sc')) for arm,p in allpredictions.items()]
    runner.atomic(allpredictions,unit/'ri04d_predictions.pt');write_json(choices,unit/'ri04d_selection.json');write_json(rows,unit/'ri04d_results.json');print(unit.name+' RI04D signed/control study complete',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--shards',type=int,default=2);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--prepare-only',action='store_true');p.add_argument('--register-only',action='store_true');p.add_argument('--train',action='store_true');a=p.parse_args();assert 0<=a.shard_index<a.shards;run=Path(a.run)
    manifest=dict(units=15,arms=ARMS,reps=3,neural_fits=540,lrs=[.001,.0003],epochs=100,patience=15,batch=64,clip=1.,wd=.001,loss='Normalized transformed-age MSE',panel='Exact RI21 union2000; adaptive late panel choice',seed='342000 + unit_index*100 + rep',model='hidden16/one signed relation-mean residual layer/node identity4/rank4/dropout.2/raw linear skip; MLP one hidden64/dropout.2/raw skip',controls='Own validation selection equal budgets; paired graph initialization, exact unweighted-degree rewiring and exact undirected sign counts, not per-sign degrees',exposure='Late exploratory implementation after prior full internal outcomes; no outer-test or benchmark predictions',source_sha256=sha(Path(__file__)),models_sha256=sha(Path(models.__file__)),checkpoint_helper_sha256=sha(Path(runner.__file__)),graph_helper_sha256=sha(Path(rewire_degree_preserving.__code__.co_filename)),inputs={f's{i//5}_f{i%5}':dict(cache=sha(run/f's{i//5}_f{i%5}'/'ri21_prepared.pt'),graph=sha(run/f's{i//5}_f{i%5}'/'RI04D_union2000/correlation_graph.pt')) for i in range(15)})
    mp=run/'ri04d_manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest,'RI04D manifest mismatch'
    else:write_json(manifest,mp)
    if a.register_only:return
    torch.set_num_threads(2)
    if a.prepare_only:
        for i in range(15):
            if (run/'STOP').exists():return
            if i%a.shards==a.shard_index:prepare_graph(run/f's{i//5}_f{i%5}')
        return
    torch.cuda.set_per_process_memory_fraction(.24)
    while not (run/'STOP').exists():
        for i in range(15):
            if i%a.shards==a.shard_index:run_unit(run/f's{i//5}_f{i%5}',run/'STOP')
        time.sleep(10)

if __name__=='__main__':main()
