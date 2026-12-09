"""Frozen-MLP crossfit-residual corrections with matched graph controls and MLP arm."""
import argparse,hashlib,json,random,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import write_json
from gnn_models import GNNClock,MLPClock
from graphs import CorrelationGraph,rewire_degree_preserving,random_graph_like


class Correction(nn.Module):
    """Train only a zero-output correction; no frozen-parent module is contained here."""
    def __init__(self,n,arm,edge):
        super().__init__()
        self.arm=arm
        self.clock=(MLPClock(n,hidden=(32,16),dropout=.2) if arm=='mlp' else
                    GNNClock(n,conv='gcn',hidden=16,num_layers=1,dropout=.2)).zero_output()
        self.register_buffer('edge',edge)
    def forward(self,x):
        """Return a correction directly in years, with coefficient one during training."""
        return self.clock(x) if self.arm=='mlp' else self.clock(x,self.edge)


def age_metrics(pred,age,cohorts):
    """Evaluate year predictions directly, without applying a second age transform."""
    error=np.asarray(pred,dtype=np.float64)-np.asarray(age,dtype=np.float64)
    return dict(cohort_mae=runner.cohort_mean_mae(error,cohorts),pooled_mae=float(np.abs(error).mean()))


def combine(parent,correction,weight):
    """The zero gate copies the complete frozen parent exactly."""
    return np.array(parent,copy=True) if weight==0 else parent+weight*correction


def select_gate(parent,correction,age,cohorts):
    """Use validation only and evaluate the off endpoint first for exact ties."""
    return min([0.,.25,.5,.75,1.],key=lambda w:age_metrics(combine(parent,correction,w),age,cohorts)['cohort_mae'])


def snapshot(state,folder):
    """Publish validation-best or fixed-control-final inference weights explicitly."""
    early=state['cfg']['early_stopping']
    weights=state['best_model'] if early else state['model']
    epoch=state['best_epoch'] if early else state['epoch']
    runner.atomic(dict(model={k:v.detach().cpu().clone() for k,v in weights.items()},
        cfg=state['cfg'],seed=state['seed'],epoch=epoch,
        role='validation_best_correction_years' if early else 'fixed_real_epoch_control'),folder/'best.pt')


def fit_correction(c,cfg,edge,folder,seed,stop,device='cuda'):
    """Resume complete state; only real/MLP arms may consult validation for stopping."""
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'done.pt').exists():
        done=torch.load(folder/'done.pt',weights_only=True)
        assert done['cfg']==cfg and done['seed']==seed
        if (folder/'best.pt').exists():
            return True
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    model=Correction(c['x_fit'].shape[1],cfg['arm'],edge).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    early=cfg['early_stopping']
    start,best,stale,best_epoch,best_model=0,float('inf'),0,-1,None
    state=None
    cp=folder/'last.pt'
    if cp.exists():
        state=torch.load(cp,weights_only=False,map_location='cpu')
        if state['cfg']!=cfg or state['seed']!=seed:
            raise RuntimeError('Correction checkpoint/config/input mismatch')
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        start,best,stale=state['epoch']+1,state['best'],state['stale']
        best_epoch,best_model=state['best_epoch'],state['best_model']
        torch.set_rng_state(state['torch_rng'])
        if str(device).startswith('cuda'):
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
    if start>=cfg['epochs'] or (early and stale>=40):
        snapshot(state,folder)
        runner.atomic(dict(cfg=cfg,seed=seed,epochs=start),folder/'done.pt')
        return True
    x=c['x_fit'].to(device);y=c['residual_years'].float().to(device)
    xv=c['x_va'].to(device) if early else None
    for epoch in range(start,cfg['epochs']):
        if stop.exists():
            return False
        model.train();losses=[]
        for rows in torch.randperm(len(x),device=device).split(128):
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.mse_loss(model(x[rows]),y[rows])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite correction loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),10.);opt.step()
            losses.append(float(loss.detach()))
        value=None
        if early:
            model.eval()
            with torch.no_grad():
                p=torch.cat([model(a) for a in xv.split(256)]).cpu().numpy()
            value=age_metrics(c['parent_va']+p,c['age_va'],c['cohorts_va'])['cohort_mae']
            if not np.isfinite(value):
                raise RuntimeError('Nonfinite correction validation metric')
            if value<best-1e-7:
                best,stale,best_epoch=value,0,epoch
                best_model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                stale+=1
        state=dict(model=model.state_dict(),optimizer=opt.state_dict(),cfg=cfg,seed=seed,epoch=epoch,
            best=best,stale=stale,best_epoch=best_epoch,best_model=best_model,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else [],
            numpy_rng=np.random.get_state(),python_rng=random.getstate())
        runner.atomic(state,cp)
        if early:
            snapshot(state,folder)
        runner.event(folder,unit=cfg.get('unit','synthetic'),arm=cfg['arm'],epoch=epoch,
            batch_mean_residual_mse_years=float(np.mean(losses)),validation_mae=value,
            stopping='validation' if early else 'fixed_real_epoch_count')
        if early and stale>=40:
            break
    if stop.exists():
        return False
    snapshot(state,folder)
    runner.atomic(dict(cfg=cfg,seed=seed,epochs=state['epoch']+1),folder/'done.pt')
    return True


def predict(c,arm,edge,folders):
    """Average three correction members in years without touching frozen parent weights."""
    members={r:[] for r in ['va','sc']}
    for folder in folders:
        saved=torch.load(folder/'best.pt',weights_only=True,map_location='cpu')
        model=Correction(c['x_fit'].shape[1],arm,edge).cuda()
        model.load_state_dict(saved['model']);model.eval()
        with torch.no_grad():
            for role in members:
                p=torch.cat([model(x.cuda()) for x in c['x_'+role].split(256)]).cpu().numpy()
                assert np.isfinite(p).all()
                members[role].append(p)
        del model
    return {r:np.mean(v,axis=0) for r,v in members.items()}


def parent_files(unit,marker):
    """Verify all full/crossfit parent snapshots remain the exact frozen files."""
    hashes={}
    for entry in marker['parents']:
        cache=unit/'RI09D'/entry['part']/'prepared.pt'
        assert hashlib.sha256(cache.read_bytes()).hexdigest()==entry['input_sha256'],'Frozen parent input map changed'
        for rep,expected in enumerate(entry['inference_sha256']):
            path=unit/'RI09D'/entry['part']/'models'/f'r{rep}'/'inference.pt'
            actual=hashlib.sha256(path.read_bytes()).hexdigest()
            assert actual==expected,'Frozen parent checkpoint changed'
            hashes[str(path.relative_to(unit))]=actual
    return hashes


def run_unit(unit,samples,stop):
    """Fit all five correction arms before reading fixed scoring ages or publishing results."""
    if (unit/'ri09d_results.json').exists() or not (unit/'ri09d_parent_complete.json').exists():
        return
    marker=json.loads((unit/'ri09d_parent_complete.json').read_text())
    before=parent_files(unit,marker)
    path=unit/'ri09d_parent_artifacts.pt';parent_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    parent=torch.load(path,weights_only=False)
    full_path=unit/'RI09D/full/prepared.pt';c=torch.load(full_path,weights_only=False)
    np.testing.assert_array_equal(parent['coverage'],np.ones(len(c['rows']['fit'])))
    fitting_age=samples.iloc[c['rows']['fit']]['Age'].to_numpy(dtype=np.float64)
    validation_age=samples.iloc[c['rows']['va']]['Age'].to_numpy(dtype=np.float64)
    np.testing.assert_array_equal(fitting_age-parent['oof_age'],parent['residual_years'])
    c=dict(c,residual_years=torch.tensor(parent['residual_years'],dtype=torch.float32),
        parent_va=parent['full']['va']['age'],age_va=validation_age)
    c['cohorts_va']=samples.iloc[c['rows']['va']]['cohort_for_ri09d'].to_numpy()
    graph_path=unit/'ri09d_correction_graphs.pt'
    if not graph_path.exists():
        real=CorrelationGraph(.45,10).fit(c['x_fit']).edge_index_
        graphs=dict(real=real,rewired=rewire_degree_preserving(real,c['x_fit'].shape[1],seed=811),
            er=random_graph_like(real,c['x_fit'].shape[1],seed=811),empty=torch.empty((2,0),dtype=torch.long))
        runner.install_once(graphs,graph_path)
    graphs=torch.load(graph_path,weights_only=True)
    parameter_counts={arm:sum(p.numel() for p in Correction(c['x_fit'].shape[1],arm,graphs['real'] if arm=='real' else graphs['empty']).parameters()) for arm in ['real','mlp']}
    assert parameter_counts['mlp']-parameter_counts['real']==257
    digest=hashlib.sha256(full_path.read_bytes()+path.read_bytes()+graph_path.read_bytes()+c['age_va'].tobytes()).hexdigest()
    seed,fold=[int(v[1:]) for v in unit.name.split('_')]
    real_epochs=[];real_gate=None;all_predictions={};selections=[]
    for arm in ['real','rewired','er','empty','mlp']:
        edge=graphs[arm] if arm!='mlp' else graphs['empty']
        folders=[]
        for rep in range(3):
            if stop.exists():
                return
            early=arm in ['real','mlp']
            cfg=dict(unit=unit.name,arm=arm,early_stopping=early,
                epochs=500 if early else real_epochs[rep],input_sha256=digest,loss_units='residual_years')
            folder=unit/f'RI09DC_{arm}_r{rep}'
            if not fit_correction(c,cfg,edge,folder,242000+(seed*5+fold)*100+rep,stop) or stop.exists():
                return
            folders.append(folder)
            if arm=='real':
                real_epochs.append(torch.load(folder/'best.pt',weights_only=True)['epoch']+1)
        p=predict(c,arm,edge,folders)
        if arm in ['real','mlp']:
            gate=select_gate(c['parent_va'],p['va'],c['age_va'],c['cohorts_va'])
            if arm=='real':
                real_gate=gate
        else:
            gate=real_gate
        selections.append(dict(arm=arm,gate=gate,epoch_scope='own validation' if arm in ['real','mlp'] else 'real per-rep epoch counts',
            gate_scope='own validation' if arm in ['real','mlp'] else 'inherited real gate'))
        all_predictions[arm]=p
    assert before==parent_files(unit,marker)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==parent_hash
    rows=[];exports={}
    # Scoring labels are consumed only after all training/epoch/gate choices above are frozen.
    score_rows=c['rows']['sc'];score_age=samples.iloc[score_rows]['Age'].to_numpy(dtype=np.float64)
    score_cohorts=samples.iloc[score_rows]['cohort_for_ri09d'].to_numpy()
    parent_sc=parent['full']['sc']['age']
    rows.append(dict(model='RI09D_parent',val=age_metrics(c['parent_va'],c['age_va'],c['cohorts_va']),
        score=age_metrics(parent_sc,score_age,score_cohorts)))
    for choice in selections:
        arm,gate=choice['arm'],choice['gate']
        p={r:combine(parent['full'][r]['age'],all_predictions[arm][r],gate) for r in ['va','sc']}
        if gate==0:
            for role in p:
                np.testing.assert_array_equal(p[role],parent['full'][role]['age'])
        name='RI10D_mlp' if arm=='mlp' else 'RI09D_'+arm
        rows.append(dict(model=name,weight=gate,selection=choice,
            val=age_metrics(p['va'],c['age_va'],c['cohorts_va']),score=age_metrics(p['sc'],score_age,score_cohorts)))
        exports[arm]=p
    runner.atomic(dict(corrections=all_predictions,combined=exports),unit/'ri09d_correction_predictions.pt')
    write_json(dict(selections=selections,real_epochs=real_epochs,parent_hashes=before,
        parent_artifacts_sha256=parent_hash,frozen_parent_preserved=True,
        input_features=c['x_fit'].shape[1],parameter_counts=parameter_counts,
        graph_directed_edges={arm:int(edge.shape[1]) for arm,edge in graphs.items()}),unit/'ri09d_correction_selection.json')
    write_json(rows,unit/'ri09d_results.json')
    print(unit.name+' frozen-parent correction/control unit complete',flush=True)


def main():
    """Register a fixed correction study and wait for completed parent GPU capacity."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--shards',type=int,default=2)
    parser.add_argument('--shard-index',type=int,default=0)
    parser.add_argument('--register-only',action='store_true')
    args=parser.parse_args()
    if args.shards<1 or not 0<=args.shard_index<args.shards:
        raise ValueError('Invalid correction shard')
    run=Path(args.run)
    manifest=dict(units=15,reps=3,neural_fits=225,arms=['real','rewired','er','empty','mlp'],
        gnn='GCN hidden16 one layer/dropout.2/zero_output',mlp='32/16/dropout.2/zero_output',
        graph='Fit-only absolute r>=.45 cap10; degree-preserved/ER/empty controls, seed811; empty retains self-loops',
        loss='MSE of raw-year crossfit residuals; coefficient one in training',lr=.001,wd=.0001,batch=128,clip=10,
        stopping='real/MLP own validation cohort MAE,500 epochs/patience40; graph controls inherit real epochs per seed',
        gates=[0.,.25,.5,.75,1.],control_gates='inherited real gate; MLP selects its own',
        seed='242000 + unit_index*100 + rep, paired graph arms',
        handoff='Per-shard replacement of a completed parent shard; at most three compute queues with current PLE/parent work',
        parent_manifest_sha256=hashlib.sha256((run/'ri09d_parent_manifest.json').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        checkpoint_helper_sha256=hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest(),
        exposure='Later internal development study; original/PLE/EN and partial rotation outcomes existed',
        scoring='All15 fixed internal units; no outer-test predictions, no inference from partial-family means')
    mp=run/'ri09d_correction_manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise RuntimeError('RI09D correction manifest mismatch')
    if not mp.exists():
        write_json(manifest,mp)
    if args.register_only:
        return
    torch.set_num_threads(2)
    samples=pd.read_csv(runner.ROOT.parent/'data/processed/train_common_samples.tsv',sep='\t',index_col=0)
    from data import study_groups
    samples['cohort_for_ri09d']=study_groups(samples)
    configured=False
    while not (run/'STOP').exists():
        ready=all((run/f's{u//5}_f{u%5}'/'ri09d_parent_complete.json').exists()
                  for u in range(15) if u%args.shards==args.shard_index)
        if ready:
            if not configured:
                torch.cuda.set_per_process_memory_fraction(.24);configured=True
            for u in range(15):
                if u%args.shards==args.shard_index:
                    run_unit(run/f's{u//5}_f{u%5}',samples,run/'STOP')
        time.sleep(10)


if __name__=='__main__':
    main()
