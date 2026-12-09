"""Paired PLE-TabM Huber-loss extension on the completed RI16B rotation inputs."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
import ri18b_embeddings_zr as embedding
from ri_cpu_zr import metrics,write_json
from final_push_common_ac import ROTATION_VAL_GROUPS


def rotation(unit,group,configs,stop):
    """Keep MSE-control inputs/bins/seeds fixed and change only the training loss."""
    source=unit/'prepared.pt' if group==0 else unit/f'RI16_rotation_{group}'/'prepared.pt'
    bins_path=unit/'ri18b_fit_bins.pt' if group==0 else unit/f'RI16B_rotation_{group}'/'fit_bins.pt'
    c=torch.load(source,weights_only=False)
    folder=unit/f'RI18D_rotation_{group}';folder.mkdir(exist_ok=True)
    if (folder/'selection.json').exists() and (folder/'predictions.pt').exists():
        return c,torch.load(folder/'predictions.pt',weights_only=False)
    bins=torch.load(bins_path,weights_only=True)
    rebuilt=embedding.embeddings.compute_bins(c['x_fit'],n_bins=16)
    assert len(bins)==len(rebuilt) and all(torch.equal(a,b) for a,b in zip(bins,rebuilt))
    runner.make_model=lambda n,cfg:embedding.make_embedded(n,cfg,bins)
    seed,fold=[int(v[1:]) for v in unit.name.split('_')]
    index=list(ROTATION_VAL_GROUPS).index(group)
    for cfg in configs:
        for rep in range(3):
            if stop.exists():
                return None
            out=folder/f'{cfg["id"]}_r{rep}'
            runner.fit_candidate(c,cfg,out,82000+(seed*5+fold)*100+index*100000+rep,500,stop)
            if stop.exists() or not (out/'done.pt').exists():
                return None
    choices=[]
    for cfg in configs:
        members={r:[] for r in ['va','sc']}
        for rep in range(3):
            ck=torch.load(folder/f'{cfg["id"]}_r{rep}'/'best.pt',weights_only=True,map_location='cpu')
            model=embedding.make_embedded(c['x_fit'].shape[1],cfg,bins).cuda()
            model.load_state_dict(ck['model']);model.eval()
            with torch.no_grad():
                for role in members:
                    p=torch.cat([model(x.cuda()).squeeze(-1).mean(1) for x in c['x_'+role].split(256)]).cpu().numpy()
                    members[role].append(p*c['sd']+c['mean'])
            del model
        p={r:np.mean(v,axis=0) for r,v in members.items()}
        choices.append((metrics(p['va'],c,'va')['cohort_mae'],cfg['id'],p))
    _,selected,p=min(choices,key=lambda x:x[0])
    runner.atomic(p,folder/'predictions.pt')
    write_json(dict(selected=selected,group=group,input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        bins_sha256=hashlib.sha256(bins_path.read_bytes()).hexdigest(),fit_only_bins_recomputed=True),folder/'selection.json')
    return c,p


def run_unit(unit,configs,stop):
    """Average five score predictions; retain the original-rotation-only comparator."""
    if (unit/'ri18d_results.json').exists():
        return
    parts=[]
    for group in ROTATION_VAL_GROUPS:
        if stop.exists():
            return
        result=rotation(unit,group,configs,stop)
        if result is None:
            return
        parts.append(result)
    base,p0=parts[0]
    values={'PLE_Huber':[],'PLE_Huber_rotation_mix':[]}
    validation={k:[] for k in values};weights=[]
    for group,(c,p) in zip(ROTATION_VAL_GROUPS,parts):
        np.testing.assert_array_equal(c['rows']['sc'],base['rows']['sc'])
        values['PLE_Huber'].append(p['sc']);validation['PLE_Huber'].append(metrics(p['va'],c,'va'))
        w=min(np.linspace(0,1,11),key=lambda w:metrics((1-w)*c['enet_va']+w*p['va'],c,'va')['cohort_mae'])
        values['PLE_Huber_rotation_mix'].append((1-w)*c['enet_sc']+w*p['sc'])
        validation['PLE_Huber_rotation_mix'].append(metrics((1-w)*c['enet_va']+w*p['va'],c,'va'))
        weights.append(dict(validation_group=group,weight=float(w)))
    rows=[];exports={}
    for name,members in values.items():
        p=np.mean(members,axis=0);exports[name]=p
        rows.append(dict(model='RI18D_'+name,rotations=5,
            val={k:float(np.mean([v[k] for v in validation[name]])) for k in ['cohort_mae','pooled_mae']},
            val_scope='Mean separate own-rotation validation metrics; not validation of the final ensemble',
            score=metrics(p,base,'sc')))
    rows.append(dict(model='RI18D_rotation0_PLE_Huber',rotations=1,
        val=metrics(p0['va'],base,'va'),score=metrics(p0['sc'],base,'sc')))
    runner.atomic(exports,unit/'ri18d_predictions.pt')
    write_json(weights,unit/'ri18d_rotation_weights.json')
    write_json(rows,unit/'ri18d_results.json')


def main():
    """Register a loss-only paired extension, filling current and later released GPU slots."""
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    parser.add_argument('--shards',type=int,default=2);parser.add_argument('--shard-index',type=int,default=0)
    parser.add_argument('--wait-for-corrections',action='store_true');parser.add_argument('--register-only',action='store_true')
    args=parser.parse_args()
    if args.shards<1 or not 0<=args.shard_index<args.shards:
        raise ValueError('Invalid robust TabM shard')
    run=Path(args.run)
    configs=[dict(id=f'RI18D_Huber_{lr}',kind='tabm',embedding='ple8',width=128,k=8,lr=lr,wd=.0001,loss='huber') for lr in [.001,.0003]]
    manifest=dict(configs=configs,units=15,reps=3,rotations=list(ROTATION_VAL_GROUPS),neural_fits=450,
        epochs=500,patience=40,batch=128,loss='Individual-member Huber delta1 in normalized transformed-age units, not one year',
        paired_control='Same RI18B/RI16B PLE inputs, bins, widths, k, LR grid and seed formula; change MSE to Huber',
        selection='Own-rotation validation cohort-year MAE selects epoch/LR and optional EN gate0:.1:1',
        scoring='Fixed never-fitted scoring group; transformed means; no whole-ensemble validation claim',
        support_scope='Inherits legacy validation-selected EN support, fit-row transforms; selection-boundary audit applies',
        exposure='Registered after full RI16/earlier method outcomes and available RI16B outcomes; later exploratory combination',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        trainer_sha256=hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest(),
        embedding_sha256=hashlib.sha256(Path(embedding.__file__).read_bytes()).hexdigest(),
        control_manifest_sha256=hashlib.sha256((run/'ri16b_manifest.json').read_bytes()).hexdigest())
    mp=run/'ri18d_manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise RuntimeError('RI18D manifest mismatch')
    if not mp.exists():
        write_json(manifest,mp)
    if args.register_only:
        return
    torch.set_num_threads(2);configured=False
    while not (run/'STOP').exists():
        ready=all((run/f's{u//5}_f{u%5}'/'ri16b_results.json').exists() for u in range(15))
        if args.wait_for_corrections:
            ready=ready and all((run/f's{u//5}_f{u%5}'/'ri09d_results.json').exists() for u in range(15))
        if ready:
            if not configured:
                torch.cuda.set_per_process_memory_fraction(.16);configured=True
            for u in range(15):
                if u%args.shards==args.shard_index:
                    run_unit(run/f's{u//5}_f{u%5}',configs,run/'STOP')
        time.sleep(10)


if __name__=='__main__':
    main()
