"""Separate PLE-TabM rotation extension reusing immutable RI16 fitting partitions."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
import ri18b_embeddings_zr as embedding_runner
from ri_cpu_zr import metrics,write_json
from final_push_common_ac import ROTATION_VAL_GROUPS


def fit_rotation(unit,group,configs,stop):
    """Fit PLE candidates on a published RI16 input cache, selecting within rotation."""
    cp=unit/f'RI16_rotation_{group}'/'prepared.pt'
    if not cp.exists():
        return None
    c=torch.load(cp,weights_only=False)
    folder=unit/f'RI16B_rotation_{group}'
    folder.mkdir(exist_ok=True)
    if (folder/'selection.json').exists() and (folder/'predictions.pt').exists():
        return c,torch.load(folder/'predictions.pt',weights_only=False)
    bins_path=folder/'fit_bins.pt'
    if not bins_path.exists():
        runner.install_once(embedding_runner.embeddings.compute_bins(c['x_fit'],n_bins=16),bins_path)
    bins=torch.load(bins_path,weights_only=True)
    runner.make_model=lambda n,cfg:embedding_runner.make_embedded(n,cfg,bins)
    seed,fold=[int(v[1:]) for v in unit.name.split('_')]
    rotation=list(ROTATION_VAL_GROUPS).index(group)
    for cfg in configs:
        for rep in range(3):
            if stop.exists():
                return None
            out=folder/f'{cfg["id"]}_r{rep}'
            runner.fit_candidate(c,cfg,out,82000+(seed*5+fold)*100+rotation*100000+rep,500,stop)
            if stop.exists() or not (out/'done.pt').exists():
                return None
    candidates=[]
    for cfg in configs:
        members={r:[] for r in ['va','sc']}
        for rep in range(3):
            saved=torch.load(folder/f'{cfg["id"]}_r{rep}'/'best.pt',weights_only=True,map_location='cpu')
            model=embedding_runner.make_embedded(c['x_fit'].shape[1],cfg,bins).cuda()
            model.load_state_dict(saved['model'])
            model.eval()
            with torch.no_grad():
                for role in members:
                    p=torch.cat([model(x.cuda()).squeeze(-1).mean(1)
                                 for x in c['x_'+role].split(256)]).cpu().numpy()
                    members[role].append(p*c['sd']+c['mean'])
            del model
        p={r:np.mean(v,axis=0) for r,v in members.items()}
        candidates.append((metrics(p['va'],c,'va')['cohort_mae'],cfg['id'],p))
    _,selected,p=min(candidates,key=lambda item:item[0])
    runner.atomic(p,folder/'predictions.pt')
    write_json(dict(selected=selected,validation_group=group),folder/'selection.json')
    return c,p


def run_unit(unit,configs,stop):
    """Average only score predictions; no ensemble validation on another member's fit."""
    if (unit/'ri16b_results.json').exists():
        return
    base=torch.load(unit/'prepared.pt',weights_only=False)
    original=torch.load(unit/'ri18b_predictions.pt',weights_only=False)['ple8']
    rotations=[(base,original)]
    for group in ROTATION_VAL_GROUPS[1:]:
        if stop.exists():
            return
        result=fit_rotation(unit,group,configs,stop)
        if result is None:
            return
        c,p=result
        np.testing.assert_array_equal(c['rows']['sc'],base['rows']['sc'])
        rotations.append((c,p))
    score={'PLE':[],'PLE_rotation_mix':[]}
    validation={k:[] for k in score}
    weights=[]
    for c,p in rotations:
        score['PLE'].append(p['sc'])
        validation['PLE'].append(metrics(p['va'],c,'va'))
        w=min(np.linspace(0,1,11),key=lambda w:metrics((1-w)*c['enet_va']+w*p['va'],c,'va')['cohort_mae'])
        score['PLE_rotation_mix'].append((1-w)*c['enet_sc']+w*p['sc'])
        validation['PLE_rotation_mix'].append(metrics((1-w)*c['enet_va']+w*p['va'],c,'va'))
        weights.append(dict(validation_group=c.get('validation_group',0),weight=float(w)))
    rows=[]
    final={}
    for name in score:
        p=np.mean(score[name],axis=0)
        final[name]=p
        rows.append(dict(model='RI16B_'+name,rotations=5,
            val={k:float(np.mean([v[k] for v in validation[name]])) for k in ['cohort_mae','pooled_mae']},
            val_scope='Mean separate own-rotation validation metrics; not validation of five-rotation ensemble',
            score=metrics(p,base,'sc')))
    rows.append(dict(model='RI16B_rotation0_PLE',rotations=1,
        val=metrics(original['va'],base,'va'),score=metrics(original['sc'],base,'sc')))
    runner.atomic(final,unit/'ri16b_predictions.pt')
    write_json(weights,unit/'ri16b_rotation_weights.json')
    write_json(rows,unit/'ri16b_results.json')


def main():
    """Register before fitting and consume available immutable rotation inputs."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--register-only',action='store_true')
    args=parser.parse_args()
    run=Path(args.run)
    configs=[dict(id=f'RI16B_PLE_{lr}',kind='tabm',embedding='ple8',width=128,k=8,
                  lr=lr,wd=.0001,loss='mse') for lr in [.001,.0003]]
    manifest=dict(configs=configs,validation_groups=list(ROTATION_VAL_GROUPS),scoring_group=1,
        units=15,reps=3,additional_fits=360,epochs=500,patience=40,batch=128,
        embedding='PLE8 version B activation False, 16 fit-only quantile bins; two blocks/dropout .2',
        input='Exact immutable RI16 per-rotation prepared caches; original RI18B PLE rotation reused',
        selection='Per-rotation validation cohort MAE selects LR and EN mix from 0:.1:1',
        aggregation='Mean transformed score predictions, never whole-ensemble validation on fitted rows',
        comparison='RI16B vs RI16 changes embedding and second-config k (8 vs 16), unequal capacity; not embedding-only causal contrast',
        exposure='Registered after full RI18B/RI21/RI01 development results and first four audited RI16 units; complete RI16 not available',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        trainer_sha256=hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest(),
        embedding_helper_sha256=hashlib.sha256(Path(embedding_runner.__file__).read_bytes()).hexdigest())
    mp=run/'ri16b_manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise RuntimeError('RI16B manifest mismatch')
    if not mp.exists():
        write_json(manifest,mp)
    if args.register_only:
        return
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.16)
    while not (run/'STOP').exists():
        for u in range(15):
            run_unit(run/f's{u//5}_f{u%5}',configs,run/'STOP')
        time.sleep(10)


if __name__=='__main__':
    main()
