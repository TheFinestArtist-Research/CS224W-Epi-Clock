"""RI-16 five-cohort-rotation ensembles of TabM and Huber MLP; scoring group stays fixed."""
import sys,os,json,time,argparse,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import metrics,write_json
from final_push_common_ac import ROTATION_VAL_GROUPS


def prepare_rotation(unit,group,X,cpgs,samples,cohorts,donors,folds):
    """Refit all preprocessing on this rotation's fitting cohorts and keep scoring fixed."""
    folder=unit/f'RI16_rotation_{group}'
    folder.mkdir(exist_ok=True)
    cp=folder/'prepared.pt'
    if cp.exists():
        return torch.load(cp,weights_only=False)
    seed,fold=[int(v[1:]) for v in unit.name.split('_')]
    runner.event(folder,status='preparing',seed=seed,fold=fold,validation_group=group)
    prep,parts=runner.prepare_inner_unit(X,cpgs,samples,cohorts,donors,folds,seed,fold,
                                         val_group=group,device='cuda')
    original=torch.load(unit/'prepared.pt',weights_only=False)
    np.testing.assert_array_equal(parts['sc'],original['rows']['sc'])
    for left,right in [('fit','va'),('fit','sc'),('va','sc')]:
        assert not np.intersect1d(donors[parts[left]].astype(str),donors[parts[right]].astype(str)).size
    support=np.flatnonzero(prep.enet_predict.coef_.numpy()!=0)
    if not len(support):
        raise RuntimeError('Empty EN support in a new rotation')
    idx=torch.as_tensor(support,device=prep.A_tr.device,dtype=torch.long)
    c={f'x_{role}':a[:,idx].cpu() for role,a in [('fit',prep.A_tr),('va',prep.A_va),('sc',prep.A_t['sc'])]}
    c.update(y_fit=torch.tensor(prep.y_tr,dtype=torch.float32),mean=prep.y_mean,sd=prep.y_sd,
             age_va=parts['age_va'],age_sc=parts['age_sc'],cohorts_va=parts['cohorts_va'],
             cohorts_sc=parts['cohorts_sc'],rows={r:parts[r] for r in ['fit','va','sc']},
             cols=prep.cols[support],fill=prep.fill[support],center=prep.center[idx].cpu(),scale=prep.scale[idx].cpu(),
             enet_va=prep.base['va'],enet_sc=prep.base['sc'],validation_group=group)
    runner.install_once(c,cp)
    del prep,c
    torch.cuda.empty_cache()
    runner.event(folder,status='prepared',n_support=len(support))
    return torch.load(cp,weights_only=False)


def rotation_zero(unit):
    """Reuse the exact completed original TabM/Huber selections without new training."""
    c=torch.load(unit/'prepared.pt',weights_only=False)
    table=pd.read_csv(unit/'selected_predictions.csv')
    predictions={'EN':{r:c['enet_'+r] for r in ['va','sc']}}
    for name,parent in [('TabM','RI18'),('HuberMLP','RI05')]:
        predictions[name]={}
        for role in ['va','sc']:
            rows=table[(table['role']==role)&(table['model']==parent)]
            np.testing.assert_array_equal(rows['row'].to_numpy(),c['rows'][role])
            predictions[name][role]=rows['prediction_transformed'].to_numpy(dtype=np.float32)
    return c,predictions


def fit_rotation(unit,group,c,configs,stop):
    """Select each three-repetition neural clock on its own held-out rotation only."""
    folder=unit/f'RI16_rotation_{group}'
    export=folder/'selected_predictions.pt'
    if (folder/'selection.json').exists() and export.exists():
        return torch.load(export,weights_only=False)
    seed,fold=[int(v[1:]) for v in unit.name.split('_')]
    rotation=list(ROTATION_VAL_GROUPS).index(group)
    for cfg in configs:
        for rep in range(3):
            if stop.exists():
                return None
            out=folder/f'{cfg["id"]}_r{rep}'
            runner.fit_candidate(c,cfg,out,
                         42000+(seed*5+fold)*100+rotation*100000+rep,500,stop)
            if stop.exists() or not (out/'done.pt').exists():
                return None
    predictions={'EN':{r:c['enet_'+r] for r in ['va','sc']}}
    selections={}
    for family in ['TabM','HuberMLP']:
        candidates=[]
        for cfg in [x for x in configs if x['family']==family]:
            members={r:[] for r in ['va','sc']}
            for rep in range(3):
                ck=torch.load(folder/f'{cfg["id"]}_r{rep}'/'best.pt',weights_only=True,map_location='cpu')
                model=runner.make_model(c['x_fit'].shape[1],cfg).cuda()
                model.load_state_dict(ck['model'])
                model.eval()
                with torch.no_grad():
                    for role in members:
                        p=torch.cat([runner.prediction(model,x.cuda(),cfg['kind']).mean(1)
                                     for x in c['x_'+role].split(256)]).cpu().numpy()
                        members[role].append(p*c['sd']+c['mean'])
                del model
            p={r:np.mean(v,axis=0) for r,v in members.items()}
            candidates.append((metrics(p['va'],c,'va')['cohort_mae'],cfg['id'],p))
        _,choice,p=min(candidates,key=lambda item:item[0])
        predictions[family]=p
        selections[family]=choice
    runner.atomic(predictions,export)
    write_json(dict(selected=selections,validation_group=group),folder/'selection.json')
    return predictions


def run_unit(unit,configs,stop,X,cpgs,samples,cohorts,donors,folds):
    """Average five independent rotation clocks on the never-fitted scoring group."""
    if (unit/'ri16_results.json').exists():
        return
    base,p0=rotation_zero(unit)
    rotations=[(base,p0)]
    for group in ROTATION_VAL_GROUPS[1:]:
        if stop.exists():
            return
        c=prepare_rotation(unit,group,X,cpgs,samples,cohorts,donors,folds)
        pred=fit_rotation(unit,group,c,configs,stop)
        if pred is None:
            return
        rotations.append((c,pred))
    clocks={name:[] for name in ['EN','TabM','HuberMLP','TabM_rotation_mix','HuberMLP_rotation_mix','fixed_half','fixed_thirds']}
    validation={name:[] for name in clocks}
    weights=[]
    for c,pred in rotations:
        for name in ['EN','TabM','HuberMLP']:
            clocks[name].append(pred[name]['sc'])
            validation[name].append(metrics(pred[name]['va'],c,'va'))
        for family in ['TabM','HuberMLP']:
            w=min(np.linspace(0,1,11),key=lambda w:metrics((1-w)*pred['EN']['va']+w*pred[family]['va'],c,'va')['cohort_mae'])
            name=family+'_rotation_mix'
            clocks[name].append((1-w)*pred['EN']['sc']+w*pred[family]['sc'])
            validation[name].append(metrics((1-w)*pred['EN']['va']+w*pred[family]['va'],c,'va'))
            weights.append(dict(family=family,validation_group=c.get('validation_group',0),weight=float(w)))
        for name,names in [('fixed_half',['TabM','HuberMLP']),('fixed_thirds',['EN','TabM','HuberMLP'])]:
            clocks[name].append(np.mean([pred[n]['sc'] for n in names],axis=0))
            validation[name].append(metrics(np.mean([pred[n]['va'] for n in names],axis=0),c,'va'))
    rows=[]
    final={}
    for name,values in clocks.items():
        p=np.mean(values,axis=0)
        final[name]=p
        rows.append(dict(model='RI16_'+name,rotations=5,
            val={metric:float(np.mean([v[metric] for v in validation[name]])) for metric in ['cohort_mae','pooled_mae']},
            val_scope='Mean of separate out-of-fit rotation validation metrics; not validation of the five-rotation ensemble',
            score=metrics(p,base,'sc')))
    # A matching zero-extra-rotation mixture separates rotation from the Huber-parent choice.
    p=(p0['TabM']['sc']+p0['HuberMLP']['sc'])/2
    rows.append(dict(model='RI16_rotation0_huber_half',rotations=1,
        val=metrics((p0['TabM']['va']+p0['HuberMLP']['va'])/2,base,'va'),score=metrics(p,base,'sc')))
    runner.atomic(final,unit/'ri16_predictions.pt')
    write_json(weights,unit/'ri16_rotation_weights.json')
    write_json(rows,unit/'ri16_results.json')


def main():
    """Consume a stable GPU shard after graph completion; optionally wait for RI-21."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--shards',type=int,default=2)
    parser.add_argument('--shard-index',type=int,default=0)
    parser.add_argument('--wait-for-ri21',action='store_true')
    parser.add_argument('--register-only',action='store_true')
    args=parser.parse_args()
    if args.shards<1 or not 0<=args.shard_index<args.shards:
        raise ValueError('Invalid RI16 shard assignment')
    run=Path(args.run)
    configs=[dict(id=f'RI16_TabM_{lr}',family='TabM',kind='tabm',width=128,k=k,lr=lr,wd=.0001,loss='mse')
             for lr,k in [(.001,8),(.0003,16)]]
    configs += [dict(id=f'RI16_HuberMLP_{lr}',family='HuberMLP',kind='mlp',lr=lr,wd=.0001,loss='huber') for lr in [.001,.0003]]
    manifest=dict(configs=configs,validation_groups=list(ROTATION_VAL_GROUPS),scoring_group=1,
         units=15,reps=3,epochs=500,patience=40,batch=128,additional_fits=720,
         preprocessing='Rebuild selection, imputation, scaling and EN support on each rotation fitting set',
         selection='Each rotation selects its own configuration and blend using its own validation; no ensemble validation on cohorts fitted by other rotations',
         aggregation='Mean transformed-age predictions over five rotations; group 1 is excluded from every fitting set',
         exposure='Registered after complete initial NN/CPU and graph development results; exploratory follow-up',
         source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         trainer_sha256=hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest())
    mp=run/'ri16_manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise RuntimeError('RI16 manifest mismatch')
    if not mp.exists():
        write_json(manifest,mp)
    if args.register_only:
        print('RI16 scientific manifest registered.',flush=True)
        return
    torch.set_num_threads(2)
    folder=Path(os.environ['CS224W_DATA'])/'processed'
    X=np.load(folder/'train_common_betas.npy',mmap_mode='r')
    cpgs=(folder/'train_common_cpgs.txt').read_text().split()
    samples=pd.read_csv(folder/'train_common_samples.tsv',sep='\t',index_col=0)
    folds=pd.read_csv(runner.ROOT/'results/splits/outer_folds.csv',index_col=0).loc[samples.index]
    cohorts,donors=runner.study_groups(samples),runner.donor_ids(samples)
    np.testing.assert_array_equal(folds['cohort'].to_numpy(),cohorts)
    torch.cuda.set_per_process_memory_fraction(.23)
    while not (run/'STOP').exists():
        ready=all((run/f's{u//5}_f{u%5}'/'graph_results.json').exists() for u in range(15))
        if args.wait_for_ri21:
            ready=ready and all((run/f's{u//5}_f{u%5}'/'ri21_results.json').exists() for u in range(15))
        if ready:
            for u in range(15):
                if u%args.shards==args.shard_index:
                    run_unit(run/f's{u//5}_f{u%5}',configs,run/'STOP',X,cpgs,samples,cohorts,donors,folds)
        time.sleep(10)


if __name__=='__main__':
    main()
