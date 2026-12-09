"""Independent conditional-input, frozen-parent and correction replay; no recipe tuning."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from gnn_models import MLPClock,GNNClock
from data import study_groups,donor_ids
from ri_cpu_zr import write_json

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def close(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-6,atol=2e-5)
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))

def metric(p,y,g):
    e=np.abs(np.asarray(p,dtype=float)-y)
    return dict(cohort_mae=float(np.mean([e[g==v].mean() for v in np.unique(g)])),pooled_mae=float(e.mean()))

def infer(model,x,edge=None):
    model.eval().requires_grad_(False)
    with torch.no_grad():
        return torch.cat([model(b.cuda()) if edge is None else model(b.cuda(),edge.cuda()) for b in x.split(256)]).cpu().numpy()

def verify(unit,X,ages,groups,donors):
    marker=json.loads((unit/'ri09d_parent_complete.json').read_text())
    selection=json.loads((unit/'ri09d_correction_selection.json').read_text())
    artifact=torch.load(unit/'ri09d_parent_artifacts.pt',weights_only=False,map_location='cpu')
    exports=torch.load(unit/'ri09d_correction_predictions.pt',weights_only=False,map_location='cpu')
    rows=json.loads((unit/'ri09d_results.json').read_text())
    base=torch.load(unit/'prepared.pt',weights_only=False,map_location='cpu')
    fit=base['rows']['fit']; index={int(r):i for i,r in enumerate(fit)}
    coverage=np.zeros(len(fit),int);oof=np.empty(len(fit));ooff=np.empty(len(fit),np.float32)
    files=[unit/p for p in ['prepared.pt','ri09d_parent_complete.json','ri09d_parent_artifacts.pt',
        'ri09d_correction_selection.json','ri09d_correction_graphs.pt','ri09d_correction_predictions.pt','ri09d_results.json']]
    maxdiff=0.;parent_hashes={}
    u=int(unit.name.split('_')[0][1:])*5+int(unit.name.split('_')[1][1:])
    for pi,part in enumerate(['cf0','cf1','cf2','full']):
        folder=unit/'RI09D'/part;path=folder/'prepared.pt';files.append(path)
        c=torch.load(path,weights_only=False,map_location='cpu');entry=next(v for v in marker['parents'] if v['part']==part)
        assert sha(path)==entry['input_sha256'] and c['target_labels_used_for_preparation'] is False
        tr=c['rows']['fit'];y=ages[tr]; yf=np.where(y<=20,np.log(y+1)-np.log(21),(y-20)/21)
        close(yf,c['y_fit'].numpy());assert abs(yf.mean()-c['mean'])<1e-10 and abs(yf.std()-c['sd'])<1e-10
        raw=np.asarray(X[np.ix_(tr,c['cols'])],dtype=float);raw=np.where(np.isfinite(raw),raw,c['fill'])
        close(raw.mean(0),c['center']);close(np.where(raw.std(0)>0,raw.std(0),1),c['scale'])
        roles=['va','sc'] if part=='full' else ['pred']
        for role in ['fit']+roles:
            rr=c['rows'][role];b=np.asarray(X[np.ix_(rr,c['cols'])],dtype=float)
            b=np.where(np.isfinite(b),b,c['fill']);close(((b-c['center'])/c['scale']).astype('float32'),c['x_'+role].numpy())
            if role!='fit':
                for labels in [np.arange(len(ages)),groups,donors]:
                    assert not np.intersect1d(labels[tr],labels[rr]).size
        values={r:[] for r in roles}
        for rep in range(3):
            f=folder/'models'/f'r{rep}';ip=f/'inference.pt';files += [ip,f/'last.pt',f/'done.pt']
            saved=torch.load(ip,weights_only=True,map_location='cpu');last=torch.load(f/'last.pt',weights_only=False,map_location='cpu');done=torch.load(f/'done.pt',weights_only=True,map_location='cpu')
            assert sha(ip)==entry['inference_sha256'][rep]
            parent_hashes[str(ip.relative_to(unit))]=sha(ip)
            assert saved['role']=='fixed_epoch_final' and saved['epoch']==last['epoch']==99 and done['epochs']==100
            assert saved['seed']==last['seed']==done['seed']==142000+u*1000+pi*100+rep
            cfg=saved['cfg'];assert cfg==last['cfg']==done['cfg'] and cfg['input_sha256']==sha(path)
            assert cfg['hidden']==[256,64] and cfg['epochs']==100 and cfg['lr']==.001 and cfg['dropout']==.2 and cfg['batch']==128 and cfg['wd']==.0001
            assert all(torch.equal(v,last['model'][k]) for k,v in saved['model'].items())
            model=MLPClock(len(c['cols']),hidden=(256,64),dropout=.2).cuda();model.load_state_dict(saved['model'])
            for role in roles: values[role].append(infer(model,c['x_'+role])*c['sd']+c['mean'])
            del model,last
        part_saved=torch.load(folder/'parent_predictions.pt',weights_only=False,map_location='cpu');files.append(folder/'parent_predictions.pt')
        for role in roles:
            f=np.mean(values[role],axis=0).astype(float);p=np.where(f<=0,21*np.exp(f)-1,21*f+20)
            maxdiff=max(maxdiff,close(f,part_saved[role]['transformed']),close(p,part_saved[role]['age']))
            if part=='full':
                np.testing.assert_array_equal(c['rows'][role],base['rows'][role]);close(p,artifact['full'][role]['age'])
            else:
                pos=np.array([index[int(r)] for r in c['rows']['pred']]);coverage[pos]+=1;oof[pos]=p;ooff[pos]=f
        if part!='full': np.testing.assert_array_equal(np.sort(np.r_[tr,c['rows']['pred']]),np.sort(fit))
    np.testing.assert_array_equal(coverage,np.ones(len(fit)));np.testing.assert_array_equal(artifact['coverage'],coverage)
    close(oof,artifact['oof_age']);close(ooff,artifact['oof_transformed']);close(ages[fit]-oof,artifact['residual_years'])
    assert parent_hashes==selection['parent_hashes'] and sha(unit/'ri09d_parent_artifacts.pt')==selection['parent_artifacts_sha256']
    assert selection['frozen_parent_preserved'] is True
    c=torch.load(unit/'RI09D/full/prepared.pt',weights_only=False,map_location='cpu');graphs=torch.load(unit/'ri09d_correction_graphs.pt',weights_only=True,map_location='cpu')
    digest=hashlib.sha256((unit/'RI09D/full/prepared.pt').read_bytes()+(unit/'ri09d_parent_artifacts.pt').read_bytes()+(unit/'ri09d_correction_graphs.pt').read_bytes()+ages[c['rows']['va']].tobytes()).hexdigest()
    choices={v['arm']:v for v in selection['selections']};gates={};realepochs=[]
    parent=artifact['full']
    for arm in ['real','rewired','er','empty','mlp']:
        edge=graphs[arm] if arm!='mlp' else graphs['empty'];pred={r:[] for r in ['va','sc']}
        for rep in range(3):
            folder=unit/f'RI09DC_{arm}_r{rep}';files += [folder/n for n in ['best.pt','last.pt','done.pt']]
            saved=torch.load(folder/'best.pt',weights_only=True,map_location='cpu');last=torch.load(folder/'last.pt',weights_only=False,map_location='cpu');done=torch.load(folder/'done.pt',weights_only=True,map_location='cpu')
            cfg=saved['cfg'];early=arm in ['real','mlp'];assert cfg==last['cfg']==done['cfg']
            assert cfg==dict(unit=unit.name,arm=arm,early_stopping=early,epochs=500 if early else realepochs[rep],input_sha256=digest,loss_units='residual_years')
            assert saved['seed']==last['seed']==done['seed']==242000+u*100+rep
            assert done['epochs']==last['epoch']+1
            reference=last['best_model'] if early else last['model']
            assert all(torch.equal(v,reference[k]) for k,v in saved['model'].items())
            assert saved['epoch']==(last['best_epoch'] if early else last['epoch'])
            if not early: assert done['epochs']==realepochs[rep]
            if arm=='real': realepochs.append(saved['epoch']+1)
            assert torch.equal(saved['model']['edge'],edge)
            model=(MLPClock(len(c['cols']),hidden=(32,16),dropout=.2) if arm=='mlp' else GNNClock(len(c['cols']),conv='gcn',hidden=16,num_layers=1,dropout=.2)).cuda()
            weights={k[len('clock.'):]:v for k,v in saved['model'].items() if k.startswith('clock.')};assert len(weights)+1==len(saved['model']);model.load_state_dict(weights)
            for role in pred: pred[role].append(infer(model,c['x_'+role],None if arm=='mlp' else edge))
            if early:
                value=metric(parent['va']['age']+pred['va'][-1],ages[c['rows']['va']],groups[c['rows']['va']])['cohort_mae'];assert abs(value-last['best'])<1e-4
            del model,last
        p={r:np.mean(v,axis=0) for r,v in pred.items()}
        candidates=[0.,.25,.5,.75,1.]
        gate=min(candidates,key=lambda w:metric(parent['va']['age']+w*p['va'],ages[c['rows']['va']],groups[c['rows']['va']])['cohort_mae']) if early else gates['real']
        assert gate==choices[arm]['gate'];gates[arm]=gate
        row=next(v for v in rows if v['model']==('RI10D_mlp' if arm=='mlp' else 'RI09D_'+arm))
        assert row['weight']==gate
        for role in p:
            maxdiff=max(maxdiff,close(p[role],exports['corrections'][arm][role]))
            combined=parent[role]['age'].copy() if gate==0 else parent[role]['age']+gate*p[role]
            close(combined,exports['combined'][arm][role])
            if gate==0: np.testing.assert_array_equal(exports['combined'][arm][role],parent[role]['age'])
            for k,v in metric(combined,ages[c['rows'][role]],groups[c['rows'][role]]).items(): assert abs(v-row['val' if role=='va' else 'score'][k])<1e-4
    assert realepochs==selection['real_epochs'] and len(rows)==6
    row=next(v for v in rows if v['model']=='RI09D_parent')
    for role in ['va','sc']:
        for k,v in metric(parent[role]['age'],ages[c['rows'][role]],groups[c['rows'][role]]).items(): assert abs(v-row['val' if role=='va' else 'score'][k])<1e-8
    fingerprints={str(p):sha(p) for p in files}
    result=dict(unit=unit.name,passed=True,parents_replayed=12,correction_members_replayed=15,max_prediction_difference=maxdiff,gates=gates,
        raw_selected_transforms_rebuilt=True,full_screen_ranking_rederived=False,cohort_donor_crossfit_coverage=True,frozen_parent_hashes_verified=True,files=fingerprints)
    write_json(result,unit/'ri09d_replay_audit.json');print(unit.name+' independent frozen-parent/correction replay PASS',flush=True)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();run=Path(a.run)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.10)
    data=runner.ROOT.parent/'data/processed';samples=pd.read_csv(data/'train_common_samples.tsv',sep='\t',index_col=0)
    X=np.load(data/'train_common_betas.npy',mmap_mode='r');ages=samples.Age.to_numpy(dtype=float);groups=study_groups(samples);donors=donor_ids(samples).astype(str)
    results=[verify(run/f's{i//5}_f{i%5}',X,ages,groups,donors) for i in range(15)]
    write_json(dict(passed=True,units=15,parent_members=180,correction_members=225,max_prediction_difference=max(r['max_prediction_difference'] for r in results),auditor_sha256=sha(Path(__file__)),units_audited=[r['unit'] for r in results]),run/'ri09d_replay_audit.json')

if __name__=='__main__': main()
