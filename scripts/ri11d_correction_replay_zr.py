"""Independent frozen-linear correction member, control and gating replay."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri09d_replay_audit_zr import infer,metric,close
from gnn_models import MLPClock,GNNClock
from data import study_groups
from ri_cpu_zr import write_json

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def verify(unit,manifest,ages,groups):
    audit=json.loads((unit/'ri11d_replay_audit.json').read_text());assert audit['passed'] and sha(unit/'ri11d_replay_audit.json')==manifest['audits'][unit.name]
    gp=unit/'ri09d_correction_graphs.pt';assert sha(gp)==manifest['graphs'][unit.name]
    ap=unit/'ri11d_parent_artifacts.pt';assert sha(ap)==audit['artifact_sha256']
    for relative,expected in audit['parent_hashes'].items():
        path=unit/relative;assert sha(path)==expected;s=torch.load(path,weights_only=False,map_location='cpu');assert s['cfg']['input_sha256']==sha(unit/'RI09D'/Path(relative).parts[1]/'prepared.pt')
    selection=json.loads((unit/'ri11d_correction_selection.json').read_text());assert selection['parent_hashes']==audit['parent_hashes'] and selection['parent_artifacts_sha256']==sha(ap) and selection['frozen_parent_preserved']
    parent=torch.load(ap,weights_only=False,map_location='cpu');fullpath=unit/'RI09D/full/prepared.pt';c=torch.load(fullpath,weights_only=False,map_location='cpu');graphs=torch.load(gp,weights_only=True);exports=torch.load(unit/'ri11d_correction_predictions.pt',weights_only=False,map_location='cpu');rows=json.loads((unit/'ri11d_results.json').read_text());assert len(rows)==6
    np.testing.assert_array_equal(parent['coverage'],np.ones(len(c['rows']['fit'])));close(parent['residual_years'],ages[c['rows']['fit']]-parent['oof_age'])
    digest=hashlib.sha256(fullpath.read_bytes()+ap.read_bytes()+gp.read_bytes()+ages[c['rows']['va']].tobytes()).hexdigest()
    choices={v['arm']:v for v in selection['selections']};epochs=[];gates={};maximum=0.;files=[fullpath,ap,gp,unit/'ri11d_replay_audit.json',unit/'ri11d_correction_selection.json',unit/'ri11d_correction_predictions.pt',unit/'ri11d_results.json']
    u=int(unit.name.split('_')[0][1:])*5+int(unit.name.split('_')[1][1:])
    for arm in ['real','rewired','er','empty','mlp']:
        edge=graphs[arm] if arm!='mlp' else graphs['empty'];members={r:[] for r in ['va','sc']};early=arm in ['real','mlp']
        for rep in range(3):
            folder=unit/f'RI11DC_{arm}_r{rep}';files += [folder/n for n in ['best.pt','last.pt','done.pt']]
            best=torch.load(folder/'best.pt',weights_only=True,map_location='cpu');last=torch.load(folder/'last.pt',weights_only=False,map_location='cpu');done=torch.load(folder/'done.pt',weights_only=True,map_location='cpu')
            cfg=dict(unit=unit.name,arm=arm,early_stopping=early,epochs=500 if early else epochs[rep],input_sha256=digest,loss_units='residual_years')
            assert best['cfg']==last['cfg']==done['cfg']==cfg and best['seed']==last['seed']==done['seed']==242000+u*100+rep
            assert done['epochs']==last['epoch']+1 and best['epoch']==(last['best_epoch'] if early else last['epoch'])
            reference=last['best_model'] if early else last['model'];assert all(torch.equal(v,reference[k]) for k,v in best['model'].items())
            if arm=='real':epochs.append(best['epoch']+1)
            if not early:assert done['epochs']==epochs[rep]
            assert torch.equal(best['model']['edge'],edge)
            model=(MLPClock(c['x_fit'].shape[1],hidden=(32,16),dropout=.2) if arm=='mlp' else GNNClock(c['x_fit'].shape[1],conv='gcn',hidden=16,num_layers=1,dropout=.2)).cuda()
            weights={k[6:]:v for k,v in best['model'].items() if k.startswith('clock.')};assert len(weights)+1==len(best['model']);model.load_state_dict(weights)
            for role in members:members[role].append(infer(model,c['x_'+role],None if arm=='mlp' else edge))
            if early:assert abs(metric(parent['full']['va']['age']+members['va'][-1],ages[c['rows']['va']],groups[c['rows']['va']])['cohort_mae']-last['best'])<1e-4
            del model,last
        p={r:np.mean(v,axis=0) for r,v in members.items()}
        gate=min([0.,.25,.5,.75,1.],key=lambda w:metric(parent['full']['va']['age']+w*p['va'],ages[c['rows']['va']],groups[c['rows']['va']])['cohort_mae']) if early else gates['real'];gates[arm]=gate;assert gate==choices[arm]['gate']
        row=next(v for v in rows if v['model']==('RI12D_mlp' if arm=='mlp' else 'RI11D_'+arm));assert row['weight']==gate
        for role in p:
            maximum=max(maximum,close(p[role],exports['corrections'][arm][role]));combined=parent['full'][role]['age'].copy() if gate==0 else parent['full'][role]['age']+gate*p[role];close(combined,exports['combined'][arm][role])
            if gate==0:np.testing.assert_array_equal(combined,exports['combined'][arm][role])
            for key,value in metric(combined,ages[c['rows'][role]],groups[c['rows'][role]]).items():assert abs(value-row['val' if role=='va' else 'score'][key])<1e-4
    assert epochs==selection['real_epochs']
    row=next(v for v in rows if v['model']=='RI11D_parent')
    for role in ['va','sc']:
        for key,value in metric(parent['full'][role]['age'],ages[c['rows'][role]],groups[c['rows'][role]]).items():assert abs(value-row['val' if role=='va' else 'score'][key])<1e-8
    result=dict(unit=unit.name,passed=True,members=15,max_correction_year_difference=maximum,gates=gates,files={str(p):sha(p) for p in files})
    write_json(result,unit/'ri11d_correction_replay_audit.json');print(unit.name+' frozen-linear correction independent replay PASS',flush=True);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--follow',action='store_true');a=p.parse_args();run=Path(a.run);manifest=json.loads((run/'ri11d_correction_manifest.json').read_text())
    assert manifest['source_sha256']==sha(Path(__file__).with_name('ri11d_corrections_zr.py')) and manifest['trainer_sha256']==sha(Path(runner.__file__)) and manifest['core_sha256']==sha(Path(__file__).with_name('ri09d_corrections_zr.py'))
    while a.follow and not (run/'STOP').exists():
        previous=run/'ri21b_replay_audits.json'
        if previous.exists() and json.loads(previous.read_text()).get('all_passed'):break
        time.sleep(20)
    if (run/'STOP').exists():return
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.10);samples=pd.read_csv(runner.ROOT.parent/'data/processed/train_common_samples.tsv',sep='\t',index_col=0);ages=samples.Age.to_numpy(float);groups=study_groups(samples);reports={}
    while not (run/'STOP').exists():
        for i in range(15):
            name=f's{i//5}_f{i%5}';unit=run/name
            if name not in reports and (unit/'ri11d_results.json').exists():reports[name]=verify(unit,manifest,ages,groups)
        write_json(dict(completed_units=len(reports),expected_units=15,all_passed=len(reports)==15,units=list(reports.values())),run/'ri11d_correction_replay_audits.json')
        if not a.follow or len(reports)==15:return
        time.sleep(20)

if __name__=='__main__':main()
