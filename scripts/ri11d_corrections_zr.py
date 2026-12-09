"""Frozen two-stage linear parent with strict-OOF residual GNN/MLP corrections."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri09d_corrections_zr as core
from ri09d_corrections_zr import runner,write_json,Correction,fit_correction,predict,select_gate,combine,age_metrics
from data import study_groups

def parent_files(unit,audit):
    hashes={}
    for relative,expected in audit['parent_hashes'].items():
        actual=hashlib.sha256((unit/relative).read_bytes()).hexdigest();assert actual==expected,'Frozen linear parent changed';hashes[relative]=actual
        state=torch.load(unit/relative,weights_only=False,map_location='cpu')
        cache=unit/'RI09D'/Path(relative).parts[1]/'prepared.pt'
        assert state['cfg']['input_sha256']==hashlib.sha256(cache.read_bytes()).hexdigest(),'Frozen parent input changed'
    return hashes

def run_unit(unit,samples,stop):
    if (unit/'ri11d_results.json').exists() or not (unit/'ri11d_replay_audit.json').exists():return
    audit=json.loads((unit/'ri11d_replay_audit.json').read_text());assert audit['passed']
    before=parent_files(unit,audit);path=unit/'ri11d_parent_artifacts.pt';parent_hash=hashlib.sha256(path.read_bytes()).hexdigest();assert parent_hash==audit['artifact_sha256']
    parent=torch.load(path,weights_only=False,map_location='cpu');fullpath=unit/'RI09D/full/prepared.pt';c=torch.load(fullpath,weights_only=False,map_location='cpu')
    for role in ['fit','va','sc']:np.testing.assert_array_equal(parent['rows'][role],c['rows'][role])
    np.testing.assert_array_equal(parent['coverage'],np.ones(len(c['rows']['fit'])))
    fitting_age=samples.iloc[c['rows']['fit']]['Age'].to_numpy(float);va_age=samples.iloc[c['rows']['va']]['Age'].to_numpy(float)
    np.testing.assert_array_equal(fitting_age-parent['oof_age'],parent['residual_years'])
    c=dict(c,residual_years=torch.tensor(parent['residual_years'],dtype=torch.float32),parent_va=parent['full']['va']['age'],age_va=va_age,cohorts_va=samples.iloc[c['rows']['va']]['cohort_for_ri09d'].to_numpy())
    gp=unit/'ri09d_correction_graphs.pt';graphs=torch.load(gp,weights_only=True)
    digest=hashlib.sha256(fullpath.read_bytes()+path.read_bytes()+gp.read_bytes()+va_age.tobytes()).hexdigest()
    seed,fold=[int(v[1:]) for v in unit.name.split('_')];epochs=[];preds={};choices=[];realgate=None
    for arm in ['real','rewired','er','empty','mlp']:
        edge=graphs[arm] if arm!='mlp' else graphs['empty'];folders=[]
        for rep in range(3):
            if stop.exists():return
            early=arm in ['real','mlp'];cfg=dict(unit=unit.name,arm=arm,early_stopping=early,epochs=500 if early else epochs[rep],input_sha256=digest,loss_units='residual_years')
            folder=unit/f'RI11DC_{arm}_r{rep}'
            if not fit_correction(c,cfg,edge,folder,242000+(seed*5+fold)*100+rep,stop) or stop.exists():return
            folders.append(folder)
            if arm=='real':epochs.append(torch.load(folder/'best.pt',weights_only=True)['epoch']+1)
        p=predict(c,arm,edge,folders)
        gate=select_gate(c['parent_va'],p['va'],va_age,c['cohorts_va']) if arm in ['real','mlp'] else realgate
        if arm=='real':realgate=gate
        choices.append(dict(arm=arm,gate=gate,epoch_scope='own validation' if early else 'real per-rep epoch counts',gate_scope='own validation' if early else 'inherited real gate'));preds[arm]=p
    assert before==parent_files(unit,audit) and hashlib.sha256(path.read_bytes()).hexdigest()==parent_hash
    # Consume scoring labels only after all fits, validation epochs and gates are fixed.
    score_age=samples.iloc[c['rows']['sc']]['Age'].to_numpy(float);score_groups=samples.iloc[c['rows']['sc']]['cohort_for_ri09d'].to_numpy()
    rows=[dict(model='RI11D_parent',val=age_metrics(c['parent_va'],va_age,c['cohorts_va']),score=age_metrics(parent['full']['sc']['age'],score_age,score_groups))];exports={}
    for choice in choices:
        arm,gate=choice['arm'],choice['gate'];p={r:combine(parent['full'][r]['age'],preds[arm][r],gate) for r in ['va','sc']}
        if gate==0:
            for role in p:np.testing.assert_array_equal(p[role],parent['full'][role]['age'])
        rows.append(dict(model='RI12D_mlp' if arm=='mlp' else 'RI11D_'+arm,weight=gate,selection=choice,val=age_metrics(p['va'],va_age,c['cohorts_va']),score=age_metrics(p['sc'],score_age,score_groups)));exports[arm]=p
    runner.atomic(dict(corrections=preds,combined=exports),unit/'ri11d_correction_predictions.pt')
    write_json(dict(selections=choices,real_epochs=epochs,parent_hashes=before,parent_artifacts_sha256=parent_hash,frozen_parent_preserved=True),unit/'ri11d_correction_selection.json')
    write_json(rows,unit/'ri11d_results.json');print(unit.name+' frozen linear parent correction/control complete',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--shards',type=int,default=2);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--register-only',action='store_true');a=p.parse_args();assert 0<=a.shard_index<a.shards;run=Path(a.run)
    manifest=dict(units=15,neural_fits=225,reps=3,arms=['real','rewired','er','empty','mlp'],
        parent='Verified strict-crossfit two-stage fixed-alpha EN, frozen complete coefficients and intercept',
        paired='Exact same feature maps, graph bundles, correction architectures and seeds as RI09D; only fixed parent and its OOF residual targets differ',
        loss='Raw year residual MSE, coefficient one; no joint parent training',
        optimizer='AdamW .001 wd.0001 batch128 clip10; GCN16 one layer or MLP32/16, dropout.2, zero-output initialization',
        selection='real/MLP own validation cohort MAE, max500/pat40; gates0,.25,.5,.75,1; graph controls inherit real best epoch per rep and gate',
        seed='242000 + unit_index*100 + rep',
        exposure='Late exploratory study after RI09D completed and partial RI18D; fixed internal scoring only, no outer or benchmark prediction',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),core_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),trainer_sha256=hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest(),
        parent_manifest_sha256=hashlib.sha256((run/'ri11d_parent_manifest.json').read_bytes()).hexdigest(),
        audits={f's{i//5}_f{i%5}':hashlib.sha256((run/f's{i//5}_f{i%5}'/'ri11d_replay_audit.json').read_bytes()).hexdigest() for i in range(15)},
        graphs={f's{i//5}_f{i%5}':hashlib.sha256((run/f's{i//5}_f{i%5}'/'ri09d_correction_graphs.pt').read_bytes()).hexdigest() for i in range(15)})
    mp=run/'ri11d_correction_manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest
    else:write_json(manifest,mp)
    if a.register_only:return
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.20)
    samples=pd.read_csv(runner.ROOT.parent/'data/processed/train_common_samples.tsv',sep='\t',index_col=0);samples['cohort_for_ri09d']=study_groups(samples)
    while not (run/'STOP').exists():
        ready=all((run/f's{i//5}_f{i%5}'/'ri21b_results.json').exists() for i in range(15) if i%a.shards==a.shard_index)
        if ready:
            for i in range(15):
                if i%a.shards==a.shard_index:run_unit(run/f's{i//5}_f{i%5}',samples,run/'STOP')
        time.sleep(10)

if __name__=='__main__':main()
