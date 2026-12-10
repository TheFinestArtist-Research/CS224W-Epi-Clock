"""Independent fitting-weight and completed raw-year-loss prediction replay."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
import ri04d_models_zr as models
import ri05e_year_loss_zr as producer
from ri04d_replay_zr import inverse,metric
from ri_cpu_zr import write_json
from data import study_groups

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def inputs(unit,manifest,samples,groups):
    cp=unit/'ri21_prepared.pt';gp=unit/'RI04D_union2000/controls.pt';expected=manifest['inputs'][unit.name]
    assert sha(cp)==expected['cache'] and sha(gp)==expected['controls']
    c=torch.load(cp,weights_only=False,map_location='cpu')['union2000'];fit=c['rows']['fit'];age=samples.iloc[fit].Age.to_numpy(dtype=np.float32)
    # Independent pandas count mapping, rather than the producer's np.unique helper.
    counts=pd.Series(groups[fit]).value_counts();sizes=pd.Series(groups[fit]).map(counts).to_numpy(dtype=float)
    w=1/np.sqrt(sizes);w=(w/w.mean()).astype(np.float32)
    assert np.isfinite(w).all() and abs(float(w.mean())-1)<1e-6
    # Compare independently reconstructed values with production output; the
    # expected digest below continues to use our pandas-derived array.
    np.testing.assert_array_equal(w,producer.cohort_weights(groups[fit]))
    digest=hashlib.sha256(cp.read_bytes()+gp.read_bytes()+age.tobytes()+w.tobytes()).hexdigest()
    report=dict(unit=unit.name,passed=True,input_sha256=digest,cache_sha256=sha(cp),controls_sha256=sha(gp),
        fitting_rows=len(fit),fitting_cohorts=len(counts),minimum_cohort_size=int(counts.min()),maximum_cohort_size=int(counts.max()),minimum_weight=float(w.min()),maximum_weight=float(w.max()),age_fit_sha256=hashlib.sha256(age.tobytes()).hexdigest(),weights_sha256=hashlib.sha256(w.tobytes()).hexdigest(),training_only_counts=True,producer_weights_bitwise_equal=True)
    write_json(report,unit/'ri05e_weight_audit.json');return c,report

def replay(unit,manifest,c,evidence):
    cp=unit/'ri21_prepared.pt';gp=unit/'RI04D_union2000/controls.pt';assert sha(cp)==evidence['cache_sha256'] and sha(gp)==evidence['controls_sha256']
    graphs=torch.load(gp,weights_only=False,map_location='cpu')['arms'];exports=torch.load(unit/'ri05e_predictions.pt',weights_only=False,map_location='cpu');choices=json.loads((unit/'ri05e_selection.json').read_text());rows=json.loads((unit/'ri05e_results.json').read_text());assert len(rows)==12
    u=int(unit.name.split('_')[0][1:])*5+int(unit.name.split('_')[1][1:]);maximum=0.;files=[cp,gp,unit/'ri05e_weight_audit.json',unit/'ri05e_predictions.pt',unit/'ri05e_selection.json',unit/'ri05e_results.json']
    for family,weighted in [('RI05E',False),('RI06E',True)]:
        for arm in manifest['arms']:
            candidates=[]
            for lr in manifest['lrs']:
                cfg=dict(id=f'{family}_{arm}_{lr}',family=family,arm=arm,lr=lr,epochs=100,patience=15,weighted=weighted,input_sha256=evidence['input_sha256']);members={r:[] for r in ['va','sc']}
                for rep in range(3):
                    folder=unit/cfg['id']/f'r{rep}';files += [folder/n for n in ['best.pt','last.pt','done.pt']]
                    best=torch.load(folder/'best.pt',weights_only=True,map_location='cpu');last=torch.load(folder/'last.pt',weights_only=False,map_location='cpu');done=torch.load(folder/'done.pt',weights_only=True,map_location='cpu')
                    assert best['cfg']==last['cfg']==done['cfg']==cfg and best['seed']==last['seed']==done['seed']==342000+u*100+rep
                    assert best['role']=='validation_best' and best['epoch']==last['best_epoch'] and done['epochs']==last['epoch']+1
                    assert done['epochs']==100 or last['stale']>=15
                    assert all(torch.equal(v,last['best_model'][k]) for k,v in best['model'].items())
                    if arm=='mlp':model=models.CompactMLPClock(2000).cuda()
                    else:
                        positive,negative=graphs[arm];assert torch.equal(best['model']['positive'],positive) and torch.equal(best['model']['negative'],negative)
                        model=models.SignedFactorClock(2000,positive,negative).cuda()
                    model.load_state_dict(best['model']);model.eval()
                    with torch.no_grad():
                        for role in members:
                            pred=torch.cat([model(x.cuda()) for x in c['x_'+role].split(128)]).cpu().numpy();members[role].append(pred*c['sd']+c['mean'])
                    assert abs(metric(inverse(members['va'][-1]),c['age_va'],c['cohorts_va'])['cohort_mae']-last['best'])<2e-4
                    del model,last
                p={r:np.mean(v,axis=0) for r,v in members.items()};value=metric(inverse(p['va']),c['age_va'],c['cohorts_va'])['cohort_mae'];candidates.append((value,cfg['id'],p))
            _,selected,p=min(candidates,key=lambda a:a[0]);name=family+'_'+arm;assert choices[name]==selected;row=next(v for v in rows if v['model']==name);assert row['selected']==selected
            for role in p:
                np.testing.assert_allclose(p[role],exports[name][role],rtol=1e-5,atol=2e-5);maximum=max(maximum,float(np.max(np.abs(p[role]-exports[name][role]))))
                for key,value in metric(inverse(p[role]),c['age_'+role],c['cohorts_'+role]).items():assert abs(value-row['val' if role=='va' else 'score'][key])<2e-4
    result=dict(unit=unit.name,passed=True,members=72,max_transformed_prediction_difference=maximum,raw_fitting_age_and_weights_digest_verified=True,validation_lr_choices_reproduced=True,
        scope='Inference/selection/input reconstruction; optimizer trajectories verified by synthetic recovery tests, not replayed from production initialization',files={str(p):sha(p) for p in files})
    write_json(result,unit/'ri05e_replay_audit.json');print(unit.name+' raw-year/cohort-weighted independent prediction replay PASS',flush=True);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--follow',action='store_true');p.add_argument('--weights-only',action='store_true');a=p.parse_args();run=Path(a.run);mp=run/'ri05e_manifest.json';manifest=json.loads(mp.read_text());samplepath=runner.ROOT.parent/'data/processed/train_common_samples.tsv'
    assert manifest['source_sha256']==sha(Path(__file__).with_name('ri05e_year_loss_zr.py')) and manifest['models_sha256']==sha(Path(models.__file__)) and manifest['core_sha256']==sha(Path(__file__).with_name('ri04d_train_zr.py')) and manifest['checkpoint_helper_sha256']==sha(Path(runner.__file__)) and manifest['samples_sha256']==sha(samplepath)
    torch.set_num_threads(2);samples=pd.read_csv(samplepath,sep='\t',index_col=0);groups=study_groups(samples);evidence=[]
    for i in range(15):
        _,report=inputs(run/f's{i//5}_f{i%5}',manifest,samples,groups);evidence.append(report)
    write_json(dict(passed=True,units=evidence,auditor_sha256=sha(Path(__file__)),manifest_sha256=sha(mp)),run/'ri05e_weight_audits.json');print('All15 fitting-only target/cohort-weight reconstructions PASS',flush=True)
    if a.weights_only:return
    while a.follow and not (run/'STOP').exists():
        previous=run/'ri04d_replay_audits.json'
        if previous.exists() and json.loads(previous.read_text()).get('all_passed'):break
        time.sleep(20)
    if (run/'STOP').exists():return
    configured=False;reports={}
    while not (run/'STOP').exists():
        for i in range(15):
            name=f's{i//5}_f{i%5}';unit=run/name
            if name not in reports and (unit/'ri05e_results.json').exists():
                if not configured:torch.cuda.set_per_process_memory_fraction(.10);configured=True
                c,_=inputs(unit,manifest,samples,groups);reports[name]=replay(unit,manifest,c,evidence[i])
        write_json(dict(completed_units=len(reports),expected_units=15,all_passed=len(reports)==15,units=list(reports.values()),auditor_sha256=sha(Path(__file__)),helper_sha256=sha(Path(inverse.__code__.co_filename)),manifest_sha256=sha(mp)),run/'ri05e_replay_audits.json')
        if not a.follow or len(reports)==15:return
        time.sleep(20)

if __name__=='__main__':main()
