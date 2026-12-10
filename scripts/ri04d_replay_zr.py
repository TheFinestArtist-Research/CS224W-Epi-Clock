"""Independent graph-control and completed signed-GNN inference replay."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
import ri04d_models_zr as models
from ri_cpu_zr import write_json
from ri09d_replay_audit_zr import metric

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inverse(f):
    f=np.asarray(f,dtype=float);result=np.empty_like(f);low=f<=0
    result[low]=21*np.exp(f[low])-1;result[~low]=21*f[~low]+20;return result
def keys(e):return set((e[0]*2000+e[1]).tolist())

def graph_audit(unit,manifest):
    source=unit/'RI04D_union2000/correlation_graph.pt';gp=unit/'RI04D_union2000/controls.pt';cp=unit/'ri21_prepared.pt'
    assert sha(cp)==manifest['inputs'][unit.name]['cache'] and sha(source)==manifest['inputs'][unit.name]['graph']
    saved=torch.load(source,weights_only=False,map_location='cpu');bundle=torch.load(gp,weights_only=False,map_location='cpu');assert bundle['source_sha256']==sha(source)
    assert json.loads((unit/'ri04d_graph_ready.json').read_text())['graph_sha256']==sha(gp)
    c=torch.load(cp,weights_only=False,map_location='cpu')['union2000'];x=c['x_fit'].double();x=x-x.mean(0);x=x/x.norm(dim=0).clamp_min(1e-12);corr=x.T@x;edge=saved['edge_index']
    values=corr[edge[0],edge[1]].numpy();np.testing.assert_allclose(values,saved['edge_weight'].numpy(),rtol=2e-5,atol=2e-6)
    assert np.all(np.abs(values)>=.45-2e-6)
    expectedkeys=keys(edge);expectednegative=keys(edge[:,saved['edge_weight']<0]);changed=None;overlap=None
    for name,(positive,negative) in bundle['arms'].items():
        a,b=keys(positive),keys(negative);assert not a.intersection(b)
        for e in [positive,negative]:
            assert not bool(torch.any(e[0]==e[1]));assert len(keys(e))==e.shape[1];assert keys(e)==keys(e.flip(0))
        if name=='signed':assert a|b==expectedkeys and b==expectednegative
        if name=='unsigned':assert a==expectedkeys and not b
        if name=='signshuffle':
            assert a|b==expectedkeys and len(b)==len(expectednegative);changed=len(b.symmetric_difference(expectednegative))//2;assert changed>0
        if name=='rewired':
            assert len(a|b)==len(expectedkeys) and len(b)==len(expectednegative)
            combined=torch.cat([positive,negative],dim=1);torch.testing.assert_close(torch.bincount(combined[0],minlength=2000),torch.bincount(edge[0],minlength=2000),rtol=0,atol=0)
            overlap=len((a|b).intersection(expectedkeys))/len(expectedkeys)
        if name in ['empty','mlp']:assert not a and not b
    report=dict(unit=unit.name,passed=True,cache_sha256=sha(cp),controls_sha256=sha(gp),conditional_edge_correlations_f64_recomputed=True,full_topk_ranking_rederived=False,changed_undirected_signs=changed,rewired_directed_edge_overlap_fraction=overlap)
    write_json(report,unit/'ri04d_graph_audit.json');print(unit.name+' independent signed/control graph audit PASS',flush=True);return report

def replay(unit,manifest,graphreport):
    cp=unit/'ri21_prepared.pt';gp=unit/'RI04D_union2000/controls.pt';assert sha(cp)==graphreport['cache_sha256'] and sha(gp)==graphreport['controls_sha256']
    c=torch.load(cp,weights_only=False,map_location='cpu')['union2000'];graphs=torch.load(gp,weights_only=False,map_location='cpu')['arms'];selection=json.loads((unit/'ri04d_selection.json').read_text());exports=torch.load(unit/'ri04d_predictions.pt',weights_only=False,map_location='cpu');rows=json.loads((unit/'ri04d_results.json').read_text());assert len(rows)==6
    digest=hashlib.sha256(cp.read_bytes()+gp.read_bytes()).hexdigest();u=int(unit.name.split('_')[0][1:])*5+int(unit.name.split('_')[1][1:]);maximum=0.;files=[cp,gp,unit/'ri04d_selection.json',unit/'ri04d_predictions.pt',unit/'ri04d_results.json']
    for arm in manifest['arms']:
        candidates=[]
        for lr in manifest['lrs']:
            cfg=dict(id=f'RI04D_{arm}_{lr}',arm=arm,lr=lr,epochs=100,patience=15,input_sha256=digest);members={r:[] for r in ['va','sc']}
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
                        pred=torch.cat([model(b.cuda()) for b in c['x_'+role].split(128)]).cpu().numpy();members[role].append(pred*c['sd']+c['mean'])
                assert abs(metric(inverse(members['va'][-1]),c['age_va'],c['cohorts_va'])['cohort_mae']-last['best'])<2e-4
                del model,last
            pred={r:np.mean(v,axis=0) for r,v in members.items()};value=metric(inverse(pred['va']),c['age_va'],c['cohorts_va'])['cohort_mae'];candidates.append((value,cfg['id'],pred))
        _,chosen,pred=min(candidates,key=lambda a:a[0]);assert selection[arm]==chosen
        row=next(v for v in rows if v['model']=='RI04D_'+arm);assert row['selected']==chosen
        for role in pred:
            np.testing.assert_allclose(pred[role],exports[arm][role],rtol=1e-5,atol=2e-5);maximum=max(maximum,float(np.max(np.abs(pred[role]-exports[arm][role]))))
            for key,value in metric(inverse(pred[role]),c['age_'+role],c['cohorts_'+role]).items():assert abs(value-row['val' if role=='va' else 'score'][key])<2e-4
    report=dict(unit=unit.name,passed=True,members=36,max_transformed_prediction_difference=maximum,validation_lr_choices_reproduced=True,files={str(p):sha(p) for p in files})
    write_json(report,unit/'ri04d_replay_audit.json');print(unit.name+' signed/control checkpoints and prediction replay PASS',flush=True);return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--follow',action='store_true');a=p.parse_args();run=Path(a.run);manifest=json.loads((run/'ri04d_manifest.json').read_text())
    assert manifest['source_sha256']==sha(Path(__file__).with_name('ri04d_train_zr.py')) and manifest['models_sha256']==sha(Path(models.__file__)) and manifest['checkpoint_helper_sha256']==sha(Path(runner.__file__))
    torch.set_num_threads(2);graphs=[graph_audit(run/f's{i//5}_f{i%5}',manifest) for i in range(15)];write_json(dict(passed=True,units=graphs),run/'ri04d_graph_audits.json');reports={};configured=False
    while not (run/'STOP').exists():
        for i in range(15):
            name=f's{i//5}_f{i%5}';unit=run/name
            if name not in reports and (unit/'ri04d_results.json').exists():
                if not configured:torch.cuda.set_per_process_memory_fraction(.10);configured=True
                reports[name]=replay(unit,manifest,graphs[i])
        write_json(dict(completed_units=len(reports),expected_units=15,all_passed=len(reports)==15,units=list(reports.values())),run/'ri04d_replay_audits.json')
        if not a.follow or len(reports)==15:return
        time.sleep(20)

if __name__=='__main__':main()
