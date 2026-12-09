"""Replay Huber PLE member checkpoints and validation decisions without training."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
from ri_extensions_replay_zr import predictions
from ri_cpu_zr import metrics,write_json
from ri18b_embeddings_zr import embeddings,make_embedded
import ri_continuous_zr as runner

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def verify(unit,manifest,manifest_path):
    files=[Path(__file__),Path(predictions.__code__.co_filename),Path(make_embedded.__code__.co_filename),Path(metrics.__code__.co_filename),Path(runner.__file__),manifest_path,
        unit/'ri18d_predictions.pt',unit/'ri18d_results.json',unit/'ri18d_rotation_weights.json']
    for group in manifest['rotations']:
        source=unit/'prepared.pt' if group==0 else unit/f'RI16_rotation_{group}'/'prepared.pt'
        bins=unit/'ri18b_fit_bins.pt' if group==0 else unit/f'RI16B_rotation_{group}'/'fit_bins.pt'
        folder=unit/f'RI18D_rotation_{group}'
        files += [source,bins,folder/'predictions.pt',folder/'selection.json']
        for cfg in manifest['configs']:
            for rep in range(3):files += [folder/f'{cfg["id"]}_r{rep}'/p for p in ['best.pt','last.pt','done.pt']]
    fingerprint=hashlib.sha256(json.dumps({str(p):sha(p) for p in files},sort_keys=True).encode()).hexdigest()
    ap=unit/'ri18d_replay_audit.json'
    if ap.exists():
        old=json.loads(ap.read_text())
        if old.get('input_sha256')==fingerprint:return old
    u=int(unit.name.split('_')[0][1:])*5+int(unit.name.split('_')[1][1:])
    parts=[];error=0.
    for index,group in enumerate(manifest['rotations']):
        source=unit/'prepared.pt' if group==0 else unit/f'RI16_rotation_{group}'/'prepared.pt'
        bp=unit/'ri18b_fit_bins.pt' if group==0 else unit/f'RI16B_rotation_{group}'/'fit_bins.pt'
        c=torch.load(source,weights_only=False,map_location='cpu');bins=torch.load(bp,weights_only=True)
        rebuilt=embeddings.compute_bins(c['x_fit'],n_bins=16)
        assert len(bins)==len(rebuilt) and all(torch.equal(a,b) for a,b in zip(bins,rebuilt))
        folder=unit/f'RI18D_rotation_{group}';selection=json.loads((folder/'selection.json').read_text())
        assert selection['input_sha256']==sha(source) and selection['bins_sha256']==sha(bp) and selection['group']==group
        candidates=[]
        for cfg in manifest['configs']:
            folders=[folder/f'{cfg["id"]}_r{rep}' for rep in range(3)]
            for rep,out in enumerate(folders):
                best=torch.load(out/'best.pt',weights_only=True,map_location='cpu');last=torch.load(out/'last.pt',weights_only=False,map_location='cpu');done=torch.load(out/'done.pt',weights_only=True,map_location='cpu')
                assert best['cfg']==last['cfg']==cfg and best['seed']==last['seed']==82000+u*100+index*100000+rep
                assert best['epoch']==last['best_epoch']
                assert all(torch.equal(v,last['best_model'][k]) for k,v in best['model'].items())
                assert done is not None and last['epoch']<500
            p=predictions(c,cfg,folders,bins);candidates.append((metrics(p['va'],c,'va')['cohort_mae'],cfg['id'],p))
        _,chosen,p=min(candidates,key=lambda a:a[0]);assert chosen==selection['selected']
        saved=torch.load(folder/'predictions.pt',weights_only=False,map_location='cpu')
        for role in p:
            np.testing.assert_allclose(p[role],saved[role],rtol=1e-5,atol=1e-6);error=max(error,float(np.max(np.abs(p[role]-saved[role]))))
        parts.append((c,p))
    base,p0=parts[0];values={'PLE_Huber':[],'PLE_Huber_rotation_mix':[]};validation={k:[] for k in values}
    weights=json.loads((unit/'ri18d_rotation_weights.json').read_text());assert len(weights)==5
    for group,(c,p) in zip(manifest['rotations'],parts):
        np.testing.assert_array_equal(c['rows']['sc'],base['rows']['sc'])
        values['PLE_Huber'].append(p['sc']);validation['PLE_Huber'].append(metrics(p['va'],c,'va'))
        w=min(np.linspace(0,1,11),key=lambda w:metrics((1-w)*c['enet_va']+w*p['va'],c,'va')['cohort_mae'])
        assert abs(next(v for v in weights if v['validation_group']==group)['weight']-w)<1e-12
        values['PLE_Huber_rotation_mix'].append((1-w)*c['enet_sc']+w*p['sc'])
        validation['PLE_Huber_rotation_mix'].append(metrics((1-w)*c['enet_va']+w*p['va'],c,'va'))
    exports=torch.load(unit/'ri18d_predictions.pt',weights_only=False,map_location='cpu');rows=json.loads((unit/'ri18d_results.json').read_text());assert len(rows)==3
    for name,members in values.items():
        p=np.mean(members,axis=0);np.testing.assert_allclose(p,exports[name],rtol=1e-5,atol=1e-6)
        row=next(v for v in rows if v['model']=='RI18D_'+name);assert 'not validation' in row['val_scope']
        for k,v in metrics(p,base,'sc').items():
            assert abs(v-row['score'][k])<1e-4 and abs(np.mean([a[k] for a in validation[name]])-row['val'][k])<1e-4
    row=next(v for v in rows if v['model']=='RI18D_rotation0_PLE_Huber')
    for role in ['va','sc']:
        for k,v in metrics(p0[role],base,role).items():assert abs(v-row['val' if role=='va' else 'score'][k])<1e-4
    result=dict(unit=unit.name,passed=True,input_sha256=fingerprint,member_checkpoints=30,max_transformed_prediction_difference=error,fit_only_bins_recomputed=True,validation_lr_gates_replayed=True,transformed_aggregation_replayed=True)
    write_json(result,ap);print(unit.name+' RI18D independent replay PASS',flush=True);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--follow',action='store_true');a=p.parse_args();run=Path(a.run);mp=run/'ri18d_manifest.json';manifest=json.loads(mp.read_text())
    assert manifest['trainer_sha256']==sha(Path(runner.__file__)) and manifest['embedding_sha256']==sha(Path(make_embedded.__code__.co_filename))
    assert manifest['source_sha256']==sha(Path(__file__).with_name('ri18d_robust_rotations_zr.py'))
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.10)
    while not (run/'STOP').exists():
        reports=[verify(run/f's{i//5}_f{i%5}',manifest,mp) for i in range(15) if (run/f's{i//5}_f{i%5}'/'ri18d_results.json').exists()]
        write_json(dict(completed_units=len(reports),expected_units=15,all_passed=len(reports)==15,units=reports),run/'ri18d_replay_audits.json')
        if not a.follow or len(reports)==15:return
        time.sleep(20)

if __name__=='__main__':main()
