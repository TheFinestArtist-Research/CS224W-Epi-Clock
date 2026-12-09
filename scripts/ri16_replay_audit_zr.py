"""Independently replay available rotation selections and five-rotation aggregation."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
from ri_extensions_replay_zr import predictions
from ri16_rotations_zr import rotation_zero
from ri_cpu_zr import metrics,write_json


def verify(unit,manifest):
    """Recompute member inference, own-rotation choices, blends and final scoring."""
    digest=hashlib.sha256()
    files=[unit/'prepared.pt',unit/'selected_predictions.csv',unit/'ri16_predictions.pt',
           unit/'ri16_results.json',unit/'ri16_rotation_weights.json',Path(__file__),
           Path(predictions.__code__.co_filename)]
    for group in manifest['validation_groups'][1:]:
        folder=unit/f'RI16_rotation_{group}'
        files += [folder/'prepared.pt',folder/'selected_predictions.pt',folder/'selection.json']
        files += sorted(folder.glob('RI16_*_r*/best.pt'))
        files += sorted(folder.glob('RI16_*_r*/done.pt'))
    digest.update(json.dumps(manifest,sort_keys=True).encode())
    for path in files:
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    fingerprint=digest.hexdigest()
    audit=unit/'ri16_replay_audit.json'
    if audit.exists():
        old=json.loads(audit.read_text())
        if old.get('input_sha256')==fingerprint:
            print(unit.name+' RI16 unchanged hash-bound replay PASS',flush=True)
            return old
    base,p0=rotation_zero(unit)
    rotations=[(base,p0)]
    maxdiff=0.
    for group in manifest['validation_groups'][1:]:
        folder=unit/f'RI16_rotation_{group}'
        c=torch.load(folder/'prepared.pt',weights_only=False)
        selected=json.loads((folder/'selection.json').read_text())['selected']
        exported=torch.load(folder/'selected_predictions.pt',weights_only=False)
        clocks={'EN':{r:c['enet_'+r] for r in ['va','sc']}}
        for family in ['TabM','HuberMLP']:
            choices=[]
            for cfg in [v for v in manifest['configs'] if v['family']==family]:
                p=predictions(c,cfg,[folder/f'{cfg["id"]}_r{r}' for r in range(3)])
                choices.append((metrics(p['va'],c,'va')['cohort_mae'],cfg['id'],p))
            _,name,p=min(choices,key=lambda v:v[0])
            assert name==selected[family]
            clocks[family]=p
        for name in clocks:
            for role in ['va','sc']:
                np.testing.assert_allclose(clocks[name][role],exported[name][role],rtol=1e-5,atol=1e-6)
                maxdiff=max(maxdiff,float(np.max(np.abs(clocks[name][role]-exported[name][role]))))
        rotations.append((c,clocks))
    names=['EN','TabM','HuberMLP','TabM_rotation_mix','HuberMLP_rotation_mix','fixed_half','fixed_thirds']
    sc={n:[] for n in names}
    val={n:[] for n in names}
    weights=json.loads((unit/'ri16_rotation_weights.json').read_text())
    for c,p in rotations:
        for name in ['EN','TabM','HuberMLP']:
            sc[name].append(p[name]['sc'])
            val[name].append(metrics(p[name]['va'],c,'va'))
        for family in ['TabM','HuberMLP']:
            w=min(np.linspace(0,1,11),key=lambda w:metrics((1-w)*p['EN']['va']+w*p[family]['va'],c,'va')['cohort_mae'])
            old=next(v for v in weights if v['family']==family and v['validation_group']==c.get('validation_group',0))
            assert abs(old['weight']-w)<1e-12
            name=family+'_rotation_mix'
            sc[name].append((1-w)*p['EN']['sc']+w*p[family]['sc'])
            val[name].append(metrics((1-w)*p['EN']['va']+w*p[family]['va'],c,'va'))
        for name,members in [('fixed_half',['TabM','HuberMLP']),('fixed_thirds',['EN','TabM','HuberMLP'])]:
            sc[name].append(np.mean([p[n]['sc'] for n in members],axis=0))
            val[name].append(metrics(np.mean([p[n]['va'] for n in members],axis=0),c,'va'))
    exported=torch.load(unit/'ri16_predictions.pt',weights_only=False)
    rows=json.loads((unit/'ri16_results.json').read_text())
    assert len(rows)==8
    for name in names:
        p=np.mean(sc[name],axis=0)
        np.testing.assert_allclose(p,exported[name],rtol=1e-5,atol=1e-6)
        row=next(v for v in rows if v['model']=='RI16_'+name)
        for k,v in metrics(p,base,'sc').items():
            assert abs(v-row['score'][k])<1e-4
            assert abs(np.mean([v0[k] for v0 in val[name]])-row['val'][k])<1e-4
        assert 'not validation' in row['val_scope']
    row=next(v for v in rows if v['model']=='RI16_rotation0_huber_half')
    for role in ['va','sc']:
        p=(p0['TabM'][role]+p0['HuberMLP'][role])/2
        for k,v in metrics(p,base,role).items():
            assert abs(v-row['val' if role=='va' else 'score'][k])<1e-4
    result=dict(unit=unit.name,passed=True,input_sha256=fingerprint,max_member_prediction_difference=maxdiff,
        rotation_validation_selection_replayed=True,aggregation_replayed=True,
        validation_scope='Separate own-rotation validation, never a validation claim for the full ensemble')
    write_json(result,unit/'ri16_replay_audit.json')
    print(unit.name+' RI16 replay PASS',flush=True)
    return result


def main():
    """Audit completed units without waiting for or reporting incomplete aggregates."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    run=Path(args.run)
    manifest=json.loads((run/'ri16_manifest.json').read_text())
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.15)
    results=[verify(run/f's{u//5}_f{u%5}',manifest) for u in range(15)
             if (run/f's{u//5}_f{u%5}'/'ri16_results.json').exists()]
    write_json(dict(completed_units=len(results),expected_units=15,units=results),run/'ri16_replay_audits.json')


if __name__=='__main__':
    main()
