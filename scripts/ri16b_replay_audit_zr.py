"""Replay completed PLE rotation ensembles without selecting a new recipe."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
from ri_extensions_replay_zr import predictions
from ri_cpu_zr import metrics,write_json
from ri18b_embeddings_zr import embeddings


def verify(unit,manifest):
    """Check member weights, rotation LR/gates, transformed means and exported metrics."""
    files=[Path(__file__),Path(predictions.__code__.co_filename),unit/'prepared.pt',
        unit/'ri18b_predictions.pt',unit/'ri18b_results.json',unit/'ri16b_predictions.pt',
        unit/'ri16b_results.json',unit/'ri16b_rotation_weights.json',
        Path(predictions.__globals__['runner'].__file__),
        Path(predictions.__globals__['make_embedded'].__code__.co_filename),
        Path(metrics.__code__.co_filename)]
    for group in manifest['validation_groups'][1:]:
        folder=unit/f'RI16B_rotation_{group}'
        files+=[unit/f'RI16_rotation_{group}'/'prepared.pt',folder/'fit_bins.pt',
                folder/'predictions.pt',folder/'selection.json']
        files+=sorted(folder.glob('RI16B_*_r*/best.pt'))
        files+=sorted(folder.glob('RI16B_*_r*/done.pt'))
    digest=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode())
    for p in files:
        digest.update(str(p).encode())
        digest.update(p.read_bytes())
    fingerprint=digest.hexdigest()
    audit=unit/'ri16b_replay_audit.json'
    if audit.exists():
        old=json.loads(audit.read_text())
        if old.get('input_sha256')==fingerprint:
            print(unit.name+' unchanged RI16B replay PASS',flush=True)
            return old
    base=torch.load(unit/'prepared.pt',weights_only=False)
    p0=torch.load(unit/'ri18b_predictions.pt',weights_only=False)['ple8']
    rotations=[(base,p0)]
    error=0.
    for group in manifest['validation_groups'][1:]:
        folder=unit/f'RI16B_rotation_{group}'
        c=torch.load(unit/f'RI16_rotation_{group}'/'prepared.pt',weights_only=False)
        np.testing.assert_array_equal(c['rows']['sc'],base['rows']['sc'])
        bins=torch.load(folder/'fit_bins.pt',weights_only=True)
        rebuilt=embeddings.compute_bins(c['x_fit'],n_bins=16)
        assert len(bins)==len(rebuilt) and all(torch.equal(a,b) for a,b in zip(bins,rebuilt))
        candidates=[]
        for cfg in manifest['configs']:
            p=predictions(c,cfg,[folder/f'{cfg["id"]}_r{r}' for r in range(3)],bins)
            candidates.append((metrics(p['va'],c,'va')['cohort_mae'],cfg['id'],p))
        _,selected,p=min(candidates,key=lambda v:v[0])
        assert selected==json.loads((folder/'selection.json').read_text())['selected']
        saved=torch.load(folder/'predictions.pt',weights_only=False)
        for role in p:
            np.testing.assert_allclose(p[role],saved[role],rtol=1e-5,atol=1e-6)
            error=max(error,float(np.max(np.abs(p[role]-saved[role]))))
        rotations.append((c,p))
    values={'PLE':[],'PLE_rotation_mix':[]}
    validation={n:[] for n in values}
    weights=json.loads((unit/'ri16b_rotation_weights.json').read_text())
    assert len(weights)==5
    for c,p in rotations:
        values['PLE'].append(p['sc'])
        validation['PLE'].append(metrics(p['va'],c,'va'))
        w=min(np.linspace(0,1,11),key=lambda w:metrics((1-w)*c['enet_va']+w*p['va'],c,'va')['cohort_mae'])
        old=next(v for v in weights if v['validation_group']==c.get('validation_group',0))
        assert abs(w-old['weight'])<1e-12
        values['PLE_rotation_mix'].append((1-w)*c['enet_sc']+w*p['sc'])
        validation['PLE_rotation_mix'].append(metrics((1-w)*c['enet_va']+w*p['va'],c,'va'))
    exported=torch.load(unit/'ri16b_predictions.pt',weights_only=False)
    rows=json.loads((unit/'ri16b_results.json').read_text())
    assert len(rows)==3
    for name,parts in values.items():
        p=np.mean(parts,axis=0)
        np.testing.assert_allclose(p,exported[name],rtol=1e-5,atol=1e-6)
        row=next(v for v in rows if v['model']=='RI16B_'+name)
        assert 'not validation' in row['val_scope']
        for k,v in metrics(p,base,'sc').items():
            assert abs(v-row['score'][k])<1e-4
            assert abs(np.mean([v0[k] for v0 in validation[name]])-row['val'][k])<1e-4
    reference=next(v for v in rows if v['model']=='RI16B_rotation0_PLE')
    parent=next(v for v in json.loads((unit/'ri18b_results.json').read_text()) if v['model']=='RI18B_ple8')
    for role in ['va','sc']:
        for k,v in metrics(p0[role],base,role).items():
            assert abs(v-reference['val' if role=='va' else 'score'][k])<1e-8
            assert abs(v-parent['val' if role=='va' else 'score'][k])<1e-8
    result=dict(unit=unit.name,input_sha256=fingerprint,passed=True,max_member_prediction_difference=error,
                own_rotation_selection_replayed=True,final_aggregation_replayed=True,parent_reference_reused_exactly=True,fit_only_bins_recomputed=True)
    write_json(result,audit)
    print(unit.name+' RI16B member/selection/aggregation replay PASS',flush=True)
    return result


def main():
    """Audit only complete units and report coverage explicitly."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    run=Path(args.run)
    manifest=json.loads((run/'ri16b_manifest.json').read_text())
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.10)
    reports=[verify(run/f's{u//5}_f{u%5}',manifest) for u in range(15)
             if (run/f's{u//5}_f{u%5}'/'ri16b_results.json').exists()]
    write_json(dict(completed_units=len(reports),expected_units=15,units=reports),run/'ri16b_replay_audits.json')


if __name__=='__main__':
    main()
