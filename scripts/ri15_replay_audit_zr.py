"""Replay actual LightGBM ensembles and validation selections from saved model text."""
import sys,json,argparse
from pathlib import Path
import numpy as np
import torch
import lightgbm as lgb
sys.path.insert(0,str(Path(__file__).parent))
from ri_cpu_zr import metrics,write_json


def verify(unit,manifest):
    """Reconstruct each configuration and verify selection and exported scoring values."""
    base=torch.load(unit/'prepared.pt',weights_only=False)
    extended=torch.load(unit/'ri21_prepared.pt',weights_only=False)
    panels=dict(support=base,pooled2000=extended['pooled2000'])
    recorded=json.loads((unit/'ri15_results.json').read_text())
    differences=[]
    for panel,c in panels.items():
        candidates=[]
        for leaves in manifest['leaves']:
            for lr in manifest['lr']:
                cfg_id=f'l{leaves}_lr{lr}'
                members={role:[] for role in ['va','sc']}
                for rep in range(manifest['reps']):
                    folder=unit/f'RI15_lgbm_{panel}_{cfg_id}_r{rep}'
                    assert (folder/'done.pt').exists()
                    ck=torch.load(folder/'last.pt',weights_only=True)
                    assert ck['cfg']['leaves']==leaves and ck['cfg']['lr']==lr and ck['rep']==rep
                    model=lgb.Booster(model_str=ck['best_model'])
                    assert 0<model.current_iteration()<=manifest['block_trees']*(ck['block']+1)
                    for role in members:
                        members[role].append(model.predict(c['x_'+role].numpy(),num_threads=2))
                p={role:np.mean(v,axis=0) for role,v in members.items()}
                candidates.append((metrics(p['va'],c,'va')['cohort_mae'],cfg_id,p))
        _,chosen,p=min(candidates,key=lambda a:a[0])
        row=next(r for r in recorded if r['model']=='RI15_LightGBM_'+panel)
        assert row['selected']==chosen
        exported=torch.load(unit/f'ri15_{panel}_predictions.pt',weights_only=False)
        for role in ['va','sc']:
            np.testing.assert_allclose(p[role],exported[role],rtol=1e-12,atol=1e-12)
            differences.append(float(np.max(np.abs(p[role]-exported[role]))))
            expected=row['val' if role=='va' else 'score']
            for metric,value in metrics(p[role],c,role).items():
                assert abs(expected[metric]-value)<1e-9
    report=dict(unit=unit.name,model_text_replayed=True,validation_configuration_selection_reproduced=True,
                ensemble_predictions_reproduced=True,max_prediction_difference=max(differences))
    write_json(report,unit/'ri15_replay_audit.json')
    print(unit.name+' LightGBM full replay PASS',flush=True)
    return report


def main():
    """Audit completed CPU experiments without changing their registered decisions."""
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    args=p.parse_args()
    run=Path(args.run)
    manifest=json.loads((run/'ri15_manifest.json').read_text())
    torch.set_num_threads(2)
    reports=[]
    for unit in sorted(run.glob('s*_f*')):
        if (unit/'ri15_results.json').exists():
            reports.append(verify(unit,manifest))
    write_json(reports,run/'ri15_replay_audits.json')


if __name__=='__main__':
    main()
