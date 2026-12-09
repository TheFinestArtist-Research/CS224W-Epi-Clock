"""Independently replay neural development selections and recorded predictions."""
import sys,json,argparse,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import metrics,write_json


def input_digest(unit,manifest):
    """Bind replay verification to exact model, prepared-input and output files."""
    paths=[unit/'prepared.pt',unit/'neural_results.json',unit/'selected_predictions.csv']
    paths += [unit/f'{cfg["id"]}_r{rep}'/'best.pt' for cfg in manifest['configs'] for rep in range(3)]
    digest=hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(unit)).encode())
        with path.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):
                digest.update(block)
    return digest.hexdigest()


def replay(unit,manifest):
    """Recompute all validation choices and selected predictions from saved weights."""
    c=torch.load(unit/'prepared.pt',weights_only=False)
    recorded=json.loads((unit/'neural_results.json').read_text())
    saved=pd.read_csv(unit/'selected_predictions.csv')
    outputs={}
    for cfg in manifest['configs']:
        members={role:[] for role in ['va','sc']}
        for rep in range(3):
            ck=torch.load(unit/f'{cfg["id"]}_r{rep}'/'best.pt',weights_only=False,map_location='cpu')
            assert ck['cfg']==cfg
            assert np.isfinite(ck['best'])
            model=runner.make_model(c['x_fit'].shape[1],cfg)
            model.load_state_dict(ck['model'])
            model.eval()
            with torch.no_grad():
                for role in members:
                    p=torch.cat([runner.prediction(model,x,cfg['kind']).mean(1)
                                 for x in c['x_'+role].split(256)]).numpy()
                    members[role].append(p*c['sd']+c['mean'])
        outputs[cfg['id']]={role:np.mean(v,axis=0) for role,v in members.items()}
    errors=[]
    for family in ['RI18','RI02','RI05','RI19']:
        choices=[cfg['id'] for cfg in manifest['configs'] if cfg['id'].startswith(family+'_')]
        chosen=min(choices,key=lambda key:metrics(outputs[key]['va'],c,'va')['cohort_mae'])
        row=next(r for r in recorded if r['model']==family)
        assert chosen==row['selected']
        for role in ['va','sc']:
            pred=outputs[chosen][role]
            table=saved[(saved['model']==family)&(saved['role']==role)]
            np.testing.assert_array_equal(table['row'],c['rows'][role])
            np.testing.assert_allclose(table['prediction_transformed'],pred,rtol=1e-5,atol=1e-6)
            recomputed=metrics(pred,c,role)
            for metric in ['cohort_mae','pooled_mae']:
                assert abs(recomputed[metric]-row['val' if role=='va' else 'score'][metric])<1e-5
            errors.append(float(np.max(np.abs(table['prediction_transformed'].to_numpy()-pred))))
        grid=np.linspace(0,1,11)
        w=min(grid,key=lambda w:metrics((1-w)*c['enet_va']+w*outputs[chosen]['va'],c,'va')['cohort_mae'])
        for suffix,weight in [('validation_blend',float(w)),('fixed_half',.5)]:
            row=next(r for r in recorded if r['model']==family+'_'+suffix)
            assert row['weight']==weight
            for role in ['va','sc']:
                p=(1-weight)*c['enet_'+role]+weight*outputs[chosen][role]
                for metric,value in metrics(p,c,role).items():
                    assert abs(value-row['val' if role=='va' else 'score'][metric])<1e-5
    report=dict(unit=unit.name,candidate_validation_selection_reproduced=True,
                selected_prediction_exports_reproduced=True,blend_weights_validation_only=True,
                max_transformed_prediction_difference=max(errors),n_candidates=len(manifest['configs']),
                input_sha256=input_digest(unit,manifest))
    write_json(report,unit/'replay_audit.json')
    print(unit.name+' full selection/prediction replay PASS',flush=True)
    return report


def main():
    """Audit all completed internal development units without updating any model choices."""
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--only-new',action='store_true')
    args=p.parse_args()
    run=Path(args.run)
    manifest=json.loads((run/'manifest.json').read_text())
    torch.set_num_threads(2)
    reports=[]
    for unit in sorted(run.glob('s*_f*')):
        if (unit/'neural_results.json').exists():
            cached=unit/'replay_audit.json'
            if args.only_new and cached.exists():
                previous=json.loads(cached.read_text())
                if previous.get('input_sha256')==input_digest(unit,manifest):
                    reports.append(previous)
                    continue
            reports.append(replay(unit,manifest))
    write_json(reports,run/'replay_audits.json')


if __name__=='__main__':
    main()
