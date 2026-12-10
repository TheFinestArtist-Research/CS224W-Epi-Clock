"""Score completed development units using validation-only fixed selection rules."""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).parent))
from ri_continuous_zr import make_model,prediction
from ri_cpu_zr import metrics,write_json


def score_unit(unit, manifest):
    """Select configurations on validation, then export internal scoring predictions once."""
    if (unit/'neural_results.json').exists():
        return
    cfgs=manifest['configs']
    if not all((unit/f'{cfg["id"]}_r{rep}'/'done.pt').exists() for cfg in cfgs for rep in range(3)):
        return
    c=torch.load(unit/'prepared.pt',weights_only=False)
    predictions={}
    torch.set_num_threads(2)
    for cfg in cfgs:
        members={role:[] for role in ['va','sc']}
        for rep in range(3):
            ck=torch.load(unit/f'{cfg["id"]}_r{rep}'/'best.pt',weights_only=False,map_location='cpu')
            model=make_model(c['x_fit'].shape[1],cfg)
            model.load_state_dict(ck['model'])
            model.eval()
            with torch.no_grad():
                for role in members:
                    p=torch.cat([prediction(model,x,cfg['kind']).mean(1) for x in c['x_'+role].split(256)]).numpy()
                    members[role].append(p*c['sd']+c['mean'])
        predictions[cfg['id']]={role:np.mean(v,axis=0) for role,v in members.items()}
    rows=[]
    export=[]
    for family in ['RI18','RI02','RI05','RI19']:
        candidates=[cfg['id'] for cfg in cfgs if cfg['id'].startswith(family+'_')]
        chosen=min(candidates,key=lambda name:metrics(predictions[name]['va'],c,'va')['cohort_mae'])
        p=predictions[chosen]
        rows.append(dict(model=family,selected=chosen,val=metrics(p['va'],c,'va'),score=metrics(p['sc'],c,'sc')))
        # Weight selection uses only validation; the endpoint w=0 preserves the EN candidate.
        weights=np.linspace(0,1,11)
        w=min(weights,key=lambda w:metrics((1-w)*c['enet_va']+w*p['va'],c,'va')['cohort_mae'])
        for tag,weight in [('validation_blend',float(w)),('fixed_half',.5)]:
            rows.append(dict(model=family+'_'+tag,weight=weight,
                val=metrics((1-weight)*c['enet_va']+weight*p['va'],c,'va'),
                score=metrics((1-weight)*c['enet_sc']+weight*p['sc'],c,'sc')))
        for role in ['va','sc']:
            export.append(pd.DataFrame(dict(row=c['rows'][role],role=role,model=family,
                        prediction_transformed=p[role],age=c['age_'+role],cohort=c['cohorts_'+role])))
    pd.concat(export).to_csv(unit/'selected_predictions.csv',index=False)
    write_json(rows,unit/'neural_results.json')
    print('Scored '+unit.name,flush=True)


def main():
    """Wait for completed units without influencing the frozen training queue."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    run=Path(args.run)
    manifest=json.loads((run/'manifest.json').read_text())
    while not (run/'STOP').exists():
        for unit in sorted(run.glob('s*_f*')):
            score_unit(unit,manifest)
        records=[]
        for unit in sorted(run.glob('s*_f*')):
            for name in ['cpu_results.json','neural_results.json','graph_results.json','ri21_results.json','ri15_results.json','ri01_results.json','ri18b_results.json','ri07b_results.json','ri16_results.json','ri01b_results.json','ri16b_results.json','ri09d_results.json','ri18d_results.json','ri21b_results.json','ri11d_results.json','ri07c_results.json','ri04d_results.json','ri05e_results.json','ri01c_results.json','ri18f_results.json']:
                if (unit/name).exists():
                    for row in json.loads((unit/name).read_text()):
                        records.append(dict(unit=unit.name,model=row['model'],
                            val_cohort_mae=row['val']['cohort_mae'],score_cohort_mae=row['score']['cohort_mae'],
                            score_pooled_mae=row['score']['pooled_mae']))
        if records:
            dest=run/'summary.csv'
            pd.DataFrame(records).to_csv(dest.with_suffix('.tmp'),index=False)
            dest.with_suffix('.tmp').replace(dest)
        time.sleep(10)


if __name__=='__main__':
    main()
