"""RI-07B fixed and validation-selected EN/MLP/TabM mixtures on frozen predictions."""
import sys,json,argparse,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import metrics,write_json


def run_unit(unit,grid):
    """Choose a mixture on validation only and evaluate its frozen scoring prediction."""
    if (unit/'ri07b_results.json').exists():
        return
    c=torch.load(unit/'prepared.pt',weights_only=False)
    table=pd.read_csv(unit/'selected_predictions.csv')
    parent_info=json.loads((unit/'neural_results.json').read_text())
    parents={}
    for role in ['va','sc']:
        values=[c['enet_'+role].astype(np.float64)]
        for family in ['RI02','RI18']:
            rows=table[(table['role']==role)&(table['model']==family)]
            np.testing.assert_array_equal(rows['row'].to_numpy(),c['rows'][role])
            # Restore the exact float32 parent predictions represented by the CSV.
            values.append(rows['prediction_transformed'].to_numpy(dtype=np.float32).astype(np.float64))
        parents[role]=np.stack(values,axis=1)
    chosen=min(grid,key=lambda w:metrics(parents['va']@np.asarray(w),c,'va')['cohort_mae'])
    arms=[('RI07B_fixed3',(1/3,1/3,1/3)),('RI07B_fixed_nn_half',(0.,.5,.5)),
          ('RI07B_validation_blend',chosen)]
    rows=[]
    pred={}
    for name,weights in arms:
        p={role:parents[role]@np.asarray(weights) for role in ['va','sc']}
        row=dict(model=name,weights=dict(zip(['enet','mlp','tabm'],map(float,weights))),
                 weight=float(1-weights[0]),val=metrics(p['va'],c,'va'),score=metrics(p['sc'],c,'sc'))
        rows.append(row)
        pred[name]=p
    assert rows[-1]['val']['cohort_mae']<=metrics(c['enet_va'],c,'va')['cohort_mae']+1e-6
    runner.atomic(pred,unit/'ri07b_predictions.pt')
    write_json(dict(parent_configs={r['model']:r.get('selected') for r in parent_info if r['model'] in ['RI02','RI18']},
                    source_csv_sha256=hashlib.sha256((unit/'selected_predictions.csv').read_bytes()).hexdigest()),
               unit/'ri07b_provenance.json')
    write_json(rows,unit/'ri07b_results.json')


def main():
    """Register the same three fixed mixture rules for all 15 development units."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    run=Path(args.run)
    grid=sorted([(i/4,j/4,(4-i-j)/4) for i in range(5) for j in range(5-i)],
                key=lambda w:(-w[0],-w[1],-w[2]))
    manifest=dict(parents=['original_enet','RI02_selected_mlp_3rep','RI18_selected_tabm_3rep'],
         fixed_weights=[[1/3,1/3,1/3],[0.,.5,.5]],validation_simplex_grid=grid,
         selection='Cohort-mean validation MAE in years; ties prioritize original EN weight',
         coordinate='Average transformed-age predictions, then Horvath inverse',units=15,split_seeds=[0,1,2],
         exposure='Registered after the CPU round and partial initial neural development scoring; exploratory ensemble extension',
         source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    # Use JSON-normalized list shapes so a resumed manifest compares identically.
    manifest=json.loads(json.dumps(manifest))
    mp=run/'ri07b_manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise RuntimeError('RI07B manifest mismatch')
    if not mp.exists():
        write_json(manifest,mp)
    if not all((run/f's{u//5}_f{u%5}'/'neural_results.json').exists() for u in range(15)):
        print('RI07B registered; waiting for complete initial prediction exports.',flush=True)
        return
    for u in range(15):
        run_unit(run/f's{u//5}_f{u%5}',grid)
    print('RI07B complete on all 15 units.',flush=True)


if __name__=='__main__':
    main()
