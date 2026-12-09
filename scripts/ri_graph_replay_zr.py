"""Replay completed small-GCN controls without changing any selected graph or LR."""
import sys,json,argparse
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
from ri_graph_zr import GraphClock
from ri_cpu_zr import metrics,write_json


def verify(unit):
    """Recompute both LR candidates and the saved predictions for every graph arm."""
    c=torch.load(unit/'prepared.pt',weights_only=False)
    graphs=torch.load(unit/'graphs_ri03.pt',weights_only=True)
    recorded=json.loads((unit/'graph_results.json').read_text())
    exported=torch.load(unit/'graph_predictions.pt',weights_only=False)
    errors=[]
    exact=[]
    for kind in graphs:
        candidates=[]
        for lr in [.001,.0003]:
            cfg_id=f'RI03_{kind}_{lr}'
            members={role:[] for role in ['va','sc']}
            for rep in range(3):
                folder=unit/f'{cfg_id}_r{rep}'
                assert (folder/'done.pt').exists()
                ck=torch.load(folder/'best.pt',weights_only=False,map_location='cpu')
                model=GraphClock(c['x_fit'].shape[1],graphs[kind]).cuda()
                model.load_state_dict(ck['model'])
                model.eval()
                with torch.no_grad():
                    for role in members:
                        p=torch.cat([model(x.cuda()) for x in c['x_'+role].split(128)]).cpu().numpy()
                        members[role].append(p*c['sd']+c['mean'])
                del model
                torch.cuda.empty_cache()
            pred={role:np.mean(v,axis=0) for role,v in members.items()}
            candidates.append((metrics(pred['va'],c,'va')['cohort_mae'],cfg_id,pred))
        row=next(r for r in recorded if r['model']=='RI03_'+kind)
        minimum=min(candidates,key=lambda item:item[0])
        chosen=next(item for item in candidates if item[1]==row['selected'])
        exact.append(chosen[1]==minimum[1])
        if chosen[0]-minimum[0]>1e-4:
            raise RuntimeError('Recorded graph LR does not reproduce validation selection')
        pred=chosen[2]
        for role in ['va','sc']:
            np.testing.assert_allclose(pred[role],exported[kind][role],rtol=1e-5,atol=1e-6)
            errors.append(float(np.max(np.abs(pred[role]-exported[kind][role]))))
            for metric,value in metrics(pred[role],c,role).items():
                assert abs(value-row['val' if role=='va' else 'score'][metric])<1e-4
    report=dict(unit=unit.name,graph_weights_replayed=True,validation_selection_within_tolerance=True,
                exact_lr_choices=all(exact),max_transformed_prediction_difference=max(errors),
                tolerance_note='GPU scatter rounding allowed; validation metric tolerance 1e-4 years')
    write_json(report,unit/'graph_replay_audit.json')
    print(unit.name+' graph selection/prediction replay PASS',flush=True)
    return report


def main():
    """Verify all 15 completed graph units before their aggregate comparison is reported."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    run=Path(args.run)
    if not all((run/f's{u//5}_f{u%5}'/'graph_results.json').exists() for u in range(15)):
        raise RuntimeError('All 15 graph units must be complete')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.2)
    reports=[verify(run/f's{u//5}_f{u%5}') for u in range(15)]
    write_json(reports,run/'graph_replay_audits.json')


if __name__=='__main__':
    main()
