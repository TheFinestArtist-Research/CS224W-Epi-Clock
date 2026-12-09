"""Replay completed EN selections and report convergence limits without retuning."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
from ri_cpu_zr import metrics,write_json


def verify(unit):
    """Check all logged validation choices and selected linear-model predictions."""
    base=torch.load(unit/'prepared.pt',weights_only=False)
    panels={'support':base,'pooled2000':torch.load(unit/'ri21_prepared.pt',weights_only=False)['pooled2000']}
    rows=json.loads((unit/'ri01_results.json').read_text())
    assert len(rows)==4
    reports=[]
    for row in rows:
        name=row['model']
        panel='pooled2000' if name.endswith('pooled2000') else 'support'
        c=panels[panel]
        folder=unit/name
        assert (folder/'done.pt').exists()
        state=torch.load(folder/'last.pt',weights_only=True)
        assert state['step']==47
        events={v['step']:v for v in map(json.loads,(folder/'events.jsonl').read_text().splitlines()) if 'step' in v}
        assert sorted(events)==list(range(48))
        best=float('inf')
        chosen=None
        for v in events.values():
            if v['val_cohort_mae']<best-1e-7:
                best=v['val_cohort_mae']
                chosen=v
        expected={'alpha':chosen['alpha'],'l1_ratio':chosen['l1_ratio']}
        assert expected==state['best_config']==row['selected']
        assert abs(best-state['best'])<1e-10
        p={r:c['x_'+r].numpy()@state['best_coef'].numpy()+state['best_intercept'] for r in ['va','sc']}
        saved=torch.load(unit/f'{name}_predictions.pt',weights_only=False)
        for role in p:
            np.testing.assert_allclose(p[role],saved[role],rtol=1e-10,atol=1e-10)
            for metric,value in metrics(p[role],c,role).items():
                assert abs(value-row['val' if role=='va' else 'score'][metric])<1e-8
        reports.append(dict(model=name,selected_step=chosen['step'],selected_iterations=chosen['iterations'],
            selected_iteration_cap_reached=chosen['iterations']>=5000,
            capped_candidates=sum(v['iterations']>=5000 for v in events.values()),
            candidates=48,prediction_replay=True,logged_validation_selection_replayed=True,
            caveat='Capped candidates are retained as registered; no convergence claim or silent refit'))
    result=dict(unit=unit.name,methods=reports)
    write_json(result,unit/'ri01_replay_audit.json')
    print(unit.name+' EN replay PASS',flush=True)
    return result


def main():
    """Audit available completed units; never publish them as a full comparison early."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    run=Path(args.run)
    torch.set_num_threads(2)
    results=[verify(run/f's{u//5}_f{u%5}') for u in range(15)
             if (run/f's{u//5}_f{u%5}'/'ri01_results.json').exists()]
    write_json(dict(completed_units=len(results),expected_units=15,units=results),run/'ri01_replay_audits.json')


if __name__=='__main__':
    main()
