"""Check fixed-configuration EN refinements against their weighted fitting objective."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import write_json,metrics


def objective(x,y,weights,coef,intercept,cfg):
    """Use sklearn's mean-one sample-weight elastic-net objective convention."""
    residual=y-x@coef-intercept
    return float(np.average(residual**2,weights=weights)/2+
        cfg['alpha']*cfg['l1_ratio']*np.abs(coef).sum()+
        cfg['alpha']*(1-cfg['l1_ratio'])*np.square(coef).sum()/2)


def verify(unit,cohorts):
    """Audit published blocks only, preserving unfinished status and parent provenance."""
    base=torch.load(unit/'prepared.pt',weights_only=False)
    panels={'support':base,'pooled2000':torch.load(unit/'ri21_prepared.pt',weights_only=False)['pooled2000']}
    reports=[]
    for cp in sorted(unit.glob('RI01B_*/last.pt')):
        name=cp.parent.name
        parent_name=name.removeprefix('RI01B_')
        state=torch.load(cp,weights_only=True)
        parent=torch.load(unit/parent_name/'last.pt',weights_only=True)
        assert state['config']==parent['best_config']
        assert state['weighted']==parent['weighted']
        c=panels['pooled2000' if parent_name.endswith('pooled2000') else 'support']
        groups=cohorts[base['rows']['fit']]
        _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True)
        weights=len(groups)/(len(counts)*counts[inverse]) if state['weighted'] else np.ones(len(groups))
        x=c['x_fit'].numpy().astype(np.float64)
        y=c['y_fit'].numpy().astype(np.float64)
        before=objective(x,y,weights,parent['best_coef'].numpy(),parent['best_intercept'],state['config'])
        after=objective(x,y,weights,state['coef'].numpy(),state['intercept'],state['config'])
        assert after<=before+1e-9, (unit.name,name,before,after)
        threshold=1e-6*np.average((y-np.average(y,weights=weights))**2,weights=weights)
        assert abs(threshold-state['dual_gap_threshold'])<1e-12
        assert state['converged']==bool(state['iterations']<5000 and state['dual_gap']<=threshold)
        if (unit/'ri01b_results.json').exists():
            row=next(v for v in json.loads((unit/'ri01b_results.json').read_text()) if v['model']==name)
            assert state['finished'] and row['converged']==state['converged']
            pred=torch.load(unit/f'{name}_predictions.pt',weights_only=False)
            for role in ['va','sc']:
                p=c['x_'+role].numpy()@state['coef'].numpy()+state['intercept']
                np.testing.assert_allclose(p,pred[role],rtol=1e-10,atol=1e-10)
                for k,v in metrics(p,c,role).items():
                    assert abs(v-row['val' if role=='va' else 'score'][k])<1e-8
        reports.append(dict(unit=unit.name,model=name,blocks=state['block']+1,
            parent_objective=before,current_objective=after,objective_reduction=before-after,
            dual_gap=state['dual_gap'],dual_gap_threshold=float(threshold),
            finished=state['finished'],converged=state['converged']))
    return reports


def main():
    """Audit numerical progress without selecting or inspecting unfinished scoring results."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    run=Path(args.run)
    samples=pd.read_csv(runner.ROOT.parent/'data/processed/train_common_samples.tsv',sep='\t',index_col=0)
    cohorts=pd.read_csv(runner.ROOT/'results/splits/outer_folds.csv',index_col=0).loc[samples.index,'cohort'].to_numpy()
    with threadpool_limits(limits=2):
        reports=[v for u in range(15) for v in verify(run/f's{u//5}_f{u%5}',cohorts)]
    write_json(dict(expected_refinements=60,audited_published_states=len(reports),states=reports),
               run/'ri01b_numerical_audits.json')
    print(json.dumps(dict(audited=len(reports),converged=sum(v['converged'] for v in reports),
                         objective_checks_passed=True)),flush=True)


if __name__=='__main__':
    main()
