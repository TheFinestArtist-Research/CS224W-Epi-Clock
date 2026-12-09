"""Concurrent CPU baselines and fixed-rule scoring for the registered RI queue."""
import os
os.environ['OMP_NUM_THREADS'] = '8'
os.environ['OPENBLAS_NUM_THREADS'] = '8'
import sys, time, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from final_push_common_ac import fit_ridge_grouped_cv, cohort_mean_mae
from data import horvath_inverse
from config import ADULT_AGE
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


def metrics(p, c, role):
    """Measure cohort and pooled year-scale errors for one frozen prediction."""
    err = horvath_inverse(p, ADULT_AGE) - c['age_' + role]
    return {'cohort_mae': cohort_mean_mae(err, c['cohorts_' + role]),
            'pooled_mae': float(np.mean(np.abs(err)))}


def write_json(value, path):
    """Atomically persist a completed CPU unit."""
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def cpu_unit(unit, c):
    """Fit CPU references using fitting data and select configurations by validation alone."""
    destination = unit / 'cpu_results.json'
    if destination.exists():
        return
    rows = []
    # Cohort labels are persisted from fitting rows, never scoring labels.
    groups = c['cohorts_fit']
    ridge, _, _, info = fit_ridge_grouped_cv(c['x_fit'], c['y_fit'].numpy(), groups)
    for name, pv, ps in [('ridge_support', ridge(c['x_va']), ridge(c['x_sc'])),
                         ('enet', c['enet_va'], c['enet_sc'])]:
        rows.append(dict(model=name, val=metrics(pv,c,'va'), score=metrics(ps,c,'sc')))
    candidates = []
    for leaves in [7,15]:
        model = HistGradientBoostingRegressor(max_iter=300, max_leaf_nodes=leaves,
                 learning_rate=.05, l2_regularization=10., early_stopping=False, random_state=42)
        model.fit(c['x_fit'].numpy(), c['y_fit'].numpy())
        pv = model.predict(c['x_va'].numpy())
        candidates.append((metrics(pv,c,'va')['cohort_mae'], leaves, model, pv))
    _, leaves, model, pv = min(candidates, key=lambda a:a[0])
    rows.append(dict(model='RI15_histboost_exploratory', leaves=leaves,
                     val=metrics(pv,c,'va'), score=metrics(model.predict(c['x_sc'].numpy()),c,'sc')))
    write_json(rows,destination)


def main():
    """Watch completed preparation caches while GPU training continues."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args=parser.parse_args()
    run=Path(args.run)
    torch.set_num_threads(8)
    with threadpool_limits(limits=8):
        while not (run/'STOP').exists():
            for unit in sorted(run.glob('s*_f*')):
                cp=unit/'prepared.pt'
                if cp.exists() and not (unit/'cpu_results.json').exists():
                    c=torch.load(cp,weights_only=False)
                    if 'cohorts_fit' not in c:
                        folds=pd.read_csv(ROOT/'results/splits/outer_folds.csv',index_col=0)
                        c['cohorts_fit']=folds['cohort'].to_numpy()[c['rows']['fit']]
                    print('CPU starting '+unit.name,flush=True)
                    cpu_unit(unit,c)
                    print('CPU completed '+unit.name,flush=True)
            time.sleep(10)


if __name__=='__main__':
    main()
