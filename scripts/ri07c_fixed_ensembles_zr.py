"""Post-hoc registered fixed-weight combinations of fully replayed rotation parents."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import metrics,write_json

RECIPES={'HuberMLP_PLE_MSE_half':{'HuberMLP':.5,'PLE_MSE':.5},
         'HuberMLP_PLE_Huber_half':{'HuberMLP':.5,'PLE_Huber':.5},
         'HuberMLP_PLE_MSE_Huber_thirds':{'HuberMLP':1/3,'PLE_MSE':1/3,'PLE_Huber':1/3}}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--register-only',action='store_true');a=p.parse_args();run=Path(a.run)
    files=['ri16_predictions.pt','ri16b_predictions.pt','ri18d_predictions.pt','ri16_replay_audit.json','ri16b_replay_audit.json','ri18d_replay_audit.json','prepared.pt']
    pins={f's{i//5}_f{i%5}':{name:sha(run/f's{i//5}_f{i%5}'/name) for name in files} for i in range(15)}
    manifest=dict(units=15,recipes=RECIPES,neural_fits=0,
        exposure='Post-hoc: all15 parent predictions and complete parent outcomes already known; component choices are adaptive. Rules fixed before these mixture metrics are calculated. Not prospective confirmation.',
        space='Fixed convex combinations of five-rotation transformed-age predictions, then inverse transform to years',
        selection='No mixture-weight search, no scoring-based weight fitting, all three recipes retained; component selection used known development evidence',
        validation='No whole-ensemble validation computed; rotation members fit other members validation cohorts. Validation fields deliberately null.',
        scoring='Same15 internal scoring units, no outer-test or benchmark predictions',inputs=pins,source_sha256=sha(Path(__file__)))
    mp=run/'ri07c_manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest
    else:write_json(manifest,mp)
    if a.register_only:return
    for i in range(15):
        if (run/'STOP').exists():return
        unit=run/f's{i//5}_f{i%5}'
        if (unit/'ri07c_results.json').exists():continue
        for name in ['ri16_replay_audit.json','ri16b_replay_audit.json','ri18d_replay_audit.json']:assert json.loads((unit/name).read_text())['passed']
        values={}
        for alias,filename,key in [('HuberMLP','ri16_predictions.pt','HuberMLP'),('PLE_MSE','ri16b_predictions.pt','PLE'),('PLE_Huber','ri18d_predictions.pt','PLE_Huber')]:
            values[alias]=torch.load(unit/filename,weights_only=False,map_location='cpu')[key]
        c=torch.load(unit/'prepared.pt',weights_only=False,map_location='cpu');n=len(c['rows']['sc'])
        assert all(v.shape==(n,) and np.isfinite(v).all() for v in values.values())
        rows=[];exports={}
        for name,weights in RECIPES.items():
            assert abs(sum(weights.values())-1)<1e-12
            pred=sum(values[k]*w for k,w in weights.items());exports[name]=pred
            # Bound a convex mixture pointwise in transformed space before evaluating years.
            stack=np.stack([values[k] for k in weights]);assert np.all(pred>=stack.min(0)-1e-6) and np.all(pred<=stack.max(0)+1e-6)
            rows.append(dict(model='RI07C_'+name,weights=weights,val=dict(cohort_mae=None,pooled_mae=None),val_scope='Not evaluated: no valid held cohort remains for whole-ensemble validation',score=metrics(pred,c,'sc')))
        assert all(sha(unit/name)==digest for name,digest in pins[unit.name].items())
        runner.atomic(exports,unit/'ri07c_predictions.pt');write_json(rows,unit/'ri07c_results.json');print(unit.name+' fixed rotation-parent ensembles complete',flush=True)

if __name__=='__main__':main()
