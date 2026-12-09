"""Independent f64 matrix-mixture and year-metric replay for RI07-C."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();run=Path(a.run);m=json.loads((run/'ri07c_manifest.json').read_text());reports=[]
    assert m['source_sha256']==hashlib.sha256(Path(__file__).with_name('ri07c_fixed_ensembles_zr.py').read_bytes()).hexdigest()
    for i in range(15):
        unit=run/f's{i//5}_f{i%5}'
        assert all(hashlib.sha256((unit/name).read_bytes()).hexdigest()==digest for name,digest in m['inputs'][unit.name].items())
        arrays=[torch.load(unit/filename,weights_only=False,map_location='cpu')[key] for filename,key in [('ri16_predictions.pt','HuberMLP'),('ri16b_predictions.pt','PLE'),('ri18d_predictions.pt','PLE_Huber')]]
        matrix=np.stack(arrays).astype(float);exports=torch.load(unit/'ri07c_predictions.pt',weights_only=False,map_location='cpu');rows=json.loads((unit/'ri07c_results.json').read_text());c=torch.load(unit/'prepared.pt',weights_only=False,map_location='cpu');maximum=0.
        for name,weights in m['recipes'].items():
            w=np.array([weights.get(k,0.) for k in ['HuberMLP','PLE_MSE','PLE_Huber']]);f=w@matrix;actual=exports[name]
            np.testing.assert_allclose(f,actual,rtol=1e-6,atol=1e-6);maximum=max(maximum,float(np.max(np.abs(f-actual))))
            row=next(v for v in rows if v['model']=='RI07C_'+name);assert row['val']==dict(cohort_mae=None,pooled_mae=None) and row['weights']==weights
            # Recompute reported metrics from the exported float32 mixture exactly;
            # separate f64 mixture agreement above checks the combination arithmetic.
            z=np.asarray(actual,dtype=float);age=np.empty_like(z);low=z<=0;age[low]=21*np.exp(z[low])-1;age[~low]=21*z[~low]+20
            error=np.abs(age-c['age_sc']);g=c['cohorts_sc'];metrics=dict(pooled_mae=float(error.mean()),cohort_mae=float(np.mean([error[g==v].mean() for v in np.unique(g)])))
            assert all(abs(value-row['score'][key])<1e-9 for key,value in metrics.items())
        evidence=dict(unit=unit.name,passed=True,max_transformed_mixture_difference=maximum,files={name:hashlib.sha256((unit/name).read_bytes()).hexdigest() for name in ['ri07c_predictions.pt','ri07c_results.json']})
        write_json(evidence,unit/'ri07c_replay_audit.json');reports.append(evidence);print(unit.name+' fixed mixture independent replay PASS',flush=True)
    write_json(dict(all_passed=True,completed_units=15,units=reports),run/'ri07c_replay_audits.json')

if __name__=='__main__':main()
