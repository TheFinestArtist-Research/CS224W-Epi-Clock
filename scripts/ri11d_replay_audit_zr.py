"""Independent fixed-linear-parent coefficient, inference and OOF assembly audit."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import write_json
from data import study_groups,donor_ids

def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-9)
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();run=Path(a.run)
    samples=pd.read_csv(runner.ROOT.parent/'data/processed/train_common_samples.tsv',sep='\t',index_col=0);ages=samples.Age.to_numpy(float);groups=study_groups(samples);donors=donor_ids(samples).astype(str)
    reports=[];manifest=json.loads((run/'ri11d_parent_manifest.json').read_text());converged=0
    assert manifest['source_sha256']==hashlib.sha256(Path(__file__).with_name('ri11d_linear_parent_zr.py').read_bytes()).hexdigest()
    for i in range(15):
        unit=run/f's{i//5}_f{i%5}';marker=unit/'ri11d_parent_complete.json'
        if not marker.exists():continue
        base=torch.load(unit/'prepared.pt',weights_only=False,map_location='cpu');artifact=torch.load(unit/'ri11d_parent_artifacts.pt',weights_only=False,map_location='cpu');fit=base['rows']['fit'];index={int(r):j for j,r in enumerate(fit)};oof=np.empty(len(fit));ooff=np.empty(len(fit));coverage=np.zeros(len(fit),int);hashes={}
        for part in ['cf0','cf1','cf2','full']:
            path=unit/'RI09D'/part/'prepared.pt';digest=hashlib.sha256(path.read_bytes()).hexdigest();assert digest==manifest['inputs'][str(path.relative_to(run))]
            c=torch.load(path,weights_only=False,map_location='cpu');statepath=unit/'RI11D'/part/'last.pt';s=torch.load(statepath,weights_only=False,map_location='cpu')
            assert s['terminal'] and s['cfg']['input_sha256']==digest and s['cfg']['alpha']==c['enet']['alpha'] and 0<s['iterations']<=20000
            tr=c['rows']['fit'];y=ages[tr];yf=np.where(y<=20,np.log(y+1)-np.log(21),(y-20)/21);x=c['x_fit'].numpy().astype(float);coef=s['coef'];intercept=s['intercept']
            residual=x@coef+intercept-yf;assert abs(residual.mean())<1e-10
            grad=x.T@residual/len(x)+s['cfg']['alpha']*.5*coef;penalty=s['cfg']['alpha']*.5
            # Report KKT residual rather than asserting universal convergence at a capped fit.
            kkt=float(np.max(np.where(coef!=0,np.abs(grad+penalty*np.sign(coef)),np.maximum(np.abs(grad)-penalty,0))))
            if s['converged']:
                converged+=1;assert s['dual_gap']<=s['cfg']['tol']*np.mean((yf-yf.mean())**2)+1e-8
            saved=torch.load(unit/'RI11D'/part/'predictions.pt',weights_only=False,map_location='cpu')
            roles=['va','sc'] if part=='full' else ['pred']
            for role in roles:
                rr=c['rows'][role]
                for labels in [np.arange(len(ages)),groups,donors]:assert not np.intersect1d(labels[tr],labels[rr]).size
                f=c['x_'+role].numpy().astype(float)@coef+intercept;pred=np.where(f<=0,21*np.exp(f)-1,21*f+20)
                close(f,saved[role]['transformed']);close(pred,saved[role]['age'])
                if part=='full':close(f,artifact['full'][role]['transformed']);close(pred,artifact['full'][role]['age']);np.testing.assert_array_equal(rr,base['rows'][role])
                else:
                    positions=np.array([index[int(r)] for r in rr]);coverage[positions]+=1;oof[positions]=pred;ooff[positions]=f
            if part!='full':np.testing.assert_array_equal(np.sort(np.r_[tr,c['rows']['pred']]),np.sort(fit))
            hashes[str(statepath.relative_to(unit))]=hashlib.sha256(statepath.read_bytes()).hexdigest()
            reports.append(dict(unit=unit.name,part=part,converged=s['converged'],iterations=s['iterations'],kkt_residual=kkt))
        np.testing.assert_array_equal(coverage,np.ones(len(fit)));np.testing.assert_array_equal(artifact['coverage'],coverage);close(oof,artifact['oof_age']);close(ooff,artifact['oof_transformed']);close(ages[fit]-oof,artifact['residual_years'])
        write_json(dict(unit=unit.name,passed=True,parent_hashes=hashes,artifact_sha256=hashlib.sha256((unit/'ri11d_parent_artifacts.pt').read_bytes()).hexdigest()),unit/'ri11d_replay_audit.json');print(unit.name+' independent linear-parent replay PASS',flush=True)
    write_json(dict(completed_parents=len(reports),expected_parents=60,all_passed=len(reports)==60,converged=converged,capped=len(reports)-converged,records=reports),run/'ri11d_replay_audits.json')

if __name__=='__main__':main()
