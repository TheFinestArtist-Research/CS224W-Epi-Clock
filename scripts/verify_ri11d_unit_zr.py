"""Verify matched correction controls, scoring isolation and frozen-parent checksum guards."""
import hashlib,json,sys,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri11d_corrections_zr as correction


def main():
    """Mock tested neural optimization and check the production unit orchestration."""
    fits=[];predictions=[];gates=[];score_reads=[]
    mode=['valid']
    real_epochs=[3,5,2]
    n=64;v=np.arange(64,88);s=np.arange(88,112)
    frame=pd.DataFrame(dict(Age=np.r_[np.full(n,32.),np.full(24,30.),np.full(24,27.)],
                            cohort_for_ri09d=np.repeat(['fit','validation','score'],[64,24,24])))
    class Access:
        """Scoring ages can be read only after fifteen fits, five predictions and two gates."""
        def __getitem__(self,rows):
            if np.intersect1d(rows,s).size:
                assert len(fits)==15 and len(predictions)==5 and len(gates)==2
                score_reads.append(1)
            return frame.iloc[rows]
    class Samples:
        iloc=Access()
    def create(root):
        unit=root/'s0_f0';unit.mkdir(parents=True)
        full=dict(x_fit=torch.randn(64,12),x_va=torch.randn(24,12),x_sc=torch.randn(24,12),
                  rows=dict(fit=np.arange(64),va=v,sc=s))
        records=[]
        for part in ['cf0','cf1','cf2','full']:
            folder=unit/'RI09D'/part;folder.mkdir(parents=True)
            correction.runner.atomic(full if part=='full' else {'synthetic_part':part},folder/'prepared.pt')
            hashes=[]
            for rep in range(3):
                path=folder/'models'/f'r{rep}'/'inference.pt';path.parent.mkdir(parents=True)
                correction.runner.atomic(dict(part=part,rep=rep),path)
                hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
            records.append(dict(part=part,inference_sha256=hashes,
                input_sha256=hashlib.sha256((folder/'prepared.pt').read_bytes()).hexdigest()))
        correction.write_json(dict(parents=records),unit/'ri09d_parent_complete.json')
        correction.runner.atomic(dict(rows=full['rows'],coverage=np.ones(64),oof_age=np.full(64,30.),residual_years=np.full(64,2.),
            full={r:dict(age=np.full(24,27.)) for r in ['va','sc']}),unit/'ri11d_parent_artifacts.pt')
        edge=torch.tensor([[0,1],[1,0]],dtype=torch.long)
        correction.runner.atomic({a:edge for a in ['real','rewired','er','empty']},unit/'ri09d_correction_graphs.pt')
        parent_hashes={}
        for part in ['cf0','cf1','cf2','full']:
            path=unit/'RI11D'/part/'last.pt';path.parent.mkdir(parents=True)
            correction.runner.atomic(dict(part=part,cfg=dict(input_sha256=hashlib.sha256((unit/'RI09D'/part/'prepared.pt').read_bytes()).hexdigest())),path)
            parent_hashes[str(path.relative_to(unit))]=hashlib.sha256(path.read_bytes()).hexdigest()
        correction.write_json(dict(passed=True,parent_hashes=parent_hashes,
            artifact_sha256=hashlib.sha256((unit/'ri11d_parent_artifacts.pt').read_bytes()).hexdigest()),unit/'ri11d_replay_audit.json')
        return unit
    def fit(c,cfg,edge,folder,seed,stop,device='cuda'):
        """Check inherited epochs and paired initialization seeds, without selecting controls."""
        arm=cfg['arm'];rep=int(folder.name.rsplit('_r',1)[1])
        assert seed==242000+rep
        assert cfg['early_stopping']==(arm in ['real','mlp'])
        assert cfg['epochs']==(500 if cfg['early_stopping'] else real_epochs[rep])
        fits.append((arm,rep));folder.mkdir(parents=True,exist_ok=True)
        correction.runner.atomic(dict(epoch=real_epochs[rep]-1),folder/'best.pt')
        if mode[0]=='tamper' and len(fits)==1:
            (folder.parent/'RI11D/full/last.pt').write_bytes(b'synthetic mutation')
        return not (mode[0]=='incomplete' and len(fits)==15)
    def predict(c,arm,edge,folders):
        """Make control validation favor off while requiring the inherited real gate."""
        predictions.append(arm)
        value=0. if mode[0]=='zero' else dict(real=2.,rewired=-10.,er=0.,empty=0.,mlp=6.)[arm]
        return {r:np.full(24,value,dtype=np.float32) for r in ['va','sc']}
    original_fit,original_predict,original_gate=correction.fit_correction,correction.predict,correction.select_gate
    def gate(*args):
        value=original_gate(*args);gates.append(value);return value
    correction.fit_correction,correction.predict,correction.select_gate=fit,predict,gate
    try:
        with tempfile.TemporaryDirectory(prefix='ri09d-correction-unit-') as directory:
            root=Path(directory)
            for case in ['valid','zero','incomplete','tamper']:
                mode[0]=case;fits.clear();predictions.clear();gates.clear();score_reads.clear()
                unit=create(root/case)
                if case=='tamper':
                    try:
                        correction.run_unit(unit,Samples(),root/'STOP')
                        raise RuntimeError('Changed frozen parent accepted')
                    except AssertionError:
                        pass
                    assert not (unit/'ri11d_results.json').exists() and not score_reads
                else:
                    correction.run_unit(unit,Samples(),root/'STOP')
                    if case=='incomplete':
                        assert not (unit/'ri11d_results.json').exists() and not score_reads
                    else:
                        rows=json.loads((unit/'ri11d_results.json').read_text())
                        assert len(rows)==6 and score_reads
                        if case=='valid':
                            assert gates==[1.,.5]
                            for arm in ['rewired','er','empty']:
                                assert next(r for r in rows if r['model']=='RI11D_'+arm)['weight']==1.
                            assert next(r for r in rows if r['model']=='RI11D_parent')['score']['cohort_mae']==0.
                            assert next(r for r in rows if r['model']=='RI11D_real')['score']['cohort_mae']==2.
                        else:
                            assert gates==[0.,0.]
                            exported=torch.load(unit/'ri11d_correction_predictions.pt',weights_only=False)
                            for p in exported['combined'].values():
                                np.testing.assert_array_equal(p['sc'],np.full(24,27.))
                print('RI11D unit '+case+' matched-control/scoring/freeze/publication checks PASS',flush=True)
    finally:
        correction.fit_correction,correction.predict,correction.select_gate=original_fit,original_predict,original_gate


if __name__=='__main__':
    main()
