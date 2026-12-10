"""Verify all-fit-before-scoring and incomplete-publication guards with mocked optimization."""
import sys,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri05e_year_loss_zr as study

TRACK={}
class GuardedAges:
    __array_priority__=1000
    def __init__(self,values):self.values=np.asarray(values)
    def check(self):
        assert TRACK['fits']==72 and TRACK['predictions']==144
        TRACK['score_reads']+=1
    def __array__(self,dtype=None,copy=None):self.check();return np.asarray(self.values,dtype=dtype)
    def __rsub__(self,other):self.check();return other-self.values

class DummyModel:
    def __init__(self,cfg):self.cfg=cfg
    def cuda(self):return self
    def load_state_dict(self,state):pass

def main():
    n=64;frame=pd.DataFrame(dict(Age=np.full(112,30.)));groups=np.repeat(['a','b','v','s'],[20,44,24,24]);samples=frame
    def create(root):
        unit=root/'s0_f0';unit.mkdir(parents=True);folder=unit/'RI04D_union2000';folder.mkdir()
        c=dict(x_fit=torch.randn(n,12),x_va=torch.ones(24,12),x_sc=torch.zeros(24,12),mean=0.,sd=1.,age_va=np.full(24,30.),age_sc=GuardedAges(np.full(24,30.)),cohorts_va=np.repeat(['a','b'],12),cohorts_sc=np.repeat(['a','b'],12),rows=dict(fit=np.arange(n),va=np.arange(64,88),sc=np.arange(88,112)))
        study.runner.atomic(dict(union2000=c),unit/'ri21_prepared.pt');empty=torch.empty((2,0),dtype=torch.long);study.runner.atomic(dict(arms={a:(empty,empty) for a in study.core.ARMS}),folder/'controls.pt')
        study.write_json(dict(inputs={unit.name:dict(cache=study.sha(unit/'ri21_prepared.pt'),controls=study.sha(folder/'controls.pt'))}),root/'ri05e_manifest.json');return unit
    def fit(c,cfg,graphs,folder,seed,stop):
        assert set(c)=={'x_fit','mean','sd','x_va','age_va','cohorts_va','age_fit','weights'}
        TRACK['fits']+=1;assert seed==342000+int(folder.name[1:]);assert cfg['weighted']==(cfg['family']=='RI06E')
        np.testing.assert_allclose(c['weights'].numpy(),study.cohort_weights(groups[:64]));assert abs(float(c['weights'].mean())-1)<1e-6
        folder.mkdir(parents=True);study.runner.atomic(dict(cfg=cfg,model={}),folder/'best.pt')
        return not (TRACK['case']=='incomplete' and TRACK['fits']==72)
    def predict(model,x):
        TRACK['predictions']+=1;assert TRACK['fits']==72
        return np.full(len(x),.4 if model.cfg['lr']==.001 else .6,dtype=np.float32)
    originals=study.fit,study.predict,study.make_model;study.fit=fit;study.predict=predict;study.make_model=lambda n,cfg,g:DummyModel(cfg)
    try:
        with tempfile.TemporaryDirectory(prefix='ri05e-unit-') as directory:
            for case in ['valid','incomplete','input_mismatch']:
                TRACK.clear();TRACK.update(case=case,fits=0,predictions=0,score_reads=0);root=Path(directory)/case;unit=create(root)
                if case=='input_mismatch':
                    mp=root/'ri05e_manifest.json';m=study.json.loads(mp.read_text());m['inputs'][unit.name]['cache']='wrong';study.write_json(m,mp)
                    try:study.run_unit(unit,samples,groups,root/'STOP')
                    except AssertionError:pass
                    else:raise AssertionError('Changed input accepted')
                    assert TRACK['fits']==0
                else:study.run_unit(unit,samples,groups,root/'STOP')
                if case=='valid':
                    rows=study.json.loads((unit/'ri05e_results.json').read_text());assert len(rows)==12 and TRACK['score_reads']==12 and TRACK['fits']==72 and TRACK['predictions']==144
                else:assert not (unit/'ri05e_results.json').exists() and TRACK['score_reads']==0
                print(case+' year-loss unit scoring isolation/full family/incomplete/input checks PASS',flush=True)
    finally:study.fit,study.predict,study.make_model=originals

if __name__=='__main__':main()
