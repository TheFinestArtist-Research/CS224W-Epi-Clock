"""Check PLE rotation aggregation, off-endpoint behavior and last-fit interruption."""
import json,sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri16b_ple_rotations_zr as extension
from data import horvath_inverse
from config import ADULT_AGE


def main():
    """Use synthetic predictions with an exact validation EN endpoint and no data leakage."""
    with tempfile.TemporaryDirectory(prefix='ri16b-check-') as directory:
        root=Path(directory)
        unit=root/'s0_f0'
        unit.mkdir()
        target=np.array([.2,.6,1.1],dtype=np.float32)
        c=dict(rows={'sc':np.arange(3)},enet_va=target,enet_sc=target,
               age_va=horvath_inverse(target,ADULT_AGE),age_sc=horvath_inverse(target,ADULT_AGE),
               cohorts_va=np.array(['a','b','b']),cohorts_sc=np.array(['a','b','b']))
        extension.runner.atomic(c,unit/'prepared.pt')
        p0={r:target+.1 for r in ['va','sc']}
        extension.runner.atomic({'ple8':p0},unit/'ri18b_predictions.pt')
        original=extension.fit_rotation
        def fake(unit,group,configs,stop):
            """Return four distinct synthetic out-of-fit correction clocks."""
            index=list(extension.ROTATION_VAL_GROUPS).index(group)
            cache=dict(c,validation_group=group)
            return cache,{r:target+.1+.1*index for r in ['va','sc']}
        extension.fit_rotation=fake
        try:
            extension.run_unit(unit,[],root/'STOP')
        finally:
            extension.fit_rotation=original
        p=torch.load(unit/'ri16b_predictions.pt',weights_only=False)
        np.testing.assert_allclose(p['PLE'],target+.3,rtol=1e-6,atol=1e-6)
        np.testing.assert_array_equal(p['PLE_rotation_mix'],target)
        weights=json.loads((unit/'ri16b_rotation_weights.json').read_text())
        assert len(weights)==5 and all(v['weight']==0. for v in weights)
        rows=json.loads((unit/'ri16b_results.json').read_text())
        assert len(rows)==3 and all('not validation' in v['val_scope'] for v in rows if v['rotations']==5)
        print('RI16B transformed aggregation and exact off endpoint PASS',flush=True)
    with tempfile.TemporaryDirectory(prefix='ri16b-stop-') as directory:
        root=Path(directory)
        unit=root/'s0_f0'
        source=unit/'RI16_rotation_2'
        source.mkdir(parents=True)
        extension.runner.atomic(dict(x_fit=torch.randn(64,8)),source/'prepared.pt')
        cfgs=[dict(id=f'c{i}') for i in range(2)]
        fit=extension.runner.fit_candidate
        calls=[]
        def incomplete(c,cfg,out,seed,epochs,stop):
            """Publish five done markers but interrupt the final required fit."""
            calls.append(out)
            out.mkdir(parents=True,exist_ok=True)
            if len(calls)<6:
                (out/'done.pt').touch()
        extension.runner.fit_candidate=incomplete
        try:
            assert extension.fit_rotation(unit,2,cfgs,root/'STOP') is None
        finally:
            extension.runner.fit_candidate=fit
        assert len(calls)==6
        folder=unit/'RI16B_rotation_2'
        assert not (folder/'selection.json').exists() and not (folder/'predictions.pt').exists()
        print('RI16B final-fit interruption prevents incomplete publication PASS',flush=True)


if __name__=='__main__':
    main()
