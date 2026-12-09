"""Independently replay completed RI21 and RI18B inference and validation choices."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import metrics,write_json
from ri18b_embeddings_zr import make_embedded


def predictions(c,cfg,folders,bins=None):
    """Rebuild every ensemble member exclusively from its saved inference weights."""
    members={r:[] for r in ['va','sc']}
    for folder in folders:
        assert (folder/'done.pt').exists()
        ck=torch.load(folder/'best.pt',weights_only=False,map_location='cpu')
        model=(make_embedded(c['x_fit'].shape[1],cfg,bins) if bins is not None
               else runner.make_model(c['x_fit'].shape[1],cfg)).cuda()
        model.load_state_dict(ck['model'])
        model.eval()
        with torch.no_grad():
            for role in members:
                p=torch.cat([runner.prediction(model,x.cuda(),cfg['kind']).mean(1)
                             for x in c['x_'+role].split(256)]).cpu().numpy()
                members[role].append(p*c['sd']+c['mean'])
        del model
    return {r:np.mean(v,axis=0) for r,v in members.items()}


def check(c,p,row,exported=None):
    """Verify exported transformed predictions and both year-scale metrics."""
    error=0.
    for role in ['va','sc']:
        if exported is not None:
            np.testing.assert_allclose(p[role],exported[role],rtol=1e-5,atol=1e-6)
            error=max(error,float(np.max(np.abs(p[role]-exported[role]))))
        for k,v in metrics(p[role],c,role).items():
            assert abs(v-row['val' if role=='va' else 'score'][k])<1e-4
    return error


def verify(unit,configs):
    """Audit all panels, validation LR selections and registered EN mixtures."""
    errors=[]
    rows=json.loads((unit/'ri21_results.json').read_text())
    base=torch.load(unit/'prepared.pt',weights_only=False)
    panels=torch.load(unit/'ri21_prepared.pt',weights_only=False)
    for name,c in panels.items():
        for role in ['fit','va','sc']:
            np.testing.assert_array_equal(c['rows'][role],base['rows'][role])
        assert len(c['cols'])==2000
        for kind in ['tabm','mlp']:
            cfg=dict(kind=kind,width=128,k=8,lr=.001,wd=.0001,loss='mse')
            folder=unit/f'RI21_{name}_{kind}'
            p=predictions(c,cfg,[folder/f'r{r}' for r in range(3)])
            row=next(v for v in rows if v['model']==f'RI21_{name}_{kind}')
            errors.append(check(c,p,row,torch.load(folder/'predictions.pt',weights_only=False)))
    rows=json.loads((unit/'ri18b_results.json').read_text())
    exported=torch.load(unit/'ri18b_predictions.pt',weights_only=False)
    bins=torch.load(unit/'ri18b_fit_bins.pt',weights_only=True)
    for variant in ['ple8','plain512']:
        choices=[]
        for cfg in [v for v in configs if v['embedding']==variant]:
            p=predictions(base,cfg,[unit/f'{cfg["id"]}_r{r}' for r in range(3)],bins)
            choices.append((metrics(p['va'],base,'va')['cohort_mae'],cfg['id'],p))
        _,selected,p=min(choices,key=lambda v:v[0])
        name='RI18B_'+variant
        row=next(v for v in rows if v['model']==name)
        assert selected==row['selected']
        errors.append(check(base,p,row,exported[variant]))
        w=min(np.linspace(0,1,11),key=lambda w:metrics((1-w)*base['enet_va']+w*p['va'],base,'va')['cohort_mae'])
        for suffix,weight in [('validation_blend',float(w)),('fixed_half',.5)]:
            row=next(v for v in rows if v['model']==name+'_'+suffix)
            assert abs(row['weight']-weight)<1e-12
            mixture={r:(1-weight)*base['enet_'+r]+weight*p[r] for r in p}
            check(base,mixture,row)
    result=dict(unit=unit.name,passed=True,max_transformed_prediction_difference=max(errors),
                validation_choices_reproduced=True,scope='Internal development; no outer-test evaluation')
    write_json(result,unit/'extensions_replay_audit.json')
    print(unit.name+' RI21/RI18B replay PASS',flush=True)
    return result


def main():
    """Audit the completed extensions without changing model choices or predictions."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    run=Path(args.run)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.15)
    configs=json.loads((run/'ri18b_manifest.json').read_text())['configs']
    results=[verify(run/f's{u//5}_f{u%5}',configs) for u in range(15)]
    write_json(results,run/'extensions_replay_audits.json')


if __name__=='__main__':
    main()
