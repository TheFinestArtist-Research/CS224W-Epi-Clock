"""RI-18B official piecewise-linear embeddings versus a wider plain TabM control."""
import sys,json,time,argparse,hashlib
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import metrics,write_json
import tabm
import rtdl_num_embeddings as embeddings


def make_embedded(n,cfg,bins):
    """Construct an official TabM variant with fitting-only stored quantile bins."""
    module=embeddings.PiecewiseLinearEmbeddings(bins,8,activation=False,version='B') if cfg['embedding']=='ple8' else None
    return tabm.TabM.make(n_num_features=n,cat_cardinalities=None,d_out=1,n_blocks=2,
               d_block=cfg['width'],dropout=.2,k=8,arch_type='tabm',num_embeddings=module)


def run_unit(unit,configs,stop):
    """Train both variants with validation-only selection and retain original support inputs."""
    if (unit/'ri18b_results.json').exists():
        return
    c=torch.load(unit/'prepared.pt',weights_only=False)
    bp=unit/'ri18b_fit_bins.pt'
    if not bp.exists():
        runner.install_once(embeddings.compute_bins(c['x_fit'],n_bins=16),bp)
    bins=torch.load(bp,weights_only=True)
    runner.make_model=lambda n,cfg:make_embedded(n,cfg,bins)
    seed,fold=[int(v[1:]) for v in unit.name.split('_')]
    for cfg in configs:
        for rep in range(3):
            if stop.exists():
                return
            out=unit/f'{cfg["id"]}_r{rep}'
            runner.fit_candidate(c,cfg,out,82000+(seed*5+fold)*100+rep,500,stop)
            if stop.exists() or not (out/'done.pt').exists():
                return
    rows=[]
    all_predictions={}
    for variant in ['ple8','plain512']:
        candidates=[]
        for cfg in [a for a in configs if a['embedding']==variant]:
            members={role:[] for role in ['va','sc']}
            for rep in range(3):
                saved=torch.load(unit/f'{cfg["id"]}_r{rep}'/'best.pt',weights_only=True,map_location='cpu')
                model=make_embedded(c['x_fit'].shape[1],cfg,bins).cuda()
                model.load_state_dict(saved['model'])
                model.eval()
                with torch.no_grad():
                    for role in members:
                        p=torch.cat([model(x.cuda()).squeeze(-1).mean(1)
                                     for x in c['x_'+role].split(256)]).cpu().numpy()
                        members[role].append(p*c['sd']+c['mean'])
                del model
            p={role:np.mean(v,axis=0) for role,v in members.items()}
            candidates.append((metrics(p['va'],c,'va')['cohort_mae'],cfg['id'],p))
        _,chosen,p=min(candidates,key=lambda a:a[0])
        name='RI18B_'+variant
        rows.append(dict(model=name,selected=chosen,val=metrics(p['va'],c,'va'),score=metrics(p['sc'],c,'sc')))
        w=min(np.linspace(0,1,11),key=lambda w:metrics((1-w)*c['enet_va']+w*p['va'],c,'va')['cohort_mae'])
        for label,weight in [('validation_blend',float(w)),('fixed_half',.5)]:
            rows.append(dict(model=name+'_'+label,weight=weight,
                val=metrics((1-weight)*c['enet_va']+weight*p['va'],c,'va'),
                score=metrics((1-weight)*c['enet_sc']+weight*p['sc'],c,'sc')))
        all_predictions[variant]=p
    runner.atomic(all_predictions,unit/'ri18b_predictions.pt')
    write_json(rows,unit/'ri18b_results.json')


def main():
    """Register a separate extension and wait for the initial GPU queue's completion."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    run=Path(args.run)
    configs=[dict(id=f'RI18B_{variant}_{lr}',kind='tabm',embedding=variant,
                  width=128 if variant=='ple8' else 512,k=8,lr=lr,wd=.0001,loss='mse')
             for variant in ['ple8','plain512'] for lr in [.001,.0003]]
    manifest=dict(configs=configs,bins=16,embedding_width=8,embedding_version='B',embedding_activation=False,
         input='Exact original EN support; quantile bins fitted on fitting rows only',
         n_blocks=2,dropout=.2,reps=3,epochs=500,patience=40,batch=128,seed_base=82000,
         selection='Validation cohort-mean MAE in years; per-variant 3-seed ensemble then LR selection',
         score='Internal development scoring only; original outer-test rows excluded',
         budget='180 fits, separate from initial RI18; unequal parameter counts reported, no capacity-matching claim',
         exposure='Original CPU round and partial initial GPU development results existed before registration',
         sources=['https://github.com/yandex-research/tabm','https://github.com/yandex-research/rtdl-num-embeddings'],
         source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         trainer_sha256=hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest())
    mp=run/'ri18b_manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise RuntimeError('RI18B manifest mismatch')
    if not mp.exists():
        write_json(manifest,mp)
    original=json.loads((run/'manifest.json').read_text())
    torch.set_num_threads(2)
    while not (run/'STOP').exists():
        ready=all((run/f's{u//5}_f{u%5}'/f'{cfg["id"]}_r{rep}'/'done.pt').exists()
                  for u in range(original['units']) for cfg in original['configs'] for rep in range(3))
        if ready:
            for u in range(original['units']):
                run_unit(run/f's{u//5}_f{u%5}',configs,run/'STOP')
        time.sleep(10)


if __name__=='__main__':
    main()
