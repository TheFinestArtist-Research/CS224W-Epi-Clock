"""RI21-B: matched fixed-LR PLE TabM on three existing fitting-only 2000-CpG panels."""
import argparse,hashlib,json,time,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri18b_embeddings_zr import make_embedded,embeddings
from ri_cpu_zr import metrics,write_json

CONFIG=dict(id='RI21B_PLE',kind='tabm',embedding='ple8',width=128,k=8,lr=.001,wd=.0001,loss='mse')
PANELS=['pooled2000','within2000','union2000']

def run_unit(unit,stop):
    if (unit/'ri21b_results.json').exists(): return
    path=unit/'ri21_prepared.pt';panels=torch.load(path,weights_only=False,map_location='cpu')
    fingerprint=hashlib.sha256(path.read_bytes()).hexdigest();rows=[];exports={}
    for name in PANELS:
        c=panels[name];folder=unit/('RI21B_'+name);folder.mkdir(exist_ok=True)
        bp=folder/'fit_bins.pt'
        if not bp.exists(): runner.install_once(embeddings.compute_bins(c['x_fit'],n_bins=16),bp)
        bins=torch.load(bp,weights_only=True)
        rebuilt=embeddings.compute_bins(c['x_fit'],n_bins=16)
        assert len(bins)==len(rebuilt) and all(torch.equal(a,b) for a,b in zip(bins,rebuilt))
        cfg=dict(CONFIG,input_sha256=fingerprint,bins_sha256=hashlib.sha256(bp.read_bytes()).hexdigest())
        runner.make_model=lambda n,cfg:make_embedded(n,cfg,bins)
        for rep in range(3):
            if stop.exists(): return
            out=folder/f'r{rep}';runner.fit_candidate(c,cfg,out,62000+rep,500,stop)
            if stop.exists() or not (out/'done.pt').exists(): return
        members={r:[] for r in ['va','sc']}
        for rep in range(3):
            saved=torch.load(folder/f'r{rep}'/'best.pt',weights_only=True,map_location='cpu')
            assert saved['cfg']==cfg
            model=make_embedded(c['x_fit'].shape[1],cfg,bins).cuda();model.load_state_dict(saved['model']);model.eval()
            with torch.no_grad():
                for role in members:
                    p=torch.cat([model(x.cuda()).squeeze(-1).mean(1) for x in c['x_'+role].split(256)]).cpu().numpy()
                    members[role].append(p*c['sd']+c['mean'])
            del model
        p={r:np.mean(v,axis=0) for r,v in members.items()};exports[name]=p
        rows.append(dict(model='RI21B_'+name+'_ple',val=metrics(p['va'],c,'va'),score=metrics(p['sc'],c,'sc')))
        runner.atomic(p,folder/'predictions.pt')
    runner.atomic(exports,unit/'ri21b_predictions.pt');write_json(rows,unit/'ri21b_results.json')
    print(unit.name+' RI21B PLE panel experiment complete',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--shards',type=int,default=2);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--register-only',action='store_true');a=p.parse_args()
    assert 0<=a.shard_index<a.shards;run=Path(a.run)
    manifest=dict(units=15,panels=PANELS,config=CONFIG,reps=3,neural_fits=135,epochs=500,patience=40,batch=128,
        embedding='Official PLE version B, activation False, width8, 16 fit-only quantile bins',
        comparison='Exact RI21 panel cache, fixed LR .001 and seeds62000+rep; paired recipe comparison with plain TabM, unequal parameter counts',
        loss='Individual-member normalized transformed-age MSE',
        exposure='Late exploratory study after complete RI21/RI16/RI16B and RI09D development outcomes; no outer or benchmark evaluation',
        input_selection='RI21 fit-only pooled/within/union screens; original parent validation-selected EN support is not used for these panel inputs',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        trainer_sha256=hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest(),
        embedding_helper_sha256=hashlib.sha256(Path(make_embedded.__code__.co_filename).read_bytes()).hexdigest(),
        panel_sha256={f's{i//5}_f{i%5}':hashlib.sha256((run/f's{i//5}_f{i%5}'/'ri21_prepared.pt').read_bytes()).hexdigest() for i in range(15)})
    mp=run/'ri21b_manifest.json'
    if mp.exists(): assert json.loads(mp.read_text())==manifest,'RI21B manifest changed'
    else: write_json(manifest,mp)
    if a.register_only:return
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.24)
    while not (run/'STOP').exists():
        # Replace robust PLE shards individually; never increase training concurrency here.
        ready=all((run/f's{i//5}_f{i%5}'/'ri18d_results.json').exists() for i in range(15) if i%a.shards==a.shard_index)
        if ready:
            for i in range(15):
                if i%a.shards==a.shard_index:run_unit(run/f's{i//5}_f{i%5}',run/'STOP')
        time.sleep(10)

if __name__=='__main__':main()
