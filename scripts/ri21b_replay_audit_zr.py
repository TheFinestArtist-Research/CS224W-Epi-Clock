"""Conditional raw-input, PLE-bin and checkpoint replay for completed RI21-B units."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri21b_ple_zr as study
from ri_extensions_replay_zr import predictions,check

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def verify(unit,manifest,X):
    path=unit/'ri21_prepared.pt';assert sha(path)==manifest['panel_sha256'][unit.name]
    files=[Path(__file__),Path(study.__file__),Path(predictions.__code__.co_filename),Path(check.__code__.co_filename),Path(study.runner.__file__),Path(study.make_embedded.__code__.co_filename),path,unit/'ri21b_results.json',unit/'ri21b_predictions.pt']
    for name in study.PANELS:
        folder=unit/('RI21B_'+name);files += [folder/'fit_bins.pt',folder/'predictions.pt']
        for rep in range(3):files += [folder/f'r{rep}'/p for p in ['best.pt','done.pt','last.pt']]
    fingerprint=hashlib.sha256(json.dumps(dict(manifest=manifest,files={str(p):sha(p) for p in files}),sort_keys=True).encode()).hexdigest();ap=unit/'ri21b_replay_audit.json'
    if ap.exists():
        old=json.loads(ap.read_text())
        if old.get('input_sha256')==fingerprint:return old
    panels=torch.load(path,weights_only=False,map_location='cpu');base=torch.load(unit/'prepared.pt',weights_only=False,map_location='cpu');exports=torch.load(unit/'ri21b_predictions.pt',weights_only=False,map_location='cpu');rows=json.loads((unit/'ri21b_results.json').read_text());assert len(rows)==3;errors=[]
    for name in study.PANELS:
        c=panels[name];assert len(c['cols'])==2000
        fit=c['rows']['fit'];raw=np.asarray(X[np.ix_(fit,c['cols'])],dtype=float);raw=np.where(np.isfinite(raw),raw,c['fill'])
        np.testing.assert_allclose(raw.mean(0),c['center'],rtol=1e-8,atol=1e-8)
        np.testing.assert_allclose(np.where(raw.std(0)>0,raw.std(0),1),c['scale'],rtol=1e-8,atol=1e-8)
        for role in ['fit','va','sc']:
            np.testing.assert_array_equal(c['rows'][role],base['rows'][role]);rr=c['rows'][role];b=np.asarray(X[np.ix_(rr,c['cols'])],dtype=float);b=np.where(np.isfinite(b),b,c['fill'])
            np.testing.assert_allclose(((b-c['center'])/c['scale']).astype('float32'),c['x_'+role].numpy(),rtol=1e-5,atol=1e-6)
        folder=unit/('RI21B_'+name);bp=folder/'fit_bins.pt';bins=torch.load(bp,weights_only=True);rebuilt=study.embeddings.compute_bins(c['x_fit'],n_bins=16)
        assert len(bins)==len(rebuilt) and all(torch.equal(a,b) for a,b in zip(bins,rebuilt))
        cfg=dict(study.CONFIG,input_sha256=sha(path),bins_sha256=sha(bp))
        for rep in range(3):
            f=folder/f'r{rep}';best=torch.load(f/'best.pt',weights_only=True,map_location='cpu');last=torch.load(f/'last.pt',weights_only=False,map_location='cpu')
            assert best['cfg']==last['cfg']==cfg and best['seed']==last['seed']==62000+rep and best['epoch']==last['best_epoch']
            assert all(torch.equal(v,last['best_model'][k]) for k,v in best['model'].items())
        p=predictions(c,cfg,[folder/f'r{rep}' for rep in range(3)],bins);saved=torch.load(folder/'predictions.pt',weights_only=False,map_location='cpu')
        row=next(v for v in rows if v['model']=='RI21B_'+name+'_ple');errors.append(check(c,p,row,saved))
        for role in p:np.testing.assert_allclose(p[role],exports[name][role],rtol=1e-5,atol=1e-6)
    result=dict(unit=unit.name,passed=True,input_sha256=fingerprint,members=9,max_transformed_prediction_difference=max(errors),raw_selected_transforms_rebuilt=True,screen_ranking_rederived=False,fit_only_bins_rebuilt=True)
    study.write_json(result,ap);print(unit.name+' RI21B raw input/bin/member replay PASS',flush=True);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--follow',action='store_true');a=p.parse_args();run=Path(a.run);manifest=json.loads((run/'ri21b_manifest.json').read_text())
    assert manifest['source_sha256']==sha(Path(study.__file__)) and manifest['trainer_sha256']==sha(Path(study.runner.__file__)) and manifest['embedding_helper_sha256']==sha(Path(study.make_embedded.__code__.co_filename))
    # Avoid running a second GPU auditor until the previous family's replay exits.
    while a.follow and not (run/'STOP').exists():
        previous=run/'ri18d_replay_audits.json'
        if previous.exists() and json.loads(previous.read_text()).get('all_passed'):break
        time.sleep(20)
    if (run/'STOP').exists():return
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.10);X=np.load(study.runner.ROOT.parent/'data/processed/train_common_betas.npy',mmap_mode='r')
    while not (run/'STOP').exists():
        reports=[verify(run/f's{i//5}_f{i%5}',manifest,X) for i in range(15) if (run/f's{i//5}_f{i%5}'/'ri21b_results.json').exists()]
        study.write_json(dict(completed_units=len(reports),expected_units=15,all_passed=len(reports)==15,units=reports),run/'ri21b_replay_audits.json')
        if not a.follow or len(reports)==15:return
        time.sleep(20)

if __name__=='__main__':main()
