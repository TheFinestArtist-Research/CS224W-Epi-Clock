"""CPU-only resumable fitting-bin preparation, safe beside disjoint GPU consumers."""
import argparse,hashlib,json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri21b_ple_zr as study

def prepare(unit,expected,stop):
    if stop.exists():return []
    p=unit/'ri21_prepared.pt';assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
    panels=torch.load(p,weights_only=False,map_location='cpu');records=[]
    for name in study.PANELS:
        if stop.exists():return records
        folder=unit/('RI21B_'+name);folder.mkdir(exist_ok=True);path=folder/'fit_bins.pt'
        bins=study.embeddings.compute_bins(panels[name]['x_fit'],n_bins=16)
        study.runner.install_once(bins,path)
        actual=torch.load(path,weights_only=True)
        assert len(actual)==len(bins) and all(torch.equal(a,b) for a,b in zip(actual,bins))
        records.append(dict(unit=unit.name,panel=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    print(unit.name+' three fitting-only PLE bin maps verified',flush=True)
    return records

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();run=Path(a.run)
    torch.set_num_threads(2);manifest=json.loads((run/'ri21b_manifest.json').read_text());records=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(prepare,run/name,digest,run/'STOP') for name,digest in manifest['panel_sha256'].items()]
        for job in jobs:
            records.extend(job.result());study.write_json(dict(maps=records,count=len(records),expected=45),run/'ri21b_bin_preparation.json')

if __name__=='__main__':main()
