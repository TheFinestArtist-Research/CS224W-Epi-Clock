"""CPU fitting-only signed-graph feasibility diagnostic, no age scoring or model training."""
import argparse,hashlib,json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from graphs import CorrelationGraph
from ri_cpu_zr import write_json

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def unit_job(unit,expected,stop):
    path=unit/'ri21_prepared.pt';assert sha(path)==expected
    panels=torch.load(path,weights_only=False,map_location='cpu');records=[]
    for name,c in panels.items():
        if stop.exists():return records
        out=unit/('RI04D_'+name);out.mkdir(exist_ok=True);cp=out/'correlation_graph.pt'
        if cp.exists():
            saved=torch.load(cp,weights_only=False,map_location='cpu');assert saved['input_sha256']==expected and saved['graph_source_sha256']==sha(Path(CorrelationGraph.fit.__code__.co_filename))
            edge,weights=saved['edge_index'],saved['edge_weight']
        else:
            graph=CorrelationGraph(.45,10).fit(c['x_fit']);edge,weights=graph.edge_index_,graph.edge_weight_
            runner.install_once(dict(edge_index=edge,edge_weight=weights,input_sha256=expected,graph_source_sha256=sha(Path(CorrelationGraph.fit.__code__.co_filename))),cp)
        n=c['x_fit'].shape[1];assert n==2000 and edge.shape[0]==2 and weights.shape==(edge.shape[1],)
        assert not torch.any(edge[0]==edge[1]);keys=edge[0]*n+edge[1];assert len(torch.unique(keys))==len(keys)
        np.testing.assert_array_equal(torch.sort(keys).values.numpy(),torch.sort(edge[1]*n+edge[0]).values.numpy())
        assert bool(torch.all(weights.abs()>=.45))
        degree=torch.bincount(edge[0],minlength=n);mask=edge[0]<edge[1];undweights=weights[mask]
        records.append(dict(unit=unit.name,panel=name,nodes=n,fitting_rows=len(c['rows']['fit']),undirected_edges=int(mask.sum()),
            negative_edges=int((undweights<0).sum()),negative_fraction=float((undweights<0).float().mean()) if len(undweights) else 0.,
            isolated_nodes=int((degree==0).sum()),maximum_degree=int(degree.max()),graph_sha256=sha(cp)))
        print(unit.name+'/'+name+' fitting signed-graph diagnostic complete',flush=True)
    return records

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();run=Path(a.run);torch.set_num_threads(2)
    manifest=dict(units=15,panels=['pooled2000','within2000','union2000'],threshold=.45,partners_before_symmetrization=10,
        purpose='Assess signed-relation availability and cache fitting-only graphs; no held ages or prediction metrics consumed',
        prior_code='gnn_models.make_conv(relational=True) raises NotImplementedError; signed Laplacian/context preprocessing is a different intervention',
        source_sha256=sha(Path(__file__)),graph_source_sha256=sha(Path(CorrelationGraph.fit.__code__.co_filename)),
        inputs={f's{i//5}_f{i%5}':sha(run/f's{i//5}_f{i%5}'/'ri21_prepared.pt') for i in range(15)})
    mp=run/'ri04d_graph_diagnostic_manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest
    else:write_json(manifest,mp)
    records=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(unit_job,run/name,digest,run/'STOP') for name,digest in manifest['inputs'].items()]
        for job in jobs:
            records.extend(job.result());write_json(dict(completed_maps=len(records),expected=45,records=records),run/'ri04d_graph_diagnostics.json')

if __name__=='__main__':main()
