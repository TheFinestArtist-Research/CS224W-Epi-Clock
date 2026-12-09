"""Verify every fixed correction graph/control before production correction fits."""
import argparse,hashlib,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri09d_corrections_zr as correction


def pairs(edge):
    """Return undirected pairs for overlap diagnostics, without choosing a new seed."""
    return set(zip(*edge[:,edge[0]<edge[1]].tolist()))


def main():
    """Build only fitting-input graphs and retain all fixed controls, including degeneracies."""
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    args=parser.parse_args();run=Path(args.run)
    torch.set_num_threads(2)
    reports=[]
    for u in range(15):
        if (run/'STOP').exists():
            return
        unit=run/f's{u//5}_f{u%5}'
        path=unit/'RI09D/full/prepared.pt';c=torch.load(path,weights_only=False)
        n=c['x_fit'].shape[1];gp=unit/'ri09d_correction_graphs.pt'
        if not gp.exists():
            real=correction.CorrelationGraph(.45,10).fit(c['x_fit']).edge_index_
            graphs=dict(real=real,rewired=correction.rewire_degree_preserving(real,n,seed=811),
                er=correction.random_graph_like(real,n,seed=811),empty=torch.empty((2,0),dtype=torch.long))
            correction.runner.install_once(graphs,gp)
        graphs=torch.load(gp,weights_only=True)
        for arm,edge in graphs.items():
            assert edge.dtype==torch.long and edge.shape[0]==2
            assert not torch.any(edge[0]==edge[1])
            assert len(set(zip(*edge.tolist())))==edge.shape[1]
            assert set(zip(*edge.tolist()))==set(zip(*edge.flip(0).tolist()))
            if edge.numel():
                assert edge.min()>=0 and edge.max()<n
        degree=lambda edge:torch.bincount(edge[0],minlength=n)
        assert torch.equal(degree(graphs['real']),degree(graphs['rewired']))
        real,rewired=pairs(graphs['real']),pairs(graphs['rewired'])
        overlap=len(real&rewired)/len(real|rewired) if real|rewired else 1.
        reports.append(dict(unit=unit.name,features=n,fitting_rows=len(c['x_fit']),
            input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),graph_sha256=hashlib.sha256(gp.read_bytes()).hexdigest(),
            directed_edges={a:int(e.shape[1]) for a,e in graphs.items()},rewired_degree_exact=True,
            real_rewired_jaccard=overlap,degenerate_real_rewired=real==rewired,
            er_scope='Matches expected undirected edge count, not exact realized count',
            input_scope='Full-parent fitting inputs only; no model/validation/scoring outcome used'))
        print(unit.name+' correction graph/control preflight PASS',flush=True)
    correction.write_json(dict(units=15,reports=reports,
        graph_helper_sha256=hashlib.sha256(Path(correction.CorrelationGraph.fit.__code__.co_filename).read_bytes()).hexdigest()),
        run/'ri09d_graph_preflight.json')


if __name__=='__main__':
    main()
