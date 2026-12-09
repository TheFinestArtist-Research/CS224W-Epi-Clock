"""RI-03 small GNN plus graph controls on the frozen TabM development partitions."""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).parent))
import ri_continuous_zr as runner
from ri_cpu_zr import metrics,write_json
from gnn_models import GNNClock
from graphs import CorrelationGraph,rewire_degree_preserving,random_graph_like


class GraphClock(nn.Module):
    """Bind a fixed fitting-only graph to the existing GNN clock."""
    def __init__(self,n,edge):
        """Use a one-layer width-16 GCN with the team's linear skip."""
        super().__init__()
        self.clock=GNNClock(n,conv='gcn',hidden=16,num_layers=1,dropout=.2)
        self.register_buffer('edge',edge)

    def forward(self,x):
        """Predict transformed standardized age using the fixed graph."""
        return self.clock(x,self.edge)


def run_unit(unit, stop):
    """Fit all graph controls before making validation-only selections and scoring."""
    if (unit/'graph_results.json').exists():
        return
    c=torch.load(unit/'prepared.pt',weights_only=False)
    gp=unit/'graphs_ri03.pt'
    if not gp.exists():
        real=CorrelationGraph(.45,10).fit(c['x_fit']).edge_index_
        graphs=dict(real=real,rewired=rewire_degree_preserving(real,c['x_fit'].shape[1],seed=811),
                    er=random_graph_like(real,c['x_fit'].shape[1],seed=811),
                    empty=torch.empty((2,0),dtype=torch.long))
        runner.atomic(graphs,gp)
    graphs=torch.load(gp,weights_only=True)
    configs=[dict(id=f'RI03_{kind}_{lr}',kind='gnn',graph=kind,lr=lr,wd=.0001,loss='mse')
             for kind in graphs for lr in [.001,.0003]]
    write_json(dict(configs=configs,epochs=500,reps=3,selection='validation cohort MAE',
               graph_fit='fit rows only; abs(r)>=.45, degree cap 10',hidden=16,layers=1),unit/'graph_manifest.json')
    runner.make_model=lambda n,cfg:GraphClock(n,graphs[cfg['graph']])
    for cfg in configs:
        for rep in range(3):
            if stop.exists():
                return
            runner.event(unit,status='graph_training',candidate=cfg['id'],rep=rep)
            runner.fit_candidate(c,cfg,unit/f'{cfg["id"]}_r{rep}',52000+rep,500,stop)
            if stop.exists() or not (unit/f'{cfg["id"]}_r{rep}'/'done.pt').exists():
                return
    rows=[]
    export={}
    for kind in graphs:
        candidates=[]
        for cfg in [a for a in configs if a['graph']==kind]:
            members={role:[] for role in ['va','sc']}
            for rep in range(3):
                saved=torch.load(unit/f'{cfg["id"]}_r{rep}'/'best.pt',weights_only=False,map_location='cpu')
                model=GraphClock(c['x_fit'].shape[1],graphs[kind]).cuda()
                model.load_state_dict(saved['model'])
                model.eval()
                with torch.no_grad():
                    for role in members:
                        p=torch.cat([model(x.cuda()) for x in c['x_'+role].split(128)]).cpu().numpy()
                        members[role].append(p*c['sd']+c['mean'])
                del model
            p={role:np.mean(v,axis=0) for role,v in members.items()}
            candidates.append((metrics(p['va'],c,'va')['cohort_mae'],cfg['id'],p))
        _,chosen,p=min(candidates,key=lambda a:a[0])
        rows.append(dict(model='RI03_'+kind,selected=chosen,edges=int(graphs[kind].shape[1]),
                         val=metrics(p['va'],c,'va'),score=metrics(p['sc'],c,'sc')))
        export[kind]=p
    runner.atomic(export,unit/'graph_predictions.pt')
    write_json(rows,unit/'graph_results.json')


def main():
    """Continuously consume prepared units alongside the TabM queue."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    run=Path(args.run)
    torch.set_num_threads(2)
    while not (run/'STOP').exists():
        for unit in sorted(run.glob('s*_f*')):
            if (unit/'prepared.pt').exists():
                run_unit(unit,run/'STOP')
        time.sleep(10)


if __name__=='__main__':
    main()
