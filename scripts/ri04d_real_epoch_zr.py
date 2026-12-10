"""Time and checkpoint the first registered real-data candidate epoch, then resume normally."""
import argparse,sys,json
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).parent))
import ri04d_train_zr as study

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();run=Path(a.run)
    if (run/'STOP').exists():return
    unit=run/'s0_f0';path=unit/'ri21_prepared.pt';gp=unit/'RI04D_union2000/controls.pt';assert (unit/'ri04d_graph_ready.json').exists()
    c=torch.load(path,weights_only=False,map_location='cpu')['union2000'];graphs=torch.load(gp,weights_only=False,map_location='cpu')['arms']
    cfg=dict(id='RI04D_signed_0.001',arm='signed',lr=.001,epochs=100,patience=15,input_sha256=study.hashlib.sha256(path.read_bytes()+gp.read_bytes()).hexdigest())
    out=unit/cfg['id']/'r0';assert not (out/'last.pt').exists(),'Pilot already started; use normal trainer to resume'
    stop=run/'RI04D_PILOT_STOP';assert not stop.exists();event=study.runner.event;records=[]
    def first_epoch(folder,**record):
        event(folder,**record);records.append(record);stop.touch()
    study.runner.event=first_epoch;torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.24)
    try:complete=study.fit({k:c[k] for k in ['x_fit','y_fit','mean','sd','x_va','age_va','cohorts_va']},cfg,graphs,out,342000,stop)
    finally:study.runner.event=event;stop.unlink(missing_ok=True)
    assert not complete and len(records)==1 and not (out/'done.pt').exists()
    state=torch.load(out/'last.pt',weights_only=False,map_location='cpu');assert state['epoch']==0 and state['cfg']==cfg
    study.write_json(dict(fitting_rows=len(c['x_fit']),features=c['x_fit'].shape[1],first_epoch_seconds=records[0]['seconds'],resume_epoch=1,checkpoint_sha256=study.sha(out/'last.pt'),separate_fit=False),run/'ri04d_real_epoch_timing.json')
    print('Real registered candidate epoch checkpoint verified; next trainer resumes epoch1',flush=True)

if __name__=='__main__':main()
