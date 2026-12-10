"""Collect live research-worker health and checkpoint progress without loading metrics."""
import argparse,json,os,time,subprocess,statistics
from pathlib import Path
from datetime import datetime
import psutil


def write_json(value,path):
    """Persist one complete status snapshot atomically."""
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    os.replace(tmp,path)


def status(run):
    """Inspect live process command lines and the exact registered checkpoint layout."""
    manifest=json.loads((run/'manifest.json').read_text())
    units=manifest['units']
    workers=[]
    for process in psutil.process_iter(['pid','name','cmdline','exe','cpu_times','memory_info']):
        try:
            info=process.info
            args=info['cmdline'] or []
            if str(run) not in args or 'python' not in (info['name'] or '').lower():
                continue
            if '\\venvs\\' in (info['exe'] or '').lower():
                continue  # Windows venv launcher, rather than the computing child.
            if not any(Path(arg).name in ['ri_continuous_zr.py','ri_graph_zr.py','ri21_zr.py',
                       'ri_cpu_zr.py','ri_score_zr.py','ri15_lightgbm_zr.py','ri_prepare_zr.py','ri01_enet_zr.py','ri18b_embeddings_zr.py','ri16_rotations_zr.py','ri01b_convergence_zr.py','ri16b_ple_rotations_zr.py','ri09d_prepare_zr.py','ri09d_parent_zr.py','ri09d_corrections_zr.py','ri18d_robust_rotations_zr.py','ri21b_ple_zr.py','ri11d_corrections_zr.py','ri04d_train_zr.py','ri05e_year_loss_zr.py','ri01c_convergence_zr.py','ri18f_year_ple_zr.py'] for arg in args):
                continue
            workers.append(dict(pid=info['pid'],command=args,cpu_seconds=info['cpu_times'].user+info['cpu_times'].system,
                                ram_gb=round(info['memory_info'].rss/1e9,3),priority=int(process.nice())))
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            continue
    counts={key:dict(done=0,expected=units*count) for key,count in
            [('RI18',6),('RI18B',12),('RI16',48),('RI02',6),('RI05',6),('RI19',6),('RI03',24),('RI21',18),('RI15',24),('RI01',2),('RI06',2),('RI01B',4),('RI16B',24),('RI09D',12),('RI09DC',15),('RI18D',30),('RI21B',9),('RI11D',4),('RI11DC',15),('RI04D',36),('RI05E',36),('RI06E',36),('RI01C',4),('RI18F',60)]}
    for family in counts:
        counts[family]['marker_unit']='48-configuration path' if family in ['RI01','RI06'] else ('selected-configuration refinement' if family in ['RI01B','RI01C'] else ('fixed-epoch parent fit' if family=='RI09D' else 'fit'))
    last_checkpoint={}
    complete={key:[] for key in ['neural','graph','ri21','ri15','ri01','ri18b','ri16','ri01b','ri16b','ri09d','ri18d','ri21b','ri11d','ri07c','ri04d','ri05e','ri01c','ri18f']}
    for unit in sorted(run.glob('s*_f*')):
        if (unit/'ri11d_parent_complete.json').exists(): counts['RI11D']['done']+=4
        counts['RI01C']['done']+=len(list(unit.glob('RI01C_*/done.json')))
        for marker in unit.rglob('done.pt'):
            family=marker.relative_to(unit).parts[0].split('_')[0]
            if family in counts:
                counts[family]['done']+=1
        for checkpoint in unit.rglob('last.pt'):
            family=checkpoint.relative_to(unit).parts[0].split('_')[0]
            stamp=checkpoint.stat().st_mtime
            if family not in last_checkpoint or stamp>last_checkpoint[family]:
                last_checkpoint[family]=stamp
        for kind in complete:
            filename='neural_results.json' if kind=='neural' else kind+'_results.json'
            if (unit/filename).exists():
                complete[kind].append(unit.name)
    events=[]
    with (run/'events.jsonl').open(encoding='utf-8') as f:
        for line in f:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # Writer may still be finishing its final append.
    starts={}
    durations=[]
    for event in events:
        if event.get('status')=='preparing':
            starts.setdefault(event['seed']*5+event['fold'],datetime.fromisoformat(event['time']).timestamp())
        if event.get('status')=='unit_started':
            starts.setdefault(event['unit'],datetime.fromisoformat(event['time']).timestamp())
        if event.get('status')=='unit_training_complete' and event['unit'] in starts:
            durations.append((datetime.fromisoformat(event['time']).timestamp()-starts[event['unit']])/60)
    remaining=units-len(complete['neural'])
    eta=None
    if durations:
        recent=durations[-3:]
        eta=dict(remaining_initial_queue_units=remaining,
                 rough_initial_queue_minutes=[round(remaining*min(recent),1),round(remaining*max(recent),1)],
                 basis='Recent completed initial-queue unit wall times, not GPU compute-hours; excludes queued RI21 and ongoing graph/CPU work.')
    gpu=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total',
                        '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
    snapshot=dict(time=datetime.now().astimezone().isoformat(),live_workers=workers,completion_markers=counts,
                  prepared_units=[u.name for u in sorted(run.glob('s*_f*')) if (u/'prepared.pt').exists()],
                  ri21_prepared_units=[u.name for u in sorted(run.glob('s*_f*')) if (u/'ri21_prepared.pt').exists()],
                  ri09d_prepared_caches=len(list(run.glob('s*_f*/RI09D/*/prepared.pt'))),
                  completed_result_units=complete,last_initial_queue_event=events[-1] if events else None,
                  checkpoint_age_seconds={k:round(time.time()-v,1) for k,v in last_checkpoint.items()},
                  gpu_snapshot=gpu.stdout.strip(),eta=eta)
    write_json(snapshot,run/'progress.json')
    return snapshot


def main():
    """Write the status artifact and print a concise verified progress summary."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    args=parser.parse_args()
    s=status(Path(args.run))
    print(json.dumps(dict(time=s['time'],live_workers=len(s['live_workers']),
          prepared_units=len(s['prepared_units']),ri21_prepared_units=len(s['ri21_prepared_units']),
          completion_markers=s['completion_markers'],completed_result_units=s['completed_result_units'],
          gpu=s['gpu_snapshot'],eta=s['eta']),indent=2),flush=True)


if __name__=='__main__':
    main()
