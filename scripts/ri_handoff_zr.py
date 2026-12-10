"""Persist portable research state and latch a native-quota graceful stop signal."""
import argparse
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

EXPECTED_RUN = Path(r'C:\Users\zyren\cs224w_ri_runs\runs\ri18_20261209_a')


def read(path, fallback=None):
    """Read complete atomically published JSON, never interpret its text as code."""
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else fallback


def write(path, value):
    """Publish one complete text or JSON snapshot atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(value if isinstance(value, str) else json.dumps(value, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def remaining(quota):
    """Accept only an available numeric300-minute native-tool measurement."""
    if not quota or not quota.get('available') or quota.get('window_minutes') != 300:
        return None
    source = quota.get('source')
    if source == 'codex_app_server/account/rateLimits/read':
        if quota.get('account_verified') is not True:
            return None
    elif source != 'mcp__codex_app__get_usage_limits':
        return None
    value = quota.get('remaining_percent')
    return float(value) if type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 100 else None


def stop_signal(run, root, quota):
    """Latch a stop below2percent; never delete STOP or terminate any process."""
    state = read(root / 'shutdown_state.json', dict(requested=False))
    value = remaining(quota)
    if value is not None and value < 2 and not state.get('requested'):
        state = dict(requested=True, reason='Native Codex300-minute quota below2percent',
                     remaining_percent=value, requested_at=datetime.now(timezone.utc).isoformat())
        write(root / 'shutdown_state.json', state)
    if state.get('requested'):
        try:
            with (run / 'STOP').open('x', encoding='utf-8') as f:
                f.write(json.dumps(state, indent=2) + '\n')
        except FileExistsError:
            pass  # Preserve an existing user stop reason.
    return state


def git(repo, *args):
    """Read Git state without shells, hooks, fsmonitor IPC or credentials."""
    result = subprocess.run(['git', '-c', 'core.fsmonitor=false', '-c', 'core.quotepath=false',
                             '-C', str(repo), *args], capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=30)
    if result.returncode:
        raise RuntimeError('git read failed: ' + result.stderr[:300])
    return result.stdout.rstrip()


def actors(run, execution):
    """Observe only registered research actors with this exact run argument."""
    source = (execution / 'scripts/supervise_ri_zr.ps1').read_text(encoding='utf-8-sig')
    allowed = set(re.findall(r"Script='([^']+)'", source)) | {'supervise_ri_zr.ps1'}
    found = []
    for process in psutil.process_iter(['pid', 'name', 'cmdline', 'create_time', 'cpu_times']):
        try:
            info = process.info
            args = info['cmdline'] or []
            if str(run) not in args:
                continue
            names = {v.replace('\\', '/').rsplit('/', 1)[-1] for v in args}
            scripts = names & allowed
            if not scripts:
                continue
            found.append(dict(pid=info['pid'], name=info['name'], script=sorted(scripts), command=args,
                              created=info['create_time'], cpu_seconds=info['cpu_times'].user + info['cpu_times'].system))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def snapshot(policy, root, quota, shutdown):
    """Capture live status, safe pending patches and current continuation instructions."""
    run, execution, original = map(Path, [policy['run'], policy['execution_repo'], policy['source_repo']])
    scripts = str(execution / 'scripts')
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import ri_status_zr
    progress = importlib.reload(ri_status_zr).status(run)
    owned = actors(run, execution)
    state = dict(observed_at=datetime.now(timezone.utc).isoformat(), quota=quota,
                 shutdown=shutdown, stop_file_exists=(run / 'STOP').exists(), owned_processes=owned,
                 quiescent=len(owned) == 0, progress=progress,
                 git=dict(original_branch=git(original, 'branch', '--show-current'),
                          original_head=git(original, 'rev-parse', 'HEAD'),
                          original_status=git(original, 'status', '--porcelain=v1', '--untracked-files=all'),
                          execution_head=git(execution, 'rev-parse', 'HEAD'),
                          execution_status=git(execution, 'status', '--porcelain=v1', '--untracked-files=all')),
                 maintenance=read(root / 'maintenance_state.json', {}),
                 quota_watcher=read(root / 'quota_watcher_status.json', {}),
                 github_promotion=read(root / 'github_promotion_state.json', {}))
    safe = ['scripts/*_zr.py', 'scripts/supervise_ri_zr.ps1', 'reports/handoff/**',
            'reports/plan/ri*', 'reports/ci/ri*', 'reports/diagnostics/*_zr_*',
            'log/2026-12-09_zr_ri_execution_progress.md']
    patch = git(original, 'diff', '--binary', '--no-ext-diff', 'HEAD', '--', *safe)
    write(root / 'pending_tracked.patch', patch + '\n')
    # Preserve only explicitly scoped new source/docs; never copy data, weights or tokens.
    pending = git(original, 'ls-files', '--others', '--exclude-standard', '--', *safe).splitlines()
    for name in pending:
        source = (original / name).resolve()
        assert source.is_relative_to(original.resolve())
        if source.is_file() and source.stat().st_size <= 1048576:
            destination = root / 'pending_files' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    state['pending_untracked_files'] = pending
    write(root / 'runtime_state.json', state)
    core = (root / 'HANDOFF_CORE.md').read_text(encoding='utf-8')
    counts = {key: value for key, value in progress['completion_markers'].items()
              if key in ['RI04D', 'RI05E', 'RI06E', 'RI01C', 'RI18F']}
    live = dict(observed_at=state['observed_at'], quota=quota, shutdown=shutdown,
                quiescent=state['quiescent'], source_git=state['git'], counts=counts,
                gpu=progress['gpu_snapshot'], checkpoint_age_seconds=progress['checkpoint_age_seconds'],
                actor_pids=[a['pid'] for a in owned], maintenance=state['maintenance'],
                quota_watcher=state['quota_watcher'], github_promotion=state['github_promotion'])
    write(root / 'HANDOFF_CONTEXT_LATEST.md', core + '\n\n## Latest machine-observed state\n\n```json\n' +
          json.dumps(live, indent=2) + '\n```\n\nSee runtime_state.json for exact observed commands. Pending tracked patch and scoped untracked source copies are adjacent. Never apply them blindly over newer work.\n')
    return state


def self_test():
    """Verify strict thresholds, unknown quota and reset-persistent stop latching."""
    with tempfile.TemporaryDirectory(prefix='quota-handoff-test-') as directory:
        root = Path(directory)
        run = root / 'synthetic-run'
        run.mkdir()
        base = dict(source='mcp__codex_app__get_usage_limits', available=True, window_minutes=300)
        assert remaining(dict(base, remaining_percent=None)) is None
        assert remaining(dict(base, remaining_percent=float('nan'))) is None
        stop_signal(run, root, dict(base, remaining_percent=2))
        assert not (run / 'STOP').exists()
        stop_signal(run, root, dict(base, remaining_percent=1))
        assert (run / 'STOP').exists()
        previous = (run / 'STOP').read_bytes()
        stop_signal(run, root, dict(base, remaining_percent=100))
        assert (run / 'STOP').read_bytes() == previous
    print('Unknown/strict2percent threshold, synthetic-only STOP and reset-persistent latch PASS')


def main():
    """Export without AI calls; native quota is supplied by the scheduled heartbeat."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--follow', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    assert args.policy is not None
    root = args.policy.resolve().parent
    last = 0.
    while True:
        policy = read(args.policy)
        if not policy.get('enabled'):
            return
        run = Path(policy['run']).resolve()
        assert run == EXPECTED_RUN.resolve(), 'Refuse to signal a different research run'
        quota = read(root / 'quota_latest.json', {})
        shutdown = stop_signal(run, root, quota)
        value = remaining(quota)
        interval = 60 if value is None or value < 10 else 300
        urgent = shutdown.get('requested') or (run / 'STOP').exists()
        if time.monotonic() - last >= interval or urgent or not args.follow:
            try:
                state = snapshot(policy, root, quota, shutdown)
                last = time.monotonic()
                if urgent and state['quiescent']:
                    write(root / 'shutdown_complete.json', dict(completed_at=state['observed_at'],
                          quiescent=True, prompt='HANDOFF_PROMPT.md'))
                    return
                print(json.dumps(dict(time=state['observed_at'], quota_remaining=value,
                                      actors=len(state['owned_processes']), shutdown=bool(shutdown.get('requested')))), flush=True)
            except Exception as error:
                write(root / 'export_error.json', dict(time=datetime.now(timezone.utc).isoformat(), error=str(error)))
                if not args.follow:
                    raise
        if not args.follow:
            return
        time.sleep(15)


if __name__ == '__main__':
    main()
