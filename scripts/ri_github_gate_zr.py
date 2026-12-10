"""Promote only the exact remote zr SHA with successful GitHub tests, by fast forward."""
import argparse
import json
import os
import re
import subprocess
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

from ri_handoff_zr import read, write

REPO = 'TheFinestArtist-Research/CS224W-Epi-Clock'


def command(repo, *args):
    """Execute fixed argv without a shell; never print credential-bearing errors."""
    result = subprocess.run(list(args), cwd=repo, capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=120,
                            env=dict(os.environ, GH_PROMPT_DISABLED='1'),
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise RuntimeError('Git/Actions operation failed: ' + args[0])
    return result.stdout.strip()


def eligible(sha, workflow, jobs):
    """Require this exact zr push's completed successful test workflow and jobs."""
    return (bool(re.fullmatch('[0-9a-f]{40}', sha)) and workflow.get('headSha') == sha
            and workflow.get('headBranch') == 'zr' and workflow.get('event') == 'push'
            and workflow.get('name') == 'tests' and workflow.get('status') == 'completed'
            and workflow.get('conclusion') == 'success' and bool(jobs)
            and all(j.get('status') == 'completed' and j.get('conclusion') == 'success' for j in jobs)
            and any(any('test' in s.get('name', '').lower() and s.get('conclusion') == 'success'
                        for s in j.get('steps', [])) for j in jobs))


def tick(policy, root):
    """Read remote CI, then non-force update main without touching the zr worktree."""
    repo = Path(policy['source_repo'])
    result = dict(observed_at=datetime.now(timezone.utc).isoformat(), status='checking',
                  repo=REPO, force_push=False, worktree_unchanged=True)
    if read(root / 'shutdown_state.json', {}).get('requested'):
        result['status'] = 'quota_shutdown_paused'
        return result
    origin = command(repo, 'git', 'remote', 'get-url', 'origin')
    if origin.startswith('git@github.com:'):
        name = origin.split(':', 1)[1]
    else:
        parsed = urllib.parse.urlsplit(origin)
        assert parsed.hostname == 'github.com'
        name = parsed.path.lstrip('/')
    assert name.removesuffix('.git').lower() == REPO.lower(), 'Origin mismatch'
    assert command(repo, 'git', 'config', 'core.hooksPath') == '.githooks', 'Required hook not enabled'
    command(repo, 'git', 'fetch', 'origin', 'main', 'zr')
    sha = command(repo, 'git', 'rev-parse', 'origin/zr')
    old = command(repo, 'git', 'rev-parse', 'origin/main')
    result.update(zr_sha=sha, main_before_sha=old)
    runs = json.loads(command(repo, 'gh', 'run', 'list', '-R', REPO, '--branch', 'zr',
              '--commit', sha, '--limit', '10', '--json', 'databaseId,name,event,headBranch,headSha,status,conclusion,url'))
    matches = [r for r in runs if r['name'] == 'tests' and r['event'] == 'push' and r['headSha'] == sha]
    if not matches:
        result['status'] = 'waiting_for_zr_tests'
        return result
    run = matches[0]
    details = json.loads(command(repo, 'gh', 'run', 'view', str(run['databaseId']), '-R', REPO,
                                 '--json', 'jobs,status,conclusion,headSha,url'))
    result.update(ci_run_url=run['url'], ci_status=details['status'], ci_conclusion=details['conclusion'])
    checked = dict(run, status=details['status'], conclusion=details['conclusion'], headSha=details['headSha'])
    if not eligible(sha, checked, details['jobs']):
        result['status'] = 'waiting_or_failed_zr_tests'
        return result
    result['successful_jobs'] = [j['name'] for j in details['jobs']]
    if not policy.get('main_promotion_on_zr_ci_success'):
        result['status'] = 'verified_promotion_not_enabled'
        return result
    if old == sha:
        result.update(status='main_already_current', main_after_sha=old)
        return result
    ancestor = subprocess.run(['git', 'merge-base', '--is-ancestor', old, sha], cwd=repo,
                              capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if ancestor.returncode != 0:
        result['status'] = 'main_diverged_no_promotion'
        return result
    current = command(repo, 'git', 'ls-remote', '--heads', 'origin', 'refs/heads/zr').split()[0]
    if current != sha:
        result['status'] = 'zr_advanced_recheck_required'
        return result
    if read(root / 'shutdown_state.json', {}).get('requested'):
        result['status'] = 'quota_shutdown_paused'
        return result
    # No +, force or force-with-lease: the server also enforces fast-forward ancestry.
    command(repo, 'git', 'push', 'origin', sha + ':refs/heads/main')
    after = command(repo, 'git', 'ls-remote', '--heads', 'origin', 'refs/heads/main').split()[0]
    assert after == sha, 'Remote main changed during verification'
    result.update(status='main_fast_forwarded', main_after_sha=after)
    # This non-force fetch updates local main only if safe and not checked out elsewhere.
    local = subprocess.run(['git', 'fetch', 'origin', 'refs/heads/main:refs/heads/main'], cwd=repo,
                           capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    result['local_main_fast_forwarded'] = local.returncode == 0
    return result


def self_test():
    """Reject pending/failed/skipped/older-head/other-branch workflows."""
    sha = 'a' * 40
    run = dict(headSha=sha, headBranch='zr', event='push', name='tests', status='completed', conclusion='success')
    jobs = [dict(status='completed', conclusion='success', steps=[dict(name='Run tests', conclusion='success')])]
    assert eligible(sha, run, jobs)
    for key, value in [('headSha', 'b' * 40), ('headBranch', 'main'), ('status', 'in_progress'), ('conclusion', 'failure')]:
        assert not eligible(sha, dict(run, **{key: value}), jobs)
    assert not eligible(sha, run, [])
    assert not eligible(sha, run, [dict(jobs[0], conclusion='skipped')])
    assert not eligible(sha, run, [dict(jobs[0], steps=[dict(name='Run tests', conclusion='skipped')])])
    print('Exact SHA/branch/push, complete successful jobs and actual test-step gates PASS')


def main():
    """Monitor every5minutes; pause promotion on the research quota-stop latch."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--follow', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    a = parser.parse_args()
    if a.self_test:
        self_test()
        return
    assert a.policy is not None
    root = a.policy.resolve().parent
    while True:
        policy = read(a.policy)
        if not policy.get('enabled'):
            return
        try:
            result = tick(policy, root)
        except Exception as error:
            result = dict(observed_at=datetime.now(timezone.utc).isoformat(), status='error', error_type=type(error).__name__)
            write(root / 'github_promotion_state.json', result)
            if not a.follow:
                raise
        write(root / 'github_promotion_state.json', result)
        print(json.dumps(result), flush=True)
        if not a.follow or result['status'] == 'quota_shutdown_paused':
            return
        for _ in range(20):
            if read(root / 'shutdown_state.json', {}).get('requested'):
                return
            time.sleep(15)


if __name__ == '__main__':
    main()
