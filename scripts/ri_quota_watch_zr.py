"""Poll official Codex account-limit metadata without starting any model turn."""
import argparse
import hashlib
import json
import math
import queue
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from ri_handoff_zr import EXPECTED_RUN, read, write, remaining, stop_signal


class LimitsClient:
    """Own one private stdio app-server connection and only read rate-limit metadata."""
    def __init__(self, executable, cwd):
        """Use the installed first-party CLI; expose no TCP listener or credentials."""
        self.process = subprocess.Popen([executable, 'app-server', '--listen', 'stdio://'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding='utf-8', cwd=cwd,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.messages = queue.Queue()
        self.counter = 0
        threading.Thread(target=self._reader, daemon=True).start()
        try:
            self.call('initialize', dict(clientInfo=dict(name='cs224w_quota_metadata', version='1.0')))
            self.process.stdin.write(json.dumps(dict(method='initialized', params={})) + '\n')
            self.process.stdin.flush()
        except Exception:
            self.close()
            raise

    def _reader(self):
        """Read responses; never log raw auth/account payloads or notifications."""
        for line in self.process.stdout:
            try:
                self.messages.put(json.loads(line))
            except json.JSONDecodeError:
                pass
        self.messages.put(None)

    def call(self, method, params=None):
        """Forbid turns, logins, resets, messages, purchases and all non-read methods."""
        assert method in ['initialize', 'account/rateLimits/read']
        self.counter += 1
        identifier = self.counter
        self.process.stdin.write(json.dumps(dict(id=identifier, method=method, params=params or {})) + '\n')
        self.process.stdin.flush()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            message = self.messages.get(timeout=max(.01, deadline - time.monotonic()))
            if message is None:
                raise RuntimeError('Quota metadata connection closed')
            if message.get('id') == identifier:
                if 'error' in message:
                    raise RuntimeError('Quota metadata RPC error')
                return message['result']
        raise TimeoutError('Quota metadata response deadline')

    def close(self):
        """Close only the app-server process owned by this read-only client."""
        try:
            self.process.stdin.close()
        except (OSError, BrokenPipeError):
            pass
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=3)


def sanitize(result, expected_account_hash):
    """Verify account identity, then retain only the native Codex300-minute window."""
    account = result.get('accountId')
    assert isinstance(account, str) and expected_account_hash
    assert hashlib.sha256(account.encode()).hexdigest() == expected_account_hash, 'Quota account mismatch'
    bucket = (result.get('rateLimitsByLimitId') or {}).get('codex') or result.get('rateLimits') or {}
    window = next((v for v in [bucket.get('primary'), bucket.get('secondary')]
                   if v and v.get('windowDurationMins') == 300), None)
    assert window is not None, 'Codex300-minute window unavailable'
    used = window.get('usedPercent')
    assert type(used) in (int, float) and math.isfinite(used) and used >= 0, 'Quota percentage unavailable'
    return dict(source='codex_app_server/account/rateLimits/read',
                observed_at=datetime.now(timezone.utc).isoformat(), account_verified=True,
                available=True, window_minutes=300, used_percent=used,
                remaining_percent=max(0., min(100., 100 - used)), resets_at_unix=window.get('resetsAt'))


def self_test():
    """Reject a different account and missing limits; never create a real STOP."""
    expected = hashlib.sha256(b'synthetic-account').hexdigest()
    response = dict(accountId='synthetic-account', rateLimitsByLimitId=dict(codex=dict(
        primary=dict(usedPercent=91, windowDurationMins=300, resetsAt=1))))
    q = sanitize(response, expected)
    assert q['remaining_percent'] == 9 and remaining(q) == 9
    try:
        sanitize(response, 'different')
        raise RuntimeError('Wrong account accepted')
    except AssertionError:
        pass
    assert remaining(dict(q, account_verified=False)) is None
    print('Official metadata account binding,300-minute selection and unverified-source rejection PASS')


def main():
    """Poll5minutes normally/1minute below10percent, including while a chat is busy."""
    p = argparse.ArgumentParser()
    p.add_argument('--policy', type=Path)
    p.add_argument('--follow', action='store_true')
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    assert a.policy is not None
    root = a.policy.resolve().parent
    client, due = None, 0.
    try:
        while True:
            policy = read(a.policy)
            if not policy.get('enabled') or not policy.get('quota_monitor_enabled', True) or (root / 'shutdown_complete.json').exists():
                return
            run = Path(policy['run']).resolve()
            assert run == EXPECTED_RUN.resolve(), 'Unexpected research run'
            current = read(root / 'quota_latest.json', {})
            value = remaining(current)
            if value is not None and value < 10:
                due = min(due, time.monotonic() + 60)
            if time.monotonic() >= due:
                try:
                    if client is None:
                        executable = policy.get('codex_executable') or shutil.which('codex')
                        assert executable, 'First-party Codex executable unavailable'
                        client = LimitsClient(executable, str(root))
                    quota = sanitize(client.call('account/rateLimits/read'), policy['quota_account_sha256'])
                    write(root / 'quota_latest.json', quota)
                    state = stop_signal(run, root, quota)
                    write(root / 'quota_watcher_status.json', dict(observed_at=quota['observed_at'],
                          available=True, account_verified=True, remaining_percent=quota['remaining_percent'],
                          metadata_only=True, model_turns_started=0, shutdown_requested=state.get('requested', False)))
                    print(json.dumps(dict(time=quota['observed_at'], remaining_percent=quota['remaining_percent'],
                                          account_verified=True, model_turns_started=0)), flush=True)
                    interval = 60 if quota['remaining_percent'] < 10 else 300
                except Exception as error:
                    write(root / 'quota_watcher_status.json', dict(observed_at=datetime.now(timezone.utc).isoformat(),
                          available=False, error_type=type(error).__name__, metadata_only=True))
                    if client is not None:
                        client.close()
                        client = None
                    interval = 60
                    if not a.follow:
                        raise
                due = time.monotonic() + interval
            if not a.follow:
                return
            time.sleep(15)
    finally:
        if client is not None:
            client.close()


if __name__ == '__main__':
    main()
