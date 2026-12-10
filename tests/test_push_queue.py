"""Tests for the queue of the GNN push (src/push_queue.py; S0 component C12).

Every job here is a fake runner: a small script saved as src/train_gnn.py and src/matched_enet.py
in a temporary worktree. It records its arguments and exits with a planned code, so no training
runs and the GPU is never touched. The worktree check, the scan for other GPU jobs and the RAM
reading are replaced in most tests (this machine may run real GPU jobs while the tests run); the
tests of those gates use fake values (psutil monkeypatched) or only processes the test started.

* Retries: exit 5 is retried 3 times with --resume; exits 2, 3 and 4 are not retried; a smoke
  run is not retried on an out-of-memory stop, a matched_enet smoke run not at all (it has no
  --resume); exit 6 resumes the same run folder with half the eval batch (a resource setting,
  not part of config_id), but not in an S5 run (a smaller eval batch could change the frozen
  predictions). Only attempts that failed on their own without progress use a retry: Ctrl+C, a
  STOP-file pause, an unknown end (a reboot) and a crash after new fit rows do not; a cap on all
  attempts still ends a crash loop.
* Gates: the RAM gate waits; the start gap spaces two starts; another GPU job (also a P10 lane's
  queue script between two runs, or any python process nvidia-smi lists with a CUDA context)
  blocks every start, but the queue's own lanes do not, and a
  reused parent pid does not make a foreign job the queue's own; the worktree must be detached,
  clean and at --commit (real git), and the freeze file counts only when committed, in push_io's
  format with its files unchanged, and with the worktree at the frozen commit or a later commit
  that changes only push outputs (push_io's S5 commit rule).
* Refusals: non-sealed argv, outer runs before F2, flags the queue sets, abbreviations, taken
  run folders, a second queue, a changed job, a resume at another commit.
* Records: exits.csv feeds ``push_registry``; a restarted queue continues; outputs are copied
  into the clone; job output stays in the logs folder.

Run from the repo root::

    python -m pytest tests/test_push_queue.py -q
"""

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import freeze_toy  # noqa: E402
import push_io  # noqa: E402
import push_queue as pq  # noqa: E402
import push_registry  # noqa: E402

COMMIT = "c" * 40

# The fake job. Each call writes calls/<tag>.started at its start and one record file at its end
# (calls/<tag>__<n>.json), and exits with the n-th planned code of its --out-tag (FAKE_PLAN:
# {tag: [code or {"code", "sleep", "until", "stop"}]}; "until": wait, at most 30 s, until the job
# with that tag has started).
FAKE_RUNNER = '''"""Fake push job (tests/test_push_queue.py)."""
import json
import os
import sys
import time
from pathlib import Path

argv = sys.argv[1:]
tag = argv[argv.index("--out-tag") + 1]
calls = Path(os.environ["FAKE_CALLS"])
n = len(list(calls.glob(tag + "__*.json")))
steps = json.loads(Path(os.environ["FAKE_PLAN"]).read_text()).get(tag, [0])
step = steps[min(n, len(steps) - 1)]
step = step if isinstance(step, dict) else {"code": step}
t0 = time.time()
kind = "smoke" if "--smoke" in argv else "outer" if "--outer-after-f2" in argv else "runs"
out = Path("results/dev_lk_push") / kind / tag.lstrip("_")
out.mkdir(parents=True, exist_ok=True)
(out / "config.json").write_text(json.dumps({"calls": n + 1}) + "\\n")
(calls / f"{tag}.started").write_text("")
print("fake job output", tag, flush=True)
time.sleep(step.get("sleep", 0))
while step.get("until") and not (calls / f"{step['until']}.started").exists() and time.time() < t0 + 30:
    time.sleep(0.02)
if step.get("fits"):                         # new rows in inner_fits.csv: the attempt made progress
    fits = out / "inner_fits.csv"
    if not fits.exists():
        fits.write_text("status\\n")
    with open(fits, "a") as fh:
        fh.write("ok\\n" * step["fits"])
if step.get("stop"):
    Path(os.environ["FAKE_STOP"]).write_text("")
rec = {"script": Path(sys.argv[0]).name, "tag": tag, "argv": argv, "start": t0, "end": time.time()}
(calls / f"{tag}__{n + 1}.json").write_text(json.dumps(rec))
sys.exit(step.get("code", 0))
'''


def argv(tag, *extra, script="src/train_gnn.py", sealed=("--val-only",)):
    """A job argv: the script, a sealed flag, one model, the extra args and --out-tag."""
    return [script, *sealed, "--models", "gcn", *extra, "--out-tag", tag]


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fake worktree with the fake runner, a logs folder, and the gates replaced (all pass)."""
    wt = tmp_path / "wt"
    (wt / "src").mkdir(parents=True)
    (wt / "results").mkdir()
    for name in ("train_gnn.py", "matched_enet.py"):
        (wt / "src" / name).write_text(FAKE_RUNNER)
    calls = tmp_path / "calls"
    calls.mkdir()
    logs = tmp_path / "logs"
    monkeypatch.setenv("FAKE_CALLS", str(calls))
    monkeypatch.setenv("FAKE_PLAN", str(tmp_path / "plan.json"))
    monkeypatch.setenv("FAKE_STOP", str(logs / "STOP"))
    monkeypatch.setattr(pq, "check_worktree", lambda worktree, commit: COMMIT)
    monkeypatch.setattr(pq, "other_queues", lambda: [])
    monkeypatch.setattr(pq, "foreign_gpu_jobs", lambda own_roots=(), patterns=(): [])
    monkeypatch.setattr(pq, "gpu_compute_pids", lambda: set())         # this machine's GPU jobs never count
    monkeypatch.setattr(pq, "free_ram_gb", lambda: 64.0)
    monkeypatch.setattr(pq, "freeze_tracked", lambda worktree: False)
    return SimpleNamespace(tmp=tmp_path, wt=wt, calls=calls, logs=logs, root=wt / "results" / "dev_lk_push")


def write_jobs(path: Path, jobs) -> Path:
    """A jobs file from (job_id, lane, argv) tuples."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["job_id", "lane", "argv"])
        for job_id, lane, a in jobs:
            w.writerow([job_id, lane, json.dumps(a)])
    return path


def make_queue(world, jobs, plan=None, name="q1", **kw):
    """A queue over ``jobs`` with the fake ``plan``, polling fast and with no start gap."""
    (world.tmp / "plan.json").write_text(json.dumps(plan or {}))
    path = write_jobs(world.tmp / f"{name}.csv", jobs)
    kw = {"poll": 0.02, "start_gap": 0, "python": sys.executable, **kw}
    return pq.Queue(path, world.wt, COMMIT, world.logs, **kw)


def calls(world, tag=None):
    """The fake runner's records, in start order (only ``tag``'s if given)."""
    recs = [json.loads(p.read_text()) for p in world.calls.glob("*.json")]
    return sorted((r for r in recs if tag is None or r["tag"] == tag), key=lambda r: r["start"])


def exits(world, name="q1"):
    """The queue's exits.csv rows (strings)."""
    return pq.read_exits_rows(world.root / "queue" / name / "exits.csv")


def count(a, flag):
    """How often ``flag`` occurs in an argv."""
    return sum(t == flag for t in a)


# ---------------------------------------------------------------------------------------------
# Retries


def test_exit_5_is_retried_three_times_with_resume(world, capsys):
    q = make_queue(world, [("j1", "A", argv("_xx_a")), ("j2", "A", argv("_xx_c"))], {"_xx_a": [5], "_xx_c": [0]})
    assert q.run() == 0
    runs = calls(world, "_xx_a")
    assert len(runs) == 1 + pq.MAX_RETRIES == 4
    assert [count(r["argv"], "--resume") for r in runs] == [0, 1, 1, 1]
    for r in runs:                                                      # amendment 9: the queue passes it
        assert count(r["argv"], "--gpu-mem-fraction") == 1 and pq.get_opt(r["argv"], "--gpu-mem-fraction") == "0.75"
    later = calls(world, "_xx_c")
    assert len(later) == 1 and later[0]["start"] > runs[-1]["end"]     # the lane goes on after the last try
    rows = exits(world)
    assert [(r["job_id"], r["attempt"], r["exit_code"]) for r in rows] == [
        ("j1", "1", "5"), ("j1", "2", "5"), ("j1", "3", "5"), ("j1", "4", "5"), ("j2", "1", "0")]
    assert rows[0]["reason"] == "first attempt" and "--resume (retry 1 of 3)" in rows[1]["reason"]
    assert "3 retries used" in rows[3]["decision"] and rows[4]["decision"] == "done"
    assert all(r["commit"] == COMMIT and r["lane"] == "A" and r["end"] for r in rows)
    assert list(rows[0]) == list(pq.EXITS_FILE_COLUMNS)
    # Job output goes to the logs folder, never to the queue's console.
    assert "fake job output _xx_a" in (world.logs / "stdout_j1_4.txt").read_text()
    assert [r["stdout"] for r in rows[:2]] == ["stdout_j1_1.txt", "stdout_j1_2.txt"]
    out = capsys.readouterr().out
    assert "fake job output" not in out and "exit 5" in out
    E = push_registry.read_exits(world.root)                           # the registry reads this file
    assert E.folder.tolist() == ["xx_a"] * 4 + ["xx_c"] and E.kind.unique().tolist() == ["runs"]


@pytest.mark.parametrize("code", [2, 3, 4])
def test_exits_2_3_and_4_are_not_retried(world, code):
    q = make_queue(world, [("j1", "A", argv("_xx_a"))], {"_xx_a": [code, 0]})
    assert q.run() == 0
    assert len(calls(world)) == 1
    row, = exits(world)
    assert row["exit_code"] == str(code) and row["decision"].startswith(f"no retry: exit {code}")


@pytest.mark.parametrize("code", [5, 6])
def test_a_smoke_run_is_not_retried_after_running_out_of_memory(world, code):
    q = make_queue(world, [("j1", "A", argv("_xx_s", "--eval-batch", "128", sealed=("--smoke",)))], {"_xx_s": [code]})
    assert q.run() == 0
    assert len(calls(world)) == 1 and "smoke run" in exits(world)[0]["decision"]
    assert push_registry.read_exits(world.root).kind.tolist() == ["smoke"]


def test_another_exit_code_is_retried_with_resume(world):
    q = make_queue(world, [("j1", "A", argv("_xx_a"))], {"_xx_a": [1, 0]})
    assert q.run() == 0
    assert [count(r["argv"], "--resume") for r in calls(world)] == [0, 1]
    assert [r["exit_code"] for r in exits(world)] == ["1", "0"]


def test_exit_6_resumes_the_same_run_with_half_the_eval_batch(world):
    """The eval batch is a resource setting (not part of config_id, and C3 lets a resume change
    it), so the retry continues the same run folder and keeps its finished fits."""
    jobs = [("j1", "A", argv("_xx_b", "--eval-batch", "128")),
            ("j2", "A", argv("_xx_d")),                                        # default eval batch 512
            ("j3", "A", ["src/matched_enet.py", "--family", "enet", "--out-tag", "_xx_e"])]
    plan = {"_xx_b": [6, 5, 0], "_xx_d": [6, 0], "_xx_e": [6, 0]}
    assert make_queue(world, jobs, plan).run() == 0
    b = calls(world, "_xx_b")
    assert [pq.get_opt(r["argv"], "--eval-batch") for r in b] == ["128", "64", "64"]
    assert [count(r["argv"], "--eval-batch") for r in b] == [1, 1, 1]
    assert [count(r["argv"], "--resume") for r in b] == [0, 1, 1]
    assert [pq.get_opt(r["argv"], "--out-tag") for r in b] == ["_xx_b"] * 3
    d = calls(world, "_xx_d")
    assert len(d) == 2 and pq.get_opt(d[1]["argv"], "--eval-batch") == "256" and count(d[1]["argv"], "--resume") == 1
    e = calls(world, "_xx_e")                                    # no eval batch: a plain --resume retry
    assert len(e) == 2 and not any("--eval-batch" in r["argv"] for r in e) and count(e[1]["argv"], "--resume") == 1
    rows = [r for r in exits(world) if r["job_id"] == "j1"]
    assert [(r["out_tag"], r["eval_batch"], r["exit_code"]) for r in rows] == [
        ("_xx_b", "128", "6"), ("_xx_b", "64", "5"), ("_xx_b", "64", "0")]
    assert "eval batch 128 -> 64, same run folder" in rows[1]["reason"]
    assert exits(world)[-1]["eval_batch"] == ""                                 # matched_enet
    # The registry sees one run folder, whose last attempt succeeded.
    reg = push_registry.collect(world.root).set_index("run_tag")
    assert "_xx_b_eb64" not in reg.index
    assert reg.loc["_xx_b", "status"] == "ok" and reg.loc["_xx_b", "attempts"] == 3


def test_retry_decision_rules():
    a = argv("_xx_a", "--eval-batch", "2")
    assert pq.retry_decision("train_gnn", a, 0, 0)[:2] == (False, "done")
    assert pq.retry_decision("train_gnn", a, 5, 3)[0] is False
    retry, why, nxt = pq.retry_decision("train_gnn", a, None, 0)
    assert retry and "unknown" in why and nxt == a + ["--resume"]
    retry, _, nxt = pq.retry_decision("train_gnn", a + ["--resume"], 6, 1)
    assert retry and nxt.count("--resume") == 1 and pq.get_opt(nxt, "--eval-batch") == "1"
    assert pq.get_opt(nxt, "--out-tag") == "_xx_a"                              # the same run folder
    assert pq.retry_decision("train_gnn", nxt, 6, 2)[0] is False                  # eval batch 1
    # An S5 run keeps the eval batch that F2 froze: no retry on 6, a plain resume on 5.
    outer = argv("_xx_o", sealed=("--outer-after-f2",))
    retry, why, _ = pq.retry_decision("train_gnn", outer, 6, 0)
    assert not retry and "S5" in why
    retry, _, nxt = pq.retry_decision("train_gnn", outer, 5, 0)
    assert retry and nxt == outer + ["--resume"]
    assert pq.retry_decision("matched_enet", ["src/matched_enet.py", "--outer-after-f2", "--out-tag", "_xx_m"], 6, 0)[0]
    # A matched_enet smoke run has no --resume: never retried (train_gnn's smoke run is, on 1).
    m_smoke = ["src/matched_enet.py", "--smoke", "--out-tag", "_xx_m"]
    for code in (1, None):
        retry, why, _ = pq.retry_decision("matched_enet", m_smoke, code, 0)
        assert not retry and "has no --resume" in why
    assert pq.retry_decision("train_gnn", argv("_xx_s", sealed=("--smoke",)), 1, 0)[0]
    # Only attempts that failed on their own without progress spend a retry; attempts are capped.
    retry, why, _ = pq.retry_decision("train_gnn", a, 15, 3, free="ended by the STOP file", attempts=8)
    assert retry and "no retry used: ended by the STOP file" in why
    assert pq.retry_decision("train_gnn", a, 1, 3, attempts=8)[:2] == (False, "no retry: 3 retries used")
    assert pq.retry_decision("train_gnn", a, 1, 0, free="x", attempts=pq.MAX_ATTEMPTS)[:2] == (
        False, f"no retry: {pq.MAX_ATTEMPTS} attempts made")
    row = {"exit_code": "1", "ended_by": "", "fits_before": "4", "fits_after": "4"}
    assert pq.free_reason(row) == "" and pq.free_reason({**row, "fits_after": "6"}).endswith("(2 new fit rows)")
    assert pq.free_reason({**row, "exit_code": ""}).startswith("its end is unknown")
    assert pq.free_reason({**row, "ended_by": "Ctrl+C"}) == "ended by Ctrl+C"
    assert pq.free_reason({"exit_code": "1"}) == ""                     # an older exits.csv row: it counts
    assert pq.retries_spent([row, {**row, "ended_by": "Ctrl+C"}, {**row, "fits_after": "9"}, row]) == 2


def test_a_job_that_makes_progress_is_retried_beyond_three_crashes(world):
    """Crashes after new fit rows use no retry (a long S2 job that crashes now and then goes on);
    crashes without progress do, and a fourth one ends the job."""
    plan = {"_xx_a": [{"code": 1, "fits": 2}] * 5 + [0], "_xx_c": [{"code": 1, "fits": 1}, 1, 1, 1, 1, 0]}
    assert make_queue(world, [("j1", "A", argv("_xx_a")), ("j2", "A", argv("_xx_c"))], plan).run() == 0
    rows = [r for r in exits(world) if r["job_id"] == "j1"]
    assert [r["exit_code"] for r in rows] == ["1"] * 5 + ["0"]
    assert [(r["fits_before"], r["fits_after"]) for r in rows] == [(str(2 * i), str(2 * i + 2)) for i in range(5)] + [
        ("10", "10")]
    assert all("no retry used: it made progress (2 new fit rows)" in r["decision"] for r in rows[:5])
    rows = [r for r in exits(world) if r["job_id"] == "j2"]
    assert [r["exit_code"] for r in rows] == ["1"] * 5                     # 1 with progress, then 3 retries
    assert rows[-1]["decision"] == "no retry: 3 retries used" and "retry 3 of 3" in rows[-1]["reason"]


def test_pauses_and_reboots_use_no_retry(world):
    """A job paused twice (Ctrl+C, the STOP file and an ended python), stopped by a reboot (no exit
    code) and crashed once after progress still has its 3 retries."""
    first = argv("_xx_a") + ["--gpu-mem-fraction", "0.75"]
    then = pq.with_resume(first)
    prior = [(first, "3221225786", "Ctrl+C", 0, 0), (then, "15", "the STOP file", 0, 0), (then, "", "", 0, ""),
             (then, "1", "", 0, 5)]
    rows = [{"job_id": "j1", "attempt": i + 1, "start": f"2026-11-0{i + 1}T00:00:00Z", "end": "" if code == "" else "x",
             "exit_code": code, "argv": json.dumps(a), "lane": "A", "commit": COMMIT, "out_tag": "_xx_a",
             "eval_batch": 512, "reason": "", "decision": "", "stdout": "", "fits_before": b, "fits_after": f,
             "ended_by": e} for i, (a, code, e, b, f) in enumerate(prior)]
    (world.root / "queue" / "q1").mkdir(parents=True)
    pq.write_exits_rows(world.root / "queue" / "q1" / "exits.csv", rows)
    assert make_queue(world, [("j1", "A", argv("_xx_a"))], {"_xx_a": [1]}).run() == 0
    E = exits(world)
    assert [r["exit_code"] for r in E] == ["3221225786", "15", "", "1", "1", "1", "1", "1"]
    assert "no retry used: it made progress (5 new fit rows)" in E[4]["reason"]
    assert ["retry 1 of 3" in E[5]["reason"], "retry 2 of 3" in E[6]["reason"], "retry 3 of 3" in E[7]["reason"]] == [
        True] * 3
    assert E[-1]["decision"] == "no retry: 3 retries used"


def test_an_attempt_ended_by_the_stop_file_uses_no_retry(world):
    """The STOP file pauses the queue; the attempt that ends while it exists (the user ends its
    python) is recorded as ended by it, and the queue started again resumes it as a free retry."""
    jobs = [("j1", "A", argv("_xx_a"))]
    assert make_queue(world, jobs, {"_xx_a": [{"code": 15, "stop": True}, 0]}).run() == 0
    row, = exits(world)
    assert row["ended_by"] == "the STOP file" and row["decision"].endswith("not started: STOP file")
    (world.logs / "STOP").unlink()
    assert make_queue(world, jobs, {"_xx_a": [{"code": 15, "stop": True}, 0]}).run() == 0
    rows = exits(world)
    assert [r["exit_code"] for r in rows] == ["15", "0"] and "no retry used: ended by the STOP file" in rows[1]["reason"]


def test_the_flags_and_the_default_eval_batch_are_train_gnns():
    import train_gnn
    ap = train_gnn.build_parser()
    assert ap.parse_args([]).eval_batch == pq.DEFAULT_EVAL_BATCH
    flags = set(ap._option_string_actions)
    assert set(pq.GUARDED_FLAGS) <= flags
    # No real flag is refused as an abbreviation of a guarded one.
    assert not [(f, g) for f in flags - set(pq.GUARDED_FLAGS) for g in pq.GUARDED_FLAGS if g.startswith(f)]


# ---------------------------------------------------------------------------------------------
# Gates


def test_the_ram_gate_waits(world, monkeypatch, capsys):
    monkeypatch.setattr(pq, "free_ram_gb", REAL_FREE_RAM)
    reads, values = [], [4, 8, 20]

    def virtual_memory():
        """psutil.virtual_memory with 4, 8, then 20 GiB available."""
        reads.append(1)
        return SimpleNamespace(available=values[min(len(reads), 3) - 1] * 2 ** 30)

    monkeypatch.setattr(pq.psutil, "virtual_memory", virtual_memory)
    starts, sleeps = [], []
    real_start = pq.Queue.start

    def start(self, *a, **k):
        """Record how many RAM readings came before each start."""
        starts.append(len(reads))
        return real_start(self, *a, **k)

    monkeypatch.setattr(pq.Queue, "start", start)
    q = make_queue(world, [("j1", "A", argv("_xx_a"))], sleep=lambda s: (sleeps.append(s), time.sleep(0.01)))
    assert q.run() == 0
    assert starts == [3] and len(calls(world)) == 1 and len(sleeps) >= 2
    out = capsys.readouterr().out
    assert out.count("waiting: free RAM") == 1 and "free RAM 4.0 GiB < 12 GiB" in out   # printed once


def test_the_real_ram_reading_uses_psutil():
    assert 0 < pq.free_ram_gb() <= psutil.virtual_memory().total / 2 ** 30


def test_the_start_gap_spaces_two_starts(world, monkeypatch):
    now, starts = [0.0], []

    def sleep(seconds):
        """Each wait moves the queue's clock 10 s on."""
        now[0] += 10
        time.sleep(0.01)

    real_start = pq.Queue.start

    def start(self, *a, **k):
        """Record the queue's clock at each start."""
        starts.append(self.clock())
        return real_start(self, *a, **k)

    monkeypatch.setattr(pq.Queue, "start", start)
    q = make_queue(world, [("j1", "A", argv("_xx_a")), ("j2", "A", argv("_xx_c"))], start_gap=100,
                   clock=lambda: now[0], sleep=sleep)
    assert q.run() == 0
    assert starts[0] == 0 and starts[1] >= 100 and len(calls(world)) == 2


def test_another_gpu_job_blocks_every_start(world, monkeypatch, capsys):
    seen = []

    def foreign(own_roots=(), patterns=()):
        """A P10 runner that is alive for the first two checks."""
        seen.append(list(own_roots))
        assert list(patterns) == ["run_p10"]                    # --wait-for reaches the scan
        return [(4242, "python third_party/run_relage.py --lso-fold 0 --arm rewired")] if len(seen) <= 2 else []

    monkeypatch.setattr(pq, "foreign_gpu_jobs", foreign)
    starts = []
    real_start = pq.Queue.start

    def start(self, *a, **k):
        """Record how many GPU-job checks came before each start."""
        starts.append(len(seen))
        return real_start(self, *a, **k)

    monkeypatch.setattr(pq.Queue, "start", start)
    q = make_queue(world, [("j1", "A", argv("_xx_a"))], wait_for=["run_p10"])
    assert q.run() == 0
    assert starts == [3]
    assert "waiting: another GPU job is alive: pid 4242" in capsys.readouterr().out


def own_process_table(real=pq.process_table):
    """A process table limited to this test process and its descendants (never real GPU jobs)."""
    def table(all_cmdlines=False):
        mine = {os.getpid()} | {p.pid for p in psutil.Process().children(recursive=True)}
        return [row for row in real(all_cmdlines) if row[0] in mine]
    return table


def dummy(*tokens, seconds=60.0):
    """A python process that sleeps, with ``tokens`` on its command line."""
    return subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({seconds})", *tokens])


def test_two_lanes_run_together_and_never_wait_for_their_own_jobs(world, monkeypatch):
    monkeypatch.setattr(pq, "foreign_gpu_jobs", REAL_FOREIGN)
    monkeypatch.setattr(pq, "process_table", own_process_table())
    jobs = [("jA", "A", argv("_xx_a")), ("jB", "B", argv("_xx_c"))]
    q = make_queue(world, jobs, {"_xx_a": [{"code": 0, "until": "_xx_c"}], "_xx_c": [0]})
    assert q.run() == 0
    a, = calls(world, "_xx_a")
    b, = calls(world, "_xx_c")
    assert b["start"] < a["end"] < a["start"] + 25     # B started while A (a train_gnn.py) was alive
    assert pq.get_opt(a["argv"], "--gpu-mem-fraction") == "0.4375"         # 7/16 with two lanes


def test_a_gpu_job_started_outside_the_queue_blocks_it(world, monkeypatch, capsys):
    monkeypatch.setattr(pq, "foreign_gpu_jobs", REAL_FOREIGN)
    monkeypatch.setattr(pq, "process_table", own_process_table())
    other, ended = dummy("third_party/run_cap200.py", "relage_lso"), []

    def sleep(seconds):
        """The queue's first wait ends the stand-in GPU job (with its child process)."""
        if not ended:
            pq.kill_tree(other.pid)
            other.wait()
            ended.append(time.time())
        time.sleep(0.01)

    try:
        assert make_queue(world, [("j1", "A", argv("_xx_a"))], sleep=sleep).run() == 0
        assert ended and calls(world)[0]["start"] > ended[0]
        assert "waiting: another GPU job is alive" in capsys.readouterr().out
    finally:
        pq.kill_tree(other.pid)


def tree(proc) -> set:
    """The pid of a started process and of its children (a venv's python.exe starts a child)."""
    return {proc.pid} | {c.pid for c in psutil.Process(proc.pid).children(recursive=True)}


def test_the_process_scan_finds_gpu_jobs_and_other_queues(monkeypatch):
    monkeypatch.setattr(pq, "gpu_compute_pids", lambda: set())         # this machine's GPU jobs never count
    gpu, queue = dummy("third_party/run_relage.py"), dummy("src/push_queue.py")
    try:
        deadline = time.time() + 20
        while time.time() < deadline:                    # until both stand-ins show their command lines
            gpu_found = tree(gpu) & {p for p, _ in REAL_FOREIGN()}
            queue_found = tree(queue) & {p for p, _ in REAL_OTHER_QUEUES()}
            if gpu_found and queue_found:
                break
            time.sleep(0.05)
        assert gpu_found, "the run_relage.py stand-in was not found"
        assert queue_found, "the push_queue.py stand-in was not found"
        assert not tree(gpu) & {p for p, _ in REAL_FOREIGN(own_roots=[gpu.pid])}   # a lane's own job
        assert not tree(queue) & {p for p, _ in REAL_FOREIGN()}                    # a queue is no GPU job
    finally:
        for p in (gpu, queue):
            pq.kill_tree(p.pid)
            p.wait()


def test_what_counts_as_a_gpu_job():
    assert pq.is_gpu_job("python.exe", ["python", "src\\train_gnn.py", "--val-only"])
    assert pq.is_gpu_job("python3.11", ["python3", "/x/third_party/run_graphage_seq_lso.py", "--lso-fold", "1"])
    assert pq.is_gpu_job("python.exe", ["python", "third_party/run_cap200.py", "relage_lso"])
    assert not pq.is_gpu_job("python.exe", ["python", "-m", "pytest", "tests/test_run_cap200.py"])
    assert not pq.is_gpu_job("notepad.exe", ["notepad", "src/train_gnn.py"])         # not python
    assert pq.is_gpu_job("bash.exe", ["bash", "run_p10_lane_a.sh"], patterns=["run_p10"])
    assert not pq.runs_script("python.exe", ["python", "src/push_queue.py"], pq.GPU_JOB_SCRIPTS)
    assert pq.is_gpu_job("python.exe", None)                 # unreadable: it could be a GPU job
    assert not pq.is_gpu_job("chrome.exe", None)
    # A P10 lane between two runs: only its queue script is alive.
    assert pq.is_gpu_job("bash.exe", ["/usr/bin/bash", "C:\\x\\run_queue_p10.sh", "A"])
    assert pq.is_gpu_job("sh", ["sh", "./run_queue_s2.sh"])
    assert not pq.is_gpu_job("bash.exe", ["/usr/bin/bash", "-c", "git status"])
    assert not pq.is_gpu_job("notepad.exe", ["notepad", "run_queue_p10.sh"])     # not a shell


class FakeProcess:
    """A stand-in for a psutil.Process from process_iter: ``info`` and ``cmdline()``."""

    def __init__(self, pid, ppid, name, cmdline, born):
        self.info = {"pid": pid, "ppid": ppid, "name": name, "create_time": born}
        self._cmdline = cmdline

    def cmdline(self):
        """The command line, or the planned psutil error."""
        if isinstance(self._cmdline, Exception):
            raise self._cmdline
        return self._cmdline


def test_the_scan_sees_queue_scripts_and_not_a_reused_parent_pid(monkeypatch):
    me = os.getpid()
    procs = [
        FakeProcess(me, 1, "python.exe", ["python", "src/push_queue.py"], 100.0),
        FakeProcess(500, me, "python.exe", ["python", "src/train_gnn.py", "--val-only"], 200.0),   # a lane's job
        FakeProcess(501, 500, "python.exe", ["python", "src/train_gnn.py", "--val-only"], 201.0),  # its interpreter
        # Older than pid 500: its own parent ended and pid 500 was reused for the lane's job.
        FakeProcess(600, 500, "python.exe", ["python", "third_party/run_relage.py", "--lso-fold", "0"], 50.0),
        FakeProcess(700, 1, "bash.exe", ["bash", "run_queue_p10.sh"], 10.0),            # a P10 lane between runs
        FakeProcess(701, 700, "bash.exe", ["bash", "-c", "sleep 30"], 11.0),
        FakeProcess(702, 1, "python.exe", psutil.AccessDenied(702), 10.0),
        FakeProcess(703, 1, "chrome.exe", psutil.AccessDenied(703), 10.0),
        FakeProcess(704, 1, "python.exe", psutil.NoSuchProcess(704), 10.0),             # ended during the scan
        # Another project's GPU script (its name is in no list), and a browser with a CUDA context.
        FakeProcess(800, 1, "python.exe", ["python", "C:/Sleep-Detector-Lab/train.py"], 10.0),
        FakeProcess(801, 1, "chrome.exe", ["chrome"], 10.0),
    ]
    monkeypatch.setattr(pq.psutil, "process_iter", lambda attrs=None: iter(procs))
    monkeypatch.setattr(pq, "gpu_compute_pids", lambda: set())
    assert {p for p, _ in pq.foreign_gpu_jobs(own_roots=[500])} == {600, 700, 702}
    assert {p for p, _ in pq.foreign_gpu_jobs()} == {500, 501, 600, 700, 702}
    # nvidia-smi lists the processes with a CUDA context: a foreign python one blocks too.
    monkeypatch.setattr(pq, "gpu_compute_pids", lambda: {501, 800, 801, 999})
    jobs = dict(pq.foreign_gpu_jobs(own_roots=[500]))
    assert set(jobs) == {600, 700, 702, 800} and jobs[800].endswith("(holds the GPU: nvidia-smi)")
    assert pq.other_queues() == []                                       # the queue itself


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_worktree_must_be_detached_clean_and_at_the_commit(tmp_path, world, monkeypatch):
    def git(cwd, *args):
        """git with a throwaway identity (a scratch repo, not this one)."""
        r = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                            *args], cwd=cwd, check=True, capture_output=True, text=True)
        return r.stdout.strip()

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "train_gnn.py").write_text(FAKE_RUNNER)
    (repo / "results").mkdir()
    (repo / "results" / "keep.txt").write_text("k\n")
    git(repo, "init", "-q")
    git(repo, "add", "src", "results")
    git(repo, "commit", "-q", "-m", "one")
    first = git(repo, "rev-parse", "HEAD")
    (repo / "src" / "other.py").write_text("x = 1\n")
    git(repo, "add", "src/other.py")
    git(repo, "commit", "-q", "-m", "two")
    second = git(repo, "rev-parse", "HEAD")
    wt = tmp_path / "wt_push"
    git(repo, "worktree", "add", "-q", "--detach", str(wt), first)

    check = REAL_CHECK_WORKTREE
    assert check(wt, first) == first and check(wt, first[:10]) == first
    with pytest.raises(SystemExit, match="not at --commit"):
        check(wt, second)
    with pytest.raises(SystemExit, match="not a commit"):
        check(wt, "0" * 40)
    with pytest.raises(SystemExit, match="branch"):
        check(repo, second)                                          # the main clone has a branch
    (wt / "results" / "dev_lk_push").mkdir(parents=True)
    (wt / "results" / "dev_lk_push" / "new.csv").write_text("x\n")
    assert check(wt, first) == first                                 # run outputs do not count
    (wt / "src" / "push_new.py").write_text("y = 1\n")
    with pytest.raises(SystemExit, match="not clean"):
        check(wt, first)
    (wt / "src" / "push_new.py").unlink()
    (wt / "src" / "train_gnn.py").write_text("changed\n")
    with pytest.raises(SystemExit, match="not clean"):
        check(wt, first)
    git(wt, "checkout", "--", "src/train_gnn.py")
    assert REAL_FREEZE_TRACKED(wt) is False

    # A queue with a commit mismatch stops before any job runs.
    monkeypatch.setattr(pq, "check_worktree", REAL_CHECK_WORKTREE)
    (world.tmp / "plan.json").write_text("{}")
    jobs = write_jobs(world.tmp / "q1.csv", [("j1", "A", argv("_xx_a"))])
    with pytest.raises(SystemExit, match="not at --commit"):
        pq.Queue(jobs, wt, second, world.logs, poll=0.02, start_gap=0).run()
    assert calls(world) == []
    assert pq.Queue(jobs, wt, first, world.logs, poll=0.02, start_gap=0, python=sys.executable).run() == 0
    assert len(calls(world)) == 1

    # The freeze file counts only once it is committed; then the S5 commit rule holds with git:
    # the commit that adds it changes only push outputs, a later code change does not pass.
    monkeypatch.setattr(pq, "freeze_tracked", REAL_FREEZE_TRACKED)
    freeze_toy.write_freeze(wt / "results" / "dev_lk_push", first)
    assert REAL_FREEZE_TRACKED(wt) is False and pq.outer_freeze_ok(wt, first) is False
    git(wt, "add", "results/dev_lk_push")
    git(wt, "commit", "-q", "-m", "freeze")
    assert REAL_FREEZE_TRACKED(wt) is True
    head = git(wt, "rev-parse", "HEAD")
    assert pq.outer_freeze_ok(wt, head) is True
    (wt / "src" / "train_gnn.py").write_text(FAKE_RUNNER + "# changed after F2\n")
    git(wt, "commit", "-q", "-am", "code after F2")
    with pytest.raises(SystemExit, match="files changed since the frozen commit .*src/train_gnn.py"):
        pq.outer_freeze_ok(wt, git(wt, "rev-parse", "HEAD"))


def test_a_worktree_that_changes_during_the_queue_stops_it(world, monkeypatch):
    seen = []

    def check(worktree, commit):
        """The worktree is fine for the first two checks (the start and job j1), then moves."""
        seen.append(commit)
        if len(seen) > 2:
            raise SystemExit("worktree moved")
        return COMMIT

    monkeypatch.setattr(pq, "check_worktree", check)
    q = make_queue(world, [("j1", "A", argv("_xx_a")), ("j2", "A", argv("_xx_c"))])
    assert q.run() == 1
    assert [r["tag"] for r in calls(world)] == ["_xx_a"]


def test_ctrl_c_ends_the_running_job_and_records_it(world):
    def sleep(seconds):
        """Ctrl+C while the job runs."""
        raise KeyboardInterrupt

    q = make_queue(world, [("j1", "A", argv("_xx_a"))], {"_xx_a": [{"code": 0, "sleep": 30}]}, sleep=sleep)
    t0 = time.time()
    with pytest.raises(KeyboardInterrupt):
        q.run()
    assert time.time() - t0 < 20 and calls(world) == []                  # the job was ended early
    row, = exits(world)
    assert row["exit_code"] not in ("", "0") and row["end"]
    assert row["decision"].endswith("not started: queue stopped by Ctrl+C")


# ---------------------------------------------------------------------------------------------
# Refusals


@pytest.mark.parametrize("bad, match", [
    (argv("_xx_a", sealed=()), "must be sealed"),
    (argv("_xx_a", "--final"), "score or replace"),
    (argv("_xx_a", "--overwrite"), "score or replace"),
    (argv("_xx_a", "--resume"), "adds them"),
    (argv("_xx_a", "--gpu-mem-fraction", "0.5"), "adds them"),
    (argv("_xx_a", "--gpu-mem-fraction=0.5"), "adds them"),
    (argv("_xx_a", sealed=("--outer",)), "abbreviation"),
    (argv("_xx_a", sealed=("--val",)), "abbreviation"),
    (argv("_xx_a", sealed=("--outer-after-f2",)), "--allow-outer"),
    (argv("_xx_a", sealed=("--outer-after-f2", "--val-only")), "excludes"),
    (argv("_xx_a", script="src/matched_enet.py", sealed=("--outer-after-f2",)), "--allow-outer"),
    (argv("_xx_a", script="src/baseline_elasticnet.py"), "runs only"),
    (["src/train_gnn.py", "--val-only", "--models", "gcn"], "--out-tag"),
    (argv("lk_x"), "must look like"),
    (argv("_xx_a", "--eval-batch", "0"), "positive"),
    ("src/train_gnn.py --val-only", "JSON list"),
])
def test_refused_argv(bad, match):
    with pytest.raises(SystemExit, match=match):
        pq.check_argv(bad)


def test_outer_runs_need_allow_outer_and_the_committed_freeze_file(world, monkeypatch):
    outer = argv("_xx_o", sealed=("--outer-after-f2",))
    with pytest.raises(SystemExit, match="freeze_F2"):
        pq.check_argv(outer, allow_outer=True, freeze_ok=False)
    assert pq.check_argv(outer, allow_outer=True, freeze_ok=True) == "train_gnn"
    assert pq.check_argv(["src/matched_enet.py", "--out-tag", "_xx_m"]) == "matched_enet"   # always sealed
    with pytest.raises(SystemExit, match="job j1: .*--allow-outer"):
        make_queue(world, [("j1", "A", outer)]).run()
    with pytest.raises(SystemExit, match="freeze_F2"):
        make_queue(world, [("j1", "A", outer)], allow_outer=True).run()
    monkeypatch.setattr(pq, "freeze_tracked", lambda worktree: True)
    freeze_toy.write_freeze(world.root, COMMIT)                            # F2 at the worktree's commit
    assert make_queue(world, [("j1", "A", outer)], allow_outer=True).run() == 0
    assert calls(world)[0]["argv"][0] == "--outer-after-f2"                 # the args after the script


@pytest.mark.parametrize("case, match", [
    ("not_json", "not valid JSON"), ("old_format", "is not a valid F2 freeze file"),
    ("changed_file", "winners.csv differs from the file frozen at F2"),
    ("later_code", "files changed since the frozen commit"), ("later_outputs", None)])
def test_outer_jobs_check_the_freeze_file_and_the_s5_commit_rule(world, monkeypatch, case, match):
    """The committed freeze file must be in push_io's format with its files unchanged, and the
    worktree's commit must pass push_io's S5 commit rule: the frozen commit, or a later commit
    that changes only push outputs, logs and documents (the commit that adds freeze_F2.json)."""
    monkeypatch.setattr(pq, "freeze_tracked", lambda worktree: True)
    frozen = "f" * 40
    freeze_toy.write_freeze(world.root, frozen)
    changed = ["results/dev_lk_push/freeze_F2.json"] + (["src/train_gnn.py"] if case == "later_code" else [])
    monkeypatch.setattr(push_io, "commit_facts", lambda f, commit="HEAD", repo=None: {
        "frozen": frozen, "commit": COMMIT, "ancestor": True, "changed": changed})
    if case == "not_json":
        (world.root / "freeze_F2.json").write_text("{")
    elif case == "old_format":
        (world.root / "freeze_F2.json").write_text(json.dumps({"commit": frozen, "winners_sha256": "0" * 64}))
    elif case == "changed_file":
        with open(world.root / "selection" / "winners.csv", "a") as fh:
            fh.write("0,0,gnn,a000000001,gcn,1000,False,ok\n")
    q = make_queue(world, [("j1", "A", argv("_xx_o", sealed=("--outer-after-f2",)))], allow_outer=True)
    if match is None:
        assert q.run() == 0 and len(calls(world)) == 1
    else:
        with pytest.raises(SystemExit, match=match):
            q.run()
        assert calls(world) == []


def test_jobs_file_refusals(world, monkeypatch):
    a = argv("_xx_a")
    with pytest.raises(SystemExit, match="listed twice"):
        make_queue(world, [("j1", "A", a), ("j1", "A", argv("_xx_c"))])
    with pytest.raises(SystemExit, match="same --out-tag"):
        make_queue(world, [("j1", "A", a), ("j2", "B", a)]).run()
    with pytest.raises(SystemExit, match="one or two"):
        make_queue(world, [("j1", "A", a), ("j2", "B", argv("_xx_c")), ("j3", "C", argv("_xx_d"))])
    with pytest.raises(SystemExit, match="job_id"):
        make_queue(world, [("j 1", "A", a)])
    with pytest.raises(SystemExit, match=r"\(0, 1\]"):
        make_queue(world, [("j1", "A", a)], gpu_mem_fraction=0)
    make_queue(world, [("j1", "A", a)])                                # writes q1.csv
    with pytest.raises(SystemExit, match="inside"):
        pq.Queue(world.tmp / "q1.csv", world.wt, COMMIT, world.wt / "logs").run()
    world.logs.mkdir()
    (world.logs / "STOP").write_text("")
    with pytest.raises(SystemExit, match="STOP"):
        make_queue(world, [("j1", "A", a)]).run()
    (world.logs / "STOP").unlink()
    monkeypatch.setattr(pq, "other_queues", lambda: [(77, "python src/push_queue.py --jobs x.csv")])
    with pytest.raises(SystemExit, match="another push queue"):
        make_queue(world, [("j1", "A", a)]).run()
    monkeypatch.setattr(pq, "other_queues", lambda: [])
    (world.root / "runs" / "xx_a").mkdir(parents=True)                # a folder this queue never wrote
    with pytest.raises(SystemExit, match="never ran the job"):
        make_queue(world, [("j1", "A", a)]).run()
    assert calls(world) == []


# ---------------------------------------------------------------------------------------------
# Restarts, the clone and the CLI


def test_a_stopped_queue_continues_with_resume_and_keeps_each_jobs_fraction(world):
    jobs = [("j1", "A", argv("_xx_a")), ("j2", "A", argv("_xx_c"))]
    plan = {"_xx_a": [{"code": 5, "stop": True}, 0], "_xx_c": [0]}
    assert make_queue(world, jobs, plan).run() == 0                      # the job creates STOP
    rows = exits(world)
    assert len(rows) == 1 and rows[0]["decision"].endswith("not started: STOP file")
    (world.logs / "STOP").unlink()
    assert make_queue(world, jobs, plan, gpu_mem_fraction=0.5).run() == 0
    rows = exits(world)
    assert [(r["job_id"], r["attempt"], r["exit_code"]) for r in rows] == [("j1", "1", "5"), ("j1", "2", "0"),
                                                                           ("j2", "1", "0")]
    a = calls(world, "_xx_a")
    assert count(a[1]["argv"], "--resume") == 1
    assert [pq.get_opt(r["argv"], "--gpu-mem-fraction") for r in a] == ["0.75", "0.75"]   # a resume keeps it
    assert pq.get_opt(calls(world, "_xx_c")[0]["argv"], "--gpu-mem-fraction") == "0.5"
    assert make_queue(world, jobs, plan).run() == 0                      # all done: nothing runs again
    assert len(calls(world)) == 3
    changed = [("j1", "A", argv("_xx_a", "--epochs", "80")), jobs[1]]
    with pytest.raises(SystemExit, match="changed after it started"):
        make_queue(world, changed, plan).run()


def test_a_resume_at_another_commit_is_refused(world):
    jobs = [("j1", "A", argv("_xx_a"))]
    plan = {"_xx_a": [{"code": 5, "stop": True}, 0]}
    assert make_queue(world, jobs, plan).run() == 0
    (world.logs / "STOP").unlink()
    rows = exits(world)
    rows[0]["commit"] = "d" * 40                                        # the attempt ran at another commit
    pq.write_exits_rows(world.root / "queue" / "q1" / "exits.csv", rows)
    with pytest.raises(SystemExit, match="a resume needs that commit"):
        make_queue(world, jobs, plan).run()
    assert len(calls(world)) == 1


def test_an_attempt_without_an_exit_code_is_resumed(world):
    jobs = [("j1", "A", argv("_xx_a"))]
    assert make_queue(world, jobs, {"_xx_a": [1, 0]}, gpu_mem_fraction=0.6).run() == 0
    rows = exits(world)[:1]
    rows[0].update(end="", exit_code="", decision="")                   # as if the queue died during it
    pq.write_exits_rows(world.root / "queue" / "q1" / "exits.csv", rows)
    assert make_queue(world, jobs, {"_xx_a": [1, 0]}).run() == 0
    rows = exits(world)
    assert [r["exit_code"] for r in rows] == ["", "0"] and "exit code unknown" in rows[1]["reason"]
    assert push_registry.job_outcome(push_registry.read_exits(world.root))[:3] == ("ok", 2, 0)


def test_outputs_are_copied_into_the_clone(world):
    clone = world.tmp / "clone"
    (clone / "results").mkdir(parents=True)
    q = make_queue(world, [("j1", "A", argv("_xx_a")), ("j2", "B", argv("_xx_c", sealed=("--smoke",)))],
                   {"_xx_a": [5, 0]}, clone=clone)
    assert q.run() == 0
    for rel in ("results/dev_lk_push/runs/xx_a/config.json", "results/dev_lk_push/smoke/xx_c/config.json",
                "results/dev_lk_push/queue/q1/exits.csv", "results/dev_lk_push/queue/q1/jobs.csv"):
        assert (clone / rel).read_bytes() == (world.wt / rel).read_bytes()
    assert json.loads((clone / "results/dev_lk_push/runs/xx_a/config.json").read_text()) == {"calls": 2}
    # A run folder that exists only in the clone is someone else's: refused.
    (clone / "results" / "dev_lk_push" / "runs" / "xx_new").mkdir()
    with pytest.raises(SystemExit, match="never ran the job"):
        make_queue(world, [("j9", "A", argv("_xx_new"))], name="q2", clone=clone).run()
    with pytest.raises(SystemExit, match="separate"):
        make_queue(world, [("j9", "A", argv("_xx_new2"))], name="q3", clone=world.wt).run()


def test_dry_run_and_cli_write_nothing(world, capsys):
    (world.tmp / "plan.json").write_text("{}")
    jobs = write_jobs(world.tmp / "q1.csv", [("j1", "A", argv("_xx_a"))])
    assert pq.main(["--jobs", str(jobs), "--worktree", str(world.wt), "--commit", COMMIT, "--logs", str(world.logs),
                    "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "j1 (lane A): first attempt: src/train_gnn.py --val-only" in out and "--gpu-mem-fraction 0.75" in out
    assert not world.logs.exists() and not world.root.exists() and calls(world) == []
    assert pq.main(["--jobs", str(jobs), "--worktree", str(world.wt), "--commit", COMMIT, "--logs", str(world.logs),
                    "--poll", "0.02", "--start-gap", "0", "--python", sys.executable]) == 0
    assert len(calls(world)) == 1


def test_option_helpers():
    a = ["src/train_gnn.py", "--eval-batch=256", "--out-tag", "_xx_a", "--resume"]
    assert pq.get_opt(a, "--eval-batch") == "256" and pq.get_opt(a, "--k") is None
    assert pq.set_opt(a, "--eval-batch", 128) == ["src/train_gnn.py", "--out-tag", "_xx_a", "--resume",
                                                  "--eval-batch", "128"]
    assert pq.with_resume(a).count("--resume") == 1
    assert pq.drop_opt(a, "--out-tag") == ["src/train_gnn.py", "--eval-batch=256", "--resume"]
    assert pq.rel_run_dir(argv("_xx_s", sealed=("--smoke",))) == "results/dev_lk_push/smoke/xx_s"


# The real functions, kept before the ``world`` fixture replaces them in a test.
REAL_FOREIGN = pq.foreign_gpu_jobs
REAL_OTHER_QUEUES = pq.other_queues
REAL_CHECK_WORKTREE = pq.check_worktree
REAL_FREEZE_TRACKED = pq.freeze_tracked
REAL_FREE_RAM = pq.free_ram_gb
