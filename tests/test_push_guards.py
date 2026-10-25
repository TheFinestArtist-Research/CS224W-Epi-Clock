"""Tests for the push guards (everyone pushes to main, Leonardo's decision of 2026-10-25):
.github/guards.sh and the hook .githooks/pre-push that runs it before each push.

Each test pushes from a small clone to a bare repo in a temporary folder, with the repo's hook
turned on, and checks whether the push went through. The clone's first commit holds a copy of
the repo's guards.sh, and the hook runs that copy (it runs the guards of the commit a push
starts from). They need git and bash (Git for Windows has both). The CI job runs the same
guards.sh on every push and pull request."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOKS = (ROOT / ".githooks").as_posix()
LOG = "results/third_party/run_a/train_log_0.csv"   # a stand-in path, not a real log

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
       "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com"}


def git(cwd: Path, *args: str, check: bool = True, stdin: str = "") -> subprocess.CompletedProcess:
    """Run git in cwd with a fixed identity; with check, stop on an error."""
    r = subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=cwd, env=ENV, input=stdin,
                       capture_output=True, text=True)
    if check and r.returncode != 0:
        raise AssertionError(r.stdout + r.stderr)
    return r


def write(work: Path, name: str, data) -> None:
    """Write a text or bytes file under the clone, making its folders."""
    p = work / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data if isinstance(data, bytes) else data.encode())


def commit(work: Path, msg: str, add: bool = True) -> None:
    """Stage everything in the scratch clone (fine here, not in the real repo) and commit."""
    if add:
        git(work, "add", "-A")
    git(work, "commit", "-q", "-m", msg)


def push(work: Path, *args: str, hooks: str = HOOKS) -> subprocess.CompletedProcess:
    """Push to origin with the given hooks folder; returns the result, never raises."""
    return git(work, "-c", f"core.hooksPath={hooks}", "push", "origin", *args, check=False)


def remote_main(work: Path) -> str:
    """The commit that main points to in the bare origin."""
    return git(work, "ls-remote", "origin", "refs/heads/main").stdout.split()[0]


@pytest.fixture
def work(tmp_path):
    """A clone whose main (guards.sh, a stand-in hashed module and a stand-in per-epoch log) is
    on origin."""
    origin, clone = tmp_path / "origin.git", tmp_path / "work"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    git(tmp_path, "init", "-q", "-b", "main", str(clone))
    git(clone, "remote", "add", "origin", origin.as_posix())
    write(clone, ".github/guards.sh", (ROOT / ".github" / "guards.sh").read_bytes())
    write(clone, "third_party/run_graphage.py", "x = 1\n")
    write(clone, LOG, "stand-in\n")
    commit(clone, "start")
    (tmp_path / "no_hooks").mkdir()
    r = push(clone, "main", hooks=(tmp_path / "no_hooks").as_posix())
    assert r.returncode == 0, r.stderr
    return clone


def refused(work: Path, message: str, *args: str) -> None:
    """Push main (or args); check that the hook refused it with message and origin is unchanged."""
    before = remote_main(work)
    r = push(work, *(args or ("main",)))
    assert r.returncode != 0
    assert message in r.stdout + r.stderr
    assert remote_main(work) == before


def test_a_clean_push_goes_through(work):
    write(work, "src/new.py", "y = 2\n")
    write(work, "results/third_party/run_b/train_log_0.csv", "stand-in\n")  # new logs are allowed
    commit(work, "add")
    r = push(work, "main")
    assert r.returncode == 0, r.stderr
    assert "guards: ok (1 commits checked)" in r.stdout + r.stderr
    assert remote_main(work) == git(work, "rev-parse", "HEAD").stdout.strip()


@pytest.mark.parametrize("change, message", [
    (lambda w: write(w, "third_party/run_graphage.py", "x = 2\n"), "is a hashed module"),
    (lambda w: write(w, LOG, "edited\n"), "change or delete"),
    (lambda w: (w / LOG).unlink(), "change or delete"),
    (lambda w: write(w, "data.bin", b"\0" * (10 * 1024 * 1024 + 1)), "over 10 MB"),
], ids=["hashed_module", "edited_log", "deleted_log", "big_file"])
def test_a_guarded_change_is_refused(work, change, message):
    change(work)
    commit(work, "bad")
    refused(work, message)


def test_a_log_turned_into_a_symlink_is_refused(work):
    blob = git(work, "hash-object", "-w", "--stdin", stdin="other.csv").stdout.strip()
    git(work, "update-index", "--cacheinfo", f"120000,{blob},{LOG}")
    commit(work, "log to symlink", add=False)                     # a type change, status T
    refused(work, "change or delete")


def test_a_change_undone_in_the_same_push_is_still_refused(work):
    write(work, "third_party/run_graphage.py", "x = 2\n")
    commit(work, "edit")
    write(work, "third_party/run_graphage.py", "x = 1\n")
    commit(work, "undo")                                          # no net change
    refused(work, "is a hashed module")


def test_a_big_file_deleted_again_before_the_merge_is_still_refused(work):
    git(work, "checkout", "-q", "-b", "zr/topic")
    write(work, "data.bin", b"\0" * (10 * 1024 * 1024 + 1))
    commit(work, "big")
    (work / "data.bin").unlink()
    commit(work, "remove it again")
    git(work, "checkout", "-q", "main")
    git(work, "merge", "-q", "--no-ff", "-m", "merge", "zr/topic")
    refused(work, "over 10 MB")


def test_a_skip_ci_message_is_refused(work):
    write(work, "a.txt", "a\n")
    commit(work, "docs only [skip ci]")
    refused(work, "[skip ci]")


def test_a_push_cannot_weaken_its_own_check(work):
    script = work / ".github" / "guards.sh"
    weak = script.read_bytes().replace(b"\nfail=0\n", b"\nfail=0; exit 0\n", 1)
    assert b"fail=0; exit 0" in weak
    script.write_bytes(weak)
    write(work, "third_party/run_graphage.py", "x = 2\n")
    commit(work, "weaken the guards and change a hashed module")
    refused(work, "is a hashed module")


def test_a_change_to_the_guards_passes_with_a_warning(work):
    script = work / ".github" / "guards.sh"
    script.write_bytes(script.read_bytes() + b"# a comment\n")
    commit(work, "comment")
    r = push(work, "main")
    assert r.returncode == 0, r.stderr
    assert "::warning::.github/guards.sh changes" in r.stdout + r.stderr


def test_a_new_branch_is_checked_against_main(work):
    git(work, "checkout", "-q", "-b", "zr/topic")
    write(work, "third_party/run_graphage.py", "x = 3\n")
    commit(work, "bad")
    r = push(work, "zr/topic")
    assert r.returncode != 0 and "is a hashed module" in r.stdout + r.stderr


def test_a_force_push_is_refused(work):
    write(work, "a.txt", "a\n")
    commit(work, "a")
    assert push(work, "main").returncode == 0
    git(work, "commit", "-q", "--amend", "-m", "a, reworded")
    refused(work, "force-push", "--force", "main")
