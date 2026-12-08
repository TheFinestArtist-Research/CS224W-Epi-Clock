"""Tests of the per-unit launcher and merger (src/final_push_units_ac.sh, final_push_merge_ac.py).

They run both scripts in a temporary tree with a stub Track 2 runner and a stub ``config``.
No data, no GPU and no model fit are needed. The stub fails in a chosen way for a chosen unit,
so the tests cover: a clean run, resume, a crash, a missing table, a corrupt config, non-finite
values, a duplicated unit, a missing unit and units from different commits.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"

# The launcher is a bash script that uses flock (Linux, CI). Skip where they are missing.
pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("flock") is None,
                                reason="needs bash and flock")

STUB_RUNNER = '''
"""Stub Track 2 runner: writes the same files as the real one for one unit, or fails on request."""
import json, os, sys
import pandas as pd

def summarize_track2(units):
    s = units.groupby("arm", sort=False)[["score_cohort_mae"]].mean().reset_index()
    return s, s.rename(columns={"score_cohort_mae": "mean_diff"})

if __name__ == "__main__":
    a = sys.argv
    tag, s, f = a[a.index("--out-tag") + 1], int(a[a.index("--seeds") + 1]), int(a[a.index("--folds") + 1])
    out = f"results/bio_module_deconf{tag}"
    os.makedirs(out)
    mode = json.loads(os.environ.get("STUB_MODES", "{}")).get(tag, "ok")
    arms = ["enet", "mlp_S"] + (["extra"] if mode == "extra_arm" else [])
    units = pd.DataFrame({"fold_seed": s, "outer_fold": f, "arm": arms,
                          "score_cohort_mae": [float("nan") if mode == "nan" else 3.0 + s + f] * len(arms)})
    units.to_csv(f"{out}/units.csv", index=False)
    if mode == "crash":
        sys.exit(3)
    if mode != "missing_table":
        pd.DataFrame({"SampleID": ["a", "b"] * len(arms), "fold_seed": s, "outer_fold": f,
                      "arm": [x for x in arms for _ in range(2)], "age": 40.0, "pred": 41.0}
                     ).to_csv(f"{out}/predictions.csv.gz", index=False)
    summ, paired = summarize_track2(units)
    summ.to_csv(f"{out}/summary.csv", index=False)
    paired.to_csv(f"{out}/paired.csv", index=False)
    cfg = {"seeds": [s], "folds": [f], "out_tag": tag, "n_reps": 3,
           "commit": os.environ.get("STUB_COMMIT", "a" * 40), "runtime_min": 0.1}
    with open(f"{out}/config.json", "w") as fh:
        fh.write("{ not json" if mode == "corrupt_config" else json.dumps(cfg))
'''


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    """A temporary repo-like tree: the two real scripts, a stub runner and a stub config."""
    (tmp_path / "src").mkdir()
    (tmp_path / "results").mkdir()
    for name in ("final_push_units_ac.sh", "final_push_merge_ac.py"):
        shutil.copy(SRC / name, tmp_path / "src" / name)
    (tmp_path / "src" / "bio_module_deconf_ac.py").write_text(STUB_RUNNER, encoding="utf-8")
    (tmp_path / "src" / "config.py").write_text(
        "from pathlib import Path\nRESULTS_DIR = Path(__file__).resolve().parents[1] / 'results'\n", encoding="utf-8")
    return tmp_path


def launch(tree: Path, seeds: str = "0 1", folds: str = "0 1", modes: dict | None = None,
           commit: str = "a" * 40) -> subprocess.CompletedProcess:
    """Run the launcher for the stub Track 2 with tag prefix ``_t``."""
    env = {**os.environ, "CS224W_DATA": "/nonexistent", "PYTHON": sys.executable,
           "FINAL_PUSH_LOG_DIR": str(tree / "logs"), "STUB_MODES": json.dumps(modes or {}), "STUB_COMMIT": commit}
    return subprocess.run(["bash", "src/final_push_units_ac.sh", "t2", "_t", seeds, folds],
                          cwd=tree, env=env, capture_output=True, text=True)


def merge(tree: Path, *extra: str) -> subprocess.CompletedProcess:
    """Run the merger for the stub Track 2 over seeds 0-1 and folds 0-1."""
    return subprocess.run([sys.executable, "src/final_push_merge_ac.py", "--track", "t2", "--prefix", "_t",
                           "--seeds", "0", "1", "--folds", "0", "1", *extra],
                          cwd=tree, capture_output=True, text=True)


def events(tree: Path) -> list[tuple[str, str]]:
    """(unit, event) pairs of the launcher's status file."""
    lines = (tree / "logs" / "bio_module_deconf_t.status.tsv").read_text().splitlines()
    return [tuple(line.split("\t")[1:3]) for line in lines]


def test_clean_run_resume_and_merge(tree: Path) -> None:
    """Four units finish, a second launch skips all of them, and the merge holds every unit once."""
    assert launch(tree).returncode == 0
    assert all((tree / "results" / f"bio_module_deconf_t_s{s}f{f}" / "DONE.json").exists() for s in (0, 1) for f in (0, 1))
    assert launch(tree).returncode == 0
    assert [e for _, e in events(tree)].count("skip_done") == 4
    m = merge(tree)
    assert m.returncode == 0, m.stdout + m.stderr
    out = tree / "results" / "bio_module_deconf_t_merged"
    units = pd.read_csv(out / "units.csv")
    assert len(units) == 8 and not units.duplicated(["fold_seed", "outer_fold", "arm"]).any()
    assert json.loads((out / "config.json").read_text())["complete"] is True


@pytest.mark.parametrize("mode", ["crash", "missing_table", "corrupt_config", "nan"])
def test_failed_unit_is_kept_retried_in_a_fresh_folder_and_blocks_the_merge(tree: Path, mode: str) -> None:
    """A unit that fails in any of four ways gets no DONE.json; the merge refuses until a retry succeeds."""
    assert launch(tree, modes={"_t_s0f1": mode}).returncode == 1
    bad = tree / "results" / "bio_module_deconf_t_s0f1"
    assert bad.exists() and not (bad / "DONE.json").exists()
    assert any(u == "s0f1" and e.startswith("FAILED") for u, e in events(tree))
    m = merge(tree)
    assert m.returncode != 0 and "missing units [(0, 1)]" in m.stderr
    assert not (tree / "results" / "bio_module_deconf_t_merged").exists()
    p = merge(tree, "--partial")
    assert p.returncode == 0 and (tree / "results" / "bio_module_deconf_t_merged_partial").exists()

    before = sorted(x.name for x in bad.iterdir())
    assert launch(tree).returncode == 0                      # retry: the stub now succeeds
    assert sorted(x.name for x in bad.iterdir()) == before   # the failed attempt is untouched
    assert (tree / "results" / "bio_module_deconf_t_s0f1_r1" / "DONE.json").exists()
    assert merge(tree).returncode == 0
    assert pd.read_csv(tree / "results" / "bio_module_deconf_t_merged" / "units.csv")["score_cohort_mae"].notna().all()


def test_merge_refuses_a_unit_finished_twice(tree: Path) -> None:
    """Two finished attempt folders of one unit stop the merge."""
    assert launch(tree).returncode == 0
    src = tree / "results" / "bio_module_deconf_t_s1f0"
    shutil.copytree(src, tree / "results" / "bio_module_deconf_t_s1f0_r1")
    m = merge(tree)
    assert m.returncode != 0 and "2 finished attempts" in m.stderr


def test_merge_refuses_mixed_commits_and_unequal_arms(tree: Path) -> None:
    """Units from two commits, or with different arm sets, stop the merge."""
    assert launch(tree, seeds="0").returncode == 0
    assert launch(tree, seeds="1", commit="b" * 40).returncode == 0
    m = merge(tree)
    assert m.returncode != 0 and "differ in commit or arguments" in m.stderr

    shutil.rmtree(tree / "results"); (tree / "results").mkdir(); shutil.rmtree(tree / "logs")
    assert launch(tree, modes={"_t_s1f1": "extra_arm"}).returncode == 0
    m = merge(tree)
    assert m.returncode != 0 and "same set of arm" in m.stderr


def test_merge_revalidates_units_changed_after_done(tree: Path) -> None:
    """A table deleted after DONE.json was written is caught at merge time."""
    assert launch(tree).returncode == 0
    (tree / "results" / "bio_module_deconf_t_s0f0" / "predictions.csv.gz").unlink()
    m = merge(tree)
    assert m.returncode != 0 and "INVALID" in m.stderr


def test_second_launcher_on_the_same_prefix_is_refused(tree: Path) -> None:
    """The launcher holds a lock per track and prefix, so two launches cannot run the same units."""
    (tree / "logs").mkdir()
    lock = tree / "logs" / "bio_module_deconf_t.lock"
    holder = subprocess.Popen(["flock", str(lock), "sleep", "30"])
    try:
        import time

        time.sleep(0.5)
        r = launch(tree)
        assert r.returncode == 3 and "already runs" in r.stderr
    finally:
        holder.kill()
