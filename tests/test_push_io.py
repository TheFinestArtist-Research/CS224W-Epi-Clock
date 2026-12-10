"""Tests for the sealed output format, guards and registry of the GNN push (src/push_io.py and
src/push_registry.py; S0 component C3).

* Paths and guards: run folders only under results/dev_lk_push/<runs|smoke|outer>/<tag>/; a folder
  with an earlier run needs --resume; kind outer only after F2 (the freeze file); no test-like
  column; no outer-test SampleID, and the test fold is given by SampleID, never by row position.
* config_id: the hash of every resolved knob and run-level flag that changes a fit (amendment 5).
  The four arms, the reps and the labels of a config share it; a run-level flag changes it, a
  resource setting (device, GPU memory cap, eval batch) does not.
* config.json is written at the start with ``finished`` false; a resume with other args, another
  commit or another shared list stops, but a resume may halve the eval batch (not in S5).
* The F2 freeze: push_io's writer and reader agree; the reader refuses a file in another format
  or with a changed frozen file; the S5 commit rule accepts the frozen commit and a later commit
  that changes only push outputs, logs and documents (a real git repo).
* The writer: write, read and resume round trip; an interrupted fit is not done, and the resumed
  run equals an uninterrupted one; failed fits get a status row (amendment 8).
* Readers: the cohort-mean MAE equals a hand computation; the ensemble averages predictions, not
  errors, needs all reps, and takes rep 0 alone for the matched ElasticNet (critique 23).
* ``push_registry collect``: the units of a crashed job get exit_5, the units never reached
  not_run, and smoke rows status smoke with no score (critique 23).

All synthetic, on the CPU, in a temporary results folder (``push_io.RESULTS_DIR`` is moved), with
``git_state`` replaced (the test seam). Run from the repo root::

    python -m pytest tests/test_push_io.py -q
"""

import gzip
import json
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import push_io  # noqa: E402
import push_registry  # noqa: E402

FAKE_GIT = {"commit": "a" * 40, "clean": True, "diff_sha256": "0" * 64}
TAG = "_xx_t"
BASE = {"k": 40, "threshold": 0.45, "max_degree": 10, "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.2,
        "hidden": 8, "layers": 2, "epochs": 2, "patience": 20, "batch": 128, "eval_batch": 512, "max_missing": 0.1,
        "cell": "0", "icc": "none", "icc_gammas": [0.0, 0.5, 1.0, 2.0], "protocols": ["lso"]}


@pytest.fixture
def push(tmp_path, monkeypatch):
    """A temporary results folder and a fake git state that a test can change."""
    monkeypatch.setattr(push_io, "RESULTS_DIR", tmp_path / "results")
    state = dict(FAKE_GIT)
    monkeypatch.setattr(push_io, "git_state", lambda repo=None: dict(state))
    return SimpleNamespace(root=tmp_path / "results" / "dev_lk_push", state=state)


def settings(arch="mlp", residual=False, shared="abc", **kw):
    """Resolved settings of a toy config (``BASE`` with ``kw`` applied)."""
    return push_io.resolved_settings({**BASE, **kw}, arch=arch, residual=residual, shared_sha256=shared)


def toy_rows(s, f, r) -> pd.DataFrame:
    """Four va rows of unit (s, f, r): two cohorts, each only in this rotation."""
    return pd.DataFrame({"SampleID": [f"S{s}F{f}R{r}_{i}" for i in range(4)],
                         "cohort": [f"c{r}a", f"c{r}a", f"c{r}b", f"c{r}b"],
                         "DatasetID": [f"GSE{r}a", f"GSE{r}a", f"GSE{r}b", f"GSE{r}b"],
                         "Platform": "450K", "age": [30.0, 40.0, 50.5, 61.25]})


def toy_te(s, f) -> list[str]:
    """SampleIDs of the toy outer test fold (s, f)."""
    return [f"TE{s}{f}_{i}" for i in range(3)]


def toy_configs():
    """An MLP and the real and rewired arms of one GCN config."""
    return [{"model": "mlp@lr=0.003", "arm": "none", "resolved": settings("mlp", lr=0.003)},
            {"model": "gcn", "arm": "comethyl", "resolved": settings("gcn")},
            {"model": "gcn_rewired", "arm": "rewired", "resolved": settings("gcn")}]


def run_args(**kw) -> dict:
    """Toy args of a sealed run."""
    return {"seeds": [0], "folds": [0, 1], "rotations": [0, 1], "reps": [0, 1], "stage": "S1", "family": "G1",
            "out_tag": TAG, "resume": False, **BASE, **kw}


def toy_pred(rows, cid, arm, rep) -> np.ndarray:
    """Deterministic toy predictions in years for one fit."""
    shift = (int(cid[:4], 16) % 7) - 3 + (arm == "rewired") * 0.5 + rep * 0.25
    return rows.age.to_numpy() + shift + np.arange(len(rows)) * 0.123456789


def run_toy(out, args, resume=False, stop_after=None):
    """Run the toy plan through the writer (as C4 does). ``stop_after``: fits written before a
    simulated crash inside the inner_fits.csv write of the next fit."""
    push_io.start_run(out, args, resume=resume, shared_sha256="abc")
    w = push_io.InnerWriter(out)
    configs = toy_configs()
    plan = [{**c, "fold_units": [(s, f) for s in args["seeds"] for f in args["folds"]],
             "rotations": args["rotations"], "reps": args["reps"]} for c in configs]
    ids = w.set_configs(plan)
    done = push_io.done_keys(out) if resume else set()
    n = 0
    for s in args["seeds"]:
        for f in args["folds"]:
            for r in args["rotations"]:
                rows = toy_rows(s, f, r)
                w.write_rows(s, f, r, rows, te_ids=toy_te(s, f))
                for rep in args["reps"]:
                    for cid, c in zip(ids, configs):
                        if (s, f, r, rep, cid, c["arm"]) in done:
                            continue
                        if stop_after is not None and n == stop_after:
                            raise KeyboardInterrupt("simulated crash")
                        w.write_fit(s, f, r, rep, cid, c["arm"], pred=toy_pred(rows, cid, c["arm"], rep),
                                    info={"time_s": 6.0, "prep_s": 3.0, "models_sharing_prep": 3,
                                          "best_epoch": 1, "epochs_run": 2, "model": c["model"],
                                          "eval_batch": args["eval_batch"]})
                        n += 1
    push_io.finish_run(out)
    return ids


# ---------------------------------------------------------------------------------------------
# Paths, tags, status


def test_run_dir_and_tag(push):
    assert push_io.run_dir("runs", "_lk_s1_enet") == push.root / "runs" / "lk_s1_enet"
    assert push_io.run_dir("smoke", "_lk_ladder") == push.root / "smoke" / "lk_ladder"
    assert push_io.freeze_path() == push.root / "freeze_F2.json"
    for bad in ("lk_s1", "_LK_s1", "_l_s1", "_lk_", "_lk_s1-enet", "_lk_s1/x", ""):
        with pytest.raises(SystemExit, match="_<initials>_<topic>"):
            push_io.run_dir("runs", bad)
    with pytest.raises(SystemExit, match="kind"):
        push_io.run_dir("pilot", "_lk_x")


def test_exit_status():
    assert [push_io.exit_status(c) for c in (0, 3, 4, 5, 6, 1, -9, 3221225477)] == [
        "ok", "exit_3", "exit_4", "exit_5", "exit_6", "exit_other", "exit_other", "exit_other"]
    assert set(push_io.STATUSES) == {"ok", "exit_3", "exit_4", "exit_5", "exit_6", "exit_other", "not_run",
                                     "smoke"}


def test_rows_frame_uses_the_cohort_label():
    samples = pd.DataFrame({"DatasetID": ["GSE1", "GSE2", "GSE3"], "Platform": ["450K", "EPIC", "450K"],
                            "Age": [20.0, 30.5, 40.0]}, index=pd.Index(["a", "b", "c"], name="SampleID"))
    R = push_io.rows_frame(samples, np.array(["GSE1", "GSE2+GSE3", "GSE2+GSE3"]), [2, 0])
    assert list(R.columns) == list(push_io.ROWS_COLUMNS)
    assert R.SampleID.tolist() == ["c", "a"] and R.cohort.tolist() == ["GSE2+GSE3", "GSE1"]
    assert R.DatasetID.tolist() == ["GSE3", "GSE1"] and R.age.tolist() == [40.0, 20.0]


# ---------------------------------------------------------------------------------------------
# config_id (amendment 5)


def test_config_id_is_canonical():
    a = settings(epochs=150)
    b = dict(reversed(list(settings(epochs=150.0).items())))           # other key order, 150.0
    c = settings(epochs=np.int64(150), lr=np.float64(1e-3))
    ids = {push_io.config_id(x) for x in (a, b, c)}
    assert len(ids) == 1
    cid = ids.pop()
    assert len(cid) == 10 and int(cid, 16) >= 0
    assert push_io.config_id(json.loads(push_io.canonical_json(a))) == cid     # configs.csv round trip
    with pytest.raises(ValueError, match="not finite"):
        push_io.config_id(settings(lr=float("nan")))
    with pytest.raises(TypeError):
        push_io.config_id(settings(lr=object()))


def test_config_id_changes_with_a_run_level_flag_but_not_with_labels():
    """Two runs that differ only in a run-level flag get different config_ids (amendment 5)."""
    ns = Namespace(**BASE, models=["mlp", "gcn"], seeds=[0], folds=[0, 1], rotations=[0, 1, 2], reps=[0],
                   stage="S2", family="G1", out_tag="_lk_a", resume=False, device="cuda", gpu_mem_fraction=0.75,
                   val_only=True, smoke=False, outer_after_f2=False, fold_models=None, shared_ids="x.csv")
    base = push_io.config_id(push_io.resolved_settings(ns, arch="gcn", residual=False, shared_sha256="abc"))

    def cid(**kw):
        changed = Namespace(**{**vars(ns), **kw})
        return push_io.config_id(push_io.resolved_settings(changed, arch="gcn", residual=False, shared_sha256="abc"))

    for flag, value in [("epochs", 80), ("max_missing", 0.05), ("patience", 150),
                        ("batch", 64), ("hidden", 32), ("k", 2000), ("threshold", 0.8), ("cell", "1"),
                        ("new_knob_from_c5", 1.0)]:
        assert cid(**{flag: value}) != base, flag                          # changes a fit
    for flag, value in [("stage", "S4"), ("family", "G3"), ("out_tag", "_lk_b"), ("reps", [1, 2]),
                        ("rotations", [0]), ("seeds", [1]), ("folds", [3]), ("models", ["gcn_er"]),
                        ("resume", True), ("device", "cpu"), ("gpu_mem_fraction", 0.4), ("eval_batch", 128),
                        ("val_only", False),
                        ("outer_after_f2", True), ("shared_ids", "y.csv"), ("protocols", ["random", "lso"]),
                        ("fold_seeds", [1]), ("grid", "results/dev_lk_push/grids/enet.csv")]:
        assert cid(**{flag: value}) == base, flag                          # a label, the plan or memory
    assert push_io.config_id(push_io.resolved_settings(ns, arch="gcn", residual=True, shared_sha256="abc")) != base
    assert push_io.config_id(push_io.resolved_settings(ns, arch="gin", residual=False, shared_sha256="abc")) != base
    assert push_io.config_id(push_io.resolved_settings(ns, arch="gcn", residual=False, shared_sha256="d")) != base


def test_config_id_refuses_arm_unit_and_label_keys():
    for key in ("arm", "model", "models", "rep", "fold", "rotation", "stage", "family"):
        with pytest.raises(ValueError, match="not a config"):
            push_io.config_id({**settings(), key: 0})
    with pytest.raises(ValueError, match="need"):
        push_io.config_id({"arch": "mlp", "residual": False})


# ---------------------------------------------------------------------------------------------
# Folder guard and config.json


def test_check_push_folder(push, tmp_path):
    out = push_io.run_dir("runs", TAG)
    assert push_io.check_push_folder(out, resume=False) == "runs"            # new folder
    for bad in (tmp_path / "elsewhere" / "xx_t", push.root / "xx_t", push.root / "pilot" / "xx_t",
                push.root / "runs" / "xx_t" / "deeper", push.root / "runs" / "Bad-Tag"):
        with pytest.raises(SystemExit):
            push_io.check_push_folder(bad, resume=False)
    (out / "inner").mkdir(parents=True)
    (out / "inner" / "s0_f0_r0.csv.gz").write_bytes(b"x")
    with pytest.raises(SystemExit, match="no config.json"):
        push_io.check_push_folder(out, resume=True)
    with pytest.raises(SystemExit, match="already holds outputs.*--resume"):
        push_io.check_push_folder(out, resume=False)
    (out / "config.json").write_text("{}")
    assert push_io.check_push_folder(out, resume=True) == "runs"
    s5 = push_io.run_dir("outer", "_xx_s5")                                   # S5 runs only after F2
    with pytest.raises(SystemExit, match="only after F2"):
        push_io.check_push_folder(s5, resume=False)
    push_io.freeze_path().write_text("{}")
    assert push_io.check_push_folder(s5, resume=False) == "outer"


@pytest.mark.parametrize("resume", [False, True])
def test_a_run_killed_inside_its_first_write_can_start_again(push, resume):
    """A run killed inside start_run's first atomic write leaves only a temp file: it holds no
    data, so the folder counts as empty (the queue's --resume retry can start the run)."""
    out = push_io.run_dir("runs", TAG)
    out.mkdir(parents=True)
    (out / ".config.json.4242.tmp").write_text('{"half')
    assert push_io.check_push_folder(out, resume=resume) == "runs"
    cfg = push_io.start_run(out, run_args(resume=resume), resume=resume, shared_sha256="abc")
    assert cfg["finished"] is False and cfg["resumes"] == [] and push_io.read_config(out) == cfg
    (out / "rows").mkdir()
    (out / "rows" / ".s0_f0_r0.csv.77.tmp").write_text("x")
    assert push_io.check_push_folder(out, resume=True) == "runs"
    with pytest.raises(SystemExit, match=r"already holds outputs of an earlier run \(config.json\)"):
        push_io.check_push_folder(out, resume=False)


def test_config_json_is_written_at_the_start_and_finished_at_the_end(push):
    out = push_io.run_dir("runs", TAG)
    cfg = push_io.start_run(out, Namespace(**run_args()), resume=False, shared_sha256="abc")
    disk = push_io.read_config(out)
    assert disk == cfg
    assert disk["finished"] is False and disk["finished_at"] is None and disk["started_at"].endswith("Z")
    assert (disk["kind"], disk["mode"], disk["run_tag"], disk["stage"], disk["family"]) == (
        "runs", "val_only", TAG, "S1", "G1")
    assert (disk["commit"], disk["clean"], disk["shared_sha256"]) == ("a" * 40, True, "abc")
    assert disk["args"]["eval_batch"] == 512
    with pytest.raises(SystemExit, match="already holds"):                     # a second start
        push_io.start_run(out, run_args(), resume=False, shared_sha256="abc")
    done = push_io.finish_run(out)
    assert done["finished"] is True and done["finished_at"].endswith("Z")


def test_resume_refuses_other_args_commit_or_shared_list(push):
    out = push_io.run_dir("runs", TAG)
    push_io.start_run(out, run_args(), resume=False, shared_sha256="abc")
    with pytest.raises(SystemExit, match=r"args differ.*\['epochs'\]"):
        push_io.start_run(out, run_args(epochs=3, resume=True), resume=True, shared_sha256="abc")
    with pytest.raises(SystemExit, match="shared-sample list"):
        push_io.start_run(out, run_args(resume=True), resume=True, shared_sha256="other")
    push.state["commit"] = "b" * 40
    with pytest.raises(SystemExit, match="code differs"):
        push_io.start_run(out, run_args(resume=True), resume=True, shared_sha256="abc")
    push.state.update(commit="a" * 40, diff_sha256="1" * 64)                 # same commit, other edits
    with pytest.raises(SystemExit, match="code differs"):
        push_io.start_run(out, run_args(resume=True), resume=True, shared_sha256="abc")
    push.state.update(diff_sha256="0" * 64, clean=False)
    cfg = push_io.start_run(out, run_args(resume=True), resume=True, shared_sha256="abc")
    assert len(cfg["resumes"]) == 1 and cfg["resumes"][0]["clean"] is False and cfg["finished"] is False
    assert cfg["clean"] is True                                                # the start's state stays


def test_a_resume_may_halve_the_eval_batch_but_not_in_s5(push):
    """The queue's exit-6 retry resumes in place with half the eval batch: a resource setting, so
    the configs stay; config.json records it. An S5 run keeps its eval batch."""
    out = push_io.run_dir("runs", TAG)
    with pytest.raises(KeyboardInterrupt):
        run_toy(out, run_args(), stop_after=5)
    ids = run_toy(out, run_args(eval_batch=256, resume=True), resume=True)
    fits = push_io.read_fits(out / "inner_fits.csv")
    assert fits.eval_batch.tolist() == [512] * 5 + [256] * (len(fits) - 5) and set(fits.status) == {"ok"}
    assert set(push_io.read_configs(out).config_id) == set(ids)
    cfg = push_io.read_config(out)
    assert cfg["args"]["eval_batch"] == 512 and cfg["resumes"][0]["eval_batch"] == 256
    push.root.mkdir(parents=True, exist_ok=True)
    push_io.freeze_path().write_text("{}")                                    # a synthetic F2
    s5 = push_io.run_dir("outer", "_xx_s5")
    push_io.start_run(s5, run_args(out_tag="_xx_s5"), resume=False, shared_sha256="abc")
    with pytest.raises(SystemExit, match=r"\['eval_batch'\] \(an S5 run keeps its eval batch"):
        push_io.start_run(s5, run_args(out_tag="_xx_s5", eval_batch=256, resume=True), resume=True,
                          shared_sha256="abc")


# ---------------------------------------------------------------------------------------------
# The F2 freeze and the S5 commit rule


def frozen_world(root: Path, commit: str = "c" * 40, fold_models=()) -> dict:
    """The files of F2 under ``root`` and freeze_F2.json (push_io's writer)."""
    sel = root / "selection"
    sel.mkdir(parents=True, exist_ok=True)
    (root / "registry.csv").write_text("kind,config_id,status\nruns,0123456789,ok\n")
    (sel / "winners.csv").write_text("fold_seed,fold,clock,config_id,model,k,gate_fallback,status\n"
                                     "0,0,enet,e000000001,menet@k=1000,1000,False,ok\n")
    (sel / "blend_w.csv").write_text("fold_seed,fold,blend,clock,w,status\n0,0,H_star,gnn,0.5,ok\n")
    (sel / "frozen_rstar.json").write_text(json.dumps({
        "status": "ok", "rstar": {"config_id": "a000000001", "model": "gcn@k=1000"}, "w": 0.45,
        "frozen_enet": {"config_id": "e000000001"}, "inputs": {"runs": ["_xx_s2_g1", "_xx_s1_enet"]}}))
    for name in fold_models:
        (sel / name).write_text("fold_seed,fold,model,config_id\n0,0,gcn@k=1000,a000000001\n")
    return push_io.write_freeze(commit, [sel / n for n in fold_models], root=root)


def test_the_freeze_writer_and_reader_agree(push):
    """One format: the writer's file passes the reader; it hashes the registry, C10's selection
    files and the S5 --fold-models files, and takes R*, w and the runs from frozen_rstar.json."""
    doc = frozen_world(push.root, fold_models=("s5_gnn.csv",))
    assert push_io.read_freeze() == doc == json.loads(push_io.freeze_path().read_text())
    assert set(doc) == set(push_io.FREEZE_KEYS) and doc["format"] == push_io.FREEZE_FORMAT
    assert sorted(doc["sha256"]) == sorted(push_io.FREEZE_FILES + ("selection/s5_gnn.csv",))
    assert doc["fold_models"] == ["selection/winners.csv", "selection/s5_gnn.csv"]
    assert doc["sha256"]["registry.csv"] == push_io.sha256_file(push_io.registry_path())
    assert doc["frozen_rstar"]["config_id"] == "a000000001" and doc["frozen_w"] == 0.45
    assert doc["runs"] == ["_xx_s1_enet", "_xx_s2_g1"] and doc["frozen_enet"] == {"config_id": "e000000001"}
    sel = push.root / "selection"
    assert push_io.check_frozen_fold_models(doc, sel / "s5_gnn.csv") == "selection/s5_gnn.csv"
    assert push_io.check_frozen_fold_models(doc, sel / "winners.csv") == "selection/winners.csv"
    other = push.root.parent / "elsewhere.csv"
    other.write_text((sel / "s5_gnn.csv").read_text() + "0,1,gcn@k=1000,a000000001\n")
    with pytest.raises(SystemExit, match="is not a file frozen at F2"):
        push_io.check_frozen_fold_models(doc, other)
    with pytest.raises(SystemExit, match="F2 happens once"):
        push_io.write_freeze("c" * 40, root=push.root)
    push_io.freeze_path().unlink()
    with pytest.raises(SystemExit, match="outside"):                          # every frozen file is a push file
        push_io.write_freeze("c" * 40, [other], root=push.root)
    with pytest.raises(SystemExit, match="40-hex"):
        push_io.write_freeze("c" * 12, root=push.root)
    assert not push_io.freeze_path().exists()


@pytest.mark.parametrize("case, match", [
    ("old_keys", "is not a valid F2 freeze file"), ("short_commit", "40-hex"), ("no_registry_sha", "registry.csv"),
    ("fold_models_unhashed", "'fold_models' must list"), ("bad_w", "frozen_w"), ("absolute_path", "not relative"),
    ("changed_file", "blend_w.csv differs from the file frozen at F2"), ("missing_file", "is missing"),
    ("no_freeze", "only after F2"), ("not_json", "not valid JSON")])
def test_the_freeze_reader_refuses_another_format_or_a_changed_file(push, case, match):
    doc = frozen_world(push.root)
    path = push_io.freeze_path()
    if case == "old_keys":                     # the guesses of the components before this format
        doc = {"commit": "c" * 40, "winners_sha256": doc["sha256"]["selection/winners.csv"],
               "registry_sha256": doc["sha256"]["registry.csv"]}
    elif case == "short_commit":
        doc["commit"] = "c" * 12
    elif case == "no_registry_sha":
        del doc["sha256"]["registry.csv"]
    elif case == "fold_models_unhashed":
        doc["fold_models"].append("selection/s5_mlp.csv")
    elif case == "bad_w":
        doc["frozen_w"] = 1.5
    elif case == "absolute_path":
        doc["sha256"]["/etc/x.csv"] = "0" * 64
    elif case == "changed_file":
        (push.root / "selection" / "blend_w.csv").write_text("fold_seed,fold,blend,clock,w,status\n")
    elif case == "missing_file":
        (push.root / "selection" / "winners.csv").unlink()
    if case == "no_freeze":
        path.unlink()
    elif case == "not_json":
        path.write_text("{")
    else:
        path.write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match=match):
        push_io.read_freeze()


def test_the_s5_commit_rule():
    """The frozen commit passes; a later commit passes only if it changes push outputs, logs and
    documents; a commit that is not on top of the frozen one, or an unknown commit, does not."""
    F, H = "f" * 40, "b" * 40
    rule = push_io.s5_code_problems
    assert rule(F, F, F, True, []) == []
    assert rule(F, F, H, True, ["results/dev_lk_push/freeze_F2.json", "log/x.md", "reports/a.md", "docs/b.md",
                                "LOG.md"]) == []
    assert "files changed since" in rule(F, F, H, True, ["results/dev_lk_push/freeze_F2.json", "src/push_io.py"])[0]
    assert "files changed since" in rule(F, F, H, True, ["results/splits/outer_folds.csv"])[0]
    assert "files changed since" in rule(F, F, H, True, ["requirements.txt"])[0]
    assert "is not the frozen commit" in rule(F, F, H, False, [])[0]
    assert "is not the frozen commit" in rule(F, F, H, True, None)[0]
    assert "is not in this clone" in rule(F, None, H, False, None)[0]
    assert push_io.check_s5_code(F, F) == F                       # the frozen commit itself needs no git


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_s5_commit_rule_on_a_real_git_history(tmp_path):
    """commit_facts and check_s5_code: F (code), then B (adds freeze_F2.json and a log) passes,
    then C (changes code) does not; a commit beside F does not."""
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)

    def git(*args) -> str:
        """Run git in the repo with a fixed identity."""
        r = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                            *args], cwd=repo, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return r.stdout.strip()

    git("init", "-q", "-b", "main")
    (repo / "src" / "a.py").write_text("a = 1\n")
    git("add", ".")
    git("commit", "-q", "-m", "frozen")
    F = git("rev-parse", "HEAD")
    (repo / "results" / "dev_lk_push").mkdir(parents=True)
    (repo / "results" / "dev_lk_push" / "freeze_F2.json").write_text("{}\n")
    (repo / "log").mkdir()
    (repo / "log" / "f2.md").write_text("F2\n")
    git("add", ".")
    git("commit", "-q", "-m", "F2")
    B = git("rev-parse", "HEAD")
    assert push_io.commit_facts(F[:10], B, repo) == {
        "frozen": F, "commit": B, "ancestor": True, "changed": ["log/f2.md", "results/dev_lk_push/freeze_F2.json"]}
    assert push_io.check_s5_code(F, B, repo) == F and push_io.check_s5_code(F, "HEAD", repo) == F
    (repo / "src" / "a.py").write_text("a = 2\n")
    git("commit", "-q", "-am", "code after F2")
    with pytest.raises(SystemExit, match=r"files changed since the frozen commit .*src/a.py"):
        push_io.check_s5_code(F, "HEAD", repo)
    git("checkout", "-q", "-b", "side", F + "~0")
    (repo / "src" / "b.py").write_text("b = 1\n")
    git("add", ".")
    git("commit", "-q", "-m", "beside")
    with pytest.raises(SystemExit, match="is not the frozen commit"):
        push_io.check_s5_code(B, "HEAD", repo)
    with pytest.raises(SystemExit, match="is not in this clone"):
        push_io.check_s5_code("0" * 40, "HEAD", repo)


# ---------------------------------------------------------------------------------------------
# Writer, resume and readers


def test_write_read_resume_round_trip(push):
    out = push_io.run_dir("runs", TAG)
    ids = run_toy(out, run_args())
    assert ids[1] == ids[2] and ids[0] != ids[1]                              # the two GCN arms share it
    assert push_io.unexpected_files(out) == []
    assert sorted(p.name for p in (out / "inner").iterdir()) == [
        "s0_f0_r0.csv.gz", "s0_f0_r1.csv.gz", "s0_f1_r0.csv.gz", "s0_f1_r1.csv.gz"]
    data = (out / "inner" / "s0_f0_r0.csv.gz").read_bytes()
    assert data[4:8] == b"\0\0\0\0"                      # gzip mtime 0: same text, same bytes
    raw = gzip.decompress(data).decode()
    assert raw.splitlines()[0] == "SampleID,config_id,arm,rep,pred" and "\r" not in raw
    assert all(len(line.rsplit(",", 1)[1].split(".")[1]) == 5 for line in raw.splitlines()[1:])   # "%.5f"

    fits = push_io.read_fits(out / "inner_fits.csv")
    assert list(fits.columns[:len(push_io.FIT_COLUMNS)]) == list(push_io.FIT_COLUMNS)
    assert len(fits) == 2 * 2 * 2 * 3 and set(fits.status) == {"ok"} and set(fits.attempts) == {1}
    assert set(fits.run_tag) == {TAG} and set(fits.commit) == {"a" * 40} and set(fits.stage) == {"S1"}
    assert fits.gpu_min.iloc[0] == pytest.approx((6.0 + 3.0 / 3) / 60)
    assert set(fits.eval_batch) == {512}                                       # the fit's eval batch
    assert json.loads(fits[fits.arm == "none"].settings.iloc[0]) == {"lr": 0.003}
    assert set(fits.n_val) == {4} and set(fits.n_val_cohorts) == {2}

    done = push_io.done_keys(out)
    assert len(done) == len(fits) and (0, 1, 1, 1, ids[0], "none") in done

    P = push_io.load_inner([out])
    assert len(P) == len(fits) * 4 and set(P.run_tag) == {TAG}
    for (s, f, r, rep, cid, arm), g in P.groupby(["fold_seed", "fold", "rotation", "rep", "config_id", "arm"]):
        rows = toy_rows(s, f, r)
        assert g.SampleID.tolist() == rows.SampleID.tolist()
        np.testing.assert_allclose(g.pred, toy_pred(rows, cid, arm, rep), atol=5e-6)
        assert g.age.tolist() == rows.age.tolist() and g.cohort.tolist() == rows.cohort.tolist()
    assert set(P[P.arm == "none"].model) == {"mlp@lr=0.003"} and set(P[P.arm == "rewired"].arch) == {"gcn"}

    # A resume of the finished run with the same args skips every fit and changes no output.
    def files():
        """Every output file of the run but config.json, as bytes."""
        return {p: p.read_bytes() for p in out.rglob("*") if p.is_file() and p.name != "config.json"}

    before = files()
    run_toy(out, run_args(resume=True), resume=True)
    assert files() == before


def test_interrupted_fit_is_not_done_and_the_resumed_run_equals_an_uninterrupted_one(push, monkeypatch):
    whole = push_io.run_dir("runs", "_xx_whole")
    run_toy(whole, run_args(out_tag="_xx_whole"))

    out = push_io.run_dir("runs", TAG)
    real = push_io._append_csv_row
    calls = []

    def crash_on_the_8th_row(path, row, columns):
        calls.append(row)
        if len(calls) == 8:
            raise KeyboardInterrupt("killed between the predictions and the fits row")
        real(path, row, columns)

    monkeypatch.setattr(push_io, "_append_csv_row", crash_on_the_8th_row)
    with pytest.raises(KeyboardInterrupt):
        run_toy(out, run_args())
    monkeypatch.setattr(push_io, "_append_csv_row", real)
    stopped = calls[-1]
    key = (stopped["fold_seed"], stopped["fold"], stopped["rotation"], stopped["rep"], stopped["config_id"],
           stopped["arm"])
    done = push_io.done_keys(out)
    assert len(done) == 7 and key not in done                                  # its predictions exist ...
    unit = push_io.unit_name(*key[:3])
    block = pd.read_csv(out / "inner" / f"{unit}.csv.gz", dtype={"config_id": str})
    assert ((block.config_id == key[4]) & (block.arm == key[5]) & (block.rep == key[3])).sum() == 4
    assert key not in {tuple(k) for k in push_io.load_inner([out])[list(push_io.KEY_COLUMNS)]
                       .drop_duplicates().itertuples(index=False)}            # ... but no reader sees them
    assert not push_io.read_config(out)["finished"]

    run_toy(out, run_args(resume=True), resume=True)
    for p in sorted(whole.rglob("*.csv*")):
        rel = p.relative_to(whole)
        if rel.name == "inner_fits.csv":
            drop = ["run_tag", "finished_at"]
            a, b = push_io.read_fits(p).drop(columns=drop), push_io.read_fits(out / rel).drop(columns=drop)
            pd.testing.assert_frame_equal(a, b)
        else:
            assert p.read_bytes() == (out / rel).read_bytes(), rel             # gzip mtime 0: same bytes
    assert push_io.read_config(out)["finished"] and len(push_io.read_config(out)["resumes"]) == 1


def test_failed_fits_get_a_status_row(push):
    out = push_io.run_dir("runs", TAG)
    push_io.start_run(out, run_args(), resume=False, shared_sha256="abc")
    w = push_io.InnerWriter(out)
    cid = w.set_configs([{**toy_configs()[1], "fold_units": [(0, 0)], "rotations": [0], "reps": [0]}])[0]
    rows = toy_rows(0, 0, 0)
    w.write_rows(0, 0, 0, rows, te_ids=toy_te(0, 0))
    with pytest.raises(ValueError, match="no predictions"):
        w.write_fit(0, 0, 0, 0, cid, "comethyl", pred=rows.age, status="exit_5")
    with pytest.raises(ValueError, match="status"):
        w.write_fit(0, 0, 0, 0, cid, "comethyl", status="crashed")
    row = w.write_fit(0, 0, 0, 0, cid, "comethyl", status="exit_5", info={"time_s": 2.0, "eval_batch": 128})
    assert row["status"] == "exit_5" and row["attempts"] == 1 and "val_mae_pooled" not in row
    key = (0, 0, 0, 0, cid, "comethyl")
    assert push_io.done_keys(out) == {key}                                    # not retried by default
    assert push_io.done_keys(out, retry_failed=True) == set()
    assert not (out / "inner" / "s0_f0_r0.csv.gz").exists()
    row = w.write_fit(0, 0, 0, 0, cid, "comethyl", pred=rows.age + 1.0)     # a retry that works
    assert row["attempts"] == 2 and row["val_mae_pooled"] == pytest.approx(1.0)
    assert push_io.done_keys(out, retry_failed=True) == {key}
    assert len(push_io.load_inner([out])) == 4
    with pytest.raises(ValueError, match="non-finite"):
        w.write_fit(0, 0, 0, 0, cid, "comethyl", pred=rows.age * np.nan)


def test_forbidden_columns_raise(push):
    for cols in (["test_mae"], ["n_test"], ["Test MAE"], ["mae_test"], ["test"], ["mae_te"], ["n_te"],
                 ["TE_MAE"], ["outer_mae"]):
        with pytest.raises(push_io.SealedError):
            push_io.check_columns(["val_mae", *cols])
    push_io.check_columns(["val_mae_pooled", "latest_epoch", "n_val", "rate", "outermost"])   # not a test word
    push_io.check_columns(push_io.FIT_COLUMNS + push_io.ROWS_COLUMNS + push_io.PRED_COLUMNS + push_io.CONFIG_COLUMNS
                          + push_io.SMOKE_COLUMNS + push_io.SMOKE_OPTIONAL + push_registry.REGISTRY_COLUMNS
                          + ("k_used", "best_alpha_index", "best_option", "rel_gate", "value_rel_norm"))
    out = push_io.run_dir("runs", TAG)
    push_io.start_run(out, run_args(), resume=False, shared_sha256="abc")
    w = push_io.InnerWriter(out)
    cid = w.set_configs([{**toy_configs()[0], "fold_units": [(0, 0)], "rotations": [0], "reps": [0]}])[0]
    rows = toy_rows(0, 0, 0)
    w.write_rows(0, 0, 0, rows, te_ids=toy_te(0, 0))
    for bad in ("test_mae", "n_test"):
        with pytest.raises(push_io.SealedError):
            w.write_fit(0, 0, 0, 0, cid, "none", pred=rows.age, info={bad: 1.0})
    assert not (out / "inner_fits.csv").exists() and not (out / "inner" / "s0_f0_r0.csv.gz").exists()
    with pytest.raises(push_io.SealedError, match="time and memory"):
        push_io.write_smoke(push_io.run_dir("smoke", TAG), [{"model": "gcn", "time_s": 1.0, "val_mae": 3.2}])


def test_outer_test_ids_raise(push):
    push_io.assert_no_outer_test_rows(["a", "b"], ["c"])
    with pytest.raises(push_io.SealedError, match="1 outer-test row"):
        push_io.assert_no_outer_test_rows(["a", "b"], ["b", "c"])
    with pytest.raises(push_io.SealedError):
        push_io.assert_no_outer_test_rows(np.array([3, 4]), np.array([4]))      # row positions too
    with pytest.raises(push_io.SealedError, match="id with position"):           # never IDs vs positions
        push_io.assert_no_outer_test_rows(["3", "4"], np.array([7, 8]))
    out = push_io.run_dir("runs", TAG)
    push_io.start_run(out, run_args(), resume=False, shared_sha256="abc")
    w = push_io.InnerWriter(out)
    rows = toy_rows(0, 0, 0)
    with pytest.raises(push_io.SealedError, match="outer-test"):
        w.write_rows(0, 0, 0, rows, te_ids=toy_te(0, 0) + [rows.SampleID[2]])
    for vacuous in (np.array([5, 6, 7]), []):                                    # positions, or nothing
        with pytest.raises(push_io.SealedError, match="te_ids must be the SampleIDs"):
            w.write_rows(0, 0, 0, rows, te_ids=vacuous)
    assert not (out / "rows").exists()
    w.write_rows(0, 0, 0, rows, te_ids=pd.Index(toy_te(0, 0), name="SampleID"))  # an Index of SampleIDs
    assert (out / "rows" / "s0_f0_r0.csv").exists()


def test_predictions_must_be_exactly_the_va_rows_of_a_planned_fit(push):
    out = push_io.run_dir("runs", TAG)
    push_io.start_run(out, run_args(), resume=False, shared_sha256="abc")
    w = push_io.InnerWriter(out)
    cid = w.set_configs([{**toy_configs()[0], "fold_units": [(0, 0)], "rotations": [0], "reps": [0]}])[0]
    rows = toy_rows(0, 0, 0)
    with pytest.raises(RuntimeError, match="write_rows"):
        w.write_fit(0, 0, 0, 0, cid, "none", pred=rows.age)
    w.write_rows(0, 0, 0, rows, te_ids=toy_te(0, 0))
    with pytest.raises(push_io.SealedError, match="3 predictions for 4"):
        w.write_fit(0, 0, 0, 0, cid, "none", pred=rows.age[:3])
    alien = pd.Series(rows.age.to_numpy(), index=["TE00_0", *rows.SampleID[1:]])
    with pytest.raises(push_io.SealedError, match="not exactly the unit's va rows"):
        w.write_fit(0, 0, 0, 0, cid, "none", pred=alien)
    with pytest.raises(ValueError, match="plan"):
        w.write_fit(0, 0, 1, 0, cid, "none", pred=rows.age)                    # rotation 1 not planned
    with pytest.raises(ValueError, match="configs.csv"):
        w.write_fit(0, 0, 0, 0, cid, "rewired", pred=rows.age)
    with pytest.raises(ValueError, match="writer has"):
        w.write_fit(0, 0, 0, 0, cid, "none", pred=rows.age, info={"model": "gcn"})
    with pytest.raises(push_io.SealedError, match="outer"):
        w.write_fit(0, 0, 0, 0, cid, "none", pred=rows.age, outer_pred=pd.Series([1.0], index=["TE00_0"]))
    # A Series by SampleID in another order is aligned to the rows file.
    shuffled = pd.Series(rows.age.to_numpy() + [1, 2, 3, 4], index=rows.SampleID).iloc[[2, 0, 3, 1]]
    row = w.write_fit(0, 0, 0, 0, cid, "none", pred=shuffled, info={"k": 39, "n_val": 4})
    assert row["val_mae_pooled"] == pytest.approx(2.5)
    assert (row["k"], row["k_used"]) == (40, 39)                              # fewer CpGs than k passed
    assert push_io.load_inner([out]).pred.tolist() == pytest.approx((rows.age + [1, 2, 3, 4]).tolist())
    with pytest.raises(push_io.SealedError, match="differ"):                   # rows of a unit are fixed
        w.write_rows(0, 0, 0, rows.assign(age=rows.age + 1), te_ids=toy_te(0, 0))


def test_cohort_mean_mae_equals_a_hand_computation(push):
    out = push_io.run_dir("runs", TAG)
    push_io.start_run(out, run_args(), resume=False, shared_sha256="abc")
    w = push_io.InnerWriter(out)
    cid = w.set_configs([{**toy_configs()[0], "fold_units": [(0, 0)], "rotations": [0, 1], "reps": [0]}])[0]
    errs = {0: [1.0, -3.0, 2.0, 2.0], 1: [0.5, 0.5, -6.0, 0.0]}
    for r, e in errs.items():
        rows = toy_rows(0, 0, r)
        w.write_rows(0, 0, r, rows, te_ids=toy_te(0, 0))
        row = w.write_fit(0, 0, r, 0, cid, "none", pred=rows.age + e)
        # This rotation: cohorts a and b.
        hand = (np.mean(np.abs(e[:2])) + np.mean(np.abs(e[2:]))) / 2
        assert row["val_mae_cohort"] == pytest.approx(hand) and row["val_mae_pooled"] == pytest.approx(
            np.mean(np.abs(e)))
    # The unit score: the 4 cohorts of rotations 0 and 1 together.
    S = push_io.inner_scores(push_io.load_inner([out]))
    assert len(S) == 1
    hand = np.mean([(1 + 3) / 2, (2 + 2) / 2, (0.5 + 0.5) / 2, (6 + 0) / 2])  # = 1.875
    assert S.val_mae_cohort.iloc[0] == pytest.approx(hand)
    assert S.val_mae_pooled.iloc[0] == pytest.approx(np.mean(np.abs(errs[0] + errs[1])))
    assert (S.n_val.iloc[0], S.n_cohorts.iloc[0], S.n_rotations.iloc[0]) == (8, 4, 2)
    assert push_io.cohort_mean_mae([1, 3, 10], ["x", "x", "y"]) == pytest.approx((2 + 10) / 2)
    bad = push_io.load_inner([out])
    bad.loc[bad.rotation == 1, "cohort"] = "c0a"                              # a cohort in 2 rotations
    with pytest.raises(ValueError, match="more than one rotation"):
        push_io.inner_scores(bad)


def long_table(preds: dict, arch="gcn") -> pd.DataFrame:
    """A load_inner-like table of one unit with two va rows; ``preds`` maps rep -> predictions."""
    rows = [{"fold_seed": 0, "fold": 0, "rotation": 0, "config_id": "c" * 10, "arm": "comethyl", "rep": rep,
             "SampleID": sid, "pred": p, "age": age, "cohort": coh, "arch": arch, "run_tag": f"_xx_r{rep}"}
            for rep, ps in preds.items() for sid, p, age, coh in zip(["a", "b"], ps, [40.0, 60.0], ["c1", "c2"])]
    return pd.DataFrame(rows)


def test_ensemble_averages_predictions_not_errors():
    P = long_table({0: [30.0, 70.0], 1: [50.0, 50.0], 2: [40.0, 60.0]})
    E = push_io.ensemble(P, reps=[0, 1, 2])
    assert E.pred.tolist() == [40.0, 60.0] and set(E.n_reps) == {3} and "rep" not in E.columns
    S = push_io.inner_scores(E)
    assert S.val_mae_cohort.iloc[0] == 0.0                         # mean of predictions: exact
    mean_err = push_io.inner_scores(P).groupby("config_id").val_mae_cohort.mean().iloc[0]
    assert mean_err == pytest.approx((10 + 10 + 10 + 10 + 0 + 0) / 6)   # the mean of errors: 6.67


def test_ensemble_needs_all_reps_but_takes_rep0_alone_for_menet():
    P = long_table({0: [30.0, 70.0], 2: [40.0, 60.0]})
    with pytest.raises(ValueError, match="lack some of reps"):
        push_io.ensemble(P, reps=[0, 1, 2])
    assert push_io.ensemble(P, reps=[0, 1, 2], drop_incomplete=True).empty
    part = long_table({0: [30.0, 70.0], 1: [50.0, 50.0], 2: [40.0, 60.0]}).drop(index=[3])   # rep 1 lacks b
    with pytest.raises(ValueError, match="lack some of reps"):
        push_io.ensemble(part, reps=[0, 1, 2])
    M = long_table({0: [41.0, 59.0]}, arch="menet")                           # deterministic: rep 0 only
    E = push_io.ensemble(M, reps=[0, 1, 2])
    assert E.pred.tolist() == [41.0, 59.0] and set(E.n_reps) == {1}
    with pytest.raises(ValueError, match="lack some of reps"):
        push_io.ensemble(long_table({1: [41.0, 59.0]}, arch="menet"), reps=[0, 1, 2])
    both = pd.concat([M, long_table({0: [30.0, 70.0], 1: [50.0, 50.0], 2: [40.0, 60.0]})
                      .assign(config_id="d" * 10)], ignore_index=True)
    E = push_io.ensemble(both, reps=[0, 1, 2])
    assert E.groupby("config_id").pred.apply(list).to_dict() == {"c" * 10: [41.0, 59.0], "d" * 10: [40.0, 60.0]}


def test_load_inner_refuses_other_folders_and_duplicate_fits(push, tmp_path):
    a = push_io.run_dir("runs", "_xx_a")
    run_toy(a, run_args(out_tag="_xx_a", reps=[0]))
    b = push_io.run_dir("runs", "_xx_b")
    run_toy(b, run_args(out_tag="_xx_b", reps=[1]))                           # S4-like: more reps
    P = push_io.load_inner([a, b])
    assert sorted(P.rep.unique()) == [0, 1] and set(P.run_tag) == {"_xx_a", "_xx_b"}
    assert len(push_io.ensemble(P, reps=[0, 1])) == len(P) // 2
    with pytest.raises(push_io.SealedError, match="same fit"):
        push_io.load_inner([a, a])
    with pytest.raises(SystemExit):
        push_io.load_inner([tmp_path / "results" / "gnn_pilot_xx"])
    with pytest.raises(SystemExit):
        push_io.load_inner([push_io.run_dir("smoke", "_xx_a")])
    (a / "inner" / ".s0_f0_r0.csv.gz.4321.tmp").write_bytes(b"half a file")    # left by a killed run
    pd.testing.assert_frame_equal(push_io.load_inner([a]), P[P.run_tag == "_xx_a"].reset_index(drop=True))
    assert push_io.unexpected_files(a) == ["inner/.s0_f0_r0.csv.gz.4321.tmp"]
    push_io.InnerWriter(a)                                                     # a resume removes it
    assert push_io.unexpected_files(a) == []
    (a / "inner" / "predictions.csv.gz").write_bytes(b"")
    with pytest.raises(push_io.SealedError, match="not an inner unit file"):
        push_io.load_inner([a])
    assert push_io.unexpected_files(a) == ["inner/predictions.csv.gz"]


def test_outer_run_writes_outer_predictions_of_the_test_rows_only(push):
    out = push_io.run_dir("outer", "_xx_s5")
    args = run_args(out_tag="_xx_s5", folds=[0], rotations=[0], reps=[0])
    with pytest.raises(SystemExit, match="only after F2"):                    # before F2: nothing written
        push_io.start_run(out, args, resume=False, shared_sha256="abc")
    assert not out.exists()
    push.root.mkdir(parents=True)
    push_io.freeze_path().write_text("{}")                                    # a synthetic F2
    push_io.start_run(out, args, resume=False, shared_sha256="abc")
    assert push_io.read_config(out)["mode"] == "outer_after_f2"
    w = push_io.InnerWriter(out)
    cid = w.set_configs([{**toy_configs()[1], "fold_units": [(0, 0)], "rotations": [0], "reps": [0]}])[0]
    with pytest.raises(ValueError, match="rotation 0"):
        w.write_rows(0, 0, 1, toy_rows(0, 0, 1), te_ids=toy_te(0, 0))
    rows = toy_rows(0, 0, 0)
    w.write_rows(0, 0, 0, rows, te_ids=toy_te(0, 0))
    with pytest.raises(ValueError, match="outer_pred"):
        w.write_fit(0, 0, 0, 0, cid, "comethyl", pred=rows.age)
    with pytest.raises(push_io.SealedError, match="outer-test rows"):
        w.write_fit(0, 0, 0, 0, cid, "comethyl", pred=rows.age, outer_pred=pd.Series([1.0], index=["TE00_0"]))
    assert not (out / "inner").exists() and not (out / "inner_fits.csv").exists()   # nothing half-written
    te = pd.Series([50.0, 51.0, 52.0], index=toy_te(0, 0))
    row = w.write_fit(0, 0, 0, 0, cid, "comethyl", pred=rows.age, outer_pred=te)
    check = [c for c in row if "mae" in c]
    assert check == ["val_mae_pooled", "val_mae_cohort"]                       # va scores only
    O = pd.read_csv(out / "outer_s0_f0.csv.gz", dtype={"config_id": str})
    assert list(O.columns) == list(push_io.PRED_COLUMNS) and O.SampleID.tolist() == toy_te(0, 0)
    assert push_io.done_keys(out) == {(0, 0, 0, 0, cid, "comethyl")}
    (out / "outer_s0_f0.csv.gz").unlink()
    assert push_io.done_keys(out) == set()                                    # no outer file: not done
    assert push_io.unexpected_files(out) == []
    push_io.freeze_path().unlink()
    with pytest.raises(SystemExit, match="only after F2"):                    # the writer checks too
        push_io.InnerWriter(out)


def test_smoke_csv_takes_time_and_memory_columns_only(push):
    out = push_io.run_dir("smoke", "_xx_ladder")
    push_io.start_run(out, {"stage": "smoke", "family": "G1", "smoke": True}, resume=False, shared_sha256=None)
    rows = [{"model": "gin", "arch": "gin", "k": 5000, "hidden": 128, "time_s": 10.0, "exit_code": 0,
             "config_id": "e" * 10, "arm": "comethyl"},
            {"model": "sage", "arch": "sage", "k": 5000, "hidden": 128, "exit_code": 5}]
    push_io.write_smoke(out, rows)
    S = pd.read_csv(out / "smoke.csv")
    assert list(S.columns) == list(push_io.SMOKE_COLUMNS + push_io.SMOKE_OPTIONAL)
    assert push_io.unexpected_files(out) == []
    with pytest.raises(SystemExit):
        push_io.write_smoke(push_io.run_dir("runs", "_xx_ladder"), rows)
    with pytest.raises(SystemExit):
        push_io.InnerWriter(out)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_git_state_reads_the_commit_and_the_clean_flag(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                        *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "a.txt").write_text("a\n")
    (tmp_path / "results" / "third_party" / "x").mkdir(parents=True)
    (tmp_path / "results" / "third_party" / "x" / "notes.txt").write_text("n\n")
    git("add", "a.txt", "results")
    git("commit", "-q", "-m", "start")
    s = push_io.git_state(tmp_path)
    assert len(s["commit"]) == 40 and s["clean"] is True
    (tmp_path / "new_output.csv").write_text("x\n")                          # untracked: still clean
    assert push_io.git_state(tmp_path) == s
    (tmp_path / "results" / "third_party" / "x" / "notes.txt").write_text("m\n")
    t = push_io.git_state(tmp_path)                                         # not in the diff hash
    assert t["clean"] is False and t["diff_sha256"] == s["diff_sha256"]
    git("checkout", "--", "results")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "push_new.py").write_text("X = 1\n")                 # untracked new code
    t = push_io.git_state(tmp_path)
    assert t["clean"] is False and t["diff_sha256"] != s["diff_sha256"]
    (tmp_path / "src" / "push_new.py").write_text("X = 2\n")
    assert push_io.git_state(tmp_path)["diff_sha256"] != t["diff_sha256"]
    (tmp_path / "src" / "push_new.py").unlink()
    assert push_io.git_state(tmp_path) == s
    (tmp_path / "a.txt").write_text("b\n")
    t = push_io.git_state(tmp_path)
    assert t["commit"] == s["commit"] and t["clean"] is False and t["diff_sha256"] != s["diff_sha256"]
    with pytest.raises(SystemExit, match="git"):
        push_io.git_state(tmp_path / "not_a_repo_dir_that_is_missing")


# ---------------------------------------------------------------------------------------------
# Registry


def write_exits(path: Path, rows: list[dict]) -> None:
    """A queue exits.csv (C12 format)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=list(push_registry.EXITS_COLUMNS)).to_csv(path, index=False, lineterminator="\n")


def test_collect_marks_a_crashed_unit_exit_5_and_later_units_not_run(push, monkeypatch):
    # A finished run, with one fit that failed inside it (exit_3 row).
    ok = push_io.run_dir("runs", "_xx_ok")
    run_toy(ok, run_args(out_tag="_xx_ok", reps=[0]))
    w = push_io.InnerWriter(ok)
    w.set_configs([{**c, "fold_units": [(0, 0), (0, 1)], "rotations": [0, 1], "reps": [0]} for c in toy_configs()])
    cid = push_io.config_id(toy_configs()[1]["resolved"])
    w.write_fit(0, 1, 1, 0, cid, "rewired", status="exit_3")                 # a later failed attempt

    # A job that stopped (exit 5) inside unit s0 f1 r0, twice, after 2 complete units.
    out = push_io.run_dir("runs", TAG)
    argv = ["src/train_gnn.py", "--val-only", "--models", "mlp@lr=0.003", "gcn", "gcn_rewired", "--out-tag", TAG]
    with pytest.raises(KeyboardInterrupt):
        run_toy(out, run_args(reps=[0]), stop_after=3 * 2 + 1)
    write_exits(push.root / "queue" / "exits.csv",
                [{"job_id": "j1", "attempt": 1, "start": "2026-11-07T01:00:00Z", "end": "2026-11-07T02:00:00Z",
                  "exit_code": 5, "argv": json.dumps(argv)},
                 {"job_id": "j1", "attempt": 2, "start": "2026-11-07T02:01:00Z", "end": "2026-11-07T02:30:00Z",
                  "exit_code": 5, "argv": json.dumps(argv + ["--resume"])},
                 {"job_id": "j2", "attempt": 1, "start": "2026-11-07T03:00:00Z", "end": "2026-11-07T03:01:00Z",
                  "exit_code": 1, "argv": json.dumps(["src/train_gnn.py", "--val-only", "--models", "gin",
                                                      "--out-tag", "_xx_never"])}])
    reg = push_registry.collect()
    mine = reg[reg.run_tag == TAG]
    assert len(mine) == 2 * 2 * 3                                             # every planned fit
    by_unit = mine.groupby(["fold_seed", "fold", "rotation"]).status.apply(lambda s: sorted(set(s))).to_dict()
    assert by_unit == {(0, 0, 0): ["ok"], (0, 0, 1): ["ok"], (0, 1, 0): ["exit_5", "ok"], (0, 1, 1): ["not_run"]}
    crashed = mine[mine.status == "exit_5"]
    assert len(crashed) == 2 and set(crashed.attempts) == {2} and set(crashed.exit_code) == {5}
    assert set(mine[mine.status == "not_run"].attempts) == {0} and mine.val_mae_cohort.notna().sum() == 7
    assert set(mine.job_id) == {"j1"}

    other = reg[reg.run_tag == "_xx_ok"]
    assert len(other) == 12 and other.status.value_counts().to_dict() == {"ok": 11, "exit_3": 1}
    failed = other[other.status == "exit_3"]
    assert failed.attempts.iloc[0] == 2 and np.isnan(failed.val_mae_cohort.iloc[0])
    never = reg[reg.run_tag == "_xx_never"]
    assert never[["model", "status", "attempts"]].values.tolist() == [["gin", "exit_other", 1]]


def test_unit_order_follows_the_run_args():
    """The registry finds the unit a crashed job stopped in by the run's own visiting order."""
    units = {(0, 0, 0), (1, 0, 0), (0, 2, 1), (0, 2, 0)}
    args = {"seeds": [1, 0], "folds": [0, 2], "rotations": [0, 1]}
    assert push_registry.unit_order({"args": args}, units) == [(1, 0, 0), (0, 0, 0), (0, 2, 0), (0, 2, 1)]
    enet = {"fold_seeds": [1, 0], "folds": [2, 0]}                            # matched_enet's flag name
    assert push_registry.unit_order({"args": enet}, units) == [(1, 0, 0), (0, 2, 0), (0, 2, 1), (0, 0, 0)]
    assert push_registry.unit_order({}, units) == sorted(units)               # numeric order otherwise


def test_collect_records_a_job_that_stopped_before_its_plan_and_a_running_attempt(push):
    early = push_io.run_dir("runs", "_xx_early")                              # config.json, no configs.csv
    push_io.start_run(early, run_args(out_tag="_xx_early"), resume=False, shared_sha256="abc")

    def argv(tag):
        """A queue argv of one MLP job."""
        return json.dumps(["src/train_gnn.py", "--val-only", "--models", "mlp", "--out-tag", tag])

    write_exits(push.root / "exits.csv",
                [{"job_id": "j3", "attempt": 1, "start": "t1", "end": "t2", "exit_code": 4,
                  "argv": argv("_xx_early")},
                 {"job_id": "j4", "attempt": 1, "start": "t3", "end": "", "exit_code": None,
                  "argv": argv("_xx_busy")}])
    reg = push_registry.collect()
    rows = reg.set_index("run_tag")[["model", "status", "attempts"]]
    assert rows.loc["_xx_early"].tolist() == ["mlp", "exit_4", 1]
    assert rows.loc["_xx_busy"].tolist() == ["mlp", "not_run", 1]                 # no exit code yet


def test_collect_adds_smoke_rows_without_a_score_and_the_cli_writes_the_registry(push, capsys):
    run_toy(push_io.run_dir("runs", TAG), run_args(reps=[0], folds=[0], rotations=[0]))
    sm = push_io.run_dir("smoke", "_xx_ladder")
    push_io.start_run(sm, {"stage": "smoke", "family": "G1", "smoke": True}, resume=False, shared_sha256=None)
    push_io.write_smoke(sm, [{"model": "gin@hidden=128", "arch": "gin", "k": 5000, "hidden": 128, "time_s": 10.0,
                              "sec_per_epoch": 3.3, "gpu_peak_reserved_gb": 6.1, "exit_code": 0},
                             {"model": "sage@hidden=128", "arch": "sage", "k": 5000, "hidden": 128,
                              "exit_code": 5}])
    write_exits(push.root / "exits.csv",
                [{"job_id": "s2", "attempt": 1, "start": "t1", "end": "t2", "exit_code": 5,
                  "argv": json.dumps(["src/train_gnn.py", "--smoke", "--models", "gin", "pna", "--out-tag",
                                      "_xx_crash"])}])
    push_registry.main(["collect"])
    reg = pd.read_csv(push_io.registry_path(), dtype={"config_id": str})
    assert list(reg.columns[:len(push_registry.REGISTRY_COLUMNS)]) == list(push_registry.REGISTRY_COLUMNS)
    smoke = reg[reg.kind == "smoke"]
    assert set(smoke.status) == {"smoke"} and smoke.val_mae_cohort.isna().all() and smoke.val_mae_pooled.isna().all()
    assert sorted(smoke.model) == ["gin", "gin@hidden=128", "pna", "sage@hidden=128"]
    assert smoke[smoke.model == "pna"].exit_code.iloc[0] == 5
    assert smoke[smoke.model == "gin@hidden=128"].sec_per_epoch.iloc[0] == 3.3
    assert set(reg[reg.kind == "runs"].status) == {"ok"} and len(reg[reg.kind == "runs"]) == 3
    printed = capsys.readouterr().out
    assert "registry.csv (7 rows)" in printed and "mae" not in printed.lower()   # counts only, no score
    assert "\r" not in push_io.registry_path().read_text()
