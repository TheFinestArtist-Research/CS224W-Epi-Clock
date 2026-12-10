"""The S5 path of train_gnn.py (--outer-after-f2): S0 component C4, written and tested now, run
only after F2.

An S5 run refits the per-fold winners frozen at F2 (--fold-models) on the rotation-0 rows of their
outer fold and predicts the outer-test rows; it computes, prints and writes no metric of them
(push_score.py, C11, scores them once). These tests (toy world, CPU; tests/sealed_toy.py) check:

* the gate: without results/dev_lk_push/freeze_F2.json (push_io's format, written here with
  ``push_io.write_freeze``), with a --fold-models file that is not frozen or a frozen file that
  changed, without (or with another) registry.csv, with uncommitted files or a tree that is not
  clean, or with code that differs from the frozen commit, the run stops before any data is
  loaded. A later commit that only adds push outputs, logs or documents (such as freeze_F2.json
  itself) passes (push_io's S5 commit rule). The real git checks run on a small temporary repo;
* every --fold-models row names its frozen config_id, and the run's flags must give that id
  (the S5 refit is the config chosen before F2); a neural net's refit predicts with the eval
  batch of its selected rotation-0 fit (registry.csv), which a resume may have lowered;
* with a synthetic freeze file, the S5 run's va predictions, rows and config_ids equal those of
  the sealed rotation-0 run, bitwise on the CPU (same seeds, same rows, same shared drop);
* the outer file holds exactly the outer-test rows and only SampleID, config_id, arm, rep, pred;
  no column is test-like, and the console shows no score at all;
* with push_rotations.S5_DROP_SHARED off (Q1's other answer, the one switch of train_gnn and
  matched_enet), the shared samples are back in tr and va.

Run from the repo root (CUDA hidden)::

    python -m pytest tests/test_push_outer.py -q
"""

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import freeze_toy  # noqa: E402
import sealed_toy as st  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:The given NumPy array is not writable",
                                        "ignore:`torch.jit.script` is deprecated")

FOLD = 2
COMMIT = st.FAKE_GIT["commit"]


@pytest.fixture(scope="module")
def world() -> dict:
    """The golden toy world (built once for the module)."""
    return st.golden_c0.toy_world()


@pytest.fixture(scope="module")
def shared_list(world, tmp_path_factory) -> SimpleNamespace:
    """The toy shared list and the row mask of its samples."""
    ids = st.toy_shared_ids(world)
    path = st.write_shared_list(ids, tmp_path_factory.mktemp("shared"))
    return SimpleNamespace(path=path, ids=ids, mask=np.asarray(world["samples"].index.isin(list(ids))))


def sha(path: Path) -> str:
    """sha256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def s5_setup(tmp: Path, models, config_ids: dict | None = None, commit: str | None = COMMIT) -> SimpleNamespace:
    """Files of F2 in tmp/results/dev_lk_push: the --fold-models file (models at lso_s0 fold FOLD),
    registry.csv and, unless ``commit`` is None, freeze_F2.json for ``commit`` (``refreeze``)."""
    root = tmp / "results" / "dev_lk_push"
    (root / "selection").mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame({"fold_seed": 0, "fold": FOLD, "clock": "gnn", "model": list(models)})
    if config_ids is not None:
        rows["config_id"] = [config_ids[m] for m in models]
    fm = root / "selection" / "fold_models_s5.csv"
    rows.to_csv(fm, index=False, lineterminator="\n")
    registry = root / "registry.csv"
    registry.write_text("kind,config_id,status\nruns,0123456789,ok\n")
    s = SimpleNamespace(root=root, fold_models=fm, registry=registry, freeze=root / "freeze_F2.json")
    if commit is not None:
        refreeze(s, commit)
    return s


def refreeze(s: SimpleNamespace, commit: str = COMMIT) -> dict:
    """(Re)write freeze_F2.json for ``commit`` with the --fold-models file (push_io's writer)."""
    return freeze_toy.write_freeze(s.root, commit, [s.fold_models])


def git_facts(head: str = COMMIT, clean: bool = True, frozen: str | None = "same", untracked=(),
              ancestor: bool = True, changed=()):
    """A stand-in for train_gnn.s5_git_facts: by default HEAD is the frozen commit, the tree is
    clean and every file is committed."""
    def facts(frozen_commit, paths):
        """The git facts of the stand-in."""
        return {"head": head, "clean": clean, "frozen": frozen_commit if frozen == "same" else frozen,
                "tracked": {str(p): Path(p).name not in untracked for p in paths}, "ancestor": ancestor,
                "changed": list(changed)}

    return facts


def outer_argv(setup, shared, extra=(), fold_models: bool = True, models=None) -> list:
    """The argv of an S5 run of the toy world (models from --fold-models)."""
    more = ["--fold-models", str(setup.fold_models)] if fold_models else []
    return st.argv(0, FOLD, mode="--outer-after-f2", models=models, rotations=None, stage=None, reps=(0, 1),
                   shared=shared, extra=more + list(extra))


def frozen_ids(models, shared: Path) -> dict:
    """{model: config_id} under the flags of ``outer_argv`` (those of the inner runs), as frozen
    at F2 in the --fold-models file."""
    import push_io
    import train_gnn

    args = train_gnn.build_parser().parse_args(st.argv(0, FOLD, models=None, shared=shared))
    return {m: push_io.config_id(train_gnn.push_settings(m, args, sha(shared))) for m in models}


# ---------------------------------------------------------------------------------------------
# The gate


def no_freeze(s):
    """Remove freeze_F2.json."""
    s.freeze.unlink()


def other_fold_models(s):
    """Give the run another --fold-models file: the frozen one with one more row."""
    other = s.root / "selection" / "fold_models_other.csv"
    other.write_text(s.fold_models.read_text() + f"0,{FOLD},gnn,gcn_er\n")
    s.fold_models = other


def changed_fold_models(s):
    """Add a row to the frozen --fold-models file after the freeze."""
    with open(s.fold_models, "a") as fh:
        fh.write(f"0,{FOLD},gnn,gcn_er\n")


def freeze_without_commit(s):
    """Blank the frozen commit."""
    s.freeze.write_text(json.dumps({**json.loads(s.freeze.read_text()), "commit": ""}))


def freeze_without_registry_sha(s):
    """Leave the registry's sha256 out of the freeze file."""
    freeze = json.loads(s.freeze.read_text())
    del freeze["sha256"]["registry.csv"]
    s.freeze.write_text(json.dumps(freeze))


def freeze_in_another_format(s):
    """A freeze file with the key names of an earlier draft (no format, sha256 or fold_models)."""
    s.freeze.write_text(json.dumps({"commit": COMMIT, "fold_models_sha256": [sha(s.fold_models)],
                                    "registry_sha256": sha(s.registry)}))


def no_registry(s):
    """Remove registry.csv."""
    s.registry.unlink()


def changed_registry(s):
    """Change registry.csv after the freeze."""
    s.registry.write_text("kind,config_id,status\nruns,0123456789,exit_5\n")


GATE = {   # case: (change to the F2 files, git facts, argv changes, message)
    "no_freeze": (no_freeze, {}, {}, "runs only after F2"),
    "no_fold_models": (None, {}, {"fold_models": False}, "needs --fold-models"),
    "fold_models_not_frozen": (other_fold_models, {}, {}, "is not a file frozen at F2"),
    "fold_models_changed": (changed_fold_models, {}, {}, "fold_models_s5.csv differs from the file frozen at F2"),
    "freeze_without_commit": (freeze_without_commit, {}, {}, "'commit' is not a 40-hex commit"),
    "freeze_without_registry_sha": (freeze_without_registry_sha, {}, {}, "no sha256 of ['registry.csv']"),
    "freeze_in_another_format": (freeze_in_another_format, {}, {}, "is not a valid F2 freeze file"),
    "no_registry": (no_registry, {}, {}, "registry.csv is missing; it was frozen at F2"),
    "registry_not_frozen": (changed_registry, {}, {}, "registry.csv differs from the file frozen at F2"),
    "unclean_tree": (None, {"clean": False}, {}, "runs from a clean tree"),
    "freeze_not_committed": (None, {"untracked": ("freeze_F2.json",)}, {}, "commit these files first"),
    "fold_models_not_committed": (None, {"untracked": ("fold_models_s5.csv",)}, {}, "commit these files first"),
    "unknown_commit": (None, {"frozen": None}, {}, "is not in this clone"),
    "other_commit": (None, {"head": "d" * 40, "ancestor": False}, {}, "is not the frozen commit"),
    "code_changed": (None, {"head": "d" * 40, "changed": ("log/a.md", "src/train_gnn.py")}, {},
                     "files changed since the frozen commit"),
    "inputs_changed": (None, {"head": "d" * 40, "changed": ("results/splits/outer_folds.csv",)}, {},
                       "files changed since the frozen commit"),
    "with_val_only": (None, {}, {"extra": ["--val-only"]}, "excludes --val-only"),
    "rotation_1": (None, {}, {"extra": ["--rotations", "1"]}, "refits rotation 0 only"),
    "with_stage": (None, {}, {"extra": ["--stage", "S2"]}, "an --outer-after-f2 run is S5"),
    "models_and_fold_models": (None, {}, {"models": ("gcn",)}, "name different models"),
}


@pytest.mark.parametrize("case", sorted(GATE))
def test_outer_refuses_without_the_f2_freeze_or_with_a_mismatch(world, shared_list, tmp_path, case):
    """Each failed gate check stops the S5 run with its reason, before any data is loaded."""
    import train_gnn

    change, facts, changes, message = GATE[case]
    setup = s5_setup(tmp_path, ("enet", "mlp"))
    if change is not None:
        change(setup)
    with pytest.raises(SystemExit) as e:
        st.run_main(world, tmp_path, outer_argv(setup, shared_list.path, **changes),
                    [(train_gnn, "s5_git_facts", git_facts(**facts))])
    assert message in str(e.value.code)
    assert e.value.env.loads == [] and not (setup.root / "outer").exists()


@pytest.mark.parametrize("case", ["other_ids", "no_ids", "one_id_missing", "other_flags"])
def test_the_s5_refit_must_be_the_frozen_config(world, shared_list, tmp_path, case):
    """--fold-models of an S5 run names the config_ids chosen before F2, in every row; other ids,
    a missing id or other run flags (here --epochs) stop the run before any data is loaded."""
    import train_gnn

    ids = frozen_ids(("enet", "mlp"), shared_list.path)
    extra, message = [], "refit it with the flags of the run that chose it"
    if case == "other_ids":
        ids = {"enet": "0" * 10, "mlp": "1" * 10}
    elif case == "other_flags":
        extra = ["--epochs", "3"]
    setup = s5_setup(tmp_path, ("enet", "mlp"), config_ids=None if case == "no_ids" else ids)
    if case == "one_id_missing":
        F = pd.read_csv(setup.fold_models, dtype=str)
        F.loc[F.model == "mlp", "config_id"] = ""
        F.to_csv(setup.fold_models, index=False, lineterminator="\n")
        refreeze(setup)
    if case in ("no_ids", "one_id_missing"):
        message = "needs its frozen config_id in every row"
    with pytest.raises(SystemExit, match=message) as e:
        st.run_main(world, tmp_path, outer_argv(setup, shared_list.path, extra=extra),
                    [(train_gnn, "s5_git_facts", git_facts())])
    assert e.value.env.loads == []


def test_the_s5_refit_keeps_the_eval_batch_of_its_inner_fit(world, shared_list, tmp_path):
    """The eval batch is not in config_id (a resume after an exit 6 may halve it), but it can
    change the chosen epoch: an S5 refit must predict with the eval batch of the selected inner
    fit it repeats (the ok rotation-0 fits in the frozen registry.csv), or stop before any data
    is loaded. Fits without an inner one (here rep 1) and other families are not checked."""
    import train_gnn

    ids = frozen_ids(("enet", "mlp"), shared_list.path)
    setup = s5_setup(tmp_path, ("enet", "mlp"), config_ids=ids)
    rows = [("G1", ids["mlp"], 0, 0, "ok", 256), ("G1", ids["mlp"], 1, 0, "ok", 512),     # rotation 1: not refit
            ("G1", ids["mlp"], 0, 0, "exit_6", 512), ("sec_signed", ids["mlp"], 0, 0, "ok", 128)]
    reg = pd.DataFrame([{"kind": "runs", "family": fam, "config_id": cid, "arm": "none", "fold_seed": 0, "fold": FOLD,
                         "rotation": r, "rep": rep, "status": status, "eval_batch": eb}
                        for fam, cid, r, rep, status, eb in rows])
    reg.to_csv(setup.registry, index=False, lineterminator="\n")
    refreeze(setup)
    with pytest.raises(SystemExit, match=r"eval batch of the inner fit it repeats.*--eval-batch 512.*"
                                         r"mlp s0 f2 rep0 at 256") as e:
        st.run_main(world, tmp_path, outer_argv(setup, shared_list.path), [(train_gnn, "s5_git_facts", git_facts())])
    assert e.value.env.loads == [] and not (setup.root / "outer").exists()
    import push_io

    args = train_gnn.build_parser().parse_args(outer_argv(setup, shared_list.path, extra=["--eval-batch", "256"]))
    train_gnn.check_push_args(args)
    plan = train_gnn.push_plan(args, train_gnn.read_fold_models(args.fold_models), sha(shared_list.path))
    with st.at_results(tmp_path / "results"):
        assert push_io.registry_path() == setup.registry
        train_gnn.check_s5_eval_batch(args, plan)                     # the inner fit's eval batch: it passes


def test_the_gate_passes_a_later_commit_that_adds_only_outputs_logs_and_docs(tmp_path, monkeypatch):
    """HEAD may be a later commit when it changes only push outputs, logs and documents."""
    import push_io
    import train_gnn

    setup = s5_setup(tmp_path, ("enet",))
    monkeypatch.setattr(push_io, "RESULTS_DIR", tmp_path / "results")
    later = ("results/dev_lk_push/freeze_F2.json", "results/dev_lk_push/registry.csv", "log/2026-11-20_lk_f2.md",
             "reports/plan/protocol_p1.md", "README.md")
    monkeypatch.setattr(train_gnn, "s5_git_facts", git_facts(head="d" * 40, changed=later))
    args = train_gnn.build_parser().parse_args(["--outer-after-f2", "--fold-models", str(setup.fold_models)])
    gate = train_gnn.check_outer_gate(args)
    assert gate == {"frozen_commit": COMMIT, "freeze_sha256": sha(setup.freeze), "s5_drop_shared": True}


def git(repo: Path, *args: str) -> str:
    """Run git in ``repo`` with a fixed identity; stop on an error; return stdout."""
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com"}
    r = subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", *args], cwd=repo, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout.strip()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_gate_reads_a_real_git_history(tmp_path, monkeypatch):
    """s5_git_facts and the gate on a small repo: frozen commit F (code and registry), then B (adds
    freeze_F2.json and a log): B passes; an untracked src file or a later code change does not."""
    import config
    import push_io
    import train_gnn

    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "src").mkdir()
    (repo / "src" / "x.py").write_text("x = 1\n")
    setup = s5_setup(repo, ("enet",), commit=None)
    freeze_toy.write_inputs(setup.root)                              # the selection files of C10
    git(repo, "add", "src/x.py", "results/dev_lk_push")
    git(repo, "commit", "-q", "-m", "frozen code")
    frozen = git(repo, "rev-parse", "HEAD")
    refreeze(setup, frozen)
    (repo / "log").mkdir()
    (repo / "log" / "f2.md").write_text("F2\n")
    git(repo, "add", "results/dev_lk_push/freeze_F2.json", "log/f2.md")
    git(repo, "commit", "-q", "-m", "F2 freeze")
    monkeypatch.setattr(config, "AGENT_DIR", repo)
    monkeypatch.setattr(push_io, "AGENT_DIR", repo)
    monkeypatch.setattr(push_io, "RESULTS_DIR", repo / "results")
    args = train_gnn.build_parser().parse_args(["--outer-after-f2", "--fold-models", str(setup.fold_models)])

    facts = train_gnn.s5_git_facts(frozen[:12], [setup.freeze, setup.registry, tmp_path / "elsewhere.csv"])
    assert facts["frozen"] == frozen and facts["head"] == git(repo, "rev-parse", "HEAD") != frozen
    assert facts["clean"] and facts["ancestor"]
    assert facts["tracked"] == {str(setup.freeze): True, str(setup.registry): True,
                                str(tmp_path / "elsewhere.csv"): False}
    assert sorted(facts["changed"]) == ["log/f2.md", "results/dev_lk_push/freeze_F2.json"]
    assert train_gnn.check_outer_gate(args)["frozen_commit"] == frozen

    (repo / "src" / "y.py").write_text("y = 2\n")                    # new, uncommitted code
    with pytest.raises(SystemExit, match="clean tree"):
        train_gnn.check_outer_gate(args)
    (repo / "src" / "y.py").unlink()
    (repo / "src" / "x.py").write_text("x = 2\n")
    git(repo, "commit", "-q", "-am", "a code change after F2")
    with pytest.raises(SystemExit, match=r"files changed since the frozen commit .*src/x.py"):
        train_gnn.check_outer_gate(args)


# ---------------------------------------------------------------------------------------------
# The S5 run


def test_outer_va_predictions_equal_the_sealed_rotation0_run(world, shared_list, tmp_path):
    """With a synthetic freeze file: the S5 refit is the inner rotation-0 fit (bitwise on the
    CPU), its outer file holds exactly the outer-test rows, and no score is written or printed."""
    import push_io
    import train_gnn

    inner_env = st.run_main(world, tmp_path / "inner", st.argv(0, FOLD, rotations=(0,), shared=shared_list.path))
    inner = st.run_folder(inner_env)
    C = pd.read_csv(inner / "configs.csv", dtype=str)
    setup = s5_setup(tmp_path / "s5", st.MODELS, config_ids=dict(zip(C.model, C.config_id)))
    prep = st.Spy(train_gnn.prepare_fold, lambda X, cpg, tr, va, targets, protocol, cohorts, donors, age, *a, **k:
                  {"targets": sorted(targets), "age": np.array(age), "tr": np.array(tr), "va": np.array(va)})
    pairs = [(train_gnn, "s5_git_facts", git_facts()), (train_gnn, "prepare_fold", prep)]
    pairs += [(train_gnn, n, st.tripwire(n)) for n in ("run_fold", "fit_models", "summarize", "make_figure")]
    env = st.run_main(world, tmp_path / "s5", outer_argv(setup, shared_list.path), pairs)
    out = st.run_folder(env, "outer")

    unit = f"s0_f{FOLD}_r0"
    for name in (f"inner/{unit}.csv.gz", f"rows/{unit}.csv", "configs.csv"):
        assert (out / name).read_bytes() == (inner / name).read_bytes(), name      # bitwise equal
    assert st.fits_without_cost(out / "inner_fits.csv", drop=("stage",)).equals(
        st.fits_without_cost(inner / "inner_fits.csv", drop=("stage",)))

    # the outer file: exactly the outer-test rows of every fit, and no other column
    u = st.unit_rows(world, 0, FOLD, 0, shared_list.ids)
    te_ids = set(world["samples"].index[u.te])
    with gzip.open(out / f"outer_s0_f{FOLD}.csv.gz", "rt") as fh:
        O = pd.read_csv(fh, dtype={"SampleID": str, "config_id": str})
    assert list(O.columns) == list(push_io.PRED_COLUMNS) and np.isfinite(O.pred).all()
    assert O.groupby(["config_id", "arm", "rep"]).SampleID.apply(set).map(lambda s: s == te_ids).all()
    assert len(O.groupby(["config_id", "arm", "rep"])) == 2 * len(st.MODELS)
    with st.at_results(env.results):
        assert push_io.unexpected_files(out) == []
    for p in out.rglob("*.csv*"):
        with (gzip.open if p.name.endswith(".gz") else open)(p, "rt") as fh:
            push_io.check_columns(fh.readline().strip().split(","))

    # the outer-test design is built only here, and the outer-test ages are still NaN
    assert len(prep.calls) == 1 and prep.calls[0]["targets"] == ["te", "va"]
    assert np.isnan(prep.calls[0]["age"][u.te]).all()
    assert np.array_equal(prep.calls[0]["tr"], u.tr) and np.array_equal(prep.calls[0]["va"], u.va)

    # no score of any kind on the console
    assert "mae" not in env.stdout.lower() and not st.DENY.search(env.stderr)
    assert st.check_lines(env.stdout, ("start", "mapped", "outer_fit", "done")) == []
    cfg = push_io.read_config(out)
    assert cfg["mode"] == "outer_after_f2" and cfg["kind"] == "outer" and cfg["finished"] is True
    assert cfg["frozen_commit"] == COMMIT and cfg["freeze_sha256"] == sha(setup.freeze)
    assert cfg["fold_models_sha256"] == sha(setup.fold_models) and cfg["s5_drop_shared"] is True
    assert cfg["args"]["rotations"] == [0] and cfg["args"]["models"] == list(st.MODELS)


def test_without_the_s5_drop_the_shared_samples_are_back_in_tr_and_va(world, shared_list, tmp_path, monkeypatch):
    """Q1's other answer is one constant away (push_rotations.S5_DROP_SHARED); the outer-test ages
    stay NaN."""
    import push_rotations
    import train_gnn

    monkeypatch.setattr(push_rotations, "S5_DROP_SHARED", False)
    setup = s5_setup(tmp_path, ("enet",), config_ids=frozen_ids(("enet",), shared_list.path))
    prep = st.Spy(train_gnn.prepare_fold, lambda X, cpg, tr, va, targets, protocol, cohorts, donors, age, *a, **k:
                  (np.array(tr), np.array(va), np.array(age)))
    env = st.run_main(world, tmp_path, outer_argv(setup, shared_list.path, extra=["--reps", "0"]),
                      [(train_gnn, "s5_git_facts", git_facts()), (train_gnn, "prepare_fold", prep)])
    tr, va, age = prep.calls[0]
    u = st.unit_rows(world, 0, FOLD, 0)                              # no drop
    assert np.array_equal(tr, u.tr) and np.array_equal(va, u.va)
    assert shared_list.mask[np.concatenate([tr, va])].any()
    assert np.isfinite(age[np.concatenate([tr, va])]).all() and np.isnan(age[u.te]).all()
    import push_io

    assert push_io.read_config(st.run_folder(env, "outer"))["s5_drop_shared"] is False
