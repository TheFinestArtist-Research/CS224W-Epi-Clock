"""Sealed push mode of train_gnn.py (--val-only, --smoke): S0 component C4, spec section 3.

F1a (protocol_p1.md section 8): development runs never build outer-test predictions, and no new
test result is made before F2. These tests run ``train_gnn.main()`` on the golden toy world
(tests/sealed_toy.py; synthetic, CPU only) and check the contract:

1. No outer-test row reaches a reader. Spies on train_gnn's own names (prepare_fold and its
   ``targets``, prepare_design, nested_feature_stats, build_graphs, fit_enet, fit_one) and on
   ``graphs.CorrelationGraph.fit`` record the rows; every spy must have been called (amendment
   3). The targets are {"va"} only, and the test and shared ages are NaN in what the fits get.
2. Poisoning X and Age of the outer-test rows and of the shared samples changes no output bit
   (amendment 13); poisoning a training row does (so the comparison can tell).
3. The folder holds only push_io's sealed files, no test row and no test-like column; every
   console line is on an allow list (critique 18); no figure; run_fold, fit_models, summarize,
   make_figure and check_output_folder are never called.
4. Refused flags stop before any data is loaded.
5. Rotation 0 has the pilot's rows (run_fold, train_gnn.py) less the shared samples.
6. A run that stops (a crash inside a unit) and is resumed equals an uninterrupted run.
7. --smoke writes time and memory only (smoke.csv), with every epoch run.
Also: failed fits get a status row and the run goes on (amendment 8); a fit that ran out of GPU
memory while predicting ends the run with exit 6 after every other fit, and a resume with a smaller
eval batch refits it (the queue's exit-6 retry); a control whose rewiring fails fails only its own
fits; S1-S4 default to the fold seeds lso_s0 and lso_s1; --gpu-mem-fraction is applied in push
mode (amendment 9); config_ids hold only the knobs that act on each model
(amendment 5, interface note 1) and never the eval batch, so a resume with half the eval batch
continues the same configs; the fit rows carry the eval batch and the xsel score; the push
cross-fit replaces the pilot's only in push mode; each distinct per-model k gets its own
preparation; --fold-models picks the models of each unit.

Run from the repo root (CUDA hidden)::

    python -m pytest tests/test_sealed_mode.py -q
"""

import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sealed_toy as st  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:The given NumPy array is not writable",
                                        "ignore:`torch.jit.script` is deprecated")

UNITS = [(0, 0), (1, 3)]                         # (fold seed, outer fold) of the spied runs
N_FITS = 3 * 2 * len(st.MODELS)                  # rotations x reps x models per outer fold


@pytest.fixture(scope="module")
def world() -> dict:
    """The golden toy world (built once for the module)."""
    return st.golden_c0.toy_world()


@pytest.fixture(scope="module")
def shared_list(world, tmp_path_factory) -> SimpleNamespace:
    """The toy shared list (path and IDs) and the row mask of its samples."""
    ids = st.toy_shared_ids(world)
    path = st.write_shared_list(ids, tmp_path_factory.mktemp("shared"))
    return SimpleNamespace(path=path, ids=ids, mask=np.asarray(world["samples"].index.isin(list(ids))))


def spied_run(world, shared, tmp: Path, seed: int, fold: int) -> SimpleNamespace:
    """A sealed run of the spec's argv with spies on every reader and tripwires on pilot outputs."""
    import graphs
    import train_gnn

    rec = SimpleNamespace()
    rec.prep = st.Spy(train_gnn.prepare_fold, lambda X, cpg, tr, va, targets, protocol, cohorts, donors, age, s, f,
                      args, **kw: {"tr": np.array(tr), "va": np.array(va), "targets": sorted(targets),
                                   "age": np.array(age), "k": kw.get("k"), "rotation": kw.get("rotation"),
                                   "protocol": protocol, "fold_seed": s, "fold": f, "models": list(args.models)})
    rec.design = st.Spy(train_gnn.prepare_design, lambda X, rows, *a, **k: np.array(rows))
    rec.stats = st.Spy(train_gnn.nested_feature_stats, lambda X, rows, *a, **k: np.array(rows))
    rec.build = st.Spy(train_gnn.build_graphs, lambda kinds, A_tr, *a, **k: A_tr.shape[0])
    rec.enet = st.Spy(train_gnn.fit_enet, lambda A_tr, y_tr, A_va, y_va, *a, **k: (A_tr.shape[0], A_va.shape[0]))
    rec.fit = st.Spy(train_gnn.fit_one, lambda prep, name, run_args, rep=0, store=None:
                     (name, rep, prep.rotation, len(prep.tr), len(prep.va)))
    rec.corr = []
    corr_fit = graphs.CorrelationGraph.fit

    def spy_corr(self, X):
        """CorrelationGraph.fit: record the number of rows it gets."""
        rec.corr.append(X.shape[0])
        return corr_fit(self, X)

    pairs = [(train_gnn, "prepare_fold", rec.prep), (train_gnn, "prepare_design", rec.design),
             (train_gnn, "nested_feature_stats", rec.stats), (train_gnn, "build_graphs", rec.build),
             (train_gnn, "fit_enet", rec.enet), (train_gnn, "fit_one", rec.fit),
             (graphs.CorrelationGraph, "fit", spy_corr)]
    pairs += [(train_gnn, name, st.tripwire(name))
              for name in ("run_fold", "fit_models", "summarize", "make_figure", "check_output_folder", "run_final")]
    env = st.run_main(world, tmp, st.argv(seed, fold, shared=shared.path), pairs)
    env.rec, env.out = rec, st.run_folder(env)
    return env


@pytest.fixture(scope="module")
def spied(world, shared_list, tmp_path_factory):
    """spied(seed, fold): the spied sealed run of one unit, run once for the module."""
    cache = {}

    def get(seed: int, fold: int) -> SimpleNamespace:
        """The spied run of (seed, fold), run on first use."""
        if (seed, fold) not in cache:
            cache[(seed, fold)] = spied_run(world, shared_list, tmp_path_factory.mktemp(f"run_s{seed}_f{fold}"),
                                            seed, fold)
        return cache[(seed, fold)]

    return get


# ---------------------------------------------------------------------------------------------
# 1. No outer-test row reaches a reader


@pytest.mark.parametrize("seed,fold", UNITS)
def test_no_test_row_reaches_any_reader(spied, world, shared_list, seed, fold):
    """Spec section 3, guarantee 1, with every spy called (amendment 3)."""
    env = spied(seed, fold)
    rec = env.rec
    te = st.unit_rows(world, seed, fold, 0).te
    shared = np.flatnonzero(shared_list.mask)
    units = {r: st.unit_rows(world, seed, fold, r, shared_list.ids) for r in (0, 1, 2)}

    # every spy saw calls (amendment 3): one preparation per rotation, every fit
    assert len(rec.prep.calls) == 3 and len(rec.fit.calls) == N_FITS
    assert len(rec.design.calls) == 3 * 3        # A_tr, A_va and the "va" target per preparation
    assert len(rec.stats.calls) == 3 and len(rec.enet.calls) == 3
    assert len(rec.build.calls) == 3 * 2 and len(rec.corr) == 3 * 2      # rep 0 and rep 1 graphs
    for call in rec.prep.calls:
        u = units[call["rotation"]]
        assert call["targets"] == ["va"]          # never "te": no outer-test design is built
        assert (call["protocol"], call["fold_seed"], call["fold"], call["k"]) == ("lso", seed, fold, 40)
        assert np.array_equal(call["tr"], u.tr) and np.array_equal(call["va"], u.va)
        rows = np.concatenate([call["tr"], call["va"]])
        assert not np.intersect1d(rows, te).size and not np.intersect1d(rows, shared).size
        assert np.isnan(call["age"][te]).all() and np.isnan(call["age"][shared]).all()
        assert np.isfinite(call["age"][rows]).all()
    assert sorted(c["rotation"] for c in rec.prep.calls) == [0, 1, 2]
    tr_va = [set(np.concatenate([u.tr, u.va]).tolist()) for u in units.values()]
    for rows in rec.design.calls + rec.stats.calls:
        assert not np.intersect1d(rows, te).size and not np.intersect1d(rows, shared).size
        assert any(set(rows.tolist()) <= s for s in tr_va)
    assert sorted(len(r) for r in rec.stats.calls) == sorted(len(u.tr) for u in units.values())
    n_tr = {len(u.tr) for u in units.values()}
    assert set(rec.corr) <= n_tr and set(rec.build.calls) <= n_tr        # graphs from tr rows only
    assert {a for a, _ in rec.enet.calls} <= n_tr and {b for _, b in rec.enet.calls} == {len(u.va) for u in
                                                                                         units.values()}
    assert sorted({(name, rep, r) for name, rep, r, _, _ in rec.fit.calls}) == sorted(
        (m, rep, r) for m in st.MODELS for rep in (0, 1) for r in (0, 1, 2))


# ---------------------------------------------------------------------------------------------
# 2. Poisoned outer-test and shared rows change nothing


def compare_runs(a: Path, b: Path) -> list:
    """Paths whose content differs between two run folders (inner_fits.csv without cost columns,
    config.json by its args)."""
    ta, tb = st.read_tree(a), st.read_tree(b)
    diff = sorted(set(ta) ^ set(tb))
    for name in sorted(set(ta) & set(tb)):
        if name == "inner_fits.csv":
            if not st.fits_without_cost(a / name).equals(st.fits_without_cost(b / name)):
                diff.append(name)
        elif name == "config.json":
            if json.loads(ta[name])["args"] != json.loads(tb[name])["args"]:
                diff.append(name)
        elif ta[name] != tb[name]:
            diff.append(name)
    return diff


def test_poisoned_test_and_shared_rows_change_nothing(spied, world, shared_list, tmp_path):
    """X noise and age 999 on the outer-test and shared rows (amendment 13): every output is
    bitwise equal (without times); the same poison on training rows changes the predictions."""
    clean = spied(0, 0)
    u = st.unit_rows(world, 0, 0, 0, shared_list.ids)
    shared = np.flatnonzero(shared_list.mask)
    assert np.intersect1d(shared, u.tr_all).size          # shared rows are outer-training rows here
    bad = st.poisoned(world, np.union1d(u.te, shared))
    assert not np.array_equal(bad["X"][u.te], world["X"][u.te], equal_nan=True)
    env = st.run_main(bad, tmp_path / "poisoned", st.argv(0, 0, shared=shared_list.path))
    assert compare_runs(clean.out, st.run_folder(env)) == []

    # The comparison can tell: poisoning 8 training rows of rotation 0 changes the predictions.
    control = st.poisoned(world, u.tr[:8])
    env = st.run_main(control, tmp_path / "control", st.argv(0, 0, shared=shared_list.path))
    assert any(p.startswith("inner/") for p in compare_runs(clean.out, st.run_folder(env)))


# ---------------------------------------------------------------------------------------------
# 3. Outputs: sealed files only, no test row, no test metric, allow-listed console lines


@pytest.mark.parametrize("seed,fold", UNITS)
def test_outputs_hold_no_test_rows_or_metrics(spied, world, shared_list, seed, fold):
    """Guarantees 2, 3, 5 and 7: the sealed files only, va rows only, no test-like column,
    allow-listed console lines, no figure, and the commit in config.json."""
    import push_io

    env = spied(seed, fold)
    out = env.out
    names = set(st.read_tree(out))
    units = [f"s{seed}_f{fold}_r{r}" for r in (0, 1, 2)]
    assert names == ({"config.json", "configs.csv", "inner_fits.csv"} | {f"inner/{u}.csv.gz" for u in units}
                     | {f"rows/{u}.csv" for u in units})
    with st.at_results(env.results):
        assert push_io.unexpected_files(out) == []
    # nothing else is written: the inputs, this run folder, no figure
    written = {p.relative_to(env.results).as_posix() for p in env.results.rglob("*") if p.is_file()}
    assert written == {"splits/outer_folds.csv"} | {f"dev_lk_push/runs/xx_t/{n}" for n in names}
    assert not any(env.figures.rglob("*"))

    te_ids = set(world["samples"].index[st.unit_rows(world, seed, fold, 0).te])
    for r, u in enumerate(units):
        rows = pd.read_csv(out / "rows" / f"{u}.csv", dtype={"SampleID": str})
        pred = pd.read_csv(out / "inner" / f"{u}.csv.gz", dtype={"SampleID": str, "config_id": str})
        va_ids = set(world["samples"].index[st.unit_rows(world, seed, fold, r, shared_list.ids).va])
        assert set(rows.SampleID) == va_ids and set(pred.SampleID) == va_ids
        assert not (va_ids & te_ids) and not (va_ids & shared_list.ids)
        assert list(pred.columns) == list(push_io.PRED_COLUMNS) and len(pred) == len(rows) * N_FITS // 3
        assert (pred.groupby(["config_id", "arm", "rep"]).SampleID.nunique() == len(rows)).all()
    for name in names:
        if name.endswith((".csv", ".csv.gz")):
            with (gzip.open if name.endswith(".gz") else open)(out / name, "rt") as fh:
                header = fh.readline().strip().split(",")
            push_io.check_columns(header)                        # no test-like column
            assert not {"test_mae", "n_test"} & set(header)
    fits = push_io.read_fits(out / "inner_fits.csv")
    assert len(fits) == N_FITS and set(fits.status) == {"ok"}
    # The written va predictions are those of the chosen epoch: for the neural nets, their pooled
    # MAE is fit_nn's own validation MAE, bit for bit (the CPU check of the S0 spec).
    nn = fits[fits.val_mae.notna()]
    assert set(nn.model) == set(st.MODELS) - {"enet"} and len(nn) == 3 * 2 * (len(st.MODELS) - 1)
    assert (nn.val_mae == nn.val_mae_pooled).all()
    # Amendment 11: the neural nets' rows carry val_mae_cohort_xsel (for disclosure; it needs two
    # va cohorts), and their eval batch, a cost column outside config_id.
    two = nn.n_val_cohorts >= 2
    assert two.any() and np.isfinite(nn.val_mae_cohort_xsel[two]).all() and nn.val_mae_cohort_xsel[~two].isna().all()
    assert set(nn.eval_batch) == {512} and fits[fits.val_mae.isna()].eval_batch.isna().all()
    assert fits.val_mae_cohort.notna().all() and set(fits.n_val) == {len(pd.read_csv(out / "rows" / f"{u}.csv"))
                                                                      for u in units}
    cfg = push_io.read_config(out)
    assert cfg["commit"] == st.FAKE_GIT["commit"] and cfg["clean"] is True and cfg["finished"] is True
    assert cfg["mode"] == "val_only" and cfg["shared_sha256"] and cfg["args"]["protocols"] == ["lso"]
    assert st.check_lines(env.stdout, ("start", "mapped", "fit", "done")) == []
    assert len([line for line in env.stdout.splitlines() if "inner MAE" in line]) == N_FITS
    assert env.loads == [True]                   # a run that is not refused loads the data once
    assert not st.DENY.search(env.stdout) and not st.DENY.search(env.stderr)


# ---------------------------------------------------------------------------------------------
# 4. Refused flags stop before any data is loaded


REFUSED = {                                      # case: (argv changes, message)
    "final": ({"extra": ["--final"]}, "--final does not go"),
    "summarize_only": ({"extra": ["--summarize-only"]}, "--summarize-only does not go"),
    "plot_only": ({"extra": ["--plot-only"]}, "--plot-only does not go"),
    "overwrite": ({"extra": ["--overwrite"]}, "--overwrite does not go"),
    "protocol_random": ({"extra": ["--protocols", "random"]}, "leave-study-out only"),
    "protocols_reordered": ({"extra": ["--protocols", "lso", "random"]}, "leave-study-out only"),
    "threshold": ({"extra": ["--threshold", "0.6"]}, "primary graph is fixed"),
    "max_degree_30": ({"extra": ["--max-degree", "30"]}, "decision 4"),
    "label_secondary_primary": ({"extra": ["--label-secondary"]}, "cannot take --label-secondary"),
    "secondary_without_label": ({"extra": ["--family", "sec_signed"]}, "needs --label-secondary"),
    "unknown_family": ({"extra": ["--family", "G9"]}, "names its config family"),
    "missing_stage": ({"stage": None}, "needs --stage"),
    "prior_graph": ({"models": ("gcn", "gcn_prior")}, "primary family G1"),
    "gat": ({"models": ("gat",)}, "push runs fit only the archs"),
    "genet": ({"models": ("genet",)}, "push runs fit only the archs"),
    "same_config": ({"models": ("mlp", "mlp@lr=0.001")}, "same config and arm"),
    "rotation_3": ({"rotations": (0, 3)}, "groups 3-5 are never validation"),
    "rep_10": ({"reps": (0, 10)}, "choose from 0-9"),
    "rep_twice": ({"reps": (0, 0)}, "lists a value twice"),
    "bad_tag": ({"tag": "_bad"}, "must look like"),
    "unknown_seed": ({"seed": 7}, "no column lso_s7"),
    "unknown_fold": ({"fold": 5}, "not outer folds"),
    "outer_and_val_only": ({"extra": ["--outer-after-f2"]}, "excludes --val-only"),
    "gpu_fraction": ({"extra": ["--gpu-mem-fraction", "1.5"]}, "a fraction of the card"),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_incompatible_flags_exit(world, shared_list, tmp_path, case):
    """Each refused flag set stops with its reason; the spy on load_common_matrix shows that no
    data was loaded, and no push folder was written."""
    changes, message = REFUSED[case]
    with pytest.raises(SystemExit) as e:
        st.run_main(world, tmp_path, st.argv(**{"shared": shared_list.path, **changes}))
    assert message in str(e.value.code)
    assert e.value.env.loads == []
    assert not e.value.env.root.exists()


# ---------------------------------------------------------------------------------------------
# 5. Rotation 0 has the pilot's rows


class _Stop(Exception):
    """Ends run_fold before it fits anything."""


def pilot_rows(world, seed: int, fold: int) -> tuple:
    """tr and va that run_fold (the pilot) passes to fit_models for one outer fold."""
    import train_gnn

    seen = {}

    def spy_fit(X, cpg_names, tr, va, *args, **kwargs):
        """Record run_fold's tr and va, then stop it."""
        seen["tr"], seen["va"] = np.array(tr), np.array(va)
        raise _Stop

    with st.golden_c0.patched([(train_gnn, "fit_models", spy_fit)]):
        with pytest.raises(_Stop):
            train_gnn.run_fold(None, None, world["samples"], world["samples"].DatasetID.to_numpy(), world["donors"],
                               world["folds"], "lso", seed, fold, SimpleNamespace(device="cpu"))
    return seen["tr"], seen["va"]


@pytest.mark.parametrize("seed,fold", UNITS)
def test_rotation0_rows_equal_the_pilot_split(spied, world, shared_list, tmp_path, seed, fold):
    """Rotation 0 has run_fold's tr and va, less the shared samples (or exactly, with no drop)."""
    tr, va = pilot_rows(world, seed, fold)
    call = next(c for c in spied(seed, fold).rec.prep.calls if c["rotation"] == 0)
    keep = ~shared_list.mask
    assert np.array_equal(call["tr"], tr[keep[tr]]) and np.array_equal(call["va"], va[keep[va]])
    assert (~keep[tr]).any() or (~keep[va]).any()      # the drop acted on this unit

    # Without a drop (a shared list whose samples are all outer-test rows): the pilot's rows exactly.
    te_only = set(world["samples"].index[st.unit_rows(world, seed, fold, 0).te][:3])
    path = st.write_shared_list(te_only, tmp_path / "te_only")
    import train_gnn

    prep = st.Spy(train_gnn.prepare_fold, lambda X, cpg, tr, va, *a, **k: (np.array(tr), np.array(va)))
    st.run_main(world, tmp_path, st.argv(seed, fold, models=("enet",), rotations=(0,), reps=(0,), shared=path),
                [(train_gnn, "prepare_fold", prep)])
    assert len(prep.calls) == 1
    got_tr, got_va = prep.calls[0]
    assert got_tr.dtype == tr.dtype and np.array_equal(got_tr, tr) and np.array_equal(got_va, va)


# ---------------------------------------------------------------------------------------------
# 6. Resume


def test_resume_equals_an_uninterrupted_run(spied, world, shared_list, tmp_path):
    """A run that crashes inside its second unit and is resumed equals one uninterrupted run, and
    refits only the fits it did not finish."""
    import push_io
    import train_gnn

    real = train_gnn.fit_one
    calls = []

    def crash_on_17th(prep, name, run_args, rep=0, store=None):
        """Fit as usual, but stop the process at the 17th fit (unit s0 f0 r1, after 2 of its fits)."""
        calls.append(name)
        if len(calls) == 17:
            raise RuntimeError("simulated crash")
        return real(prep, name, run_args, rep=rep, store=store)

    args = st.argv(0, 0, shared=shared_list.path)
    with pytest.raises(RuntimeError, match="simulated crash"):
        st.run_main(world, tmp_path, args, [(train_gnn, "fit_one", crash_on_17th)])
    out = tmp_path / "results" / "dev_lk_push" / "runs" / "xx_t"
    with st.at_results(tmp_path / "results"):
        assert len(push_io.done_keys(out)) == 16 and not push_io.read_config(out)["finished"]
    with pytest.raises(SystemExit, match="already holds outputs"):
        st.run_main(world, tmp_path, args)                       # a rerun needs --resume

    fits = st.Spy(real, lambda prep, name, run_args, rep=0, store=None: (name, rep, prep.rotation))
    env = st.run_main(world, tmp_path, args + ["--resume"], [(train_gnn, "fit_one", fits)])
    assert len(fits.calls) == N_FITS - 16                         # only the fits not done before
    cfg = push_io.read_config(out)
    assert cfg["finished"] is True and len(cfg["resumes"]) == 1
    assert compare_runs(spied(0, 0).out, out) == []                # config.json keeps the first args
    assert set(push_io.read_fits(out / "inner_fits.csv").attempts) == {1}
    assert st.check_lines(env.stdout, ("start", "resume", "mapped", "fit", "done")) == []

    # A resume with other args stops before any data is loaded.
    with pytest.raises(SystemExit, match="differ from the stopped run"):
        st.run_main(world, tmp_path, st.argv(0, 0, shared=shared_list.path, extra=["--resume", "--epochs", "3"]))


def test_a_resume_may_halve_the_eval_batch(world, shared_list, tmp_path):
    """push_queue's exit-6 retry: the stopped run is resumed in place with half the eval batch.
    The eval batch is a resource setting, so the configs and their ids stay; each fit row keeps
    the eval batch it ran with, and config.json records the change."""
    import push_io
    import train_gnn

    real, calls = train_gnn.fit_one, []

    def crash_on_2nd(prep, name, run_args, rep=0, store=None):
        """Fit as usual, but stop the process at the 2nd fit."""
        calls.append(name)
        if len(calls) == 2:
            raise RuntimeError("simulated crash")
        return real(prep, name, run_args, rep=rep, store=store)

    args = st.argv(0, 0, models=("mlp", "gcn"), rotations=(0,), reps=(0,), shared=shared_list.path)
    with pytest.raises(RuntimeError, match="simulated crash"):
        st.run_main(world, tmp_path, args, [(train_gnn, "fit_one", crash_on_2nd)])
    out = tmp_path / "results" / "dev_lk_push" / "runs" / "xx_t"
    before = (out / "configs.csv").read_bytes()
    st.run_main(world, tmp_path, args + ["--resume", "--eval-batch", "256"])
    assert (out / "configs.csv").read_bytes() == before                    # the same configs and ids
    F = push_io.read_fits(out / "inner_fits.csv")
    assert list(zip(F.model, F.eval_batch, F.status)) == [("mlp", 512, "ok"), ("gcn", 256, "ok")]
    cfg = push_io.read_config(out)
    assert cfg["finished"] and cfg["args"]["eval_batch"] == 512 and cfg["resumes"][0]["eval_batch"] == 256


# ---------------------------------------------------------------------------------------------
# 7. Smoke


def test_smoke_writes_time_and_memory_only(world, shared_list, tmp_path):
    """--smoke: one unit, rep 0, every epoch (patience = epochs, also over @patience), no target,
    smoke.csv with the allow-listed columns, an OOM recorded as exit 5, no score printed."""
    import push_io
    import train_gnn

    real = train_gnn.fit_one
    prep = st.Spy(train_gnn.prepare_fold, lambda X, cpg, tr, va, targets, *a, **k: sorted(targets))
    names = []

    def fit_or_oom(prep_, name, run_args, rep=0, store=None):
        """Fit, except that gcn_rewired runs out of GPU memory."""
        names.append((name, rep))
        if name.startswith("gcn_rewired"):
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return real(prep_, name, run_args, rep=rep, store=store)

    models = ("enet", "mlp", "gcn@patience=1", "gcn_rewired", "enet+mlp@res_patience=1")
    args = st.argv(1, 3, mode="--smoke", stage=None, models=models, reps=(1, 2), shared=shared_list.path,
                   extra=["--epochs", "3", "--patience", "1"])
    env = st.run_main(world, tmp_path, args, [(train_gnn, "prepare_fold", prep), (train_gnn, "fit_one", fit_or_oom)])
    out = st.run_folder(env, "smoke")
    assert set(st.read_tree(out)) == {"config.json", "smoke.csv"}            # no predictions, no rows
    assert prep.calls == [[]]                                                # one unit, no target at all
    S = pd.read_csv(out / "smoke.csv")
    assert set(S.columns) <= set(push_io.SMOKE_COLUMNS) | set(push_io.SMOKE_OPTIONAL)
    assert set(push_io.SMOKE_COLUMNS) <= set(S.columns)
    assert list(S.model) == list(models) and {rep for _, rep in names} == {0}
    nn = S[S.model.isin(["mlp", "gcn@patience=1", "enet+mlp@res_patience=1"])]
    assert (nn.epochs_run == 3).all() and (nn.sec_per_epoch > 0).all()        # patience = epochs: all run
    assert ("gcn@patience=1,patience=3", 0) in names and ("enet+mlp@res_patience=1,res_patience=3", 0) in names
    assert S.set_index("model").exit_code.to_dict() == {m: (5 if m == "gcn_rewired" else 0) for m in models}
    assert S.loc[S.model == "gcn@patience=1", "n_edges"].iloc[0] > 0 and (S.ram_peak_gb > 0).all()
    cfg = push_io.read_config(out)
    assert cfg["mode"] == "smoke" and cfg["stage"] == "smoke" and cfg["finished"] is True
    assert cfg["args"]["val_only"] is True and cfg["args"]["rotations"] == [0] and cfg["args"]["reps"] == [0]
    assert "mae" not in env.stdout.lower() and st.check_lines(env.stdout, ("start", "mapped", "smoke_fit",
                                                                             "done")) == []
    assert not st.DENY.search(env.stderr)


# ---------------------------------------------------------------------------------------------
# Failed fits (amendment 8), the GPU memory cap (amendment 9), config_ids (amendment 5)


def test_failed_fits_get_a_status_row_and_the_run_goes_on(world, shared_list, tmp_path):
    """Amendment 8: an OOM, a non-finite prediction, a rewiring failure or an eval OOM ends one
    fit (a failed preparation ends its fits); each gets its status row, and the run goes on."""
    import push_io
    import train_gnn

    real_fit, real_prep = train_gnn.fit_one, train_gnn.prepare_fold
    fail = {("gcn_er", 0, 0): torch.OutOfMemoryError("CUDA out of memory (simulated)"),
            ("mlp", 1, 0): FloatingPointError("mlp: non-finite predictions (simulated)"),
            ("gcn_rewired", 0, 2): nx.NetworkXAlgorithmError("rewiring failed (simulated)"),
            ("gcn", 1, 2): train_gnn.EvalOutOfMemoryError("eval OOM (simulated)")}

    def fit(prep, name, run_args, rep=0, store=None):
        """Fit, or raise the planned failure of this (model, rep, rotation)."""
        if (name, rep, prep.rotation) in fail:
            raise fail[(name, rep, prep.rotation)]
        return real_fit(prep, name, run_args, rep=rep, store=store)

    def prep(*args, **kwargs):
        """Prepare, except that rotation 1 runs out of GPU memory (every fit there fails)."""
        if kwargs.get("rotation") == 1:
            raise torch.OutOfMemoryError("CUDA out of memory in prepare_fold (simulated)")
        return real_prep(*args, **kwargs)

    # Each call records the exception being handled: a failed fit's tensors can be freed only
    # after its except block (the traceback holds them), so every call must see None.
    freed = st.Spy(train_gnn.free_gpu_memory, lambda device: sys.exc_info()[1])
    with pytest.raises(SystemExit) as e:                              # the eval OOM: exit 6 at the end
        st.run_main(world, tmp_path, st.argv(0, 0, shared=shared_list.path),
                    [(train_gnn, "fit_one", fit), (train_gnn, "prepare_fold", prep),
                     (train_gnn, "free_gpu_memory", freed)])
    assert e.value.code == train_gnn.EXIT_EVAL_OOM
    env, stdout = e.value.env, e.value.captured[0]
    out = st.run_folder(env)
    F = push_io.read_fits(out / "inner_fits.csv")
    assert len(F) == N_FITS and push_io.read_config(out)["finished"] is True
    status = {(m, int(rep), int(r)): s for m, rep, r, s in zip(F.model, F.rep, F.rotation, F.status)}
    want = {k: "ok" for k in status}
    want.update({k: "exit_5" for k in status if k[2] == 1})
    want.update({("gcn_er", 0, 0): "exit_5", ("mlp", 1, 0): "exit_3", ("gcn_rewired", 0, 2): "exit_4",
                 ("gcn", 1, 2): "exit_6"})
    assert status == want
    bad = F[F.status != "ok"]
    assert bad.val_mae_cohort.isna().all() and set(bad.error) == {"OutOfMemoryError", "FloatingPointError",
                                                                  "NetworkXAlgorithmError", "EvalOutOfMemoryError"}
    # before each of the 2 x 14 fits, after the 4 failed fits, the failed prep and the 2 good preps
    assert len(freed.calls) == 2 * 2 * len(st.MODELS) + 4 + 1 + 2
    assert all(e is None for e in freed.calls)
    pred = pd.read_csv(out / "inner" / "s0_f0_r0.csv.gz", dtype={"config_id": str})
    assert len(pred.groupby(["config_id", "arm", "rep"])) == 2 * len(st.MODELS) - 2   # failed fits have none
    assert not (out / "inner" / "s0_f0_r1.csv.gz").exists() and (out / "rows" / "s0_f0_r1.csv").exists()
    assert st.check_lines(stdout, ("start", "mapped", "fit", "failed", "done", "eval_oom")) == []
    with st.at_results(env.results):
        assert len(push_io.done_keys(out)) == N_FITS               # a resume would not refit them,
        assert push_io.done_keys(out, retry_eval_batch=256) == push_io.done_keys(out) - {   # but the eval OOM
            k for k, s in zip(map(push_io.fit_key, F.to_dict("records")), F.status) if s == "exit_6"}


def test_an_eval_oom_fit_is_refit_by_a_resume_with_a_smaller_eval_batch(world, shared_list, tmp_path):
    """Robustness review: a fit that runs out of GPU memory while predicting gets exit_6, the run
    goes on and then ends with exit 6, so push_queue resumes it with half the eval batch; that
    resume refits only the exit_6 fit, which is then ok (C10 needs all 30 fits of a config)."""
    import push_io
    import push_queue
    import train_gnn

    real = train_gnn.fit_one

    def eval_oom(prep, name, run_args, rep=0, store=None):
        """The GCN at rotation 0 runs out of GPU memory while predicting at eval batch 512."""
        if name == "gcn" and prep.rotation == 0 and run_args.eval_batch == 512:
            raise train_gnn.EvalOutOfMemoryError("CUDA out of memory while predicting (simulated)")
        return real(prep, name, run_args, rep=rep, store=store)

    args = st.argv(0, 0, models=("mlp", "gcn", "gcn_rewired"), rotations=(0,), reps=(0,), shared=shared_list.path)
    with pytest.raises(SystemExit) as e:
        st.run_main(world, tmp_path, args, [(train_gnn, "fit_one", eval_oom)])
    assert e.value.code == 6 and st.check_lines(e.value.captured[0], ("start", "mapped", "fit", "failed", "done",
                                                                       "eval_oom")) == []
    out = tmp_path / "results" / "dev_lk_push" / "runs" / "xx_t"
    F = push_io.read_fits(out / "inner_fits.csv")
    assert list(zip(F.model, F.status)) == [("mlp", "ok"), ("gcn", "exit_6"), ("gcn_rewired", "ok")]
    assert push_io.read_config(out)["finished"] is True
    retry, _, nxt = push_queue.retry_decision("train_gnn", ["src/train_gnn.py", *args], e.value.code, 0)
    assert retry and push_queue.get_opt(nxt, "--eval-batch") == "256" and "--resume" in nxt
    fits = st.Spy(eval_oom, lambda prep, name, run_args, rep=0, store=None: name)
    env = st.run_main(world, tmp_path, nxt[1:], [(train_gnn, "fit_one", fits)])
    assert fits.calls == ["gcn"]                                       # only the failed fit
    F = push_io.read_fits(out / "inner_fits.csv")
    assert list(zip(F.model, F.status, F.eval_batch)) == [("mlp", "ok", 512), ("gcn", "exit_6", 512),
                                                          ("gcn_rewired", "ok", 512), ("gcn", "ok", 256)]
    assert st.check_lines(env.stdout, ("start", "resume", "mapped", "fit", "done")) == []
    with st.at_results(env.results):
        assert len(push_io.done_keys(out)) == 3 and push_io.eval_oom_keys(out, 256) == set()
        assert len(push_io.load_inner([out])) == 3 * len(pd.read_csv(out / "rows" / "s0_f0_r0.csv"))


def test_a_failed_control_graph_fails_only_its_own_fits(world, shared_list, tmp_path):
    """Robustness review: when the degree-preserving rewiring of rep 1's control fails, only the
    rewired arm's rep-1 fit fails (exit_4); the real arm, the other controls, the MLP, the
    ElasticNet and the enet+ correction of rep 1 run, and the failed build is not repeated for
    each model."""
    import push_io
    import train_gnn

    rep0 = {train_gnn.graph_seed(0, 0, 0, r) for r in range(3)}
    real, seeds = train_gnn.rewire_degree_preserving, []

    def rewire(edge_index, n, seed=0, *a, **k):
        """The rewiring fails for every graph seed but rep 0's."""
        seeds.append(seed)
        if seed not in rep0:
            raise nx.NetworkXAlgorithmError("Maximum number of swap attempts exceeded (simulated)")
        return real(edge_index, n, seed, *a, **k)

    env = st.run_main(world, tmp_path, st.argv(0, 0, rotations=(0,), reps=(0, 1), shared=shared_list.path, tag="_xx_b"),
                      [(train_gnn, "rewire_degree_preserving", rewire)])
    F = push_io.read_fits(st.run_folder(env, tag="_xx_b") / "inner_fits.csv")
    status = {(m, int(r)): s for m, r, s in zip(F.model, F.rep, F.status)}
    want = {(m, r): "ok" for m in st.MODELS for r in (0, 1)}
    want[("gcn_rewired", 1)] = "exit_4"
    assert status == want
    assert F[F.status == "exit_4"].error.tolist() == ["NetworkXAlgorithmError"]
    assert len(seeds) == 3                                             # rep 0; rep 1 all kinds, then alone
    assert st.check_lines(env.stdout, ("start", "mapped", "fit", "failed", "done")) == []


def test_s1_to_s4_default_to_the_fold_seeds_of_the_nested_test():
    """The 08:02 entry: S1-S4 run on lso_s0 and lso_s1 (as matched_enet's --fold-seeds). The parser
    default (0 1 2) becomes 0 1 in S1-S4; other seeds, smoke and S5 runs keep theirs."""
    import train_gnn

    def seeds(*argv):
        """The fold seeds of a push run after check_push_args."""
        args = train_gnn.build_parser().parse_args([*argv, "--family", "G1", "--out-tag", "_xx_t"])
        train_gnn.check_push_args(args)
        return args.seeds

    assert seeds("--val-only", "--stage", "S2") == [0, 1] == list(train_gnn.INNER_SEEDS)
    assert seeds("--val-only", "--stage", "S4", "--seeds", "1") == [1]
    assert seeds("--smoke") == [0]
    assert seeds("--outer-after-f2", "--seeds", "0", "1", "2", "3") == [0, 1, 2, 3]       # the frozen R*: lso_s0-s9
    assert train_gnn.build_parser().parse_args([]).seeds == [0, 1, 2]                    # pilot runs keep theirs


def test_gpu_mem_fraction_is_applied_in_push_mode(world, shared_list, tmp_path, monkeypatch):
    """main() sets the cap before it enters the push code; the cap is memory only, so it does not
    enter config_id."""
    import push_io

    fractions = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, device=None: fractions.append(f))
    with pytest.raises(SystemExit, match="--final does not go"):
        st.run_main(world, tmp_path / "a", st.argv(0, 0, shared=shared_list.path,
                                                   extra=["--device", "cuda", "--gpu-mem-fraction", "0.75", "--final"]))
    assert fractions == [0.75]
    monkeypatch.undo()
    a = st.run_main(world, tmp_path / "b", st.argv(0, 0, models=("enet", "mlp"), rotations=(0,), reps=(0,),
                                                   shared=shared_list.path, extra=["--gpu-mem-fraction", "0.5"]))
    b = st.run_main(world, tmp_path / "c", st.argv(0, 0, models=("enet", "mlp"), rotations=(0,), reps=(0,),
                                                   shared=shared_list.path))
    assert push_io.read_config(st.run_folder(a))["args"]["gpu_mem_fraction"] == 0.5
    ca, cb = (pd.read_csv(st.run_folder(e) / "configs.csv", dtype=str) for e in (a, b))
    assert list(ca.config_id) == list(cb.config_id)


def ids_for(models, extra=(), shared="abc") -> dict:
    """{model: config_id} that a push run with these flags gives (no data needed)."""
    import push_io
    import train_gnn

    args = train_gnn.build_parser().parse_args(["--val-only", "--models", *models, *extra])
    return {m: push_io.config_id(train_gnn.push_settings(m, args, shared)) for m in models}


def test_config_ids_hold_only_the_knobs_that_act_on_each_model(monkeypatch):
    """Amendment 5 and interface note 1: a run-level flag changes the config_id of exactly the
    models it acts on; labels, units and hardware flags change none."""
    import train_gnn

    models = ("mlp", "gcn", "gcn_rewired", "enet", "enet+mlp", "lgbm")
    base = ids_for(models)
    assert base["gcn"] == base["gcn_rewired"]                       # arms share their config's id
    assert len({base[m] for m in ("mlp", "gcn", "enet", "enet+mlp", "lgbm")}) == 5

    def changed(extra):
        """The models whose config_id changes with the run-level flags ``extra``."""
        new = ids_for(models, extra)
        return sorted(m for m in models if new[m] != base[m])

    assert changed(["--hidden", "16"]) == ["gcn", "gcn_rewired"]          # GNN layers only
    assert changed(["--heads", "2"]) == []                                # GAT only (not here)
    assert changed(["--lr", "3e-3"]) == ["gcn", "gcn_rewired", "mlp"]     # not the enet+ correction
    assert changed(["--res-lr", "3e-3"]) == ["enet+mlp"]
    assert changed(["--epochs", "40"]) == ["enet+mlp", "gcn", "gcn_rewired", "mlp"]
    assert changed(["--eval-batch", "128"]) == []                        # a resource setting, like the device
    assert changed(["--lgbm-jobs", "2"]) == ["lgbm"]
    assert changed(["--lgbm-lr", "0.1"]) == ["lgbm"]                       # a LightGBM knob: LightGBM only
    assert changed(["--icc-gammas", "0", "1"]) == []                      # only enet@icc uses them
    assert changed(["--k", "60"]) == sorted(models)
    assert changed(["--max-missing", "0.2"]) == sorted(models)
    assert changed(["--gpu-mem-fraction", "0.5", "--device", "cpu", "--seeds", "4", "--reps", "2",
                    "--family", "G3", "--stage", "S4", "--out-tag", "_xx_other"]) == []
    assert ids_for(["mlp"], shared="other")["mlp"] != base["mlp"]          # the shared list changes the rows
    assert ids_for(["mlp@lr=0.003"])["mlp@lr=0.003"] == ids_for(["mlp"], ["--lr", "0.003"])["mlp"]

    # Interface note 1: "--rank 4 --models mlp gcn" and "--lgbm-lr 0.1 --models mlp lgbm" keep the
    # MLP's id (knob_applies decides which knobs enter a model's settings).
    monkeypatch.setattr(train_gnn, "PENDING_KNOBS", {})
    ranked = ids_for(("mlp", "gcn"), ["--rank", "4"])
    assert ranked["mlp"] == base["mlp"] and ranked["gcn"] != base["gcn"]
    boosted = ids_for(("mlp", "lgbm"), ["--lgbm-lr", "0.1"])
    assert boosted["mlp"] == base["mlp"] and boosted["lgbm"] != base["lgbm"]
    for m in ("mlp", "gcn"):                                                  # no foreign knob in the settings
        args = train_gnn.build_parser().parse_args(["--val-only", "--models", m, "--rank", "4", "--lgbm-lr", "0.1"])
        keys = set(train_gnn.push_settings(m, args, "abc")) & set(train_gnn.KNOB_SCOPE)
        residual, arch, _ = train_gnn.parse_model(m)
        assert all(train_gnn.knob_applies(k, residual, arch) for k in keys), m


def test_the_push_crossfit_replaces_the_pilot_call_only_in_push_mode(world, monkeypatch):
    """prepare_fold's one changed line: pilot and --final runs keep make_folds; push runs call
    push_rotations.crossfit_parts, which equals make_folds wherever the 1.25 bound can hold."""
    import train_gnn
    from push_rotations import crossfit_parts
    from splits import make_folds

    calls = []
    monkeypatch.setattr(train_gnn, "push_crossfit", lambda *a: calls.append(a) or crossfit_parts(*a))
    cohorts = world["samples"].DatasetID.to_numpy()
    seed, fold = 1, 2                                   # unequal, so a swap of the two would show
    u = st.unit_rows(world, seed, fold, 1)
    X = world["X"]
    for push in (False, True):
        args = train_gnn.build_parser().parse_args(["--models", "enet", "--k", "40", "--device", "cpu"]
                                                   + (["--val-only"] if push else []))
        with st.golden_c0.one_thread():
            prep = train_gnn.prepare_fold(X, world["cpgs"], u.tr, u.va, {}, "lso", cohorts, world["donors"],
                                          world["samples"].Age.to_numpy(), seed, fold, args)
        assert len(calls) == int(push)
        pilot = make_folds("lso", cohorts[u.tr], world["donors"][u.tr], 5, seed=3000 + 1000 * seed + fold)
        assert np.array_equal(prep.crossfit, pilot)
    assert calls[0][3:] == (seed, fold)


# ---------------------------------------------------------------------------------------------
# Per-model k and --fold-models


def test_each_distinct_k_gets_its_own_preparation(world, shared_list, tmp_path):
    """Models with another @k share a preparation only with the models of the same k, and that
    preparation builds only the graphs of its own models."""
    import push_io
    import train_gnn

    prep = st.Spy(train_gnn.prepare_fold, lambda *a, **k: (k["k"], k["rotation"], list(a[11].models)))
    models = ("enet@k=30", "mlp", "gcn@k=30", "gcn_rewired")
    env = st.run_main(world, tmp_path, st.argv(0, 0, models=models, rotations=(0, 2), reps=(0,),
                                               shared=shared_list.path), [(train_gnn, "prepare_fold", prep)])
    assert prep.calls == [(30, 0, ["enet@k=30", "gcn@k=30"]), (40, 0, ["mlp", "gcn_rewired"]),
                          (30, 2, ["enet@k=30", "gcn@k=30"]), (40, 2, ["mlp", "gcn_rewired"])]
    out = st.run_folder(env)
    C = push_io.read_configs(out)
    assert dict(zip(C.model, C.k)) == {"enet@k=30": 30, "mlp": 40, "gcn@k=30": 30, "gcn_rewired": 40}
    F = push_io.read_fits(out / "inner_fits.csv")
    assert dict(zip(F.model, F.k)) == {"enet@k=30": 30, "mlp": 40, "gcn@k=30": 30, "gcn_rewired": 40}
    assert set(F.models_sharing_prep) == {2} and set(F.status) == {"ok"}
    assert C.config_id[C.model == "gcn@k=30"].iloc[0] != C.config_id[C.model == "gcn_rewired"].iloc[0]


def test_fold_models_choose_the_models_of_each_unit(world, shared_list, tmp_path):
    """--fold-models (S4 reps of per-fold winners): each (fold seed, fold) fits only its own rows'
    models; a unit without rows is skipped; a row outside --seeds x --folds is refused."""
    import push_io
    import train_gnn

    fm = tmp_path / "fold_models.csv"
    pd.DataFrame({"fold_seed": [0, 1, 1], "fold": [0, 3, 3], "model": ["enet", "mlp", "gcn"]}).to_csv(fm, index=False)
    prep = st.Spy(train_gnn.prepare_fold, lambda *a, **k: (a[9], a[10], list(a[11].models)))
    args = st.argv(0, 0, models=None, rotations=(0,), reps=(0,), shared=shared_list.path,
                   extra=["--seeds", "0", "1", "--folds", "0", "3", "--fold-models", str(fm)])
    env = st.run_main(world, tmp_path / "a", args, [(train_gnn, "prepare_fold", prep)])
    assert prep.calls == [(0, 0, ["enet"]), (1, 3, ["mlp", "gcn"])]
    out = st.run_folder(env)
    assert sorted(p.name for p in (out / "inner").iterdir()) == ["s0_f0_r0.csv.gz", "s1_f3_r0.csv.gz"]
    C = push_io.read_configs(out)
    assert dict(zip(C.model, C.fold_units)) == {"enet": "[[0,0]]", "mlp": "[[1,3]]", "gcn": "[[1,3]]"}
    cfg = push_io.read_config(out)
    assert cfg["args"]["models"] == ["enet", "mlp", "gcn"] and cfg["fold_models_sha256"]
    bad = st.argv(0, 0, models=None, rotations=(0,), reps=(0,), shared=shared_list.path,
                  extra=["--seeds", "0", "--folds", "0", "--fold-models", str(fm)])
    with pytest.raises(SystemExit, match="outside --seeds") as e:
        st.run_main(world, tmp_path / "b", bad)
    assert e.value.env.loads == []
