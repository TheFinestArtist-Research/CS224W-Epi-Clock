"""Tests for the matched ElasticNet of the GNN push (src/matched_enet.py; S0 component C8).

What they show, all on synthetic data on the CPU (the golden toy world of tests/golden_c0.py:
15 cohorts x 16 samples, 300 CpGs, X read as a memory map as in real runs):

* Matched pipeline (spec C8, amendment 14): the screen and the designs equal train_gnn's
  ``prepare_fold`` bit for bit; with fit_enet's rule, the alpha index equals fit_enet's and the va
  predictions equal ``base["va"]`` within 1e-4 years (a 1-column solve is not bitwise equal to
  fit_enet's 6-column one); with the push's rule, the path at fit_enet's alpha is the same.
* Selection (amendment 11): alpha by pooled va MAE in years; ``val_mae_cohort_xsel`` equals a hand
  computation; the cohort halves are fixed by the labels.
* Sealed contract: spies on this module's own readers show that no outer-test row and no shared
  row reaches a reader, and that the tr rows are those of push_rotations (C2); with X and the ages
  of the test fold and of the shared rows poisoned (amendment 13), every output is bitwise equal;
  the outputs pass the C3 guards, hold only va rows and no metric column, and every console line
  is on an allow list.
* Per-fit failures (amendment 8), resume, smoke (time and memory only), the S5 gate and the S5
  refit (its va predictions equal the sealed rotation-0 fit, bitwise), config_id rules and the
  GPU memory cap (amendment 9).

Run from the repo root (hide the GPU)::

    python -m pytest tests/test_matched_enet.py -q
"""

import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import freeze_toy  # noqa: E402
import golden_c0  # noqa: E402
import matched_enet as me  # noqa: E402
import push_grid  # noqa: E402
import push_io  # noqa: E402
import push_registry  # noqa: E402
import push_rotations  # noqa: E402
from data import horvath_inverse, horvath_transform  # noqa: E402
from push_rotations import ROTATIONS, drop_mask, hold_groups, outer_split, rotation_rows  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:The given NumPy array is not writable")

FAKE_GIT = {"commit": "c" * 40, "clean": True, "diff_sha256": "0" * 64}
TAG = "_xx_t"
GRID = [(k, l1) for k in (20, 40) for l1 in (0.5, 0.9)]          # toy grid: 4 configs
TIME_COLUMNS = ("time_s", "prep_s", "gpu_min", "finished_at")
# Every console line of a run must match one of these (critique 18: an allow list, not a deny list).
ALLOWED_LINES = (
    r"matched_enet: mapped X \(\d+, \d+\) \(CPU; compute on cpu\) in \d+s; \d+ configs, \d+ units, \d+ shared "
    r"samples left out -> results/dev_lk_push/(runs|outer|smoke)/[a-z0-9_]+",
    r"s\d+ f\d+ r\d+ rep0 menet@\S+ inner MAE \d+\.\d\d \(cohort-mean \d+\.\d\d\), alpha \d+, \d+ s, \d+\.\d GB",
    r"s\d+ f\d+ r\d+ rep0 menet@\S+ done, alpha \d+, \d+ s, \d+\.\d GB",
    r"s\d+ f\d+ r\d+ rep0 menet@\S+ failed \(exit_[35]: \w+\), recorded; going on",
    r"smoke s\d+ f\d+ r\d+ rep0 menet@\S+ k \d+, prep_s [\d.]+, time_s [\d.]+, gpu_peak_reserved_gb [\d.]+, "
    r"ram_peak_gb [\d.]+, exit_code 0",
    r"resume: \d+ fits already done",
    r"done in \d+\.\d min",
)


def model(k, l1, max_iter=2000, n_alphas=40) -> str:
    """The grid name of a toy config."""
    return f"menet@k={k},l1_ratio={l1},max_iter={max_iter},n_alphas={n_alphas}"


@pytest.fixture(scope="module")
def world():
    """The golden toy world (tests/golden_c0.py)."""
    return golden_c0.toy_world()


def shared_ids(world) -> list[str]:
    """The toy shared list: a whole cohort (GSE90004) and half of another (GSE90009)."""
    s = world["samples"]
    return sorted(s.index[s.DatasetID == "GSE90004"]) + sorted(s.index[s.DatasetID == "GSE90009"][:8])


def write_list(path: Path, ids) -> Path:
    """A shared list with its manifest, as push_shared.load_shared_ids reads it."""
    data = pd.DataFrame({"SampleID": list(ids)}).to_csv(index=False, lineterminator="\n").encode()
    path.write_bytes(data)
    path.with_suffix(".json").write_text(json.dumps({"list_sha256": hashlib.sha256(data).hexdigest(),
                                                     "n": len(ids)}))
    return path


def write_grid(folder: Path, rows, provisional=False) -> Path:
    """A toy enet grid (push_grid's format and manifest)."""
    folder.mkdir(parents=True, exist_ok=True)
    cfgs = [push_grid.Config("enet", "menet", False, "none",
                             {"k": k, "l1_ratio": l1, "max_iter": 2000, "n_alphas": 40}) for k, l1 in rows]
    data = push_grid.grid_frame(cfgs).to_csv(index=False, lineterminator="\n").encode()
    (folder / "enet.csv").write_bytes(data)
    (folder / "manifest.json").write_text(json.dumps({"provisional": provisional, "grid_seed": 0,
                                                      "files": {"enet.csv": hashlib.sha256(data).hexdigest()}}))
    return folder / "enet.csv"


@pytest.fixture
def env(tmp_path, monkeypatch, world):
    """A temporary results folder with the toy folds, the toy matrix behind load_common_matrix, a
    toy shared list and grid, and a fake git state (push_io's test seam)."""
    results = tmp_path / "results"
    (results / "splits").mkdir(parents=True)
    world["folds"].to_csv(results / "splits" / "outer_folds.csv", lineterminator="\n")
    state = {"X": world["X"], "samples": world["samples"], "loads": 0, "git": dict(FAKE_GIT)}

    def load_common_matrix(mmap=False):
        """The current toy matrix (saved as .npy, opened as a memory map) and its meta rows."""
        state["loads"] += 1
        path = tmp_path / f"X_{state['loads']}.npy"
        np.save(path, state["X"])
        return np.load(path, mmap_mode="r"), list(world["cpgs"]), state["samples"].copy()

    donors = pd.Series(world["donors"], index=world["samples"].index)
    monkeypatch.setattr(me, "RESULTS_DIR", results)
    monkeypatch.setattr(push_io, "RESULTS_DIR", results)
    monkeypatch.setattr(me, "load_common_matrix", load_common_matrix)
    monkeypatch.setattr(me, "study_groups", lambda meta: meta["DatasetID"].to_numpy())
    monkeypatch.setattr(me, "donor_ids", lambda meta: donors.reindex(meta.index).to_numpy())
    monkeypatch.setattr(push_io, "git_state", lambda repo=None: dict(state["git"]))
    shared = write_list(tmp_path / "shared.csv", shared_ids(world))
    grid = write_grid(tmp_path / "grids", GRID)
    return SimpleNamespace(tmp=tmp_path, results=results, root=results / "dev_lk_push", state=state,
                           shared=shared, grid=grid, world=world)


def argv(env, *extra, tag=TAG, folds=("0",), seeds=("0",), grid=True, stage="S1"):
    """The argv of a toy run (sealed inner fits by default)."""
    out = ["--fold-seeds", *seeds, "--folds", *folds, "--out-tag", tag, "--shared-ids", str(env.shared),
           "--device", "cpu"]
    if grid:
        out += ["--grid", str(env.grid)]
    if stage:
        out += ["--stage", stage]
    return out + list(extra)


def run(env, args, capsys=None):
    """matched_enet.main(args) on one PyTorch thread; (stdout, stderr) when capsys is given."""
    with golden_c0.one_thread():
        me.main(list(args))
    if capsys is not None:
        cap = capsys.readouterr()
        return cap.out, cap.err
    return None


def unit_rows(world, s, f, r, shared=None):
    """(tr, va, te) of a unit from push_rotations (C2), with the shared drop."""
    ids = world["samples"].index
    drop = drop_mask(ids, shared if shared is not None else shared_ids(world))
    tr_all, te = outer_split(world["folds"][f"lso_s{s}"].to_numpy(), f)
    hold = hold_groups("lso", world["cohorts"], world["donors"], tr_all, s, f)
    tr, va = rotation_rows(tr_all, hold, r, drop, cohorts=world["cohorts"])
    return tr, va, te


def read_out(out: Path) -> dict:
    """Every file of a run folder: bytes, plus inner_fits.csv as a table."""
    files = {p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}
    return {"files": files, "fits": push_io.read_fits(out / "inner_fits.csv") if (out / "inner_fits.csv").exists()
            else None, "config": push_io.read_config(out)}


def same_outputs(a: dict, b: dict, skip_args=("out_tag", "resume")) -> None:
    """Assert two runs wrote the same outputs: every file bitwise, except the times and labels of
    inner_fits.csv (compared without them) and config.json (its args, without labels)."""
    assert set(a["files"]) == set(b["files"])
    for name in a["files"]:
        if name in ("inner_fits.csv", "config.json"):
            continue
        assert a["files"][name] == b["files"][name], name
    drop = [c for c in TIME_COLUMNS + ("run_tag",) if c in a["fits"].columns]
    pd.testing.assert_frame_equal(a["fits"].drop(columns=drop), b["fits"].drop(columns=drop))
    args_a = {k: v for k, v in a["config"]["args"].items() if k not in skip_args}
    args_b = {k: v for k, v in b["config"]["args"].items() if k not in skip_args}
    assert args_a == args_b


def pred_table(path: Path) -> pd.DataFrame:
    """A predictions file as strings (the exact written text)."""
    with gzip.open(path, "rt") as fh:
        return pd.read_csv(fh, dtype=str, keep_default_na=False)


# ---------------------------------------------------------------------------------------------
# The matched pipeline


@pytest.mark.parametrize("s,f,r", [(0, 0, 0), (1, 3, 2)])
def test_screen_design_and_fit_match_train_gnn(world, s, f, r):
    """Amendment 14: same CpGs and designs as prepare_fold (bitwise); fit_enet's rule gives its
    alpha index and its va predictions within 1e-4 years; the push's rule uses the same path."""
    import train_gnn

    X, age = world["X"], world["samples"].Age.to_numpy(dtype=np.float64)
    tr, va, te = unit_rows(world, s, f, r)
    args = train_gnn.build_parser().parse_args(["--models", "enet", "--k", "40", "--device", "cpu"])
    with golden_c0.one_thread():
        prep = train_gnn.prepare_fold(X, world["cpgs"], tr, va, {}, "lso", world["cohorts"], world["donors"], age,
                                      s, f, args, k=40, rotation=r)
        cols_of, fill = me.screen(X, tr, horvath_transform(age[tr]), [40], 0.10, "cpu")
        A_tr, A_va = me.design(X, tr, cols_of[40], fill, "cpu", va)
        settings = {"k": 40, "l1_ratio": 0.5, "max_iter": 2000, "n_alphas": 40}
        fit_mse, pred_mse = me.fit_config(A_tr, horvath_transform(age[tr]), A_va, age[va], world["cohorts"][va],
                                          settings, rule="mse")
        fit_mae, pred_mae = me.fit_config(A_tr, horvath_transform(age[tr]), A_va, age[va], world["cohorts"][va],
                                          settings, rule="mae")
        path = me.solve_path(A_tr, horvath_transform(age[tr]), 0.5, 40, 2000)
    assert np.array_equal(cols_of[40], prep.cols)
    assert A_tr.dtype == prep.A_tr.dtype and torch.equal(A_tr, prep.A_tr) and torch.equal(A_va, prep.A_va)
    base_va = horvath_inverse(prep.base["va"])
    b = prep.enet_info["best_alpha_index"]
    assert fit_mse["info"]["alpha_index"] == b
    assert np.abs(pred_mse - base_va).max() < 1e-4
    at_b = horvath_inverse((A_va @ path["coefs"][b] + path["icepts"][b]).numpy())
    assert np.abs(at_b - base_va).max() < 1e-4                     # the path is fit_enet's path
    errs = [np.abs(horvath_inverse((A_va @ path["coefs"][i] + path["icepts"][i]).numpy()) - age[va]).mean()
            for i in range(40)]
    assert fit_mae["info"]["alpha_index"] == int(np.argmin(errs))  # pooled va MAE in years
    assert np.abs(pred_mae - age[va]).mean() == pytest.approx(min(errs), abs=1e-5)   # float32 matmul order
    assert fit_mae["info"]["converged"] and fit_mae["info"]["n_nonzero"] > 0


def test_alpha_rule_and_xsel_by_hand():
    """Amendment 11: MAE in years picks the alpha (ties: the larger alpha); the cohort halves and
    val_mae_cohort_xsel equal a hand computation; fewer than 2 cohorts gives NaN."""
    age = np.array([10.0, 20.0, 30.0])
    pred = np.stack([age + [0.0, 0.0, 3.0], age + [1.1, -1.1, 1.1], age + [1.1, -1.1, 1.1]], axis=1)
    t = torch.as_tensor(pred, dtype=torch.float32)
    y = torch.as_tensor(age, dtype=torch.float32)
    assert me.pick(me.selection_loss(t, y, pred, age, "mae")) == 0      # MAE 1.0 < 1.1
    assert me.pick(me.selection_loss(t, y, pred, age, "mse")) == 1      # MSE 3.0 > 1.21; tie 1 vs 2 -> 1
    with pytest.raises(ValueError, match="alpha rule"):
        me.selection_loss(t, y, pred, age, "r2")
    nan = pred.copy()
    nan[0, 0] = np.nan
    assert me.pick(me.selection_loss(torch.as_tensor(nan), y, nan, age, "mae")) == 1   # never a NaN alpha

    cohorts = np.array(["a"] * 5 + ["b"] * 3 + ["c"] * 3 + ["d"])
    half = me.cohort_halves(cohorts)
    want = {"a": 0, "b": 1, "c": 0, "d": 1}       # by size, largest first (ties by name), dealt in turn
    assert half.tolist() == [want[c] for c in cohorts]
    assert me.cohort_halves(np.array(["a", "a"])) is None

    rng = np.random.default_rng(0)
    age = rng.uniform(5, 80, len(cohorts))
    pred = age[:, None] + rng.normal(0, 3, (len(cohorts), 6))
    t, y = torch.as_tensor(pred), torch.as_tensor(age)
    hand = []
    for h in (0, 1):
        own, other = half == h, half != h
        chosen = int(np.argmin(np.abs(pred[own] - age[own, None]).mean(axis=0)))
        for c in sorted(set(cohorts[other])):
            rows = other & (cohorts == c)
            hand.append(np.abs(pred[rows, chosen] - age[rows]).mean())
    assert me.xsel_cohort_mae(t, y, pred, age, cohorts, "mae") == pytest.approx(np.mean(hand), abs=1e-12)
    assert np.isnan(me.xsel_cohort_mae(t, y, pred, age, np.array(["a"] * len(age)), "mae"))


def test_the_xsel_halves_are_the_networks_halves():
    """Amendment 11 (the same rule and metric): the matched ElasticNet splits the va cohorts into
    the same halves as the MLP and the GNN (train_gnn.cohort_halves), whatever the row order."""
    import train_gnn

    rng = np.random.default_rng(3)
    for sizes in ({"A": 10, "B": 9, "C": 8, "D": 2}, {"A": 100, "B": 60, "C": 50, "D": 10},
                  {f"c{i}": int(n) for i, n in enumerate(rng.integers(1, 40, 9))}):
        cohorts = rng.permutation(np.repeat(list(sizes), list(sizes.values())))
        assert np.array_equal(me.cohort_halves(cohorts), train_gnn.cohort_halves(cohorts)), sizes
    half = me.cohort_halves(np.repeat(["A", "B", "C", "D"], [10, 9, 8, 2]))
    assert half.tolist() == [0] * 10 + [1] * 9 + [0] * 8 + [1] * 2      # before: A 0, B 1, C 1, D 0


def test_model_names_and_config_ids(env):
    """Names are canonical; config_id hashes the grid knobs and the run settings that change a fit,
    not labels, plan or memory flags; the grid, --models and --fold-models agree."""
    assert me.parse_menet(model(20, 0.5)) == {"k": 20, "l1_ratio": 0.5, "max_iter": 2000, "n_alphas": 40}
    assert me.canonical_model(me.parse_menet("menet@n_alphas=40,max_iter=2e3,l1_ratio=0.5,k=20")) == model(20, 0.5)
    for bad in ("enet@k=20", "menet@k=20,l1_ratio=0.5", model(20, 0.5) + ",lr=0.1", model(0, 0.5),
                model(20, 1.5), "gcn", model(20.5, 0.5), model(20, 0.5, max_iter=2000.5)):   # no rounding
        with pytest.raises(ValueError):
            me.parse_menet(bad)

    def ids(*extra):
        """config_ids of the toy grid under these flags."""
        a = me.build_parser().parse_args(argv(env, *extra))
        me.check_args(a)
        a.shared_sha256 = "abc"
        return [c["config_id"] for c in me.load_configs(a)]

    base = ids()
    assert len(set(base)) == 4
    for same in (["--gpu-mem-fraction", "0.5"], ["--rotations", "1"], ["--folds", "3"], ["--resume"]):
        assert ids(*same) == base, same
    assert ids("--max-missing", "0.2") != base
    a = me.build_parser().parse_args(argv(env, grid=False) + ["--models", model(40, 0.9), model(20, 0.5)])
    me.check_args(a)
    a.shared_sha256 = "abc"
    assert [c["config_id"] for c in me.load_configs(a)] == [base[3], base[0]]
    a.shared_sha256 = "abd"
    assert [c["config_id"] for c in me.load_configs(a)] != [base[3], base[0]]
    rule = me.ALPHA_RULE
    try:
        me.ALPHA_RULE = "mse"
        assert ids() != base                                          # the alpha rule changes a fit
    finally:
        me.ALPHA_RULE = rule


# ---------------------------------------------------------------------------------------------
# Sealed runs


def test_run_outputs_pass_the_c3_guards(env, capsys):
    """One run: the sealed folder format, va rows from C2, ok fits with the C8 columns, readers."""
    out_txt, err_txt = run(env, argv(env, folds=("0", "3")), capsys)
    out = env.root / "runs" / TAG.lstrip("_")
    assert push_io.unexpected_files(out) == []
    cfg = push_io.read_config(out)
    assert cfg["finished"] and cfg["mode"] == "val_only" and cfg["stage"] == "S1" and cfg["family"] == "enet"
    C = push_io.read_configs(out)
    assert C.model.tolist() == [model(k, l1) for k, l1 in GRID]
    assert set(C.arch) == {"menet"} and set(C.arm) == {"none"} and set(C.reps) == {"[0]"}
    assert set(C.rotations) == {"[0,1,2]"}
    fits = push_io.read_fits(out / "inner_fits.csv")
    assert len(fits) == 4 * 2 * 3 and set(fits.status) == {"ok"} and set(fits.rep) == {0}
    for col in ("alpha", "alpha_index", "at_grid_edge", "converged", "n_nonzero", "time_s", "gpu_peak_alloc_gb",
                "gpu_peak_reserved_gb", "n_train", "prep_s", "gpu_min"):
        assert fits[col].notna().all(), col
    one = fits.n_val_cohorts < 2                     # a va of one cohort cannot be split into halves
    assert one.any() and (~one).any()
    assert fits.val_mae_cohort_xsel[one].isna().all() and fits.val_mae_cohort_xsel[~one].notna().all()
    assert (fits.gpu_peak_alloc_gb == 0.0).all() and set(fits.k) == {20, 40}
    world = env.world
    shared = set(shared_ids(world))
    planned = set()
    for f in (0, 3):
        for r in ROTATIONS:
            tr, va, te = unit_rows(world, 0, f, r)
            unit = push_io.unit_name(0, f, r)
            R = pd.read_csv(out / "rows" / f"{unit}.csv", dtype={"SampleID": str}, float_precision="round_trip")
            assert R.SampleID.tolist() == world["samples"].index[va].tolist()        # C2's va rows
            assert np.array_equal(R.age.to_numpy(), world["samples"].Age.to_numpy()[va])
            P = pred_table(out / "inner" / f"{unit}.csv.gz")
            assert list(P.columns) == list(push_io.PRED_COLUMNS)
            ids = set(P.SampleID)
            assert ids == set(R.SampleID)
            assert not ids & set(world["samples"].index[te]) and not ids & shared
            assert (fits[(fits.fold == f) & (fits.rotation == r)].n_train == len(tr)).all()
            planned |= {(0, f, r, 0, cid, "none") for cid in C.config_id}
    assert push_io.done_keys(out) == planned
    for path in [out / "inner_fits.csv", out / "configs.csv"] + sorted((out / "rows").glob("*.csv")):
        push_io.check_columns(pd.read_csv(path, nrows=0).columns)
    L = push_io.load_inner([out])
    E = push_io.ensemble(L, reps=[0, 1, 2])                    # the matched ElasticNet: rep 0 alone
    assert set(E.n_reps) == {1} and len(E) == len(L)
    S = push_io.inner_scores(E)
    assert set(S.n_rotations) == {3} and len(S) == 4 * 2
    reg = push_registry.collect(env.root)
    assert len(reg) == len(fits) and set(reg.status) == {"ok"}
    # Console: allow-listed lines only, and no word "test" anywhere.
    lines = [x for x in out_txt.splitlines() if x.strip()]
    assert len(lines) == 2 + len(fits)
    for line in lines:
        assert any(re.fullmatch(p, line) for p in ALLOWED_LINES), line
    assert not re.search(r"(?i)test", out_txt + err_txt)


class _Seen:
    """Spies on this module's own reader names (critique 3): they record the rows they get."""

    def __init__(self, monkeypatch):
        self.stats, self.design, self.solve, self.alpha = [], [], [], []
        for name, store in (("nested_feature_stats", self.stats), ("prepare_design", self.design)):
            real = getattr(me, name)

            def spy(X, rows, *a, _real=real, _store=store, **kw):
                """Record the row indices, then call the real reader."""
                _store.append(np.asarray(rows).copy())
                return _real(X, rows, *a, **kw)

            monkeypatch.setattr(me, name, spy)
        real_solve, real_alpha = me.enet_path_multi, me.alpha_path

        def solve(A, y, masks, *a, **kw):
            """Record the number of rows the solver gets."""
            self.solve.append((A.shape[0], len(y), masks.shape))
            return real_solve(A, y, masks, *a, **kw)

        def alpha(A, y, *a, **kw):
            """Record the number of rows the alpha grid gets."""
            self.alpha.append(A.shape[0])
            return real_alpha(A, y, *a, **kw)

        monkeypatch.setattr(me, "enet_path_multi", solve)
        monkeypatch.setattr(me, "alpha_path", alpha)


@pytest.mark.parametrize("s,f", [(0, 0), (1, 3)])
def test_no_test_or_shared_row_reaches_a_reader(env, monkeypatch, s, f):
    """Spies: every reader call gets tr or va rows of a rotation (C2) only; nonzero call counts."""
    seen = _Seen(monkeypatch)
    run(env, argv(env, seeds=(str(s),), folds=(str(f),)))
    world, ids = env.world, env.world["samples"].index
    units = [unit_rows(world, s, f, r) for r in ROTATIONS]
    te = set(ids[units[0][2]])
    shared = set(shared_ids(world))
    assert len(seen.stats) == 3 and len(seen.design) == 3 * 2 * 2 and len(seen.solve) == 3 * 4
    assert len(seen.alpha) == 3 * 4
    for rows, (tr, va, _) in zip(seen.stats, units):
        assert np.array_equal(rows, tr)                                # the screen sees exactly tr
    allowed = [set(np.concatenate([tr, va]).tolist()) for tr, va, _ in units]
    for rows in seen.stats + seen.design:
        got = set(ids[rows])
        assert not got & te and not got & shared
        assert any(set(rows.tolist()) <= a for a in allowed)
    n_tr = {len(tr) for tr, _, _ in units}
    assert all(n in n_tr and m == n and masks == (n, 1) for n, m, masks in seen.solve)
    assert set(seen.alpha) <= n_tr


def test_run_unit_gets_the_ages_only_as_a_sealed_copy(env, monkeypatch):
    """Critique 23 (as in train_gnn): run_unit gets the samples' DatasetID and Platform and a
    sealed copy of the ages (NaN on the outer test fold and the shared rows), never the sample
    table with its ages."""
    seen, real = [], me.run_unit

    def spy(X, meta, age, cohorts, donors, folds, drop, s, f, *a, **k):
        """Record what run_unit gets, then run it."""
        seen.append((list(meta.columns), age.copy(), s, f))
        return real(X, meta, age, cohorts, donors, folds, drop, s, f, *a, **k)

    monkeypatch.setattr(me, "run_unit", spy)
    run(env, argv(env, "--rotations", "0", "1", seeds=("1",), folds=("3",)))
    world = env.world
    shared = drop_mask(world["samples"].index, shared_ids(world))
    assert len(seen) == 2
    for cols, age, s, f in seen:
        _, _, te = unit_rows(world, s, f, 0)
        assert cols == ["DatasetID", "Platform"]
        assert np.isnan(age[te]).all() and np.isnan(age[shared]).all()
        rest = np.ones(len(age), bool)
        rest[te], rest[shared] = False, False
        assert np.array_equal(age[rest], world["samples"]["Age"].to_numpy()[rest])


@pytest.mark.parametrize("s,f", [(0, 0), (1, 3)])
def test_poisoned_test_and_shared_rows_change_nothing(env, s, f):
    """Amendment 13: noise in X and age 999 on the outer test fold and on the shared rows leave
    every output bitwise equal (inner_fits.csv without times and labels)."""
    run(env, argv(env, seeds=(str(s),), folds=(str(f),), tag="_xx_clean"))
    world = env.world
    ids = world["samples"].index
    _, _, te = unit_rows(world, s, f, 0)
    bad = np.zeros(len(ids), bool)
    bad[te] = True
    bad |= drop_mask(ids, shared_ids(world))
    X = world["X"].copy()
    X[bad] = np.random.default_rng(9).uniform(0, 1, (int(bad.sum()), X.shape[1])).astype(np.float32)
    samples = world["samples"].copy()
    samples.loc[bad, "Age"] = 999.0
    env.state["X"], env.state["samples"] = X, samples
    run(env, argv(env, seeds=(str(s),), folds=(str(f),), tag="_xx_poison"))
    a, b = read_out(env.root / "runs" / "xx_clean"), read_out(env.root / "runs" / "xx_poison")
    same_outputs(a, b)
    assert len(a["fits"]) == 12 and set(a["fits"].status) == {"ok"}


def _free_spy(monkeypatch) -> list:
    """Replace free_memory with a spy. It records whether it was called outside an ``except``
    block: inside one, the traceback still holds the failed step's tensors."""
    freed = []
    monkeypatch.setattr(me, "free_memory", lambda device: freed.append(sys.exc_info()[1] is None))
    return freed


def test_failed_fits_are_recorded_and_the_run_goes_on(env, monkeypatch, capsys):
    """Amendment 8: an out-of-memory fit gets exit_5, a non-finite one exit_3; the others are
    written, memory is freed after each failure, the run finishes, and a resume does not refit
    the failed ones."""
    real = me.enet_path_multi
    calls = {"n": 0}

    def flaky(A, y, masks, alphas, l1_ratio, *a, **kw):
        """OOM for k 40, l1 0.9; NaN coefficients for the first k-20, l1-0.5 fit."""
        if A.shape[1] == 40 and l1_ratio == 0.9:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        out = real(A, y, masks, alphas, l1_ratio, *a, **kw)
        if A.shape[1] == 20 and l1_ratio == 0.5:
            calls["n"] += 1
            if calls["n"] == 1:
                return (out[0] * np.nan,) + out[1:]
        return out

    monkeypatch.setattr(me, "enet_path_multi", flaky)
    freed = _free_spy(monkeypatch)
    out_txt, _ = run(env, argv(env), capsys)
    out = env.root / "runs" / TAG.lstrip("_")
    fits = push_io.read_fits(out / "inner_fits.csv")
    C = push_io.read_configs(out).set_index("model")
    oom, nan = C.config_id[model(40, 0.9)], C.config_id[model(20, 0.5)]
    assert (fits[fits.config_id == oom].status == "exit_5").all() and (fits.config_id == oom).sum() == 3
    first_nan = fits[(fits.config_id == nan) & (fits.rotation == 0)]
    assert first_nan.status.tolist() == ["exit_3"]
    assert (fits.status == "ok").sum() == 12 - 4
    assert fits[fits.status != "ok"].val_mae_pooled.isna().all()
    for r in ROTATIONS:
        P = pred_table(out / "inner" / f"{push_io.unit_name(0, 0, r)}.csv.gz")
        assert oom not in set(P.config_id)
        assert (nan in set(P.config_id)) == (r != 0)
    assert push_io.read_config(out)["finished"]
    assert len(freed) == 4 + 3 and all(freed)                       # each failure, then each unit
    assert out_txt.count("failed (exit_5") == 3 and out_txt.count("failed (exit_3") == 1
    monkeypatch.setattr(me, "enet_path_multi", real)
    run(env, argv(env, "--resume"))
    assert len(push_io.read_fits(out / "inner_fits.csv")) == 12           # failed fits are not refit
    reg = push_registry.collect(env.root)
    assert sorted(reg.status.value_counts().items()) == [("exit_3", 1), ("exit_5", 3), ("ok", 8)]


def test_a_failed_screen_or_design_is_recorded_for_its_configs(env, monkeypatch, capsys):
    """Amendment 8 before the fits: an out-of-memory screen gives exit_5 to every config of its
    unit, an out-of-memory design to every config of its k; the other fits run, and memory is
    freed after each failure, outside the except block."""
    real_screen, real_design = me.screen, me.design
    calls = {"screen": 0}

    def screen(*a, **kw):
        """Out of memory in the first unit's screen."""
        calls["screen"] += 1
        if calls["screen"] == 1:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return real_screen(*a, **kw)

    def design(X, rows_fit, cols, *a, **kw):
        """Out of memory in every k-40 design."""
        if len(cols) == 40:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return real_design(X, rows_fit, cols, *a, **kw)

    monkeypatch.setattr(me, "screen", screen)
    monkeypatch.setattr(me, "design", design)
    freed = _free_spy(monkeypatch)
    out_txt, _ = run(env, argv(env), capsys)
    out = env.root / "runs" / TAG.lstrip("_")
    fits = push_io.read_fits(out / "inner_fits.csv")
    assert len(fits) == 12 and push_io.read_config(out)["finished"]
    ok = (fits.rotation != 0) & (fits.k == 20)
    assert (fits.status[ok] == "ok").all() and (fits.status[~ok] == "exit_5").all()
    assert set(fits.error.dropna()) == {"OutOfMemoryError"} and fits.error[~ok].notna().all()
    assert not (out / "inner" / f"{push_io.unit_name(0, 0, 0)}.csv.gz").exists()
    for r in (1, 2):
        P = pred_table(out / "inner" / f"{push_io.unit_name(0, 0, r)}.csv.gz")
        assert set(P.config_id) == set(fits.config_id[ok & (fits.rotation == r)])
    assert len(freed) == 3 + 3 and all(freed)                       # screen r0, design r1 and r2, each unit
    assert out_txt.count("failed (exit_5: OutOfMemoryError)") == 8


def test_resume_equals_an_uninterrupted_run(env, monkeypatch):
    """A run stopped inside its 5th fit and resumed equals one uninterrupted run; a resume with
    other args stops."""
    run(env, argv(env, tag="_xx_full"))
    real = me.fit_config
    n = {"calls": 0}

    def stop_at_5(*a, **kw):
        """Simulate a crash in the 5th fit."""
        n["calls"] += 1
        if n["calls"] == 5:
            raise KeyboardInterrupt("simulated crash")
        return real(*a, **kw)

    monkeypatch.setattr(me, "fit_config", stop_at_5)
    with pytest.raises(KeyboardInterrupt):
        run(env, argv(env, tag="_xx_part"))
    part = env.root / "runs" / "xx_part"
    assert len(push_io.read_fits(part / "inner_fits.csv")) == 4 and not push_io.read_config(part)["finished"]
    monkeypatch.setattr(me, "fit_config", real)
    with pytest.raises(SystemExit, match="args differ"):
        run(env, argv(env, "--resume", "--max-missing", "0.2", tag="_xx_part"))
    run(env, argv(env, "--resume", tag="_xx_part"))
    a, b = read_out(env.root / "runs" / "xx_full"), read_out(part)
    same_outputs(a, b)
    assert set(b["fits"].attempts) == {1} and b["config"]["finished"] and len(b["config"]["resumes"]) == 1
    with pytest.raises(SystemExit, match="already holds outputs"):
        run(env, argv(env, tag="_xx_full"))                       # no --overwrite: a new tag or --resume


def test_smoke_writes_time_and_memory_only(env, capsys):
    """--smoke: one unit, smoke.csv with allowlist columns only, a PROVISIONAL grid is allowed, no
    prediction or score anywhere, no MAE on the console."""
    grid = write_grid(env.tmp / "grids_draft", GRID, provisional=True)
    with pytest.raises(SystemExit, match="PROVISIONAL"):
        run(env, ["--fold-seeds", "0", "--folds", "0", "--grid", str(grid), "--stage", "S1", "--out-tag",
                  "_xx_draft", "--shared-ids", str(env.shared), "--device", "cpu"])
    out_txt, err_txt = run(env, ["--smoke", "--grid", str(grid), "--out-tag", "_xx_smoke", "--shared-ids",
                                 str(env.shared), "--device", "cpu"], capsys)
    out = env.root / "smoke" / "xx_smoke"
    assert push_io.unexpected_files(out) == [] and sorted(p.name for p in out.iterdir()) == ["config.json",
                                                                                           "smoke.csv"]
    S = pd.read_csv(out / "smoke.csv", dtype={"config_id": str})
    assert set(S.columns) <= set(push_io.SMOKE_COLUMNS + push_io.SMOKE_OPTIONAL)
    assert S.model.tolist() == [model(k, l1) for k, l1 in GRID] and set(S.exit_code) == {0}
    assert (S.ram_peak_gb > 0).all() and set(S.arch) == {"menet"} and S.time_s.notna().all()
    cfg = push_io.read_config(out)
    assert cfg["mode"] == "smoke" and cfg["stage"] == "smoke" and cfg["finished"]
    assert not (env.root / "runs" / "xx_smoke").exists()
    assert "MAE" not in out_txt and not re.search(r"(?i)test", out_txt + err_txt)
    for line in filter(str.strip, out_txt.splitlines()):
        assert any(re.fullmatch(p, line) for p in ALLOWED_LINES), line
    reg = push_registry.collect(env.root)
    assert set(reg.status) == {"smoke"} and "val_mae_pooled" not in reg.dropna(axis=1, how="all").columns


def test_smoke_keeps_the_rows_of_the_fits_before_a_crash(env, monkeypatch):
    """smoke.csv is written after every fit (push_io.write_smoke), so a crash in the third fit
    keeps the rows of the first two."""
    grid = write_grid(env.tmp / "grids_draft", GRID, provisional=True)
    real = me.fit_config
    calls = {"n": 0}

    def crash_at_3(*a, **kw):
        """Simulate a crash in the third fit."""
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt("simulated crash")
        return real(*a, **kw)

    monkeypatch.setattr(me, "fit_config", crash_at_3)
    with pytest.raises(KeyboardInterrupt):
        run(env, ["--smoke", "--grid", str(grid), "--out-tag", "_xx_smoke", "--shared-ids", str(env.shared),
                  "--device", "cpu"])
    S = pd.read_csv(env.root / "smoke" / "xx_smoke" / "smoke.csv")
    assert S.model.tolist() == [model(k, l1) for k, l1 in GRID[:2]] and set(S.exit_code) == {0}


# ---------------------------------------------------------------------------------------------
# Refusals and S5


def _never_load(*a, **k):
    """A load_common_matrix that must not be called."""
    raise AssertionError("data loaded")


@pytest.mark.parametrize("extra,match", [
    (["--smoke", "--outer-after-f2"], "exclude each other"),
    (["--outer-after-f2"], "runs only after F2"),
    (["--rotations", "3"], "groups 3-5"),
    (["--rotations", "0", "0"], "each once"),
    (["--family", "G1"], "family"),
    (["--stage", "smoke"], "does not fit"),
    (["--stage", "S5"], "does not fit"),
    (["--smoke", "--resume"], "no --resume"),
    (["--gpu-mem-fraction", "2"], "gpu-mem-fraction"),
    (["--max-missing", "-1"], "max-missing"),
])
def test_incompatible_flags_exit_before_any_data_is_loaded(env, monkeypatch, extra, match):
    monkeypatch.setattr(me, "load_common_matrix", _never_load)
    derived = {"--stage", "--smoke", "--outer-after-f2"} & set(extra)     # the mode gives the stage
    args = argv(env, *extra, stage=None if derived else "S1")
    with pytest.raises(SystemExit, match=match):
        run(env, args)
    assert not (env.root / "runs").exists()


@pytest.mark.parametrize("args", [
    ["--overwrite"], ["--final"], ["--summarize-only"], ["--plot-only"], ["--protocols", "random"],
    ["--models", model(20, 0.5)],                    # --grid and --models together
])
def test_flags_a_sealed_run_does_not_have_are_refused(env, monkeypatch, args):
    """Unknown flags (the pilot's --overwrite, --final, ...) and two config sources: argparse stops."""
    monkeypatch.setattr(me, "load_common_matrix", _never_load)
    with pytest.raises(SystemExit) as e:
        run(env, argv(env, *args))
    assert e.value.code == 2


@pytest.mark.parametrize("models,match", [
    (["gcn"], "fits only menet"), (["menet@k=20,l1_ratio=0.5"], "exactly the settings"),
    ([model(20, 0.5), "menet@l1_ratio=0.5,k=20,max_iter=2000,n_alphas=40"], "listed twice"),
])
def test_bad_model_names_are_refused(env, monkeypatch, models, match):
    monkeypatch.setattr(me, "load_common_matrix", _never_load)
    with pytest.raises(SystemExit, match=match):
        run(env, argv(env, grid=False) + ["--models", *models])
    other = env.tmp / "grids_g1" / "enet.csv"
    other.parent.mkdir()
    cfg = push_grid.Config("enet", "mlp", False, "none",
                           {k: push_grid.DEFAULTS[k] for k in push_grid.applicable_knobs("mlp", False)})
    data = push_grid.grid_frame([cfg]).to_csv(index=False, lineterminator="\n").encode()
    other.write_bytes(data)
    (other.parent / "manifest.json").write_text(json.dumps({"provisional": False, "files": {
        "enet.csv": hashlib.sha256(data).hexdigest()}}))
    with pytest.raises(SystemExit, match="not matched ElasticNet configs"):
        run(env, argv(env, grid=False) + ["--grid", str(other)])


@pytest.mark.parametrize("problem", ["no_manifest", "not_listed", "changed"])
def test_a_grid_that_its_manifest_does_not_vouch_for_is_refused(env, monkeypatch, problem):
    """--grid stops (SystemExit, before any data is loaded or any file is written) when the
    folder has no manifest.json, the manifest does not list the file, or the file changed."""
    monkeypatch.setattr(me, "load_common_matrix", _never_load)
    grid = write_grid(env.tmp / "grids_bad", GRID)
    if problem == "no_manifest":
        (grid.parent / "manifest.json").unlink()
    elif problem == "not_listed":
        grid = grid.rename(grid.with_name("enet_v2.csv"))
    else:
        grid.write_text(grid.read_text() + "\n")
    with pytest.raises(SystemExit, match="--grid"):
        run(env, argv(env, grid=False) + ["--grid", str(grid)])
    assert not (env.root / "runs").exists()


def test_default_shared_list_is_the_committed_one():
    """Without --shared-ids the run reads push_shared's default list (C1), checked by its manifest."""
    import push_shared

    a = me.build_parser().parse_args(["--grid", "g.csv", "--stage", "S1", "--out-tag", TAG])
    assert a.shared_ids == push_shared.DEFAULT_LIST
    if push_shared.DEFAULT_LIST.exists():                     # tracked in git (CI may read it)
        assert len(me.load_shared_ids(a.shared_ids)) == (413 if push_shared.EXPAND_DONORS else 369)


def test_gpu_mem_fraction_caps_only_a_cuda_run(monkeypatch):
    """Amendment 9: the cap is set on a CUDA device with a fraction above 0, never on the CPU."""
    calls = []
    monkeypatch.setattr(me.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(me.torch.cuda, "set_per_process_memory_fraction", lambda x: calls.append(x))
    assert me.apply_gpu_mem_fraction(SimpleNamespace(gpu_mem_fraction=0.4375, device="cuda"))
    assert not me.apply_gpu_mem_fraction(SimpleNamespace(gpu_mem_fraction=0.4375, device="cpu"))
    assert not me.apply_gpu_mem_fraction(SimpleNamespace(gpu_mem_fraction=0.0, device="cuda"))
    assert calls == [0.4375]
    assert me.failure_code(torch.OutOfMemoryError("x")) == 5 and me.failure_code(me.NonFinitePrediction()) == 3
    assert me.failure_code(ValueError()) is None and me.ram_peak_gb() > 0


def test_main_sets_the_gpu_memory_cap_before_loading_data(env, monkeypatch):
    """Amendment 9: main passes --gpu-mem-fraction to the cap before the matrix is loaded."""
    events, real_load = [], me.load_common_matrix

    def load(*a, **kw):
        """Record the data load, then load the toy matrix."""
        events.append("load")
        return real_load(*a, **kw)

    monkeypatch.setattr(me, "apply_gpu_mem_fraction", lambda a: events.append(("cap", a.gpu_mem_fraction)) or False)
    monkeypatch.setattr(me, "load_common_matrix", load)
    run(env, argv(env, "--gpu-mem-fraction", "0.4375", "--rotations", "0", grid=False) + ["--models", model(20, 0.5)])
    assert events == [("cap", 0.4375), "load"]


def winners(env, out: Path, units) -> Path:
    """A toy winners.csv (C10's format, at results/dev_lk_push/selection/) with one menet config
    per (fold seed, fold)."""
    C = push_io.read_configs(out)
    rows = [{"fold_seed": s, "fold": f, "clock": "enet", "config_id": C.config_id[i % len(C)],
             "model": C.model[i % len(C)], "k": int(C.k[i % len(C)]), "gate_fallback": False, "status": "ok"}
            for i, (s, f) in enumerate(units)]
    rows.append({"fold_seed": 0, "fold": 0, "clock": "mlp", "config_id": "0" * 10, "model": "mlp@k=20", "k": 20,
                 "gate_fallback": False, "status": "ok"})
    path = env.root / "selection" / "winners.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")
    return path


def freeze(env, fold_models: Path) -> dict:
    """A synthetic F2 freeze (push_io's writer) under the toy results folder; ``fold_models`` is
    winners.csv or another S5 --fold-models file there."""
    extra = [] if fold_models == env.root / "selection" / "winners.csv" else [fold_models]
    return freeze_toy.write_freeze(env.root, FAKE_GIT["commit"], extra)


@pytest.mark.parametrize("problem", ["no_freeze", "commit", "dirty", "sha", "changed", "untracked", "registry",
                                     "no_fold_models", "rotation", "old_format"])
def test_s5_gate_refuses(env, monkeypatch, problem):
    """The S5 path runs only after F2: a freeze file in push_io's format with its files unchanged,
    the frozen code (S5 commit rule), a clean tree, a frozen --fold-models file, the freeze file,
    registry and --fold-models file tracked; rotation 0 only. Each refusal comes before any data
    load."""
    wfile = env.root / "selection" / "winners.csv"
    wfile.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"fold_seed": 0, "fold": 0, "model": model(20, 0.5)}]).to_csv(wfile, index=False)
    monkeypatch.setattr(me, "git_tracked", lambda paths: [problem != "untracked"] * len(paths))
    if problem != "no_freeze":
        freeze(env, wfile)
    if problem == "commit":
        env.state["git"]["commit"] = "d" * 40
    if problem == "dirty":
        env.state["git"]["clean"] = False
    if problem == "sha":                       # another file than the frozen ones
        other = env.root / "selection" / "winners_other.csv"
        other.write_text(wfile.read_text() + "0,3,menet@k=40,l1_ratio=0.9,max_iter=2000,n_alphas=40\n")
        wfile = other
    if problem == "changed":                   # the frozen winners.csv changed after F2
        wfile.write_text(wfile.read_text() + "0,3,menet@k=40,l1_ratio=0.9,max_iter=2000,n_alphas=40\n")
    if problem == "registry":
        push_io.registry_path().write_text("kind\nchanged\n")
    if problem == "old_format":                # the key names C8 guessed before push_io's format
        push_io.freeze_path().write_text(json.dumps({"commit": FAKE_GIT["commit"], "winners_sha256": "0" * 64,
                                                     "registry_sha256": "0" * 64}))
    monkeypatch.setattr(me, "load_common_matrix", _never_load)
    args = ["--outer-after-f2", "--fold-seeds", "0", "--folds", "0", "--out-tag", "_xx_s5", "--shared-ids",
            str(env.shared), "--device", "cpu"]
    if problem == "no_fold_models":
        args += ["--grid", str(env.grid)]
    else:
        args += ["--fold-models", str(wfile)]
    if problem == "rotation":
        args += ["--rotations", "1"]
    match = {"no_freeze": "only after F2", "commit": "not the frozen code", "dirty": "uncommitted",
             "sha": "is not a file frozen at F2", "changed": "winners.csv differs from the file frozen at F2",
             "untracked": "committed before S5", "registry": "registry.csv differs from the file frozen at F2",
             "no_fold_models": "needs --fold-models", "rotation": "rotation 0 only",
             "old_format": "is not a valid F2 freeze file"}[problem]
    with pytest.raises(SystemExit, match=match):
        run(env, args)
    assert not (env.root / "outer").exists()


def test_an_s5_run_needs_the_frozen_config_id_of_every_menet_row(env):
    """An S5 refit is checked against the config_id frozen at F2, so a --fold-models row without
    one is refused: another shared list or --max-missing would otherwise pass unseen. Inner runs
    (S4 reps) may leave the column out."""
    fm = env.tmp / "fm.csv"
    name = model(20, 0.5)
    pd.DataFrame({"fold_seed": [0], "fold": [0], "model": [name]}).to_csv(fm, index=False)

    def configs(*extra, sha="a" * 64):
        """load_configs of an argv with --fold-models fm (after check_args)."""
        args = me.build_parser().parse_args(["--fold-models", str(fm), "--fold-seeds", "0", "--folds", "0",
                                             "--out-tag", "_xx_t", *extra])
        me.check_args(args)
        args.shared_sha256 = sha
        return me.load_configs(args)

    with pytest.raises(SystemExit, match="needs its frozen config_id"):
        configs("--outer-after-f2")
    cid = configs("--stage", "S4")[0]["config_id"]                    # an inner run: no column needed
    pd.DataFrame({"fold_seed": [0], "fold": [0], "model": [name], "config_id": [cid]}).to_csv(fm, index=False)
    assert configs("--outer-after-f2")[0]["config_id"] == cid
    with pytest.raises(SystemExit, match="has config_id"):
        configs("--outer-after-f2", sha="b" * 64)                    # another shared list
    with pytest.raises(SystemExit, match="has config_id"):
        configs("--outer-after-f2", "--max-missing", "0.2")


def test_s5_gate_takes_a_later_commit_that_changes_only_push_outputs(env, monkeypatch):
    """freeze_F2.json is committed after F2, so S5 runs at a later commit: the shared S5 commit
    rule (push_io) accepts one that changes only push outputs, logs and documents, not one that
    changes code."""
    wfile = env.root / "selection" / "winners.csv"
    wfile.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"fold_seed": 0, "fold": 0, "model": model(20, 0.5)}]).to_csv(wfile, index=False)
    freeze(env, wfile)
    monkeypatch.setattr(me, "git_tracked", lambda paths: [True] * len(paths))
    env.state["git"]["commit"] = later = "d" * 40
    changed = ["results/dev_lk_push/freeze_F2.json", "log/2026-11-20_lk_f2.md"]
    facts = {"frozen": FAKE_GIT["commit"], "commit": later, "ancestor": True, "changed": changed}
    monkeypatch.setattr(push_io, "commit_facts", lambda frozen, commit="HEAD", repo=None: dict(facts))
    assert me.f2_gate(wfile)["commit"] == FAKE_GIT["commit"]
    facts["changed"] = changed + ["src/matched_enet.py"]
    with pytest.raises(SystemExit, match="files changed since the frozen commit"):
        me.f2_gate(wfile)


def test_s5_refit_equals_the_sealed_rotation0_fit(env, monkeypatch, capsys):
    """With a synthetic F2 freeze, the S5 run fits each fold's winner on rotation 0: its va
    predictions and rows equal the sealed run's bitwise, its config_id is the S1 one, the outer file
    holds exactly the outer-test rows, and no metric is written or printed."""
    run(env, argv(env, "--rotations", "0", folds=("0", "3"), tag="_xx_s1"))
    s1 = env.root / "runs" / "xx_s1"
    wfile = winners(env, s1, [(0, 0), (0, 3)])
    freeze(env, wfile)
    monkeypatch.setattr(me, "git_tracked", lambda paths: [True] * len(paths))
    capsys.readouterr()
    out_txt, err_txt = run(env, ["--outer-after-f2", "--fold-seeds", "0", "--folds", "0", "3", "--fold-models",
                                 str(wfile), "--out-tag", "_xx_s5", "--shared-ids", str(env.shared), "--device",
                                 "cpu"], capsys)
    s5 = env.root / "outer" / "xx_s5"
    assert push_io.unexpected_files(s5) == []
    W = pd.read_csv(wfile, dtype={"config_id": str})
    W = W[W.clock == "enet"]
    fits = push_io.read_fits(s5 / "inner_fits.csv")
    assert len(fits) == 2 and set(fits.rotation) == {0} and set(fits.status) == {"ok"}
    assert push_io.read_config(s5)["mode"] == "outer_after_f2" and push_io.read_config(s5)["stage"] == "S5"
    assert push_io.read_config(s5)["s5_drop_shared"] is True                  # recorded, as train_gnn does
    world = env.world
    for (s, f), w in zip([(0, 0), (0, 3)], W.itertuples()):
        unit = push_io.unit_name(s, f, 0)
        assert (s5 / "rows" / f"{unit}.csv").read_bytes() == (s1 / "rows" / f"{unit}.csv").read_bytes()
        a = pred_table(s1 / "inner" / f"{unit}.csv.gz")
        b = pred_table(s5 / "inner" / f"{unit}.csv.gz")
        assert set(b.config_id) == {w.config_id}
        pd.testing.assert_frame_equal(a[a.config_id == w.config_id].reset_index(drop=True), b)
        O = pred_table(s5 / f"outer_s{s}_f{f}.csv.gz")
        assert list(O.columns) == list(push_io.PRED_COLUMNS)
        _, _, te = unit_rows(world, s, f, 0)
        assert sorted(O.SampleID) == sorted(world["samples"].index[te]) and set(O.config_id) == {w.config_id}
        assert np.isfinite(O.pred.astype(float)).all()
    for path in [s5 / "inner_fits.csv", s5 / "configs.csv"]:
        push_io.check_columns(pd.read_csv(path, nrows=0).columns)
    assert "MAE" not in out_txt and not re.search(r"(?i)test", out_txt + err_txt)
    for line in filter(str.strip, out_txt.splitlines()):
        assert any(re.fullmatch(p, line) for p in ALLOWED_LINES), line
    # A winners row whose config_id is not this run's config is refused.
    bad = W.assign(config_id="f" * 10)
    bad.to_csv(wfile, index=False, lineterminator="\n")
    freeze_toy.write_freeze(env.root, FAKE_GIT["commit"])
    with pytest.raises(SystemExit, match="config_id"):
        run(env, ["--outer-after-f2", "--fold-seeds", "0", "--folds", "0", "--fold-models", str(wfile),
                  "--out-tag", "_xx_s5b", "--shared-ids", str(env.shared), "--device", "cpu"])


def test_s5_without_the_shared_drop(env, monkeypatch):
    """Q1's other answer is one constant away: push_rotations.S5_DROP_SHARED, the switch train_gnn
    reads too. Off, the S5 fit trains and validates with the shared samples, config.json records
    it, and run_unit still gets the ages only as a sealed copy (outer-test ages NaN)."""
    run(env, argv(env, "--rotations", "0", tag="_xx_s1"))
    wfile = winners(env, env.root / "runs" / "xx_s1", [(0, 0)])
    freeze(env, wfile)
    monkeypatch.setattr(me, "git_tracked", lambda paths: [True] * len(paths))
    monkeypatch.setattr(push_rotations, "S5_DROP_SHARED", False)
    seen, real = [], me.run_unit

    def spy(X, meta, age, *a, **k):
        """Record what run_unit gets, then run it."""
        seen.append((list(meta.columns), age.copy(), np.asarray(a[3]).copy()))
        return real(X, meta, age, *a, **k)

    monkeypatch.setattr(me, "run_unit", spy)
    run(env, ["--outer-after-f2", "--fold-seeds", "0", "--folds", "0", "--fold-models", str(wfile), "--out-tag",
              "_xx_s5", "--shared-ids", str(env.shared), "--device", "cpu"])
    s5 = env.root / "outer" / "xx_s5"
    assert push_io.read_config(s5)["s5_drop_shared"] is False
    world = env.world
    tr_all, te = outer_split(world["folds"]["lso_s0"].to_numpy(), 0)
    hold = hold_groups("lso", world["cohorts"], world["donors"], tr_all, 0, 0)
    tr, va = rotation_rows(tr_all, hold, 0, np.zeros(len(world["samples"]), bool), cohorts=world["cohorts"])
    rows = pd.read_csv(s5 / "rows" / "s0_f0_r0.csv", dtype={"SampleID": str})
    assert rows.SampleID.tolist() == world["samples"].index[va].tolist()
    assert drop_mask(world["samples"].index, shared_ids(world))[np.concatenate([tr, va])].any()
    (cols, age, drop), = seen
    assert cols == ["DatasetID", "Platform"] and not drop.any()
    assert np.isnan(age[te]).all() and np.isfinite(age[np.concatenate([tr, va])]).all()


# ---------------------------------------------------------------------------------------------
# Matched with train_gnn's sealed run (C4)


def _has_sealed_mode() -> bool:
    """True once train_gnn has its sealed push mode (component C4)."""
    import train_gnn

    return hasattr(train_gnn, "main_push")


@pytest.mark.skipif(not _has_sealed_mode(), reason="train_gnn's sealed mode (C4) is not merged yet")
def test_rows_equal_those_of_a_train_gnn_sealed_run(env, monkeypatch):
    """Spec C8: the rows/ files equal those of a train_gnn --val-only run on the same toy data."""
    import train_gnn

    run(env, argv(env, folds=("0", "3"), tag="_xx_enet"))
    monkeypatch.setattr(train_gnn, "RESULTS_DIR", env.results)
    monkeypatch.setattr(train_gnn, "FIGURES_DIR", env.tmp / "figures")
    monkeypatch.setattr(train_gnn, "load_common_matrix", me.load_common_matrix)
    monkeypatch.setattr(train_gnn, "study_groups", me.study_groups)
    monkeypatch.setattr(train_gnn, "donor_ids", me.donor_ids)
    gnn_argv = ["train_gnn.py", "--val-only", "--seeds", "0", "--folds", "0", "3", "--rotations", "0", "1", "2",
                "--models", "mlp", "--k", "20", "--epochs", "1", "--device", "cpu", "--family", "mlp", "--stage",
                "S1", "--shared-ids", str(env.shared), "--out-tag", "_xx_gnn"]
    monkeypatch.setattr(sys, "argv", gnn_argv)
    with golden_c0.one_thread():
        train_gnn.main()
    a, b = env.root / "runs" / "xx_enet", env.root / "runs" / "xx_gnn"
    names = sorted(p.name for p in (a / "rows").iterdir())
    assert names == sorted(p.name for p in (b / "rows").iterdir()) and len(names) == 6
    for name in names:
        assert (a / "rows" / name).read_bytes() == (b / "rows" / name).read_bytes(), name
