"""Tests for the LightGBM knobs of the GNN push (S0 component C13: ``fit_lgbm`` in train_gnn.py).

* ``lgbm_leaves``, ``lgbm_lr`` and ``lgbm_colsample`` have landed: they are no longer pending,
  and ``fit_lgbm`` passes them to LightGBM as num_leaves, learning_rate and colsample_bytree.
* With the defaults the LightGBM call and its predictions are those of commit 035c38c (the golden
  fixture of S0 amendment 12): bitwise on the machine that wrote the fixture.
* Each knob changes the predictions.
* They act only on LightGBM (S0 amendment 6): any other model refuses them, and a run-level
  value needs an lgbm model in the run.
* Before F2 a pilot run still refuses them (amendment 1); after F2 it takes them.
* In push runs ``fit_lgbm`` also reports val_mae_cohort_xsel (amendment 11) from its own rounds
  (no extra fit), chosen by LightGBM's own early-stopping rule (``lgbm_round``); pilot and --final
  runs get the info of 035c38c.

All tests use synthetic data on the CPU. Run from the repo root::

    python -m pytest tests/test_push_lgbm.py -q
"""

import sys

import lightgbm
import numpy as np
import pytest
import torch

import golden_c0
import train_gnn as tg
from baseline_elasticnet import prepare_design
from splits import make_folds

GOLD = golden_c0.load_fixture()
KNOBS = ("lgbm_leaves", "lgbm_lr", "lgbm_colsample")
DEFAULTS = {"lgbm_leaves": 15, "lgbm_lr": 0.03, "lgbm_colsample": 0.3}   # the constants at 035c38c
OTHER = {"lgbm_leaves": 4, "lgbm_lr": 0.1, "lgbm_colsample": 0.8}       # a non-default value of each
SPELLED_OUT = "lgbm@lgbm_leaves=15,lgbm_lr=0.03,lgbm_colsample=0.3"
UNITS = (("lso", 0, 0), ("lso", 1, 3), ("random", 0, 1))               # the golden fold_plain units


def lgbm_call(seed, n_jobs=1, rounds=3000, **knobs):
    """The keyword arguments of 035c38c's LGBMRegressor call, with the knobs at their values."""
    k = {**DEFAULTS, **knobs}
    return dict(n_estimators=rounds, learning_rate=k["lgbm_lr"], num_leaves=k["lgbm_leaves"], min_child_samples=20,
                subsample=0.8, subsample_freq=1, colsample_bytree=k["lgbm_colsample"], reg_lambda=1.0,
                random_state=seed, n_jobs=n_jobs, verbose=-1)


@pytest.fixture
def lgbm_spy(monkeypatch):
    """Record the keyword arguments of every LGBMRegressor call (the model itself is real)."""
    calls = []
    real = lightgbm.LGBMRegressor

    def spy(**kwargs):
        """Record the call, then build the real model."""
        calls.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(lightgbm, "LGBMRegressor", spy)
    return calls


# ---------------------------------------------------------------- the knobs and their scope


def test_the_lgbm_knobs_are_no_longer_pending():
    assert not set(KNOBS) & set(tg.PENDING_KNOBS)
    assert {k: tg.PUSH_KNOBS[k] for k in KNOBS} == DEFAULTS
    args = tg.build_parser().parse_args(["--device", "cpu"])
    got = tg.model_args("lgbm@lgbm_leaves=31,lgbm_lr=0.1,lgbm_colsample=0.5", args)
    assert (got.lgbm_leaves, got.lgbm_lr, got.lgbm_colsample) == (31, 0.1, 0.5)
    assert type(got.lgbm_leaves) is int and type(got.lgbm_lr) is float and type(got.lgbm_colsample) is float
    run_level = tg.build_parser().parse_args(["--device", "cpu", "--lgbm-leaves", "7", "--lgbm-lr", "0.05",
                                              "--lgbm-colsample", "0.6"])
    got = tg.model_args("lgbm", run_level)
    assert (got.lgbm_leaves, got.lgbm_lr, got.lgbm_colsample) == (7, 0.05, 0.6)
    assert tg.model_args("lgbm@lgbm_lr=0.2", run_level).lgbm_lr == 0.2          # the model's own value wins


@pytest.mark.parametrize("key", KNOBS)
@pytest.mark.parametrize("model", ["enet", "mlp", "gcn", "gcn_rewired", "gin", "sage", "enet+mlp", "enet+gcn",
                                   "genet", "senet"])
def test_the_lgbm_knobs_act_only_on_lightgbm(model, key):
    with pytest.raises(ValueError, match="does not act on this model"):
        tg.model_args(f"{model}@{key}={OTHER[key]}", tg.build_parser().parse_args(["--device", "cpu"]))
    residual, arch, _ = tg.parse_model(model)
    assert not tg.knob_applies(key, residual, arch)
    assert tg.knob_applies(key, False, "lgbm")


@pytest.mark.parametrize("key", KNOBS)
def test_a_run_level_lgbm_knob_needs_an_lgbm_model(key):
    flag = f"--{key.replace('_', '-')}"
    args = tg.build_parser().parse_args(["--device", "cpu", flag, str(OTHER[key]), "--models", "enet", "mlp", "gcn"])
    with pytest.raises(SystemExit, match="acts on none of the models"):
        tg.check_run_knobs(args)
    args.models.append("lgbm")
    tg.check_run_knobs(args)


# ---------------------------------------------------------------- fit_lgbm


def toy_fit_inputs(seed=0):
    """A small regression problem as fit_lgbm gets it: float32 tensors and float64 targets."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(150, 8)).astype(np.float32)
    y = A[:, 0] - 0.5 * A[:, 1] + 0.1 * rng.normal(size=150)
    return torch.as_tensor(A[:120]), y[:120], torch.as_tensor(A[120:]), y[120:]


def test_fit_lgbm_passes_the_knobs_to_lightgbm(lgbm_spy):
    A_tr, y_tr, A_va, y_va = toy_fit_inputs()
    base = tg.build_parser().parse_args(["--device", "cpu", "--lgbm-jobs", "1", "--lgbm-rounds", "60"])
    tg.fit_lgbm(A_tr, y_tr, A_va, y_va, 7, tg.model_args("lgbm", base))
    assert lgbm_spy[-1] == lgbm_call(7, rounds=60)                         # 035c38c's call
    assert type(lgbm_spy[-1]["num_leaves"]) is int
    tg.fit_lgbm(A_tr, y_tr, A_va, y_va, 7, tg.model_args("lgbm@lgbm_leaves=5,lgbm_lr=0.2,lgbm_colsample=0.5", base))
    assert lgbm_spy[-1] == lgbm_call(7, rounds=60, lgbm_leaves=5, lgbm_lr=0.2, lgbm_colsample=0.5)
    assert type(lgbm_spy[-1]["num_leaves"]) is int


def test_lgbm_round_is_lightgbms_early_stopping_rule(monkeypatch):
    assert tg.lgbm_round([3.0, 2.0, 2.0, 1.5]) == 3 and tg.lgbm_round([3.0, 2.0, 2.0]) == 1   # ties: the first
    monkeypatch.setattr(tg, "LGBM_EARLY_STOP", 2)
    assert tg.lgbm_round([5.0, 4.0, 4.5, 4.6, 1.0]) == 1         # 2 rounds without a gain end the scan
    monkeypatch.setattr(tg, "LGBM_EARLY_STOP", 3)
    assert tg.lgbm_round([5.0, 4.0, 4.5, 4.6, 1.0]) == 4


def test_fit_lgbm_reports_xsel_only_in_push_runs(monkeypatch):
    """S0 amendment 11: with the va cohorts (push runs) fit_lgbm reports val_mae_cohort_xsel from
    its own rounds (the sums of its first trees), chosen by its own rule (l2 on the transformed
    age); without them (pilot and --final runs) its info is that of commit 035c38c."""
    from data import horvath_inverse

    A_tr, y_tr, A_va, y_va = toy_fit_inputs()
    run_args = tg.build_parser().parse_args(["--device", "cpu", "--lgbm-jobs", "1"])
    args = tg.model_args("lgbm@lgbm_rounds=200", run_args)
    age_va, cohorts_va = horvath_inverse(y_va, tg.ADULT_AGE), np.repeat(["a", "b", "c"], [12, 10, 8])
    predict, info = tg.fit_lgbm(A_tr, y_tr, A_va, y_va, 3, args)
    assert list(info) == ["best_epoch"]
    calls, real = [], tg.xsel_cohort_mae
    monkeypatch.setattr(tg, "xsel_cohort_mae", lambda *a, **k: (calls.append((a, k)), real(*a, **k))[1])
    predict_x, info_x = tg.fit_lgbm(A_tr, y_tr, A_va, y_va, 3, args, age_va=age_va, cohorts_va=cohorts_va)
    assert np.array_equal(predict_x(A_va), predict(A_va)) and info_x["best_epoch"] == info["best_epoch"]
    ((rounds, age, cohorts), kw), = calls
    assert age is age_va and cohorts is cohorts_va and kw["pick"] is tg.lgbm_round
    assert rounds.shape == (info["best_epoch"], len(y_va))          # LightGBM keeps the trees up to its pick
    assert np.allclose(rounds[-1], horvath_inverse(predict(A_va), tg.ADULT_AGE), rtol=0, atol=1e-9)
    assert tg.lgbm_round(kw["loss"].mean(axis=1)) == info["best_epoch"] - 1      # its own rule, on all rows
    xsel = info_x["val_mae_cohort_xsel"]
    assert np.isfinite(xsel) and xsel == real(rounds, age, cohorts, **kw)


@pytest.mark.parametrize("key, bad", [("lgbm_leaves", 1), ("lgbm_lr", 0.0), ("lgbm_colsample", 1.5)])
def test_lightgbm_refuses_a_value_out_of_range(key, bad):
    A_tr, y_tr, A_va, y_va = toy_fit_inputs()
    args = tg.model_args(f"lgbm@{key}={bad}", tg.build_parser().parse_args(["--device", "cpu", "--lgbm-jobs", "1"]))
    with pytest.raises(lightgbm.basic.LightGBMError, match="Check failed"):
        tg.fit_lgbm(A_tr, y_tr, A_va, y_va, 0, args)


# ---------------------------------------------------------------- predictions on the golden toy world


@pytest.fixture(scope="module")
def world():
    """The golden toy world (15 cohorts x 16 samples, 300 CpGs)."""
    return golden_c0.toy_world()


@pytest.fixture(scope="module")
def preps(world):
    """prepare_fold on the three golden fold_plain units, with the golden run's arguments."""
    args = golden_c0.fold_args(tg, ["lgbm"])
    out = {}
    with golden_c0.one_thread():
        for protocol, seed, fold in UNITS:
            f = world["folds"][f"{protocol}_s{seed}"].to_numpy()
            tr_all, te = np.flatnonzero(f != fold), np.flatnonzero(f == fold)   # as run_fold
            hold = make_folds(protocol, world["cohorts"][tr_all], world["donors"][tr_all], 6,
                              seed=2000 + 1000 * seed + fold)
            tr, va = tr_all[hold != 0], tr_all[hold == 0]
            X = world["X"]
            targets = {"te": lambda cols, fill, c, s, tf=None, te=te: prepare_design(
                X, te, cols, fill, c, s, device="cpu", transform=tf)[0].float()}
            age = world["samples"]["Age"].to_numpy(dtype=np.float64)
            prep = tg.prepare_fold(X, world["cpgs"], tr, va, targets, protocol, world["cohorts"], world["donors"],
                                   age, seed, fold, args)
            out[(protocol, seed, fold)] = (prep, world["samples"].index[te])
    return args, out


def golden_lgbm(unit, model):
    """The golden test-row predictions (SampleID, pred) and info row of one model in fold_plain."""
    key = "fold_plain/{}_s{}_f{}".format(*unit)
    models = np.array(GOLD["values"][f"{key}/pred/model"], dtype=object)
    mask = models == model
    ids = np.array(GOLD["values"][f"{key}/pred/SampleID"], dtype=object)[mask]
    pred = GOLD["arrays"][f"{key}/pred/pred"][mask]
    i = next(i for i in range(len(golden_c0.PLAIN_MODELS)) if GOLD["values"][f"{key}/infos/{i}/model"] == model)
    info = {k.rsplit("/", 1)[-1]: v for k, v in GOLD["values"].items() if k.startswith(f"{key}/infos/{i}/")}
    return ids, pred, info


@pytest.mark.parametrize("unit", UNITS, ids=lambda u: "{}_s{}_f{}".format(*u))
def test_default_knobs_give_the_golden_lgbm_predictions(preps, unit, lgbm_spy):
    args, by_unit = preps
    prep, te_ids = by_unit[unit]
    exact = golden_c0.exact_here(GOLD)
    with golden_c0.one_thread():
        default, info = tg.fit_one(prep, "lgbm", args)
        spelled, info_s = tg.fit_one(prep, SPELLED_OUT, args)
        short, info_40 = tg.fit_one(prep, "lgbm@lgbm_rounds=40", args)
    seed = tg.model_seed("lgbm", unit[1], unit[2])
    assert lgbm_spy == [lgbm_call(seed), lgbm_call(seed), lgbm_call(seed, rounds=40)]
    for model, pred, inf in (("lgbm", default, info), ("lgbm@lgbm_rounds=40", short, info_40)):
        ids, gold_pred, gold_info = golden_lgbm(unit, model)
        assert list(ids) == list(te_ids)
        assert golden_c0.same_array(pred["te"], gold_pred, exact), model
        assert inf["best_epoch"] == gold_info["best_epoch"] and inf["k"] == gold_info["k"], model
    assert np.array_equal(spelled["te"], default["te"]) and info_s["best_epoch"] == info["best_epoch"]


@pytest.mark.parametrize("key", KNOBS)
def test_each_knob_changes_the_predictions(preps, key):
    args, by_unit = preps
    prep, _ = by_unit[UNITS[0]]
    with golden_c0.one_thread():
        default, _ = tg.fit_one(prep, "lgbm", args)
        changed, info = tg.fit_one(prep, f"lgbm@{key}={OTHER[key]}", args)
        again, _ = tg.fit_one(prep, f"lgbm@{key}={OTHER[key]}", args)
    assert np.isfinite(changed["te"]).all() and info["best_epoch"] >= 1
    assert not np.array_equal(changed["te"], default["te"])
    assert np.array_equal(changed["te"], again["te"])                           # still deterministic


# ---------------------------------------------------------------- the pilot guard (amendment 1)


class DataLoad(Exception):
    """Raised by the patched data loader: the run got past every argument check."""


@pytest.fixture
def no_data(monkeypatch, tmp_path):
    """main() with a data loader that records its calls and stops, and outputs under tmp_path."""
    calls = []

    def load(*args, **kwargs):
        """Record the call and stop the run."""
        calls.append(1)
        raise DataLoad()

    monkeypatch.setattr(tg, "load_common_matrix", load)
    monkeypatch.setattr(tg, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(tg, "FIGURES_DIR", tmp_path / "figures")
    return calls


def run_main(monkeypatch, *argv):
    """train_gnn.main() with argv (on the CPU, with a test tag)."""
    monkeypatch.setattr(sys, "argv", ["train_gnn.py", "--device", "cpu", "--out-tag", "_xx_t", *argv])
    tg.main()


@pytest.mark.parametrize("argv", [("--models", "enet", "lgbm@lgbm_leaves=31"),
                                  ("--lgbm-lr", "0.1", "--models", "lgbm"),
                                  ("--final", "--models", "lgbm@lgbm_colsample=0.5")], ids=" ".join)
def test_a_pilot_run_takes_the_lgbm_knobs_only_after_f2(no_data, monkeypatch, tmp_path, argv):
    with pytest.raises(SystemExit, match="closed for push features until the F2 freeze"):
        run_main(monkeypatch, *argv)
    assert no_data == []
    freeze = tmp_path / "results" / "dev_lk_push" / "freeze_F2.json"
    freeze.parent.mkdir(parents=True)
    freeze.write_text("{}")
    with pytest.raises(DataLoad):                                     # no pending knob stops it any more
        run_main(monkeypatch, *argv)
    assert no_data == [1]


@pytest.mark.parametrize("models, refused", [(("lgbm",), False), (("lgbm", "mlp"), False), (("mlp",), True)])
def test_run_level_knobs_are_checked_against_the_fold_models(tmp_path, models, refused):
    """A push run with --fold-models fits the models of that file, not the default --models: a
    run-level LightGBM knob passes with LightGBM in the file and is refused without it."""
    import pandas as pd
    import sealed_toy as st
    import train_gnn

    world = golden_c0.toy_world()
    shared = st.write_shared_list(st.toy_shared_ids(world), tmp_path / "shared")
    fm = tmp_path / "fold_models.csv"
    pd.DataFrame({"fold_seed": 0, "fold": 0, "model": list(models)}).to_csv(fm, index=False)
    argv = st.argv(0, 0, models=None, rotations=(0,), reps=(0,), shared=shared,
                   extra=["--fold-models", str(fm), "--lgbm-lr", "0.1"])

    def load(*args, **kwargs):
        """Stop the run at its data load: it got past every argument check."""
        raise DataLoad()

    if refused:
        with pytest.raises(SystemExit, match="--lgbm-lr 0.1 acts on none of the models"):
            st.run_main(world, tmp_path, argv)
    else:
        with pytest.raises(DataLoad):
            st.run_main(world, tmp_path, argv, [(train_gnn, "load_common_matrix", load)])
