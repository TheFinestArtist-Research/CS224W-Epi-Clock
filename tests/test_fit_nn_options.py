"""Tests for the training options of ``train_gnn.fit_nn`` (S0 component C5).

* Defaults: one AdamW group, ``mse_loss``, no scheduler, no extra random draw, and the same
  predictions as the defaults spelled out (the golden comparison is in test_golden_c0.py).
* ``nn_loss`` is the squared error or the Huber loss (times 2), with optional row weights;
  ``row_weights`` at a = 1 gives every cohort the same total weight.
* Noise: the batch order and the global random state are those of noise 0, only the CpG columns
  of training batches get noise, and evaluation never does.
* Cosine: the learning rate reaches 0 at the last step, and every epoch runs (amendment 10); a
  push run refuses cosine with a patience below the epochs.
* skip_wd: only the skip escapes decay. skip_l1 shrinks the skip weights.
* xsel (amendment 11): the epoch is chosen on half the va cohorts and scored on the other half;
  hand-computed cases, and fit_nn's value equals the helper on its own per-epoch predictions,
  with each half stopping after the fit's patience. A fit with another rule (LightGBM) can give
  the losses the halves choose on; the choice is still scored in years.

All tests use synthetic data on the CPU. Run from the repo root::

    python -m pytest tests/test_fit_nn_options.py -q
"""

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest
import torch

import golden_c0
import push_io
import train_gnn as tg
from config import ADULT_AGE
from data import horvath_inverse
from gnn_models import GNNClock, MLPClock

C5_KNOBS = ("huber", "cohort_weight", "cosine", "noise", "skip_l1", "skip_wd")
SPELLED_OUT = "huber=0,cohort_weight=0,cosine=0,noise=0,skip_l1=0,skip_wd=-1"


# ---------------------------------------------------------------- toy problem


def toy(n_tr=96, n_va=48, p=24, n_cov=0, seed=0) -> dict:
    """A linear toy problem in transformed-age units, with 4 va cohorts of 12 rows.

    6 of the p standardized inputs carry the signal. Returns the arguments of fit_nn as a dict.
    """
    g = np.random.default_rng(seed)
    A = g.normal(size=(n_tr + n_va, p + n_cov))
    beta = np.zeros(p + n_cov)
    beta[:6] = g.choice([-1.0, 1.0], 6) * g.uniform(0.3, 0.6, 6)
    y = 1.0 + A @ beta + g.normal(0, 0.2, n_tr + n_va)
    y_tr, y_va = y[:n_tr], y[n_tr:]
    y_mean, y_sd = float(y_tr.mean()), float(y_tr.std())
    return {"A_tr": torch.tensor(A[:n_tr], dtype=torch.float32), "y_tr": y_tr,
            "A_va": torch.tensor(A[n_tr:], dtype=torch.float32), "age_va": horvath_inverse(y_va, ADULT_AGE),
            "off_tr": np.full(n_tr, y_mean), "off_va": np.full(n_va, y_mean), "y_sd": y_sd,
            "cohorts_va": np.repeat(["c0", "c1", "c2", "c3"], n_va // 4), "p": p, "n_cov": n_cov}


def fit_args(**knobs):
    """Parsed defaults for toy fits (8 epochs, batch 16, every epoch runs), then ``knobs``."""
    args = tg.build_parser().parse_args(["--device", "cpu", "--epochs", "8", "--batch", "16", "--patience", "8",
                                         "--lr", "1e-2", "--dropout", "0.2"])
    for key, value in knobs.items():
        setattr(args, key, value)
    return args


def make_model(d: dict, arch="mlp", seed=5, dropout=0.2):
    """A fresh MLP or GCN for the toy problem (fixed initial weights)."""
    torch.manual_seed(seed)
    if arch == "mlp":
        return MLPClock(d["p"], hidden=(16, 8), dropout=dropout, num_covariates=d["n_cov"])
    return GNNClock(d["p"], arch, hidden=8, dropout=dropout, num_covariates=d["n_cov"])


def ring(n):
    """A ring graph on n nodes (both directions)."""
    src = torch.arange(n)
    return torch.cat([torch.stack([src, (src + 1) % n]), torch.stack([(src + 1) % n, src])], dim=1)


def run(d: dict, args, arch="mlp", model=None, w_tr=None, cohorts=False, residual=False, y_tr=None):
    """fit_nn on the toy problem; returns (model, va predictions in years, info)."""
    model = make_model(d, arch, dropout=args.dropout) if model is None else model
    graph = (None, None) if arch == "mlp" else (ring(d["p"]), None)
    with golden_c0.one_thread():
        predict, info = tg.fit_nn(model, graph, d["A_tr"], d["y_tr"] if y_tr is None else y_tr, d["A_va"],
                                  d["age_va"], d["off_tr"], d["off_va"], d["y_sd"], args, seed=11, residual=residual,
                                  w_tr=w_tr, cohorts_va=d["cohorts_va"] if cohorts else None)
        pred = horvath_inverse(predict(d["A_va"], d["off_va"]), ADULT_AGE)
    return model, pred, info


@pytest.fixture
def spies(monkeypatch):
    """Record AdamW, the cosine scheduler, torch.Generator, torch.randn and the two losses."""
    rec = {"adamw": [], "sched": [], "generator": 0, "randn": 0, "mse": [], "huber": []}
    real_adamw, real_gen, real_randn = torch.optim.AdamW, torch.Generator, torch.randn
    real_mse, real_huber = torch.nn.functional.mse_loss, torch.nn.functional.huber_loss

    def adamw(*a, **k):
        """Build the optimizer and keep it."""
        opt = real_adamw(*a, **k)
        rec["adamw"].append(opt)
        return opt

    class Cosine(torch.optim.lr_scheduler.CosineAnnealingLR):
        """The real scheduler; keeps its arguments and the learning rate after every step."""

        def __init__(self, opt, *a, **k):
            self.lrs, self.kwargs = [], k
            super().__init__(opt, *a, **k)
            rec["sched"].append(self)

        def step(self, *a, **k):
            """Step, then record the first group's learning rate."""
            super().step(*a, **k)
            self.lrs.append(self.optimizer.param_groups[0]["lr"])

    def generator(*a, **k):
        """Count the generators made."""
        rec["generator"] += 1
        return real_gen(*a, **k)

    def randn(*a, **k):
        """Count the normal draws."""
        rec["randn"] += 1
        return real_randn(*a, **k)

    monkeypatch.setattr(torch.optim, "AdamW", adamw)
    monkeypatch.setattr(torch.optim.lr_scheduler, "CosineAnnealingLR", Cosine)
    monkeypatch.setattr(torch, "Generator", generator)
    monkeypatch.setattr(torch, "randn", randn)
    monkeypatch.setattr(torch.nn.functional, "mse_loss", lambda *a, **k: (rec["mse"].append(k), real_mse(*a, **k))[1])
    monkeypatch.setattr(torch.nn.functional, "huber_loss",
                        lambda *a, **k: (rec["huber"].append(k), real_huber(*a, **k))[1])
    return rec


# ---------------------------------------------------------------- defaults


@pytest.mark.parametrize("arch, residual", [("mlp", False), ("gcn", False), ("mlp", True)])
def test_defaults_take_the_pilot_path(spies, arch, residual):
    d = toy()
    args = fit_args()
    model = make_model(d, arch)
    if residual:
        model.zero_output()
    spies["randn"] = 0                                                # the model's own init draws do not count
    run(d, args, arch, model=model, residual=residual)
    (opt,) = spies["adamw"]
    assert len(opt.param_groups) == 1
    assert opt.param_groups[0]["weight_decay"] == (args.res_weight_decay if residual else args.weight_decay)
    assert spies["sched"] == [] and spies["generator"] == 0 and spies["randn"] == 0
    assert spies["huber"] == [] and len(spies["mse"]) > 0 and all(k == {} for k in spies["mse"])   # plain mse_loss


def test_c5_knobs_have_landed():
    assert "C5" not in tg.PENDING_KNOBS.values() and not set(C5_KNOBS) & set(tg.PENDING_KNOBS)
    args = tg.build_parser().parse_args(["--device", "cpu"])
    out = tg.model_args("gcn@huber=1,cohort_weight=0.5,cosine=1,noise=0.1,skip_l1=1e-3,skip_wd=0", args)
    assert (out.huber, out.cohort_weight, out.cosine, out.noise, out.skip_l1, out.skip_wd) == (1.0, 0.5, 1, 0.1,
                                                                                                0.001, 0.0)
    assert type(out.cosine) is int
    tg.model_args("enet+mlp@huber=1,cohort_weight=1,noise=0.2,skip_l1=1e-4,skip_wd=0", args)


@pytest.fixture(scope="module")
def world_prep():
    """prepare_fold on the golden toy world (lso seed 0, fold 0; 3 epochs), and its arguments."""
    world = golden_c0.toy_world()
    f = world["folds"]["lso_s0"].to_numpy()
    tr_all = np.flatnonzero(f != 0)
    hold = tg.make_folds("lso", world["cohorts"][tr_all], world["donors"][tr_all], 6, seed=2000)
    tr, va = tr_all[hold != 0], tr_all[hold == 0]
    models = ["mlp", "gcn", "enet+mlp"]
    args = tg.build_parser().parse_args(["--models", *models, "--k", "40", "--epochs", "3", "--device", "cpu"])
    age = world["samples"]["Age"].to_numpy(dtype=np.float64)
    with golden_c0.one_thread():
        prep = tg.prepare_fold(world["X"], world["cpgs"], tr, va, {}, "lso", world["cohorts"], world["donors"], age,
                               0, 0, args)
    return prep, args


@pytest.mark.parametrize("name", ["mlp", "gcn", "enet+mlp"])
def test_defaults_spelled_out_give_the_same_fit(world_prep, name):
    prep, args = world_prep
    with golden_c0.one_thread():
        prep.A_t = {"va": prep.A_va}                                  # predict the va rows
        a_pred, a_info = tg.fit_one(prep, name, args)
        b_pred, b_info = tg.fit_one(prep, f"{name}@{SPELLED_OUT}", args)
    assert np.array_equal(a_pred["va"], b_pred["va"])
    drop = ("model", "time_s", "prep_s")
    assert {k: v for k, v in a_info.items() if k not in drop} == {k: v for k, v in b_info.items() if k not in drop}


# ---------------------------------------------------------------- loss and weights


def test_nn_loss_is_mse_or_huber_with_row_weights():
    g = torch.Generator().manual_seed(0)
    pred, y = 2 * torch.randn(50, generator=g), torch.randn(50, generator=g)
    F = torch.nn.functional
    e = pred - y
    assert torch.equal(tg.nn_loss(pred, y), F.mse_loss(pred, y))     # the pilot's loss, bit for bit
    assert torch.equal(tg.nn_loss(pred, y, huber=0.0), F.mse_loss(pred, y))
    d = 0.7
    per_row = torch.where(e.abs() <= d, e ** 2, 2 * d * e.abs() - d ** 2)
    assert 0 < (e.abs() > d).sum() < len(e)                          # both branches are used
    assert torch.allclose(tg.nn_loss(pred, y, huber=d), per_row.mean(), rtol=1e-6, atol=0)
    assert torch.allclose(tg.nn_loss(pred, y, huber=d), 2 * F.huber_loss(pred, y, delta=d), rtol=1e-6, atol=0)
    assert torch.allclose(tg.nn_loss(pred, y, huber=100.0), F.mse_loss(pred, y), rtol=1e-6, atol=0)
    w = torch.rand(50, generator=g)
    assert torch.allclose(tg.nn_loss(pred, y, w), (w * e ** 2).mean(), rtol=1e-6, atol=0)
    assert torch.allclose(tg.nn_loss(pred, y, w, huber=d), (w * per_row).mean(), rtol=1e-6, atol=0)
    assert torch.allclose(tg.nn_loss(pred, y, torch.ones(50)), F.mse_loss(pred, y), rtol=1e-6, atol=0)


def test_row_weights_equalize_cohort_totals_at_a_1():
    cohorts = np.array(["a"] * 6 + ["b"] * 3 + ["c"] + ["b"] * 3 + ["d"] * 2)
    assert tg.row_weights(cohorts, 0.0) is None
    for a in (0.5, 1.0, 2.0):
        w = tg.row_weights(cohorts, a)
        assert w.shape == (len(cohorts),) and w.dtype == np.float64
        assert math.isclose(w.mean(), 1.0, rel_tol=1e-12)
        n = pd.Series(cohorts).map(pd.Series(cohorts).value_counts()).to_numpy()
        assert np.allclose(w / w[0], (n / n[0]) ** -a)                # n_cohort^-a, row by row
    totals = pd.Series(tg.row_weights(cohorts, 1.0)).groupby(cohorts).sum()
    assert np.allclose(totals, totals.iloc[0]) and len(totals) == 4
    assert np.allclose(tg.row_weights(np.array([3, 3, 7]), 1.0), [0.75, 0.75, 1.5])   # labels of any type


def test_zero_weight_rows_have_no_influence_and_unit_weights_change_little():
    d = toy()
    args = fit_args()
    w = np.ones(len(d["y_tr"]))
    w[:20] = 0.0
    y_moved = d["y_tr"].copy()
    y_moved[:20] += 5.0                                               # only rows with weight 0 move
    _, p_a, i_a = run(d, args, w_tr=w)
    _, p_b, i_b = run(d, args, w_tr=w, y_tr=y_moved)
    assert np.array_equal(p_a, p_b) and i_a == i_b
    _, p_none, _ = run(d, args)
    _, p_ones, _ = run(d, args, w_tr=np.ones(len(d["y_tr"])))
    assert np.allclose(p_none, p_ones, atol=1e-3)
    with pytest.raises(ValueError, match="row weights"):
        run(d, args, w_tr=np.ones(5))


def test_fit_one_passes_the_cohort_weights(world_prep, monkeypatch):
    prep, args = world_prep
    labels = prep.cohorts_tr.astype(object)
    labels[labels == labels[0]] = labels[-1]                          # merge two cohorts: unequal sizes
    prep = dataclasses.replace(prep, cohorts_tr=labels, A_t={"va": prep.A_va})
    got, losses = [], []
    real_fit, real_loss = tg.fit_nn, tg.nn_loss
    monkeypatch.setattr(tg, "fit_nn", lambda *a, **k: (got.append(k["w_tr"]), real_fit(*a, **k))[1])
    monkeypatch.setattr(tg, "nn_loss", lambda p, y, w=None, huber=0.0: (losses.append(w), real_loss(p, y, w, huber))[1])
    with golden_c0.one_thread():
        tg.fit_one(prep, "mlp", args)
        assert got[-1] is None and all(w is None for w in losses)
        losses.clear()
        tg.fit_one(prep, "enet+mlp@cohort_weight=1", args)
    want = tg.row_weights(labels, 1.0)
    assert np.array_equal(got[-1], want) and len(np.unique(want)) == 2
    assert losses and all(w is not None for w in losses)
    seen = torch.cat(losses).numpy()                                  # every epoch sees each row once
    assert len(seen) % len(want) == 0
    assert np.array_equal(np.sort(seen), np.sort(np.tile(want.astype(np.float32), len(seen) // len(want))))


def test_huber_reaches_the_loss(spies):
    d = toy()
    _, p_mse, _ = run(d, fit_args())
    spies["mse"].clear()
    _, p_hub, _ = run(d, fit_args(huber=0.5))
    assert spies["mse"] == [] and spies["huber"] and all(k == {"delta": 0.5} for k in spies["huber"])
    assert not np.array_equal(p_mse, p_hub)


# ---------------------------------------------------------------- noise


def record_inputs(model):
    """Keep (training mode, input) for every forward call of ``model``."""
    seen = []
    model.register_forward_pre_hook(lambda m, inp: seen.append((m.training, inp[0].detach().clone())))
    return seen


def test_noise_keeps_the_batch_order_and_never_reaches_evaluation(monkeypatch):
    d = toy(n_cov=3)
    perms = {}
    real_randperm = torch.randperm
    runs = {}
    for noise in (0.0, 0.5):
        perms[noise] = []
        monkeypatch.setattr(torch, "randperm", lambda *a, **k: (perms[noise].append(real_randperm(*a, **k)),
                                                                 perms[noise][-1])[1])
        model = make_model(d)
        seen = record_inputs(model)
        A_before = d["A_tr"].clone()
        _, pred, info = run(d, fit_args(noise=noise), model=model)
        runs[noise] = (seen, pred, info, torch.get_rng_state())
        assert torch.equal(d["A_tr"], A_before)                       # the training rows stay clean
    assert len(perms[0.0]) == len(perms[0.5]) == 8
    assert all(torch.equal(a, b) for a, b in zip(perms[0.0], perms[0.5]))   # same batch order
    assert torch.equal(runs[0.0][3], runs[0.5][3])                    # no draw from the global generator
    seen, p, B = runs[0.5][0], d["p"], 16
    evals = [x for training, x in seen if not training]
    assert evals and all(torch.equal(x, d["A_va"]) or torch.equal(x, d["A_tr"]) for x in evals)   # never noisy
    trains = [x for training, x in seen if training]
    batches = [perm[i:i + B] for perm in perms[0.5] for i in range(0, len(d["y_tr"]), B)]
    assert len(trains) == len(batches)
    diff = torch.cat([x - d["A_tr"][idx] for x, idx in zip(trains, batches)])
    assert torch.equal(diff[:, p:], torch.zeros_like(diff[:, p:]))    # covariates get no noise
    assert 0.45 < float(diff[:, :p].std()) < 0.55 and abs(float(diff[:, :p].mean())) < 0.02
    _, pred_again, _ = run(d, fit_args(noise=0.5))
    assert np.array_equal(pred_again, runs[0.5][1])                   # seeded: the same fit again
    assert not np.array_equal(runs[0.0][1], runs[0.5][1])


def test_noise_also_works_on_a_gnn():
    d = toy()
    _, p0, _ = run(d, fit_args(), arch="gcn")
    _, p1, _ = run(d, fit_args(noise=0.3), arch="gcn")
    assert np.isfinite(p1).all() and not np.array_equal(p0, p1)


# ---------------------------------------------------------------- cosine


def test_cosine_reaches_zero_at_the_last_step_and_runs_every_epoch(spies):
    d = toy()
    args = fit_args(cosine=1, patience=1, lr=1e-9)                    # no epoch improves: patience 1 would stop
    _, _, info = run(d, args)
    assert info["epochs_run"] == args.epochs                          # patience = epochs (amendment 10)
    (sched,) = spies["sched"]
    steps = args.epochs * math.ceil(len(d["y_tr"]) / args.batch)
    assert sched.T_max == steps and sched.eta_min == 0.0 and sched.last_epoch == steps
    assert len(sched.lrs) == steps + 1 and sched.lrs[0] == args.lr   # the first entry: the initial step
    assert all(a >= b for a, b in zip(sched.lrs, sched.lrs[1:])) and sched.lrs[-1] == 0.0
    _, _, info_const = run(d, fit_args(patience=1, lr=1e-9))
    assert info_const["epochs_run"] == 1                              # without cosine it stops early


def test_cosine_steps_every_group(spies):
    d = toy()
    run(d, fit_args(cosine=1, skip_wd=0.0))
    (opt,) = spies["adamw"]
    assert len(opt.param_groups) == 2 and all(g["lr"] == 0.0 for g in opt.param_groups)


@pytest.mark.parametrize("name, key", [("mlp@cosine=1", "patience"), ("gcn@cosine=1,epochs=80,patience=40", "patience"),
                                       ("enet+mlp@cosine=1,epochs=80", "res_patience")])
def test_push_runs_refuse_cosine_with_early_stopping(name, key):
    push = tg.build_parser().parse_args(["--device", "cpu", "--val-only"])
    with pytest.raises(ValueError, match=f"amendment 10.*set {key}="):
        tg.model_args(name, push)
    tg.model_args(name, tg.build_parser().parse_args(["--device", "cpu"]))   # a pilot fit runs every epoch


@pytest.mark.parametrize("name", ["mlp@cosine=1,epochs=40,patience=40", "gcn@cosine=1,epochs=80,patience=150",
                                  "enet+gcn@cosine=1,epochs=40,res_patience=40", "mlp@cosine=0,patience=5"])
def test_push_runs_take_cosine_with_patience_at_least_epochs(name):
    for mode in ("--val-only", "--smoke", "--outer-after-f2"):
        tg.model_args(name, tg.build_parser().parse_args(["--device", "cpu", mode]))


def test_a_run_level_cosine_is_checked_per_model():
    push = tg.build_parser().parse_args(["--device", "cpu", "--val-only", "--cosine", "1"])
    tg.model_args("enet", push)                                       # cosine does not act on it
    with pytest.raises(ValueError, match="amendment 10"):
        tg.model_args("gcn", push)
    push.patience = push.epochs
    tg.model_args("gcn", push)


@pytest.mark.parametrize("name", ["mlp@huber=-1", "gcn@noise=-0.1", "mlp@cosine=2", "mlp@skip_wd=-0.5",
                                  "enet+gcn@skip_l1=-1", "mlp@cohort_weight=-1", "sage@huber=nan"])
def test_out_of_range_options_are_refused(name):
    with pytest.raises(ValueError, match=name.partition("@")[2].partition("=")[0]):
        tg.model_args(name, tg.build_parser().parse_args(["--device", "cpu"]))


# ---------------------------------------------------------------- skip decay and L1


def snapshots(model):
    """Copies of every parameter at each training forward call (before that step's update)."""
    seen = []
    model.register_forward_pre_hook(lambda m, inp: seen.append({k: v.detach().clone()
                                                                for k, v in m.named_parameters()})
                                    if m.training else None)
    return seen


@pytest.mark.parametrize("arch, residual, skip_wd", [("mlp", False, 0.0), ("gcn", False, 0.0), ("mlp", True, 0.0),
                                                     ("gcn", False, 0.2)])
def test_skip_wd_gives_the_skip_its_own_group(spies, arch, residual, skip_wd):
    d = toy()
    model = make_model(d, arch)
    if residual:
        model.zero_output()
    args = fit_args(skip_wd=skip_wd, weight_decay=0.05, res_weight_decay=0.03)
    run(d, args, arch, model=model, residual=residual)
    (opt,) = spies["adamw"]
    rest, skip = opt.param_groups
    assert [id(p) for p in skip["params"]] == [id(model.skip.weight), id(model.skip.bias)]
    assert skip["weight_decay"] == skip_wd and rest["weight_decay"] == (0.03 if residual else 0.05)
    names = {id(p): k for k, p in model.named_parameters()}
    assert sorted(names[id(p)] for p in rest["params"] + skip["params"]) == sorted(names.values())
    assert rest["lr"] == skip["lr"] == (args.res_lr if residual else args.lr)


@pytest.mark.parametrize("skip_wd", [0.0, -1.0])
def test_with_skip_wd_0_only_the_skip_escapes_decay(skip_wd):
    d = toy()
    model = make_model(d, dropout=0.0)
    seen = snapshots(model)
    args = fit_args(skip_wd=skip_wd, weight_decay=1.0, lr=1e-2, epochs=2)
    run(d, args, model=model, w_tr=np.zeros(len(d["y_tr"])))          # zero loss: decay alone moves weights
    first, last = seen[0], seen[-1]
    steps = len(seen) - 1
    for k in first:
        decayed = torch.allclose(last[k], first[k] * (1 - 1e-2 * 1.0) ** steps, rtol=1e-4, atol=1e-7)
        if k.startswith("skip.") and skip_wd == 0.0:
            assert torch.equal(last[k], first[k]), k
        else:
            assert decayed and not torch.equal(last[k], first[k]), k


def test_skip_l1_alone_shrinks_only_the_skip():
    d = toy()
    model = make_model(d, dropout=0.0)
    seen = snapshots(model)
    lr = 1e-2
    run(d, fit_args(skip_l1=1e-2, weight_decay=0.0, epochs=2, lr=lr), model=model, w_tr=np.zeros(len(d["y_tr"])))
    first, last = seen[0], seen[-1]
    steps = len(seen) - 1
    for k in first:
        if k == "skip.weight":
            assert float(last[k].abs().sum()) < float(first[k].abs().sum()) - 0.5
            # The gradient is skip_l1 * sign(w), so Adam moves each weight by lr per step toward 0.
            big = first[k].abs() > lr * steps + 0.02                  # weights that cannot reach 0
            assert big.sum() >= 5
            assert torch.allclose(last[k].abs()[big], first[k].abs()[big] - lr * steps, rtol=0, atol=1e-4)
        else:
            assert torch.equal(last[k], first[k]), k                  # the bias has no L1


def test_skip_l1_shrinks_the_skip_weights_on_a_toy_fit():
    d = toy(n_tr=192, p=40)                                           # inputs 0-5 carry the signal
    fits = {}
    for l1 in (0.0, 0.03):
        model, _, info = run(d, fit_args(skip_l1=l1, epochs=30, patience=30), model=make_model(d, dropout=0.0))
        fits[l1] = (model.skip.weight.detach().abs()[0], info)
    (w0, i0), (w1, i1) = fits[0.0], fits[0.03]
    assert i0["best_epoch"] >= 0 and i1["best_epoch"] >= 0            # both keep a trained epoch
    assert float(w1.sum()) < 0.7 * float(w0.sum())
    assert float(w1[6:].sum()) < 0.5 * float(w0[6:].sum())           # the noise inputs lose most
    assert float(w1[:6].sum()) > 0.7 * float(w0[:6].sum())           # the signal inputs keep most
    assert (w1[6:] < 0.01).sum() > (w0[6:] < 0.01).sum()


# ---------------------------------------------------------------- xsel (amendment 11)


def test_cohort_halves_deal_whole_cohorts_by_size():
    cohorts = np.array(["e", "a", "b", "a", "c", "d", "a", "b", "c", "a", "e", "b", "c", "a"])
    # sizes: a 5, b 3, c 3, e 2, d 1 -> halves a 0, b 1, c 0, e 1, d 0
    want = {"a": 0, "b": 1, "c": 0, "e": 1, "d": 0}
    half = tg.cohort_halves(cohorts)
    assert half.tolist() == [want[c] for c in cohorts]
    order = np.random.default_rng(0).permutation(len(cohorts))
    assert np.array_equal(tg.cohort_halves(cohorts[order]), half[order])   # not the row order
    assert set(tg.cohort_halves(np.array(["x"] * 4))) == {0}


def test_pick_candidate_is_fit_nns_rule():
    assert tg.pick_candidate([1.0, 0.99995, 0.5]) == 2
    assert tg.pick_candidate([1.0, 0.99995]) == 0                     # a gain of 1e-4 or less does not count
    assert tg.pick_candidate([3.0, 2.0, 2.5, 1.9]) == 3
    assert tg.pick_candidate([2.0]) == 0
    # With patience, the search stops like fit_nn's early stopping: 2 epochs without a gain end it.
    maes = [5.0, 4.0, 4.5, 4.6, 1.0]
    assert tg.pick_candidate(maes, patience=2) == 1
    assert tg.pick_candidate(maes, patience=3) == tg.pick_candidate(maes) == 4


def hand_case():
    """3 candidates, 4 cohorts (A 3 rows, B 2, C 2, D 1), all ages 50; signed errors per row."""
    cohorts = np.array(["A", "A", "A", "B", "B", "C", "C", "D"])
    err = np.array([[4, -4, 4, 2, -2, 4, 4, 2],
                    [1, 1, -1, 5, 5, -1, 1, 5],
                    [3, 3, 3, 1, 1, 3, -3, -1]], dtype=np.float64)
    return 50.0 + err, np.full(8, 50.0), cohorts


def test_xsel_hand_computation():
    preds, age, cohorts = hand_case()
    # Halves: A and C (half 0), B and D (half 1). Half 0 picks candidate 1 (pooled MAE 4, 1, 3),
    # half 1 picks candidate 2 (2, 5, 1). B and D are scored with candidate 1 (MAE 5 and 5), A and
    # C with candidate 2 (3 and 3): xsel = (3 + 5 + 3 + 5) / 4 = 4.
    assert tg.cohort_halves(cohorts).tolist() == [0, 0, 0, 1, 1, 0, 0, 1]
    assert tg.xsel_cohort_mae(preds, age, cohorts) == 4.0
    # The standard score picks candidate 2 on all rows (pooled 3.25, 2.5, 2.25): cohort-mean 2.
    full = np.abs(preds - age).mean(axis=1)
    best = tg.pick_candidate(full)
    assert best == 2 and push_io.cohort_mean_mae(np.abs(preds[best] - age), cohorts) == 2.0
    assert tg.xsel_cohort_mae(preds, age, cohorts, pick=lambda m: int(np.argmin(m))) == 4.0   # an argmin rule


def test_xsel_halves_stop_with_the_patience_of_the_fit():
    # Cohort A (2 rows) is half 0 and B (1 row) half 1; ages 0, so predictions are errors.
    err = np.array([[5, 4, 4.5, 4.6, 1], [-5, -4, -4.5, -4.6, -1], [3, 2, 2, 2, 7]], dtype=np.float64).T
    age, cohorts = np.zeros(3), np.array(["A", "A", "B"])
    # Half A: pooled MAE 5, 4, 4.5, 4.6, 1. With patience 2 it stops at candidate 3 and keeps 1,
    # so B is scored with candidate 1 (2). Without patience it keeps candidate 4 (B: 7). Half B
    # keeps candidate 1 either way (A: 4).
    assert tg.xsel_cohort_mae(err, age, cohorts, pick=lambda m: tg.pick_candidate(m, 2)) == (4 + 2) / 2
    assert tg.xsel_cohort_mae(err, age, cohorts) == (4 + 7) / 2


def test_xsel_equals_the_standard_score_when_one_candidate_is_best_everywhere():
    g = np.random.default_rng(3)
    cohorts = np.repeat(["p", "q", "r", "s", "t"], [7, 5, 5, 3, 2])
    age = g.uniform(20, 80, len(cohorts))
    err = g.uniform(0.5, 4.0, (5, len(cohorts))) * g.choice([-1, 1], (5, len(cohorts)))
    err[2] = 0.1 * err[2]                                              # candidate 2 wins on every row
    preds = age + err
    want = push_io.cohort_mean_mae(np.abs(preds[2] - age), cohorts)
    assert math.isclose(tg.xsel_cohort_mae(preds, age, cohorts), want, rel_tol=1e-12)


def test_xsel_needs_two_cohorts_and_matching_rows():
    preds, age, cohorts = hand_case()
    assert math.isnan(tg.xsel_cohort_mae(preds, age, np.full(8, "A")))
    with pytest.raises(ValueError, match="per row"):
        tg.xsel_cohort_mae(preds[:, :7], age, cohorts)
    with pytest.raises(ValueError, match="per row"):
        tg.xsel_cohort_mae(preds, age, cohorts[:7])


def test_xsel_chooses_on_the_given_loss_and_scores_in_years():
    preds, age, cohorts = hand_case()
    # loss = -|error|: each half picks its worst candidate by MAE. Half 0 (A, C): -4, -1, -3 ->
    # candidate 0; half 1 (B, D): -2, -5, -1 -> candidate 1. B and D are scored with candidate 0
    # (MAE 2 and 2), A and C with candidate 1 (1 and 1), in years: xsel = (1 + 2 + 1 + 2) / 4.
    loss = -np.abs(preds - age)
    assert tg.xsel_cohort_mae(preds, age, cohorts, loss=loss) == 1.5
    assert tg.xsel_cohort_mae(preds, age, cohorts, loss=np.abs(preds - age)) == 4.0   # the default rule
    with pytest.raises(ValueError, match="losses of shape"):
        tg.xsel_cohort_mae(preds, age, cohorts, loss=loss[:2])


def test_fit_nn_reports_xsel_from_its_own_epochs(monkeypatch):
    d = toy()
    calls = []
    real = tg.xsel_cohort_mae
    monkeypatch.setattr(tg, "xsel_cohort_mae", lambda *a, **k: (calls.append((a, k)), real(*a, **k))[1])
    _, pred, info = run(d, fit_args(epochs=12, patience=3), cohorts=True)
    ((path, age, cohorts), kw), = calls
    assert path.shape == (info["epochs_run"] + 1, len(d["age_va"]))  # before training, then every epoch run
    assert age is d["age_va"] and cohorts is d["cohorts_va"]
    pooled = [float(np.mean(np.abs(p - d["age_va"]))) for p in path]
    assert tg.pick_candidate(pooled, 3) == info["best_epoch"] + 1 and pooled[info["best_epoch"] + 1] == info["val_mae"]
    assert np.allclose(pred, path[info["best_epoch"] + 1], rtol=0, atol=1e-9)   # the kept epoch
    maes = [5.0, 4.0, 4.5, 4.6, 4.7, 1.0]
    assert kw["pick"](maes) == tg.pick_candidate(maes, 3) == 1        # each half stops with patience 3
    want = real(path, d["age_va"], d["cohorts_va"], pick=lambda m: tg.pick_candidate(m, 3))
    assert info["val_mae_cohort_xsel"] == want and np.isfinite(want)
    _, _, plain = run(d, fit_args(epochs=12, patience=3))
    assert "val_mae_cohort_xsel" not in plain and len(calls) == 1     # only with the va cohorts


@pytest.mark.parametrize("knobs, residual, kept", [({"patience": 2}, False, 1), ({"res_patience": 2}, True, 1),
                                                    ({"patience": 2, "cosine": 1}, False, 5)])
def test_fit_nn_xsel_uses_the_patience_the_fit_used(monkeypatch, knobs, residual, kept):
    d = toy()
    picks = []
    real = tg.xsel_cohort_mae
    monkeypatch.setattr(tg, "xsel_cohort_mae", lambda *a, **k: (picks.append(k["pick"]), real(*a, **k))[1])
    model = make_model(d)
    if residual:
        model.zero_output()
    run(d, fit_args(epochs=6, **knobs), model=model, cohorts=True, residual=residual)
    # patience 2 (res_patience for enet+) stops after 2 epochs without a gain; cosine runs every epoch.
    assert picks[0]([5.0, 4.0, 4.5, 4.6, 4.7, 1.0]) == kept


def test_fit_nn_xsel_with_no_learning_is_the_standard_cohort_score():
    d = toy()
    _, pred, info = run(d, fit_args(lr=0.0, epochs=3), cohorts=True)
    want = push_io.cohort_mean_mae(np.abs(pred - d["age_va"]), d["cohorts_va"])
    assert info["best_epoch"] == -1 and math.isclose(info["val_mae_cohort_xsel"], want, rel_tol=1e-12)
    with pytest.raises(ValueError, match="cohort labels"):
        tg.fit_nn(make_model(d), (None, None), d["A_tr"], d["y_tr"], d["A_va"], d["age_va"], d["off_tr"], d["off_va"],
                  d["y_sd"], fit_args(), seed=1, cohorts_va=d["cohorts_va"][:5])


@pytest.mark.parametrize("name", ["mlp", "gcn", "enet+mlp"])
def test_fit_one_reports_xsel_in_push_runs_only(world_prep, name):
    prep, args = world_prep
    push = tg.build_parser().parse_args(["--models", "mlp", "gcn", "enet+mlp", "--k", "40", "--epochs", "3",
                                         "--device", "cpu", "--val-only"])
    with golden_c0.one_thread():
        prep.A_t = {"va": prep.A_va}
        pilot_pred, pilot_info = tg.fit_one(prep, name, args)
        push_pred, push_info = tg.fit_one(prep, name, push)
    assert "val_mae_cohort_xsel" not in pilot_info                   # pilot info rows stay as they were
    assert np.array_equal(pilot_pred["va"], push_pred["va"])          # the fit itself is the same
    assert len(np.unique(prep.cohorts_va)) >= 2 and np.isfinite(push_info["val_mae_cohort_xsel"])
    assert "val_mae_cohort_xsel" in push_io.FIT_COLUMNS and "val_mae_cohort_xsel" not in push_io._OWNED
    push_io.check_columns(push_info)                                  # no test-like column
