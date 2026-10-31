"""Tests for the model options of the GNN push (component C6 of the S0 spec, with amendments 6, 7
and finding 20 of the critique).

* ``MLPClock`` takes one or more hidden widths. The default (and ``mlp_widths(256, 2)``) has the
  pilot's keys net.0, net.3 and net.6 and the same initial weights; the widths of the matched
  design (mlp_width = 4 x hidden, mlp_depth = layers; amendment 7) build and run.
* ``GNNClock``: the low-rank (``readout_rank``) and MLP (``readout_hidden``) readouts replace the
  full readout, keep every other initial weight, add nothing at initialization, and all their
  parts learn after one step. ``zero_output`` also zeros them.
* ``start_skip`` makes the MLP and the GNNs (gcn, gin, sage) start as a given linear clock.
* ``build_model`` applies the knobs. With ``skip_init = 1`` and lr 0 a fit predicts exactly the
  in-run ElasticNet; an "enet+" correction ignores a run-level ``skip_init``.
* ``model_args``: the C6 knobs are no longer pending; a knob that does not act on its model is
  refused (amendment 6), and so is a value the model cannot be built with, before any data load.
* ``explain.py`` rebuilds the tracked results/gnn_final*/models_s*.pt and new bundles with the
  knobs, and refuses Laplacian-encoding and relational models (finding 21).
* The golden "init" run (initial weights and outputs of the code at 035c38c) still matches.

All tests use synthetic data or tracked files, on the CPU. Run from the repo root::

    python -m pytest tests/test_model_options.py -q
"""

import sys

import numpy as np
import pytest
import torch
from torch import nn

import explain
import golden_c0
import train_gnn as tg
from baseline_elasticnet import prepare_design
from config import ADULT_AGE, RESULTS_DIR
from data import horvath_inverse
from gnn_models import GNNClock, MLPClock
from splits import make_folds

READOUTS = {"rank": {"readout_rank": 3}, "mlp": {"readout_hidden": 5}}
READOUT_PARTS = {"rank": {"readout_u", "readout_v"},
                 "mlp": {"readout_proj", "readout_mlp.0.weight", "readout_mlp.0.bias", "readout_mlp.2.weight",
                         "readout_mlp.2.bias"}}


# ---------------------------------------------------------------- helpers


def ring(n):
    """A ring graph on n nodes (both directions)."""
    src = torch.arange(n)
    return torch.cat([torch.stack([src, (src + 1) % n]), torch.stack([(src + 1) % n, src])], dim=1)


def pna_deg(ei, n):
    """The in-degree histogram PNA needs."""
    return torch.bincount(torch.bincount(ei[1], minlength=n))


def toy_args(models, *extra):
    """Parsed arguments for toy fits: k 40, 2 epochs, the CPU."""
    return tg.build_parser().parse_args(["--models", *models, "--k", "40", "--epochs", "2", "--device", "cpu",
                                         "--lgbm-jobs", "1", *extra])


@pytest.fixture(scope="module")
def world():
    """The golden toy world (15 cohorts x 16 samples, 300 CpGs)."""
    return golden_c0.toy_world()


def prep_for(world, args, store=None):
    """prepare_fold on the toy pilot unit lso seed 0, fold 0 (target: its outer test fold)."""
    f = world["folds"]["lso_s0"].to_numpy()
    tr_all, te = np.flatnonzero(f != 0), np.flatnonzero(f == 0)
    hold = make_folds("lso", world["cohorts"][tr_all], world["donors"][tr_all], 6, seed=2000)
    tr, va = tr_all[hold != 0], tr_all[hold == 0]
    X = world["X"]
    targets = {"te": lambda cols, fill, c, s, tf=None: prepare_design(X, te, cols, fill, c, s, device="cpu",
                                                                     transform=tf)[0].float()}
    age = world["samples"]["Age"].to_numpy(dtype=np.float64)
    return tg.prepare_fold(X, world["cpgs"], tr, va, targets, "lso", world["cohorts"], world["donors"], age, 0, 0,
                           args, store=store)


def n_trainable(model):
    """Number of trainable parameter values."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------- MLPClock


def test_default_mlp_has_the_pilot_keys_shapes_and_initial_weights():
    n = 30
    torch.manual_seed(5)                              # the MLP of commit 035c38c, written out
    net = nn.Sequential(nn.Linear(n, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 64), nn.ReLU(),
                        nn.Dropout(0.2), nn.Linear(64, 1))
    skip = nn.Linear(n, 1)
    ref = {**{f"net.{k}": v for k, v in net.state_dict().items()},
           **{f"skip.{k}": v for k, v in skip.state_dict().items()}}
    for make in (lambda: MLPClock(n), lambda: MLPClock(n, hidden=tg.mlp_widths(256, 2))):
        torch.manual_seed(5)
        state = make().state_dict()
        assert list(state) == list(ref)
        assert all(torch.equal(v, ref[k]) for k, v in state.items())
    assert [k for k in ref if k.endswith("weight")] == ["net.0.weight", "net.3.weight", "net.6.weight",
                                                        "skip.weight"]


@pytest.mark.parametrize("n_cov", [0, 3])
@pytest.mark.parametrize("hidden", [(16,), (32, 8), (64, 16, 8), (512, 128, 32)])
def test_mlp_of_any_depth_runs(hidden, n_cov):
    n, B = 20, 5
    torch.manual_seed(0)
    m = MLPClock(n, hidden=hidden, dropout=0.1, num_covariates=n_cov)
    linear = [int(k) for k, v in m.net.named_children() if isinstance(v, nn.Linear)]
    assert linear == [3 * i for i in range(len(hidden) + 1)]
    assert tuple(m.net[3 * i].out_features for i in range(len(hidden))) == hidden
    assert m.net[-1].out_features == 1
    x = torch.randn(B, n + n_cov)
    out = m.train()(x)
    assert out.shape == (B,) and torch.isfinite(out).all()
    out.sum().backward()
    assert m.net[0].weight.grad.abs().sum() > 0
    if n_cov:
        assert m.cov_in.shape == (n_cov, hidden[0])                 # covariates still enter hidden[0]
    assert torch.all(m.zero_output().eval()(x) == 0)


@pytest.mark.parametrize("hidden, layers", [(32, 2), (64, 2), (64, 3), (128, 3)])
def test_the_mlp_mirror_widths_of_the_matched_design_build(hidden, layers):
    # Amendment 7: an MLP row mirrors a GNN row with mlp_width = 4 x hidden and mlp_depth = layers.
    args = tg.model_args(f"mlp@mlp_width={4 * hidden},mlp_depth={layers}", toy_args(["mlp"]))
    widths = tg.mlp_widths(4 * hidden, layers)
    assert len(widths) == layers and widths[0] == 4 * hidden
    m = tg.build_model("mlp", 25, 0, args, None, {}, None, None)
    assert tuple(m.net[3 * i].out_features for i in range(layers)) == widths
    assert m(torch.randn(3, 25)).shape == (3,)


@pytest.mark.parametrize("hidden", [(), (16, 0), (-8,)])
def test_mlp_without_valid_widths_is_refused(hidden):
    with pytest.raises(ValueError, match="hidden widths"):
        MLPClock(10, hidden=hidden)


# ---------------------------------------------------------------- GNN readouts


@pytest.mark.parametrize("kind", ["rank", "mlp"])
@pytest.mark.parametrize("conv", ["gcn", "gin", "sage", "gat", "pna"])
def test_readouts_keep_the_other_initial_weights_and_add_nothing_at_first(conv, kind):
    n, H, B, C = 12, 8, 4, 2
    ei = ring(n)
    kw = {"deg": pna_deg(ei, n)} if conv == "pna" else {}
    rel = torch.rand(n, generator=torch.Generator().manual_seed(1))
    torch.manual_seed(0)
    full = GNNClock(n, conv, hidden=H, dropout=0.0, reliability=rel, num_covariates=C, **kw)
    torch.manual_seed(0)
    new = GNNClock(n, conv, hidden=H, dropout=0.0, reliability=rel, num_covariates=C, **kw, **READOUTS[kind])
    full_sd, new_sd = full.state_dict(), new.state_dict()
    assert set(full_sd) - set(new_sd) == {"readout"} and new.readout is None    # finding 20: no full readout
    assert set(new_sd) - set(full_sd) == READOUT_PARTS[kind]
    for k, v in full_sd.items():                                     # the readout parts are drawn last
        if k != "readout":
            assert torch.equal(v, new_sd[k]), k
    x = torch.randn(B, n + C, generator=torch.Generator().manual_seed(2))
    assert torch.equal(full.eval()(x, ei), new.eval()(x, ei))        # both give skip(x): the readout adds 0
    r, m = READOUTS[kind].get("readout_rank", 0), READOUTS[kind].get("readout_hidden", 0)
    added = n * r + r * H if kind == "rank" else n * H + n * m + m + m + 1
    assert n_trainable(new) == n_trainable(full) - n * H + added


def test_low_rank_readout_starts_with_u_random_and_v_zero():
    torch.manual_seed(0)
    m = GNNClock(50, "gcn", hidden=16, readout_rank=4)
    assert m.readout_u.shape == (50, 4) and m.readout_v.shape == (4, 16)
    assert torch.all(m.readout_v == 0) and 0.05 < float(m.readout_u.detach().std()) < 0.15
    torch.manual_seed(0)
    m = GNNClock(50, "gcn", hidden=16, readout_hidden=6)
    assert 0.05 < float(m.readout_proj.detach().std()) < 0.15
    assert torch.all(m.readout_mlp[-1].weight == 0) and torch.all(m.readout_mlp[-1].bias == 0)


@pytest.mark.parametrize("kind", ["rank", "mlp"])
@pytest.mark.parametrize("conv", ["gcn", "gin", "sage"])
def test_every_readout_part_learns_after_one_step(conv, kind):
    n, H, B = 12, 8, 6
    ei = ring(n)
    torch.manual_seed(2)
    m = GNNClock(n, conv, hidden=H, dropout=0.0, **READOUTS[kind])
    x, y = torch.randn(B, n), torch.randn(B)
    first = "readout_v" if kind == "rank" else "readout_mlp.2.weight"   # the zero part learns first
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    for step in range(2):
        opt.zero_grad()
        nn.functional.mse_loss(m.train()(x, ei), y).backward()
        grads = {k: p.grad for k, p in m.named_parameters() if k in READOUT_PARTS[kind]}
        if step == 0:
            assert grads[first].abs().sum() > 0
        opt.step()
    assert all(g is not None and g.abs().sum() > 0 for g in grads.values()), grads.keys()


@pytest.mark.parametrize("kind", ["rank", "mlp"])
def test_zero_output_also_zeros_the_new_readouts(kind):
    n = 10
    torch.manual_seed(1)
    m = GNNClock(n, "gcn", hidden=8, **READOUTS[kind])
    with torch.no_grad():                                            # as after training
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.3)
    x = torch.randn(3, n)
    assert not torch.all(m.eval()(x, ring(n)) == 0)
    assert torch.all(m.zero_output()(x, ring(n)) == 0)


@pytest.mark.parametrize("kw", [{"readout_rank": 2, "readout_hidden": 4}, {"readout_rank": -1},
                                {"readout_hidden": -3}])
def test_gnn_readout_options_out_of_range_are_refused(kw):
    with pytest.raises(ValueError, match="at most one"):
        GNNClock(10, "gcn", hidden=8, **kw)


# ---------------------------------------------------------------- start_skip


@pytest.mark.parametrize("n_cov", [0, 2])
@pytest.mark.parametrize("arch, kw", [("mlp", {}), ("mlp", {"hidden": (16, 8, 8)}), ("mlp", {"hidden": (8,)}),
                                      ("gcn", {}), ("gin", {}), ("sage", {}), ("gcn", {"readout_rank": 4}),
                                      ("gin", {"readout_hidden": 6}), ("sage", {"readout_hidden": 6})])
def test_start_skip_reproduces_a_linear_clock(arch, kw, n_cov):
    n, B = 15, 7
    g = torch.Generator().manual_seed(3)
    w = torch.randn(n, generator=g) * 0.2
    b, y_mean, y_sd = 1.3, 0.4, 2.5
    x = torch.randn(B, n + n_cov, generator=g)
    torch.manual_seed(0)
    model = (MLPClock(n, num_covariates=n_cov, **kw) if arch == "mlp"
             else GNNClock(n, arch, hidden=8, num_covariates=n_cov, **kw))
    graph = () if arch == "mlp" else (ring(n),)
    assert not torch.allclose(y_mean + y_sd * model.eval()(x, *graph), x[:, :n] @ w + b, atol=1e-2)
    assert model.start_skip(w, b, y_mean, y_sd) is model
    linear = x[:, :n] @ w + b
    for mode in (model.eval, model.train):                           # dropout cannot reach the output
        assert torch.allclose(y_mean + y_sd * mode()(x, *graph), linear, atol=1e-5, rtol=0)
    with pytest.raises(ValueError, match="coefficients"):
        model.start_skip(w[:-1], b, y_mean, y_sd)


# ---------------------------------------------------------------- build_model and fits


def test_build_model_applies_the_knobs():
    n = 12
    graphs = {"comethyl": (ring(n), None)}
    m = tg.build_model("mlp", n, 0, tg.model_args("mlp@mlp_width=64,mlp_depth=3", toy_args(["mlp"])), None,
                       graphs, None, None)
    assert [m.net[3 * i].out_features for i in range(3)] == [64, 16, 8]
    args = tg.model_args("gcn@rank=4", toy_args(["gcn"]))
    m = tg.build_model("gcn", n, 0, args, None, graphs, "comethyl", None)
    assert m.readout is None and m.readout_u.shape == (n, 4) and m.readout_v.shape == (4, args.hidden)
    m = tg.build_model("gin", n, 0, tg.model_args("gin@readout_hidden=16", toy_args(["gin"])), None, graphs,
                       "comethyl", None)
    assert m.readout is None and m.readout_mlp[0].out_features == 16
    # Run-level knobs act only on the models they apply to (the C3 config_id keeps only those too).
    run = toy_args(["mlp", "gcn"], "--rank", "4", "--mlp-width", "64")
    torch.manual_seed(0)
    mlp = tg.build_model("mlp", n, 0, tg.model_args("mlp", run), None, graphs, None, None)
    torch.manual_seed(0)
    ref = MLPClock(n, hidden=(64, 16))
    assert mlp.state_dict().keys() == ref.state_dict().keys()
    assert all(torch.equal(v, ref.state_dict()[k]) for k, v in mlp.state_dict().items())
    gcn = tg.build_model("gcn", n, 0, tg.model_args("gcn", run), None, graphs, "comethyl", None)
    assert gcn.readout_rank == 4 and gcn.readout is None
    with pytest.raises(ValueError, match="enet_start"):
        tg.build_model("mlp", n, 0, tg.model_args("mlp@skip_init=1", toy_args(["mlp"])), None, graphs, None, None)


@pytest.mark.parametrize("name", ["mlp@skip_init=1,lr=0", "gcn@skip_init=1,lr=0", "gin@skip_init=1,lr=0,rank=4",
                                  "sage_rewired@skip_init=1,lr=0,readout_hidden=8",
                                  "mlp@skip_init=1,lr=0,mlp_width=64,mlp_depth=3"])
def test_skip_init_starts_at_the_in_run_elasticnet(world, name):
    # With lr 0 no weight moves: the fit keeps its start ("epoch -1"), which is the ElasticNet.
    args = toy_args(["enet", name])
    prep = prep_for(world, args)
    enet, _ = tg.fit_one(prep, "enet", args)
    pred, info = tg.fit_one(prep, name, args)
    assert info["best_epoch"] == -1
    assert np.abs(pred["te"] - enet["te"]).max() < 1e-4             # years
    plain, _ = tg.fit_one(prep, name.replace("skip_init=1,", ""), args)
    assert np.abs(plain["te"] - enet["te"]).max() > 0.1             # without skip_init: not the ElasticNet


def test_a_correction_ignores_a_run_level_skip_init(world):
    args = toy_args(["enet+mlp", "enet+gcn"])
    on = toy_args(["enet+mlp", "enet+gcn"], "--skip-init", "1")
    with pytest.raises(SystemExit, match="acts on none of the models"):
        tg.check_run_knobs(on)                                      # main stops such a run
    prep = prep_for(world, args)
    for name in ("enet+mlp", "enet+gcn"):
        a, info_a = tg.fit_one(prep, name, args)
        b, info_b = tg.fit_one(prep, name, on)
        assert np.array_equal(a["te"], b["te"]) and info_a["best_epoch"] == info_b["best_epoch"]


NEW_MODELS = ("mlp@mlp_width=64,mlp_depth=3", "mlp@mlp_width=32,mlp_depth=1", "gcn@rank=4", "gin@readout_hidden=8",
              "enet+gcn@rank=4", "enet+sage@readout_hidden=8", "enet+mlp@mlp_width=64,mlp_depth=1", "mlp@skip_init=1",
              "gcn_rewired@skip_init=1,rank=4", "pna_empty@readout_hidden=8")


def test_new_models_fit_save_and_rebuild_in_explain(world):
    args = toy_args(["enet", *NEW_MODELS])
    store = {}
    prep = prep_for(world, args, store=store)
    for name in NEW_MODELS:
        pred, info = tg.fit_one(prep, name, args, store=store)
        assert np.isfinite(pred["te"]).all(), name
        saved, margs = store["models"][name], tg.model_args(name, args)
        for key in ("mlp_width", "mlp_depth", "rank", "readout_hidden", "skip_init"):
            assert saved["settings"][key] == getattr(margs, key), (name, key)
        model, graph = explain.rebuild_model(store, name)
        off = prep.base["te"] if name.startswith("enet+") else prep.y_mean
        with torch.no_grad():
            again = horvath_inverse(off + model.eval()(prep.A_t["te"], *graph).numpy() * prep.y_sd, ADULT_AGE)
        assert np.allclose(again, pred["te"], atol=1e-5, rtol=0), name


# ---------------------------------------------------------------- model_args (amendment 6)


def test_the_c6_knobs_are_no_longer_pending():
    assert {"skip_init", "rank", "readout_hidden", "mlp_width", "mlp_depth"}.isdisjoint(tg.PENDING_KNOBS)
    assert "C6" not in tg.PENDING_KNOBS.values()


@pytest.mark.parametrize("name", ["mlp@skip_init=1", "gcn@skip_init=1,rank=16", "gin@readout_hidden=64",
                                  "sage@rank=16", "enet+gcn@rank=16", "enet+gin@readout_hidden=64",
                                  "mlp@mlp_width=512,mlp_depth=3", "enet+mlp@mlp_width=128,mlp_depth=2",
                                  "mlp@mlp_width=8,mlp_depth=1", "gat@rank=2", "pna@readout_hidden=4",
                                  "gcn@skip_init=0,rank=0,readout_hidden=0"])
def test_c6_knobs_are_accepted_where_they_act(name):
    out = tg.model_args(name, tg.build_parser().parse_args([]))
    for item in name.partition("@")[2].split(","):
        key, _, value = item.partition("=")
        assert getattr(out, key) == int(value) and type(getattr(out, key)) is int


@pytest.mark.parametrize("name", ["mlp@rank=4", "mlp@readout_hidden=8", "gcn@mlp_width=128", "gcn@mlp_depth=3",
                                  "enet+gcn@skip_init=1", "enet+mlp@skip_init=1", "enet@skip_init=1", "lgbm@rank=4",
                                  "genet@readout_hidden=8", "senet@rank=2", "enet@mlp_depth=1"])
def test_c6_knobs_are_refused_where_they_do_not_act(name):
    with pytest.raises(ValueError, match="does not act on this model"):
        tg.model_args(name, tg.build_parser().parse_args([]))


@pytest.mark.parametrize("name", ["gcn@rank=16,readout_hidden=64", "gcn@rank=-1", "gin@readout_hidden=-4",
                                  "mlp@mlp_depth=0", "mlp@mlp_width=4", "mlp@skip_init=2", "gcn@skip_init=-1"])
def test_values_the_model_cannot_be_built_with_are_refused(name):
    with pytest.raises(ValueError, match="cannot build the model"):
        tg.model_args(name, tg.build_parser().parse_args([]))


def test_run_level_c6_knobs_are_checked_only_where_they_act():
    args = tg.build_parser().parse_args(["--models", "mlp", "gcn", "enet+mlp", "--rank", "4", "--mlp-depth", "3",
                                         "--skip-init", "1"])
    tg.check_run_knobs(args)
    for name in args.models:
        tg.model_args(name, args)
    bad = tg.build_parser().parse_args(["--models", "gcn", "mlp", "--mlp-width", "4"])
    tg.model_args("gcn", bad)                                        # mlp_width does not act on the GCN
    with pytest.raises(ValueError, match="cannot build the model"):
        tg.model_args("mlp", bad)


class DataLoad(Exception):
    """Raised by the patched data loader: the run got past every argument check."""


def test_main_refuses_a_bad_value_before_any_data_is_loaded(monkeypatch, tmp_path):
    calls = []

    def load(*args, **kwargs):
        """Record the call and stop the run."""
        calls.append(1)
        raise DataLoad()

    monkeypatch.setattr(tg, "load_common_matrix", load)
    monkeypatch.setattr(tg, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(tg, "FIGURES_DIR", tmp_path / "figures")
    freeze = tmp_path / "results" / "dev_lk_push" / "freeze_F2.json"   # after F2 the pilot takes the knobs
    freeze.parent.mkdir(parents=True)
    freeze.write_text("{}")

    def run(*models):
        """train_gnn.main() with these models (on the CPU, with a test tag)."""
        monkeypatch.setattr(sys, "argv", ["train_gnn.py", "--device", "cpu", "--out-tag", "_xx_t", "--models",
                                          *models])
        tg.main()

    with pytest.raises(ValueError, match="cannot build the model"):
        run("enet", "gcn@rank=4,readout_hidden=8")
    assert calls == []
    with pytest.raises(DataLoad):
        run("enet", "gcn@rank=4", "gin@readout_hidden=8", "mlp@mlp_width=64,mlp_depth=3,skip_init=1")
    assert calls == [1]


# ---------------------------------------------------------------- explain.py


def test_tracked_bundles_rebuild_in_explain():
    paths = sorted(RESULTS_DIR.glob("gnn_final*/models_s*.pt"))
    assert len(paths) >= 21
    rebuilt_old = 0                                                  # models of bundles without the C6 keys
    for path in paths:
        b = tg.load_bundle(path)
        for name, m in b["models"].items():
            if "state_dict" not in m:
                continue
            old = not {"mlp_width", "mlp_depth", "rank", "readout_hidden"} & set(m["settings"])
            model, graph = explain.rebuild_model(b, name)               # strict load_state_dict
            state = model.state_dict()
            assert state.keys() == m["state_dict"].keys(), (path, name)
            assert all(torch.equal(v, m["state_dict"][k]) for k, v in state.items()), (path, name)
            x = torch.randn(2, len(b["cpgs"]), generator=torch.Generator().manual_seed(0))
            with torch.no_grad():
                assert model.eval()(x, *graph).shape == (2,)
            rebuilt_old += old
    assert rebuilt_old >= 30                                         # the pilot values of explain.py


def test_explain_refuses_models_it_cannot_rebuild(monkeypatch):
    n = 6
    settings = {"dropout": 0.2, "hidden": 4, "layers": 2, "heads": 4, "lap_pe": 2}
    torch.manual_seed(0)
    bundle = {"cpgs": [f"cg{i}" for i in range(n)], "graphs": {"comethyl": (ring(n), None)},
              "models": {"gcn": {"state_dict": GNNClock(n, "gcn", hidden=4, pe=torch.randn(n, 2)).state_dict(),
                                 "settings": settings}}}
    with pytest.raises(NotImplementedError, match="lap_pe"):
        explain.rebuild_model(bundle, "gcn")
    settings["lap_pe"] = 0                                           # the weights still hold encodings
    with pytest.raises(NotImplementedError, match="lap_pe"):
        explain.rebuild_model(bundle, "gcn")
    bundle["models"]["gcn"]["state_dict"] = GNNClock(n, "gcn", hidden=4).state_dict()
    explain.rebuild_model(bundle, "gcn")                             # a plain GCN rebuilds
    torch.manual_seed(0)                                             # a run-level --lap-pe: the MLP ignores it
    bundle["models"]["mlp"] = {"state_dict": MLPClock(n).state_dict(), "settings": {**settings, "lap_pe": 2}}
    assert isinstance(explain.rebuild_model(bundle, "mlp")[0], MLPClock)
    monkeypatch.setattr(explain, "parse_model", lambda name: (False, "gcn", "signed_rewired"))   # a C7 kind
    with pytest.raises(NotImplementedError, match="relational"):
        explain.rebuild_model(bundle, "gcn")


# ---------------------------------------------------------------- golden fixture


def test_the_golden_initial_weights_and_outputs_are_unchanged(tmp_path):
    arrays, values = golden_c0.compute("init", tmp_path)
    golden_c0.check_run("init", arrays, values)
