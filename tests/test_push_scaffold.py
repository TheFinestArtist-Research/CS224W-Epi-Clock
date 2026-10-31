"""Tests for the S0 scaffold of the GNN push (component C0 in src/train_gnn.py and the C7 hooks
in src/gnn_models.py). The golden comparison with the code at 035c38c is in test_golden_c0.py.

* ``fit_models`` is ``prepare_fold`` and then ``fit_one`` per model, bit for bit.
* Seeds: rep 0 and rotation 0 give the pilot's seeds; all seeds of a push are distinct per arch.
* ``build_parser``: the defaults are today's, plus the new flags; every per-model key has a
  default of the right type and a scope.
* A pending knob stops the run and names its component; a setting that does not act on its
  model is refused (S0 amendment 6).
* Before F2, pilot and --final runs refuse every push feature before any data is loaded
  (S0 amendment 1); the sealed push modes go to main_push (C4).
* ``Prep.graphs`` redraws the control graphs per rep; ``fit_one`` uses the rep's seeds.
* The C7 hooks: the pilot's graph kinds get no extra model options; ``relational`` is off by
  default; ``pe`` starts switched off (the C7 layers and graphs: test_push_graphs.py).

All tests use synthetic data on the CPU. Run from the repo root::

    python -m pytest tests/test_push_scaffold.py -q
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import golden_c0
import train_gnn as tg
from baseline_elasticnet import prepare_design
from config import RESULTS_DIR, default_device
from gnn_models import CONVS, GNNClock, MLPClock, make_conv
from splits import make_folds

MODELS = ("enet", "mlp", "gcn", "gcn_rewired", "gcn_er", "gcn_empty", "enet+mlp", "genet")
TUNABLE_035C38C = ("lr", "weight_decay", "dropout", "hidden", "layers", "heads", "epochs", "patience", "batch",
                   "res_lr", "res_weight_decay", "res_patience", "lgbm_rounds")
GRAPHS_035C38C = ("comethyl", "rewired", "er", "empty", "prior", "prior_rewired", "typed", "typed_rewired",
                  "typed_er", "typed_empty", "typed_shuffled")


# ---------------------------------------------------------------- toy fixtures


@pytest.fixture(scope="module")
def world():
    """The golden toy world (15 cohorts x 16 samples, 300 CpGs)."""
    return golden_c0.toy_world()


def toy_args(models, *extra):
    """Parsed arguments for toy fits: k 40, 2 epochs, the CPU."""
    return tg.build_parser().parse_args(["--models", *models, "--k", "40", "--epochs", "2", "--device", "cpu",
                                         "--lgbm-jobs", "1", *extra])


def unit(world, seed=0, fold=0):
    """Rows of one pilot unit (as in run_fold): inner-train, validation, outer test; targets."""
    f = world["folds"][f"lso_s{seed}"].to_numpy()
    tr_all, te = np.flatnonzero(f != fold), np.flatnonzero(f == fold)
    hold = make_folds("lso", world["cohorts"][tr_all], world["donors"][tr_all], 6, seed=2000 + 1000 * seed + fold)
    tr, va = tr_all[hold != 0], tr_all[hold == 0]
    X = world["X"]
    targets = {"te": lambda cols, fill, c, s, tf=None: prepare_design(X, te, cols, fill, c, s, device="cpu",
                                                                     transform=tf)[0].float()}
    return tr, va, te, targets


def prep_for(world, args, seed=0, fold=0, rotation=0, store=None):
    """prepare_fold on one toy unit."""
    tr, va, _, targets = unit(world, seed, fold)
    age = world["samples"]["Age"].to_numpy(dtype=np.float64)
    return tg.prepare_fold(world["X"], world["cpgs"], tr, va, targets, "lso", world["cohorts"], world["donors"],
                           age, seed, fold, args, store=store, rotation=rotation)


def drop_times(info):
    """An info row without its wall-clock times."""
    return {k: v for k, v in info.items() if k not in ("time_s", "prep_s")}


# ---------------------------------------------------------------- fit_models


def test_fit_models_equals_prepare_fold_plus_fit_one(world):
    args = toy_args(MODELS)
    tr, va, _, targets = unit(world)
    age = world["samples"]["Age"].to_numpy(dtype=np.float64)
    tag = {"protocol": "lso", "seed": 0, "fold": 0}
    store_a, store_b = {}, {}
    with golden_c0.one_thread():
        preds_a, infos_a = tg.fit_models(world["X"], world["cpgs"], tr, va, targets, "lso", world["cohorts"],
                                         world["donors"], age, 0, 0, args, tag, store=store_a)
        prep = prep_for(world, args, store=store_b)
        pairs = [tg.fit_one(prep, name, args, store=store_b) for name in MODELS]
    assert list(preds_a) == list(MODELS)
    for name, (pred, info), info_a in zip(MODELS, pairs, infos_a):
        assert pred.keys() == preds_a[name].keys() == {"te"}
        assert np.array_equal(pred["te"], preds_a[name]["te"]), name
        assert drop_times({**tag, **info}) == drop_times(info_a), name
        assert list(info)[-2:] == list(tg.GPU_PEAK_KEYS) and info["gpu_peak_alloc_gb"] == 0.0
    a, b = golden_c0.snapshot(store_a, "s"), golden_c0.snapshot(store_b, "s")
    assert a[0].keys() == b[0].keys() and a[1] == b[1]
    assert all(np.array_equal(a[0][k], b[0][k]) for k in a[0])


def test_fit_models_refuses_a_per_model_k(world):
    tr, va, _, targets = unit(world)
    age = world["samples"]["Age"].to_numpy(dtype=np.float64)
    with pytest.raises(ValueError, match="per-model k"):
        tg.fit_models(world["X"], world["cpgs"], tr, va, targets, "lso", world["cohorts"], world["donors"], age,
                      0, 0, toy_args(["enet", "gcn@k=30"]), {})


# ---------------------------------------------------------------- seeds


def test_model_seed_keeps_the_pilot_values():
    assert (tg.model_seed("gcn", 0, 0), tg.model_seed("gin", 0, 0), tg.model_seed("mlp", 0, 0)) == (66, 7, 3)
    assert tg.model_seed("gcn_rewired", 3, 2) == tg.model_seed("gcn", 3, 2) == 300_266   # arms share it
    for name in ("enet", "mlp", "gcn", "sage", "enet+gcn", "rgcn_typed_er"):
        for s in range(10):
            for f in range(5):
                assert tg.model_seed(name, s, f) == tg.model_seed(name, s, f, rep=0, rotation=0)
    assert tg.model_seed("mlp", 1, 2, rep=2, rotation=1) == tg.model_seed("mlp", 1, 2) + 1_000_000 + 20_000_000
    assert tg.graph_seed(3, 4) == 30_004 and tg.graph_seed(3, 4, rep=1, rotation=2) == 30_004 + 20_000_000 + 100_000_000


def test_push_seeds_are_distinct_and_fit_in_int32():
    units = [(s, f, r, p) for s in range(10) for f in range(5) for r in range(3) for p in range(3)]
    for name in ("enet", "lgbm", "mlp", "gcn", "gin", "sage", "enet+mlp", "enet+gcn"):
        seeds = [tg.model_seed(name, *u) for u in units]
        assert len(set(seeds)) == len(units), name
    gseeds = {u: tg.graph_seed(*u) for u in units}
    assert len(set(gseeds.values())) == len(units)
    typed_er = {(u, r): g + 1_000_000 * r for u, g in gseeds.items() for r in (1, 2)}   # build_graphs' typed_er
    assert not set(gseeds.values()) & set(typed_er.values())
    assert tg.model_seed("gcn", 9, 4, rep=9, rotation=9) < 2 ** 31
    assert tg.graph_seed(9, 4, rep=9, rotation=9) + 2_000_000 < 2 ** 31
    for bad in ({"rep": 10}, {"rotation": 10}, {"rep": -1}):
        with pytest.raises(ValueError, match="0-9"):
            tg.model_seed("gcn", 0, 0, **bad)
        with pytest.raises(ValueError, match="0-9"):
            tg.graph_seed(0, 0, **bad)


# ---------------------------------------------------------------- parser and knobs


FROZEN_DEFAULTS = {   # 035c38c's defaults (device aside), then the S0 flags and knobs
    "protocols": ["random", "lso"], "seeds": [0, 1, 2], "folds": [0, 1, 2, 3, 4],
    "models": ["enet", "mlp", "gcn", "gcn_rewired", "gcn_er", "gcn_empty", "enet+mlp", "enet+gcn"],
    "final": False, "k": 2000, "max_missing": 0.1, "threshold": 0.45, "max_degree": 10, "hidden": 32, "layers": 2,
    "heads": 4, "dropout": 0.2, "epochs": 150, "patience": 20, "batch": 128, "eval_batch": 512, "lr": 0.001,
    "weight_decay": 0.0001, "res_lr": 0.0001, "res_weight_decay": 0.01, "res_patience": 40, "lgbm_rounds": 3000,
    "lgbm_jobs": 6, "cell": "0", "icc": "none", "cell_reference": "reinius", "cov_clip": 0.0, "icc_source": "sugden",
    "icc_gammas": [0.0, 0.5, 1.0, 2.0], "smooth_lams": [0.0, 0.25, 0.5, 1.0], "sample_norm": "none",
    "qnorm_part": "both", "bench_drop_low_coverage": False, "device": None, "gpu_mem_fraction": 0.0, "out_tag": "",
    "plot_only": False, "summarize_only": False, "resume": False, "overwrite": False,
    "val_only": False, "smoke": False, "outer_after_f2": False, "rotations": [0, 1, 2], "reps": [0],
    "shared_ids": None, "fold_models": None, "family": None, "stage": None, "label_secondary": False,
    "huber": 0.0, "cohort_weight": 0.0, "cosine": 0, "noise": 0.0, "skip_l1": 0.0, "skip_wd": -1.0, "skip_init": 0,
    "rank": 0, "readout_hidden": 0, "mlp_width": 256, "mlp_depth": 2, "lap_pe": 0, "lgbm_leaves": 15,
    "lgbm_lr": 0.03, "lgbm_colsample": 0.3,
}


def test_parser_defaults_are_todays_plus_the_push_flags():
    got = vars(tg.build_parser().parse_args([]))
    assert got == {**FROZEN_DEFAULTS, "device": default_device()}
    assert all(type(got[k]) is type(v) for k, v in FROZEN_DEFAULTS.items() if v is not None and k != "device")
    old = {k.rsplit("/", 1)[-1] for k in golden_c0.load_fixture()["values"] if k.startswith("main_pilot/config.json/")}
    assert set(got) - old == set(tg.PUSH_KNOBS) | set(tg.PUSH_RUN_FLAGS) | {"val_only", "smoke", "outer_after_f2"}


def test_every_per_model_key_has_a_typed_default_and_a_scope():
    defaults = vars(tg.build_parser().parse_args([]))
    assert len(set(tg.TUNABLE)) == len(tg.TUNABLE)
    for key in tg.TUNABLE:
        assert type(defaults[key]) in (int, float), key
    assert set(tg.KNOB_SCOPE) == set(tg.TUNABLE)
    # Every per-model key the pilot did not have is k or a push knob, so the pilot guard sees it.
    assert set(tg.TUNABLE) - set(TUNABLE_035C38C) == set(tg.PUSH_KNOBS) | {"k"}
    assert tg.PILOT_GRAPHS == GRAPHS_035C38C and set(tg.PILOT_GRAPHS) <= set(tg.GRAPHS)
    assert set(tg.PUSH_KNOBS) <= set(tg.TUNABLE) and set(tg.PENDING_KNOBS) <= set(tg.PUSH_KNOBS)
    for key, default in tg.PUSH_KNOBS.items():
        assert defaults[key] == default and type(defaults[key]) is type(default), key
    for key, default in tg.PUSH_RUN_FLAGS.items():
        assert defaults[key] == default, key
    assert tg.mlp_widths(256, 2) == (256, 64)                         # the pilot MLP
    assert tg.mlp_widths(1024, 3) == (1024, 256, 64) and tg.mlp_widths(64, 4) == (64, 16, 8, 8)


SCOPE_MODEL = {"nn": "mlp", "net": "mlp", "gnn": "gcn", "mlp": "mlp", "lgbm": "lgbm"}


@pytest.mark.parametrize("key, component", sorted(tg.PENDING_KNOBS.items()))
def test_a_pending_knob_stops_and_names_its_component(key, component):
    args = tg.build_parser().parse_args(["--device", "cpu"])
    default = tg.PUSH_KNOBS[key]
    value = default + 1 if isinstance(default, int) else default + 0.5
    model = SCOPE_MODEL[tg.KNOB_SCOPE[key]]
    with pytest.raises(NotImplementedError, match=f"lands with {component}"):
        tg.model_args(f"{model}@{key}={value}", args)
    run_level = copy.copy(args)
    setattr(run_level, key, value)
    with pytest.raises(NotImplementedError, match=f"lands with {component}"):
        tg.model_args(model, run_level)
    assert getattr(tg.model_args(f"{model}@{key}={default}", args), key) == default   # the default is fine


@pytest.mark.parametrize("name", ["enet+mlp@lr=3e-3", "enet+gcn@weight_decay=1e-2", "enet+gin@patience=5",
                                  "mlp@res_lr=1e-3", "gcn@res_patience=5", "mlp@hidden=64", "mlp@layers=3",
                                  "gcn@heads=2", "enet@dropout=0.5", "lgbm@epochs=3", "genet@batch=64",
                                  "senet@lr=1e-2", "enet@lgbm_rounds=10", "mlp@rank=4", "gcn@mlp_width=128",
                                  "enet@huber=1", "lgbm@noise=0.1", "gcn@lgbm_leaves=31", "enet+mlp@skip_init=1",
                                  "mlp@lap_pe=4"])
def test_a_setting_that_does_not_act_on_its_model_is_refused(name):
    with pytest.raises(ValueError, match="does not act on this model"):
        tg.model_args(name, tg.build_parser().parse_args(["--device", "cpu"]))


@pytest.mark.parametrize("name", ["enet+mlp@res_lr=1e-3,res_weight_decay=1e-3,res_patience=5,dropout=0.1",
                                  "gat@heads=2", "gcn@hidden=16,layers=3,batch=64,epochs=5",
                                  "mlp@lr=3e-3,weight_decay=1e-2,dropout=0.5", "lgbm@lgbm_rounds=40",
                                  "enet@k=500", "gcn@k=500", "enet+gcn@epochs=3,batch=32"])
def test_settings_that_act_on_their_model_are_accepted(name):
    tg.model_args(name, tg.build_parser().parse_args(["--device", "cpu"]))


@pytest.mark.parametrize("name", ["mlp@cosine=0.5", "lgbm@lgbm_leaves=31.7", "gcn@hidden=16.5", "mlp@epochs=2.5",
                                  "gcn@k=500.5", "mlp@skip_init=0.9", "lgbm@lgbm_rounds=nan", "gcn@lap_pe=inf"])
def test_an_integer_setting_refuses_a_fraction(name):
    """A non-integer value of an integer setting is refused: int(float()) would read cosine=0.5
    as 0 and lgbm_leaves=31.7 as 31 without a word. A whole number written as a float is fine."""
    args = tg.build_parser().parse_args(["--device", "cpu"])
    with pytest.raises(ValueError, match="whole number"):
        tg.model_args(name, args)
    a = tg.model_args("lgbm@lgbm_leaves=31.0,lgbm_rounds=40", args)
    assert (a.lgbm_leaves, a.lgbm_rounds) == (31, 40) and type(a.lgbm_leaves) is int
    assert tg.model_args("mlp@cosine=1", args).cosine == 1


def test_every_tracked_pilot_model_name_is_still_accepted():
    args = tg.build_parser().parse_args(["--device", "cpu"])
    names = set()
    for path in sorted(RESULTS_DIR.glob("gnn_*/config.json")):        # run configs (in CI: the tracked ones)
        names |= set(json.loads(path.read_text()).get("models", []))
    assert len(names) > 20
    for name in sorted(names):
        tg.model_args(name, args)


def test_a_run_level_push_knob_must_act_on_some_model():
    args = argparse.Namespace(models=["enet", "mlp"], **tg.PUSH_KNOBS)
    tg.check_run_knobs(args)
    args.rank = 4                                                     # GNN only
    with pytest.raises(SystemExit, match="acts on none of the models"):
        tg.check_run_knobs(args)
    args.models.append("gcn_rewired")
    tg.check_run_knobs(args)


# ---------------------------------------------------------------- pilot closed (amendment 1)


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


def freeze(tmp_path, monkeypatch):
    """F2 under the patched results folder: a freeze in push_io's format, taken as committed."""
    import freeze_toy

    freeze_toy.pilot_f2(tmp_path / "results", monkeypatch)


@pytest.mark.parametrize("argv", [
    ("--models", "mlp@huber=0.5"), ("--huber", "0.5", "--models", "mlp"), ("--models", "enet", "gcn@k=500"),
    ("--models", "mlp@mlp_width=128"), ("--models", "gcn@rank=4"), ("--lgbm-leaves", "31", "--models", "lgbm"),
    ("--models", "gcn_signed"), ("--models", "enet+gcn_ageadj_er"), ("--final", "--models", "mlp@noise=0.1"),
    ("--final", "--models", "gcn_signed_rewired"), ("--models", "enet", "gin_anynewkind@lr=1e-3"),
], ids=lambda a: " ".join(a))
def test_push_features_stop_a_pilot_run_before_any_data_is_loaded(no_data, monkeypatch, argv):
    with pytest.raises(SystemExit, match="closed for push features until the F2 freeze"):
        run_main(monkeypatch, *argv)
    assert no_data == []


@pytest.mark.parametrize("argv", [("--rotations", "1"), ("--reps", "0", "1"), ("--family", "G1"), ("--stage", "S2"),
                                  ("--shared-ids", "x.csv"), ("--fold-models", "y.csv"), ("--label-secondary",)])
def test_push_run_flags_need_a_push_mode(no_data, monkeypatch, tmp_path, argv):
    freeze(tmp_path, monkeypatch)                                     # also after F2
    with pytest.raises(SystemExit, match="only for sealed push runs"):
        run_main(monkeypatch, *argv)
    assert no_data == []


@pytest.mark.parametrize("mode", ["--val-only", "--smoke", "--outer-after-f2"])
def test_sealed_push_modes_go_to_main_push_before_any_data_is_loaded(no_data, monkeypatch, mode):
    """Since C4 the push modes enter main_push, whose checks stop this argv (no --family) before
    any data is loaded (tests/test_sealed_mode.py tests the sealed runs themselves)."""
    with pytest.raises(SystemExit, match="names its config family"):
        run_main(monkeypatch, mode, "--models", "enet", "gcn", "--rotations", "0", "1")
    assert no_data == []


def test_after_f2_the_pilot_takes_push_features_once_their_code_exists(no_data, monkeypatch, tmp_path):
    freeze(tmp_path, monkeypatch)
    with pytest.raises(DataLoad):                                     # C5 has landed: huber passes every check
        run_main(monkeypatch, "--models", "mlp@huber=0.5")
    assert no_data == [1]
    no_data.clear()
    with pytest.raises(SystemExit, match="per-model k works only in sealed push runs"):
        run_main(monkeypatch, "--models", "enet", "gcn@k=500")      # fit_models would refuse it after the load
    assert no_data == []
    with pytest.raises(DataLoad):                                     # a per-model k equal to --k passes the guard
        run_main(monkeypatch, "--models", "enet", "gcn@k=500", "--k", "500")
    assert no_data == [1]


@pytest.mark.parametrize("case", ["placeholder", "not json", "a frozen file changed", "not committed"])
@pytest.mark.parametrize("argv", [("--models", "mlp@huber=1"), ("--final", "--models", "gcn_signed"),
                                  ("--huber", "1", "--models", "mlp")], ids=" ".join)
def test_only_a_valid_committed_freeze_opens_the_pilot_paths(no_data, monkeypatch, tmp_path, case, argv):
    """A freeze file that push_io.read_freeze refuses, or one that is not committed, keeps pilot
    and --final runs closed for push features, as the S5 gates are."""
    freeze(tmp_path, monkeypatch)
    root = tmp_path / "results" / "dev_lk_push"
    if case == "placeholder":
        (root / "freeze_F2.json").write_text("{}")
    elif case == "not json":
        (root / "freeze_F2.json").write_text("{")
    elif case == "a frozen file changed":
        with open(root / "selection" / "winners.csv", "a") as fh:
            fh.write("0,0,gnn,x,gcn,1,False,ok\n")
    else:
        monkeypatch.setattr(tg, "freeze_committed", lambda path: False)
    with pytest.raises(SystemExit, match="closed for push features until the F2 freeze"):
        run_main(monkeypatch, *argv)
    assert no_data == []


def test_a_plain_pilot_run_passes_every_check(no_data, monkeypatch):
    with pytest.raises(DataLoad):
        run_main(monkeypatch, "--models", *MODELS, "--hidden", "8", "--seeds", "0")
    assert no_data == [1]


# ---------------------------------------------------------------- reps, rotations and graphs


def test_control_graphs_are_redrawn_per_rep_and_rotation(world):
    args = toy_args(["gcn", "gcn_rewired", "gcn_er", "gcn_empty"])
    with golden_c0.one_thread():
        prep = prep_for(world, args)
        g0 = prep.graphs(0)
        assert prep.graphs(0) is g0                                   # cached
        pilot = tg.build_graphs(prep.kinds, prep.A_tr, prep.cpgs, 10_000 * 0 + 0, args)
        assert g0.keys() == pilot.keys() == {"comethyl", "rewired", "er", "empty"}
        assert all(torch.equal(g0[k][0], pilot[k][0]) for k in g0)    # rep 0 = the pilot's graphs
        g1 = prep.graphs(1)
        assert torch.equal(g1["comethyl"][0], g0["comethyl"][0]) and g1["empty"][0].shape[1] == 0
        assert not torch.equal(g1["rewired"][0], g0["rewired"][0]) and not torch.equal(g1["er"][0], g0["er"][0])
        n = len(prep.cols)
        assert torch.equal(torch.bincount(g1["rewired"][0][0], minlength=n),
                           torch.bincount(g0["comethyl"][0][0], minlength=n))   # degrees kept
        r1 = prep_for(world, args, rotation=1).graphs(0)
        assert torch.equal(r1["comethyl"][0], g0["comethyl"][0])      # same rows, same real graph
        assert not torch.equal(r1["rewired"][0], g0["rewired"][0])


def test_fit_one_uses_the_seeds_of_its_rep_and_rotation(world, monkeypatch):
    args = toy_args(["enet", "mlp", "gcn_rewired"])
    seen = []
    real_seed = torch.manual_seed
    monkeypatch.setattr(torch, "manual_seed", lambda s: (seen.append(s), real_seed(s))[1])
    with golden_c0.one_thread():
        prep = prep_for(world, args, rotation=2)
        seen.clear()
        p_rep1, _ = tg.fit_one(prep, "mlp", args, rep=1)
        assert seen == [tg.model_seed("mlp", 0, 0, rep=1, rotation=2)] * 2   # weights, then fit_nn
        p_again, _ = tg.fit_one(prep, "mlp", args, rep=1)
        p_rep0, _ = tg.fit_one(prep, "mlp", args, rep=0)
        e0, e1 = tg.fit_one(prep, "enet", args)[0], tg.fit_one(prep, "enet", args, rep=2)[0]
        g_info = tg.fit_one(prep, "gcn_rewired", args, rep=1)[1]
    assert np.array_equal(p_rep1["te"], p_again["te"]) and not np.array_equal(p_rep1["te"], p_rep0["te"])
    assert np.array_equal(e0["te"], e1["te"])                         # the ElasticNet has no seed
    assert g_info["n_edges"] == prep.graphs(1)["rewired"][0].shape[1] // 2


# ---------------------------------------------------------------- build_model and the C7 hooks


def ring(n):
    """A ring graph on n nodes (both directions)."""
    src = torch.arange(n)
    return torch.cat([torch.stack([src, (src + 1) % n]), torch.stack([(src + 1) % n, src])], dim=1)


@pytest.mark.parametrize("arch, gkind", [("mlp", None), ("gcn", "comethyl"), ("gin", "rewired"), ("sage", "er"),
                                         ("gat", "comethyl"), ("pna", "empty")])
def test_build_model_builds_the_pilot_model(arch, gkind):
    n, n_extra = 12, 2
    args = toy_args([arch])
    graphs = {"comethyl": (ring(n), None), "rewired": (ring(n), None), "er": (ring(n), None),
              "empty": (torch.empty(2, 0, dtype=torch.long), None)}
    r = np.linspace(0.1, 1.0, n)
    torch.manual_seed(4)
    built = tg.build_model(arch, n, n_extra, args, None if arch == "mlp" else r, graphs, gkind, enet_start=None)
    torch.manual_seed(4)
    if arch == "mlp":
        ref = MLPClock(n, dropout=args.dropout, num_covariates=n_extra, covariate_shift=True)
    else:
        deg = torch.bincount(torch.bincount(ring(n)[1], minlength=n)) if arch == "pna" else None
        ref = GNNClock(n, arch, hidden=args.hidden, num_layers=args.layers, dropout=args.dropout, heads=args.heads,
                       deg=deg, num_covariates=n_extra, reliability=torch.as_tensor(r, dtype=torch.float32))
    assert built.state_dict().keys() == ref.state_dict().keys()
    assert all(torch.equal(v, ref.state_dict()[k]) for k, v in built.state_dict().items())


def test_graph_model_options_add_nothing_for_the_pilot_graphs():
    for kind in tg.PILOT_GRAPHS:
        assert tg.graph_model_options(kind, {}, 10, toy_args(["gcn"])) == {}


def test_relational_layers_are_off_by_default():
    model = GNNClock(10, "gin", hidden=8)
    assert model.relational is False
    assert all(type(m).__name__ != "RelConv" for m in model.modules())
    assert type(model.convs[0]) is type(make_conv("gin", 8))                 # one plain conv per layer


@pytest.mark.parametrize("conv", ["gcn", "gin", "sage", "gat", "pna"])
def test_node_encodings_start_switched_off_and_learn(conv):
    n, B, d = 12, 4, 3
    ei = ring(n)
    kw = {"deg": torch.bincount(torch.bincount(ei[1], minlength=n))} if conv == "pna" else {}
    pe = torch.randn(n, d, generator=torch.Generator().manual_seed(1))
    torch.manual_seed(0)
    plain = GNNClock(n, conv, hidden=8, dropout=0.0, **kw)
    torch.manual_seed(0)
    model = GNNClock(n, conv, hidden=8, dropout=0.0, pe=pe, **kw)
    assert set(model.state_dict()) - set(plain.state_dict()) == {"pe", "pe_proj"}
    for k, v in plain.state_dict().items():                          # pe_proj is created last, at zero
        assert torch.equal(v, model.state_dict()[k]), k
    assert torch.equal(model.pe_proj, torch.zeros(d, 8))
    readout = torch.randn(n, 8, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        plain.readout.copy_(readout)
        model.readout.copy_(readout)
    x = torch.randn(B, n, generator=torch.Generator().manual_seed(3))
    assert torch.allclose(plain.eval()(x, ei), model.eval()(x, ei), atol=1e-6, rtol=0)
    model.train()(x, ei).sum().backward()
    assert model.pe_proj.grad is not None and model.pe_proj.grad.abs().sum() > 0
    assert all(c in CONVS for c in ("gcn", "gin", "sage"))
