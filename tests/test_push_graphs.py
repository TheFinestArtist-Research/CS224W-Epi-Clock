"""Tests for the signed and age-adjusted graphs of the GNN push (S0 component C7) and the Laplacian
node encodings (C7b). All synthetic, on the CPU.

* The age-adjusted graph drops a pair linked only through age and keeps a direct link; it is an
  OLS fit on the training ages.
* Graphs use inner-train rows and ages only: changing validation or test rows changes no graph.
* The signed relations follow the sign of r. Per relation, rewiring keeps the degrees, the
  Erdos-Renyi control keeps the expected edge count, and the shuffled control keeps the pairs.
* The controls draw from their own seeds: no global RNG; drawn again per fold, rotation and rep
  (the P1 rule); never the seed of another kind or unit.
* Relational layers (one conv per sign) give [B] outputs on every arm, also without edges, and
  split each new graph again. Typed graphs on static convs still merge their relations. A "va"
  target (sealed runs) is predicted with the fit's own validation MAE.
* Every kind has a label, a PNA source and its analysis pairs. The names are those of the config
  grids (push_grid.ARMS, S0 amendment 15). Pilot runs still refuse the new kinds before F2
  (amendment 1).
* Laplacian encodings: eigenvectors under the sign rule, zero rows for isolated nodes, zeros for
  a graph without edges, and each arm from its own graph. They draw no random numbers and leave
  the initial weights and output as without them.

The pilot's kinds with default settings are covered by tests/test_golden_c0.py (bitwise).

Run from the repo root::

    python -m pytest tests/test_push_graphs.py -q
"""

import random
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import analyze_controls
import golden_c0
import push_grid as pg
import train_gnn as tg
from gnn_models import GNNClock, RelConv, make_conv
from graphs import (CorrelationGraph, age_adjusted_graph, laplacian_pe, random_graph_like, rewire_degree_preserving,
                    shuffle_relations, signed_relations)
from splits import make_folds

N = 40
NAMES = [f"cg{i}" for i in range(N)]
ARGS = SimpleNamespace(threshold=0.45, max_degree=10)
NEW_KINDS = tg.SIGNED_GRAPHS + tg.AGEADJ_GRAPHS
GSEED = 70_001


# ---------------------------------------------------------------- toy data and helpers


def toy_matrix(seed: int = 0, rows: int = 300):
    """[rows, N] matrix and ages. CpGs 0-9 follow age only (5 up, 5 down); CpGs 10-39 form 6
    blocks of 5 that share a factor independent of age, with signs + + + - -."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randn(rows, generator=g)
    age_part = y[:, None] * torch.tensor([1.0] * 5 + [-1.0] * 5) + 0.4 * torch.randn(rows, 10, generator=g)
    f = torch.randn(rows, 6, generator=g).repeat_interleave(5, dim=1)
    factor_part = f * torch.tensor([1.0, 1, 1, -1, -1]).repeat(6) + 0.5 * torch.randn(rows, 30, generator=g)
    return torch.cat([age_part, factor_part], dim=1), y.numpy().astype(np.float64)


def pairs_of(edge_index: torch.Tensor) -> set:
    """Undirected pairs (a < b) of an edge index, after checking that both directions are stored."""
    fwd = set(map(tuple, edge_index.T.tolist()))
    assert fwd == {(b, a) for a, b in fwd}, "not symmetric"
    return {(a, b) for a, b in fwd if a < b}


def pair_sets(ei: torch.Tensor, et: torch.Tensor, num_relations: int = 2) -> dict:
    """{undirected pair: frozenset of relations}; every relation must be symmetric."""
    out = {}
    for r in range(num_relations):
        for p in pairs_of(ei[:, et == r]):
            out.setdefault(p, set()).add(r)
    return {k: frozenset(v) for k, v in out.items()}


def relation(graph: tuple, r: int) -> torch.Tensor:
    """The edges of relation r of a typed graph (edge_index, edge_type)."""
    return graph[0][:, graph[1] == r]


def all_new_graphs(gseed: int = GSEED, seed: int = 0) -> dict:
    """build_graphs with every new kind on the toy matrix."""
    A, y = toy_matrix(seed)
    return tg.build_graphs(set(NEW_KINDS), A, NAMES, gseed, ARGS, y_tr=y)


def np_state() -> tuple:
    """The global numpy random state, comparable with ==: the key array as bytes and the position
    (one draw moves only the position until the 624 keys are used up)."""
    _, keys, pos, has_gauss, gauss = np.random.get_state()
    return keys.tobytes(), pos, has_gauss, gauss


def rng_states() -> tuple:
    """The global torch, numpy and Python random states."""
    return torch.random.get_rng_state(), np_state(), random.getstate()


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    """One PyTorch thread for the whole module: the toy fits are tiny, and on a busy machine
    threads made prepare_fold about 30 times slower."""
    with golden_c0.one_thread():
        yield


@pytest.fixture(scope="module")
def world():
    """The golden toy world (15 cohorts x 16 samples, 300 CpGs)."""
    return golden_c0.toy_world()


def toy_args(models, *extra):
    """Parsed arguments for toy fits: k 40, 2 epochs, the CPU."""
    return tg.build_parser().parse_args(["--models", *models, "--k", "40", "--epochs", "2", "--device", "cpu",
                                         "--lgbm-jobs", "1", *extra])


def unit_rows(world, seed=0, fold=0):
    """Inner-train, validation and outer-test rows of one pilot unit (as run_fold builds them)."""
    f = world["folds"][f"lso_s{seed}"].to_numpy()
    tr_all, te = np.flatnonzero(f != fold), np.flatnonzero(f == fold)
    hold = make_folds("lso", world["cohorts"][tr_all], world["donors"][tr_all], 6, seed=2000 + 1000 * seed + fold)
    return tr_all[hold != 0], tr_all[hold == 0], te


def prepare(world, models, X=None, age=None, rotation=0):
    """prepare_fold on unit (seed 0, fold 0) with no target rows."""
    tr, va, _ = unit_rows(world)
    age = world["samples"]["Age"].to_numpy(dtype=np.float64) if age is None else age
    return tg.prepare_fold(world["X"] if X is None else X, world["cpgs"], tr, va, {}, "lso", world["cohorts"],
                           world["donors"], age, 0, 0, toy_args(models), rotation=rotation)


UNIT_MODELS = ["gcn", "gcn_rewired", "gcn_empty"] + [f"gcn_{k}" for k in NEW_KINDS]   # every new kind


@pytest.fixture(scope="module")
def prep0(world):
    """Unit (seed 0, fold 0, rotation 0) prepared with every new kind, shared by several tests."""
    return prepare(world, UNIT_MODELS)


# ---------------------------------------------------------------- the age-adjusted graph


def test_the_age_adjusted_graph_drops_a_link_through_age_and_keeps_a_direct_one():
    A, y = toy_matrix()
    co = pairs_of(CorrelationGraph(0.45, 10).fit(A).edge_index_)
    adj = pairs_of(age_adjusted_graph(A, y, 0.45, 10).edge_index_)
    through_age = {(a, b) for a in range(10) for b in range(a + 1, 10)}
    assert through_age <= co                                  # both follow age: linked in comethyl
    assert not through_age & adj and not any(a < 10 for a, _ in adj)
    direct = {(a, b) for a, b in co if a >= 10}               # a shared factor that age does not explain
    assert len(direct) == 6 * 10 and direct == adj
    built = tg.build_graphs({"ageadj"}, A, NAMES, GSEED, ARGS, y_tr=y)
    assert torch.equal(built["ageadj"][0], age_adjusted_graph(A, y, 0.45, 10).edge_index_)
    assert built["ageadj"][1] is None


def test_the_age_adjusted_graph_is_an_ols_fit_on_the_given_rows():
    A, y = toy_matrix(seed=3)
    design = np.column_stack([np.ones(len(y)), y])
    resid = A.double().numpy() - design @ np.linalg.lstsq(design, A.double().numpy(), rcond=None)[0]
    ref = CorrelationGraph(0.3, 10).fit(torch.as_tensor(resid))
    got = age_adjusted_graph(A, y, 0.3, 10)
    assert pairs_of(got.edge_index_) == pairs_of(ref.edge_index_)
    w_ref = dict(zip(map(tuple, ref.edge_index_.T.tolist()), ref.edge_weight_.tolist()))
    w_got = dict(zip(map(tuple, got.edge_index_.T.tolist()), got.edge_weight_.tolist()))
    assert all(abs(w_got[e] - w_ref[e]) < 1e-5 for e in w_ref)   # float32 vs float64
    with pytest.raises(ValueError, match="inner-train rows only"):
        age_adjusted_graph(A, y[:-1])
    with pytest.raises(ValueError, match="need y_tr"):
        tg.build_graphs({"ageadj_er"}, A, NAMES, GSEED, ARGS)


def test_no_validation_or_test_row_changes_a_graph(world, prep0):
    """Graphs come from inner-train rows and ages only (prepare_fold, reps 0 and 1)."""
    tr, va, te = unit_rows(world)
    prep = prep0
    rng = np.random.default_rng(5)
    X = world["X"].copy()
    X[va] = rng.uniform(0, 1, X[va].shape).astype(np.float32)
    X[te] = rng.uniform(0, 1, X[te].shape).astype(np.float32)
    age = world["samples"]["Age"].to_numpy(dtype=np.float64).copy()
    age[va], age[te] = 999.0, 1.0
    poisoned = prepare(world, UNIT_MODELS, X=X, age=age)
    assert np.array_equal(prep.cols, poisoned.cols)
    for rep in (0, 1):
        a, b = prep.graphs(rep), poisoned.graphs(rep)
        assert set(a) == set(b) == {"comethyl", "rewired", "empty"} | set(NEW_KINDS)
        for kind in a:
            assert torch.equal(a[kind][0], b[kind][0]), (rep, kind)
            assert (a[kind][1] is None) == (b[kind][1] is None) and (
                a[kind][1] is None or torch.equal(a[kind][1], b[kind][1])), (rep, kind)
    g = prep.graphs(0)                                        # the test is not vacuous
    assert g["ageadj"][0].shape[1] > 0 and set(g["signed"][1].tolist()) == {0, 1}
    assert pairs_of(g["ageadj"][0]) != pairs_of(g["comethyl"][0])


# ---------------------------------------------------------------- signed graphs and controls


def test_signed_relations_follow_the_sign_of_r():
    A, _ = toy_matrix()
    cg = CorrelationGraph(0.45, 10).fit(A)
    ei, et = tg.build_graphs({"signed"}, A, NAMES, GSEED, ARGS)["signed"]
    weight = dict(zip(map(tuple, cg.edge_index_.T.tolist()), cg.edge_weight_.tolist()))
    assert sorted(map(tuple, ei.T.tolist())) == sorted(weight)          # the same directed edges
    assert et.tolist() == [int(weight[e] < 0) for e in map(tuple, ei.T.tolist())]
    assert Counter(et.tolist()) == {0: 2 * 44, 1: 2 * 61}               # both signs (toy design)
    pair_sets(ei, et)                                                    # each relation is undirected
    pos, neg = signed_relations(cg)
    assert torch.equal(torch.cat([pos, neg], dim=1), ei)


def test_signed_controls_keep_degrees_edge_counts_and_pairs_per_relation():
    g = all_new_graphs()
    real = g["signed"]
    for r in (0, 1):
        e_real, e_rw, e_er = relation(real, r), relation(g["signed_rewired"], r), relation(g["signed_er"], r)
        assert torch.equal(torch.bincount(e_rw[0], minlength=N), torch.bincount(e_real[0], minlength=N))
        assert pairs_of(e_rw) != pairs_of(e_real)                        # rewired, not copied
        m_real, m_er = len(pairs_of(e_real)), len(pairs_of(e_er))
        assert abs(m_er - m_real) <= 4 * m_real ** 0.5 + 3, (r, m_real, m_er)
    before, after = pair_sets(*real), pair_sets(*g["signed_shuffled"])
    assert set(after) == set(before) and after != before                # the same pairs, signs moved
    assert Counter(after.values()) == Counter(before.values())           # the same count per sign
    ei, et = g["signed_empty"]
    assert ei.shape == (2, 0) and et.shape == (0,) and ei.dtype == et.dtype == torch.long
    for kind in tg.SIGNED_GRAPHS:
        assert g[kind][1] is not None and g[kind][0].shape[1] == g[kind][1].shape[0]
        pair_sets(*g[kind])


def test_age_adjusted_controls_keep_degrees_and_edge_counts():
    g = all_new_graphs()
    real = g["ageadj"][0]
    rw, er = g["ageadj_rewired"][0], g["ageadj_er"][0]
    assert torch.equal(torch.bincount(rw[0], minlength=N), torch.bincount(real[0], minlength=N))
    assert pairs_of(rw) != pairs_of(real)
    m_real, m_er = len(pairs_of(real)), len(pairs_of(er))
    assert abs(m_er - m_real) <= 4 * m_real ** 0.5 + 3, (m_real, m_er)
    assert g["ageadj_empty"][0].shape == (2, 0)
    assert all(g[k][1] is None for k in tg.AGEADJ_GRAPHS)


def test_the_new_controls_draw_from_their_own_seeds():
    before = rng_states()
    g = all_new_graphs()
    after = rng_states()
    assert torch.equal(before[0], after[0]) and before[1:] == after[1:]
    seeds = tg.c7_control_seeds(GSEED)
    A, y = toy_matrix()
    signs = signed_relations(CorrelationGraph(0.45, 10).fit(A))
    for r in (0, 1):
        assert torch.equal(relation(g["signed_rewired"], r),
                           rewire_degree_preserving(signs[r], N, seed=seeds["signed_rewired", r]))
        assert torch.equal(relation(g["signed_er"], r), random_graph_like(signs[r], N, seed=seeds["signed_er", r]))
    shuffled = shuffle_relations(*g["signed"], N, 2, seed=seeds["signed_shuffled", None])
    assert all(torch.equal(a, b) for a, b in zip(g["signed_shuffled"], shuffled))
    ageadj = age_adjusted_graph(A, y, 0.45, 10).edge_index_
    assert torch.equal(g["ageadj_rewired"][0], rewire_degree_preserving(ageadj, N, seed=seeds["ageadj_rewired", None]))
    assert torch.equal(g["ageadj_er"][0], random_graph_like(ageadj, N, seed=seeds["ageadj_er", None]))
    again = all_new_graphs()                                              # deterministic
    other = all_new_graphs(gseed=tg.graph_seed(7, 0, rep=1))              # another unit or rep: drawn again
    for kind in NEW_KINDS:
        assert all(torch.equal(a, b) for a, b in zip(g[kind], again[kind]) if a is not None)
        same = all(torch.equal(a, b) for a, b in zip(g[kind], other[kind]) if a is not None)
        assert same == (kind in ("signed", "ageadj") or kind.endswith("_empty")), kind


def test_control_seeds_never_repeat_another_kind_or_unit():
    pilot, new = set(), []
    for s in range(10):
        for f in range(5):
            for rotation in range(10):
                for rep in range(10):
                    g = tg.graph_seed(s, f, rep, rotation)
                    pilot |= {g, g + 1, g + 2, g + 1_000_000, g + 2_000_000}   # rewired/er/typed_* offsets
                    new += list(tg.c7_control_seeds(g).values())
    assert len(set(new)) == len(new) == 10 * 5 * 10 * 10 * 7
    assert not set(new) & pilot
    assert max(new) < 2 ** 31
    offsets = sorted(tg.c7_control_seeds(0).values())
    assert offsets[0] > 2_000_000 + 90_004 and offsets[-1] + 90_004 < 10_000_000   # one rotation block


def test_controls_are_redrawn_per_rep_and_rotation(world, prep0):
    prep = prep0
    rot = prepare(world, UNIT_MODELS, rotation=1)
    for other in (prep.graphs(1), rot.graphs(0)):
        for kind in NEW_KINDS:
            a, b = prep.graphs(0)[kind], other[kind]
            same = torch.equal(a[0], b[0]) and (a[1] is None or torch.equal(a[1], b[1]))
            assert same == (kind in ("signed", "ageadj") or kind.endswith("_empty")), kind


# ---------------------------------------------------------------- relational layers


@pytest.mark.parametrize("conv", ["gcn", "sage"])     # GCN caches its normalization; SAGE does not
def test_relconv_sums_one_conv_per_relation(conv):
    A, _ = toy_matrix()
    ei, et = tg.build_graphs({"signed"}, A, NAMES, GSEED, ARGS)["signed"]
    torch.manual_seed(0)
    rc = make_conv(conv, 8, num_relations=2, relational=True)
    assert isinstance(rc, RelConv) and len(rc.convs) == 2
    x = torch.randn(3, N, 8, generator=torch.Generator().manual_seed(1))
    out = rc(x, ei, et)
    assert torch.equal(out, rc.convs[0](x, ei[:, et == 0]) + rc.convs[1](x, ei[:, et == 1]))
    assert torch.equal(rc(x, ei, et), out)                               # cached split (and GCN norms)
    if conv == "sage":                                                   # the relations are not merged
        assert not torch.allclose(out, rc.convs[0](x, ei) + rc.convs[1](x, ei))
    with pytest.raises(ValueError, match="need edge types"):
        rc(x, ei, None)
    with pytest.raises(ValueError, match="rgcn is relational already"):
        make_conv("rgcn", 8, relational=True)
    model = GNNClock(N, "sage", hidden=8, num_layers=2, relational=True, num_relations=2)
    assert {k for k in model.state_dict() if k.startswith("convs.1.convs.1.")}


def test_relconv_splits_a_new_graph_again():
    """The split cache follows the graph: signed and signed_shuffled have the same edge count and
    differ only in which pair has which sign (SAGE: no normalization cache of its own)."""
    g = all_new_graphs()
    assert g["signed"][0].shape == g["signed_shuffled"][0].shape
    torch.manual_seed(0)
    rc = make_conv("sage", 8, num_relations=2, relational=True)
    x = torch.randn(3, N, 8, generator=torch.Generator().manual_seed(1))
    outs = {}
    for kind in ("signed", "signed_shuffled", "signed"):
        ei, et = g[kind]
        outs[kind] = rc(x, ei, et)
        assert torch.equal(outs[kind], rc.convs[0](x, ei[:, et == 0]) + rc.convs[1](x, ei[:, et == 1])), kind
    assert not torch.allclose(outs["signed"], outs["signed_shuffled"])


@pytest.mark.parametrize("conv", tg.RELATIONAL_ARCHS)
def test_relational_models_run_on_every_signed_arm(conv):
    g = all_new_graphs()
    A, _ = toy_matrix()
    x = A[:5]
    args = toy_args([f"{conv}_signed"], "--hidden", "8")
    for kind in tg.SIGNED_GRAPHS:
        torch.manual_seed(3)
        model = tg.build_model(conv, N, 0, args, None, g, kind, enet_start=None)
        assert model.relational and all(isinstance(c, RelConv) and len(c.convs) == 2 for c in model.convs)
        with torch.no_grad():
            model.readout.normal_()                                       # zero at init: let every layer count
        out = model(x, *g[kind])
        assert out.shape == (5,) and torch.isfinite(out).all(), kind
        if kind == "signed":
            out.sum().backward()
            for layer in model.convs:
                for c in layer.convs:                                     # both signs learn
                    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in c.parameters()), conv


def test_the_arms_of_a_config_start_from_the_same_weights():
    g = all_new_graphs()
    for conv in ("gcn", "gin", "sage", "pna"):
        args = toy_args([f"{conv}_signed"], "--hidden", "8")
        for kinds in (tg.SIGNED_GRAPHS, tg.AGEADJ_GRAPHS):
            states = []
            for kind in kinds:
                torch.manual_seed(tg.model_seed(f"{conv}_{kind}", 0, 0))
                states.append(tg.build_model(conv, N, 0, args, None, g, kind, enet_start=None).state_dict())
            for s in states[1:]:
                assert s.keys() == states[0].keys()
                assert all(torch.equal(v, states[0][k]) for k, v in s.items()), (conv, kinds)
    assert len({tg.model_seed(f"gin_{k}", 1, 2) for k in NEW_KINDS + ("comethyl",)}) == 1


@pytest.mark.parametrize("conv", ["gcn", "gin", "sage", "graphconv"])
def test_typed_graphs_on_static_convs_still_merge(conv):
    g = all_new_graphs()
    A, _ = toy_matrix()
    torch.manual_seed(0)
    model = GNNClock(N, conv, hidden=8)
    with torch.no_grad():
        model.readout.normal_()
    ei, et = g["signed"]
    assert not model.relational
    assert torch.equal(model.eval()(A[:4], ei, et), model(A[:4], ei, None))
    assert torch.equal(model(A[:4], ei, et), model(A[:4], g["signed"][0], torch.zeros_like(et)))


def test_signed_graphs_need_relational_archs():
    for name in ("genet_signed", "senet_signed_er", "rgcn_signed", "enet+rgcn_signed_empty"):
        with pytest.raises(ValueError, match="one conv per sign"):
            tg.parse_model(name)
    for name in ("gcn_signed", "enet+gin_signed_shuffled", "pna_signed_er", "genet_ageadj", "rgcn_ageadj_er"):
        tg.parse_model(name)
    assert tg.graph_model_options("signed_er", {}, N, toy_args(["gcn"])) == {"relational": True, "num_relations": 2}
    assert tg.graph_model_options("ageadj", {}, N, toy_args(["gcn"])) == {}


def test_fit_one_runs_every_new_kind(prep0):
    models = ["gcn_signed", "gin_signed_er", "sage_signed_shuffled", "gcn_signed_empty", "enet+gcn_signed_rewired",
              "gcn_ageadj", "gin_ageadj_rewired", "sage_ageadj_er", "gcn_ageadj_empty", "genet_ageadj"]
    prep = prep0
    store = {"models": {}}
    for rep in (0, 1):
        for name in models:
            preds, info = tg.fit_one(prep, name, prep.args, rep=rep, store=store if rep == 0 else None)
            assert set(preds) == set() and info["k"] == 40 and "n_edges" in info, name
            kind = tg.parse_model(name)[2]
            assert info["n_edges"] == prep.graphs(rep)[kind][0].shape[1] // 2
    assert "convs.0.convs.1.lin.weight" in store["models"]["gcn_signed"]["state_dict"]
    assert not any(".convs." in k for k in store["models"]["gcn_ageadj"]["state_dict"])


def test_fit_one_predicts_the_validation_rows_it_was_scored_on(world):
    """A "va" target, as in sealed push runs: finite ages whose pooled MAE is exactly the fit's own
    validation MAE, so training, early stopping and prediction all use the same graph arm."""
    tr, va, _ = unit_rows(world)
    X = world["X"]
    targets = {"va": lambda cols, fill, c, s, tf=None: tg.prepare_design(X, va, cols, fill, c, s, device="cpu")[0]
               .float()}
    models = ["gcn_signed", "gin_signed_rewired", "sage_signed_shuffled", "sage_ageadj", "gcn_ageadj_er",
              "gin@lap_pe=3"]
    age = world["samples"]["Age"].to_numpy(dtype=np.float64)
    prep = tg.prepare_fold(X, world["cpgs"], tr, va, targets, "lso", world["cohorts"], world["donors"], age, 0, 0,
                           toy_args(models))
    for name in models:
        preds, info = tg.fit_one(prep, name, prep.args)
        assert preds["va"].shape == (len(va),) and np.isfinite(preds["va"]).all(), name
        assert float(np.mean(np.abs(preds["va"] - age[va]))) == info["val_mae"], name


# ---------------------------------------------------------------- names, labels, analysis


def test_every_kind_has_a_label_a_pna_source_and_its_analysis_pair():
    for kind in tg.GRAPHS:
        assert kind in tg.GRAPH_LABELS, kind
        source = tg.PNA_DEG_FROM.get(kind, kind)
        assert source in tg.GRAPHS and source not in tg.PNA_DEG_FROM, kind   # a real graph
    assert analyze_controls.CONTROL_OF == tg.PNA_DEG_FROM                     # same control -> real map
    assert "signed_shuffled" in analyze_controls.SECONDARY_CONTROLS
    assert tg.model_label("enet+gin_signed_er") == "EN + GIN\n(signed, Erdos-Renyi)"
    assert tg.model_label("sage_ageadj", " ") == "GraphSAGE (age-adjusted)"


def test_the_kind_names_are_those_of_the_config_grids():
    arms = {a for v in pg.ARMS.values() for a in v} - {"none"}
    assert arms <= set(tg.GRAPHS)
    assert set(pg.ARMS["signed"]) == set(tg.SIGNED_GRAPHS) and set(pg.ARMS["ageadj"]) == set(tg.AGEADJ_GRAPHS)
    for family, (graph, _, _) in pg.SEC_GRAPHS.items():
        for arch in pg.GNN_ARCHS:
            for arm in pg.ARMS[graph]:
                assert tg.parse_model(f"{arch}_{arm}@k=1000") == (False, arch, arm), family
    assert not set(NEW_KINDS) & set(tg.PILOT_GRAPHS)
    assert set(tg.GRAPHS) == set(tg.PILOT_GRAPHS) | set(NEW_KINDS)


@pytest.mark.parametrize("argv", [("--models", f"gcn_{k}") for k in NEW_KINDS]
                         + [("--models", "gcn@lap_pe=4"), ("--final", "--lap-pe", "4", "--models", "gcn")],
                         ids=lambda a: " ".join(a))
def test_pilot_runs_still_refuse_the_new_kinds_before_f2(monkeypatch, tmp_path, argv):
    monkeypatch.setattr(tg, "RESULTS_DIR", tmp_path)                    # no freeze file there
    args = tg.build_parser().parse_args([*argv, "--device", "cpu"])
    with pytest.raises(SystemExit, match="closed for push features until the F2 freeze"):
        tg.check_pilot_closed(args)


def test_analysis_pairs_and_reading_rule_for_the_secondary_graphs():
    models = ["gcn_signed", "gcn_signed_rewired", "gcn_signed_er", "gcn_signed_empty", "gcn_signed_shuffled",
              "gin_ageadj", "gin_ageadj_rewired", "gin_ageadj_er", "gin_ageadj_empty"]
    kinds = {(m, r): k for m, r, k in analyze_controls.pairs(models)}
    assert kinds == {**{("gcn_signed", f"gcn_signed_{c}"): "control" for c in ("rewired", "er", "empty")},
                     ("gcn_signed", "gcn_signed_shuffled"): "control_secondary",
                     **{("gin_ageadj", f"gin_ageadj_{c}"): "control" for c in ("rewired", "er", "empty")}}
    rows = [{"run": "x", "subset": "all", "kind": k, "model": m, "reference": r, "p_holm": 0.01,
             "mean_diff": 0.5, "equivalent": False} for (m, r), k in kinds.items()]
    v = analyze_controls.verdicts(pd.DataFrame(rows))
    assert dict(zip(v.model, v.verdict)) == {"gcn_signed": "the graph helps", "gin_ageadj": "the graph helps"}


def test_explain_refuses_the_models_it_cannot_rebuild():
    import explain

    for name, lap_pe in (("gcn_signed", 0), ("gin_signed_er", 0), ("gcn", 4)):
        bundle = {"cpgs": NAMES, "models": {name: {"settings": {"lap_pe": lap_pe}, "state_dict": {}}}}
        with pytest.raises(NotImplementedError, match="does not rebuild"):
            explain.cpg_importance(bundle, torch.zeros(3, N), 2)


# ---------------------------------------------------------------- Laplacian encodings (C7b)


def edges(pairs) -> torch.Tensor:
    """Undirected edge index from (a, b) pairs."""
    e = torch.tensor(list(pairs), dtype=torch.long).T
    return torch.cat([e, e.flip(0)], dim=1)


def normalized_laplacian(ei: torch.Tensor, n: int) -> np.ndarray:
    """Reference L = I - D^-1/2 A D^-1/2 on non-isolated nodes, 0 rows for isolated nodes."""
    A = np.zeros((n, n))
    A[ei[0].numpy(), ei[1].numpy()] = 1.0
    deg = A.sum(1)
    inv = np.where(deg > 0, 1 / np.sqrt(np.maximum(deg, 1)), 0.0)
    return np.diag((deg > 0).astype(float)) - inv[:, None] * A * inv[None, :]


def test_laplacian_encodings_are_eigenvectors_under_the_sign_rule():
    n = 18                                       # a path 0-5, a cycle 6-13, isolated nodes 14-17
    ei = edges([(i, i + 1) for i in range(5)] + [(6 + i, 6 + (i + 1) % 8) for i in range(8)])
    pe = laplacian_pe(ei, n, 5)
    assert pe.dtype == torch.float32 and pe.shape == (n, 5)
    L = normalized_laplacian(ei, n)
    vals = np.linalg.eigvalsh(L)
    nonzero = np.sort(vals[vals > 1e-8])[:5]
    V = pe.double().numpy()
    lam = np.einsum("ij,ij->j", V, L @ V)                                   # Rayleigh quotients
    assert np.allclose(lam, nonzero, atol=1e-6)                             # the smallest nonzero eigenvalues
    assert np.allclose(L @ V, V * lam, atol=1e-6) and np.allclose(V.T @ V, np.eye(5), atol=1e-6)
    assert np.all(V[14:] == 0)                                              # isolated nodes: zero rows
    top = np.argmax(np.abs(V), axis=0)
    assert np.all(V[top, np.arange(5)] > 0)                                 # sign rule
    assert torch.equal(pe, laplacian_pe(ei[:, torch.randperm(ei.shape[1])], n, 5))   # edge order does not matter


def test_laplacian_encodings_without_edges_or_with_few_eigenvalues():
    assert torch.equal(laplacian_pe(torch.empty(2, 0, dtype=torch.long), 7, 3), torch.zeros(7, 3))
    pe = laplacian_pe(edges([(1, 3)]), 5, 3)          # one edge: one nonzero eigenvalue (2)
    expected = torch.zeros(5, 3)
    expected[1, 0], expected[3, 0] = 2 ** -0.5, -(2 ** -0.5)               # tie: the lower index is positive
    assert torch.allclose(pe, expected, atol=1e-7)
    assert laplacian_pe(edges([(0, 1)]), 4, 0).shape == (4, 0)


def test_each_arm_gets_the_encodings_of_its_own_graph(prep0, monkeypatch):
    models = ["gcn@lap_pe=4", "gcn_rewired@lap_pe=4", "gcn_empty@lap_pe=4", "gin_signed@lap_pe=4",
              "gin_signed_er@lap_pe=4", "sage_ageadj@lap_pe=4"]
    assert "lap_pe" not in tg.PENDING_KNOBS
    monkeypatch.setattr(tg, "_PE_CACHE", {})                                 # no entries of other tests
    prep = prep0
    store = {"models": {}}
    pes = {}
    for name in models:
        preds, info = tg.fit_one(prep, name, prep.args, store=store)
        kind = tg.parse_model(name)[2]
        pe = store["models"][name]["state_dict"]["pe"]
        assert torch.equal(pe, laplacian_pe(prep.graphs(0)[kind][0], 40, 4)), name
        assert store["models"][name]["settings"]["lap_pe"] == 4
        pes[kind] = pe
    assert not torch.equal(pes["comethyl"], pes["rewired"]) and pes["comethyl"].abs().sum() > 0
    assert torch.equal(pes["empty"], torch.zeros(40, 4))
    opts = tg.graph_model_options("signed_er", prep.graphs(0), 40, tg.model_args("gin_signed_er@lap_pe=4", prep.args))
    assert opts["relational"] and torch.equal(opts["pe"], pes["signed_er"])
    calls = []
    monkeypatch.setattr(tg, "laplacian_pe", lambda *a: calls.append(a) or laplacian_pe(*a))
    ei = prep.graphs(0)["comethyl"][0]
    first = tg.node_encodings(ei, 40, 4)
    again = tg.node_encodings(ei.clone(), 40, 4)                            # cached by content
    assert torch.equal(first, pes["comethyl"]) and torch.equal(again, first) and calls == []
    again.zero_()                                                            # a copy: the cache is safe
    assert torch.equal(tg.node_encodings(ei, 40, 4), pes["comethyl"])
    tg.node_encodings(ei, 40, 3)
    assert len(calls) == 1                                                   # another d: computed


@pytest.mark.parametrize("name", ["gcn", "gin_signed", "sage_ageadj_er"])
def test_laplacian_encodings_draw_no_random_numbers_and_start_switched_off(prep0, monkeypatch, name):
    """With lap_pe, the model has the same initial weights and output as without it (pe_proj starts
    at zero), and computing the encodings draws from no global RNG."""
    monkeypatch.setattr(tg, "_PE_CACHE", {})                                 # computed here, not cached
    _, arch, kind = tg.parse_model(name)
    graphs, x = prep0.graphs(0), prep0.A_va[:4]
    models, after = [], []
    for spec in ("", "@lap_pe=4"):
        torch.manual_seed(5)
        np_before = np_state()
        model = tg.build_model(arch, 40, 0, tg.model_args(name + spec, prep0.args), None, graphs, kind, None)
        after.append(torch.random.get_rng_state())
        assert np_state() == np_before, spec
        with torch.no_grad():
            model.readout.normal_(generator=torch.Generator().manual_seed(2))   # let the node states count
        models.append(model.eval())
    plain, with_pe = models
    assert torch.equal(after[0], after[1])
    extra = set(with_pe.state_dict()) - set(plain.state_dict())
    assert extra == {"pe", "pe_proj"} and with_pe.pe.abs().sum() > 0 and not with_pe.pe_proj.any()
    assert all(torch.equal(v, with_pe.state_dict()[k]) for k, v in plain.state_dict().items())
    assert torch.equal(plain(x, *graphs[kind]), with_pe(x, *graphs[kind]))
