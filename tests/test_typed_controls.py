"""Tests for the RGCN controls on the typed graph (protocol_p1.md section 8, 2026-10-23 23:25)."""

import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.utils import to_undirected

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import analyze_controls  # noqa: E402
import train_gnn  # noqa: E402
from analyze_controls import holm, pairs, verdicts  # noqa: E402
from gnn_models import GNNClock  # noqa: E402
from graphs import CorrelationGraph, random_graph_like, shuffle_relations  # noqa: E402

N = 40


def random_relation(n, m, seed):
    g = torch.Generator().manual_seed(seed)
    e = torch.randint(0, n, (2, m), generator=g)
    e = e[:, e[0] != e[1]]
    return to_undirected(e, num_nodes=n)


def pair_sets(ei, et, num_relations=3):
    """{undirected pair: frozenset of relations}, after checking that both directions are stored."""
    out = {}
    for r in range(num_relations):
        e = ei[:, et == r]
        fwd = set(map(tuple, e.T.tolist()))
        assert fwd == {(b, a) for a, b in fwd}, f"relation {r} is not symmetric"
        for a, b in fwd:
            if a < b:
                out.setdefault((a, b), set()).add(r)
    return {k: frozenset(v) for k, v in out.items()}


def typed_graph():
    parts = [random_relation(N, 60, 0), random_relation(N, 40, 1), random_relation(N, 30, 2)]
    parts[1] = to_undirected(torch.cat([parts[1], parts[0][:, :10]], dim=1), num_nodes=N)   # overlaps
    ei = torch.cat(parts, dim=1)
    et = torch.cat([torch.full((e.shape[1],), r) for r, e in enumerate(parts)])
    return ei, et


def test_shuffle_relations_keeps_pairs_counts_and_overlaps():
    ei, et = typed_graph()
    before = pair_sets(ei, et)
    assert any(len(v) > 1 for v in before.values())        # the test graph has overlapping relations
    sei, set_ = shuffle_relations(ei, et, N, 3, seed=5)
    after = pair_sets(sei, set_)
    assert set(after) == set(before)                         # the same CpG pairs
    assert Counter(after.values()) == Counter(before.values())   # same relation sets, so same overlaps
    assert Counter(set_.tolist()) == Counter(et.tolist())   # same edge count per relation
    assert after != before                                   # the labels moved
    again = shuffle_relations(ei, et, N, 3, seed=5)
    assert torch.equal(again[0], sei) and torch.equal(again[1], set_)
    assert pair_sets(*shuffle_relations(ei, et, N, 3, seed=6)) != after


def test_shuffle_relations_on_an_empty_graph():
    ei, et = shuffle_relations(torch.empty(2, 0, dtype=torch.long), torch.empty(0, dtype=torch.long), N, 3)
    assert ei.shape == (2, 0) and et.shape == (0,)


@pytest.fixture
def fake_prior(monkeypatch):
    """knowledge_graph without the data folder: fixed same-gene and STRING relations."""
    rel = {"same_gene": random_relation(N, 40, 11), "string": random_relation(N, 30, 12)}
    monkeypatch.setattr(train_gnn, "knowledge_graph", lambda cpgs, kinds: (rel[kinds[0]], {}))
    g = torch.Generator().manual_seed(3)
    z = torch.randn(300, 4, generator=g)
    A = z.repeat_interleave(N // 4, dim=1) + 0.7 * torch.randn(300, N, generator=g)   # correlated blocks
    return A, [f"cg{i}" for i in range(N)], rel


def test_build_graphs_typed_controls(fake_prior):
    A, names, _ = fake_prior
    args = SimpleNamespace(threshold=0.3, max_degree=5)
    old = train_gnn.build_graphs({"typed"}, A, names, 70_001, args)
    rng = torch.random.get_rng_state()
    new = train_gnn.build_graphs(set(train_gnn.TYPED_GRAPHS), A, names, 70_001, args)
    assert torch.equal(torch.random.get_rng_state(), rng)   # no draw from the global RNG (initial weights)
    for kind in ("typed", "typed_rewired"):                  # unchanged by the new controls
        assert all(torch.equal(a, b) for a, b in zip(old[kind], new[kind]))
    real = pair_sets(*new["typed"])
    ei, et = new["typed_er"]
    for r in range(3):
        m_real = sum(r in v for v in real.values())
        m_er = int(((et == r) & (ei[0] < ei[1])).sum())
        assert abs(m_er - m_real) <= 4 * m_real ** 0.5 + 3, (r, m_real, m_er)   # same expected edge count
    pair_sets(ei, et)                                        # symmetric in every relation
    assert new["typed_empty"][0].shape == (2, 0) and new["typed_empty"][1].shape == (0,)
    sh = pair_sets(*new["typed_shuffled"])
    assert set(sh) == set(real) and Counter(sh.values()) == Counter(real.values())


@pytest.mark.parametrize("graph", ["typed", "typed_rewired", "typed_er", "typed_empty", "typed_shuffled"])
def test_rgcn_runs_on_every_typed_arm(fake_prior, graph):
    A, names, _ = fake_prior
    graphs = train_gnn.build_graphs({graph}, A, names, 70_001, SimpleNamespace(threshold=0.3, max_degree=5))
    assert train_gnn.parse_model(f"rgcn_{graph}") == (False, "rgcn", graph)
    torch.manual_seed(0)
    model = GNNClock(N, "rgcn", hidden=8, num_layers=2)
    out = model(A[:6], *graphs[graph])
    assert out.shape == (6,) and torch.isfinite(out).all()


def test_typed_control_seeds(fake_prior):
    A, names, rel = fake_prior
    args = SimpleNamespace(threshold=0.3, max_degree=5)
    kinds = {"typed_er", "typed_shuffled"}
    a = train_gnn.build_graphs(kinds, A, names, 70_001, args)
    parts = [CorrelationGraph(0.3, 5).fit(A).edge_index_, rel["same_gene"], rel["string"]]
    ei, et = a["typed_er"]
    for r, e in enumerate(parts):    # each relation has its own seed, far from the next fold's
        assert torch.equal(ei[:, et == r], random_graph_like(e, N, seed=70_001 + 1_000_000 * r))
    b = train_gnn.build_graphs(kinds, A, names, 70_002, args)   # drawn again for another seed or fold
    for kind in kinds:
        assert not all(torch.equal(x, y) for x, y in zip(a[kind], b[kind]))


def test_holm_family_has_only_the_three_primary_controls(monkeypatch, tmp_path):
    models = ["enet", "rgcn", "rgcn_typed_rewired", "rgcn_typed_er", "rgcn_typed_empty", "rgcn_typed_shuffled"]
    rng = np.random.default_rng(0)
    idx = pd.MultiIndex.from_product([[0, 1, 2], [f"c{i}" for i in range(10)]], names=["seed", "cohort"])
    tab = pd.DataFrame(rng.normal(4, 1, (len(idx), len(models))), index=idx, columns=models)
    fold = pd.Series([int(c[1:]) % 5 for c in idx.get_level_values("cohort")], index=idx, name="fold")
    n = pd.Series(20, index=[f"c{i}" for i in range(10)])
    monkeypatch.setattr(analyze_controls, "cohort_mae",
                        lambda runs, merge, seeds=None: {"x": (tab, fold, n, {m: 3 for m in models})})
    out = analyze_controls.cohort_table(["x"], False, [], 0.3)
    for _, g in out.groupby("subset"):
        prim = g[g.kind == "control"]
        assert sorted(prim.reference) == sorted(models[2:5])
        assert np.allclose(prim.p_holm, holm(prim.p_cluster.to_numpy()))
        assert g[g.kind == "control_secondary"].p_holm.isna().all()
    note = analyze_controls.cohort_note(out, ["x"], None)
    assert "Reading (section 4, all cohorts): RGCN" in note and "3 seeds" in note
    sub = analyze_controls.cohort_note(out, ["x"], [1, 2])
    assert "seeds 1, 2 only: a sensitivity check, not the reading" in sub and "Reading" not in sub
    analyze_controls.make_cohort_figure(out, tmp_path / "fig.png", 0.3, note)   # draws the secondary arm too
    assert (tmp_path / "fig.png").stat().st_size > 0


def test_graph_note_names_the_graph(monkeypatch, tmp_path):
    for run, models, t, k in (("g", ["enet", "gcn", "gcn_er"], 0.8, 10), ("r", ["enet", "rgcn"], 0.45, 3)):
        (tmp_path / run).mkdir()
        (tmp_path / run / "config.json").write_text(
            f'{{"models": {models!r}, "threshold": {t}, "max_degree": {k}}}'.replace("'", '"'))
    monkeypatch.setattr(analyze_controls, "RESULTS_DIR", tmp_path)
    assert analyze_controls.graph_note(["g"]) == "graph: co-methylation |r| >= 0.8, top 10 partners per CpG"
    assert analyze_controls.graph_note(["r", "missing"]) == (
        "typed graph (co-methylation |r| >= 0.45, top 3 partners per CpG; same gene; STRING)")


def test_rgcn_arms_share_the_model_seed():
    seeds = {train_gnn.model_seed(f"rgcn_{g}" if g != "typed" else "rgcn", 1, 2) for g in train_gnn.TYPED_GRAPHS}
    assert len(seeds) == 1


def test_analysis_pairs_and_reading_rule_for_rgcn():
    models = ["enet", "rgcn", "rgcn_typed_rewired", "rgcn_typed_er", "rgcn_typed_empty", "rgcn_typed_shuffled"]
    kinds = {(m, r): k for m, r, k in pairs(models)}
    assert kinds[("rgcn", "rgcn_typed_shuffled")] == "control_secondary"
    assert [r for (m, r), k in kinds.items() if k == "control"] == models[2:5]
    rows = [{"run": "x", "subset": "all", "kind": k, "model": m, "reference": r, "p_holm": 0.01,
             "mean_diff": 0.5, "equivalent": False} for (m, r), k in kinds.items() if k == "control"]
    rows.append({"run": "x", "subset": "all", "kind": "control_secondary", "model": "rgcn",
                 "reference": "rgcn_typed_shuffled", "p_holm": float("nan"), "mean_diff": -2.0, "equivalent": False})
    v = verdicts(pd.DataFrame(rows))
    assert v.verdict.tolist() == ["the graph helps"]       # the secondary arm does not enter the reading
