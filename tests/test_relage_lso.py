"""Tests for ``run_relage.py`` (RelAge-GNN on the Kaggle data, leave-study-out; P4).

Toy data on the CPU only. What is checked (rules: reports/plan/protocol_p1.md, section 6 and
the P4 entry of section 8; design items (a)-(i)):

(a) the row-blocked three-graph builder equals the authors' ``make_graph`` (cell 59) for all
    three relations and several block sizes, and the graph rules and threshold semantics;
(b) the degree stand-in equals the authors' degree function (cell 109) per relation;
(c) the authors' gated ``MultiGraphNet`` (cell 116) runs and trains on the real graphs and on
    three empty edge lists, with the real graphs' PNA constants;
(d) the rewired arm rewires each relation on its own (degrees, symmetry, attribute rows kept);
(e) a toy leave-study-out run through the RelAge-style cell 189 (validation group 2, the
    'none' arm with the real degrees, predictions, partition checks);
(f) the hooks label validation/test by function name and end the epoch after test();
(g) resume == an uninterrupted run (RelAge-style loop: 4-step accumulation, test rule);
(h) stop early, resume, stop again;
(i) the real working copy still matches what the hooks assume;
(j) the P4 fit rule (protocol_p1.md section 8, 2026-10-16 13:56 and 15:12): selection and patience
    only from the first epoch with training R2 > 0, the stall window, the initial-weight check,
    dropping a best checkpoint chosen under the old rule, resume == uninterrupted, the stall record;
plus ``main()`` end to end (and resumed) on a toy percent-format copy with RelAge's hook cell
numbers, toy study pickles written by the test, and a toy three-branch PNA model.

Tests that run the authors' code read it from the downloaded notebook (JSON only; sha256
checked against the manifest) and are skipped if it is missing; (i) needs the working copy.
Running these cells follows Leonardo's permission of 2026-10-14. The untrusted ``deg/deg.pt``
and pickles are never loaded.
"""

import contextlib
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.spatial.distance import pdist, squareform

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
sys.path.insert(0, str(AGENT_DIR / "third_party"))
from config import EXTERNAL_DIR  # noqa: E402
import run_graphage as rg  # noqa: E402
import run_relage as rr  # noqa: E402
from relage_patches import (blocked_relage_make_graph_for, closing_show,  # noqa: E402
                            make_relage_graphs_blocked, pna_degree_buffers)
from test_third_party_graph import _toy_input  # noqa: E402

CODE_DIR = EXTERNAL_DIR / "code"
NB = CODE_DIR / "RelAge-GNN" / rr.RELAGE_NB
MANIFEST = CODE_DIR / "RelAge-GNN" / "manifest.json"
needs_copy = pytest.mark.skipif(not rr.COPY.exists(), reason="local RelAge-GNN working copy not found")


# ---------------------------------------------------------------- helpers

def _notebook_cells() -> list:
    """The notebook's cells (JSON only), after checking its sha256 against the manifest."""
    if not NB.exists() or not MANIFEST.exists():
        pytest.skip(f"RelAge-GNN notebook not found: {NB}")
    entry = next(f for f in json.loads(MANIFEST.read_text(encoding="utf-8"))["files"] if f["path"] == rr.RELAGE_NB)
    assert hashlib.sha256(NB.read_bytes()).hexdigest() == entry["sha256"]
    return json.loads(NB.read_text(encoding="utf-8"))["cells"]


def _authors_cell(marker: str, index: int, start: bool = False) -> str:
    """Source of the one code cell that contains (or starts with) ``marker``; it must be ``index``."""
    cells = _notebook_cells()
    hits = []
    for i, c in enumerate(cells):
        src = "".join(c["source"])
        if c["cell_type"] == "code" and (src.lstrip().startswith(marker) if start else marker in src):
            hits.append(i)
    assert hits == [index], f"{marker!r} found in cells {hits}, expected [{index}]"
    return "".join(cells[index]["source"])


def _authors_make_graph(threshold_corr=0.70):
    ns = {"np": np, "torch": torch, "pdist": pdist, "squareform": squareform, "THRESHOLD_CORR": threshold_corr}
    exec(compile(_authors_cell("def make_graph(", rr.GRAPH_DEF_CELL, start=True), "<RelAge cell 59>", "exec"), ns)
    return ns


def _assert_same(a, b):
    assert torch.equal(a[0], b[0]), "edge_index differs"
    assert torch.equal(a[1], b[1]), "edge_attr differs"


def _pairs(ei) -> set:
    return set(zip(ei[0].tolist(), ei[1].tolist()))


def _lso(monkeypatch, tmp_path, arm="real", folds=None, ns=None, **kw):
    """A RelAgeLso with toy outer folds (no fold file needed)."""
    if folds is None:
        folds = pd.DataFrame({"dataset": pd.Series([], dtype=str), "fold": pd.Series([], dtype=int)})
    monkeypatch.setattr(rg, "kaggle_lso_folds", lambda: folds)
    args = SimpleNamespace(lso_fold=0, arm=arm, tag="_t", max_eval=None, order="spartan", graph="blocked",
                           lso_smoke=True, max_epochs=100, patience=20, max_steps=None, resume=False,
                           keep_periodic=False)
    for k, v in kw.items():
        setattr(args, k, v)
    return rr.RelAgeLso({} if ns is None else ns, args, tmp_path)


# ---------------------------------------------------------------- (a) blocked builder == cell 59

@pytest.mark.parametrize("block_rows", [97, 128, 1024])
def test_blocked_graphs_equal_the_authors_cell_59(block_rows):
    ns = _authors_make_graph()
    info, meth = _toy_input()
    with np.errstate(invalid="ignore", divide="ignore"):
        want = ns["make_graph"](info, 0.70, 1e5, meth, None, None)
        got = make_relage_graphs_blocked(info, meth, 0.70, block_rows=block_rows, verbose=False)
        got_ns = blocked_relage_make_graph_for(ns, block_rows=block_rows)(info, 0.70, 1e5, meth, None, None)
    assert len(want) == len(got) == len(got_ns) == 3
    for k in range(3):
        _assert_same(want[k], got[k])
        _assert_same(want[k], got_ns[k])


def test_authors_graph_rules_on_toy_data():
    ns = _authors_make_graph()
    info, meth = _toy_input()
    with np.errstate(invalid="ignore", divide="ignore"):
        (e1, a1), (e2, a2), (e3, a3) = ns["make_graph"](info, 0.70, 1e5, meth, None, None)
        r = np.corrcoef(meth.to_numpy(), rowvar=False)
    chrom, sym = info.Chr.to_numpy(), info.Symbol.to_numpy()
    n = len(info)
    assert e1.shape[1] > 1000, "toy graph too small to be a useful test"
    assert (chrom[e1[0].numpy()] != chrom[e1[1].numpy()]).any()            # G1 crosses chromosomes
    p1, p2, p3 = _pairs(e1), _pairs(e2), _pairs(e3)
    assert p2 and p2 < p1                                                   # G2: strict subset of G1
    assert p2 == {(i, j) for i, j in p1 if chrom[i] == chrom[j]}           # = same-chromosome part of G1
    valid = np.array([isinstance(s, str) for s in sym])
    s = np.where(valid, sym, "").astype(str)
    same = (s[:, None] == s) & valid[:, None] & valid[None, :] & ~np.eye(n, dtype=bool)
    assert p3 and p3 == set(zip(*np.nonzero(same)))                        # G3: same symbol, NaN never
    for e, a in ((e1, a1), (e2, a2), (e3, a3)):
        assert e.dtype == torch.int64 and a.dtype == torch.float32 and a.shape == (e.shape[1], 1)
        assert (e[0] != e[1]).all() and _pairs(e) == {(j, i) for i, j in _pairs(e)}   # no loops, both ways
    assert (a2 == 1).all() and (a3 == 1).all()
    np.testing.assert_array_equal(a1[:, 0].numpy(), r[e1[0].numpy(), e1[1].numpy()].astype(np.float32))


def test_threshold_argument_is_ignored_and_g2_uses_the_literal():
    ns = _authors_make_graph()
    info, meth = _toy_input()
    with np.errstate(invalid="ignore", divide="ignore"):
        base = ns["make_graph"](info, 0.70, 1e5, meth, None, None)
        ns["THRESHOLD_CORR"] = 0.6                                         # the global, read at call time
        want = ns["make_graph"](info, 0.9, 1e5, meth, None, None)          # the argument is ignored
        got = blocked_relage_make_graph_for(ns, block_rows=128)(info, 0.9, 1e5, meth, None, None)
    for k in range(3):
        _assert_same(want[k], got[k])
    assert _pairs(want[0][0]) > _pairs(base[0][0])                         # G1 grows with the global
    _assert_same(want[1], base[1])                                         # G2: literal 0.7
    _assert_same(want[2], base[2])


# ---------------------------------------------------------------- (b) degree stand-in == cell 109

def test_degree_stand_in_equals_the_authors_function(tmp_path, monkeypatch):
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    ns = {"torch": torch}
    src = _authors_cell("def compute_max_in_degree_and_histogram(", 109, start=True)
    exec(compile(src, "<RelAge cell 109>", "exec"), ns)
    info, meth = _toy_input(n_cpg=300, n_samples=50)
    with np.errstate(invalid="ignore", divide="ignore"):
        graphs = make_relage_graphs_blocked(info, meth, 0.70, verbose=False)
    assert all(ei.shape[1] > 0 for ei, _ in graphs)
    data = [Data(x=torch.randn(len(info), 2), y=torch.tensor(1.0),
                 **{f"edge_index{k}": g[0] for k, g in enumerate(graphs, 1)},
                 **{f"edge_attr{k}": g[1] for k, g in enumerate(graphs, 1)}) for _ in range(5)]
    loader = DataLoader(data, batch_size=1)
    lso = _lso(monkeypatch, tmp_path)
    lso.real = tuple(ei for ei, _ in graphs)
    lso.made = [{"ids": [f"s{i}" for i in range(5)]}]
    with pytest.raises(RuntimeError, match="unexpected degree file"):
        lso.degree_stand_in("degree_info.pt")
    degs = lso.degree_stand_in("deg/deg.pt")
    assert lso.real is None and len(degs) == 3
    for k, deg in enumerate(degs, 1):
        max_d, want = ns["compute_max_in_degree_and_histogram"](loader, edge_key=f"edge_index{k}")
        assert torch.equal(deg, want) and lso.degree[f"conv{k}"]["max_target_node"] == max_d
        lin, log = pna_degree_buffers(want)
        rec = lso.degree[f"conv{k}"]
        assert rec["avg_deg_lin"] == float(lin) and rec["avg_deg_log"] == float(log)
    empty = [Data(x=torch.randn(4, 2), y=torch.tensor(1.0), edge_index1=torch.empty(2, 0, dtype=torch.long))
             for _ in range(2)]
    with pytest.raises(RuntimeError):            # why every arm needs the real graphs' degrees
        ns["compute_max_in_degree_and_histogram"](DataLoader(empty, batch_size=1), edge_key="edge_index1")
    lso.real = None
    with pytest.raises(RuntimeError, match="before the graphs"):
        lso.degree_stand_in("deg/deg.pt")


# ---------------------------------------------------------------- (c) the authors' model

def _toy_relations(n=40, seed=3):
    """Three symmetric relations like cell 59's: G1 random pairs (attribute r), G2 a subset (1), G3 cliques (1)."""
    rng = np.random.default_rng(seed)
    pairs = set()
    while len(pairs) < 120:
        a, b = rng.integers(0, n, 2)
        if a != b:
            pairs.add((min(a, b), max(a, b)))
    p1 = np.array(sorted(pairs))
    p2 = p1[rng.random(len(p1)) < 0.4]
    groups = rng.integers(0, 6, n)
    p3 = np.array([(i, j) for i in range(n) for j in range(i + 1, n) if groups[i] == groups[j]])

    def both(p, attr):
        ei = torch.from_numpy(np.concatenate([p, p[:, ::-1]]).T.copy()).long()
        return ei, torch.from_numpy(np.concatenate([attr, attr]).reshape(-1, 1)).float()
    return (both(p1, rng.uniform(-1, 1, len(p1))), both(p2, np.ones(len(p2))), both(p3, np.ones(len(p3))))


def test_authors_model_trains_on_real_and_empty_graphs():
    from torch_geometric.nn import PNAConv
    n = 40
    ns = {"torch": torch, "F": torch.nn.functional, "PNAConv": PNAConv, "INPUT_DIM": 10, "number_of_cpgs": n}
    exec(compile(_authors_cell("class MultiGraphNet(", 116), "<RelAge cell 116>", "exec"), ns)
    real = _toy_relations(n)
    none = [(torch.empty((2, 0), dtype=torch.long), torch.empty((0, 1))) for _ in range(3)]
    degs = [rg.authors_degree_histogram(ei, 5)[1] for ei, _ in real]
    x, batch = torch.randn(n, 10), torch.zeros(n, dtype=torch.long)
    torch.manual_seed(0)
    model = ns["MultiGraphNet"](*degs)
    assert hasattr(model, "gate")                                          # the gated class (D2)
    for k, deg in enumerate(degs, 1):
        lin, log = pna_degree_buffers(deg)
        agg = getattr(model, f"conv{k}").aggr_module
        assert torch.equal(agg.avg_deg_lin, lin) and torch.equal(agg.avg_deg_log, log)
    outs = {}
    for name, graphs in (("real", real), ("none", none)):
        flat = [t for pair in graphs for t in pair]
        model.train()
        model.zero_grad()
        out = model(x, *flat, batch)
        assert out.shape == (1,) and torch.isfinite(out).all()
        out.sum().backward()
        grads = [p.grad for p in model.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads), name
        model.eval()
        with torch.no_grad():
            outs[name] = model(x, *flat, batch)
    assert torch.isfinite(outs["none"]).all() and not torch.equal(outs["real"], outs["none"])
    with pytest.raises(Exception):                                         # why 'none' passes [0, 1] attributes
        model(x, *[t if i % 2 == 0 else None for i, t in enumerate(t for p in none for t in p)], batch)


# ---------------------------------------------------------------- (d) arms

def _toy_graph_inputs(n_cpg=300, n_samples=50):
    info, meth = _toy_input(n_cpg=n_cpg, n_samples=n_samples)
    info["IlmnID"] = list(meth.columns)
    return info, meth


def test_rewired_arm_rewires_each_relation(tmp_path, monkeypatch):
    info, meth = _toy_graph_inputs()
    ns = {"THRESHOLD_CORR": 0.70}
    lso = _lso(monkeypatch, tmp_path, arm="rewired", ns=ns)
    with np.errstate(invalid="ignore", divide="ignore"):
        real = make_relage_graphs_blocked(info, meth, 0.70, verbose=False)
        out = lso.wrap_make_graph(blocked_relage_make_graph_for(ns, block_rows=64))(info, 0.70, 1e5, meth, None, None)
    n = len(info)
    for k, ((ei, ea), (ei2, ea2)) in enumerate(zip(real, out), 1):
        s, t = ei2.numpy()
        assert ei2.shape == ei.shape and ea2.shape == ea.shape and ea2.dtype == ea.dtype
        assert np.array_equal(np.bincount(s, minlength=n), np.bincount(ei[0].numpy(), minlength=n))
        assert np.array_equal(np.bincount(t, minlength=n), np.bincount(ei[1].numpy(), minlength=n))
        assert (s != t).all() and len(set(zip(s, t))) == len(s) and set(zip(s, t)) == set(zip(t, s))
        fwd_real, fwd_new = np.sort(ea.numpy()[(ei[0] < ei[1]).numpy()], 0), np.sort(ea2.numpy()[s < t], 0)
        assert np.array_equal(fwd_real, fwd_new)                            # attribute rows permuted
        rec = lso.graph["arm"][f"G{k}"]
        assert rec["rewiring"]["degrees_equal"] and rec["n_edges"] == ei.shape[1]
        assert rec["rewiring"]["pairs_unchanged"] < 0.5 * rec["rewiring"]["undirected_pairs"], k
        assert lso.graph["real"][f"G{k}"]["n_edges"] == ei.shape[1]
    assert lso.graph["real"]["G2"]["subset_of_G1"] is True
    assert 0 < lso.graph["real"]["G1"]["cross_chromosome_share"] < 1
    assert all(torch.equal(a, b) for a, (b, _) in zip(lso.real, real))   # real graphs kept for the degrees
    with pytest.raises(RuntimeError, match="second time"):
        lso.wrap_make_graph(lambda *a: real)(info, 0.70, 1e5, meth, None, None)


def test_none_and_real_arms_and_the_node_order_check(tmp_path, monkeypatch):
    info, meth = _toy_graph_inputs(n_cpg=120, n_samples=40)
    ns = {"THRESHOLD_CORR": 0.70}
    with np.errstate(invalid="ignore", divide="ignore"):
        real = make_relage_graphs_blocked(info, meth, 0.70, verbose=False)
        none = _lso(monkeypatch, tmp_path, arm="none", ns=ns).wrap_make_graph(lambda *a: real)(
            info, 0.7, 1e5, meth, None, None)
        same = _lso(monkeypatch, tmp_path, arm="real", ns=ns).wrap_make_graph(lambda *a: real)(
            info, 0.7, 1e5, meth, None, None)
    for (ei, ea), (ei0, ea0), (eir, ear) in zip(none, real, same):
        assert ei.shape == (2, 0) and ei.dtype == torch.int64 and ea.shape == (0, 1) and ea.dtype == torch.float32
        assert eir is ei0 and ear is ea0
    shuffled = info.iloc[::-1]
    with pytest.raises(RuntimeError, match="different orders"):
        _lso(monkeypatch, tmp_path, ns=ns).wrap_make_graph(lambda *a: real)(shuffled, 0.7, 1e5, meth, None, None)


# ---------------------------------------------------------------- (e) toy leave-study-out run

CELL77_LIKE = """
from sklearn.model_selection import train_test_split
train_frames, test_frames = [], []
for df in study_files:
    df = select(df)
    if len(df) <= 0:
        continue
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    train_frames.append(train_df)
    test_frames.append(test_df)
train_combined = pd.concat(train_frames)
test_combined = pd.concat(test_frames)
train_data, val_data = train_test_split(train_combined, test_size=0.2, random_state=42)
"""

CELL189_RELAGE_LIKE = """
desired_fold=4
def cross_validation_training(param_grid, data_list, test_data, num_epochs=200, k=5):
    for params in [param_grid]:
        kf = KFold(n_splits=k, shuffle=True, random_state=42)
        best_test_loss = float('inf')
        for fold, (train_index, val_index) in enumerate(kf.split(data_list)):
            if fold!=desired_fold:
                continue
            train_data = data_list.iloc[train_index,:].sample(frac=1)
            val_data = data_list.iloc[val_index,:]
            test_combined = test_data
            X_train=train_data.drop(columns=["age",'gender','dataset','tissue_type']).astype('float')
            y_train=train_data.age
            X_test=test_combined.drop(columns=["age",'gender','dataset','tissue_type']).astype('float')
            y_test=test_combined.age
            X_val=val_data.drop(columns=["age",'gender','dataset','tissue_type']).astype('float')
            y_val=val_data.age
            edge_data = make_graph(filtered_information, THRESHOLD_CORR, 1e5, X_train, None, None)
            train_loader = data_loader_maker(X_train, y_train, edge_data, filtered_information, batch_size=1)
            test_loader = data_loader_maker(X_test, y_test, edge_data, filtered_information, batch_size=1)
            val_loader = data_loader_maker(X_val, y_val, edge_data, filtered_information, batch_size=1)
            criterion = torch.nn.MSELoss()
            deg1, deg2, deg3 = load_degree_info_torch('deg/deg.pt')
            model = MultiGraphNet(deg1, deg2, deg3).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])
            scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.4, patience=4, min_lr=1e-11)
            for epoch in range(1, num_epochs + 1):
                loss = train(train_loader, model, optimizer, criterion, epoch)
                val_loss, val_metric = test2(val_loader, model, criterion, val_data.gender.tolist(), epoch)
                test_loss, test_metric = test(test_loader, model, criterion, test_combined.gender.tolist(), epoch)
                if  test_loss < best_test_loss:
                    best_test_loss = test_loss
                    torch.save(model.state_dict(), f'Ablation_G1/best_model{fold}_thre_{THRESHOLD_CORR}.pth')
                    val_metric.to_csv(f'Ablation_G1/val_metric_results_fold_{fold}.csv')
                elif epoch % 50 == 0:
                    torch.save(model.state_dict(), f"Ablation_G1/checkpoint_fold{fold}_thres_{THRESHOLD_CORR}.pth")
"""


class _ToyMultiGraphNet(torch.nn.Module):
    """Three PNA branches (conv1-3, one per relation) and a pooled linear head; batch size 1."""

    def __init__(self, deg1, deg2, deg3):
        super().__init__()
        from torch_geometric.nn import PNAConv
        kw = dict(aggregators=["mean", "max"], scalers=["identity", "amplification"], edge_dim=1, towers=1)
        self.conv1, self.conv2, self.conv3 = (PNAConv(1, 4, deg=d, **kw) for d in (deg1, deg2, deg3))
        self.head = torch.nn.Linear(4, 1)

    def forward(self, x, ei1, ea1, ei2, ea2, ei3, ea3, batch):
        h = self.conv1(x, ei1, ea1) + self.conv2(x, ei2, ea2) + self.conv3(x, ei3, ea3)
        return self.head(torch.relu(h).mean(0, keepdim=True)).flatten()


def _toy_studies(n_cpg=24, sizes=(12, 9, 14, 10, 11, 8, 13, 9, 12, 10, 11, 9, 14, 10, 12), seed=0):
    rng = np.random.default_rng(seed)
    n = sum(sizes)
    f = rng.normal(size=(n, 3))
    load = rng.normal(size=(3, n_cpg)) * (rng.random((3, n_cpg)) < 0.6)
    beta = 1 / (1 + np.exp(-(f @ load + 0.4 * rng.normal(size=(n, n_cpg)))))
    cpgs = [f"cg{i:08d}" for i in range(n_cpg)]
    frame = pd.DataFrame(beta, columns=cpgs, index=[f"GSM{i:05d}" for i in rng.permutation(n)])
    frame["age"] = 20 + 40 * beta[:, 0] + rng.normal(scale=2, size=n)
    frame["gender"] = rng.choice(["M", "F"], n)
    frame["dataset"] = np.repeat([f"S{i:02d}" for i in range(len(sizes))], sizes)
    frame["tissue_type"] = "blood"
    info = pd.DataFrame({"IlmnID": cpgs, "Chr": rng.choice(["1", "2"], n_cpg),
                         "Symbol": rng.choice(np.array(["A", "B", "C", np.nan], dtype=object), n_cpg)})
    return frame, info


def _toy_train(loader, model, optimizer, criterion, epoch):
    """Like cell 120: batch size 1, gradient accumulation over 4, a step on the last partial group."""
    model.train()
    total = 0.0
    for i, data in enumerate(loader):
        if i % 4 == 0:
            optimizer.zero_grad()
        out = model(data.x, data.edge_index1, data.edge_attr1, data.edge_index2, data.edge_attr2,
                    data.edge_index3, data.edge_attr3, data.batch)
        loss = criterion(out, data.y.flatten()) / 4
        loss.backward()
        if (i + 1) % 4 == 0 or (i + 1) == len(loader):
            optimizer.step()
        total += loss.item() * 4
    return total / len(loader.dataset)


def _toy_eval_factory():
    @torch.no_grad()
    def evaluate(loader, model, criterion, gender=None, epoch=None):
        model.eval()
        err = 0.0
        for data in loader:
            out = model(data.x, data.edge_index1, data.edge_attr1, data.edge_index2, data.edge_attr2,
                        data.edge_index3, data.edge_attr3, data.batch)
            err += (out - data.y).abs().sum().item()
        return err / len(loader.dataset), pd.DataFrame({"MAE": [0.0]})
    return evaluate


def test_toy_lso_run_uses_group_2_real_degrees_and_scores_the_chosen_model(tmp_path, monkeypatch):
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    monkeypatch.setattr(torch, "save", torch.save)   # restored after the test
    monkeypatch.chdir(tmp_path)                      # the authors' code writes Ablation_G1/ to its cwd
    (tmp_path / "Ablation_G1").mkdir()
    frame, info = _toy_studies()
    order = sorted(frame.dataset.unique())
    folds = pd.DataFrame({"dataset": frame.dataset, "fold": frame.dataset.map({d: i % 3 for i, d in enumerate(order)})},
                         index=frame.index)
    studies = [frame[frame.dataset == d] for d in order]

    def maker(X_, y_, edge_data, filtered_information, batch_size=1):
        (e1, a1), (e2, a2), (e3, a3) = edge_data
        graphs = [Data(x=torch.tensor(X_.iloc[r].to_numpy(), dtype=torch.float32).reshape(-1, 1),
                       y=torch.tensor(float(y_.iloc[r])), edge_index1=e1, edge_attr1=a1, edge_index2=e2,
                       edge_attr2=a2, edge_index3=e3, edge_attr3=a3) for r in range(len(X_))]
        return DataLoader(graphs, batch_size=batch_size, shuffle=False)

    ns = {"pd": pd, "torch": torch, "study_files": studies, "select": lambda d: d, "DataLoader": DataLoader,
          "device": torch.device("cpu"), "MultiGraphNet": _ToyMultiGraphNet, "ReduceLROnPlateau": ReduceLROnPlateau,
          "filtered_information": info, "THRESHOLD_CORR": 0.70, "train": _toy_train, "test": _toy_eval_factory(),
          "test2": _toy_eval_factory(), "data_loader_maker": maker,
          "load_degree_info_torch": lambda path: (None, None, None)}
    lso = _lso(monkeypatch, tmp_path, arm="none", folds=folds, ns=ns, max_epochs=4)
    lso.before_data_cell()
    exec(compile(CELL77_LIKE, "<cell 77 like>", "exec"), ns)
    lso.after_data_cell()
    assert list(ns["test_combined"].index) == [i for i in pd.concat(studies).index if folds.fold[i] == 0]
    captured = []

    def builder(*a):
        out = blocked_relage_make_graph_for(ns, block_rows=7)(*a)
        captured.append(out)
        return out
    ns["make_graph"] = lso.wrap_make_graph(builder)
    exec(compile(CELL189_RELAGE_LIKE, "<cell 189 like>", "exec"), ns)
    hooks = rr.RelAgeHooks(ns, lso.args, tmp_path, tmp_path / "log.csv")
    hooks.install()
    lso.install_training_patches()
    assert ns["desired_fold"] == 2 and ns["KFold"] is rg.StudyKFold      # the override gives group 2
    with pytest.raises(rg.StopTraining, match="epoch cap 4"):
        ns["cross_validation_training"]({"lr": 0.01}, ns["train_combined"], ns["test_combined"])
    real = captured[0]
    assert all(ei.shape[1] > 0 for ei, _ in real)
    assert all(lso.graph["arm"][f"G{k}"]["n_edges"] == 0 for k in (1, 2, 3))
    n_inner = len(lso.made[0]["ids"])
    for k, deg in enumerate(lso.degree_vectors):                         # 'none' gets the REAL degrees
        assert torch.equal(deg, rg.authors_degree_histogram(real[k][0], n_inner)[1])
    assert len(hooks.hist["val_mae"]) == 4 and (tmp_path / "Ablation_G1" / "best_model2_thre_0.7.pth").exists()
    best_epoch = int(np.argmin(hooks.hist["val_mae"])) + 1
    hooks.hist["test_mae"][best_epoch - 1] += 0.5                       # the log no longer matches the model
    lso.args.lso_smoke = False
    with pytest.raises(RuntimeError, match="differs from the logged"):   # refused in a protocol run
        lso.final_eval(hooks, {"wall_s_total": 0.0})
    hooks.hist["test_mae"][best_epoch - 1] -= 0.5
    lso.args.lso_smoke = True
    assert not (tmp_path / "summary_f0_none_t.json").exists()
    summary = lso.final_eval(hooks, {"wall_s_total": 0.0})
    pred = pd.read_csv(tmp_path / "predictions_f0_none_t.csv.gz")
    val_ids = rg.StudyKFold.seen[2]
    assert list(pred.columns) == ["fold", "arm", "sample", "dataset", "age", "pred", "split", "epoch"]
    assert list(pred[pred.split == "val"]["sample"]) == val_ids
    assert list(pred[pred.split == "test"]["sample"]) == list(ns["test_combined"].index)
    assert set(val_ids) == set(ns["train_combined"].index) - set(lso.made[0]["ids"])
    np.testing.assert_allclose(pred["age"].to_numpy(), frame.loc[pred["sample"], "age"].to_numpy())
    assert (pred["dataset"].to_numpy() == frame.loc[pred["sample"], "dataset"].to_numpy()).all()
    chosen = int(np.argmin(hooks.hist["val_mae"])) + 1
    assert summary["chosen_epoch"] == chosen and (pred["epoch"] == chosen).all()
    assert summary["max_abs_diff_vs_log"] < 1e-4                         # rescoring == the logged epoch
    assert summary["inner_validation"]["group"] == 2 and summary["inner_validation"]["n_val"] == len(val_ids)
    assert set(summary["inner_validation"]["val_studies"]).isdisjoint(summary["test_studies"])
    assert all(v["equal_ours"] for v in summary["degree"]["model_buffers"].values())
    assert summary["timing"]["measured_epochs"] == [1, 2, 3, 4] and summary["stop_reason"] == "epoch cap 4"
    log = pd.read_csv(tmp_path / "log.csv")
    assert list(log.columns) == ["epoch", *rr.HIST_KEYS] and list(log.epoch) == [1, 2, 3, 4]
    assert (tmp_path / "summary_f0_none_t.json").exists()


# ---------------------------------------------------------------- (f)-(h) training hooks

def _draw():
    """One torch CPU RNG draw, as each pass over a DataLoader takes."""
    return torch.randint(0, 2 ** 31 - 1, (1,))


class _Loader(tuple):
    """(x, y) tensors with a ``.dataset`` like a DataLoader's (the hooks count its rows)."""

    @property
    def dataset(self):
        return self[0]


def _relage_like_ns(val_seq=None, test_seq=None):
    """train/test2/test with the authors' signatures; test2 is validation, test is the test set."""
    from torch.optim.lr_scheduler import ReduceLROnPlateau

    def train(loader, model, optimizer, criterion, epoch):
        model.train()
        x, y = loader
        _draw()
        total = 0.0
        for i in range(len(x)):
            if i % 4 == 0:
                optimizer.zero_grad()
            out = model(x[i:i + 1]).flatten()
            # dropout draws from the torch RNG, so a resume must restore the RNG state
            loss = (criterion(out, y[i:i + 1]) + 0.01 * torch.nn.functional.dropout(out, 0.5).sum()) / 4
            loss.backward()
            if (i + 1) % 4 == 0 or (i + 1) == len(x):
                optimizer.step()
            total += loss.item() * 4
        return total / len(x)

    def evaluator(seq):
        @torch.no_grad()
        def evaluate(loader, model, criterion, gender=None, epoch=None):
            x, y = loader
            _draw()
            mae = float((model(x).flatten() - y).abs().mean())
            return (seq[epoch - 1] if seq else mae), pd.DataFrame({"MAE": [0.0]})
        return evaluate
    return {"train": train, "test2": evaluator(val_seq), "test": evaluator(test_seq),
            "ReduceLROnPlateau": ReduceLROnPlateau, "DataLoader": None}


def _relage_like_loop(ns, run_dir, num_epochs=7, snapshots=None):
    """Same structure as RelAge's cross_validation_training loop (cell 189), on toy tensors."""
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    ns["ReduceLROnPlateau"](opt, mode="min", factor=0.4, patience=4, min_lr=1e-11)   # created, never stepped
    crit = torch.nn.MSELoss()
    g = torch.Generator().manual_seed(1)
    xs = torch.randn(40, 3, generator=g)
    ys = xs @ torch.tensor([1.0, -2.0, 0.5]) + 0.1 * torch.randn(40, generator=g)
    tr, va, te = _Loader((xs[:22], ys[:22])), _Loader((xs[22:30], ys[22:30])), _Loader((xs[30:], ys[30:]))
    # 22 training rows: the last accumulation group is partial
    best_test, saves = float("inf"), []
    for epoch in range(1, num_epochs + 1):
        ns["train"](tr, model, opt, crit, epoch)
        val_loss, val_metric = ns["test2"](va, model, crit, None, epoch)
        test_loss, test_metric = ns["test"](te, model, crit, None, epoch)
        if snapshots is not None:
            snapshots.append({k: v.clone() for k, v in model.state_dict().items()})
        if test_loss < best_test:
            best_test = test_loss
            torch.save(model.state_dict(), run_dir / "best_model2_thre_0.7.pth")
            val_metric.to_csv(run_dir / "val_metric.csv")
            test_metric.to_csv(run_dir / "test_metric.csv")
            saves.append(epoch)
        elif epoch % 3 == 0:
            torch.save(model.state_dict(), run_dir / "checkpoint_fold2_thres_0.7.pth")
    return model, saves


def _hooks(ns, run_dir, resume=False, max_epochs=100, patience=100):
    args = SimpleNamespace(resume=resume, max_epochs=max_epochs, patience=patience, max_steps=None,
                           max_eval=None, keep_periodic=False)
    hooks = rr.RelAgeHooks(ns, args, run_dir, run_dir / "log.csv")
    hooks.install()
    return hooks


def test_hooks_label_by_function_and_end_the_epoch_after_test(tmp_path, monkeypatch):
    monkeypatch.setattr(torch, "save", torch.save)   # restored after the test
    val_seq, test_seq = [5.0, 3.0, 4.0, 4.5], [1.0, 2.0, 0.5, 0.7]       # test is always smaller
    ns = _relage_like_ns(val_seq, test_seq)
    hooks = _hooks(ns, tmp_path, max_epochs=4)
    snaps = []
    with pytest.raises(rg.StopTraining, match="epoch cap 4"):
        _relage_like_loop(ns, tmp_path, num_epochs=6, snapshots=snaps)
    assert hooks.hist["val_mae"] == val_seq and hooks.hist["test_mae"] == test_seq
    assert hooks.hist["their_rule_saved"] == [True, False, True, False]  # the authors' rule follows test
    assert len(pd.read_csv(tmp_path / "log.csv")) == 4 and len(hooks.timing) == 4   # one epoch end each
    best = torch.load(tmp_path / "ours_best_val.pth", weights_only=True)
    for k in best:                                                       # ours follows validation (epoch 2)
        assert torch.equal(best[k], snaps[1][k]) and not torch.equal(best[k], snaps[2][k])
    with pytest.raises(RuntimeError, match="never steps"):
        hooks.scheduler.step(1.0)
    # test() before test2() in an epoch, or outside the loop, is refused
    hooks.cur_epoch, hooks.val_epoch = 9, 8
    with pytest.raises(RuntimeError, match="before test2"):
        ns["test"](None, None, None, None, 9)
    with pytest.raises(RuntimeError, match="outside the training loop"):
        ns["test2"](None, None, None, None, 3)
    assert ns["test2"].__name__ == "test2" and ns["test"].__name__ == "test"


def test_resume_reproduces_an_uninterrupted_run(tmp_path, monkeypatch):
    monkeypatch.setattr(torch, "save", torch.save)   # restored after the test
    real_save = torch.save

    def run(run_dir, max_epochs, resume=False):
        run_dir.mkdir(exist_ok=True)
        ns = _relage_like_ns()
        hooks = _hooks(ns, run_dir, resume=resume, max_epochs=max_epochs)
        try:
            model, saves = _relage_like_loop(ns, run_dir)
        except rg.StopTraining:
            model, saves = None, None
        finally:
            torch.save = real_save
        return hooks, model, saves

    full, model_full, saves_full = run(tmp_path / "full", 7)
    _, model_none, _ = run(tmp_path / "split", 3)
    assert model_none is None and (tmp_path / "split" / "ours_last.pth").exists()
    part, model_part, saves_part = run(tmp_path / "split", 7, resume=True)
    assert part.resumed_from == 3 and [t["epoch"] for t in part.timing] == [4, 5, 6, 7]
    assert full.hist["val_mae"] == pytest.approx(part.hist["val_mae"], abs=1e-6)
    assert full.hist["test_mae"] == pytest.approx(part.hist["test_mae"], abs=1e-6)
    assert full.hist["their_rule_saved"] == part.hist["their_rule_saved"]
    assert saves_full == saves_part and saves_full                        # the test rule, replayed exactly
    for f in ("best_model2_thre_0.7.pth", "ours_best_val.pth"):
        a_sd = torch.load(tmp_path / "full" / f, weights_only=True)
        b_sd = torch.load(tmp_path / "split" / f, weights_only=True)
        for k in a_sd:
            torch.testing.assert_close(a_sd[k], b_sd[k], rtol=0, atol=1e-6)
    for a, b in zip(model_full.state_dict().values(), model_part.state_dict().values()):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    assert not (tmp_path / "full" / "checkpoint_fold2_thres_0.7.pth").exists()   # periodic file not kept
    log = pd.read_csv(tmp_path / "split" / "log.csv")
    assert list(log.epoch) == list(range(1, 8)) and list(log.columns) == ["epoch", *rr.HIST_KEYS]


def test_resume_refuses_a_best_checkpoint_that_ours_last_does_not_know(tmp_path, monkeypatch):
    monkeypatch.setattr(torch, "save", torch.save)   # restored after the test
    real_save = torch.save
    ns = _relage_like_ns()
    hooks = _hooks(ns, tmp_path, max_epochs=4)
    try:
        with pytest.raises(rg.StopTraining):
            _relage_like_loop(ns, tmp_path)
    finally:
        torch.save = real_save
    best_path = tmp_path / "ours_best_val.pth"
    state = torch.load(tmp_path / "ours_last.pth", weights_only=True)
    assert state["best_epoch"] == hooks.best_epoch == int(np.argmin(hooks.hist["val_mae"])) + 1
    assert state["best_sha256"] == rr.file_sha256(best_path)
    args = SimpleNamespace(resume=True, max_epochs=8, patience=100, max_steps=None, max_eval=None)
    assert rr.RelAgeHooks(_relage_like_ns(), args, tmp_path, tmp_path / "log.csv").best_epoch == state["best_epoch"]
    best = torch.load(best_path, weights_only=True)
    real_save({k: v + 1 for k, v in best.items()}, best_path)            # a newer best file, as after a stop
    with pytest.raises(RuntimeError, match="cannot be resumed safely"):  # between the two saves
        rr.RelAgeHooks(_relage_like_ns(), args, tmp_path, tmp_path / "log.csv")
    best_path.unlink()
    with pytest.raises(RuntimeError, match="cannot be resumed safely"):
        rr.RelAgeHooks(_relage_like_ns(), args, tmp_path, tmp_path / "log.csv")
    real_save({**state, "best_epoch": 1 if state["best_epoch"] != 1 else 2}, tmp_path / "ours_last.pth")
    with pytest.raises(RuntimeError, match="first minimum"):
        rr.RelAgeHooks(_relage_like_ns(), args, tmp_path, tmp_path / "log.csv")


def test_stop_early_resume_and_stop_again(tmp_path, monkeypatch):
    monkeypatch.setattr(torch, "save", torch.save)   # restored after the test
    real_save = torch.save

    def run(resume=False):
        ns = _relage_like_ns()
        hooks = _hooks(ns, tmp_path, resume=resume, max_epochs=100, patience=2)
        try:
            with pytest.raises(rg.StopTraining):
                _relage_like_loop(ns, tmp_path, num_epochs=60)
        finally:
            torch.save = real_save
        return hooks

    first = run()
    v = first.hist["val_mae"]
    best = int(np.argmin(v)) + 1
    assert len(v) == best + 2 and "no improvement for 2 epochs" in first.stop_reason
    assert first.summary()["val_only_best"]["epoch"] == best
    again = run(resume=True)                       # e.g. a crash during the final scoring
    assert again.resumed_from == len(v) and again.hist["val_mae"] == v and again.stop_reason == first.stop_reason
    assert again.timing == []                      # nothing recomputed


# ---------------------------------------------------------------- main() on a toy working copy

TOY_CELL77 = """folder_paths = [ALL_ORGANS4 + '/all_organs']
train_frames, test_frames = [], []
for folder_path in folder_paths:
    for filename in os.listdir(folder_path):
        if filename.endswith('.pkl'):
            df = select(pd.read_pickle(os.path.join(folder_path, filename)))
            if len(df) <= 0:
                continue
            train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
            train_frames.append(train_df)
            test_frames.append(test_df)
train_combined = pd.concat(train_frames)
test_combined = pd.concat(test_frames)
train_data, val_data = train_test_split(train_combined, test_size=0.2, random_state=42)
"""

TOY_CELL103 = """def data_loader_maker(X_, y_, edge_data, filtered_information, batch_size=1):
    (e1, a1), (e2, a2), (e3, a3) = edge_data
    graphs = [Data(x=torch.tensor(X_.iloc[r].to_numpy(), dtype=torch.float32).reshape(-1, 1),
                   y=torch.tensor(float(y_.iloc[r])), edge_index1=e1, edge_attr1=a1, edge_index2=e2,
                   edge_attr2=a2, edge_index3=e3, edge_attr3=a3) for r in range(len(X_))]
    return DataLoader(graphs, batch_size=batch_size, shuffle=False, num_workers=0)
"""

TOY_CELL123 = """import matplotlib.pyplot as plt
_inner = _toy_eval_factory()
def test2(loader, model, criterion, gender=None, epoch=None):
    plt.figure()
    plt.figure()
    out = _inner(loader, model, criterion, gender, epoch)
    plt.show()
    return out
"""


def _toy_copy(root: Path, n_cpg: int, num_epochs: int = 200, after_loop: str = "") -> str:
    """A percent-format copy with the hook cells at RelAge's indices (toy data, toy model).

    ``num_epochs``: cell 190's loop length (200 as released). ``after_loop``: code that cell 189 runs
    after the epoch loop (like the authors' loss plot and results CSV), indented for the fold loop.
    """
    import inspect
    cells = [
        ("# %% [local header]", f"import os\nALL_ORGANS4 = {root.as_posix()!r}\n"),
        ("# %% [cell 1] exec=None", "I_want_to_see_images=True\n"),
        ("# %% [cell 6] exec=None",
         "I_want_to_train=True\nI_want_to_change_features=False\nI_want_to_see_the_best=False\n"),
        # dropped cells hold live code: the runner must not execute them
        ("# %% [cell 20] exec=None DROPPED: toy drop", "raise RuntimeError('a dropped cell ran')\n"),
        ("# %% [cell 24] exec=None",
         "import random\nimport numpy as np\nimport pandas as pd\nimport torch\n"
         "from torch_geometric.data import Data\nfrom torch_geometric.loader import DataLoader\n"
         "from torch.optim.lr_scheduler import ReduceLROnPlateau\n"
         "from sklearn.model_selection import KFold, train_test_split\n"),
        ("# %% [markdown 51]", "# # a markdown cell\n"),
        ("# %% [cell 52] exec=None", "THRESHOLD_CORR=.70\n"),
        ("# %% [cell 59] exec=None",
         "def make_graph(information, threshold_corr, threshold_dist, meth, cpg2node, chromosomes):\n"
         "    raise RuntimeError('the runner replaces make_graph')\n"),
        ("# %% [cell 63] exec=None",
         f"user_selected_features = {rr.SELECTED_FEATURES!r}\nINPUT_DIM = len(user_selected_features) + 1\n"),
        ("# %% [cell 75] exec=None",
         "def select(d):\n"
         "    a = d[[c for c in d.columns if c.startswith('cg')] + ['age', 'gender', 'dataset', 'tissue_type']]\n"
         "    return a[a['tissue_type'].str.lower().str.contains('blood')].dropna()\n"),
        ("# %% [cell 77] exec=None", TOY_CELL77),
        ("# %% [cell 91] exec=None", "filtered_information = pd.read_pickle(ALL_ORGANS4 + '/info.pkl')\n"),
        ("# %% [cell 103] exec=None", TOY_CELL103),
        ("# %% [cell 112] exec=None", f"number_of_cpgs = {n_cpg}\n"),
        ("# %% [cell 116] exec=None", inspect.getsource(_ToyMultiGraphNet) + "MultiGraphNet = _ToyMultiGraphNet\n"),
        ("# %% [cell 120] exec=None", inspect.getsource(_toy_train) + "train = _toy_train\n"),
        ("# %% [cell 122] exec=None", inspect.getsource(_toy_eval_factory) + "test = _toy_eval_factory()\n"),
        ("# %% [cell 123] exec=None", TOY_CELL123),
        ("# %% [cell 131] exec=None", "random.seed(42)\nnp.random.seed(42)\ntorch.manual_seed(42)\n"),
        ("# %% [cell 137] exec=None", "device = torch.device('cpu')\n"),
        ("# %% [cell 160] exec=None",
         "def load_degree_info_torch(load_path='degree_info.pt'):\n"
         "    raise RuntimeError('the runner replaces load_degree_info_torch')\n"),
        ("# %% [cell 167] exec=None", "raise RuntimeError('cell 167 must be skipped')\n"),
        ("# %% [cell 185] exec=None", "raise RuntimeError('cell 185 must be skipped')\n"),
        ("# %% [cell 188] exec=None", "param_grid = {'lr': 0.01}\n"),
        ("# %% [cell 189] exec=None", CELL189_RELAGE_LIKE + after_loop),
        ("# %% [cell 190] exec=None",
         "if I_want_to_train:\n"
         f"    cross_validation_training(param_grid, train_combined, test_combined, num_epochs={num_epochs}, k=5)\n"),
        ("# %% [cell 191] exec=None DROPPED: after the training call", "raise RuntimeError('a cell after 190 ran')\n"),
    ]
    return "".join(f"{marker}\n{code}" for marker, code in cells)


def _toy_runner(tmp_path, monkeypatch, **copy_kw):
    """Toy study pickles, order file, working copy, manifest and folds; main() wired to them.

    Returns (frame, requested file order, run_main). ``run_main(*argv)`` runs ``rr.main()`` with
    those arguments; every global that main() changes is restored after the test. ``copy_kw`` goes
    to ``_toy_copy`` (loop length, code after the loop; used by tests/test_run_cap200.py).
    """
    import matplotlib.pyplot as plt
    frame, info = _toy_studies()
    root = tmp_path / "kaggle"
    (root / "all_organs").mkdir(parents=True)
    names = []
    for d, part in frame.groupby("dataset", sort=False):
        names.append(f"{d}.pkl")
        part.to_pickle(root / "all_organs" / names[-1])                  # our own toy files
    no_blood = pd.DataFrame({"cg00000000": [0.1], "age": [1.0], "gender": ["F"], "dataset": ["X"],
                             "tissue_type": ["liver"]})
    no_blood.to_pickle(root / "all_organs" / "zz_no_blood.pkl")         # skipped by cell 77: no blood rows
    names.append("zz_no_blood.pkl")
    info.to_pickle(root / "info.pkl")
    order = list(reversed(names))                                        # not the folder's own listing order
    order_file = tmp_path / "order.txt"
    order_file.write_text("\n".join(order) + "\n")
    copy = tmp_path / "copy" / "relage_local.py"
    copy.parent.mkdir()
    copy.write_text(_toy_copy(root, len(info), **copy_kw), encoding="utf-8")
    copy_sha = hashlib.sha256(copy.read_bytes()).hexdigest()
    (copy.parent / "CHANGES.json").write_text(json.dumps({"source": "toy", "source_sha256": "abc",
                                                          "copy_sha256": copy_sha}))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": [{"path": rr.RELAGE_NB, "sha256": "abc"}]}))
    folds = pd.DataFrame({"dataset": frame.dataset, "fold": frame.dataset.map(
        {d: i % 3 for i, d in enumerate(sorted(frame.dataset.unique()))})}, index=frame.index)
    for obj, name, value in ((rr, "COPY", copy), (rr, "RELAGE_MANIFEST", manifest),
                             (rr, "ALL_ORGANS", root / "all_organs"), (rr, "N_CPGS", len(info)),
                             (rr, "DEFAULT_RUNS_ROOT", tmp_path / "runs"), (rr, "OUT_DIR", tmp_path / "out"),
                             (rr, "FIT_RULE", False),   # the fit-rule tests switch it on
                             (rg, "kaggle_lso_folds", lambda: folds)):
        monkeypatch.setattr(obj, name, value)
    monkeypatch.setitem(rg.NAMED_ORDERS, "spartan", order_file)
    for obj, name in ((torch, "save"), (torch, "load"), (plt, "show"), (sys, "stdout"), (sys, "stderr"),
                      (pd, "read_pickle")):
        monkeypatch.setattr(obj, name, getattr(obj, name))              # main() replaces these; restored after
    monkeypatch.chdir(tmp_path)                                          # main() changes into the run dir

    def run_main(*argv):
        monkeypatch.setattr(sys, "argv", ["run_relage.py", "--need-ram", "0.01", "--need-ram-start", "0.01",
                                          *argv])
        rr.main()
    return frame, order, run_main


def _studies_in(order):
    return [f[:-4] for f in order if f != "zz_no_blood.pkl"]


def test_main_runs_a_toy_copy_end_to_end_and_resumes(tmp_path, monkeypatch):
    frame, order, run_main = _toy_runner(tmp_path, monkeypatch)
    run_dir = tmp_path / "run"
    smoke = ["--lso-fold", "0", "--arm", "none", "--order", str(tmp_path / "order.txt"), "--max-eval", "5",
             "--run-dir", "run"]                                         # relative: resolved against the cwd

    def summary():
        return json.loads((run_dir / "summary_f0_none.json").read_text())

    run_main(*smoke, "--max-epochs", "2")
    first = summary()
    log_first = pd.read_csv(run_dir / "train_log_f0_none.csv")
    assert first["smoke"] and first["epochs_run"] == 2 and first["stop_reason"] == "epoch cap 2"
    assert Path(first["predictions"]).parent == run_dir.resolve() == Path(first["run_dir"])
    assert first["inner_validation"]["group"] == 2 and first["working_copy"]["source_sha256"] == "abc"
    assert first["n_loaded"] == len(frame) and len(first["test_studies"]) == 5
    assert first["file_order"]["study_order"] == _studies_in(order)       # the requested order was used
    assert first["file_order"]["n_files_read"] == len(order) and first["file_order"]["n_files_with_rows"] == 15
    g = first["graph"]
    assert g["real"]["n_edges"] == sum(g["real"][f"G{k}"]["n_edges"] for k in (1, 2, 3)) > 0
    assert g["arm"]["n_edges"] == 0 and g["arm"]["G1"]["n_edges"] == 0
    assert all(v["equal_ours"] for v in first["degree"]["model_buffers"].values())
    assert first["best_checkpoint"]["epoch"] == first["chosen_epoch"]
    assert first["timing"]["measured_epochs"] == [1, 2] and first["max_abs_diff_vs_log"] < 1e-4
    assert first["timing"]["epochs_cap"] == rg.LSO_MAX_EPOCHS and first["timing"]["full_epoch_rows"]["test"] == 59
    assert "cell 167" not in first["cell_seconds"] and "cell 185" not in first["cell_seconds"]
    assert 0 < first["figures_saved"] <= rr.FIGURES_KEPT
    assert len(list((run_dir / "figures").iterdir())) == first["figures_saved"]
    pred = pd.read_csv(run_dir / "predictions_f0_none.csv.gz")
    assert (pred.split == "val").sum() == 5 and (pred.split == "test").sum() == 5
    assert (run_dir / "Ablation_G1" / "best_model2_thre_0.7.pth").exists() and (run_dir / "log.txt").exists()
    assert not (run_dir / ".lock").exists() and not (tmp_path / "out").exists()
    with pytest.raises(SystemExit, match="finished"):                    # a smoke run is not rerun in place
        run_main(*smoke, "--max-epochs", "2")
    run_main(*smoke, "--max-epochs", "3", "--resume")                    # other settings: continue
    second = summary()
    assert second["selection"]["resumed_from_epoch"] == 2 and second["epochs_run"] == 3
    assert second["timing"]["measured_epochs"] == [3]
    log = pd.read_csv(run_dir / "train_log_f0_none.csv")
    assert list(log.epoch) == [1, 2, 3]
    pd.testing.assert_frame_equal(log.iloc[:2], log_first)              # replayed epochs keep their rows


def test_main_stops_and_logs_when_the_file_order_hook_is_off(tmp_path, monkeypatch):
    _, _, run_main = _toy_runner(tmp_path, monkeypatch)
    monkeypatch.setattr(rr, "listdir_order", lambda folder, order: contextlib.nullcontext())
    with pytest.raises(RuntimeError, match="not in the requested"):
        run_main("--lso-fold", "0", "--arm", "none", "--order", str(tmp_path / "order.txt"), "--max-epochs", "1",
                 "--run-dir", str(tmp_path / "run"))
    log = (tmp_path / "run" / "log.txt").read_text(encoding="utf-8")
    assert "Traceback" in log and "not in the requested" in log           # the error is in log.txt
    assert not (tmp_path / "run" / ".lock").exists()


def test_main_protocol_settings_route_outputs_and_guard_restarts(tmp_path, monkeypatch, capsys):
    _, order, run_main = _toy_runner(tmp_path, monkeypatch)
    monkeypatch.setattr(rr, "LSO_MAX_EPOCHS", 3)       # a short cap counts as the protocol's for this toy run
    monkeypatch.setattr(rr, "cuda_available", lambda: True)
    monkeypatch.setattr(rr, "PROTOCOL_DEVICE", "cpu")  # CPU only in tests
    out, run_dir = tmp_path / "out", tmp_path / "runs" / "relage_lso_f0_real"
    args = ["--lso-fold", "0", "--arm", "real"]
    run_main(*args)
    s = json.loads((out / "summary_f0_real.json").read_text())
    assert not s["smoke"] and s["order"] == "spartan" and Path(s["run_dir"]) == run_dir.resolve()
    assert {p.name for p in out.iterdir()} == {"summary_f0_real.json", "train_log_f0_real.csv",
                                                "predictions_f0_real.csv.gz"}
    assert not (run_dir / "summary_f0_real.json").exists() and (run_dir / "ours_last.pth").exists()
    assert s["file_order"]["study_order"] == _studies_in(order) and s["max_abs_diff_vs_log"] <= rr.MAX_RESCORE_DIFF
    assert s["graph"]["arm"]["n_edges"] == s["graph"]["real"]["n_edges"] > 0 and s["graph"]["arm"]["same_as_real"]
    assert s["previous_run"] is None and not s["rescored"]
    with pytest.raises(SystemExit, match="this run is finished"):        # overwrite guard
        run_main(*args)
    before = (out / "summary_f0_real.json").read_bytes()
    capsys.readouterr()
    run_main(*args, "--resume")                                          # finished: nothing to do
    assert "already finished" in capsys.readouterr().out
    assert (out / "summary_f0_real.json").read_bytes() == before
    with pytest.raises(SystemExit):
        run_main(*args, "--rescore")                                     # --rescore needs --resume
    run_main(*args, "--resume", "--rescore")
    r = json.loads((out / "summary_f0_real.json").read_text())
    assert r["rescored"] and r["previous_run"]["timing"] == s["timing"] and r["timing"] is None
    assert r["previous_run"]["wall_s_total"] == s["wall_s_total"] and r["test_mae"] == pytest.approx(s["test_mae"])
    (out / "summary_f0_real.json").unlink()                             # as if it stopped before scoring
    with pytest.raises(SystemExit, match="unfinished run"):              # restart guard
        run_main(*args)
    (run_dir / "deg").mkdir()
    (run_dir / "deg" / "deg.pt").write_bytes(b"never loaded")
    with pytest.raises(SystemExit, match="never loads deg.pt"):
        run_main(*args, "--resume")
    (run_dir / "deg" / "deg.pt").unlink()
    (run_dir / ".lock").write_text(str(os.getpid()))                     # a live process holds the folder
    with pytest.raises(SystemExit, match="in use by process"):
        run_main(*args, "--resume")
    (run_dir / ".lock").write_text("999999")                             # a stale lock is removed
    run_main(*args, "--resume")
    assert (out / "summary_f0_real.json").exists() and not (run_dir / ".lock").exists()
    monkeypatch.setattr(rr, "cuda_available", lambda: False)
    with pytest.raises(SystemExit, match="need CUDA"):
        run_main("--lso-fold", "1", "--arm", "real")


def test_copy_provenance_refuses_an_edited_copy(tmp_path, monkeypatch):
    _toy_runner(tmp_path, monkeypatch)
    assert rr.copy_provenance()["source_sha256"] == "abc"
    with open(rr.COPY, "a", encoding="utf-8") as f:
        f.write("# an edit\n")
    with pytest.raises(SystemExit, match="not the copy CHANGES.json describes"):
        rr.copy_provenance()


# ---------------------------------------------------------------- small runner pieces

def test_smoke_routing_and_run_dirs():
    base = dict(max_steps=None, max_eval=None, max_epochs=rg.LSO_MAX_EPOCHS, patience=rg.LSO_PATIENCE,
                order="spartan", graph="blocked", lso_fold=3, arm="none", tag="")
    assert not rr.is_smoke(SimpleNamespace(**base))
    for change in ({"max_steps": 300}, {"max_eval": 150}, {"max_epochs": 2}, {"patience": 5},
                   {"order": "windows"}, {"graph": "original"}):
        assert rr.is_smoke(SimpleNamespace(**{**base, **change})), change
    args = SimpleNamespace(**base, lso_smoke=False)
    assert rr.default_run_dir(args).name == "relage_lso_f3_none"
    args.lso_smoke, args.tag = True, "_r2"
    assert rr.default_run_dir(args).name == "relage_lso_smoke_f3_none_r2"


def test_closing_show_saves_the_first_figures_then_only_closes(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = closing_show(tmp_path / "figs", keep=3)
    for _ in range(4):
        plt.figure()
        plt.figure()
        show()
        assert plt.get_fignums() == []
    assert sorted(p.name for p in (tmp_path / "figs").iterdir()) == ["fig_001.png", "fig_002.png", "fig_003.png"]


def test_timing_estimate():
    t = [{"epoch": 1, "n_train": 300, "n_val": 150, "n_test": 150, "train_s": 30.0, "val_s": 6.0, "test_s": 6.0}]
    est = rr.timing_estimate(t, n_inner=2400, n_val=600, n_test=700, max_epochs=100)
    assert est["per_train_sample_s"] == pytest.approx(0.1) and est["per_eval_sample_s"] == pytest.approx(0.04)
    assert est["epoch_estimate_s"] == pytest.approx(2400 * 0.1 + 1300 * 0.04)
    assert est["run_estimate_h_at_cap"] == pytest.approx(100 * est["epoch_estimate_s"] / 3600)
    assert rr.timing_estimate([], 1, 1, 1) is None


# ---------------------------------------------------------------- (i) the real working copy

@needs_copy
def test_real_copy_matches_the_hooks():
    cells = rg.read_cells(rr.COPY)
    by_label = dict(cells)
    kept = [int(lbl.split()[1]) for lbl, _ in cells if lbl.startswith("cell") and "DROPPED" not in lbl]
    assert max(kept) == rr.TRAIN_LAST_CELL                                   # nothing after 190 is kept
    for _, code in ((lbl, c) for lbl, c in cells if lbl.startswith("cell") and "DROPPED" not in lbl):
        assert "pickle.load(" not in code and "tensorflow" not in code
    c189, c190 = by_label[f"cell {rr.TRAIN_DEF_CELL}"], by_label[f"cell {rr.TRAIN_LAST_CELL}"]
    for s in ("desired_fold=4", "kf = KFold(n_splits=k, shuffle=True, random_state=42)",
              "I_have_checkpoint_for_train=False", "if  test_loss < best_test_loss:", "elif epoch % 50 == 0:",
              "train_data = data_array.iloc[train_index,:].sample(frac=1)"):
        assert s in c189, s
    assert "scheduler.step" not in c189
    calls = [c189.index(s) for s in ("edge_data = make_graph(filtered_information",
                                     "train_loader = data_loader_maker(X_train", "test_loader = data_loader_maker(X_test",
                                     "val_loader = data_loader_maker(X_val", "load_degree_info_torch('deg/deg.pt')",
                                     "model = MultiGraphNet(deg1, deg2, deg3)", "ReduceLROnPlateau(", "loss = train(",
                                     "test2(val_loader", "test(test_loader")]
    assert calls == sorted(calls)
    assert "num_epochs=200" in c190 and "cross_validation_training(param_grid, train_combined" in c190
    c103 = by_label["cell 103"]
    assert all(s in c103 for s in ("num_workers=0,", "pin_memory=False,", "prefetch_factor=None)", "shuffle=False"))
    assert "accumulation_steps = 4" in by_label["cell 120"]
    c77 = by_label[f"cell {rr.DATA_CELL}"]
    assert "folder_paths = [ALL_ORGANS4 + '/all_organs']" in c77 and "df = select(pd.read_pickle(file_path))" in c77
    assert by_label[f"cell {rr.GRAPH_DEF_CELL}"].lstrip().startswith("def make_graph(")
    assert "def test(loader, model,criterion,gender=None, epoch=None):" in by_label[f"cell {rr.TEST_CELL}"]
    assert "def test2(loader, model,criterion,gender=None, epoch=None):" in by_label[f"cell {rr.VAL_CELL}"]
    assert "def load_degree_info_torch(" in by_label[f"cell {rr.DEG_DEF_CELL}"]
    assert "class MultiGraphNet(" in by_label["cell 116"]
    assert "I_want_to_train=True" in by_label[f"cell {rr.FLAG_CELL}"]
    assert "THRESHOLD_CORR=.70" in by_label[f"cell {rr.THRESHOLD_CELL}"]
    assert 'selected_features = "1,2,3,4,5,6,8"' in by_label[f"cell {rr.FEATURE_CELL}"]
    assert "device = torch.device(" in by_label[f"cell {rr.DEVICE_CELL}"]
    assert "from torch_geometric.data import DataLoader" in by_label["cell 141"]
    assert "get_loaders_deg_edges(2," in by_label["cell 167"] and "get_X_Y(2," in by_label["cell 185"]
    assert all(f"cell {i}" in by_label for i in rr.LSO_SKIP)                 # skipped at run time, not dropped
    changes = json.loads((rr.COPY.parent / "CHANGES.json").read_text(encoding="utf-8"))
    if MANIFEST.exists():
        entry = next(f for f in json.loads(MANIFEST.read_text(encoding="utf-8"))["files"] if f["path"] == rr.RELAGE_NB)
        assert changes["source_sha256"] == entry["sha256"]
    assert changes["n_cells"] == 279 and changes["last_kept_code_cell"] == rr.TRAIN_LAST_CELL
    assert changes["copy_sha256"] == hashlib.sha256(rr.COPY.read_bytes()).hexdigest()   # the copy as written
    assert rg.PERIODIC_CKPT.match("checkpoint_fold2_thres_0.7.pth")
    assert not rg.PERIODIC_CKPT.match("best_model2_thre_0.7.pth")
    assert os.path.basename("Ablation_G1/best_model2_thre_0.7.pth") == "best_model2_thre_0.7.pth"


# ---------------------------------------------------------------- (j) the P4 fit rule

FOLD0_VAL = [18.890, 19.004, 19.580, 20.316, 21.342, 22.133, 22.581, 22.810, 22.868]   # stalled_f0_real.json
FOLD0_R2 = [-1.447, -1.004, -0.555, -0.242, -0.088, -0.035, -0.017, -0.013, -0.027]


def test_fit_rule_functions():
    assert rr.train_r2_series([150.0, 50.0], 100.0) == [-0.5, 0.5]
    assert rr.first_fit_epoch([-1, -0.5, 0.1, -0.2, 0.3]) == 3 and rr.first_fit_epoch([-1, 0.0]) is None
    assert rr.fit_best_epoch([18.9, 19, 19.6, 20, 18, 19], [-1, -1, -1, 0.1, -0.1, 0.2]) == 5   # F = 4, dip ignored
    assert rr.fit_best_epoch([1.0, 2.0, 2.0], [0.1, 0.2, 0.3]) == 1                           # ties: first minimum
    # fold 0 real (stopped at epoch 10): no epoch fitted, so nothing can be chosen and patience never stops it
    assert rr.fit_best_epoch(FOLD0_VAL, FOLD0_R2) is None
    assert rg.early_stop(FOLD0_VAL + [23.0] * 12, 22, 100, 20) is not None                   # the old rule: stop at 22
    assert rr.fit_early_stop(FOLD0_VAL + [23.0] * 12, FOLD0_R2 + [-0.01] * 12, 22, 100, 20) is None
    assert rr.fit_early_stop(FOLD0_VAL, FOLD0_R2, 101, 100, 20) == "epoch cap 100"
    # patience counts from the best epoch >= F
    r2 = [-0.5] * 4 + [0.2] * 40
    val = [1.0, 5, 5, 5, 4, 3.5, 3.4, 3.3, 3.2, 3.0] + [3.1] * 34                          # best eligible: epoch 10
    assert rr.fit_early_stop(val, r2, 30, 100, 20) is None
    assert "best epoch 10" in rr.fit_early_stop(val, r2, 31, 100, 20)
    assert rr.fit_early_stop(val, r2, 31, 100, 20).endswith("R2 > 0: 5)")
    # the stall window
    flat = [-0.1] * 40
    assert rr.fit_stall_reason(flat, 41, 40) and rr.fit_stall_reason(flat, 40, 40) is None
    assert rr.fit_stall_reason(flat[:39] + [0.01], 41, 40) is None
    assert rr.fit_stall_reason(flat, 41, None) is None and rr.fit_stall_reason(flat[:30], 41, 40) is None


AGES_VAR100 = np.array([0.0, 20.0] * 11)        # 22 training rows (as _relage_like_loop), variance 100


def _scripted_ns(losses, vals):
    """Like _relage_like_ns, but train() returns a scripted epoch loss (one real optimizer step each)."""
    from torch.optim.lr_scheduler import ReduceLROnPlateau

    def train(loader, model, optimizer, criterion, epoch):
        model.train()
        x, y = loader
        _draw()
        optimizer.zero_grad()
        loss = criterion(torch.nn.functional.dropout(model(x).flatten(), 0.5), y)
        loss.backward()
        optimizer.step()
        return losses[epoch - 1]

    def evaluator(seq):
        @torch.no_grad()
        def evaluate(loader, model, criterion, gender=None, epoch=None):
            _draw()
            return seq[epoch - 1], pd.DataFrame({"MAE": [0.0]})
        return evaluate
    return {"train": train, "test2": evaluator(vals), "test": evaluator([9.0] * len(vals)),
            "ReduceLROnPlateau": ReduceLROnPlateau, "DataLoader": None}


def _fit_hooks(ns, run_dir, resume=False, max_epochs=100, patience=3, stall_window=None, drop=False):
    args = SimpleNamespace(resume=resume, max_epochs=max_epochs, patience=patience, max_steps=None, max_eval=None,
                           keep_periodic=False, stall_window=stall_window, drop_stored_best=drop)
    hooks = rr.FitRuleHooks(ns, args, run_dir, run_dir / "log.csv")
    hooks.train_ages = lambda: AGES_VAR100
    hooks.install()
    return hooks


# epochs 1-3 do not fit (R2 -0.5), epoch 4 on fit (R2 0.5); epoch 1 has the lowest validation MAE overall
FIT_LOSSES = [150.0] * 3 + [50.0] * 40
FIT_VALS = [1.0, 5.0, 5.0, 4.0, 3.5, 3.0, 3.2, 3.3, 3.4, 3.1] + [3.5] * 33


def _fit_run(run_dir, *, resume=False, max_epochs=100, drop=False, snapshots=None, hooks_cls=None):
    run_dir.mkdir(exist_ok=True)
    real_save = torch.save
    ns = _scripted_ns(FIT_LOSSES, FIT_VALS)
    if hooks_cls is rr.RelAgeHooks:
        hooks = _hooks(ns, run_dir, resume=resume, max_epochs=max_epochs, patience=3)
    else:
        hooks = _fit_hooks(ns, run_dir, resume=resume, max_epochs=max_epochs, drop=drop)
    try:
        with pytest.raises(rg.StopTraining) as stop:
            _relage_like_loop(ns, run_dir, num_epochs=40, snapshots=snapshots)
    finally:
        torch.save = real_save
    return hooks, str(stop.value)


def test_fit_rule_selects_only_fitting_epochs(tmp_path, monkeypatch):
    monkeypatch.setattr(torch, "save", torch.save)   # restored after the test
    monkeypatch.setattr(rr, "P4_INIT_PARAM_SUM", None)
    snaps = []
    hooks, stop = _fit_run(tmp_path, snapshots=snaps)
    # best eligible epoch 6 (3.0); patience 3 -> stop before epoch 10; the old rule would pick epoch 1
    assert "no improvement for 3 epochs (best epoch 6" in stop and len(hooks.hist["val_mae"]) == 9
    assert hooks.chosen_epoch() == hooks.best_epoch == 6 and hooks.ours_best == 3.0
    assert hooks.r2()[:4] == [-0.5, -0.5, -0.5, 0.5] and hooks.fit_info()["first_fit_epoch"] == 4
    best = torch.load(tmp_path / "ours_best_val.pth", weights_only=True)
    for k in best:
        assert torch.equal(best[k], snaps[5][k])
    hooks.check_best_checkpoint()
    assert hooks.summary()["fit_rule"]["train_age_var"] == 100.0


def test_fit_rule_resume_equals_an_uninterrupted_run(tmp_path, monkeypatch):
    monkeypatch.setattr(torch, "save", torch.save)   # restored after the test
    monkeypatch.setattr(rr, "P4_INIT_PARAM_SUM", None)
    full, _ = _fit_run(tmp_path / "full")
    _, stop = _fit_run(tmp_path / "split", max_epochs=2)            # before F: no best file yet
    assert stop == "epoch cap 2" and not (tmp_path / "split" / "ours_best_val.pth").exists()
    part, _ = _fit_run(tmp_path / "split", resume=True, max_epochs=7)
    assert part.best_epoch == 6
    part, _ = _fit_run(tmp_path / "split", resume=True)
    assert part.hist["val_mae"] == full.hist["val_mae"] and part.best_epoch == full.best_epoch == 6
    a = torch.load(tmp_path / "full" / "ours_best_val.pth", weights_only=True)
    b = torch.load(tmp_path / "split" / "ours_best_val.pth", weights_only=True)
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=1e-6)


def test_fit_rule_drops_a_best_checkpoint_of_the_old_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(torch, "save", torch.save)   # restored after the test
    monkeypatch.setattr(rr, "P4_INIT_PARAM_SUM", None)
    full, _ = _fit_run(tmp_path / "full")
    old, stop = _fit_run(tmp_path / "old", max_epochs=3, hooks_cls=rr.RelAgeHooks)   # like fold 0 real
    assert stop == "epoch cap 3" and old.best_epoch == 1
    with pytest.raises(RuntimeError, match="--drop-stored-best"):
        _fit_run(tmp_path / "old", resume=True)
    assert (tmp_path / "old" / "ours_best_val.pth").exists()                     # nothing moved
    new, _ = _fit_run(tmp_path / "old", resume=True, drop=True)
    assert new.dropped_best["epoch"] == 1 and new.dropped_best["val_mae"] == 1.0
    assert (tmp_path / "old" / "ours_best_val_dropped_epoch1.pth").exists()
    assert new.best_epoch == full.best_epoch == 6 and new.hist["val_mae"] == full.hist["val_mae"]
    a = torch.load(tmp_path / "full" / "ours_best_val.pth", weights_only=True)
    b = torch.load(tmp_path / "old" / "ours_best_val.pth", weights_only=True)
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=1e-6)
    again, _ = _fit_run(tmp_path / "old", resume=True)                           # a later resume is consistent
    assert again.best_epoch == 6 and again.dropped_best == new.dropped_best        # kept in ours_last.pth
    with pytest.raises(rr.FitRuleError, match="stall window"):                    # W is fixed for the run
        _fit_hooks(_scripted_ns(FIT_LOSSES, FIT_VALS), tmp_path / "old", resume=True, stall_window=50)


def test_fit_rule_stall_window_and_record(tmp_path, monkeypatch):
    monkeypatch.setattr(torch, "save", torch.save)   # restored after the test
    monkeypatch.setattr(rr, "P4_INIT_PARAM_SUM", None)
    real_save = torch.save
    ns = _scripted_ns([150.0] * 20, [5.0] * 20)
    hooks = _fit_hooks(ns, tmp_path, stall_window=5)
    try:
        with pytest.raises(rr.StopStall, match="epochs 1-5"):
            _relage_like_loop(ns, tmp_path, num_epochs=20)
    finally:
        torch.save = real_save
    assert len(hooks.hist["train_loss"]) == 5 and not (tmp_path / "ours_best_val.pth").exists()
    lso = _lso(monkeypatch, tmp_path, stall_window=5)
    rec = lso.write_stalled(hooks, {"wall_s_total": 0.0, "t_start": 1.0})
    saved = json.loads((tmp_path / "stalled_f0_real_t.json").read_text())
    assert rec["stalled"] and saved["result"] == "not trained (stall rule)" and saved["stall_rule"]["epochs"] == 5
    assert saved["train_r2"] == [-0.5] * 5 and "test_mae" not in saved["history"] and "t_start" not in saved
    with pytest.raises(RuntimeError, match="not overwritten"):
        lso.write_stalled(hooks, {})


def test_fit_rule_initial_weight_check(tmp_path, monkeypatch):
    monkeypatch.setattr(torch, "save", torch.save)   # restored after the test
    torch.manual_seed(0)
    want = float(sum(p.detach().double().sum() for p in torch.nn.Linear(3, 1).parameters()))
    monkeypatch.setattr(rr, "P4_INIT_PARAM_SUM", want)                             # the toy model's sum
    hooks, _ = _fit_run(tmp_path / "ok")
    assert hooks.init_check["equal"] and hooks.init_check["param_sum"] == want
    monkeypatch.setattr(rr, "P4_INIT_PARAM_SUM", want + 1e-6)
    with pytest.raises(rr.FitRuleError, match="not P4's initial weights"):
        _fit_run(tmp_path / "bad")


def test_stall_window_from_the_within_study_check(tmp_path):
    path = tmp_path / "check.json"
    with pytest.raises(rr.FitRuleError, match="not found"):
        rr.stall_window_from_check(path)
    for epochs, e, want in ((40, 12, 40), (40, 1, 40), (40, 31, 51), (40, 40, 60)):
        path.write_text(json.dumps({"epochs_run": epochs, "first_epoch_train_r2_positive": e}))
        assert rr.stall_window_from_check(path) == want
    for epochs, e in ((39, 12), (40, None)):
        path.write_text(json.dumps({"epochs_run": epochs, "first_epoch_train_r2_positive": e}))
        with pytest.raises(rr.FitRuleError):
            rr.stall_window_from_check(path)


def test_main_fit_rule_guards_and_stall_exit(tmp_path, monkeypatch):
    _, _, run_main = _toy_runner(tmp_path, monkeypatch)
    monkeypatch.setattr(rr, "FIT_RULE", True)
    monkeypatch.setattr(rr, "P4_INIT_PARAM_SUM", None)
    monkeypatch.setattr(rr, "LSO_MAX_EPOCHS", 3)
    monkeypatch.setattr(rr, "cuda_available", lambda: True)
    monkeypatch.setattr(rr, "PROTOCOL_DEVICE", "cpu")
    check = tmp_path / "check.json"
    monkeypatch.setattr(rr, "WITHIN_CHECK", check)
    for argv in (["--lso-fold", "0", "--arm", "real"],                          # no within-study result yet
                 ["--lso-fold", "0", "--arm", "real", "--stall-window", "10"]):
        with pytest.raises(SystemExit) as ex:
            run_main(*argv)
        assert ex.value.code == rr.EXIT_FATAL
    check.write_text(json.dumps({"epochs_run": 40, "first_epoch_train_r2_positive": 30}))   # W = 50
    with pytest.raises(SystemExit) as ex:
        run_main("--lso-fold", "0", "--arm", "real", "--stall-window", "40")      # not max(40, E + 20)
    assert ex.value.code == rr.EXIT_FATAL
    check.write_text(json.dumps({"epochs_run": 40, "first_epoch_train_r2_positive": None}))  # P4 ends
    with pytest.raises(SystemExit) as ex:
        run_main("--lso-fold", "0", "--arm", "real")
    assert ex.value.code == rr.EXIT_FATAL
    with pytest.raises(SystemExit):
        run_main("--lso-fold", "0", "--arm", "real", "--drop-stored-best")      # needs --resume
    # a smoke run whose toy model has training R2 <= 0 in epoch 1 stalls with W = 1: exit 3, a record, no predictions
    run_dir = tmp_path / "run"
    smoke = ["--lso-fold", "0", "--arm", "none", "--order", str(tmp_path / "order.txt"), "--max-eval", "5",
             "--run-dir", str(run_dir), "--max-epochs", "3", "--stall-window", "1"]
    with pytest.raises(SystemExit) as ex:
        run_main(*smoke)
    assert ex.value.code == rr.EXIT_STALLED
    rec = json.loads((run_dir / "stalled_f0_none.json").read_text())
    assert rec["train_r2"][0] <= 0 and rec["epochs_run"] == 1 and rec["smoke"]
    assert not (run_dir / "predictions_f0_none.csv.gz").exists() and not (run_dir / ".lock").exists()
    with pytest.raises(SystemExit) as ex:                                        # a stalled run is not resumed
        run_main(*smoke, "--resume")
    assert ex.value.code == rr.EXIT_FATAL
    # a smoke run that reaches its cap before any epoch fits: a short summary, nothing scored
    smoke2 = ["--lso-fold", "0", "--arm", "none", "--order", str(tmp_path / "order.txt"), "--max-eval", "5",
              "--run-dir", str(tmp_path / "run2"), "--max-epochs", "1"]
    run_main(*smoke2)
    s2 = json.loads((tmp_path / "run2" / "summary_f0_none.json").read_text())
    assert s2["chosen_epoch"] is None and "nothing scored" in s2["result"] and s2["timing"]["measured_epochs"] == [1]
    assert "val_only_best_any_epoch_not_used" in s2["selection"] and s2["selection"]["fit_rule_best"] is None
    # an initial-weight mismatch exits with code 5 (the queue stops; a retry cannot fix it)
    monkeypatch.setattr(rr, "P4_INIT_PARAM_SUM", 1.0)
    with pytest.raises(SystemExit) as ex:
        run_main("--lso-fold", "0", "--arm", "none", "--order", str(tmp_path / "order.txt"), "--max-eval", "5",
                 "--run-dir", str(tmp_path / "run3"), "--max-epochs", "1")
    assert ex.value.code == rr.EXIT_FATAL and not (tmp_path / "run3" / ".lock").exists()
