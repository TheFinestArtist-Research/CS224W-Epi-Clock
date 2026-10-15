"""Tests for ``run_graphage.py --mode lso`` (GraphAge on the Kaggle data, leave-study-out; P3).

Toy data on the CPU only. What is checked (rules: reports/plan/protocol_p1.md, section 6):
rewiring keeps every degree and gives a simple symmetric graph whose attribute rows are a
permutation of the real ones; the validation split keeps studies whole and is stable; the
degree-histogram stand-in equals the authors' function on the real graph; the authors' model
runs on an empty graph with the real histogram; the early-stop rule; the cell-73 split rebuild;
and the loader capture and final scoring of ``LsoRun``.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
sys.path.insert(0, str(AGENT_DIR / "third_party"))
import run_graphage as rg  # noqa: E402
from local_patches import make_graph_blocked  # noqa: E402

COPY = AGENT_DIR.parent / "Data" / "external" / "code" / "GraphAge_local" / "graphage_local.py"
needs_copy = pytest.mark.skipif(not COPY.exists(), reason="local GraphAge working copy not found")


def _cell_with(text: str) -> str:
    return next(code for _, code in rg.read_cells(COPY) if text in code)


def _random_pairs(n=60, m=300, seed=0):
    rng = np.random.default_rng(seed)
    keys = set()
    while len(keys) < m:
        a, b = rng.integers(0, n, 2)
        if a != b:
            keys.add((min(a, b), max(a, b)))
    return np.array(sorted(keys), dtype=np.int64)


def _degrees(pairs, n):
    return np.bincount(pairs.ravel(), minlength=n)


# ---------------------------------------------------------------- rewiring

def test_double_edge_swap_keeps_degrees_and_a_simple_graph():
    n = 60
    pairs = _random_pairs(n)
    new, info = rg.double_edge_swap(pairs, n, 10 * len(pairs), seed=0)
    assert info["accepted"] == 10 * len(pairs)
    assert np.array_equal(_degrees(new, n), _degrees(pairs, n))
    assert (new[:, 0] < new[:, 1]).all()                                  # no self loops, u < v
    assert len({tuple(p) for p in new}) == len(new)                       # no multi-edges
    assert np.array_equal(new, new[np.lexsort((new[:, 1], new[:, 0]))])   # sorted
    kept = len({tuple(p) for p in new} & {tuple(p) for p in pairs})
    assert kept < 0.3 * len(pairs)                                        # well mixed
    again, _ = rg.double_edge_swap(pairs, n, 10 * len(pairs), seed=0)
    assert np.array_equal(new, again)                                     # deterministic


def test_double_edge_swap_gives_up_on_a_complete_graph():
    pairs = np.array([(i, j) for i in range(5) for j in range(i + 1, 5)])
    with pytest.raises(RuntimeError, match="swaps after"):
        rg.double_edge_swap(pairs, 5, 10, seed=0, max_rounds=20)       # every swap makes a duplicate


def _authors_style_graph():
    """A graph from the blocked make_graph (both directions, attributes r / same chr / same gene)."""
    rng = np.random.default_rng(1)
    n_cpg, n_samples = 300, 50
    info = pd.DataFrame({"Chr": rng.choice(["1", "2", "3"], n_cpg),
                         "Symbol": rng.choice(np.array(["A", "B", "C", np.nan], dtype=object), n_cpg),
                         "MapInfo": rng.integers(1, 3_000_000, n_cpg)})
    factors = rng.normal(size=(n_samples, 8))
    load = rng.normal(size=(8, n_cpg)) * (rng.random((8, n_cpg)) < 0.2)
    meth = pd.DataFrame(factors @ load + rng.normal(scale=0.8, size=(n_samples, n_cpg)))
    ei, ea = make_graph_blocked(info, 0.7, 1000, meth, secondary_threshold=0.5, tertiary_threshold=0.4,
                                edge_dim=3, block_rows=64)
    return ei, ea, n_cpg


def test_rewire_graph_keeps_degrees_symmetry_and_attribute_rows():
    ei, ea, n = _authors_style_graph()
    assert ei.shape[1] > 500
    new_ei, new_ea, info = rg.rewire_graph(ei, ea, n, swaps_per_edge=10, seed=0)
    s, t = new_ei.numpy()
    assert info["degrees_equal"] and info["undirected_pairs"] == ei.shape[1] // 2
    assert new_ei.shape == ei.shape and new_ea.shape == ea.shape and new_ea.dtype == ea.dtype
    assert np.array_equal(np.bincount(s, minlength=n), np.bincount(ei[0].numpy(), minlength=n))
    assert np.array_equal(np.bincount(t, minlength=n), np.bincount(ei[1].numpy(), minlength=n))
    assert (s != t).all() and len(set(zip(s, t))) == len(s)
    assert set(zip(s, t)) == set(zip(t, s))                               # symmetric
    assert np.array_equal(np.lexsort((t, s)), np.arange(len(s)))          # sorted like np.where
    attr = {(a, b): tuple(r) for a, b, r in zip(s, t, new_ea.numpy())}
    assert all(attr[(a, b)] == attr[(b, a)] for a, b in zip(s, t))        # same row both ways
    fwd_real, fwd_new = ea.numpy()[ei[0] < ei[1]], new_ea.numpy()[s < t]
    as_sorted = lambda x: x[np.lexsort(x.T[::-1])]                        # noqa: E731
    assert np.array_equal(as_sorted(fwd_real), as_sorted(fwd_new))        # a permutation of the rows
    assert info["pairs_unchanged"] < 0.3 * info["undirected_pairs"]
    again = rg.rewire_graph(ei, ea, n, swaps_per_edge=10, seed=0)
    assert torch.equal(again[0], new_ei) and torch.equal(again[1], new_ea)


# ---------------------------------------------------------------- degree histogram, empty graph

@needs_copy
def test_degree_histogram_stand_in_equals_the_authors_function():
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    ns = {"torch": torch}
    exec(compile(_cell_with("def compute_max_in_degree_and_histogram("), "<authors>", "exec"), ns)
    ei, ea, n = _authors_style_graph()
    graphs = [Data(x=torch.randn(n, 2), y=torch.tensor(1.0), edge_index=ei, edge_attr=ea) for _ in range(7)]
    max_d, deg = ns["compute_max_in_degree_and_histogram"](DataLoader(graphs, batch_size=1))
    ours = rg.authors_degree_histogram(ei, 7)
    assert max_d == ours[0] and torch.equal(deg, ours[1])
    empty = [Data(x=torch.randn(n, 2), y=torch.tensor(1.0), edge_index=torch.empty(2, 0, dtype=torch.long),
                  edge_attr=torch.empty(0, 3)) for _ in range(3)]
    with pytest.raises(RuntimeError):                                     # why the 'none' arm needs the stand-in
        ns["compute_max_in_degree_and_histogram"](DataLoader(empty, batch_size=1))


@needs_copy
def test_degree_stand_in_draws_from_the_torch_rng_like_the_authors_function(monkeypatch):
    """The model is created right after the degree call, so its initial weights depend on the
    torch RNG state; the stand-in must leave the same state as the authors' function."""
    from types import SimpleNamespace

    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    ns = {"torch": torch}
    exec(compile(_cell_with("def compute_max_in_degree_and_histogram("), "<authors>", "exec"), ns)
    authors = ns["compute_max_in_degree_and_histogram"]
    ei, ea, n = _authors_style_graph()
    graphs = [Data(x=torch.randn(n, 2), y=torch.tensor(1.0), edge_index=ei, edge_attr=ea) for _ in range(7)]
    monkeypatch.setattr(rg, "kaggle_lso_folds", lambda: None)
    lso = rg.LsoRun({"data_loader_maker": lambda *a, **k: None},
                    SimpleNamespace(lso_fold=0, arm="none", tag=""), Path("."))
    lso.install_training_patches()
    lso.real_ei = ei
    torch.manual_seed(42)
    authors(DataLoader(graphs, batch_size=1))
    after_authors = torch.rand(3)
    torch.manual_seed(42)
    lso.ns["compute_max_in_degree_and_histogram"](DataLoader(graphs, batch_size=1))
    assert torch.equal(torch.rand(3), after_authors)


@needs_copy
def test_authors_model_runs_on_the_empty_graph_with_the_real_histogram():
    from torch_geometric.nn import BatchNorm, PNAConv
    n = 40
    ns = {"torch": torch, "F": torch.nn.functional, "PNAConv": PNAConv, "BatchNorm": BatchNorm,
          "ModuleList": torch.nn.ModuleList, "EDGE_DIM": 3, "input_dimentions": 10, "number_of_cpgs": n}
    exec(compile(_cell_with("class Net(torch.nn.Module)"), "<authors Net>", "exec"), ns)
    pairs = _random_pairs(n, 120, seed=3)
    real = torch.from_numpy(np.concatenate([pairs, pairs[:, ::-1]]).T.copy())
    real_attr = torch.rand(real.shape[1], 3)
    _, deg = rg.authors_degree_histogram(real, 5)
    x, batch = torch.randn(n, 10), torch.zeros(n, dtype=torch.long)
    torch.manual_seed(0)
    model = ns["Net"](deg).eval()
    with torch.no_grad():
        out_real = model(x, real, real_attr, batch)
        out_none = model(x, torch.empty(2, 0, dtype=torch.long), torch.empty(0, 3), batch)
    assert torch.isfinite(out_real).all() and torch.isfinite(out_none).all()
    assert out_real.shape == out_none.shape == (1,) and not torch.equal(out_real, out_none)


# ---------------------------------------------------------------- validation split, stopping

def _toy_frame(sizes=(30, 5, 12, 40, 8, 22, 17, 9, 26, 3), seed=0):
    rng = np.random.default_rng(seed)
    datasets = np.repeat([f"S{i:02d}" for i in range(len(sizes))], sizes)
    ids = [f"GSM{i:05d}" for i in rng.permutation(len(datasets))]
    return pd.DataFrame({"age": rng.uniform(0, 90, len(ids)), "gender": "F", "dataset": datasets,
                         "tissue_type": "blood", "cg1": rng.random(len(ids))}, index=ids)


def test_study_kfold_keeps_studies_whole_and_is_stable():
    frame = _toy_frame()
    folds = list(rg.StudyKFold(n_splits=5, shuffle=True, random_state=42).split(frame))
    assert len(folds) == 5
    seen = []
    for tr, va in folds:
        assert len(set(tr) & set(va)) == 0 and len(tr) + len(va) == len(frame)
        studies_va = set(frame.dataset.iloc[va])
        assert not studies_va & set(frame.dataset.iloc[tr])               # study-pure
        seen += sorted(studies_va)
    assert sorted(seen) == sorted(frame.dataset.unique())                 # every study once
    val2 = set(frame.index[folds[2][1]])
    shuffled = frame.sample(frac=1, random_state=1)
    val2_again = set(shuffled.index[list(rg.StudyKFold(5).split(shuffled))[2][1]])
    assert val2 == val2_again and rg.StudyKFold.seen[2] == list(shuffled.index[list(rg.StudyKFold(5).split(shuffled))[2][1]])


def test_early_stop_rule():
    v = [5.0, 4.0, 3.0, 3.5, 3.2, 3.0, 3.1]           # best: epoch 3 (the tie at epoch 6 does not count)
    assert rg.early_stop(v, 1, 100, 3) is None
    assert rg.early_stop(v, 6, 100, 3) is None        # epochs 4-5 without improvement: 2 < 3
    assert "best epoch 3" in rg.early_stop(v, 7, 100, 3)   # epochs 4-6: 3 >= 3
    assert rg.early_stop(v + [2.0] * 5, 7, 100, 3) is not None   # only epochs < 7 count
    assert rg.early_stop(v, 4, 3, 20) == "epoch cap 3"
    assert rg.early_stop([], 1, 100, 20) is None


# ---------------------------------------------------------------- cell 73 rebuild and final scoring

def _toy_folds(frame):
    order = sorted(frame.dataset.unique())
    fold_of = {d: i % 3 for i, d in enumerate(order)}
    return pd.DataFrame({"dataset": frame.dataset, "fold": frame.dataset.map(fold_of)}, index=frame.index)


def test_lso_split_keeps_the_load_order():
    frame = _toy_frame()
    folds = _toy_folds(frame)
    order = list(frame.index)                                   # load order
    shuffled = frame.sample(frac=1, random_state=3)             # what cell 73's per-study split leaves
    train, test = rg.lso_split(shuffled, order, folds, 1)
    assert list(train.index) + list(test.index) != order        # interleaved, but each keeps load order
    assert list(test.index) == [i for i in order if folds.fold[i] == 1]
    assert list(train.index) == [i for i in order if folds.fold[i] != 1]
    bad = folds.copy()
    bad.loc[bad.index[0], "dataset"] = "other"
    with pytest.raises(RuntimeError, match="dataset labels"):
        rg.lso_split(shuffled, order, bad, 1)
    with pytest.raises(RuntimeError, match="differ from the fold file"):
        rg.lso_split(shuffled, order, folds.iloc[1:], 1)
    with pytest.raises(RuntimeError, match="load order"):
        rg.lso_split(shuffled, order[1:], folds, 1)


CELL73_LIKE = """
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

CELL189_LIKE = """
desired_fold = 2
def cross_validation_training(data_list, test_data, num_epochs=4, k=5):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    for fold, (train_index, val_index) in enumerate(kf.split(data_list)):
        if fold != desired_fold:
            continue
        train_data = data_list.iloc[train_index, :].sample(frac=1)
        val_data = data_list.iloc[val_index, :]
        cur_edge_index, cur_edge_attr = make_graph(None, 0.7, 1000, train_data[["cg1", "cg2"]], None, None)
        train_loader = data_loader_maker(train_data, train_data.age, cur_edge_index, cur_edge_attr, None)
        test_loader = data_loader_maker(test_data, test_data.age, cur_edge_index, cur_edge_attr, None)
        val_loader = data_loader_maker(val_data, val_data.age, cur_edge_index, cur_edge_attr, None)
        max_degree, deg = compute_max_in_degree_and_histogram(train_loader)
        model = Model()
        for epoch in range(1, num_epochs + 1):
            train(train_loader, model, None, None, epoch)
"""


class _Model(torch.nn.Module):
    """Prediction = w * (sum of node values) + b; the graph inputs are ignored."""

    def __init__(self):
        super().__init__()
        self.w, self.b = torch.nn.Parameter(torch.tensor(1.0)), torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, x, edge_index, edge_attr, batch):
        return (self.w * x.sum() + self.b).reshape(1)


def test_lso_run_rebuilds_the_split_and_scores_the_chosen_model(tmp_path, monkeypatch):
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    frame = _toy_frame(sizes=(12, 9, 14, 10, 11, 8, 13, 9, 12, 10, 11, 9, 14, 10, 12))
    frame["cg2"] = np.linspace(0, 1, len(frame))
    folds = _toy_folds(frame)
    monkeypatch.setattr(rg, "kaggle_lso_folds", lambda: folds)
    studies = [frame[frame.dataset == d] for d in sorted(frame.dataset.unique())]
    args = SimpleNamespace(lso_fold=0, arm="none", tag="_t", max_eval=None, order="spartan", graph="blocked",
                           lso_smoke=True, max_epochs=100, patience=20, max_steps=None)
    ns = {"pd": pd, "study_files": studies, "select": lambda d: d, "DataLoader": DataLoader,
          "device": torch.device("cpu"), "Model": _Model}
    lso = rg.LsoRun(ns, args, tmp_path)
    lso.before_data_cell()
    exec(compile(CELL73_LIKE, "<cell 73 like>", "exec"), ns)
    lso.after_data_cell()
    order = list(pd.concat(studies).index)
    assert list(ns["test_combined"].index) == [i for i in order if folds.fold[i] == 0]
    assert list(ns["train_combined"].index) == [i for i in order if folds.fold[i] != 0]

    real_ei = torch.tensor([[0, 1], [1, 0]])
    real_ea = torch.ones(2, 3)
    ns["make_graph"] = lso.wrap_make_graph(lambda *a: (real_ei, real_ea))
    monkeypatch.setattr("local_patches.edge_digest", lambda *a, **k: {"digest": "x"})

    def maker(X_, y_, edge_index, edge_attr, info, batch_size=1):
        return DataLoader([Data(x=torch.tensor([[float(r.cg1)], [float(r.cg2)]]), y=torch.tensor(float(a)),
                                edge_index=edge_index, edge_attr=edge_attr)
                           for r, a in zip(X_.itertuples(), y_)], batch_size=batch_size)
    ns["data_loader_maker"] = maker
    ns["compute_max_in_degree_and_histogram"] = None
    exec(compile(CELL189_LIKE, "<cell 189 like>", "exec"), ns)
    lso.install_training_patches()
    assert ns["KFold"] is rg.StudyKFold

    hooks = SimpleNamespace(best_path=tmp_path / "ours_best_val.pth", model=None, stop_reason="test stop",
                            hist={"val_mae": [3.0, 2.0, 2.5], "test_mae": [9.0, 9.0, 9.0]},
                            summary=lambda: {}, log_csv=tmp_path / "log.csv")
    degs = []

    def train(loader, model, optimizer, criterion, epoch):
        hooks.model = model
        degs.append(ns["compute_max_in_degree_and_histogram"](loader))
        if epoch == 3:
            raise rg.StopTraining("toy")
    ns["train"] = train
    with pytest.raises(rg.StopTraining):
        ns["cross_validation_training"](ns["train_combined"], ns["test_combined"])
    assert lso.graph["arm"]["n_edges"] == 0 and lso.graph["real"]["n_edges"] == 2
    n_inner = len(lso.made[0]["ids"])
    assert torch.equal(degs[0][1], torch.tensor([1, 1]) * n_inner)       # the real graph's histogram
    torch.save({"w": torch.tensor(2.0), "b": torch.tensor(1.0)}, hooks.best_path)
    summary = lso.final_eval(hooks, {"wall_s_total": 0.0})
    pred = pd.read_csv(tmp_path / "predictions_f0_none_t.csv.gz")
    val_ids = rg.StudyKFold.seen[2]
    assert list(pred[pred.split == "val"]["sample"]) == val_ids
    assert list(pred[pred.split == "test"]["sample"]) == list(ns["test_combined"].index)
    expect = 2.0 * (frame.loc[pred["sample"], "cg1"].to_numpy() + frame.loc[pred["sample"], "cg2"].to_numpy()) + 1.0
    np.testing.assert_allclose(pred["pred"].to_numpy(), expect, rtol=1e-5)
    np.testing.assert_allclose(pred["age"].to_numpy(), frame.loc[pred["sample"], "age"].to_numpy())
    assert (pred["dataset"].to_numpy() == frame.loc[pred["sample"], "dataset"].to_numpy()).all()
    assert summary["chosen_epoch"] == 2 and summary["stop_reason"] == "test stop"
    assert summary["inner_validation"]["n_val"] == len(val_ids)
    assert set(summary["inner_validation"]["val_studies"]).isdisjoint(summary["test_studies"])
    assert (tmp_path / "summary_f0_none_t.json").exists()


# ---------------------------------------------------------------- assumptions on the real code and data

@needs_copy
def test_real_code_matches_the_lso_hooks():
    cells = dict(rg.read_cells(COPY))
    c73, c189 = cells[f"cell {rg.DATA_CELL}"], cells[f"cell {rg.TRAIN_DEF_CELL}"]
    assert "df = select(pd.read_pickle(file_path))" in c73 and "train_combined = pd.concat(train_frames)" in c73
    assert "kf = KFold(n_splits=k, shuffle=True, random_state=42)" in c189 and "desired_fold=2" in c189
    calls = [c189.index(s) for s in ("make_graph(filtered_information", "train_loader=data_loader_maker(X_train",
                                     "test_loader=data_loader_maker(X_test", "val_loader=data_loader_maker(X_val",
                                     "compute_max_in_degree_and_histogram(train_loader)", "model = Net(deg)")]
    assert calls == sorted(calls)
    assert "X_train=train_data.drop(" in c189 and "train_data = data_array.iloc[train_index,:].sample(frac=1)" in c189


def test_kaggle_lso_fold_file():
    if not rg.KAGGLE_LSO_FOLDS.exists():
        pytest.skip("results/graphage_split/predictions_cv.csv.gz not found")
    folds = rg.kaggle_lso_folds()
    assert len(folds) == 3707 and folds.dataset.nunique() == 37
    assert folds.fold.value_counts().sort_index().tolist() == [719, 755, 763, 782, 688]


def test_train_hooks_stop_early_in_lso_mode_and_resume_stops_again(tmp_path, monkeypatch):
    from test_third_party_graph import _fake_authors_loop, _fake_ns
    monkeypatch.setattr(torch, "save", torch.save)   # restored after the test
    real_save = torch.save

    def run(resume=False):
        ns = _fake_ns()
        args = SimpleNamespace(mode="lso", resume=resume, max_epochs=100, patience=2, max_steps=None,
                               max_eval=None, keep_periodic=False)
        hooks = rg.TrainHooks(ns, args, tmp_path, tmp_path / "log.csv")
        hooks.install()
        try:
            with pytest.raises(rg.StopTraining):
                _fake_authors_loop(ns, tmp_path, num_epochs=60)
        finally:
            torch.save = real_save
        return hooks

    first = run()
    v = first.hist["val_mae"]
    best = int(np.argmin(v)) + 1
    assert len(v) == best + 2 and "no improvement for 2 epochs" in first.stop_reason
    assert first.summary()["val_only_best"]["epoch"] == best and first.summary()["stop_reason"] == first.stop_reason
    again = run(resume=True)                       # e.g. a crash during the final scoring
    assert again.resumed_from == len(v) and again.hist["val_mae"] == v and again.stop_reason == first.stop_reason


def test_rewire_graph_tolerates_a_few_one_directional_pairs():
    ei, ea, n = _authors_style_graph()
    drop = int(np.flatnonzero((ei[0] < ei[1]).numpy())[0])          # remove one direction of one pair
    keep = torch.ones(ei.shape[1], dtype=torch.bool)
    keep[drop] = False
    new_ei, new_ea, info = rg.rewire_graph(ei[:, keep], ea[keep], n)
    assert info["real_one_directional_pairs"] == 1 and info["degrees_equal"]
    assert new_ei.shape[1] == ei.shape[1]                            # the pair counts in both directions again
    fwd = np.flatnonzero((ei[0] < ei[1]).numpy())[:20]
    keep[fwd] = False
    with pytest.raises(RuntimeError, match="one direction only"):
        rg.rewire_graph(ei[:, keep], ea[keep], n)
    loop = torch.cat([ei, torch.tensor([[0], [0]])], 1)
    with pytest.raises(RuntimeError, match="self loops"):
        rg.rewire_graph(loop, torch.cat([ea, torch.zeros(1, 3)]), n)
