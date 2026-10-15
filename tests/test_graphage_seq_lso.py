"""Tests for ``run_graphage_seq_lso.py`` (graphage-seq under leave-study-out; P5).

CPU only, toy sizes. Design items (a)-(k) of the P5 design:

(a) ``split_copy`` on the real copy: one marker each, the pieces join back, the line offsets;
(b) the real copy still has the call sites the hooks assume, and nothing after the deletions
    reads the deleted frames;
(c) P3's degree stand-in == the copy's ``compute_max_in_degree_and_histogram`` (result and the
    torch RNG state afterwards); on an empty graph the authors' function fails, the stand-in not;
(d) one PyG loader start == ``advance(s0)``; KFold, StudyKFold, group_folds, rewiring and the
    pandas/sklearn splits leave the global torch and NumPy states alone;
(e) initial-weight equality: the within-study path (``--init-check within``) and the LSO real,
    none and rewired runs give the same parameter sha256 and sum; without the loader draw (the
    P3 bug) the run stops, and the weights differ;
(f) PNA buffers = the real graph's in every arm; no edges gives a finite forward pass; an
    all-zero degree vector raises ZeroDivisionError;
(g) the authors' loop with scripted metrics: labels by loader identity, patience 20, cap,
    first-minimum selection, their rule flag (L1436), no test-chosen or resume file, P3's CSV;
(h) stall rule: R2 <= 0 in epochs 1-10 -> exit 3 and stalled_*.json, a later R2 > 0 does not
    stop; the printed lines parse with the queue's stall checks;
(i) resume == uninterrupted run (7 epochs vs 4 + 3), and a resume past epoch 10;
(j) guards (resume file, copy pin, node order, second graph build, init reference, device,
    lock, restart, file order);
(k) final scoring: truths = ages, P3's prediction columns, the 0.01-year rescore rule,
    validation rows = StudyKFold group 2 = P6's rule.

The end-to-end tests run the REAL working copy (sha256-pinned), unchanged, on toy inputs the
test writes (a 34-row manifest CSV, a CpG list, 16 small study files): the copy reads its input
folders from GRAPHAGE_KAGGLE_INPUT and GRAPHAGE_ALL_ORGANS4. Every pickle read is one this test
wrote. ``torch.cuda.is_available`` is patched to False, so the copy chooses the CPU. Tests that
need the copy are skipped if it is missing.
"""

import ast
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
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
import run_relage as rr  # noqa: E402
import run_graphage_seq_lso as seq  # noqa: E402
from local_patches import make_graph_blocked  # noqa: E402
from relage_patches import pna_degree_buffers  # noqa: E402

needs_copy = pytest.mark.skipif(not seq.COPY.exists(), reason="local graphage-seq working copy not found")
P3_PRED_COLUMNS = ["fold", "arm", "sample", "dataset", "age", "pred", "split", "epoch"]
P3_LOG_COLUMNS = ["epoch", "train_loss", "val_mae", "test_mae", "lr", "epoch_s", "their_rule_saved", "ram_peak_gb",
                  "gpu_peak_allocated_gb"]
META = ["age", "gender", "dataset", "tissue_type"]


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    """The GPU is busy with other runs: the copy and the hooks must not touch CUDA."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


# ---------------------------------------------------------------- helpers

def _real_text() -> str:
    if not seq.COPY.exists():
        pytest.skip("local graphage-seq working copy not found")
    assert seq.text_sha256(seq.COPY) == seq.COPY_SHA256
    return seq.COPY.read_text(encoding="utf-8")


def _top_level(names) -> str:
    """Source of the copy's top-level defs/classes with these names (found with ast; nothing runs)."""
    text = _real_text()
    lines = text.splitlines(keepends=True)
    out = {}
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            out[node.name] = "".join(lines[start - 1:node.end_lineno])
    assert sorted(out) == sorted(names)
    return "\n".join(out[n] for n in names)


def _authors(names, **ns) -> dict:
    """Execute the copy's definitions ``names`` in a namespace with the given globals."""
    from torch_geometric.nn import PNAConv
    g = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "PNAConv": PNAConv, "np": np, "pd": pd, **ns}
    exec(compile(_top_level(names), str(seq.COPY), "exec"), g)
    return g


def _toy_graph(n_cpg=60, n_samples=40, seed=1):
    """A graph from the blocked builder (both directions, attributes r / same chr / same gene)."""
    rng = np.random.default_rng(seed)
    genes = np.array(["A", "B", None], dtype=object)
    info = pd.DataFrame({"Chr": rng.choice([1, 2], n_cpg), "Symbol": rng.choice(genes, n_cpg),
                         "MapInfo": rng.integers(1, 1_000_000, n_cpg)})
    f = rng.normal(size=(n_samples, 4))
    load = rng.normal(size=(4, n_cpg)) * (rng.random((4, n_cpg)) < 0.3)
    meth = pd.DataFrame(f @ load + 0.5 * rng.normal(size=(n_samples, n_cpg)))
    ei, ea = make_graph_blocked(info, 0.7, 1e5, meth, 0.68, 0.66, edge_dim=3, verbose=False)
    assert ei.shape[1] > 50
    return ei, ea, n_cpg


def _loader(ei, ea, n, k):
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    return DataLoader([Data(x=torch.randn(n, 10), x_seq=torch.rand(n, 8), y=torch.tensor(float(i)), edge_index=ei,
                            edge_attr=ea) for i in range(k)], batch_size=1)


def _lso(monkeypatch, tmp_path, arm="real", **kw):
    monkeypatch.setattr(rg, "kaggle_lso_folds", lambda: pd.DataFrame({"dataset": [], "fold": []}))
    args = SimpleNamespace(lso_fold=0, arm=arm, tag="", lso_smoke=True, need_ram=0.01, max_eval=None, **kw)
    return seq.SeqLso({}, args, tmp_path)


# ---------------------------------------------------------------- toy inputs for the real copy

N_CPG = 30
SIZES = (12, 9, 14, 10, 11, 8, 13, 9, 12, 10, 11, 9, 14, 10, 12)


def _toy_inputs(root: Path, seed: int = 0) -> dict:
    """Files the real copy reads, at toy size: manifest CSV, CpG list, study files.

    CpGs 0-5, 6-11 and 12-17 follow one factor each and 18-23 follow age (strong correlations,
    so the graph has edges); 24-29 are noise. The study files list the CpGs in manifest order,
    plus two columns that are not on the CpG list.
    """
    rng = np.random.default_rng(seed)
    cpgs = [f"cg{i:08d}" for i in range(N_CPG)]
    extra = [f"cg9{i:07d}" for i in range(4)]               # manifest rows that are not on the CpG list
    ids = cpgs[:10] + extra[:2] + cpgs[10:20] + extra[2:] + cpgs[20:]
    m = len(ids)
    island = rng.random(m) < 0.5
    starts = rng.integers(1_000, 300_000, m)
    chrom = np.array([1, 2, 3] * (m // 3 + 1))[:m]
    manifest = pd.DataFrame({
        "IlmnID": ids, "Name": ids, "Chr": chrom, "MapInfo": rng.integers(1_000, 400_000, m),
        "Symbol": rng.choice(np.array(["GA", "GB", "GC", None], dtype=object), m),
        "CPG_ISLAND": island,
        "CPG_ISLAND_LOCATIONS": [f"{c}:{s}-{s + 500}" if i else np.nan for c, s, i in zip(chrom, starts, island)],
        "TSS_Coordinate": rng.integers(1_000, 400_000, m), "Gene_Strand": np.array(["+", "-"] * m)[:m],
        "Next_Base": np.array(["A", "C", "T"] * m)[:m], "Distance_to_TSS": rng.integers(0, 3000, m).astype(float),
        "SourceStrand": np.array(["TOP", "BOT"] * m)[:m],
        "TopGenomicSeq": ["".join(rng.choice(list("ACGT"), 60)) + "[CG]" + "".join(rng.choice(list("ACGT"), 60))
                          for _ in range(m)]})
    csv = root / "cpgsite-info" / "GPL8490_HumanMethylation27_270596_v.1.2.csv"
    csv.parent.mkdir(parents=True)
    with open(csv, "w", newline="", encoding="utf-8") as f:
        f.write("".join(f"[toy heading line {i}],\n" for i in range(7)))     # the copy skips 7 lines
        manifest.to_csv(f, index=False)
    altum = list(rng.permutation(cpgs))                     # the list's own order does not matter
    lst = root / "graph-age" / "example_dependencies" / "multi_platform_cpgs.pkl"
    lst.parent.mkdir(parents=True)
    pd.Series(altum).to_pickle(lst)                         # our own toy file

    n = sum(SIZES)
    age = rng.uniform(20, 80, n)
    X = np.empty((n, N_CPG))
    fac = rng.normal(size=(n, 3))
    for g in range(3):
        X[:, 6 * g:6 * g + 6] = 0.5 + 0.1 * fac[:, [g]] + 0.03 * rng.normal(size=(n, 6))
    X[:, 18:24] = 0.1 + 0.008 * age[:, None] + 0.03 * rng.normal(size=(n, 6))
    X[:, 24:] = rng.uniform(0.2, 0.8, size=(n, 6))
    datasets = np.repeat([f"S{i:02d}" for i in range(len(SIZES))], SIZES)
    sample_ids = [f"GSM{i:05d}" for i in rng.permutation(n)]
    frame = pd.DataFrame(X, columns=cpgs, index=sample_ids)
    frame.insert(0, "cg80000001", rng.random(n))           # not on the CpG list: select() drops it
    frame.insert(0, "cg80000000", rng.random(n))
    frame["age"], frame["gender"], frame["dataset"], frame["tissue_type"] = age, "F", datasets, "Whole blood"
    (root / "all_organs").mkdir()
    names = []
    for d, part in frame.groupby("dataset", sort=False):
        names.append(f"{d}.pkl")
        part.to_pickle(root / "all_organs" / names[-1])
    liver = frame.iloc[:3].assign(tissue_type="liver", dataset="SLIVER")
    liver.index = [f"GSMX{i}" for i in range(3)]
    liver.to_pickle(root / "all_organs" / "zz_liver.pkl")   # no blood rows: the copy skips it
    names.append("zz_liver.pkl")
    order = list(reversed(names))                            # not the folder's own listing order
    studies = sorted(frame.dataset.unique())
    folds = pd.DataFrame({"dataset": frame.dataset, "fold": frame.dataset.map({d: i % 3 for i, d in
                                                                               enumerate(studies)})})
    return {"root": root, "order": order, "altum": altum, "manifest_csv": csv, "frame": frame, "folds": folds}


def _within_expectations(toy: dict):
    """The authors' within-study split and fold-2 graph, recomputed independently of the runner."""
    from sklearn.model_selection import KFold, train_test_split
    tr, te = [], []
    for f in toy["order"]:
        d = pd.read_pickle(toy["root"] / "all_organs" / f)    # our own toy file
        a = d[d.columns[d.columns.isin(toy["altum"])].tolist() + META]
        b = a[a["tissue_type"].str.lower().str.contains("blood")].dropna()
        if len(b) <= 0:
            continue
        x, y = train_test_split(b, test_size=0.2, random_state=42)
        tr.append(x)
        te.append(y)
    train_combined, test_combined = pd.concat(tr), pd.concat(te)
    tri = list(KFold(n_splits=5, shuffle=True, random_state=42).split(train_combined))[2][0]
    fold_train = train_combined.iloc[tri, :].sample(frac=1, random_state=42)
    X = fold_train.drop(columns=META).astype("float")
    info = pd.read_csv(toy["manifest_csv"], skiprows=7)
    info = info[info.IlmnID.isin(toy["altum"])]
    ei, _ = make_graph_blocked(info, 0.70, 1e5, X, 0.70 - 0.02, 0.70 - 0.04, edge_dim=3, verbose=False)
    return ({"n_train_combined": len(train_combined), "n_test": len(test_combined), "n_edges": int(ei.shape[1])},
            [str(i) for i in test_combined.index])


def _toy_runner(tmp_path, monkeypatch, stall_epochs=100, protocol=False):
    """Toy inputs, the runner's paths and checks pointed at them; ``run(*argv)`` calls ``seq.main``."""
    import matplotlib.pyplot as plt
    _real_text()
    toy = _toy_inputs(tmp_path / "kaggle")
    within, test_ids = _within_expectations(toy)
    order_file = tmp_path / "order.txt"
    order_file.write_text("\n".join(toy["order"]) + "\n")
    monkeypatch.setenv("GRAPHAGE_KAGGLE_INPUT", str(toy["root"]))
    monkeypatch.setenv("GRAPHAGE_ALL_ORGANS4", str(toy["root"]))
    monkeypatch.setenv("GRAPHAGE_SEQ_CHECKPOINT_DIR", "set by main()")   # restored after the test
    for obj, name, value in ((seq, "ALL_ORGANS", toy["root"] / "all_organs"), (seq, "OUT_DIR", tmp_path / "out"),
                             (seq, "DEFAULT_RUNS_ROOT", tmp_path / "runs"), (seq, "WITHIN", within),
                             (seq, "released_test_ids", lambda: test_ids), (seq, "STALL_EPOCHS", stall_epochs),
                             (rg, "kaggle_lso_folds", lambda: toy["folds"])):
        monkeypatch.setattr(obj, name, value)
    monkeypatch.setitem(rg.NAMED_ORDERS, "spartan", order_file)
    if protocol:
        monkeypatch.setattr(rr, "LSO_MAX_EPOCHS", 3)      # a short cap counts as the protocol's here
        monkeypatch.setattr(seq, "cuda_available", lambda: True)
        monkeypatch.setattr(seq, "PROTOCOL_DEVICE", "cpu")
    real_save = torch.save
    for obj, name in ((torch, "save"), (torch, "load"), (plt, "show"), (sys, "stdout"), (sys, "stderr"),
                      (pd, "read_pickle")):
        monkeypatch.setattr(obj, name, getattr(obj, name))   # main() replaces these; restored after the test
    monkeypatch.chdir(tmp_path)

    def run(*argv):
        torch.save = real_save                                # each run starts like a fresh process
        seq.main(["--need-ram", "0.01", "--need-ram-start", "0.01", *argv])
    return SimpleNamespace(run=run, toy=toy, within=within, test_ids=test_ids, out=tmp_path / "out",
                           runs=tmp_path / "runs", real_save=real_save)


def _exit_code(fn, *argv) -> int:
    with pytest.raises(SystemExit) as e:
        fn(*argv)
    return e.value.code


def _scripted(monkeypatch, train_r2, val_off, test_off) -> SimpleNamespace:
    """Replace the authors' train/test functions (after piece C) by scripted ones with their signatures.

    Validation MAE = val_off[epoch-1] + 0.001 x mean age of the scored rows; test MAE likewise
    with test_off. The first call of an epoch gets val_off (the authors' order); the age term
    shows which rows were scored. The returned object's lists can be changed between runs.
    """
    script = SimpleNamespace(train_r2=train_r2, val_off=val_off, test_off=test_off, calls={}, interrupt_at=None)

    def train_hierarchical(train_loader, model, optimizer, criterion, epoch, show_plot=True):
        if script.interrupt_at == epoch:             # Ctrl+C in this epoch; the authors' loop catches it
            script.interrupt_at = None
            raise KeyboardInterrupt
        next(iter(train_loader))                     # one loader start, as in the authors' loop
        return 100.0 / epoch, 5.0, 25.0, float(script.train_r2[epoch - 1])

    def test_hierarchical(loader, model, criterion, epoch=None, show_plot=True):
        ys = np.array([float(d.y) for d in loader.dataset])
        k = script.calls.get(epoch, 0)
        script.calls[epoch] = k + 1
        off = 0.0 if epoch is None else (script.val_off if k == 0 else script.test_off)[epoch - 1]
        mae = float(off + 0.001 * ys.mean())
        return mae, mae ** 2, 0.5, ys, ys + 1.0, pd.DataFrame({"MAE": [mae]})

    orig = seq.SeqLsoHooks.install

    def install(self):
        script.calls.clear()                         # a new run (process) starts counting again
        self.ns["train_hierarchical"], self.ns["test_hierarchical"] = train_hierarchical, test_hierarchical
        orig(self)
    monkeypatch.setattr(seq.SeqLsoHooks, "install", install)
    return script


# ---------------------------------------------------------------- (a), (b): the real copy

@needs_copy
def test_split_copy_on_the_real_copy():
    text = _real_text()
    pieces = seq.split_copy(text)
    assert "".join(pieces[k][0] for k in "ABCF") == text                 # F is not indented, so dedent keeps it
    assert [pieces[k][1] + 1 for k in "BCF"] == [311, 334, 1505]          # first line of each piece
    lines = text.splitlines()
    assert lines[310].startswith(seq.A_END) and lines[333].startswith(seq.B_END)
    assert lines[1504] == "cross_validation_training(" and pieces["A"][0].count("\n") == 310
    for name, (code, offset) in pieces.items():                          # tracebacks show the copy's lines
        first = code.splitlines()[0]
        assert lines[offset] == first, name
    assert all(text.count(m) == 1 for m in (seq.A_END, seq.B_END))
    with pytest.raises(RuntimeError, match="occurs 2 times"):
        seq.split_copy(text + "\n" + seq.B_END + "\n")
    with pytest.raises(RuntimeError, match="calls of cross_validation_training"):
        seq.split_copy(text + "\ncross_validation_training(param_grid)\n")


@needs_copy
def test_real_copy_has_the_hooked_call_sites():
    text = _real_text()
    tree = ast.parse(text)
    defs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    cvt = defs["cross_validation_training"]
    body = ast.get_source_segment(text, cvt)
    assert "kf = KFold(n_splits=k, shuffle=True, random_state=42)" in body
    for pat in (r"^DESIRED_FOLD\s*=\s*2\b", r"^K_FOLDS\s*=\s*5\b", r"^NUM_EPOCHS\s*=\s*150\b", r"^random_seed = 0$",
                r"^torch\.manual_seed\(random_seed\)$",
                r"^CHECKPOINT_DIR = os\.environ\.get\('GRAPHAGE_SEQ_CHECKPOINT_DIR', 'checkpoint'\)$"):
        assert re.search(pat, text, re.M), pat
    assert "fold_train = data_array.iloc[train_index, :].sample(frac=1, random_state=42)" in body
    assert "ckpt = load_cv_checkpoint(CKPT_PATH)" in body and "scheduler_h.step(val_mae)" in body
    assert "if val_mae < best_val_mae and test_mae < 5.5:" in body                       # L1436
    # the degree call comes just before the model: only prints and comments in between
    deg = body.index("max_degree, deg = compute_max_in_degree_and_histogram(train_loader_h)")
    model = body.index("model_h = HierarchicalNet(")
    between = [s.strip() for s in body[deg:model].splitlines()[1:]]
    assert all(s == "" or s.startswith(("#", "print(")) for s in between), between
    calls = [m.start() for m in (re.search(p, body) for p in (
        r"cur_edge_index, cur_edge_attr = make_graph\(", r"train_loader_h = data_loader_maker_hierarchical\(",
        r"val_loader_h = data_loader_maker_hierarchical\(", r"test_loader_h = data_loader_maker_hierarchical\(",
        r"compute_max_in_degree_and_histogram\(train_loader_h\)", r"model_h = HierarchicalNet\(",
        r"train_hierarchical\(\s*train_loader_h", r"test_hierarchical\(\s*val_loader_h",
        r"test_hierarchical\(\s*test_loader_h", r"scheduler_h\.step\(val_mae\)", r"save_cv_checkpoint\(\s*CKPT_PATH"))]
    assert calls == sorted(calls)
    by_name = {}
    for node in ast.walk(cvt):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            by_name.setdefault(node.func.id, []).append(node)
    (save,) = by_name["save_cv_checkpoint"]
    assert len(save.args) == 13
    (mg,) = by_name["make_graph"]
    assert [a.id for a in mg.args] == ["filtered_information", "THRESHOLD_CORR", "THRESHOLD_DIST", "X_fold_train",
                                        "cpg2node", "chromosomes"]
    (hn,) = by_name["HierarchicalNet"]
    assert [k.arg for k in hn.keywords][0] == "deg" and not hn.args
    makers = by_name["data_loader_maker_hierarchical"]
    assert len(makers) == 3 and all(len(c.args) == 7 and c.keywords[0].arg == "batch_size" for c in makers)
    assert [a.arg for a in defs["train_hierarchical"].args.args] == ["train_loader", "model", "optimizer", "criterion",
                                                                     "epoch", "show_plot"]
    assert [a.arg for a in defs["test_hierarchical"].args.args] == ["loader", "model", "criterion", "epoch",
                                                                    "show_plot"]
    # the authors' per-epoch print does not match the queue's stall check, so the runner prints its own
    assert "print(f'  Train - Loss: {average_loss:.4f}, MAE: {mae:.4f}, MSE: {mse:.4f}, R2: {r2:.4f}')" in text
    assert not re.search(r"Epoch \{epoch\}/\{?1000", text)
    # nothing after the deletions reads the deleted names: no def or class, not F, and not C for B's names
    deleted = set(seq.AFTER_B_UNUSED + seq.AFTER_C_UNUSED)
    for name, node in defs.items():
        assert not {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} & deleted, name
    pieces = seq.split_copy(text)
    assert not {n.id for n in ast.walk(ast.parse(pieces["F"][0])) if isinstance(n, ast.Name)} & deleted
    c_loads = {n.id for n in ast.walk(ast.parse(pieces["C"][0])) if isinstance(n, ast.Name)
               and isinstance(n.ctx, ast.Load)}
    assert not c_loads & set(seq.AFTER_B_UNUSED) and {"X_train", "train_data", "variables_check"} <= c_loads


# ---------------------------------------------------------------- (c), (d): degree stand-in and RNG facts

@needs_copy
def test_degree_stand_in_equals_the_authors_function_and_its_rng_draw(tmp_path, monkeypatch):
    ns = _authors(["compute_max_in_degree_and_histogram"])
    authors = ns["compute_max_in_degree_and_histogram"]
    ei, ea, n = _toy_graph()
    loader = _loader(ei, ea, n, 7)
    lso = _lso(monkeypatch, tmp_path, arm="real")
    lso.real_ei, lso.made = ei, [{"loader": loader}]
    torch.manual_seed(5)
    theirs = authors(loader)
    after_theirs = torch.get_rng_state()
    torch.manual_seed(5)
    ours = lso.degree_stand_in(loader)
    assert theirs[0] == ours[0] and torch.equal(theirs[1], ours[1])
    assert torch.equal(torch.get_rng_state(), after_theirs)               # the same draw
    torch.manual_seed(5)
    assert not torch.equal(torch.get_rng_state(), after_theirs)          # (the draw is real)
    assert lso.degree["avg_deg_lin"] == pytest.approx(float(pna_degree_buffers(ours[1])[0]))
    # 'none' arm: the authors' function fails on the empty graph, the stand-in gives the real degrees
    empty = _loader(torch.empty((2, 0), dtype=torch.long), torch.empty((0, 3)), n, 3)
    with pytest.raises(RuntimeError):
        authors(empty)
    none = _lso(monkeypatch, tmp_path, arm="none")
    none.real_ei, none.made = ei, [{"loader": empty}]
    max_d, deg = none.degree_stand_in(empty)
    assert max_d == theirs[0] and torch.equal(deg, theirs[1] // 7 * 3) and none.real_ei is None
    with pytest.raises(RuntimeError, match="other than the captured training loader"):
        lso.degree_stand_in(empty)


def test_expected_state_is_one_loader_draw_and_splits_leave_the_global_rngs_alone():
    from sklearn.model_selection import KFold, train_test_split
    from splits import group_folds
    ei, ea, n = _toy_graph()
    loader = _loader(ei, ea, n, 4)                                       # (building it draws; starting it once more)
    torch.manual_seed(0)
    np.random.seed(0)
    s0, n0 = torch.get_rng_state(), np.random.get_state()[1].copy()
    expected = seq.advance(s0)
    assert torch.equal(torch.get_rng_state(), s0) and not torch.equal(expected, s0)   # advance() is side-effect free
    frame = pd.DataFrame({"dataset": np.repeat(list("ABCDEFGHIJ"), 4), "x": np.arange(40.0)},
                         index=[f"s{i}" for i in range(40)])
    list(KFold(5, shuffle=True, random_state=42).split(frame))
    list(rg.StudyKFold(5, shuffle=True, random_state=42).split(frame))
    group_folds(frame.dataset.to_numpy(), 5, seed=0)
    frame.sample(frac=1, random_state=42)
    train_test_split(frame, test_size=0.2, random_state=42)
    rg.rewire_graph(ei, ea, n)
    assert torch.equal(torch.get_rng_state(), s0) and np.array_equal(np.random.get_state()[1], n0)
    for _ in loader:                                                     # one PyG loader start
        break
    assert torch.equal(torch.get_rng_state(), expected)
    assert seq.state_sha(expected) != seq.state_sha(s0)


def test_stall_reason():
    seq_r2 = [-0.1, -0.05, 0.0, -0.2, -0.01, -0.3, -0.02, -0.03, -0.04, -0.01]
    assert seq.stall_reason(seq_r2, 11, 10).startswith("stall rule: training R2 <= 0 in each of epochs 1-10")
    assert seq.stall_reason(seq_r2, 10, 10) is None                      # only after epoch 10
    assert seq.stall_reason(seq_r2[:9], 11, 10) is None
    assert seq.stall_reason(seq_r2[:9] + [0.001], 11, 10) is None        # R2 > 0 in epoch 10
    assert seq.stall_reason(seq_r2 + [0.5, 0.6], 13, 10) is not None     # a later R2 does not undo it
    assert seq.STALL_EPOCHS == 10


# ---------------------------------------------------------------- (e), (f): initial weights and PNA buffers

def _model(ns, deg, n):
    return ns["HierarchicalNet"](deg=deg, seq_len=122, original_dim=10, seq_embed_dim=8, num_cpgs=n)


@needs_copy
def test_dropping_the_loader_draw_changes_the_initial_weights():
    """The P3 bug (08:01): without the degree function's loader draw the model gets other weights."""
    ns = _authors(["HierarchicalNet"])
    ei, ea, n = _toy_graph()
    _, deg = rg.authors_degree_histogram(ei, 5)
    torch.manual_seed(0)
    torch.randn(7)                                                        # stands in for the prefix's draws
    s0 = torch.get_rng_state()
    torch.set_rng_state(seq.advance(s0))
    with_draw = seq.init_record(_model(ns, deg, n), s0, seq.advance(s0))
    torch.set_rng_state(s0)
    without = seq.init_record(_model(ns, deg, n), s0, seq.advance(s0))
    assert with_draw["param_sum"] != without["param_sum"] and with_draw["param_sha256"] != without["param_sha256"]
    torch.set_rng_state(seq.advance(s0))
    _, other_deg = rg.authors_degree_histogram(ei[:, : ei.shape[1] // 2], 9)   # weights do not depend on deg
    assert seq.init_record(_model(ns, other_deg, n), s0, seq.advance(s0)) == with_draw


@needs_copy
def test_pna_buffers_empty_graph_and_zero_degrees():
    ns = _authors(["HierarchicalNet"])
    ei, ea, n = _toy_graph()
    _, deg = rg.authors_degree_histogram(ei, 5)
    torch.manual_seed(0)
    model = _model(ns, deg, n).eval()
    lin, log = pna_degree_buffers(deg)
    agg = model.LastLayer.aggr_module
    assert torch.equal(agg.avg_deg_lin, lin) and torch.equal(agg.avg_deg_log, log)
    x, x_seq, batch = torch.rand(n, 10), torch.rand(n, 8), torch.zeros(n, dtype=torch.long)
    with torch.no_grad():
        real = model(x, x_seq, ei, ea, batch)
        none = model(x, x_seq, torch.empty((2, 0), dtype=torch.long), torch.empty((0, 3)), batch)
    assert torch.isfinite(real).all() and torch.isfinite(none).all() and real.shape == none.shape == (1,)
    assert not torch.equal(real, none)
    with pytest.raises(ZeroDivisionError):
        _model(ns, torch.zeros_like(deg), n)
    lso = SimpleNamespace(deg=deg)
    assert seq.SeqLso.check_degree_buffers(lso, model)["equal_ours"]
    assert seq.SeqLso.check_degree_buffers(SimpleNamespace(deg=deg * 2), model)["equal_ours"]   # scale-free
    lso.deg = deg.clone()
    lso.deg[0] += 1000                                                    # another histogram shape
    with pytest.raises(RuntimeError, match="differ from the degree stand-in's"):
        seq.SeqLso.check_degree_buffers(lso, model)


@needs_copy
def test_init_reference_and_protocol_runs_in_every_arm(tmp_path, monkeypatch):
    """(e) and (k) end to end: --init-check within, then protocol runs real / none / rewired."""
    t = _toy_runner(tmp_path, monkeypatch, protocol=True)
    t.run("--init-check", "within")
    ref = json.loads((t.out / "init_reference.json").read_text())
    assert ref["degree_check"]["stand_in_equals_authors"] and ref["degree_check"]["rng_state_after_equal"]
    assert ref["within"]["n_edges"] == t.within["n_edges"] and ref["within"]["test_order_matches_released_predictions"]
    assert ref["device"] == "cpu" and ref["cuda_rng_sha256"] is None and ref["modules"] == seq.module_hashes()
    assert not (t.runs / "graphage_seq_lso_init_within" / "checkpoint" / "cv_fold2_checkpoint.pth").exists()
    with pytest.raises(SystemExit, match="written once"):
        t.run("--init-check", "within")
    summaries = {}
    for arm in ("real", "none", "rewired"):
        t.run("--lso-fold", "0", "--arm", arm)
        summaries[arm] = json.loads((t.out / f"summary_f0_{arm}.json").read_text())
    for arm, s in summaries.items():
        ic = s["init_check"]
        assert not s["smoke"] and ic["enforced"] and ic["reference_match"] and ic["expected_state_ok"], arm
        assert (ic["param_sha256"], ic["param_sum"], ic["cpu_rng_sha256"]) == (
            ref["param_sha256"], ref["param_sum"], ref["cpu_rng_sha256"])
        assert s["pna_buffers"]["equal_ours"] and s["epochs_run"] == 3 and s["stop_reason"] == "epoch cap 3"
        assert s["max_abs_diff_vs_log"] <= rr.MAX_RESCORE_DIFF and not s["stall_rule"]["fired"]
        assert s["file_order"]["n_files_read"] == len(t.toy["order"]) and s["graph_impl"] == "blocked"
        assert set(s["frames_deleted"]) == set(seq.AFTER_B_UNUSED + seq.AFTER_C_UNUSED)
        assert s["provenance"]["copy_sha256"] == seq.COPY_SHA256
        ckpt = t.runs / f"graphage_seq_lso_f0_{arm}" / "checkpoint"
        assert (ckpt / "cv_fold2_all_metrics.csv").exists()
        assert not (ckpt / "cv_fold2_checkpoint.pth").exists() and not (ckpt / "cv_fold2_best_test_model.pth").exists()
    # (f) the same PNA constants and the same real graph in every arm
    assert summaries["real"]["degree"] == summaries["none"]["degree"] == summaries["rewired"]["degree"]
    assert summaries["real"]["pna_buffers"] == summaries["none"]["pna_buffers"] == summaries["rewired"]["pna_buffers"]
    reals = [s["graph"]["real"]["sha256_sorted_int64_keys"] for s in summaries.values()]
    assert len(set(reals)) == 1 and summaries["real"]["graph"]["real"]["n_edges"] > 0
    assert summaries["none"]["graph"]["arm"]["n_edges"] == 0
    rew = summaries["rewired"]["graph"]["arm"]
    assert rew["n_edges"] == summaries["real"]["graph"]["real"]["n_edges"] and rew["degrees_equal"]
    # (k) predictions: P3's columns, validation = group 2 of the outer-training studies, ages
    from splits import group_folds
    frame, folds = t.toy["frame"], t.toy["folds"]
    for arm in summaries:
        pred = pd.read_csv(t.out / f"predictions_f0_{arm}.csv.gz")
        assert list(pred.columns) == P3_PRED_COLUMNS and set(pred.split) == {"val", "test"}
        test_rows = pred[pred.split == "test"]["sample"].tolist()
        assert set(test_rows) == set(folds.index[folds.fold == 0])
        outer = frame.loc[[i for i in frame.index if folds.fold[i] != 0]]
        val_rows = pred[pred.split == "val"]["sample"].tolist()
        g = group_folds(outer.dataset.to_numpy(), 5, seed=0)
        assert set(val_rows) == set(outer.index[g == 2])
        assert len(val_rows) == summaries[arm]["inner_validation"]["n_val"]
        np.testing.assert_allclose(pred.age, frame.loc[pred["sample"], "age"].to_numpy())
        assert (pred.dataset.to_numpy() == frame.loc[pred["sample"], "dataset"].to_numpy()).all()
    assert {p.name for p in t.out.iterdir()} == {"init_reference.json"} | {
        f"{k}_f0_{a}{e}" for a in summaries for k, e in (("summary", ".json"), ("train_log", ".csv"),
                                                         ("predictions", ".csv.gz"))}
    log = pd.read_csv(t.out / "train_log_f0_real.csv")
    assert list(log.columns)[:len(P3_LOG_COLUMNS)] == P3_LOG_COLUMNS and list(log.columns) == ["epoch", *seq.HIST_KEYS]
    # finished runs: --resume only reports it, --resume --rescore scores it again
    before = (t.out / "summary_f0_real.json").read_bytes()
    t.run("--lso-fold", "0", "--arm", "real", "--resume")
    assert (t.out / "summary_f0_real.json").read_bytes() == before
    with pytest.raises(SystemExit, match="this run is finished"):
        t.run("--lso-fold", "0", "--arm", "real")
    t.run("--lso-fold", "0", "--arm", "real", "--resume", "--rescore")
    again = json.loads((t.out / "summary_f0_real.json").read_text())
    assert again["rescored"] and again["previous_run"]["wall_s_total"] == summaries["real"]["wall_s_total"]
    assert again["test_mae"] == pytest.approx(summaries["real"]["test_mae"], abs=1e-6)
    # (k) a rescored MAE more than 0.01 years off the logged one stops a protocol run
    last = t.runs / "graphage_seq_lso_f0_real" / "ours_last.pth"
    state = torch.load(last, weights_only=True)
    chosen = again["chosen_epoch"]
    state["history"]["test_mae"][chosen - 1] += 0.02
    t.real_save(state, last)
    assert _exit_code(t.run, "--lso-fold", "0", "--arm", "real", "--resume", "--rescore") == seq.EXIT_FATAL
    assert "rescored MAE differs" in (last.parent / "log.txt").read_text(encoding="utf-8")
    assert again["processes"][-1]["first_epoch"] is None                 # the rescoring process trained nothing
    assert [(p["first_epoch"], p["last_epoch"]) for p in summaries["real"]["processes"]] == [(1, 3)]
    # (k) scored truths must be the captured ages, in loader order
    orig = seq.SeqLso.final_eval

    def shifted(self, hooks, meta):
        self.made[1]["age"] = self.made[1]["age"] + 1.0
        return orig(self, hooks, meta)
    monkeypatch.setattr(seq.SeqLso, "final_eval", shifted)
    with pytest.raises(RuntimeError, match="not the captured rows"):
        t.run("--lso-fold", "0", "--arm", "none", "--resume", "--rescore")


@needs_copy
def test_without_the_loader_draw_the_run_stops_before_epoch_1(tmp_path, monkeypatch):
    t = _toy_runner(tmp_path, monkeypatch)

    def no_draw(self, loader):                       # P3's first stand-in: no loader pass
        self.deg = rg.authors_degree_histogram(self.real_ei, len(loader.dataset))[1]
        return int(self.real_ei[1].max()), self.deg
    monkeypatch.setattr(seq.SeqLso, "degree_stand_in", no_draw)
    assert _exit_code(t.run, "--lso-fold", "0", "--arm", "real", "--max-epochs", "1") == seq.EXIT_INIT_CHECK
    run_dir = t.runs / "graphage_seq_lso_smoke_f0_real"
    assert "InitCheckFailed" in (run_dir / "log.txt").read_text(encoding="utf-8")
    assert not (run_dir / "ours_last.pth").exists() and not (run_dir / "train_log_f0_real.csv").exists()


# ---------------------------------------------------------------- (g): the authors' loop, scripted metrics

@needs_copy
def test_authors_loop_with_scripted_metrics(tmp_path, monkeypatch):
    t = _toy_runner(tmp_path, monkeypatch)
    val_off = [5.0, 4.0, 3.0, 3.5, 3.0] + [3.2 + 0.01 * k for k in range(40)]   # first minimum: epoch 3 (tie at 5)
    test_off = [6.0, 5.0, 5.2, 4.0, 4.0, 6.0, 5.4] + [5.0] * 40
    _scripted(monkeypatch, [0.3] * 50, val_off, test_off)
    t.run("--lso-fold", "0", "--arm", "real", "--max-epochs", "40")
    run_dir = t.runs / "graphage_seq_lso_smoke_f0_real"
    s = json.loads((run_dir / "summary_f0_real.json").read_text())
    assert s["stop_reason"] == "no improvement for 20 epochs (best epoch 3)" and s["epochs_run"] == 23
    assert s["chosen_epoch"] == 3 and s["best_checkpoint"]["epoch"] == 3 and s["smoke"]
    log = pd.read_csv(run_dir / "train_log_f0_real.csv")
    assert list(log.columns)[:len(P3_LOG_COLUMNS)] == P3_LOG_COLUMNS
    pred = pd.read_csv(run_dir / "predictions_f0_real.csv.gz")
    mean_age = {sp: float(pred[pred.split == sp].age.mean()) for sp in ("val", "test")}
    np.testing.assert_allclose(log.val_mae, np.array(val_off[:23]) + 0.001 * mean_age["val"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(log.test_mae, np.array(test_off[:23]) + 0.001 * mean_age["test"], rtol=0, atol=1e-6)
    best, flags = float("inf"), []
    for v, te in zip(log.val_mae, log.test_mae):                         # L1436, replayed on the log
        flags.append(bool(v < best and te < 5.5))
        if flags[-1]:
            best = v
    assert log.their_rule_saved.tolist() == flags and any(flags) and not all(flags)
    ckpt = run_dir / "checkpoint"
    assert (ckpt / "cv_fold2_best_model.pth").exists()                   # the authors' rule file, never read
    assert not (ckpt / "cv_fold2_best_test_model.pth").exists() and not (ckpt / "cv_fold2_checkpoint.pth").exists()
    assert s["selection"]["test_best_for_reference"]["epoch"] == int(np.argmin(log.test_mae)) + 1
    authors = pd.read_csv(ckpt / "cv_fold2_all_metrics.csv")
    np.testing.assert_allclose(authors.val_mae, log.val_mae, atol=1e-6)
    np.testing.assert_allclose(authors.train_r2, log.train_r2, atol=1e-6)
    assert log.lr.iloc[-1] < log.lr.iloc[0]                              # the authors' scheduler on val MAE
    # the cap
    t.run("--lso-fold", "0", "--arm", "none", "--max-epochs", "5")
    capped = json.loads((t.runs / "graphage_seq_lso_smoke_f0_none" / "summary_f0_none.json").read_text())
    assert capped["stop_reason"] == "epoch cap 5" and capped["epochs_run"] == 5


def test_hooks_label_by_loader_identity(tmp_path):
    args = SimpleNamespace(resume=False, max_epochs=100, patience=20, max_steps=None, max_eval=None)
    calls = []

    def fake_test(loader, model, criterion, epoch=None, show_plot=True):
        calls.append(loader)
        return 1.0, 1.0, 0.5, None, None, None
    ns = {"train_hierarchical": None, "test_hierarchical": fake_test, "DataLoader": None,
          "ReduceLROnPlateau": torch.optim.lr_scheduler.ReduceLROnPlateau}
    real_save = torch.save
    try:
        hooks = seq.SeqLsoHooks(ns, args, tmp_path, tmp_path / "log.csv")
        hooks.install()
    finally:
        torch.save = real_save
    val, test, other = (SimpleNamespace(dataset=[0] * k) for k in (2, 3, 4))
    hooks.eval_loaders = {"val": val, "test": test}
    hooks.cur_epoch = 3
    with pytest.raises(RuntimeError, match="scored before the validation loader"):
        ns["test_hierarchical"](test, None, None, 3)
    with pytest.raises(RuntimeError, match="neither the captured validation"):
        ns["test_hierarchical"](other, None, None, 3)
    with pytest.raises(RuntimeError, match="outside the training loop"):
        ns["test_hierarchical"](val, None, None, None)
    ns["test_hierarchical"](val, None, None, 3)
    ns["test_hierarchical"](test, None, None, 3)
    assert calls == [val, test] and hooks._pending["val_mae"] == hooks._pending["test_mae"] == 1.0


# ---------------------------------------------------------------- (h): stall rule

README = AGENT_DIR / "third_party" / "README.md"
EPOCH_LINE, EPOCH_R2 = r"^Epoch [0-9]+/1000, Loss", r"R2: (-?[0-9.eE+-]+)"
LOCAL_LINE, LOCAL_R2 = r"^\[local\] epoch [0-9]+: ", r"train R2 (-?[0-9.eE+-]+)"


def _readme_checks() -> str:
    """The queue's two log checks, exactly as the README's P5 queue script defines them."""
    text = README.read_text(encoding="utf-8").replace("\r\n", "\n")
    funcs = re.findall(r"^(?:stalled|stalled_p5)\(\) \{\n.*?^\}\n", text, re.M | re.S)
    assert len(funcs) == 2 and all("[0-9.eE+-]+" in f for f in funcs)
    return "".join(funcs)


def _py_stalled(text: str, n: int, line_re: str, r2_re: str) -> bool:
    """Python statement of the queue's shell checks (grep, head, sed, awk)."""
    vals = [float(re.search(r2_re, ln).group(1)) for ln in text.splitlines() if re.match(line_re, ln)][:n]
    return len(vals) >= n and not any(v > 0 for v in vals)


def _git_bash() -> str | None:
    bash = shutil.which("bash")
    return None if not bash or "system32" in bash.lower() else bash   # WSL's bash would not see the path


def _shell_stalled(log: Path, n: int) -> tuple | None:
    """(stalled, stalled_p5) from the README's shell functions run in Git Bash; None without Git Bash."""
    bash = _git_bash()
    if bash is None:
        return None
    script = _readme_checks() + 'stalled "$1" "$2"; a=$?; stalled_p5 "$1" "$2"; echo "$a $?"'
    out = subprocess.run([bash, "-c", script, "_", log.as_posix(), str(n)], capture_output=True, text=True, timeout=60)
    return tuple(int(x) == 0 for x in out.stdout.split())


def _both_checks(log_path: Path) -> list:
    """Python statements of both log checks, then the README's shell functions if Git Bash is here."""
    text = log_path.read_text(encoding="utf-8")
    out = [_py_stalled(text, 10, EPOCH_LINE, EPOCH_R2), _py_stalled(text, 10, LOCAL_LINE, LOCAL_R2)]
    shell = _shell_stalled(log_path, 10)
    assert (shell is None) == (_git_bash() is None)                     # it ran wherever Git Bash exists
    return out + list(shell or [])


@needs_copy
def test_stall_rule_stops_with_exit_3_and_the_queue_checks_read_the_lines(tmp_path, monkeypatch):
    t = _toy_runner(tmp_path, monkeypatch, stall_epochs=10)
    r2 = [-0.13, -0.06, -0.05, -0.04, -0.2, -0.1, 0.0, -0.01, -0.02, -0.03, 0.4, 0.5]
    script = _scripted(monkeypatch, r2, [5.0 - 0.1 * k for k in range(20)], [9.0] * 20)
    args = ("--lso-fold", "1", "--arm", "none", "--max-epochs", "20")
    assert _exit_code(t.run, *args) == seq.EXIT_STALLED
    run_dir = t.runs / "graphage_seq_lso_smoke_f1_none"
    st = json.loads((run_dir / "stalled_f1_none.json").read_text())
    assert st["train_r2"] == r2[:10] and st["epochs_run"] == 10 and st["stall_rule"]["fired"]
    assert st["stop_reason"].startswith("stall rule") and st["result"] == "not trained (stall rule)"
    assert [(p["first_epoch"], p["last_epoch"]) for p in st["processes"]] == [(1, 10)]
    assert not (run_dir / "predictions_f1_none.csv.gz").exists() and not (run_dir / "summary_f1_none.json").exists()
    assert not t.out.exists()                                            # a smoke run writes nothing to results/
    log = (run_dir / "log.txt").read_text(encoding="utf-8")
    epoch_lines = [ln for ln in log.splitlines() if re.match(EPOCH_LINE, ln)]
    local_lines = [ln for ln in log.splitlines() if re.match(LOCAL_LINE, ln)]
    assert len(epoch_lines) == len(local_lines) == 10
    assert epoch_lines[0] == "Epoch 1/1000, Loss: 100.0, MAE: 5.0, MSE: 25.0, R2: -0.13"
    assert "train R2 -0.13 " in local_lines[0]
    assert all(_both_checks(run_dir / "log.txt"))
    assert not _py_stalled(log, 11, EPOCH_LINE, EPOCH_R2)                # only 10 lines
    # a stalled run is not resumed
    assert _exit_code(t.run, *args, "--resume") == seq.EXIT_STALLED
    # R2 > 0 in epoch 10 (and <= 0 afterwards): no stop
    script.train_r2 = r2[:9] + [0.01] + [-0.5] * 10
    t.run(*args[:-1], "12", "--tag", "_ok")
    ok_dir = t.runs / "graphage_seq_lso_smoke_f1_none_ok"
    s = json.loads((ok_dir / "summary_f1_none_ok.json").read_text())
    assert s["epochs_run"] == 12 and s["stop_reason"] == "epoch cap 12" and not s["stall_rule"]["fired"]
    assert not any(_both_checks(ok_dir / "log.txt"))


@needs_copy
def test_a_tiny_positive_r2_is_not_a_stall_anywhere(tmp_path, monkeypatch):
    """R2 = 3e-5 in epoch 10: neither the runner nor the README's log checks call it a stall."""
    t = _toy_runner(tmp_path, monkeypatch, stall_epochs=10)
    _scripted(monkeypatch, [-0.1] * 9 + [3e-5] + [-0.2] * 5, [5.0 - 0.1 * k for k in range(20)], [9.0] * 20)
    t.run("--lso-fold", "1", "--arm", "real", "--max-epochs", "12")
    run_dir = t.runs / "graphage_seq_lso_smoke_f1_real"
    s = json.loads((run_dir / "summary_f1_real.json").read_text())
    assert s["epochs_run"] == 12 and not s["stall_rule"]["fired"] and not (run_dir / "stalled_f1_real.json").exists()
    log = (run_dir / "log.txt").read_text(encoding="utf-8")
    assert re.search(r"^\[local\] epoch 10: .*train R2 3e-05 ", log, re.M)
    assert re.search(r"^Epoch 10/1000, Loss: .*R2: 3e-05$", log, re.M)
    assert not any(_both_checks(run_dir / "log.txt"))
    assert not t.out.exists()


# ---------------------------------------------------------------- (i): resume

LOGGED = ["train_loss", "val_mae", "test_mae", "lr", "their_rule_saved", "train_mae", "train_mse", "train_r2",
          "val_mse", "val_r2", "test_mse", "test_r2"]


@needs_copy
def test_resume_equals_an_uninterrupted_run_and_replays_epoch_10(tmp_path, monkeypatch):
    t = _toy_runner(tmp_path, monkeypatch)
    smoke = ("--lso-fold", "2", "--arm", "real", "--max-steps", "40", "--max-eval", "12")
    t.run(*smoke, "--max-epochs", "7", "--tag", "_full")
    t.run(*smoke, "--max-epochs", "4", "--tag", "_split")
    t.run(*smoke, "--max-epochs", "7", "--tag", "_split", "--resume")
    full_dir, split_dir = (t.runs / f"graphage_seq_lso_smoke_f2_real{x}" for x in ("_full", "_split"))
    full = pd.read_csv(full_dir / "train_log_f2_real_full.csv")
    split = pd.read_csv(split_dir / "train_log_f2_real_split.csv")
    assert list(split.epoch) == list(range(1, 8))
    pd.testing.assert_frame_equal(full[LOGGED], split[LOGGED], check_exact=False, rtol=0, atol=1e-6)
    a = torch.load(full_dir / "ours_last.pth", weights_only=True)
    b = torch.load(split_dir / "ours_last.pth", weights_only=True)
    for k in a["model"]:
        torch.testing.assert_close(a["model"][k], b["model"][k], rtol=0, atol=1e-6)
    assert a["best_epoch"] == b["best_epoch"]
    s = json.loads((split_dir / "summary_f2_real_split.json").read_text())
    assert s["selection"]["resumed_from_epoch"] == 4 and s["timing"]["measured_epochs"] == [5, 6, 7]
    assert s["init_check"]["param_sha256"] == json.loads(
        (full_dir / "summary_f2_real_full.json").read_text())["init_check"]["param_sha256"]
    # a resume past epoch 10 replays the authors' every-10-epochs print
    t.run(*smoke, "--max-epochs", "11", "--tag", "_split", "--resume")
    t.run(*smoke, "--max-epochs", "12", "--tag", "_split", "--resume")
    log = (split_dir / "log.txt").read_text(encoding="utf-8")
    assert "(replayed epoch: per-age-group table not recomputed)" in log
    epochs = [int(m.group(1)) for m in re.finditer(r"^Epoch ([0-9]+)/1000, Loss", log, re.M)]
    assert epochs == list(range(1, 13))                                   # each epoch once, across 5 processes
    assert "Traceback" not in log
    procs = json.loads((split_dir / "summary_f2_real_split.json").read_text())["processes"]
    assert [(p["resumed_from_epoch"], p["first_epoch"], p["last_epoch"]) for p in procs] == [
        (None, 1, 4), (4, 5, 7), (7, 8, 11), (11, 12, 12)]
    assert all(p["copy_sha256"] == seq.COPY_SHA256 and p["versions"]["torch"] == torch.__version__ for p in procs)
    assert not t.out.exists()                                            # smoke runs write nothing to results/


# ---------------------------------------------------------------- review fixes: Ctrl+C, best/last window, lock

@needs_copy
def test_ctrl_c_writes_no_outputs_and_resume_continues(tmp_path, monkeypatch):
    """The authors' loop catches KeyboardInterrupt and returns: the runner must not score that run."""
    t = _toy_runner(tmp_path, monkeypatch)
    script = _scripted(monkeypatch, [0.3] * 20, [5.0 - 0.1 * k for k in range(20)], [9.0] * 20)
    script.interrupt_at = 4
    args = ("--lso-fold", "0", "--arm", "real", "--max-epochs", "6")
    with pytest.raises(RuntimeError, match="without the runner's stop after 3 epochs"):
        t.run(*args)                                                     # a non-zero exit
    run_dir = t.runs / "graphage_seq_lso_smoke_f0_real"
    assert not (run_dir / "summary_f0_real.json").exists() and not (run_dir / "predictions_f0_real.csv.gz").exists()
    assert torch.load(run_dir / "ours_last.pth", weights_only=True)["epoch"] == 3
    with pytest.raises(SystemExit, match="unfinished run"):              # not "finished"
        t.run(*args)
    t.run(*args, "--resume")
    s = json.loads((run_dir / "summary_f0_real.json").read_text())
    assert s["epochs_run"] == 6 and s["stop_reason"] == "epoch cap 6" and s["selection"]["resumed_from_epoch"] == 3
    assert [(p["first_epoch"], p["last_epoch"]) for p in s["processes"]] == [(1, 3), (4, 6)]
    log = (run_dir / "log.txt").read_text(encoding="utf-8")
    assert [int(m.group(1)) for m in re.finditer(r"^Epoch ([0-9]+)/1000, Loss", log, re.M)] == list(range(1, 7))
    assert not t.out.exists()


def test_protocol_scoring_needs_a_stop_reason(tmp_path, monkeypatch):
    lso = _lso(monkeypatch, tmp_path, arm="real")
    lso.args.lso_smoke = False
    with pytest.raises(RuntimeError, match="without a stop reason"):
        lso.final_eval(SimpleNamespace(stop_reason=None), {})


@needs_copy
def test_resume_after_a_stop_between_the_best_and_last_saves(tmp_path, monkeypatch):
    t = _toy_runner(tmp_path, monkeypatch)
    _scripted(monkeypatch, [0.3] * 20, [5.0 - 0.1 * k for k in range(20)], [9.0] * 20)   # val improves every epoch
    base = ("--lso-fold", "0", "--arm", "real")
    t.run(*base, "--max-epochs", "3")
    run_dir = t.runs / "graphage_seq_lso_smoke_f0_real"
    best, staged, last = (run_dir / f for f in ("ours_best_val.pth", "ours_best_val.next.pth", "ours_last.pth"))
    state = torch.load(last, weights_only=True)
    assert state["best_epoch"] == 3 and state["best_sha256"] == rr.file_sha256(best) and not staged.exists()
    # (1) stopped after ours_last.pth, before the rename: the staged file is the one ours_last.pth recorded
    os.replace(best, staged)
    t.real_save({"previous_best": torch.zeros(1)}, best)
    t.run(*base, "--max-epochs", "4", "--resume")
    assert not staged.exists() and "finished the interrupted rename" in (run_dir / "log.txt").read_text("utf-8")
    s = json.loads((run_dir / "summary_f0_real.json").read_text())
    assert s["epochs_run"] == 4 and s["best_checkpoint"]["epoch"] == 4
    # (2) stopped after staging, before ours_last.pth: the staged file belongs to an unsaved epoch
    t.real_save({"unsaved_epoch": torch.ones(1)}, staged)
    t.run(*base, "--max-epochs", "5", "--resume")
    assert not staged.exists() and "removed a staged best checkpoint" in (run_dir / "log.txt").read_text("utf-8")
    s = json.loads((run_dir / "summary_f0_real.json").read_text())
    assert s["epochs_run"] == 5 and s["best_checkpoint"]["sha256"] == rr.file_sha256(best)
    # (3) a best file that ours_last.pth does not know, with nothing staged: a retry cannot fix it
    t.real_save({"other": torch.ones(2)}, best)
    assert _exit_code(t.run, *base, "--max-epochs", "6", "--resume") == seq.EXIT_FATAL
    assert "cannot be resumed safely" in (run_dir / "log.txt").read_text("utf-8")
    assert not t.out.exists()


def test_lock_counts_only_this_runner_on_the_same_run(tmp_path):
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "run_graphage_seq_lso.py",
                               "--lso-fold", "2", "--arm", "none"])
    try:
        time.sleep(0.5)
        assert seq.lock_holder_is_this_run(holder.pid, 2, "none")
        assert not seq.lock_holder_is_this_run(holder.pid, 2, "real")           # another arm
        assert not seq.lock_holder_is_this_run(holder.pid, 1, "none")           # another fold
        assert not seq.lock_holder_is_this_run(holder.pid, init_check=True)
        assert not seq.lock_holder_is_this_run(os.getpid(), 2, "none")          # python, but not the runner
        assert not seq.lock_holder_is_this_run(999999, 2, "none")               # no such process
        lock = tmp_path / ".lock"
        lock.write_text(str(holder.pid))
        with pytest.raises(SystemExit, match="in use by process"):
            with seq.run_lock(tmp_path, 2, "none"):
                pass
        with seq.run_lock(tmp_path, 2, "real"):                                 # stale for this run: removed
            assert lock.read_text() == str(os.getpid())
        assert not lock.exists()
    finally:
        holder.kill()
        holder.wait()


# ---------------------------------------------------------------- (j): guards

def _fake_reference(t, **change) -> dict:
    ref = {k: None for k in seq.INIT_KEYS}
    ref.update({"param_sum": 1.0, "param_sha256": "0" * 64, "n_parameters": 1, "cpu_rng_sha256": "0" * 64,
                "device": "cpu", "copy_sha256": seq.COPY_SHA256, "modules": seq.module_hashes(),
                "versions": seq.versions(), **change})
    t.out.mkdir(parents=True, exist_ok=True)
    (t.out / "init_reference.json").write_text(json.dumps(ref))
    return ref


@needs_copy
def test_init_reference_guards(tmp_path, monkeypatch, capsys):
    t = _toy_runner(tmp_path, monkeypatch, protocol=True)
    real = ("--lso-fold", "0", "--arm", "real")
    assert _exit_code(t.run, *real) == seq.EXIT_INIT_CHECK                # no reference
    _fake_reference(t, modules={**seq.module_hashes(), "run_graphage.py": "x"})
    assert _exit_code(t.run, *real) == seq.EXIT_INIT_CHECK                # a module changed since the reference
    _fake_reference(t, versions={**seq.versions(), "torch_geometric": "2.0.0"})
    assert _exit_code(t.run, *real) == seq.EXIT_INIT_CHECK                # another PyG than the reference's
    assert "torch_geometric 2.0.0 ->" in capsys.readouterr().out
    _fake_reference(t)                                                    # right modules, wrong weights
    assert _exit_code(t.run, *real) == seq.EXIT_INIT_CHECK
    run_dir = t.runs / "graphage_seq_lso_f0_real"
    assert "InitCheckFailed" in (run_dir / "log.txt").read_text(encoding="utf-8")
    assert not (run_dir / "ours_last.pth").exists() and not (t.out / "train_log_f0_real.csv").exists()
    # a smoke run only logs the difference
    t.run(*real, "--max-epochs", "1", "--max-steps", "10", "--max-eval", "5")
    s = json.loads((t.runs / "graphage_seq_lso_smoke_f0_real" / "summary_f0_real.json").read_text())
    ic = s["init_check"]
    assert not ic["reference_match"] and not ic["enforced"] and "param_sha256" in ic["differences"]
    # protocol runs need CUDA, and the copy's device must be the protocol's (a retry cannot fix either)
    monkeypatch.setattr(seq, "cuda_available", lambda: False)
    capsys.readouterr()
    assert _exit_code(t.run, "--lso-fold", "1", "--arm", "none") == seq.EXIT_FATAL
    assert "protocol runs need CUDA" in capsys.readouterr().out
    monkeypatch.setattr(seq, "cuda_available", lambda: True)
    monkeypatch.setattr(seq, "PROTOCOL_DEVICE", "cuda")
    assert _exit_code(t.run, "--lso-fold", "1", "--arm", "none") == seq.EXIT_FATAL
    log = (t.runs / "graphage_seq_lso_f1_none" / "log.txt").read_text(encoding="utf-8")
    assert "protocol runs need cuda; the copy chose cpu" in log


@needs_copy
def test_run_guards(tmp_path, monkeypatch, capsys):
    t = _toy_runner(tmp_path, monkeypatch)
    smoke = ("--lso-fold", "0", "--arm", "none", "--max-epochs", "1", "--max-steps", "10", "--max-eval", "5")
    run_dir = t.runs / "graphage_seq_lso_smoke_f0_none"
    (run_dir / "checkpoint").mkdir(parents=True)
    (run_dir / "checkpoint" / "cv_fold2_checkpoint.pth").write_bytes(b"never loaded")
    with pytest.raises(SystemExit, match="cv_fold2_checkpoint.pth exists"):
        t.run(*smoke)
    (run_dir / "checkpoint" / "cv_fold2_checkpoint.pth").unlink()
    (run_dir / ".lock").write_text(str(os.getpid()))                     # a live PID, but not this runner: stale
    capsys.readouterr()
    t.run(*smoke)
    assert (run_dir / "summary_f0_none.json").exists() and not (run_dir / ".lock").exists()
    assert "removing a stale lock" in capsys.readouterr().out
    assert not t.out.exists()                                            # a smoke run writes nothing to results/
    with pytest.raises(SystemExit, match="finished"):
        t.run(*smoke)
    (run_dir / "summary_f0_none.json").unlink()                         # as if it stopped before scoring
    with pytest.raises(SystemExit, match="unfinished run"):
        t.run(*smoke)
    monkeypatch.setattr(seq, "COPY_SHA256", "0" * 64)
    capsys.readouterr()
    assert _exit_code(t.run, *smoke, "--resume") == seq.EXIT_FATAL
    assert "not the pinned" in capsys.readouterr().out
    monkeypatch.setattr(seq, "COPY_SHA256", seq.text_sha256(seq.COPY))
    crlf = tmp_path / "crlf.py"                                          # line endings do not change the pin
    crlf.write_bytes(b"a = 1\r\nb = 2\r\n")
    lf = tmp_path / "lf.py"
    lf.write_bytes(b"a = 1\nb = 2\n")
    assert seq.text_sha256(crlf) == seq.text_sha256(lf) == hashlib.sha256(b"a = 1\nb = 2\n").hexdigest()
    # the file-order hook off: the within-study split check fails, and the error is in log.txt
    monkeypatch.setattr(seq, "listdir_order", lambda folder, order: contextlib.nullcontext())
    with pytest.raises(RuntimeError, match="not the authors'"):
        t.run(*smoke, "--tag", "_order")
    log = (t.runs / "graphage_seq_lso_smoke_f0_none_order" / "log.txt").read_text(encoding="utf-8")
    assert "Traceback" in log and "not the authors'" in log
    with pytest.raises(SystemExit):
        t.run("--lso-fold", "0", "--rescore")                             # --rescore needs --resume
    with pytest.raises(SystemExit):
        t.run("--init-check", "within", "--lso-fold", "0")                # the reference takes no fold


def test_node_order_and_second_graph_build(tmp_path, monkeypatch):
    lso = _lso(monkeypatch, tmp_path, arm="real")
    ids = ["cg1", "cg2", "cg3"]
    info = pd.DataFrame({"IlmnID": ids}, index=ids)
    lso.ns.update({"filtered_information": info, "seq_data": np.zeros((3, 8))})
    built = []
    make_graph = lso.guard(lambda *a: built.append(a) or "graph")
    with pytest.raises(RuntimeError, match="node order"):
        make_graph(info, 0.7, 1e5, pd.DataFrame(columns=["cg2", "cg1", "cg3"]), None, None)
    lso._graph_calls = 0
    assert make_graph(info, 0.7, 1e5, pd.DataFrame(columns=ids), None, None) == "graph" and len(built) == 1
    with pytest.raises(RuntimeError, match="second time"):
        make_graph(info, 0.7, 1e5, pd.DataFrame(columns=ids), None, None)
    lso.ns["seq_data"] = np.zeros((2, 8))
    with pytest.raises(RuntimeError, match="seq_data has 2 rows"):
        seq.check_node_order(lso.ns, info, pd.DataFrame(columns=ids))


def test_smoke_routing_and_run_dirs():
    base = dict(max_steps=None, max_eval=None, max_epochs=rg.LSO_MAX_EPOCHS, patience=rg.LSO_PATIENCE,
                order="spartan", graph="blocked", lso_fold=3, arm="none", tag="")
    assert not rr.is_smoke(SimpleNamespace(**base))
    args = SimpleNamespace(**base, lso_smoke=False)
    assert seq.default_run_dir(args).name == "graphage_seq_lso_f3_none"
    args.lso_smoke, args.tag = True, "_r2"
    assert seq.default_run_dir(args).name == "graphage_seq_lso_smoke_f3_none_r2"
    assert seq.HIST_KEYS[:len(P3_LOG_COLUMNS) - 1] == tuple(P3_LOG_COLUMNS[1:])
    assert set(seq.MODULES) == {"run_graphage.py", "run_relage.py", "run_graphage_seq.py", "local_patches.py",
                                "relage_patches.py", "run_graphage_seq_lso.py"}
