"""Check that our row-blocked ``make_graph`` gives exactly the authors' graph.

``third_party/local_patches.make_graph_blocked`` replaces the authors'
``make_graph`` only to cut peak memory. These tests run the authors' original
function (read from the cloned GraphAge notebook and from Li et al.'s script)
and the blocked one on the same small input, and require identical edge_index
(same edges, same order) and identical edge_attr. They are skipped if the
clones in ``../Data/external/code`` are missing. Two more tests cover the
``os.listdir`` order hook and the file-order recovery.

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe -m pytest -q tests/test_third_party_graph.py
"""

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.spatial.distance import pdist, squareform

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
sys.path.insert(0, str(AGENT_DIR / "third_party"))
from config import EXTERNAL_DIR  # noqa: E402
from local_patches import blocked_make_graph_for, make_graph_blocked  # noqa: E402

CODE_DIR = EXTERNAL_DIR / "code"
GRAPHAGE_NB = CODE_DIR / "GraphAge" / "graphage-final-version-for-result-and-explanation.ipynb"
SEQ_SCRIPT = CODE_DIR / "graphage-seq" / "graphagewithseq_no_cnn.py"


def _original_from_notebook():
    """Return the authors' ``make_graph`` source from the GraphAge notebook."""
    cells = json.loads(GRAPHAGE_NB.read_text(encoding="utf-8"))["cells"]
    for c in cells:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and src.lstrip().startswith("def make_graph("):
            return src
    raise LookupError("make_graph cell not found")


def _original_from_script():
    """Return the authors' ``make_graph`` source from graphagewithseq_no_cnn.py."""
    text = SEQ_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(text)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_graph")
    return ast.get_source_segment(text, node)


def _load_original(source: str):
    """Exec the original function with the globals it expects."""
    ns = {"np": np, "torch": torch, "pdist": pdist, "squareform": squareform,
          "SECONDARY_THRESHOLD": 0.68, "TERTIARY_THRESHOLD": 0.66, "EDGE_DIM": 3}
    exec(compile(source, "<original make_graph>", "exec"), ns)
    return ns["make_graph"], ns


def _toy_input(n_cpg=700, n_samples=60, seed=0):
    """Annotation and methylation where every clause of the edge rule fires."""
    rng = np.random.default_rng(seed)
    chrom = rng.choice(["1", "2", "3", "X"], size=n_cpg)
    genes = rng.choice(np.array(["A", "B", "C", "D", "E", np.nan], dtype=object), size=n_cpg)
    pos = rng.integers(1, 3_000_000, size=n_cpg)
    info = pd.DataFrame({"Chr": chrom, "Symbol": genes, "MapInfo": pos.astype(int)})
    # Correlated blocks: shared factors plus noise give |r| spread over 0.5-0.9.
    factors = rng.normal(size=(n_samples, 12))
    load = rng.normal(size=(12, n_cpg)) * (rng.random((12, n_cpg)) < 0.15)
    x = factors @ load + rng.normal(scale=0.8, size=(n_samples, n_cpg))
    x[:, 5] = 0.3  # a constant column gives NaN correlations, as real data can
    meth = pd.DataFrame(x, columns=[f"cg{i:08d}" for i in range(n_cpg)])
    return info, meth


def _assert_same(a, b):
    assert torch.equal(a[0], b[0]), "edge_index differs"
    assert torch.equal(a[1], b[1]), "edge_attr differs"


@pytest.mark.parametrize("source_kind", ["notebook", "script"])
def test_blocked_graph_matches_original(source_kind):
    path = GRAPHAGE_NB if source_kind == "notebook" else SEQ_SCRIPT
    if not path.exists():
        pytest.skip(f"original code not found: {path}")
    source = _original_from_notebook() if source_kind == "notebook" else _original_from_script()
    original, ns = _load_original(source)
    info, meth = _toy_input()
    with np.errstate(invalid="ignore", divide="ignore"):
        want = original(info, 0.70, 1e5, meth, None, None)
        # Small blocks so that block edges fall inside the matrix.
        got = make_graph_blocked(info, 0.70, 1e5, meth, 0.68, 0.66, block_rows=97, verbose=False)
        got_ns = blocked_make_graph_for(ns, block_rows=128)(info, 0.70, 1e5, meth, None, None)
    assert want[0].shape[1] > 1000, "toy graph too small to be a useful test"
    # every clause is exercised: cross-chromosome edges and same-chromosome-only edges
    same_chrom = want[1][:, 1]
    assert (same_chrom == 0).any() and (same_chrom == 1).any()
    _assert_same(want, got)
    _assert_same(want, got_ns)


def test_listdir_order_patches_only_the_target_folder(tmp_path):
    import os
    from local_patches import listdir_order
    target, other = tmp_path / "studies", tmp_path / "other"
    target.mkdir()
    other.mkdir()
    for name in ["b.pkl", "a.pkl", "c.pkl", "desktop.ini"]:
        (target / name).write_bytes(b"")
    (other / "x.txt").write_bytes(b"")
    with listdir_order(target, ["c.pkl", "a.pkl", "b.pkl"]):
        assert os.listdir(target) == ["c.pkl", "a.pkl", "b.pkl", "desktop.ini"]
        assert os.listdir(other) == ["x.txt"]
    assert sorted(os.listdir(target)) == ["a.pkl", "b.pkl", "c.pkl", "desktop.ini"]
    with pytest.raises(ValueError):
        with listdir_order(target, ["a.pkl", "b.pkl"]):
            pass


def test_order_from_test_ids_recovers_and_validates_blocks():
    from recover_file_orders import order_from_test_ids
    splits = {"f1.pkl": ([], ["s1", "s2"]), "f2.pkl": ([], ["s3"]), "f3.pkl": ([], ["s4", "s5"])}
    assert order_from_test_ids(["s3", "s4", "s5", "s1", "s2"], splits) == ["f2.pkl", "f3.pkl", "f1.pkl"]
    with pytest.raises(ValueError):  # rows inside a study block are out of order
        order_from_test_ids(["s3", "s5", "s4", "s1", "s2"], splits)


# ---------------------------------------------------------------- pickle scan

def test_pickle_scan_uses_an_exact_allowlist():
    import pickle
    from scan_graphage_pickles import SAFE_PICKLE, is_safe, scan
    # a plain pandas pickle written by the installed pandas/numpy passes
    df = pd.DataFrame({"cg1": [0.1, 0.2], "age": [30.0, 40.0]}, index=["GSM1", "GSM2"])
    for proto in (2, 4, 5):
        found = scan(pickle.dumps(df, protocol=proto))
        assert all(is_safe(g, torch_ok=False) for g in found), sorted(found - SAFE_PICKLE)
    # nothing below is ever unpickled: the scanner only walks the opcodes
    assert scan(b"cos\nsystem\n(S'echo hi'\ntR.") == {"os.system"}
    assert not is_safe("os.system", torch_ok=False)
    for obj in (eval, getattr, print):   # builtins other than slice/set/frozenset/complex fail
        found = scan(pickle.dumps(obj, protocol=4))
        assert found == {f"builtins.{obj.__name__}"} and not is_safe(found.pop(), torch_ok=False)
    for obj in (slice(1, 2), {1, 2}, frozenset([1]), 1 + 2j):
        assert all(is_safe(g, torch_ok=False) for g in scan(pickle.dumps(obj, protocol=4)))
    # torch helpers are allowed only inside torch .pth zips; prefix tricks fail
    assert is_safe("torch._utils._rebuild_tensor_v2", torch_ok=True)
    assert not is_safe("torch._utils._rebuild_tensor_v2", torch_ok=False)
    assert not is_safe("pandas.io.pickle.read_pickle", torch_ok=False)
    assert not is_safe("numpy.load", torch_ok=False)
    # STACK_GLOBAL whose arguments are not two plain string pushes is flagged
    assert "?STACK_GLOBAL" in scan(b"\x80\x04K\x01K\x02\x93.")
    assert "?EXT1" in scan(b"\x80\x02\x82\x01.")


# ---------------------------------------------------------------- order search

def test_fast_fingerprint_matches_corrcoef():
    from types import SimpleNamespace
    from search_graphage_order import Objective, corr_pairs, fold_val_positions
    rng = np.random.default_rng(1)
    lengths = np.array([7, 30, 12, 25, 9, 41])
    n = int(lengths.sum())
    f = rng.normal(size=(n, 2))
    X = np.column_stack([f[:, 0] + 0.5 * rng.normal(size=n) for _ in range(3)]
                        + [f[:, 1] + 0.5 * rng.normal(size=n) for _ in range(3)]) * 0.1 + 0.5
    blocks = SimpleNamespace(X=X, lengths=lengths, start=np.concatenate([[0], np.cumsum(lengths)[:-1]]),
                             n=n, files=[f"s{i}" for i in range(len(lengths))])
    pairs = [(0, 1), (0, 2), (3, 5), (1, 4)]
    obj = Objective(blocks, pairs, fold=2)
    for _ in range(5):
        perm = rng.permutation(len(lengths))
        rows = np.concatenate([np.arange(blocks.start[s], blocks.start[s] + lengths[s]) for s in perm])
        keep = np.setdiff1d(np.arange(n), fold_val_positions(n, 2))
        want = corr_pairs(X[rows[keep]], pairs)
        got = obj.r_from_offsets(perm[None], obj.offsets(perm[None]))[0]
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


def test_edge_digest_ignores_edge_order():
    from local_patches import edge_digest
    ei = np.array([[0, 0, 3, 7], [4, 9, 1, 2]])
    ea = np.array([[0.8, 0, 0], [0.75, 1, 0], [0.71, 0, 0], [0.9, 0, 1]], dtype=np.float32)
    fp = [(0, 4, None, None), (7, 2, None, None), (5, 5, None, None)]
    a = edge_digest(ei, ea, fp, n_nodes=10)
    perm = np.array([2, 0, 3, 1])
    b = edge_digest(ei[:, perm], ea[perm], fp, n_nodes=10)
    assert a["sha256_sorted_int64_keys"] == b["sha256_sorted_int64_keys"]
    assert a["fingerprint_r"] == b["fingerprint_r"] == [pytest.approx(0.8), pytest.approx(0.9), None]
    c = edge_digest(ei[:, :3], ea[:3], fp, n_nodes=10)
    assert c["sha256_sorted_int64_keys"] != a["sha256_sorted_int64_keys"]


# ---------------------------------------------------------------- training resume

def _fake_authors_loop(ns, run_dir, num_epochs=7):
    """Same structure as the GraphAge notebook's cross_validation_training loop (cell 189)."""
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    sched = ns["ReduceLROnPlateau"](opt, mode="min", factor=0.4, patience=1, min_lr=1e-6)
    crit = torch.nn.MSELoss()
    g = torch.Generator().manual_seed(1)
    xs = torch.randn(40, 3, generator=g)
    ys = xs @ torch.tensor([1.0, -2.0, 0.5]) + 0.1 * torch.randn(40, generator=g)
    train_loader, val_loader, test_loader = (xs[:24], ys[:24]), (xs[24:32], ys[24:32]), (xs[32:], ys[32:])
    best_val, saves = float("inf"), []
    for epoch in range(1, num_epochs + 1):
        ns["train"](train_loader, model, opt, crit, epoch)
        val_loss, val_metric = ns["test"](val_loader, model, crit, None, epoch)
        test_loss, test_metric = ns["test"](test_loader, model, crit, None, epoch)
        sched.step(val_loss)
        if val_loss < best_val and test_loss < 5.5:
            best_val = val_loss
            torch.save(model.state_dict(), run_dir / "best_model_fold_2_thre_0.7.pth")
            val_metric.to_csv(run_dir / "val_metric.csv")
            saves.append(epoch)
        elif epoch % 4 == 0:
            torch.save(model.state_dict(), run_dir / "checkpoint_fold2_thres_0.7.pth")
    return model, saves


def _fake_ns():
    from torch.optim.lr_scheduler import ReduceLROnPlateau

    def train(loader, model, optimizer, criterion, epoch):
        model.train()
        x, y = loader
        total = 0.0
        for i in range(len(x)):
            optimizer.zero_grad()
            out = model(x[i:i + 1]).flatten()
            # dropout draws from the torch RNG, so a resume must restore the RNG state
            loss = criterion(out, y[i:i + 1]) + 0.01 * torch.nn.functional.dropout(out, 0.5).sum()
            loss.backward()
            optimizer.step()
            total += loss.item()
        return total / len(x)

    @torch.no_grad()
    def test(loader, model, criterion, gender=None, epoch=None):
        x, y = loader
        return float((model(x).flatten() - y).abs().mean()), pd.DataFrame({"MAE": [0.0]})
    return {"train": train, "test": test, "ReduceLROnPlateau": ReduceLROnPlateau, "DataLoader": None}


def test_train_hooks_resume_reproduces_an_uninterrupted_run(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import run_graphage as rg
    monkeypatch.setattr(torch, "save", torch.save)   # restored after the test
    real_save = torch.save

    def run(run_dir, max_epochs=None, resume=False):
        run_dir.mkdir(exist_ok=True)
        ns = _fake_ns()
        args = SimpleNamespace(resume=resume, max_epochs=max_epochs, max_steps=None, max_eval=None,
                               keep_periodic=False)
        hooks = rg.TrainHooks(ns, args, run_dir, run_dir / "log.csv")
        hooks.install()
        try:
            model, saves = _fake_authors_loop(ns, run_dir)
        except rg.StopTraining:
            model, saves = None, None
        finally:
            torch.save = real_save
        return hooks, model, saves

    full, model_full, saves_full = run(tmp_path / "full")
    _, model_none, _ = run(tmp_path / "split", max_epochs=3)
    assert model_none is None and (tmp_path / "split" / "ours_last.pth").exists()
    part, model_part, saves_part = run(tmp_path / "split", resume=True)
    assert part.resumed_from == 3
    assert full.hist["val_mae"] == pytest.approx(part.hist["val_mae"], abs=1e-6)
    assert full.hist["their_rule_saved"] == part.hist["their_rule_saved"]
    assert saves_full == saves_part          # the authors' save rule is replayed identically ...
    for f in ("best_model_fold_2_thre_0.7.pth", "ours_best_val.pth"):   # ... and the saved files agree
        a_sd = torch.load(tmp_path / "full" / f, weights_only=True)
        b_sd = torch.load(tmp_path / "split" / f, weights_only=True)
        for k in a_sd:
            torch.testing.assert_close(a_sd[k], b_sd[k], rtol=0, atol=1e-6)
    for a, b in zip(model_full.state_dict().values(), model_part.state_dict().values()):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    assert not (tmp_path / "full" / "checkpoint_fold2_thres_0.7.pth").exists()   # periodic file not kept
    best = torch.load(tmp_path / "full" / "ours_best_val.pth", weights_only=True)
    assert set(best) == set(model_full.state_dict())
    log = pd.read_csv(tmp_path / "split" / "log.csv")
    assert list(log.epoch) == list(range(1, 8))


# ---------------------------------------------------------------- hook assumptions on the real code

def test_training_code_matches_the_runner_hooks():
    """The train-mode hooks assume the authors' loop calls things in a fixed order; check it."""
    import re
    copy = CODE_DIR / "GraphAge_local" / "graphage_local.py"
    seq = CODE_DIR / "graphage-seq_local" / "graphagewithseq_no_cnn_local.py"
    if not copy.exists() or not seq.exists():
        pytest.skip("local working copies not found")
    import run_graphage as rg
    cells = dict(rg.read_cells(copy))
    cell = cells[f"cell {rg.TRAIN_DEF_CELL}"]
    assert "I_have_checkpoint_for_train=False" in cells["cell 188"]   # so test() is not called before the loop
    loop = cell[cell.index("ReduceLROnPlateau("):]
    order = [loop.index(s) for s in ("ReduceLROnPlateau(", "for epoch in range(1, num_epochs + 1):", "loss = train(train_loader, model, optimizer, criterion, epoch)",
                                     "test(val_loader, model, criterion", "test(test_loader, model, criterion",
                                     "scheduler.step(val_loss)", "if val_loss < best_val_loss and test_loss < 5.5:",
                                     "elif epoch % 4 == 0:")]
    assert order == sorted(order)
    assert "cross_validation_training(param_grid, train_combined" in cells[f"cell {rg.TRAIN_LAST_CELL}"]
    assert "desired_fold=2" in cell and re.search(r"num_epochs=150", cells[f"cell {rg.TRAIN_LAST_CELL}"])
    assert rg.PERIODIC_CKPT.match("checkpoint_fold2_thres_0.7.pth")
    assert not rg.PERIODIC_CKPT.match("best_model_fold_2_thre_0.7.pth")
    text = seq.read_text(encoding="utf-8")
    body = text[text.index("def cross_validation_training("):]
    loop = body[body.index("for epoch in range(start_epoch"):]
    order = [loop.index(s) for s in ("train_hierarchical(", "val_loader_h, model_h", "test_loader_h, model_h",
                                     "scheduler_h.step(val_mae)", "save_cv_checkpoint(")]
    assert order == sorted(order)
    assert "def save_cv_checkpoint(path, model, optimizer, scheduler, epoch," in text
