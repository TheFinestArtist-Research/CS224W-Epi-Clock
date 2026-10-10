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
sys.path.insert(0, str(AGENT_DIR / "third_party"))
from local_patches import blocked_make_graph_for, make_graph_blocked  # noqa: E402

CODE_DIR = AGENT_DIR.parent / "Data" / "external" / "code"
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
