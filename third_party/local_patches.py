"""Small runtime helpers for running the GraphAge and graphage-seq code locally.

The authors' code (GraphAge notebook, Li et al. ``graphagewithseq_no_cnn.py``)
is run from local working copies outside this repo. These helpers change *how*
that code runs on this machine, never *what* it computes:

* ``make_graph_blocked``: the authors' ``make_graph`` evaluated in row blocks.
  The original builds five dense 20,318 x 20,318 matrices at once (about 17 GB
  peak); this version computes the same correlation matrix with the same
  ``np.corrcoef`` call and then applies the same edge rule to 1,024 rows at a
  time (about 5 GB peak). Edges, their order, and edge attributes are identical
  (checked in ``tests/test_third_party_graph.py``).
* ``listdir_order``: makes ``os.listdir`` return a chosen file order while the
  data-loading cell runs. The authors' split depends on the order in which
  ``os.listdir`` lists the study files, and that order differs between Kaggle,
  the Spartan cluster used by Li et al., and Windows.
* ``inline_show``: stands in for the Jupyter inline backend. ``plt.show()``
  saves the figure to disk and closes it, so figures do not pile up in memory.
* ``free_ram_gb`` and ``wait_for_ram``: check free RAM before the large steps;
  ``peak_rss_gb``: the process's peak working set (recorded in every run JSON).
* ``with_gc``: runs ``gc.collect()`` after each graph build.
* ``force_weights_only``: every ``torch.load`` in the process uses
  ``weights_only=True`` (the authors' resume code calls ``torch.load`` without it).
* ``atomic_save``: write a checkpoint to a temp file, then rename (no half-written
  file if a run is stopped).

``make_graph_blocked`` is a short adaptation of the authors' ``make_graph`` edge
rule (GraphAge notebook cell 55 / graphage-seq ``make_graph``), used with the
authors' permission (email to Leonardo, 2026-10-10).
"""

from __future__ import annotations

import contextlib
import functools
import gc
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist


def make_graph_blocked(information, threshold_corr, threshold_dist, meth,
                       secondary_threshold, tertiary_threshold, edge_dim=3,
                       block_rows=1024, verbose=True):
    """Row-blocked version of the authors' ``make_graph`` (same edges and attributes).

    Edge rule (from the original): keep i -> j (i != j) if |r_ij| > threshold_corr,
    or i and j are on the same chromosome and (|r_ij| > secondary_threshold, or
    |pos_i - pos_j| < threshold_dist and |r_ij| > tertiary_threshold).
    Edge attributes: [r_ij, same chromosome, same gene].

    Args:
        information: CpG annotation rows in the node order (columns Chr, Symbol, MapInfo).
        threshold_corr, threshold_dist: as in the original call.
        meth: samples x CpGs DataFrame used for the correlations (training rows).
        secondary_threshold, tertiary_threshold: the original reads these as
            globals (SECONDARY_THRESHOLD, TERTIARY_THRESHOLD); here they are passed in.
        edge_dim: number of edge attributes (3 in the original).
        block_rows: rows of the dense matrices evaluated at once.

    Returns:
        (edge_index [2, E] int64, edge_attr [E, edge_dim] float32), as in the original.
    """
    chromosomes = np.array(information.Chr.values)
    genes = np.array(information.Symbol.values)
    base_pair = information.MapInfo.values.reshape(-1, 1)
    n = len(chromosomes)

    if verbose:
        print("makeing comethylation adjacency... (blocked make_graph)")
    # Same call as the original, so the correlation values are bit-identical.
    adj = np.corrcoef(meth.to_numpy(), rowvar=False)

    src_parts, dst_parts, w_parts = [], [], []
    cols = np.arange(n)
    for r0 in range(0, n, block_rows):
        r1 = min(r0 + block_rows, n)
        a = adj[r0:r1]
        chromosome_adj = (chromosomes[r0:r1, None] == chromosomes).astype(np.float32)
        # pdist/squareform in the original; cdist uses the same Euclidean kernel.
        distance_matrix = cdist(base_pair[r0:r1], base_pair)
        genes_adj = (genes[r0:r1, None] == genes).astype(np.float32)
        mask = ((
            ((chromosome_adj == 1) &
             ((np.abs(a) > secondary_threshold) |
              ((abs(distance_matrix) < threshold_dist) & (np.abs(a) > tertiary_threshold))))
            | (np.abs(a) > threshold_corr))
            & (np.arange(r0, r1)[:, None] != cols))
        src_b, dst_b = np.where(mask)
        src_parts.append(src_b + r0)
        dst_parts.append(dst_b)
        w_parts.append(np.column_stack([a[src_b, dst_b], chromosome_adj[src_b, dst_b],
                                        genes_adj[src_b, dst_b]]))
    del adj
    src = np.concatenate(src_parts)
    dst = np.concatenate(dst_parts)
    weights = np.concatenate(w_parts)

    edge_index = torch.stack([torch.tensor(src, dtype=torch.int64),
                              torch.tensor(dst, dtype=torch.int64)], dim=0)
    edge_attr = torch.tensor(weights, dtype=torch.float32).reshape(-1, edge_dim)
    if verbose:
        print("shape of edge:", edge_index.shape)
    return edge_index, edge_attr


def blocked_make_graph_for(namespace: dict, block_rows: int = 1024):
    """Drop-in replacement for the original ``make_graph`` inside a script namespace.

    Keeps the original signature ``make_graph(information, threshold_corr,
    threshold_dist, meth, cpg2node, chromosomes)`` and reads the secondary and
    tertiary thresholds and EDGE_DIM from the namespace at call time, as the
    original does with its module globals.
    """
    def make_graph(information, threshold_corr, threshold_dist, meth, cpg2node, chromosomes):
        return make_graph_blocked(
            information, threshold_corr, threshold_dist, meth,
            secondary_threshold=namespace["SECONDARY_THRESHOLD"],
            tertiary_threshold=namespace["TERTIARY_THRESHOLD"],
            edge_dim=namespace["EDGE_DIM"], block_rows=block_rows)
    return with_gc(make_graph)


def with_gc(fn):
    """Wrap a function so that ``gc.collect()`` runs after it returns (frees the dense temporaries)."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        out = fn(*args, **kwargs)
        gc.collect()
        return out
    return wrapped


@contextlib.contextmanager
def listdir_order(folder, order: list[str] | None):
    """While active, ``os.listdir(folder)`` returns ``order`` (other folders unchanged).

    ``order`` must be a permutation of the ``.pkl`` files in ``folder``; other
    files (for example Google Drive's ``desktop.ini``) are appended at the end,
    where the authors' ``.endswith('.pkl')`` filter drops them.
    """
    if order is None:
        yield
        return
    real_listdir = os.listdir
    folder = os.path.normcase(os.path.abspath(folder))
    present = real_listdir(folder)
    pkls = sorted(f for f in present if f.endswith(".pkl"))
    if sorted(order) != pkls:
        missing = set(pkls) ^ set(order)
        raise ValueError(f"file order is not a permutation of the .pkl files: {sorted(missing)[:5]}")
    others = [f for f in present if not f.endswith(".pkl")]

    def patched(path="."):
        if os.path.normcase(os.path.abspath(path)) == folder:
            return list(order) + others
        return real_listdir(path)

    os.listdir = patched
    try:
        yield
    finally:
        os.listdir = real_listdir


def inline_show(fig_dir: Path, prefix: str = "fig"):
    """Return a ``plt.show`` stand-in that saves and closes all open figures."""
    import matplotlib.pyplot as plt
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    counter = {"n": 0}

    def show(*args, **kwargs):
        for num in plt.get_fignums():
            counter["n"] += 1
            plt.figure(num).savefig(fig_dir / f"{prefix}_{counter['n']:03d}.png", dpi=80)
        plt.close("all")
    return show


def edge_digest(edge_index: np.ndarray, edge_attr: np.ndarray, fingerprint, n_nodes: int = 20318) -> dict:
    """Compact, comparable summary of a GraphAge-style graph.

    ``sha256`` is the hash of the sorted int64 keys ``src * n_nodes + dst``
    (little-endian bytes), so two graphs with the same directed edge set have the
    same digest whatever their edge order. ``fingerprint_r`` is ``edge_attr[:, 0]``
    (the co-methylation r) of the fingerprint edges, or None if an edge is absent.
    """
    import hashlib
    ei = np.asarray(edge_index)
    raw = ei[0].astype(np.int64) * n_nodes + ei[1].astype(np.int64)
    order = np.argsort(raw, kind="stable")
    keys = raw[order]
    del raw
    sha = hashlib.sha256(keys.astype("<i8").tobytes()).hexdigest()
    pos = np.searchsorted(keys, [i * n_nodes + j for i, j, *_ in fingerprint])
    r = []
    for (i, j, *_), p in zip(fingerprint, pos):
        hit = p < len(keys) and keys[p] == i * n_nodes + j
        r.append(float(np.asarray(edge_attr)[order[p], 0]) if hit else None)
    return {"n_edges": int(ei.shape[1]), "sha256_sorted_int64_keys": sha,
            "fingerprint_edges": [[int(i), int(j)] for i, j, *_ in fingerprint], "fingerprint_r": r,
            "first5": ei[:, :5].T.tolist(), "last5": ei[:, -5:].T.tolist()}


def free_ram_gb() -> float:
    """Free physical RAM in GB (Windows via ctypes; elsewhere via os.sysconf)."""
    if os.name == "nt":
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return stat.ullAvailPhys / 1e9
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9


def wait_for_ram(need_gb: float, max_wait_s: int = 900, poll_s: int = 60) -> float:
    """Wait until at least ``need_gb`` GB of RAM is free; raise if it never is."""
    t0 = time.time()
    while True:
        free = free_ram_gb()
        if free >= need_gb:
            print(f"[local] free RAM {free:.1f} GB >= {need_gb} GB, continuing")
            return free
        if time.time() - t0 > max_wait_s:
            raise MemoryError(f"only {free:.1f} GB free after {max_wait_s} s (need {need_gb} GB)")
        print(f"[local] free RAM {free:.1f} GB < {need_gb} GB, waiting {poll_s} s ...")
        time.sleep(poll_s)


def peak_rss_gb() -> float:
    """Peak resident memory of this process in GB (Windows: peak working set)."""
    try:
        import psutil
        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None)  # Windows only
        if peak is None:
            import resource  # Linux: ru_maxrss in kB
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        return peak / 1e9
    except ImportError:
        return float("nan")


def force_weights_only() -> None:
    """Make every later ``torch.load`` call use ``weights_only=True`` (safe loading)."""
    if getattr(torch.load, "_weights_only_forced", False):
        return
    real_load = torch.load

    @functools.wraps(real_load)
    def load(*args, **kwargs):
        kwargs["weights_only"] = True
        return real_load(*args, **kwargs)
    load._weights_only_forced = True
    torch.load = load


def atomic_save(obj, path: Path, save=None) -> None:
    """``torch.save`` to a temp file in the same folder, then rename over ``path``."""
    path = Path(path)
    save = save or torch.save
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# Run folders with checkpoints live outside the synced Drive folder. Default: the
# session scratchpad named in the project brief; override with CS224W_THIRD_PARTY_RUNS.
DEFAULT_RUNS_ROOT = Path(os.environ.get("CS224W_THIRD_PARTY_RUNS") or (
    Path(tempfile.gettempdir()) / "claude"
    / "G--My-Drive-Education-Stanford-CS224W---Machine-Learning-with-Graphs-Projects-Agent"
    / "69d62b77-5614-4c4b-999e-1350c3f6b80d" / "scratchpad" / "third_party_runs"))


def process_rss_gb() -> float:
    """Resident memory of this process in GB (Windows: working set)."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e9
    except ImportError:
        return float("nan")
