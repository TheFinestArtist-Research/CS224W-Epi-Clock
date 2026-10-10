"""Try to recover the Kaggle study-file order of the GraphAge run from its graph fingerprint.

Background (see README.md, "File order"). The GraphAge notebook reads the 94
study files with ``os.listdir``, keeps the blood rows of each file, splits each
file 80/20 (``train_test_split(test_size=0.2, random_state=42)``), and
concatenates the training parts into ``train_combined`` (2,951 rows). The graph
of the released checkpoint is built by ``np.corrcoef`` over the training rows of
``KFold(5, shuffle=True, random_state=42)`` fold 2 of ``train_combined``. Which
rows are in that fold depends on the order of the 37 used study files. We know
the first (E-GEOD-53740) and the last (E-GEOD-56553) study from printed test IDs.

The authors' explanation notebook (``graph-age-exaplanation-analysis.ipynb``,
cells 28 and 30) loads the exact training graph and prints 10 of its edges with
their correlation (``edge_attr[:, 0]``, float32, shown with 6 decimals). For a
candidate order these 10 values only need sums over the fold-2 training rows of
12 CpG columns, so one candidate costs a few hundred additions.

Sub-commands:
  extract    Read the study files once (same ``select`` and per-file split as the
             notebook) and cache the training rows (float64) outside Drive.
  validate   For each GraphAge inference run we already have (one per order),
             recompute the fingerprint and node 0's full neighbour list with the
             fast code and check them against the run's saved ``edge_attr.npy`` /
             ``edge_index.npy``. Also tests simple order hypotheses (ext4 htree
             hash order with the default seed, sizes, names).
  search     Simulated annealing over orders of the 35 middle studies (many
             vectorised chains, swap / insertion / block moves). ``--synthetic``
             first draws a random "true" order, uses its fingerprint as the target
             and checks whether the search finds that order again.

Outputs: results/third_party/file_orders/order_search*.json (and recovered.txt
only if an exact match is found).

Run from the repo root:
    C:/venvs/cs224w/Scripts/python.exe -I third_party/search_graphage_order.py extract
    C:/venvs/cs224w/Scripts/python.exe -I third_party/search_graphage_order.py validate
    C:/venvs/cs224w/Scripts/python.exe -I third_party/search_graphage_order.py search --minutes 40
    C:/venvs/cs224w/Scripts/python.exe -I third_party/search_graphage_order.py search --synthetic --minutes 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
from config import EXTERNAL_DIR, RESULTS_DIR  # noqa: E402

ALL_ORGANS = EXTERNAL_DIR / "kaggle_all_organs4" / "all_organs"
CPG_LIST = EXTERNAL_DIR / "graphage_kaggle" / "graph-age" / "example_dependencies" / "multi_platform_cpgs.pkl"
ORDER_DIR = RESULTS_DIR / "third_party" / "file_orders"
META = ["age", "gender", "dataset", "tissue_type"]
FIRST, LAST = "E-GEOD-53740.pkl", "E-GEOD-56553.pkl"
FOLD = 2

# graph-age-exaplanation-analysis.ipynb, cell 30 output: (src, dst, comethylation r, sameChr).
# Cell 28: edge_attr.shape == (4558878, 3). The rows shown are the first 5 and last 5 edges.
FINGERPRINT = [
    (0, 4, 0.781274, 0.0), (0, 28, 0.709163, 0.0), (0, 46, 0.799524, 0.0),
    (0, 112, 0.702216, 0.0), (0, 125, 0.757843, 0.0),
    (20317, 16199, 0.699960, 1.0), (20317, 18213, 0.711353, 0.0), (20317, 19288, 0.744301, 0.0),
    (20317, 19507, 0.715972, 0.0), (20317, 19711, 0.706599, 0.0),
]
N_EDGES_REPORTED = 4558878


def default_cache() -> Path:
    """Cache folder outside the synced Drive folder."""
    base = os.environ.get("CS224W_SCRATCH") or tempfile.gettempdir()
    return Path(base) / "cs224w_third_party" / "order_search"


# ----------------------------------------------------------------------------- data

def extract(cache: Path) -> None:
    """Cache each used study's training rows (notebook ``select`` + per-file split), float64.

    The pickles were scanned with ``scan_graphage_pickles.py`` (pandas/numpy data
    classes only) before this loads them.
    """
    import pandas as pd
    from sklearn.model_selection import train_test_split

    cache.mkdir(parents=True, exist_ok=True)
    cpgs = np.array(pd.read_pickle(CPG_LIST)).tolist()
    cpg_set = set(cpgs)
    files = sorted(f for f in os.listdir(ALL_ORGANS) if f.endswith(".pkl"))
    blocks, names, ids, ages, columns = [], [], [], [], None
    sizes = {}
    for f in files:
        sizes[f] = (ALL_ORGANS / f).stat().st_size
        d = pd.read_pickle(ALL_ORGANS / f)
        # Same as the notebook's select(d)
        a = d[d.columns[d.columns.isin(cpgs)].tolist() + META]
        b = a[a["tissue_type"].str.lower().str.contains("blood")].dropna()
        del d, a
        if len(b) <= 0:
            continue
        tr, _ = train_test_split(b, test_size=0.2, random_state=42)
        cols = [c for c in tr.columns if c not in META]
        if columns is None:
            columns = cols
        elif cols != columns:
            raise ValueError(f"{f}: CpG column order differs from the first file; pd.concat would reorder")
        X = tr.drop(columns=META).astype("float").to_numpy()   # notebook cell 165: .astype('float')
        blocks.append(X)
        names.append(f)
        ids.append(list(map(str, tr.index)))
        ages.append(tr.age.to_numpy(dtype=float))
        print(f"{f}: {len(tr)} train rows")
    assert set(columns) <= cpg_set and len(columns) == 20318, len(columns)
    np.save(cache / "train_rows.npy", np.concatenate(blocks))
    meta = {"files": names, "lengths": [len(b) for b in blocks], "sample_ids": ids,
            "ages": [a.tolist() for a in ages], "columns": columns, "file_sizes": sizes}
    (cache / "train_rows_meta.json").write_text(json.dumps(meta))
    print(f"cached {sum(meta['lengths'])} rows x {len(columns)} CpGs from {len(names)} studies -> {cache}")


class Blocks:
    """Training rows of each used study, in the notebook's per-file order."""

    def __init__(self, cache: Path):
        meta = json.loads((cache / "train_rows_meta.json").read_text())
        self.files = meta["files"]
        self.lengths = np.array(meta["lengths"])
        self.columns = meta["columns"]
        self.sample_ids = meta["sample_ids"]
        self.file_sizes = meta["file_sizes"]
        self.X = np.load(cache / "train_rows.npy", mmap_mode="r")
        self.start = np.concatenate([[0], np.cumsum(self.lengths)[:-1]])
        self.n = int(self.lengths.sum())

    def rows_for_order(self, order: list[str]) -> np.ndarray:
        """Row indices into the cache in ``train_combined`` order for a file order."""
        idx = {f: i for i, f in enumerate(self.files)}
        used = [idx[f] for f in order if f in idx]
        assert len(used) == len(self.files), "order must contain every used study"
        return np.concatenate([np.arange(self.start[i], self.start[i] + self.lengths[i]) for i in used])


def fold_val_positions(n: int, fold: int = FOLD) -> np.ndarray:
    """Positions of the KFold(5, shuffle=True, random_state=42) validation fold.

    ``fold=-1`` instead gives the held-out positions of the notebook's cell-73 split
    ``train_test_split(train_combined, test_size=0.2, random_state=42)`` (an
    alternative hypothesis for which rows built the graph).
    """
    from sklearn.model_selection import KFold, train_test_split
    if fold == -1:
        return np.sort(train_test_split(np.arange(n), test_size=0.2, random_state=42)[1])
    for k, (_, val) in enumerate(KFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(n))):
        if k == fold:
            return val
    raise ValueError(fold)


def corr_pairs(X: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    """Pearson r of column pairs, computed like np.corrcoef (float64)."""
    out = []
    for i, j in pairs:
        out.append(np.corrcoef(X[:, i], X[:, j])[0, 1])
    return np.array(out)


def shown(r: np.ndarray) -> np.ndarray:
    """What pandas prints for a float32 edge_attr value (6 decimals)."""
    return np.round(np.asarray(r, dtype=np.float32).astype(np.float64), 6)


def load_annotation(columns: list[str]) -> dict:
    """Chr and MapInfo per node, in the authors' node order (notebook cells 25 and 91)."""
    import pandas as pd
    man = EXTERNAL_DIR / "graphage_kaggle" / "cpgsite-info" / "GPL8490_HumanMethylation27_270596_v.1.2.csv"
    ann = pd.read_csv(man, skiprows=7, low_memory=False, usecols=["IlmnID", "Chr", "MapInfo"])
    ann = ann.dropna(subset=["Chr"])
    ann = ann[ann.IlmnID.isin(columns)]
    assert len(ann) == len(columns), len(ann)
    return {"chr": ann.Chr.astype(str).to_numpy(), "pos": ann.MapInfo.to_numpy(dtype=float),
            "same_order_as_columns": ann.IlmnID.tolist() == list(columns)}


def graph_stats(Xtr: np.ndarray, info: dict, block: int = 512) -> dict:
    """Edge count and the two PNA buffers of the authors' graph, in about 1 GB of RAM.

    Same edge rule as ``make_graph`` (|r| > 0.70; same chromosome and |r| > 0.68;
    same chromosome, < 1e5 bp apart and |r| > 0.66; no self loops). The
    correlations come from standardised columns in row blocks instead of one
    ``np.corrcoef`` call; they differ by ~1e-15, which only matters for values
    that close to a threshold. ``avg_deg_lin`` / ``avg_deg_log`` are what PNA
    stores when it gets the notebook's ``deg`` (per-node in-degree counts, cell
    111): sum(d * deg[d]) / sum(deg[d]) with d = node index, i.e. the mean
    destination index over edges and the mean log(index + 1).
    """
    Z = Xtr - Xtr.mean(0)
    Z /= np.sqrt((Z * Z).sum(0))
    chrom, pos = info["chr"], info["pos"]
    n = Z.shape[1]
    n_edges, s_lin, s_log = 0, 0.0, 0.0
    indeg = np.zeros(n, dtype=np.int64)
    logs = np.log(np.arange(n) + 1.0)
    for r0 in range(0, n, block):
        r1 = min(r0 + block, n)
        a = np.abs(Z[:, r0:r1].T @ Z)
        same = chrom[r0:r1, None] == chrom[None, :]
        near = np.abs(pos[r0:r1, None] - pos[None, :]) < 1e5
        keep = (same & ((a > 0.70 - 0.02) | (near & (a > 0.70 - 0.04)))) | (a > 0.70)
        keep[np.arange(r1 - r0), np.arange(r0, r1)] = False
        cnt = keep.sum(0)
        indeg += cnt
    n_edges = int(indeg.sum())
    s_lin = float((indeg * np.arange(n)).sum())
    s_log = float((indeg * logs).sum())
    return {"n_edges": n_edges, "avg_deg_lin": s_lin / n_edges, "avg_deg_log": s_log / n_edges,
            "mean_degree": n_edges / n, "log_mean_degree_plus1": float(np.log(n_edges / n + 1))}


def node_neighbours(Xtr: np.ndarray, node: int, info) -> np.ndarray:
    """Destinations of ``node`` under the authors' edge rule (thresholds 0.70/0.68/0.66, 1e5 bp)."""
    x = Xtr[:, node] - Xtr[:, node].mean()
    Y = Xtr - Xtr.mean(0)
    r = (Y.T @ x) / np.sqrt((Y * Y).sum(0) * (x @ x))
    same = info["chr"] == info["chr"][node]
    near = np.abs(info["pos"] - info["pos"][node]) < 1e5
    a = np.abs(r)
    keep = ((same & ((a > 0.70 - 0.02) | (near & (a > 0.70 - 0.04)))) | (a > 0.70))
    keep[node] = False
    return np.flatnonzero(keep)


# ----------------------------------------------------------------------------- hypotheses

def _rol(x, s):
    x &= 0xFFFFFFFF
    return ((x << s) | (x >> (32 - s))) & 0xFFFFFFFF


def _half_md4(buf, inp):
    a, b, c, d = buf
    F = lambda x, y, z: (z ^ (x & (y ^ z)))  # noqa: E731
    G = lambda x, y, z: ((x & y) + ((x ^ y) & z))  # noqa: E731
    H = lambda x, y, z: (x ^ y ^ z)  # noqa: E731
    K2, K3 = 0o13240474631, 0o15666365641

    def R(f, a, b, c, d, x, s):
        return _rol((a + f(b, c, d) + x) & 0xFFFFFFFF, s)
    a = R(F, a, b, c, d, inp[0], 3); d = R(F, d, a, b, c, inp[1], 7)
    c = R(F, c, d, a, b, inp[2], 11); b = R(F, b, c, d, a, inp[3], 19)
    a = R(F, a, b, c, d, inp[4], 3); d = R(F, d, a, b, c, inp[5], 7)
    c = R(F, c, d, a, b, inp[6], 11); b = R(F, b, c, d, a, inp[7], 19)
    a = R(G, a, b, c, d, inp[1] + K2, 3); d = R(G, d, a, b, c, inp[3] + K2, 5)
    c = R(G, c, d, a, b, inp[5] + K2, 9); b = R(G, b, c, d, a, inp[7] + K2, 13)
    a = R(G, a, b, c, d, inp[0] + K2, 3); d = R(G, d, a, b, c, inp[2] + K2, 5)
    c = R(G, c, d, a, b, inp[4] + K2, 9); b = R(G, b, c, d, a, inp[6] + K2, 13)
    a = R(H, a, b, c, d, inp[3] + K3, 3); d = R(H, d, a, b, c, inp[7] + K3, 9)
    c = R(H, c, d, a, b, inp[2] + K3, 11); b = R(H, b, c, d, a, inp[6] + K3, 15)
    a = R(H, a, b, c, d, inp[1] + K3, 3); d = R(H, d, a, b, c, inp[5] + K3, 9)
    c = R(H, c, d, a, b, inp[0] + K3, 11); b = R(H, b, c, d, a, inp[4] + K3, 15)
    return [(buf[0] + a) & 0xFFFFFFFF, (buf[1] + b) & 0xFFFFFFFF,
            (buf[2] + c) & 0xFFFFFFFF, (buf[3] + d) & 0xFFFFFFFF]


def _str2hashbuf(msg: bytes, num: int):
    n = len(msg)
    pad = (n | (n << 8)) & 0xFFFFFFFF
    pad = (pad | (pad << 16)) & 0xFFFFFFFF
    val, out = pad, []
    for i, ch in enumerate(msg[:num * 4]):
        val = (ch + (val << 8)) & 0xFFFFFFFF  # ASCII names: signed == unsigned
        if i % 4 == 3:
            out.append(val)
            val = pad
    if len(out) < num:
        out.append(val)
    while len(out) < num:
        out.append(pad)
    return out


def ext4_half_md4(name: str) -> tuple[int, int]:
    """ext4 htree half-MD4 hash (major, minor) with the default (all-zero) seed."""
    buf = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476]
    msg = name.encode()
    p = 0
    while p < len(msg) or p == 0:
        buf = _half_md4(buf, _str2hashbuf(msg[p:], 8))
        p += 32
        if p >= len(msg):
            break
    return buf[1] & ~1 & 0xFFFFFFFF, buf[2]


def hypothesis_orders(blocks: Blocks) -> dict[str, list[str]]:
    """Simple deterministic orders to test against the known first/last study."""
    files = sorted(blocks.file_sizes)
    return {
        "alphabetical": files,
        "reverse_alphabetical": files[::-1],
        "ext4_half_md4_default_seed": sorted(files, key=ext4_half_md4),
        "file_size_ascending": sorted(files, key=blocks.file_sizes.get),
        "file_size_descending": sorted(files, key=blocks.file_sizes.get, reverse=True),
    }


# ----------------------------------------------------------------------------- fast objective

class Objective:
    """Fingerprint r values for many candidate orders at once.

    For study s placed at offset o in ``train_combined``, its rows at local index
    k fall in the validation fold if o + k is a fold-2 position. We precompute
    G[s, o] = sum of the per-row features over those rows, for every o. Then
    the training sums for an order are total - sum_s G[s, offset_s], and the 10
    correlations follow from 5 sums each.
    """

    def __init__(self, blocks: Blocks, pairs: list[tuple[int, int]], fold: int = FOLD):
        self.pairs = pairs
        nodes = sorted({i for p in pairs for i in p})
        col = {v: k for k, v in enumerate(nodes)}
        X = np.asarray(blocks.X[:, nodes], dtype=np.float64)
        X = X - X.mean(0)                     # shift: same r, less cancellation
        pi = np.array([col[i] for i, _ in pairs])
        pj = np.array([col[j] for _, j in pairs])
        feats = np.column_stack([X, X * X, X[:, pi] * X[:, pj]])  # [x, x^2, x_i x_j]
        self.m = len(nodes)
        self.pi, self.pj = pi, pj
        n = blocks.n
        self.n = n
        self.val = fold_val_positions(n, fold)
        inval = np.zeros(n + 1)
        inval[self.val] = 1.0
        self.total = feats.sum(0)
        self.n_train = n - len(self.val)
        S = len(blocks.files)
        Fd = feats.shape[1]
        G = np.zeros((S, n + 1, Fd))
        for s in range(S):
            L, st = blocks.lengths[s], blocks.start[s]
            for k in range(L):
                # offsets o = 0 .. n-L: row k sits at position o + k
                G[s, : n - L + 1] += inval[k: k + n - L + 1, None] * feats[st + k]
        self.G = G
        self.lengths = blocks.lengths

    def r_from_offsets(self, studies: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        """studies, offsets: (K, S) int arrays -> (K, n_pairs) correlations."""
        V = self.G[studies, offsets].sum(1)                    # (K, F)
        T = self.total - V
        m, n = self.m, self.n_train
        sx = T[:, :m]
        sxx = T[:, m:2 * m]
        sxy = T[:, 2 * m:]
        a, b = self.pi, self.pj
        cov = n * sxy - sx[:, a] * sx[:, b]
        var_i = n * sxx[:, a] - sx[:, a] ** 2
        var_j = n * sxx[:, b] - sx[:, b] ** 2
        return cov / np.sqrt(var_i * var_j)

    def offsets(self, perm: np.ndarray) -> np.ndarray:
        """perm: (K, S) study indices in order -> (K, S) offsets."""
        L = self.lengths[perm]
        return np.cumsum(L, axis=1) - L


# ----------------------------------------------------------------------------- commands

def cmd_validate(cache: Path) -> dict:
    """Check the fast fingerprint against the graphs our inference runs saved."""
    blocks = Blocks(cache)
    pairs = [(i, j) for i, j, _, _ in FINGERPRINT]
    val = fold_val_positions(blocks.n)
    target = np.array([r for _, _, r, _ in FINGERPRINT])
    obj = Objective(blocks, pairs)
    idx = {f: i for i, f in enumerate(blocks.files)}
    report = {"n_train_combined": blocks.n, "n_fold2_val": int(len(val)),
              "fold2_val_contains_pos_2_and_2948": bool(2 in val and 2948 in val), "runs": {}}
    # Node annotations for the edge rule, in the authors' order: notebook cells 25 and 91
    # (filtered_information = information[information.IlmnID.isin(selected_columns)]).
    info = load_annotation(blocks.columns)
    report["annotation_order_equals_column_order"] = bool(info["same_order_as_columns"])
    runs_root = Path(json.loads((RESULTS_DIR / "third_party" / "graphage" / "inference_spartan_blocked.json")
                                .read_text())["run_dir"]).parent
    for tag in ["windows", "spartan", "kaggle_like_0", "kaggle_like_1", "kaggle_like_2"]:
        order_file = ORDER_DIR / ("windows_listdir.txt" if tag == "windows" else
                                  "spartan_graphage_seq.txt" if tag == "spartan" else f"{tag}.txt")
        order = [x.strip() for x in order_file.read_text().splitlines() if x.strip()]
        rows = blocks.rows_for_order(order)
        train_pos = np.setdiff1d(np.arange(blocks.n), val)
        Xtr = np.asarray(blocks.X[rows[train_pos]])
        r_slow = corr_pairs(Xtr, pairs)
        perm = np.array([[idx[f] for f in order if f in idx]])
        r_fast = obj.r_from_offsets(perm, obj.offsets(perm))[0]
        rec = {"r_fast_minus_corrcoef_max": float(np.abs(r_fast - r_slow).max()),
               "fingerprint_r": r_slow.round(6).tolist(),
               "abs_diff_to_target": np.abs(shown(r_slow) - target).round(6).tolist()}
        run_dir = runs_root / f"graphage_infer_{tag}"
        if (run_dir / "edge_index.npy").exists():
            ei = np.load(run_dir / "edge_index.npy", allow_pickle=False)
            ea = np.load(run_dir / "edge_attr.npy", allow_pickle=False)
            sel = np.flatnonzero((ei[0] == 0) | (ei[0] == 20317))
            pos = {int(ei[0, p]) * 20318 + int(ei[1, p]): int(p) for p in sel}
            got = [float(ea[pos[i * 20318 + j], 0]) if (i * 20318 + j) in pos else None for i, j in pairs]
            rec["run_edge_attr_r"] = got
            rec["fast_vs_run_edge_attr_max"] = max((abs(g - f) for g, f in zip(got, r_fast) if g is not None),
                                                   default=None)
            rec["run_first5_edges"] = ei[:, :5].T.tolist()
            rec["run_last5_edges"] = ei[:, -5:].T.tolist()
            if info is not None:
                nb0 = node_neighbours(Xtr, 0, info)
                rec["node0_neighbours_match_run"] = bool(np.array_equal(nb0, ei[1, ei[0] == 0]))
                rec["node0_first5_ours"] = nb0[:5].tolist()
        report["runs"][tag] = rec
        print(tag, json.dumps(rec)[:600])
    # deterministic order hypotheses vs the known first/last Kaggle study
    hyp = {}
    for name, order in hypothesis_orders(blocks).items():
        used = [f for f in order if f in idx]
        hyp[name] = {"first_used": used[0], "last_used": used[-1],
                     "fits_kaggle_first_last": used[0] == FIRST and used[-1] == LAST}
        spartan = [x.strip() for x in (ORDER_DIR / "spartan_graphage_seq.txt").read_text().splitlines()]
        hyp[name]["equals_spartan_used_order"] = used == [f for f in spartan if f in idx]
    report["order_hypotheses"] = hyp
    print(json.dumps(hyp, indent=1))
    out = ORDER_DIR / "order_search_validation.json"
    out.write_text(json.dumps(report, indent=2))
    return report


def anneal(obj: Objective, middle: np.ndarray, first: int, last: int, target: np.ndarray,
           minutes: float, chains: int, seed: int, log_every: float = 60.0,
           truth: np.ndarray | None = None) -> dict:
    """Vectorised simulated annealing (with periodic restarts of the worst chains).

    State: a permutation of the middle studies per chain. Energy: log10 of the sum
    of squared differences between the 10 correlations and the target. Moves:
    swap two studies, move one study to another place, or move a block.
    """
    rng = np.random.default_rng(seed)
    S = len(middle)
    K = chains

    def full(p):
        return with_ends(p, first, last)

    def energy(p):
        P = full(p)
        r = obj.r_from_offsets(P, obj.offsets(P))
        return np.log10(((r - target) ** 2).sum(1) + 1e-16), r

    state = np.array([rng.permutation(middle) for _ in range(K)])
    E, _ = energy(state)
    best_E = E.min()
    best = state[E.argmin()].copy()
    t0 = time.time()
    t_end = t0 + 60 * minutes
    hist = []
    n_eval = 0
    T_hi, T_lo = 0.5, 0.005
    sweep_s = 300.0   # one annealing cycle (temperature high -> low), then restart some chains
    last_log = t0
    ar = np.arange(K)
    while time.time() < t_end:
        frac = ((time.time() - t0) % sweep_s) / sweep_s
        T = T_hi * (T_lo / T_hi) ** frac
        prop = state.copy()
        kind = rng.integers(0, 3, K)
        i = rng.integers(0, S, K)
        j = rng.integers(0, S, K)
        # swap
        sw = kind == 0
        a, b = prop[ar[sw], i[sw]].copy(), prop[ar[sw], j[sw]].copy()
        prop[ar[sw], i[sw]], prop[ar[sw], j[sw]] = b, a
        # insertion (one study) and block move (2-6 studies)
        for k in np.flatnonzero(kind > 0):
            row = list(prop[k])
            ln = 1 if kind[k] == 1 else int(rng.integers(2, 7))
            s0 = int(i[k]) % (S - ln + 1)
            blk = row[s0:s0 + ln]
            rest = row[:s0] + row[s0 + ln:]
            pos = int(j[k]) % (len(rest) + 1)
            prop[k] = rest[:pos] + blk + rest[pos:]
        Ep, _ = energy(prop)
        n_eval += K
        acc = (Ep < E) | (rng.random(K) < np.exp(-(Ep - E) / T))
        state[acc] = prop[acc]
        E[acc] = Ep[acc]
        if E.min() < best_E:
            best_E = float(E.min())
            best = state[E.argmin()].copy()
        # at the end of each cycle, restart the worse half of the chains from the best states
        if frac > 0.995:
            order = np.argsort(E)
            half = order[K // 2:]
            state[half] = np.array([rng.permutation(middle) for _ in half])
            E[half], _ = energy(state[half])
        if time.time() - last_log > log_every:
            last_log = time.time()
            rec = {"t_min": round((time.time() - t0) / 60, 1), "evals": n_eval, "T": round(T, 4),
                   "best_log10_sse": round(best_E, 3), "median_log10_sse": round(float(np.median(E)), 3)}
            if truth is not None:
                rec["best_correct_offsets"] = int(correct_offsets(obj, best, truth, first, last))
            hist.append(rec)
            print(json.dumps(rec), flush=True)
    P = full(best[None])
    r_best = obj.r_from_offsets(P, obj.offsets(P))[0]
    return {"best_log10_sse": best_E, "best_order_idx": best.tolist(), "best_r": r_best.tolist(),
            "best_max_abs_diff": float(np.abs(r_best - target).max()), "evals": n_eval,
            "minutes": minutes, "chains": K, "history": hist}


def with_ends(p: np.ndarray, first: int | None, last: int | None) -> np.ndarray:
    """(K, S) middle orders -> (K, S+2) full orders with the fixed first/last study (if any)."""
    p = np.atleast_2d(p)
    parts = ([np.full((p.shape[0], 1), first)] if first is not None else []) + [p] +         ([np.full((p.shape[0], 1), last)] if last is not None else [])
    return np.concatenate(parts, 1)


def correct_offsets(obj: Objective, perm: np.ndarray, truth: np.ndarray, first: int, last: int) -> int:
    """Number of middle studies that sit at the same offset as in the true order."""
    P, Q = with_ends(perm, first, last), with_ends(truth, first, last)
    op, oq = obj.offsets(P)[0], obj.offsets(Q)[0]
    off_p = dict(zip(P[0], op))
    off_q = dict(zip(Q[0], oq))
    off_q = {k: v for k, v in off_q.items() if k in set(np.atleast_1d(truth))}
    return sum(off_p[s] == off_q[s] for s in off_q)


def cmd_search(cache: Path, args) -> dict:
    """Run the annealing on the real target (or on a synthetic one)."""
    blocks = Blocks(cache)
    pairs = [(i, j) for i, j, _, _ in FINGERPRINT]
    obj = Objective(blocks, pairs, args.fold)
    idx = {f: i for i, f in enumerate(blocks.files)}
    first, last = (None, None) if args.free_ends else (idx[FIRST], idx[LAST])
    middle = np.array([i for i in range(len(blocks.files)) if i not in (first, last)])
    rng = np.random.default_rng(args.seed)
    truth = None
    if args.synthetic:
        truth = rng.permutation(middle)
        P = with_ends(truth, first, last)
        target = shown(obj.r_from_offsets(P, obj.offsets(P))[0])
    else:
        target = np.array([r for _, _, r, _ in FINGERPRINT])
    # spread of the fingerprint over random orders (how informative 6 decimals are)
    R = np.array([rng.permutation(middle) for _ in range(20000)])
    P = with_ends(R, first, last)
    r_rand = obj.r_from_offsets(P, obj.offsets(P))
    spread = {"sd_per_edge": r_rand.std(0).round(5).tolist(),
              "target_z": ((target - r_rand.mean(0)) / r_rand.std(0)).round(2).tolist(),
              "random_median_log10_sse": float(np.median(np.log10(((r_rand - target) ** 2).sum(1))))}
    print("random-order spread:", json.dumps(spread))
    res = anneal(obj, middle, first, last, target, args.minutes, args.chains, args.seed, truth=truth)
    best = np.array(res["best_order_idx"])
    order = [blocks.files[i] for i in with_ends(best, first, last)[0]]
    exact = bool(np.array_equal(shown(res["best_r"]), target))
    out = {"synthetic": args.synthetic, "fold": args.fold, "free_ends": args.free_ends,
           "target": target.tolist(), "random_spread": spread,
           "exact_6_decimal_match": exact, "best_order": order, **res}
    if truth is not None:
        out["truth_order"] = [blocks.files[i] for i in truth]
        out["best_correct_offsets"] = int(correct_offsets(obj, best, truth, first, last))
        out["found_truth"] = bool(np.array_equal(best, truth))
    tag = (("synthetic" if args.synthetic else "kaggle") + (f"_fold{args.fold}" if args.fold != FOLD else "")
           + ("_free_ends" if args.free_ends else ""))
    (ORDER_DIR / f"order_search_{tag}_seed{args.seed}.json").write_text(json.dumps(out, indent=2, default=int))
    if exact and not args.synthetic:
        unused = [f for f in sorted(blocks.file_sizes) if f not in idx]
        name = "recovered.txt" if tag == "kaggle" else f"recovered_{tag}.txt"
        (ORDER_DIR / name).write_text("\n".join(order + unused) + "\n")
        print(f"exact match -> {name}")
    print(json.dumps({k: out[k] for k in ("exact_6_decimal_match", "best_log10_sse", "best_max_abs_diff",
                                          "evals")}, indent=1))
    return out


def read_order(path: Path) -> list[str]:
    """An order from a .txt list (one file per line) or a search result .json (best_order)."""
    path = Path(path)
    if path.suffix == ".json":
        return json.loads(path.read_text())["best_order"]
    return [x.strip() for x in path.read_text().splitlines() if x.strip()]


def cmd_graphstats(cache: Path, paths: list[Path], fold: int = FOLD) -> list[dict]:
    """Full-graph checks for candidate orders: edge count and PNA buffers (about 1 GB RAM)."""
    blocks = Blocks(cache)
    info = load_annotation(blocks.columns)
    val = fold_val_positions(blocks.n, fold)
    train_pos = np.setdiff1d(np.arange(blocks.n), val)
    pairs = [(i, j) for i, j, _, _ in FINGERPRINT]
    target = np.array([r for _, _, r, _ in FINGERPRINT])
    out = []
    for p in paths:
        order = read_order(p)
        Xtr = np.asarray(blocks.X[blocks.rows_for_order(order)[train_pos]])
        r = corr_pairs(Xtr, pairs)
        rec = {"order": str(p), "fold": fold, **graph_stats(Xtr, info),
               "fingerprint_max_abs_diff": float(np.abs(shown(r) - target).max()),
               "fingerprint_exact": bool(np.array_equal(shown(r), target)),
               "reported": {"n_edges": N_EDGES_REPORTED, "ckpt_avg_deg_lin": 10126.249023,
                            "ckpt_avg_deg_log": 8.913267}}
        print(json.dumps(rec), flush=True)
        out.append(rec)
        del Xtr
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["extract", "validate", "search", "graphstats"])
    ap.add_argument("paths", nargs="*", type=Path, help="graphstats: order .txt or search .json files")
    ap.add_argument("--fold", type=int, default=FOLD)
    ap.add_argument("--out", type=Path, default=None, help="graphstats: write the records to this JSON")
    ap.add_argument("--cache", type=Path, default=default_cache())
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--chains", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true", help="target = fingerprint of a random known order")
    ap.add_argument("--free-ends", action="store_true", help="do not fix the first and last study")
    args = ap.parse_args()
    if args.command == "extract":
        extract(args.cache)
    elif args.command == "validate":
        cmd_validate(args.cache)
    elif args.command == "graphstats":
        recs = cmd_graphstats(args.cache, args.paths, args.fold)
        if args.out:
            args.out.write_text(json.dumps(recs, indent=2))
    else:
        cmd_search(args.cache, args)


if __name__ == "__main__":
    main()
