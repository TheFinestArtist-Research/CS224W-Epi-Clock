"""Exploratory check: does AlphaGenome 2's enhancer-gene graph add age signal? (validation rows)

Rule fixed in ``log/2026-11-19_zr_seqgraph.md`` (2026-11-20 15:42 PST) before this code was written.

Two steps:

1. ``--build``: from ``alphagenome2/e2g_links.parquet`` (inside the downloaded zip in
   ``team/zr/alphagenome2_predictions/``), map every matrix CpG to the genes whose predicted
   enhancers contain it. A CpG belongs to gene g when its position (0-based C of the CG, from
   ``seq_context_zr.csv.gz``) lies in ``[enhancer_start, enhancer_end)`` of a link to g. Two
   tables: the 26 blood conditions (``UBERON:0000178_*``) and all 640 conditions. Written to
   ``team/zr/alphagenome2_e2g_blood/`` with ``manifest.json`` and the AlphaGenome terms notice.
   Label-free: no sample data is read.
2. The check (default): two CpGs are neighbours when they share a gene. ElasticNet validation
   MAE in years, on the ComputAgeBench LSO folds, for

   * ``x``: the k screened CpGs (as ``seqgraph_check_zr.fold_check``);
   * ``x+e2g``: plus each screened CpG's mean over its enhancer-gene neighbours (blood), taken
     from all matrix CpGs; CpGs without neighbours keep their own value;
   * ``x+e2g_relabelled``: graph control: the same graph with CpG identities permuted among the
     CpGs that sit in a blood enhancer (degree sequence and coverage kept);
   * ``x+e2g_random``: averaging control: the mean of as many random eligible CpGs;
   * ``x+region``: reference: the genomic +-1 kb mean of idea 2;
   * ``x+e2g_all640``: sensitivity: the graph from all 640 conditions.

   Also the batch share (between-cohort variance share, inner-train rows) of ``x`` and of each
   mean, and per arm the number of screened CpGs with at least one neighbour.

Training-study rows only: inner-train and validation rows as ``train_gnn.run_fold``. The outer
test fold is never read, scored or printed. Exploratory: decides nothing for the LSO test folds.

Outputs: ``results/e2g_graph_zr<tag>/`` with ``val_mae.csv``, ``batch_share.csv``,
``coverage.csv`` and ``config.json``.

    python src/e2g_graph_zr.py --build
    python src/e2g_graph_zr.py --out-tag _blood_s012 --seeds 0 1 2 --jobs 8

AlphaGenome Output: by using this information, you agree to the AlphaGenome Output Terms of Use
found at http://deepmind.google.com/science/alphagenome/output-terms
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
import zipfile

import numpy as np
import pandas as pd
import scipy.sparse as sp

from baseline_elasticnet import nested_feature_stats, prepare_design, top_k
from config import ADULT_AGE, DATA_DIR, RESULTS_DIR
from data import donor_ids, horvath_transform, study_groups
from laplacian_check_zr import between_fraction, summary
from memmap_pages import release_pages
from seqgraph_check_zr import enet_mae, region_members
from splits import make_folds

ZIP = DATA_DIR / "team" / "zr" / "alphagenome2_predictions" / "alphagenome2_predictions.zip"
GRAPH_DIR = DATA_DIR / "team" / "zr" / "alphagenome2_e2g_blood"
BLOOD = "UBERON:0000178_"
NOTICE = ("By using this information, you agree to AlphaGenome Output Terms of Use found at "
          "http://deepmind.google.com/science/alphagenome/output-terms\n\n"
          "Derived from AlphaGenome 2 Output (e2g_links.parquet): each row is a matrix CpG and a gene whose "
          "predicted enhancer contains it, with the number of conditions linking them. Modification: "
          "intervals intersected with array CpG positions; no values changed.\n")
ARMS = ("e2g", "e2g_relabelled", "e2g_random", "region", "e2g_all640")


# ----------------------------------------------------------------------------- build step
def cpg_gene_table(links: pd.DataFrame, tab: pd.DataFrame) -> pd.DataFrame:
    """(cpg row, gene_id, n_conditions) for CpGs inside the enhancers of ``links``.

    ``links`` has condition, chromosome, enhancer_start, enhancer_end, gene_id. ``tab`` has chrom
    and pos (0-based C) in matrix order. n_conditions is the largest number of conditions of any
    one enhancer-gene link that contains the CpG.
    """
    u = (links.groupby(["chromosome", "enhancer_start", "enhancer_end", "gene_id"], observed=True)["condition"]
         .nunique().rename("n_conditions").reset_index())
    chrom, pos = tab["chrom"].astype(str).to_numpy(), tab["pos"].to_numpy(np.int64)
    out = []
    for c, e in u.groupby("chromosome", observed=True):
        idx = np.flatnonzero(chrom == str(c))
        if not len(idx):
            continue
        order = np.argsort(pos[idx], kind="stable")
        rows, sp_ = idx[order], pos[idx][order]
        lo = np.searchsorted(sp_, e["enhancer_start"].to_numpy(np.int64), "left")
        hi = np.searchsorted(sp_, e["enhancer_end"].to_numpy(np.int64), "left")   # end-exclusive
        n = hi - lo
        if not n.sum():
            continue
        # Expand each enhancer's [lo, hi) range of sorted CpGs without a Python loop.
        start = np.repeat(lo, n)
        offs = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        out.append(pd.DataFrame({"row": rows[start + offs], "gene_id": np.repeat(e["gene_id"].to_numpy(), n),
                                 "n_conditions": np.repeat(e["n_conditions"].to_numpy(), n)}))
    t = pd.concat(out, ignore_index=True)
    return t.groupby(["row", "gene_id"], as_index=False)["n_conditions"].max().sort_values(["row", "gene_id"])


def membership(t: pd.DataFrame, n_cpg: int) -> sp.csr_matrix:
    """Binary CpG x gene matrix from a (row, gene_id) table."""
    genes, g = np.unique(t["gene_id"].to_numpy(), return_inverse=True)
    return sp.csr_matrix((np.ones(len(t)), (t["row"].to_numpy(), g)), shape=(n_cpg, len(genes)))


def neighbours(M: sp.csr_matrix) -> sp.csr_matrix:
    """CpG x CpG adjacency (1 where two different CpGs share a gene), CSR with sorted indices."""
    A = (M @ M.T).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    A.sort_indices()
    return A


def graph_stats(A: sp.csr_matrix, M: sp.csr_matrix) -> dict:
    """Coverage numbers that the rule asks to reproduce."""
    deg = np.diff(A.indptr)
    return {"cpgs_in_enhancer": int((np.diff(M.indptr) > 0).sum()), "cpg_pairs": int(A.nnz // 2),
            "cpgs_with_an_edge": int((deg > 0).sum()), "median_degree_connected": float(np.median(deg[deg > 0])),
            "max_degree": int(deg.max())}


def sha256(path) -> str:
    """sha256 of a file, read in 16 MB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build() -> None:
    """Write the blood and all-640 CpG-gene tables, manifest and notice (folder must not exist)."""
    import pyarrow.parquet as pq

    from seqgraph_check_zr import load_seq_table

    if GRAPH_DIR.exists():
        raise SystemExit(f"{GRAPH_DIR} exists; it is written once")
    tab = load_seq_table()
    cols = ["condition", "chromosome", "enhancer_start", "enhancer_end", "gene_id"]
    with tempfile.TemporaryDirectory() as tmp:
        # Copy the one member out of the zip (parquet needs a seekable file); deleted afterwards.
        part = f"{tmp}/e2g_links.parquet"
        with zipfile.ZipFile(ZIP) as z, z.open("alphagenome2/e2g_links.parquet") as src, open(part, "wb") as dst:
            shutil.copyfileobj(src, dst, length=16 << 20)
        member_sha = sha256(part)
        links = pq.read_table(part, columns=cols).to_pandas()
    links["condition"] = links["condition"].astype(str)
    links["chromosome"] = links["chromosome"].astype(str)
    blood = links["condition"].str.startswith(BLOOD)
    GRAPH_DIR.mkdir(parents=True)
    stats = {}
    for name, sub in (("blood", links[blood]), ("all640", links)):
        t = cpg_gene_table(sub, tab)
        M = membership(t, len(tab))
        stats[name] = {"conditions": int(sub["condition"].nunique()), "rows": len(t), **graph_stats(neighbours(M), M)}
        print(name, stats[name], flush=True)
        out = t.assign(cpg=tab.index.to_numpy()[t["row"].to_numpy()])[["cpg", "gene_id", "n_conditions"]]
        out.to_csv(GRAPH_DIR / f"cpg_gene_{name}_zr.csv.gz", index=False, lineterminator="\n")
    (GRAPH_DIR / "LEGALLY_BINDING_TERMS_OF_USE.txt").write_text(NOTICE, newline="\n")
    manifest = {
        "source": "Derived from team/zr/alphagenome2_predictions/alphagenome2_predictions.zip "
                  "(member alphagenome2/e2g_links.parquet) and team/zr/seq_context/seq_context_zr.csv.gz",
        "license": "AlphaGenome Output Terms of Use (non-commercial); see LEGALLY_BINDING_TERMS_OF_USE.txt",
        "script": "src/e2g_graph_zr.py --build",
        "zip_sha256": "175c38fde225b290be6cca129b05d270fb7791dbf69fea4a760e3e6309053b11",
        "e2g_links_parquet_sha256": member_sha,
        "rule": "CpG in [enhancer_start, enhancer_end) (0-based C); blood = condition UBERON:0000178_*",
        "stats": stats,
        "files": {f.name: {"bytes": f.stat().st_size, "sha256": sha256(f)}
                  for f in sorted(GRAPH_DIR.glob("cpg_gene_*_zr.csv.gz"))},
    }
    (GRAPH_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1), newline="\n")
    print(f"wrote {GRAPH_DIR}")


def load_graph(name: str, cpgs) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """(membership, adjacency) for the blood or all640 table, rows in matrix order."""
    t = pd.read_csv(GRAPH_DIR / f"cpg_gene_{name}_zr.csv.gz")
    row_of = pd.Series(np.arange(len(cpgs)), index=pd.Index(cpgs))
    t["row"] = row_of.loc[t["cpg"]].to_numpy()
    M = membership(t, len(cpgs))
    return M, neighbours(M)


# ----------------------------------------------------------------------------- check step
def relabel(A: sp.csr_matrix, covered: np.ndarray, rng) -> np.ndarray:
    """A permutation of all CpGs that shuffles only the ``covered`` ones (identity elsewhere)."""
    perm = np.arange(A.shape[0])
    perm[covered] = covered[rng.permutation(len(covered))]
    return perm


def members_of(A: sp.csr_matrix, cols: np.ndarray, perm: np.ndarray | None = None) -> list[np.ndarray]:
    """Neighbours of each screened CpG; with ``perm``, in the graph relabelled by CpG -> perm[CpG]."""
    if perm is None:
        return [A.indices[A.indptr[j]:A.indptr[j + 1]] for j in cols]
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    # CpG j now plays the role of CpG inv[j]; its neighbours are the images of inv[j]'s neighbours.
    return [np.sort(perm[A.indices[A.indptr[i]:A.indptr[i + 1]]]) for i in inv[cols]]


def read_block(X, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """X[rows][:, cols] as float64; whole rows are read in float32 first, then memmap pages freed."""
    B = np.asarray(X[rows])[:, cols].astype(np.float64)
    if isinstance(X, np.memmap):
        release_pages(X)
    return B


def blocked_means(X, rows, fill, arms: dict, chunk: int = 512) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Standardized neighbour means for every arm without holding all neighbour columns at once.

    Each column is mean-imputed with ``fill`` (inner-train mean) and standardized with its
    inner-train centre and scale, as ``prepare_design`` does, then averaged over the members.
    Returns ({arm: (means for rows)}, union columns, centre, scale); pass centre and scale back
    for validation rows via :func:`apply_means`.
    """
    U = np.unique(np.concatenate([np.asarray(nb, np.int64) for m in arms.values() for nb in m]
                                 + [np.empty(0, np.int64)]))
    # Pass 1 over inner-train rows: centre = observed mean (fill); scale = SD after imputation.
    ss = np.zeros(len(U))
    for i in range(0, len(rows), chunk):
        B = read_block(X, rows[i:i + chunk], U)
        B = np.where(np.isnan(B), fill[U], B)
        ss += ((B - fill[U]) ** 2).sum(0)
    scale = np.sqrt(ss / len(rows))
    scale[scale == 0] = 1.0
    return apply_means(X, rows, U, fill[U], scale, arms, chunk), U, fill[U], scale


def apply_means(X, rows, U, center, scale, arms: dict, chunk: int = 512) -> dict:
    """Neighbour means of standardized columns for ``rows`` (NaN where a CpG has no members)."""
    pos = {c: i for i, c in enumerate(U)}
    W = {}
    for name, mem in arms.items():
        r, c, v = [], [], []
        for k, nb in enumerate(mem):
            if len(nb):
                r += [pos[x] for x in nb]
                c += [k] * len(nb)
                v += [1.0 / len(nb)] * len(nb)
        W[name] = sp.csr_matrix((v, (r, c)), shape=(len(U), len(mem)))
    out = {name: [] for name in arms}
    for i in range(0, len(rows), chunk):
        B = read_block(X, rows[i:i + chunk], U)
        B = (np.where(np.isnan(B), center, B) - center) / scale
        for name in arms:
            out[name].append(np.asarray(B @ W[name]))
    return {name: np.vstack(v) for name, v in out.items()}


def fold_check(X, tab, graphs, age, cohorts, donors, fold_ids, seed, fold, args):
    """All arms for one outer LSO fold, from its training-study rows only."""
    tr_all = np.flatnonzero(fold_ids != fold)          # the outer test fold is never touched
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    tr, va = tr_all[hold != 0], tr_all[hold == 0]
    y_tr = horvath_transform(age[tr], ADULT_AGE)
    miss, mean, corr = nested_feature_stats(X, tr, y_tr, np.arange(len(tr)) % 2)   # as seqgraph_check_zr
    eligible = miss[-1] <= args.max_missing
    cols = top_k(miss[-1], corr[-1], args.k, args.max_missing)
    key = {"seed": seed, "fold": fold, "n_inner_train": len(tr), "n_val": len(va), "k": len(cols)}

    (Mb, Ab), (_, Aall) = graphs["blood"], graphs["all640"]
    covered = np.flatnonzero(np.diff(Mb.indptr) > 0)
    perm = relabel(Ab, covered, np.random.default_rng(8000 + 1000 * seed + fold))
    arms = {"e2g": members_of(Ab, cols), "e2g_relabelled": members_of(Ab, cols, perm)}
    el = np.flatnonzero(eligible)
    rng = np.random.default_rng(9000 + 1000 * seed + fold)
    arms["e2g_random"] = [rng.choice(np.setdiff1d(el, [j]), len(nb), replace=False) if len(nb) else nb
                          for j, nb in zip(cols, arms["e2g"])]
    arms["region"] = region_members(tab, cols, args.window)
    arms["e2g_all640"] = members_of(Aall, cols)

    x_tr, cen, sc = prepare_design(X, tr, cols, mean[cols], device="cpu")
    x_va = prepare_design(X, va, cols, mean[cols], cen, sc, device="cpu")[0]
    x_tr, x_va = x_tr.double().numpy(), x_va.double().numpy()
    m_tr, U, center, scale = blocked_means(X, tr, mean, arms)
    m_va = apply_means(X, va, U, center, scale, arms)

    g_tr = cohorts[tr]
    share = [{**key, "feature": "x", **summary(between_fraction(x_tr, g_tr))}]
    cover, sets = [], {"x": (x_tr, x_va)}
    for name in ARMS:
        has = np.array([len(m) > 0 for m in arms[name]])
        M_tr, M_va = m_tr[name].copy(), m_va[name].copy()
        M_tr[:, ~has], M_va[:, ~has] = x_tr[:, ~has], x_va[:, ~has]     # no members: own value
        sets[f"x+{name}"] = (np.hstack([x_tr, M_tr]), np.hstack([x_va, M_va]))
        share.append({**key, "feature": f"mean_{name}", **summary(between_fraction(M_tr[:, has], g_tr))})
        sizes = np.array([len(m) for m in arms[name]])
        cover.append({**key, "arm": name, "n_with_neighbours": int(has.sum()),
                      "median_members": float(np.median(sizes[has])) if has.any() else 0.0})

    inner = make_folds("lso", g_tr, donors[tr], args.cv_folds, seed=3000 + 1000 * seed + fold)
    splits = [(np.flatnonzero(inner != q), np.flatnonzero(inner == q)) for q in range(args.cv_folds)]
    mae = []
    for name, (F_tr, F_va) in sets.items():
        t0 = time.time()
        v, nnz = enet_mae(F_tr, y_tr, F_va, age[va], splits, args)
        mae.append({**key, "features": name, "val_mae": v, "n_nonzero": nnz, "time_s": round(time.time() - t0, 1)})
        print(f"  s{seed} f{fold} {name:20s} validation MAE {v:.3f} ({nnz} non-zero)", flush=True)
    return share, cover, mae


def build_parser() -> argparse.ArgumentParser:
    """Command-line arguments (ElasticNet and screen settings as seqgraph_check_zr.py)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true", help="write the CpG-gene tables to Data/team/zr and stop")
    ap.add_argument("--out-tag", help="results/e2g_graph_zr<tag>/ (must not exist)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--max-missing", type=float, default=0.10)
    ap.add_argument("--window", type=int, default=1000, help="bp for the genomic region mean")
    ap.add_argument("--n-alphas", type=int, default=20)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=1)
    return ap


def main() -> None:
    """Build the tables, or run every requested (seed, fold) and write the result tables."""
    args = build_parser().parse_args()
    if args.build:
        build()
        return
    if not args.out_tag:
        raise SystemExit("--out-tag is required for the check")
    out = RESULTS_DIR / f"e2g_graph_zr{args.out_tag}"
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new --out-tag")
    from build_common_cpgs import load_common_matrix

    from seqgraph_check_zr import load_seq_table

    t0 = time.time()
    X, cpgs, samples = load_common_matrix(mmap=True)
    tab = load_seq_table()
    assert list(tab.index) == list(cpgs), "sequence table and matrix columns differ"
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"
    graphs = {name: load_graph(name, list(cpgs)) for name in ("blood", "all640")}
    for name, (M, A) in graphs.items():
        print(name, graph_stats(A, M), flush=True)
    age = samples["Age"].to_numpy(dtype=np.float64)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    share, cover, mae = [], [], []
    for seed in args.seeds:
        for fold in args.folds:
            s, c, m = fold_check(X, tab, graphs, age, cohorts, donors, folds[f"lso_s{seed}"].to_numpy(),
                                 seed, fold, args)
            share += s
            cover += c
            mae += m
    out.mkdir(parents=True)
    pd.DataFrame(share).to_csv(out / "batch_share.csv", index=False, lineterminator="\n")
    pd.DataFrame(cover).to_csv(out / "coverage.csv", index=False, lineterminator="\n")
    pd.DataFrame(mae).to_csv(out / "val_mae.csv", index=False, lineterminator="\n")
    graph_info = {name: graph_stats(A, M) for name, (M, A) in graphs.items()}
    (out / "config.json").write_text(json.dumps({**vars(args), "graphs": graph_info,
                                                 "graph_dir": "team/zr/alphagenome2_e2g_blood",
                                                 "runtime_min": round((time.time() - t0) / 60, 1)}, indent=2),
                                     newline="\n")
    print(pd.DataFrame(share).groupby("feature")["share_median"].mean().round(3).to_string())
    print(pd.DataFrame(mae).groupby("features")["val_mae"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
