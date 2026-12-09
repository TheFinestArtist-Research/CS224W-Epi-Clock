"""Exploratory, dev-only: all NON-methylation CpG graphs combined (union), in the GCN clock and in
a one-hop ElasticNet.

Same 15 dev units, cache (top-2000 CpGs), rows and model code as vn.py (the VNClock / fit code is
taken from vn.py unchanged: GCN GNNClock, node readout, no VN; epoch picked on inner-train cohort
fold 0, scored on validation rows A_va). The outer test fold is never read.

Graphs over the 2000 screened CpGs of each unit (no sample data used, except "comethyl"):
  gene    same gene + STRING v12 score >= 700 (gene_graph.knowledge_graph, <= 10 partners)
  region  other screened CpGs within +-1 kb on the genome (<= 10 nearest)
  seqknn  10 nearest screened CpGs in the 10 sequence features of seq_context_zr (zr's knn_graph)
  e2g     screened CpGs that share an AlphaGenome 2 blood enhancer-gene target (<= 10 nearest)
  nm      union of the four above;  nm_rew  nm rewired with every degree kept (seed 11000 + ...)
  all     nm + co-methylation graph;  all_rew  rewired (seed 12000 + ...)
All graphs are undirected (both directions listed), no self loops.
Arms: gcn_<graph> (GNN, ~80% of inner-train rows, as vn.py) and enet_mean_<graph> (ElasticNetCVGPU
on [z, standardized mean of the CpG's neighbors (own value if none)], all inner-train rows,
5-fold cohort-grouped CV, as pathprod/repair.py). gcn_none / gcn_real / gcn_rew and enet are in
vn.csv and pathprod/repair.csv (same seeds and rows).
Usage: python nmgraph.py <repo> <cache> <out_prefix> [s0_f0,...] [arm,...]
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

REPO = Path(sys.argv[1]); CACHE = Path(sys.argv[2]); OUT = Path(sys.argv[3])
ONLY = set(sys.argv[4].split(",")) if len(sys.argv) > 4 and sys.argv[4] else None
ARMS_ONLY = set(sys.argv[5].split(",")) if len(sys.argv) > 5 else None
sys.path.insert(0, str(REPO / "src"))
from torch import nn  # noqa: F401  (used by the vn.py code below)
import copy  # noqa: F401
from config import ADULT_AGE, DATA_DIR
from data import horvath_inverse, horvath_transform
from enet_gpu import ElasticNetCVGPU
from gene_graph import knowledge_graph
from gnn_models import GNNClock  # noqa: F401
from graphs import CorrelationGraph, rewire_degree_preserving
from splits import make_folds
from torch_geometric.utils import coalesce, remove_self_loops, to_undirected

# Model and training code: exactly the definitions of vn.py (between "DEV =" and the main loop).
_src = (Path(__file__).parent / "vn.py").read_text(encoding="utf-8")
exec(_src[_src.index("DEV = "):_src.index("\nrows = []")])

SEQ_COLS = ["cpg_100", "cpg_500", "cpg_2000", "gc_500", "oe_500", "probes_1k", "log_dist_tss",
            "cgi_Island", "cgi_Shore", "cgi_Shelf"]
CPGS = np.array((DATA_DIR / "processed" / "train_common_cpgs.txt").read_text().split())
tab = pd.read_csv(DATA_DIR / "team" / "zr" / "seq_context" / "seq_context_zr.csv.gz", index_col=0)
tab["log_dist_tss"] = np.log10(tab["dist_tss"].fillna(1e6) + 1)
for c in ("Island", "Shore", "Shelf"):
    tab[f"cgi_{c}"] = (tab["cgi"] == c).astype(float)
e2g = pd.read_csv(DATA_DIR / "team" / "zr" / "alphagenome2_e2g_blood" / "cpg_gene_blood_zr.csv.gz")
print("seq table", tab.shape, "e2g rows", len(e2g), flush=True)


def clean(src, dst, n):
    if not len(src):
        return torch.empty(2, 0, dtype=torch.long)
    e = torch.as_tensor(np.vstack([src, dst]), dtype=torch.long)
    e = remove_self_loops(e)[0]
    return coalesce(to_undirected(e, num_nodes=n), num_nodes=n)


def nearest_partners(cands, chrom, pos, k=10):
    """cands: list of candidate partner arrays per node -> edges to the k nearest on the genome."""
    src, dst = [], []
    for i, c in enumerate(cands):
        c = c[(c != i) & (chrom[c] == chrom[i])]
        if len(c):
            c = c[np.argsort(np.abs(pos[c] - pos[i]), kind="stable")[:k]]
            src += [i] * len(c); dst += list(c)
    return src, dst


def build_nm(names):
    n = len(names)
    t = tab.reindex(names)
    chrom, pos = t["chrom"].astype(str).to_numpy(), t["pos"].to_numpy(np.float64)
    g = {"gene": knowledge_graph(list(names))[0]}
    # region: within +-1 kb
    cands = []
    for i in range(n):
        ok = (chrom == chrom[i]) & (np.abs(pos - pos[i]) <= 1000) & np.isfinite(pos)
        cands.append(np.flatnonzero(ok))
    g["region"] = clean(*nearest_partners(cands, chrom, pos), n)
    # seqknn: zr's knn_graph on standardized sequence features (rows with missing features: none)
    F = t[SEQ_COLS].to_numpy(np.float64)
    good = np.isfinite(F).all(1)
    Z = (F[good] - F[good].mean(0)) / (F[good].std(0) + 1e-9)
    D = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    idx = np.flatnonzero(good)
    nnb = idx[np.argsort(D, axis=1)[:, :10]]
    g["seqknn"] = clean(np.repeat(idx, 10), nnb.reshape(-1), n)
    # e2g: share a blood enhancer-gene target
    sub = e2g[e2g["cpg"].isin(set(names))]
    row = pd.Series(np.arange(n), index=names)
    by_gene = sub.assign(r=row.loc[sub["cpg"]].to_numpy()).groupby("gene_id")["r"].apply(np.array)
    cands = [[] for _ in range(n)]
    for members in by_gene:
        if len(members) > 1:
            for i in members:
                cands[i].append(members)
    cands = [np.unique(np.concatenate(c)) if c else np.array([], dtype=int) for c in cands]
    g["e2g"] = clean(*nearest_partners(cands, chrom, pos), n)
    g["nm"] = coalesce(torch.cat([g[k] for k in ("gene", "region", "seqknn", "e2g")], 1), num_nodes=n)
    return g


def nb_mean(Z, ei, n):
    """Mean of each CpG's neighbors (own value if it has none)."""
    A = torch.sparse_coo_tensor(ei, torch.ones(ei.shape[1], dtype=torch.float64), (n, n)).coalesce()
    deg = torch.zeros(n, dtype=torch.float64).index_add_(0, ei[0], torch.ones(ei.shape[1], dtype=torch.float64))
    M = torch.sparse.mm(A, torch.as_tensor(Z.T)).T.numpy()          # [rows, n] sums
    d = deg.numpy()
    return np.where(d > 0, M / np.maximum(d, 1), Z)


def std_pair(tr, va):
    m, s = tr.mean(0), tr.std(0)
    s = np.where(s > 1e-8, s, 1.0)
    return (tr - m) / s, (va - m) / s


rows, stats = [], []
files = sorted(CACHE.glob("s*_f*.npz"))
if ONLY:
    files = [f for f in files if f.stem in ONLY]
for f in files:
    seed, fold = int(f.stem[1]), int(f.stem[4])
    t0 = time.time()
    z = np.load(f, allow_pickle=True)
    d = {k: z[k] for k in ("A_tr", "A_va", "age_tr", "age_va", "coh_tr", "coh_va", "don_tr", "cols")}
    names = CPGS[d["cols"]]
    p = len(names)
    inner = make_folds("lso", d["coh_tr"], d["don_tr"], 5, seed=3000 + 1000 * seed + fold)
    es, fi = inner == 0, inner != 0
    Ztr64 = d["A_tr"].astype(np.float64)
    cg = CorrelationGraph(0.45, 10).fit(torch.as_tensor(Ztr64)).edge_index_.cpu()
    G = build_nm(names)
    G["nm_rew"] = rewire_degree_preserving(G["nm"], p, seed=11000 + 1000 * seed + fold)
    G["all"] = coalesce(torch.cat([G["nm"], cg], 1), num_nodes=p)
    G["all_rew"] = rewire_degree_preserving(G["all"], p, seed=12000 + 1000 * seed + fold)
    G["real"] = cg
    cset = set(map(tuple, cg.T.tolist()))
    for k, e in G.items():
        und = int((e[0] < e[1]).sum())
        cover = float((torch.bincount(e[0], minlength=p) > 0).float().mean()) if e.shape[1] else 0.0
        ov = sum((a, b) in cset for a, b in e.T.tolist()) / max(e.shape[1], 1)
        stats.append({"seed": seed, "fold": fold, "graph": k, "undirected_edges": und,
                      "covered_nodes": cover, "share_in_comethyl": ov})
    print(f"s{seed}_f{fold}: " + ", ".join(f"{s['graph']} {s['undirected_edges']}e/{s['covered_nodes']:.2f}cov"
                                          f"/{s['share_in_comethyl']:.2f}ov" for s in stats[-len(G):]), flush=True)

    # ---- ElasticNet with one-hop neighbor means (all inner-train rows, as pathprod)
    y = horvath_transform(d["age_tr"], ADULT_AGE)
    sp = [(np.flatnonzero(inner != k), np.flatnonzero(inner == k)) for k in range(5)]
    for gk in ("nm", "nm_rew", "real", "all"):
        arm = f"enet_mean_{gk}"
        if ARMS_ONLY and arm not in ARMS_ONLY:
            continue
        t1 = time.time()
        ei = G[gk]
        Mtr, Mva = std_pair(nb_mean(Ztr64, ei, p), nb_mean(d["A_va"].astype(np.float64), ei, p))
        Xtr, Xva = np.hstack([Ztr64, Mtr]), np.hstack([d["A_va"].astype(np.float64), Mva])
        en = ElasticNetCVGPU(l1_ratio=0.5, n_alphas=20, cv=sp, tol=1e-3, max_iter=3000,
                             device="cuda").fit(Xtr.astype(np.float32), y)
        pred = Xva @ en.coef_ + en.intercept_
        rows.append({"seed": seed, "fold": fold, "arm": arm, "n_nonzero_mean": int((en.coef_[p:] != 0).sum()),
                     "sec": round(time.time() - t1, 1),
                     **metrics(horvath_inverse(pred, ADULT_AGE), d["age_va"], d["coh_va"])})
        print(f"  {arm:16s} va {rows[-1]['pooled']:.3f} pooled {rows[-1]['cohort_mean']:.3f} cm "
              f"| {rows[-1]['n_nonzero_mean']} mean cols | {rows[-1]['sec']} s", flush=True)
        torch.cuda.empty_cache()

    # ---- GCN clock (as vn.py: fit rows, epoch on es rows, score on A_va)
    Ztr = torch.as_tensor(d["A_tr"], device=DEV)
    Xf, Xes, Xva = Ztr[fi], Ztr[es], torch.as_tensor(d["A_va"], device=DEV)
    yf = y[fi]
    y_mean, y_sd = float(yf.mean()), float(yf.std())
    mseed = 9000 + 1000 * seed + fold
    for gk in ("nm", "nm_rew", "all", "all_rew", "gene", "e2g", "seqknn", "region"):
        arm = f"gcn_{gk}"
        if ARMS_ONLY and arm not in ARMS_ONLY:
            continue
        t1 = time.time()
        torch.manual_seed(mseed)
        model = VNClock(p).to(DEV)
        info, pred = fit(model, G[gk].to(DEV), Xf, yf, Xes, d["age_tr"][es], Xva, d["age_va"],
                         y_mean, y_sd, mseed)
        rows.append({"seed": seed, "fold": fold, "arm": arm, **info, "sec": round(time.time() - t1, 1),
                     **metrics(pred, d["age_va"], d["coh_va"])})
        r = rows[-1]
        print(f"  {arm:16s} va {r['pooled']:.3f} pooled {r['cohort_mean']:.3f} cm | es {r['es_mae']:.3f} "
              f"ep {r['best_epoch']}/{r['epochs_run']} | {r['sec']} s", flush=True)
        del model
        torch.cuda.empty_cache()
    print(f"s{seed}_f{fold} done {round(time.time() - t0)} s", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
    pd.DataFrame(stats).to_csv(f"{OUT}_graphs.csv", index=False)

print(pd.DataFrame(rows).groupby("arm", sort=False)[["pooled", "cohort_mean"]].mean().round(3))
print(pd.DataFrame(stats).groupby("graph", sort=False)[["undirected_edges", "covered_nodes",
                                                        "share_in_comethyl"]].mean().round(3))
