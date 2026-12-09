"""Exploratory, dev-only: (A) merge genomically close CpGs into one node, graph on the merged nodes;
(B) a co-methylation graph built inside cohorts (cohort means removed), in the GCN clock.

Same 15 dev units, cache, rows and model/training code as vn.py (VNClock / fit taken unchanged from
vn.py: GCN GNNClock, node readout, no VN; epoch on inner-train cohort fold 0, scored on validation
rows A_va). The outer test fold is never read.

(A) Screened CpGs on the same chromosome within 1 kb are joined (connected components); a merged
node is the mean of its members' standardized values, each member sign-aligned to the member with
the largest inner-train |r| with age (sign of their inner-train correlation); then re-standardized
on inner-train rows. Arms: enet_merged (ElasticNetCVGPU as pathprod, all inner-train rows),
m_gcn_real (CorrelationGraph(0.45, 10) on merged inner-train values), m_gcn_rew (rewired, seed
13000 + ...), m_gcn_none.
(B) On the original 2000 CpGs: CorrelationGraph(0.45, 10) fit on inner-train values with each
inner-train cohort's mean removed. Arms: gcn_within, gcn_within_rew (seed 14000 + ...).
Reference arms gcn_real / gcn_rew / gcn_none are in vn.csv, enet in pathprod/repair.csv.
Usage: python mergegraph.py <repo> <cache> <out_prefix> [s0_f0,...] [arm,...]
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
from gnn_models import GNNClock  # noqa: F401
from graphs import CorrelationGraph, rewire_degree_preserving
from splits import make_folds
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

_src = (Path(__file__).parent / "vn.py").read_text(encoding="utf-8")
exec(_src[_src.index("DEV = "):_src.index("\nrows = []")])

CPGS = np.array((DATA_DIR / "processed" / "train_common_cpgs.txt").read_text().split())
tab = pd.read_csv(DATA_DIR / "team" / "zr" / "seq_context" / "seq_context_zr.csv.gz", index_col=0)


def std_pair(tr, va):
    m, s = tr.mean(0), tr.std(0)
    s = np.where(s > 1e-8, s, 1.0)
    return (tr - m) / s, (va - m) / s


def merge_close(Ztr, Zva, names, absr, window=1000):
    t = tab.reindex(names)
    chrom, pos = t["chrom"].astype(str).to_numpy(), t["pos"].to_numpy(np.float64)
    near = (chrom[:, None] == chrom[None, :]) & (np.abs(pos[:, None] - pos[None, :]) <= window)
    near &= np.isfinite(pos)[:, None] & np.isfinite(pos)[None, :]
    k, lab = connected_components(csr_matrix(near), directed=False)
    Mtr, Mva = np.zeros((len(Ztr), k)), np.zeros((len(Zva), k))
    for c in range(k):
        mem = np.flatnonzero(lab == c)
        lead = mem[np.argmax(absr[mem])]
        sgn = np.sign([np.corrcoef(Ztr[:, j], Ztr[:, lead])[0, 1] if j != lead else 1.0 for j in mem])
        sgn[sgn == 0] = 1.0
        Mtr[:, c] = (Ztr[:, mem] * sgn).mean(1)
        Mva[:, c] = (Zva[:, mem] * sgn).mean(1)
    return (*std_pair(Mtr, Mva), k)


rows = []
files = sorted(CACHE.glob("s*_f*.npz"))
if ONLY:
    files = [f for f in files if f.stem in ONLY]
for f in files:
    seed, fold = int(f.stem[1]), int(f.stem[4])
    t0 = time.time()
    z = np.load(f, allow_pickle=True)
    d = {k: z[k] for k in ("A_tr", "A_va", "age_tr", "age_va", "coh_tr", "coh_va", "don_tr", "cols", "absr")}
    names = CPGS[d["cols"]]
    Ztr64, Zva64 = d["A_tr"].astype(np.float64), d["A_va"].astype(np.float64)
    inner = make_folds("lso", d["coh_tr"], d["don_tr"], 5, seed=3000 + 1000 * seed + fold)
    es, fi = inner == 0, inner != 0
    y = horvath_transform(d["age_tr"], ADULT_AGE)
    sp = [(np.flatnonzero(inner != k), np.flatnonzero(inner == k)) for k in range(5)]
    Mtr, Mva, k = merge_close(Ztr64, Zva64, names, d["absr"])
    Zw = Ztr64.copy()
    for c in np.unique(d["coh_tr"]):
        Zw[d["coh_tr"] == c] -= Zw[d["coh_tr"] == c].mean(0)
    p = Ztr64.shape[1]
    G = {}
    G["m_real"] = CorrelationGraph(0.45, 10).fit(torch.as_tensor(Mtr)).edge_index_.cpu()
    G["m_rew"] = rewire_degree_preserving(G["m_real"], k, seed=13000 + 1000 * seed + fold)
    G["m_none"] = torch.empty(2, 0, dtype=torch.long)
    G["within"] = CorrelationGraph(0.45, 10).fit(torch.as_tensor(Zw)).edge_index_.cpu()
    G["within_rew"] = rewire_degree_preserving(G["within"], p, seed=14000 + 1000 * seed + fold)
    real = CorrelationGraph(0.45, 10).fit(torch.as_tensor(Ztr64)).edge_index_.cpu()
    rset = set(map(tuple, real.T.tolist()))
    ov = sum(tuple(e) in rset for e in G["within"].T.tolist()) / max(G["within"].shape[1], 1)
    print(f"s{seed}_f{fold}: merged nodes {k}; edges m_real {G['m_real'].shape[1] // 2}, within "
          f"{G['within'].shape[1] // 2} (share also in the usual graph {ov:.2f})", flush=True)

    if not ARMS_ONLY or "enet_merged" in ARMS_ONLY:
        t1 = time.time()
        en = ElasticNetCVGPU(l1_ratio=0.5, n_alphas=20, cv=sp, tol=1e-3, max_iter=3000,
                             device="cuda").fit(Mtr.astype(np.float32), y)
        pred = Mva @ en.coef_ + en.intercept_
        rows.append({"seed": seed, "fold": fold, "arm": "enet_merged", "n_nodes": k,
                     "sec": round(time.time() - t1, 1),
                     **metrics(horvath_inverse(pred, ADULT_AGE), d["age_va"], d["coh_va"])})
        print(f"  enet_merged      va {rows[-1]['pooled']:.3f} pooled {rows[-1]['cohort_mean']:.3f} cm", flush=True)
        torch.cuda.empty_cache()

    yf = y[fi]
    y_mean, y_sd = float(yf.mean()), float(yf.std())
    mseed = 9000 + 1000 * seed + fold
    data = {"m": (Mtr, Mva), "o": (Ztr64, Zva64)}
    for arm, (gk, src) in {"m_gcn_real": ("m_real", "m"), "m_gcn_rew": ("m_rew", "m"),
                           "m_gcn_none": ("m_none", "m"), "gcn_within": ("within", "o"),
                           "gcn_within_rew": ("within_rew", "o")}.items():
        if ARMS_ONLY and arm not in ARMS_ONLY:
            continue
        Xtr = torch.as_tensor(data[src][0], dtype=torch.float32, device=DEV)
        Xva = torch.as_tensor(data[src][1], dtype=torch.float32, device=DEV)
        t1 = time.time()
        torch.manual_seed(mseed)
        model = VNClock(Xtr.shape[1]).to(DEV)
        info, pred = fit(model, G[gk].to(DEV), Xtr[fi], yf, Xtr[es], d["age_tr"][es], Xva, d["age_va"],
                         y_mean, y_sd, mseed)
        rows.append({"seed": seed, "fold": fold, "arm": arm, "n_nodes": Xtr.shape[1], **info,
                     "sec": round(time.time() - t1, 1), **metrics(pred, d["age_va"], d["coh_va"])})
        r = rows[-1]
        print(f"  {arm:16s} va {r['pooled']:.3f} pooled {r['cohort_mean']:.3f} cm | es {r['es_mae']:.3f} "
              f"ep {r['best_epoch']}/{r['epochs_run']} | {r['sec']} s", flush=True)
        del model
        torch.cuda.empty_cache()
    print(f"s{seed}_f{fold} done {round(time.time() - t0)} s", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)

print(pd.DataFrame(rows).groupby("arm", sort=False)[["pooled", "cohort_mean"]].mean().round(3))
