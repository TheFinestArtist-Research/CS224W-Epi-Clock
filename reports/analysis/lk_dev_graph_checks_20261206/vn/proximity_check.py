"""Dev-only, descriptive: are genomically close screened CpGs near-copies? Where do co-methylation
edges sit on the genome? Inner-train rows of each unit, top-2000 cache.
Usage: python proximity_check.py <repo> <cache> [units]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
REPO, CACHE = Path(sys.argv[1]), Path(sys.argv[2])
units = sys.argv[3].split(",") if len(sys.argv) > 3 else ["s0_f0", "s1_f2", "s2_f4"]
sys.path.insert(0, str(REPO / "src"))
from config import DATA_DIR
from graphs import CorrelationGraph
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
CPGS = np.array((DATA_DIR / "processed" / "train_common_cpgs.txt").read_text().split())
tab = pd.read_csv(DATA_DIR / "team" / "zr" / "seq_context" / "seq_context_zr.csv.gz", index_col=0, usecols=["Unnamed: 0", "chrom", "pos"] if False else None)
bins = [("<=1kb", 0, 1e3), ("1-10kb", 1e3, 1e4), ("10-100kb", 1e4, 1e5), ("100kb-1Mb", 1e5, 1e6), (">1Mb same chr", 1e6, np.inf)]
out = []
for u in units:
    z = np.load(CACHE / f"{u}.npz", allow_pickle=True)
    Z = z["A_tr"].astype(np.float64); names = CPGS[z["cols"]]
    t = tab.reindex(names); chrom = t["chrom"].astype(str).to_numpy(); pos = t["pos"].to_numpy(np.float64)
    R = np.corrcoef(Z.T); np.fill_diagonal(R, np.nan)
    same = chrom[:, None] == chrom[None, :]; dist = np.abs(pos[:, None] - pos[None, :])
    iu = np.triu_indices(len(names), 1)
    r, s, dd = np.abs(R[iu]), same[iu], dist[iu]
    for lab, lo, hi in bins:
        m = s & (dd > lo if lo else dd >= 0) & (dd <= hi)
        out.append({"unit": u, "pairs": lab, "n": int(m.sum()), "mean|r|": r[m].mean(), "share|r|>=0.8": (r[m] >= .8).mean(),
                    "share|r|>=0.45": (r[m] >= .45).mean()})
    m = ~s
    out.append({"unit": u, "pairs": "other chr", "n": int(m.sum()), "mean|r|": r[m].mean(), "share|r|>=0.8": (r[m] >= .8).mean(),
                "share|r|>=0.45": (r[m] >= .45).mean()})
    ei = CorrelationGraph(0.45, 10).fit(torch.as_tensor(Z)).edge_index_.numpy()
    ei = ei[:, ei[0] < ei[1]]
    es, ed, er = same[ei[0], ei[1]], dist[ei[0], ei[1]], np.abs(R[ei[0], ei[1]])
    print(f"{u}: comethyl edges {ei.shape[1]}: within 1kb {np.mean(es & (ed <= 1e3)):.3f}, within 10kb {np.mean(es & (ed <= 1e4)):.3f}, "
          f"within 1Mb {np.mean(es & (ed <= 1e6)):.3f}, other chr {np.mean(~es):.3f}; edge |r| median {np.median(er):.2f}, "
          f"share >= 0.8 {np.mean(er >= .8):.2f}")
    A = csr_matrix(np.nan_to_num(np.abs(R)) >= 0.8)
    for thr in (0.8, 0.9):
        A = csr_matrix(np.nan_to_num(np.abs(R)) >= thr)
        k, lab = connected_components(A, directed=False)
        sizes = np.bincount(lab)
        print(f"   |r|>={thr}: CpGs with a near-copy {np.mean(sizes[lab] > 1):.3f}, clusters {k} (from 2000), biggest {sizes.max()}")
    near = same & (dist <= 1e3); A = csr_matrix(near & ~np.eye(len(names), dtype=bool))
    k, lab = connected_components(A, directed=False)
    print(f"   merge within 1 kb: {k} nodes left from 2000")
    coh = z["coh_tr"]; Zw = Z.copy()
    for c in np.unique(coh):
        Zw[coh == c] -= Zw[coh == c].mean(0)
    Rw = np.corrcoef(Zw.T)
    erw = np.abs(Rw[ei[0], ei[1]])
    print(f"   edge |r| with cohort means removed: median {np.median(erw):.2f}, share >= 0.8 {np.mean(erw >= .8):.2f}, "
          f"share >= 0.45 {np.mean(erw >= .45):.2f}")
    k, lab = connected_components(csr_matrix(np.abs(Rw) - np.eye(len(names)) >= 0.8), directed=False)
    print(f"   within-cohort |r|>=0.8: CpGs with a near-copy {np.mean(np.bincount(lab)[lab] > 1):.3f}, clusters {k}")
df = pd.DataFrame(out)
print(df.groupby("pairs", sort=False)[["n", "mean|r|", "share|r|>=0.8", "share|r|>=0.45"]].mean().round(3).to_string())
