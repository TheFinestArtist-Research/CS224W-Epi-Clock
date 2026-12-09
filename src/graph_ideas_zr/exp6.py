"""Exploratory: a genomic-proximity graph that reaches CpGs outside the 2000 selected ones.

Validation rows only. For each selected CpG j (top 2000 by |r|, inner-train rows), its neighbours
are the common-set CpGs (180,335 measured in every study) on the same chromosome within +-W bp
(hg38, Zhou lab annotation via processed/cpg_gene_map.parquet). This graph uses positions, not
methylation data, so it carries outside information (Proposition 2 does not apply).
Feature r_j = mean over {j} and its neighbours of standardized values, each neighbour signed by
its inner-train correlation with j (a one-hop mean aggregation, as in an SGC layer).
Control: the same number of random CpGs from the whole common set (same degree, no proximity).
Arms: enet_raw, enet_region_W, enet_raw+region_W, enet_rand, enet_raw+rand; W in (500, 1500).
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import ElasticNetCV

REPO = Path(sys.argv[1]); CACHE = Path(sys.argv[2]); OUT = Path(sys.argv[3])
sys.path.insert(0, str(REPO / "src"))
from baseline_elasticnet import prepare_design
from config import ADULT_AGE, DATA_DIR
from data import horvath_inverse, horvath_transform
from splits import make_folds
from build_common_cpgs import load_common_matrix
exec(open(Path(__file__).with_name("common.py")).read())

X, cpgs, samples = load_common_matrix(mmap=False)
gm = pd.read_parquet(DATA_DIR / "processed" / "cpg_gene_map.parquet")
pos = gm.reindex(cpgs)
chrom = pos["chrom"].fillna("NA").to_numpy(); bp = pos["pos"].fillna(-1e12).to_numpy()
order = np.lexsort((bp, chrom))           # sorted by chromosome then position
rank = np.empty_like(order); rank[order] = np.arange(len(order))
chrom_s, bp_s = chrom[order], bp[order]


def window(j, W):
    """Common-set column indices within +-W bp of column j on its chromosome (j excluded)."""
    r = rank[j]; out = []
    for step in (-1, 1):
        q = r + step
        while 0 <= q < len(order) and chrom_s[q] == chrom_s[r] and abs(bp_s[q] - bp_s[r]) <= W:
            out.append(order[q]); q += step
    return out


rows = []
rng = np.random.default_rng(3)
for f in sorted(CACHE.glob("s*_f*.npz")):
    seed, fold = int(f.stem[1]), int(f.stem[4])
    t0 = time.time()
    z = np.load(f)
    o = np.sort(np.argsort(-z["absr"], kind="stable")[:K])
    cols = z["cols"][o]                     # top-2000 columns of X (inner-train screen)
    tr, va = z["tr"], z["va"]
    d = load(f)
    y = horvath_transform(d["age_tr"], ADULT_AGE)
    sp = cv_splits(d, seed, fold)
    feats = {"raw": (d["A_tr"], d["A_va"])}
    for W in (500, 1500):
        nbrs = [window(j, W) for j in cols]
        rnd = [list(rng.choice(X.shape[1], len(n), replace=False)) for n in nbrs]
        for nm, nb in ((f"region_{W}", nbrs), (f"rand_{W}", rnd)):
            uni = np.unique(np.concatenate([np.asarray(n, int) for n in nb] + [cols]))
            fill = np.nanmean(X[np.ix_(tr, uni)], axis=0)
            fill = np.where(np.isnan(fill), 0.5, fill)
            Utr, c, s = prepare_design(X, tr, uni, fill)
            Uva = prepare_design(X, va, uni, fill, c, s)[0]
            Utr, Uva = np.asarray(Utr), np.asarray(Uva)
            loc = {u: i for i, u in enumerate(uni)}
            Rtr, Rva = np.zeros((len(tr), K)), np.zeros((len(va), K))
            for i, (j, n) in enumerate(zip(cols, nb)):
                idx = [loc[j]] + [loc[q] for q in n]
                base = Utr[:, loc[j]]
                sg = np.sign(Utr[:, idx].T @ base); sg[sg == 0] = 1   # align signs with j (inner-train rows)
                Rtr[:, i] = Utr[:, idx] @ sg / len(idx); Rva[:, i] = Uva[:, idx] @ sg / len(idx)
            sd = Rtr.std(0) + 1e-12; mu = Rtr.mean(0)
            Rtr, Rva = (Rtr - mu) / sd, (Rva - mu) / sd
            feats[nm] = (Rtr, Rva)
            feats[f"raw+{nm}"] = (np.hstack([d["A_tr"], Rtr]), np.hstack([d["A_va"], Rva]))
        deg = np.array([len(n) for n in nbrs])
        print(f"  W={W}: neighbours per CpG median {np.median(deg)}, mean {deg.mean():.1f}, zero {np.mean(deg == 0):.2f}", flush=True)
    for nm, (Ftr, Fva) in feats.items():
        m = ElasticNetCV(l1_ratio=0.5, n_alphas=20, cv=sp, max_iter=3000, tol=1e-3, n_jobs=8).fit(Ftr, y)
        rows.append({"seed": seed, "fold": fold, "arm": f"enet_{nm}", "nnz": int((m.coef_ != 0).sum()),
                     **metrics(horvath_inverse(m.predict(Fva), ADULT_AGE), d["age_va"], d["coh_va"])})
    print(seed, fold, round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
df = pd.DataFrame(rows)
print(df.groupby("arm")[["pooled", "cohort_mean", "offset_abs", "within_mae", "nnz"]].mean().round(3))
