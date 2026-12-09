"""Exploratory, dev-only, item 0: is the path-product gain just 'more information'?

Plain ElasticNet on the top K CpGs by inner-train |r| with age, K = 2000, 4000, 8000, 16000
(nested: top K of the 16000 cache, same eligibility rule as top_k). Same 15 dev units, rows,
inner CV and ElasticNetCVGPU settings as path_product.py (l1 0.5, 20 alphas, tol 1e-3,
max_iter 3000). K = 2000 must reproduce the enet arm of full.csv.
Usage: python more_cpgs.py <repo> <cache16k> <out.csv> [s0_f0,...]
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

REPO = Path(sys.argv[1]); CACHE = Path(sys.argv[2]); OUT = Path(sys.argv[3])
ONLY = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
sys.path.insert(0, str(REPO / "src"))
from config import ADULT_AGE
from data import horvath_inverse, horvath_transform
from enet_gpu import ElasticNetCVGPU
from splits import make_folds


def metrics(pred, age, coh):
    e = pred - age
    df = pd.DataFrame({"e": e, "c": coh})
    return {"pooled": float(np.mean(np.abs(e))),
            "cohort_mean": float(df.groupby("c")["e"].apply(lambda v: np.mean(np.abs(v))).mean())}


rows = []
files = sorted(CACHE.glob("s*_f*.npz"))
if ONLY:
    files = [f for f in files if f.stem in ONLY]
for f in files:
    seed, fold = int(f.stem[1]), int(f.stem[4])
    z = np.load(f, allow_pickle=True)
    d = {k: z[k] for k in ("A_tr", "A_va", "absr", "age_tr", "age_va", "coh_tr", "coh_va", "don_tr")}
    inner = make_folds("lso", d["coh_tr"], d["don_tr"], 5, seed=3000 + 1000 * seed + fold)
    sp = [(np.flatnonzero(inner != k), np.flatnonzero(inner == k)) for k in range(5)]
    y = horvath_transform(d["age_tr"], ADULT_AGE)
    rank = np.argsort(-d["absr"], kind="stable")
    for K in (2000, 4000, 8000, 16000):
        cols = np.sort(rank[:K])
        t1 = time.time()
        en = ElasticNetCVGPU(l1_ratio=0.5, n_alphas=20, cv=sp, tol=1e-3, max_iter=3000,
                             device="cuda").fit(d["A_tr"][:, cols], y)
        pred = d["A_va"][:, cols].astype(np.float64) @ en.coef_ + en.intercept_
        rows.append({"seed": seed, "fold": fold, "arm": f"enet_k{K}", "n_feat": K,
                     "n_nonzero": int((en.coef_ != 0).sum()), "alpha": en.alpha_,
                     "not_conv": en.n_not_converged_, "sec": round(time.time() - t1, 1),
                     **metrics(horvath_inverse(pred, ADULT_AGE), d["age_va"], d["coh_va"])})
        print(f"s{seed}_f{fold} enet_k{K}: {rows[-1]['pooled']:.3f} pooled, {rows[-1]['cohort_mean']:.3f} cm, "
              f"{rows[-1]['n_nonzero']} nz, {rows[-1]['sec']} s", flush=True)
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(OUT, index=False)

print(pd.DataFrame(rows).groupby("arm")[["pooled", "cohort_mean", "n_nonzero", "sec"]].mean().round(3))
