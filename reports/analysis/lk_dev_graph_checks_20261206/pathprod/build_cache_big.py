"""Dev-only cache with top-K CpGs (item 0: more raw CpGs) for the path-product check
(same rows as src/graph_ideas_zr/build_cache.py).

Per (seed 0-2, outer fold 0-4) of the ComputAgeBench LSO folds: inner-train / validation rows
inside the outer-training studies (validation = group 0 of make_folds(lso, ..., 6,
seed=2000+1000*seed+fold), as in train_gnn.run_fold). The outer test fold is never read.
Top 2000 CpGs by inner-train |r|; mean-imputed and standardized on inner-train rows.
Also stores center/scale so the raw (imputed) beta values can be rebuilt: raw = A*scale + center.
Usage: python build_cache_big.py <repo> <cache_dir> [K]
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(sys.argv[1]); OUT = Path(sys.argv[2])
sys.path.insert(0, str(REPO / "src"))
from baseline_elasticnet import nested_feature_stats, prepare_design, top_k
from config import ADULT_AGE, RESULTS_DIR
from data import donor_ids, horvath_transform, study_groups
from splits import make_folds
from build_common_cpgs import load_common_matrix

OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
X, cpgs, samples = load_common_matrix(mmap=False)
print("loaded", X.shape, round(time.time() - t0), "s", flush=True)
folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
assert list(folds.index) == list(samples.index)
age = samples["Age"].to_numpy(np.float64)
cohorts, donors = study_groups(samples), donor_ids(samples)
K = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
for seed in [0, 1, 2]:
    fid = folds[f"lso_s{seed}"].to_numpy()
    for fold in range(5):
        f = OUT / f"s{seed}_f{fold}.npz"
        if f.exists():
            continue
        tr_all = np.flatnonzero(fid != fold)  # outer test fold never touched
        hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
        tr, va = tr_all[hold != 0], tr_all[hold == 0]
        y_tr = horvath_transform(age[tr], ADULT_AGE)
        miss, mean, corr = nested_feature_stats(X, tr, y_tr, np.arange(len(tr)) % 2, device="cuda")
        cols = top_k(miss[-1], corr[-1], K, 0.10)
        A_tr, c, s = prepare_design(X, tr, cols, mean[cols])
        A_va = prepare_design(X, va, cols, mean[cols], c, s)[0]
        np.savez(f, A_tr=np.asarray(A_tr, np.float32), A_va=np.asarray(A_va, np.float32),
                 center=np.asarray(c, np.float64), scale=np.asarray(s, np.float64),
                 absr=np.abs(corr[-1][cols]), cols=cols, tr=tr, va=va,
                 age_tr=age[tr], age_va=age[va], coh_tr=cohorts[tr], coh_va=cohorts[va],
                 don_tr=donors[tr])
        print(seed, fold, len(tr), len(va), len(np.unique(cohorts[va])), round(time.time() - t0), "s",
              flush=True)
print("done", round(time.time() - t0), "s")
