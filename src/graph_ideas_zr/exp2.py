"""Exploratory arms that use information beyond the sample's own 2000 age CpGs.

Validation rows only. For each (seed, fold):
  enet              baseline (same alpha path as exp1)
  ruv_q             enet on [x, top-q PCs of 4000 age-unrelated 'control' CpGs] (per sample, inductive)
  cohort_within     transductive: deviation model on cohort-centred data + enet cohort mean
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import ElasticNet, ElasticNetCV

REPO = Path(sys.argv[1]); CACHE = Path(sys.argv[2]); OUT = Path(sys.argv[3])
sys.path.insert(0, str(REPO / "src"))
from config import ADULT_AGE
from data import horvath_inverse, horvath_transform
from splits import make_folds
exec(open(Path(__file__).with_name("common.py")).read())

rows = []
for f in sorted(CACHE.glob("s*_f*.npz")):
    seed, fold = int(f.stem[1]), int(f.stem[4])
    d = load(f)
    C = np.load(CACHE / f"ctrl_{f.name}")
    y = horvath_transform(d["age_tr"], ADULT_AGE)
    sp = cv_splits(d, seed, fold)
    t0 = time.time()
    en = ElasticNetCV(l1_ratio=0.5, n_alphas=20, cv=sp, max_iter=3000, tol=1e-3, n_jobs=8).fit(d["A_tr"], y)
    yv = en.predict(d["A_va"])
    rows.append({"seed": seed, "fold": fold, "arm": "enet",
                 **metrics(horvath_inverse(yv, ADULT_AGE), d["age_va"], d["coh_va"])})
    # RUV-style: PCs of control CpGs (fitted on inner-train rows), appended as features.
    Ctr, Cva = C["C_tr"].astype(np.float64), C["C_va"].astype(np.float64)
    U, S, Vt = np.linalg.svd(Ctr - Ctr.mean(0), full_matrices=False)
    for q in [5, 20, 50]:
        W = Vt[:q].T
        Ztr, Zva = (Ctr - Ctr.mean(0)) @ W, (Cva - Ctr.mean(0)) @ W
        sd = Ztr.std(0)
        Ftr, Fva = np.hstack([d["A_tr"], Ztr / sd]), np.hstack([d["A_va"], Zva / sd])
        m = ElasticNetCV(l1_ratio=0.5, n_alphas=20, cv=sp, max_iter=3000, tol=1e-3, n_jobs=8).fit(Ftr, y)
        rows.append({"seed": seed, "fold": fold, "arm": f"ruv_q{q}",
                     **metrics(horvath_inverse(m.predict(Fva), ADULT_AGE), d["age_va"], d["coh_va"])})
    # Cohort-transductive: within-cohort deviation model.
    Xc = d["A_tr"] - cohort_proj(d["A_tr"], d["coh_tr"])
    yc = y - cohort_proj(y[:, None], d["coh_tr"])[:, 0]
    mw = ElasticNetCV(l1_ratio=0.5, n_alphas=20, cv=sp, max_iter=3000, tol=1e-3, n_jobs=8,
                      fit_intercept=False).fit(Xc, yc)
    Xvc = d["A_va"] - cohort_proj(d["A_va"], d["coh_va"])
    base_mean = cohort_proj(yv[:, None], d["coh_va"])[:, 0]
    pw = base_mean + Xvc @ mw.coef_
    rows.append({"seed": seed, "fold": fold, "arm": "cohort_within",
                 **metrics(horvath_inverse(pw, ADULT_AGE), d["age_va"], d["coh_va"])})
    # enet's own deviations, for reference (same cohort mean): equals enet exactly in y-space.
    print(seed, fold, round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
df = pd.DataFrame(rows)
print(df.groupby("arm")[["pooled", "cohort_mean", "offset_abs", "within_mae", "bias"]].mean().round(3))
