"""Exploratory: where does the LSO validation error come from, and what reduces it?

Validation rows only (whole held-out cohorts inside the training studies). Arms:
  enet            ElasticNet on top-2000 CpGs (alpha by cohort-grouped CV)
  decomposition   per-cohort mean signed error (offset) vs within-cohort error
  anchor_g        anchor regression with cohort as anchor, gamma grid
  cohort_tx       transductive: within-cohort deviations model + cohort-level model
"""
import sys, glob, time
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
    y = horvath_transform(d["age_tr"], ADULT_AGE)
    sp = cv_splits(d, seed, fold)
    t0 = time.time()
    en = ElasticNetCV(l1_ratio=0.5, n_alphas=20, cv=sp, max_iter=3000, tol=1e-3, n_jobs=8).fit(d["A_tr"], y)
    alpha = en.alpha_
    p = horvath_inverse(en.predict(d["A_va"]), ADULT_AGE)
    rows.append({"seed": seed, "fold": fold, "arm": "enet", **metrics(p, d["age_va"], d["coh_va"])})
    # Anchor regression (Rothenhaeusler et al. 2021): transform by (I - Pi) + sqrt(g) Pi.
    PX, Py = cohort_proj(d["A_tr"], d["coh_tr"]), cohort_proj(y[:, None], d["coh_tr"])[:, 0]
    for g in [0.0, 0.25, 0.5, 2.0, 5.0, 20.0]:
        s = np.sqrt(g)
        Xa = d["A_tr"] - PX + s * PX
        ya = y - Py + s * Py
        m = ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=3000, tol=1e-3).fit(Xa, ya)
        # Intercept: with g=0 the cohort means are gone, so recentre on the training mean.
        b = y.mean() - d["A_tr"].mean(0) @ m.coef_
        p = horvath_inverse(d["A_va"] @ m.coef_ + b, ADULT_AGE)
        rows.append({"seed": seed, "fold": fold, "arm": f"anchor_g{g}", **metrics(p, d["age_va"], d["coh_va"])})
    print(seed, fold, round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
df = pd.DataFrame(rows)
print(df.groupby("arm")[["pooled", "cohort_mean", "offset_abs", "within_mae", "bias"]].mean().round(3))
