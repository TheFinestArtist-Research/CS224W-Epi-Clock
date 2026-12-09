"""Exploratory: combine the two non-graph levers that held up in exp4 (more CpGs, ElasticNet+MLP blend).

Validation rows only. Saves every validation prediction (years) to <OUT>_pred.csv.gz. Arms:
  enet2k, enet5k               ElasticNet on top 2000 / 5000 CpGs
  mlpS2k, mlpS5k               MLPClock on the support of enet2k / enet5k (mean of 3 inits)
  avg(enet2k,enet5k)           and the other fixed equal-weight averages listed in BLENDS
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import ElasticNetCV

REPO = Path(sys.argv[1]); CACHE = Path(sys.argv[2]); OUT = Path(sys.argv[3])
sys.path.insert(0, str(REPO / "src"))
from config import ADULT_AGE
from data import horvath_inverse, horvath_transform
from splits import make_folds
from gnn_models import MLPClock
exec(open(Path(__file__).with_name("common.py")).read())
src = open(Path(__file__).with_name("exp4.py")).read()
exec(src[src.index("def fit_mlp"):src.index("def knn_within")])
torch.set_num_threads(12)
BLENDS = [("enet2k", "enet5k"), ("enet2k", "mlpS2k"), ("enet5k", "mlpS5k"), ("enet5k", "mlpS2k"),
          ("enet2k", "enet5k", "mlpS2k"), ("enet2k", "enet5k", "mlpS2k", "mlpS5k")]

rows, preds = [], []
for f in sorted(CACHE.glob("s*_f*.npz")):
    seed, fold = int(f.stem[1]), int(f.stem[4])
    t0 = time.time()
    d = load(f)
    z = np.load(f)
    o5 = np.sort(np.argsort(-z["absr"], kind="stable")[:5000])
    A5tr, A5va = z["A_tr"][:, o5].astype(np.float64), z["A_va"][:, o5].astype(np.float64)
    y = horvath_transform(d["age_tr"], ADULT_AGE)
    sp = cv_splits(d, seed, fold)
    sel = np.zeros(len(y), bool); sel[sp[0][1]] = True
    P = {}
    for nm, (Tr, Va) in (("2k", (d["A_tr"], d["A_va"])), ("5k", (A5tr, A5va))):
        en = ElasticNetCV(l1_ratio=0.5, n_alphas=20, cv=sp, max_iter=3000, tol=1e-3, n_jobs=12).fit(Tr, y)
        P[f"enet{nm}"] = en.predict(Va)
        S = np.flatnonzero(en.coef_ != 0)
        P[f"mlpS{nm}"] = np.mean([fit_mlp(Tr[:, S], y, sel, Va[:, S], rep) for rep in range(3)], axis=0)
    for b in BLENDS:
        P["avg(" + ",".join(b) + ")"] = np.mean([P[k] for k in b], axis=0)
    for nm, pr in P.items():
        yrs = horvath_inverse(pr, ADULT_AGE)
        rows.append({"seed": seed, "fold": fold, "arm": nm, **metrics(yrs, d["age_va"], d["coh_va"])})
        preds.append(pd.DataFrame({"seed": seed, "fold": fold, "arm": nm, "sample": d["ids_va"],
                                   "cohort": d["coh_va"], "age": d["age_va"], "pred": yrs}))
    print(seed, fold, round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
pd.concat(preds).to_csv(str(OUT).replace(".csv", "_pred.csv.gz"), index=False)
print(pd.DataFrame(rows).groupby("arm")[["pooled", "cohort_mean"]].mean().round(3))
