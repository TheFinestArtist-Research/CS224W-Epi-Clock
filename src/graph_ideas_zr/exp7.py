"""Exploratory follow-up of exp4: what makes the co-methylation-smoothed MLP (SGC+MLP) work?

Validation rows only. Graph = pilot co-methylation graph on inner-train rows (|r| >= 0.45, 10
partners). Smoothing operator: x~ = (x + mean_nbr x)/2, applied `hops` times. Arms (3 inits each):
  mlpS             MLP on ElasticNet's support S, raw values            (no graph)
  sgcS_<g>_h<k>    MLP on S after k-hop smoothing on graph g            g in real, rewired, er
  sgcAll_real_h1   MLP on all 2000 smoothed CpGs
  enetSm_<g>       ElasticNet on all 2000 smoothed CpGs (linear version of the same idea)
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import ElasticNetCV

REPO = Path(sys.argv[1]); CACHE = Path(sys.argv[2]); OUT = Path(sys.argv[3])
sys.path.insert(0, str(REPO / "src"))
from config import ADULT_AGE
from data import horvath_inverse, horvath_transform
from graphs import CorrelationGraph, random_graph_like, rewire_degree_preserving
from splits import make_folds
from gnn_models import MLPClock
exec(open(Path(__file__).with_name("common.py")).read())
src = open(Path(__file__).with_name("exp4.py")).read()
exec(src[src.index("def smooth"):src.index("def knn_within")])   # smooth() and fit_mlp() from exp4
torch.set_num_threads(8)

rows = []
for f in sorted(CACHE.glob("s*_f*.npz")):
    seed, fold = int(f.stem[1]), int(f.stem[4])
    t0 = time.time()
    d = load(f)
    y = horvath_transform(d["age_tr"], ADULT_AGE)
    sp = cv_splits(d, seed, fold)
    sel = np.zeros(len(y), bool); sel[sp[0][1]] = True
    P = {}
    en = ElasticNetCV(l1_ratio=0.5, n_alphas=20, cv=sp, max_iter=3000, tol=1e-3, n_jobs=8).fit(d["A_tr"], y)
    P["enet"] = en.predict(d["A_va"])
    S = np.flatnonzero(en.coef_ != 0)
    p = d["A_tr"].shape[1]
    ei = CorrelationGraph(0.45, 10).fit(torch.as_tensor(d["A_tr"])).edge_index_
    n_und = int(ei.shape[1] // 2)
    graphs = {"real": ei, "rewired": rewire_degree_preserving(ei, p, seed=5000 + 1000 * seed + fold),
              "er": random_graph_like(ei, p, seed=6000 + 1000 * seed + fold)}
    feats = {"mlpS": (d["A_tr"][:, S], d["A_va"][:, S])}
    for g, e in graphs.items():
        Tr, Va = d["A_tr"], d["A_va"]
        for h in (1, 2):
            Tr, Va = smooth(Tr, e), smooth(Va, e)
            feats[f"sgcS_{g}_h{h}"] = (Tr[:, S], Va[:, S])
            if h == 1:
                if g == "real":
                    feats["sgcAll_real_h1"] = (Tr, Va)
                P[f"enetSm_{g}"] = ElasticNetCV(l1_ratio=0.5, n_alphas=20, cv=sp, max_iter=3000, tol=1e-3,
                                                n_jobs=8).fit(Tr, y).predict(Va)
    for nm, (Ftr, Fva) in feats.items():
        P[nm] = np.mean([fit_mlp(Ftr, y, sel, Fva, rep) for rep in range(3)], axis=0)
        P[f"blend_{nm}"] = 0.5 * P["enet"] + 0.5 * P[nm]
    for nm, pr in P.items():
        rows.append({"seed": seed, "fold": fold, "arm": nm, "n_support": len(S),
                     **metrics(horvath_inverse(pr, ADULT_AGE), d["age_va"], d["coh_va"])})
    print(seed, fold, round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
df = pd.DataFrame(rows)
print(df.groupby("arm")[["pooled", "cohort_mean", "offset_abs", "within_mae"]].mean().round(3))
