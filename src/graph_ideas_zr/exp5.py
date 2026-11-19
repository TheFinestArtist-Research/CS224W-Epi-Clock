"""Is the clock's weight vector smoother on the real co-methylation graph than on rewired copies?

A graph prior (Graph-EN penalty w^T L w, or a linear GNN filter) can only help a linear clock if
the target weight vector is smooth on that graph. For each (seed, fold), on inner-train rows only:
fit Ridge (dense) and ElasticNet (sparse) weights on the 2000 CpGs, build the pilot co-methylation
graph (|r| >= 0.45, max 10 partners) and 20 degree-preserving rewirings, and compare the normalised
Dirichlet energy  R(w) = sum_{(i,j) in E} (w_i - w_j)^2 / sum_i deg_i w_i^2.
Also: the same for the direction of the age-correlation vector r (marginal signal).
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import ElasticNetCV, RidgeCV

REPO = Path(sys.argv[1]); CACHE = Path(sys.argv[2]); OUT = Path(sys.argv[3])
sys.path.insert(0, str(REPO / "src"))
from config import ADULT_AGE
from data import horvath_transform
from graphs import CorrelationGraph, rewire_degree_preserving
from splits import make_folds
exec(open(Path(__file__).with_name("common.py")).read())


def energy(w, ei):
    """Normalised Dirichlet energy of w on an undirected edge list (both directions listed)."""
    s, t = ei[0].numpy(), ei[1].numpy()
    deg = np.bincount(t, minlength=len(w))
    return float(((w[s] - w[t]) ** 2).sum() / max((deg * w ** 2).sum(), 1e-300))


rows = []
for f in sorted(CACHE.glob("s*_f*.npz")):
    seed, fold = int(f.stem[1]), int(f.stem[4])
    d = load(f)
    y = horvath_transform(d["age_tr"], ADULT_AGE)
    sp = cv_splits(d, seed, fold)
    A = torch.as_tensor(d["A_tr"])
    ei = CorrelationGraph(0.45, 10).fit(A).edge_index_
    en = ElasticNetCV(l1_ratio=0.5, n_alphas=20, cv=sp, max_iter=3000, tol=1e-3, n_jobs=8).fit(d["A_tr"], y)
    rg = RidgeCV(alphas=np.logspace(0, 5, 11), cv=sp).fit(d["A_tr"], y)
    yc = (y - y.mean()) / y.std()
    r = d["A_tr"].T @ yc / len(y)                       # marginal correlation with age (scaled x)
    vecs = {"enet": en.coef_, "ridge": rg.coef_, "corr": r}
    rew = [rewire_degree_preserving(ei, A.shape[1], seed=9000 + 100 * j + 10 * seed + fold) for j in range(20)]
    for name, w in vecs.items():
        e_real = energy(w, ei)
        e_rew = np.array([energy(w, g) for g in rew])
        rows.append({"seed": seed, "fold": fold, "vector": name, "n_edges": int(ei.shape[1] // 2),
                     "energy_real": e_real, "energy_rew_mean": e_rew.mean(), "energy_rew_sd": e_rew.std(),
                     "z": (e_real - e_rew.mean()) / e_rew.std(), "frac_rew_below_real": float((e_rew < e_real).mean())})
    print(seed, fold, flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
df = pd.DataFrame(rows)
print(df.groupby("vector")[["energy_real", "energy_rew_mean", "z", "frac_rew_below_real"]].mean().round(3))
