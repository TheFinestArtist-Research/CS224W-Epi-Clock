"""Helpers shared by the exp*.py scripts (they load this file with exec; it is not a module).

The cache files are written by build_cache.py in this session's own scratch folder, so
``allow_pickle`` only reads our own object arrays (cohort and sample labels).
"""
K = 2000


def load(f):
    """One cached fold, with the top-K CpGs (by inner-train |r|) as float64 A_tr / A_va."""
    z = np.load(f, allow_pickle=True)
    o = np.argsort(-z["absr"], kind="stable")[:K]
    o = np.sort(o)
    d = {k: z[k] for k in z.files}
    d["A_tr"], d["A_va"] = z["A_tr"][:, o].astype(np.float64), z["A_va"][:, o].astype(np.float64)
    return d


def cv_splits(d, seed, fold, n=5):
    """Cohort-grouped inner CV splits on inner-train rows (same seeds as train_gnn.prepare_fold)."""
    inner = make_folds("lso", d["coh_tr"], d["don_tr"], n, seed=3000 + 1000 * seed + fold)
    return [(np.flatnonzero(inner != k), np.flatnonzero(inner == k)) for k in range(n)]


def cohort_proj(M, g):
    """Replace each row by its cohort mean (Pi_A M)."""
    out = np.empty_like(M)
    for c in np.unique(g):
        r = g == c
        out[r] = M[r].mean(0)
    return out


def metrics(pred, age, coh):
    """Pooled MAE, cohort-mean MAE, mean |cohort offset|, MAE after removing each cohort's offset, bias."""
    e = pred - age
    df = pd.DataFrame({"e": e, "c": coh})
    per = df.groupby("c")["e"]
    off = per.transform("mean").to_numpy()
    return {"pooled": np.mean(np.abs(e)), "cohort_mean": per.apply(lambda v: np.mean(np.abs(v))).mean(),
            "offset_abs": np.mean(np.abs(off)), "within_mae": np.mean(np.abs(e - off)),
            "bias": np.mean(e)}


