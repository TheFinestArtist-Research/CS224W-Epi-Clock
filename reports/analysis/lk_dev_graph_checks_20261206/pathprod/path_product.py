"""Exploratory, dev-only: path-product features along the co-methylation graph (Leonardo's idea).

For a chain A - B - C in the graph, the clock gets the terms
    w_A * A  +  w_AB * A*sqrt(B)  +  w_AB2 * A*sqrt(B)*mean_C(C^(1/4))
on raw beta values. The 2-hop term shares one weight per edge (A, B), averaging C^(1/4) over B's
other neighbors C (one weight per path would give ~100k+ features for ~5k training rows).

Rows: inner-train / validation rows inside the outer-training studies of each ComputAgeBench LSO
fold (15 units = 3 split seeds x 5 folds). The outer test fold is never read.
Every arm: ElasticNet (GPU FISTA, l1_ratio 0.5, 20 alphas, tol 1e-3, max_iter 3000 as in
graph_ideas_zr/exp7) with cohort-grouped 5-fold inner CV on inner-train rows; extra features
standardized on inner-train rows; target = Horvath-transformed age.
Powers <pw>: root (B^0.5, C^0.25, Leonardo's first idea) and sq (B^2, C^4, his second idea).
Arms:
  enet              ElasticNet on the 2000 CpGs (z-scores)
  self_<pw>         + A*A^e1, A*A^e1*A^e2: the same curvature with no neighbors (control)
  path_<g>_<pw>     + per-edge 1-hop A*B^e1 and 2-hop A*B^e1*mean_C C^e2 on graph g (real, rewired)
  path_<g>_<pw>_r   same features, scaled after standardization by |r_AB| (1-hop) and
                    |r_AB| * mean|r_BC| (2-hop): weak edges and far hops get a larger penalty
  nbr_<g>_<pw>      one weight per CpG A (GNN-like): A * mean_B B^e1 and A * mean_B B^e1 M_B
  nbr_<g>_<pw>_r    same with r weights: rn = signed r / sum |r| per row instead of the mean
                    (the 2-hop sums include the walk back to A)
Control graph: degree-preserving rewiring; its edges get the real |r| values in shuffled order.
Usage: python path_product.py <repo> <cache_dir> <out.csv> [s0_f0,s1_f3,...]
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
from graphs import CorrelationGraph, rewire_degree_preserving
from splits import make_folds


def cv_splits(d, seed, fold, n=5):
    """Cohort-grouped inner CV on inner-train rows (same seeds as train_gnn / graph_ideas_zr)."""
    inner = make_folds("lso", d["coh_tr"], d["don_tr"], n, seed=3000 + 1000 * seed + fold)
    return [(np.flatnonzero(inner != k), np.flatnonzero(inner == k)) for k in range(n)]


def metrics(pred, age, coh):
    e = pred - age
    df = pd.DataFrame({"e": e, "c": coh})
    return {"pooled": float(np.mean(np.abs(e))),
            "cohort_mean": float(df.groupby("c")["e"].apply(lambda v: np.mean(np.abs(v))).mean())}


def standardize(tr, va):
    m, s = tr.mean(0), tr.std(0)
    s = np.where(s > 1e-8, s, 1.0)
    return (tr - m) / s, (va - m) / s


def weight_matrix(ei, r, p):
    """Dense p x p matrix of signed r on the edges (symmetric)."""
    W = np.zeros((p, p))
    W[ei[0], ei[1]] = r
    return W


def shuffled_r(ei_ctrl, ei_real, r_real, p, seed):
    """Give each undirected control edge a real r value, in shuffled order (symmetric)."""
    und_c = ei_ctrl[:, ei_ctrl[0] < ei_ctrl[1]]
    r_und = r_real[ei_real[0] < ei_real[1]]
    rng = np.random.default_rng(seed)
    vals = rng.permutation(r_und) if len(r_und) == und_c.shape[1] else rng.choice(r_und, und_c.shape[1])
    W = np.zeros((p, p))
    W[und_c[0], und_c[1]] = vals
    W[und_c[1], und_c[0]] = vals
    return W[ei_ctrl[0], ei_ctrl[1]]


def path_feats(R, ei, W, p, e1=0.5, e2=0.25):
    """Per directed edge A->B: F1 = A*B^e1, F2 = A*B^e1*mean_{C in N(B), C != A} C^e2
    (edges whose B has no other neighbor are dropped from F2), and the r scales of each column."""
    a, b = ei
    Q = R ** e2
    Adj = (W != 0).astype(np.float64)
    deg = Adj.sum(1)
    absW = np.abs(W)
    F1 = R[:, a] * R[:, b] ** e1
    ok = deg[b] > 1
    M2 = (Q @ Adj)[:, b[ok]] - Q[:, a[ok]]
    F2 = F1[:, ok] * M2 / (deg[b[ok]] - 1)
    s1 = absW[a, b]
    s2 = absW[a[ok], b[ok]] * (absW.sum(1)[b[ok]] - absW[a[ok], b[ok]]) / (deg[b[ok]] - 1)
    return F1, F2, s1, s2


def nbr_feats(R, W, e1=0.5, e2=0.25, use_r=True):
    """One column per CpG A: G1 = A * sum_B rn_AB B^e1, G2 = A * sum_B rn_AB B^e1 M_B,
    M_B = sum_C rn_BC C^e2. use_r: rn = signed r / row sum of |r|; else rn = 1 / degree (mean)."""
    if use_r:
        Wn = W / np.maximum(np.abs(W).sum(1, keepdims=True), 1e-12)
    else:
        Adj = (W != 0).astype(np.float64)
        Wn = Adj / np.maximum(Adj.sum(1, keepdims=True), 1.0)
    S = R ** e1
    M = (R ** e2) @ Wn.T
    G1 = R * (S @ Wn.T)
    G2 = R * ((S * M) @ Wn.T)
    return G1, G2


POWERS = {"root": (0.5, 0.25), "sq": (2.0, 4.0)}


rows = []
files = sorted(CACHE.glob("s*_f*.npz"))
if ONLY:
    files = [f for f in files if f.stem in ONLY]
for f in files:
    seed, fold = int(f.stem[1]), int(f.stem[4])
    t0 = time.time()
    z = np.load(f, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    Ztr, Zva = d["A_tr"].astype(np.float64), d["A_va"].astype(np.float64)
    Rtr = np.clip(Ztr * d["scale"] + d["center"], 0.0, 1.0)
    Rva = np.clip(Zva * d["scale"] + d["center"], 0.0, 1.0)
    p = Ztr.shape[1]
    y = horvath_transform(d["age_tr"], ADULT_AGE)
    sp = cv_splits(d, seed, fold)
    cg = CorrelationGraph(0.45, 10).fit(torch.as_tensor(Ztr))
    ei = cg.edge_index_.cpu().numpy()
    r_real = cg.edge_weight_.cpu().numpy().astype(np.float64)
    ei_rew = rewire_degree_preserving(cg.edge_index_.cpu(), p, seed=5000 + 1000 * seed + fold).cpu().numpy()
    r_rew = shuffled_r(ei_rew, ei, r_real, p, seed=7000 + 1000 * seed + fold)
    graphs = {"real": (ei, weight_matrix(ei, r_real, p)), "rewired": (ei_rew, weight_matrix(ei_rew, r_rew, p))}

    def fit_arm(arm, Xtr, Xva):
        """One arm at a time (float32 designs, freed after the fit) to keep RAM low."""
        t1 = time.time()
        en = ElasticNetCVGPU(l1_ratio=0.5, n_alphas=20, cv=sp, tol=1e-3, max_iter=3000,
                             device="cuda").fit(Xtr, y)
        pred = Xva.astype(np.float64) @ en.coef_ + en.intercept_
        nz = en.coef_ != 0
        rows.append({"seed": seed, "fold": fold, "arm": arm, "n_feat": Xtr.shape[1],
                     "n_nonzero": int(nz.sum()), "n_nonzero_extra": int(nz[p:].sum()),
                     "alpha": en.alpha_, "not_conv": en.n_not_converged_,
                     "sec": round(time.time() - t1, 1),
                     **metrics(horvath_inverse(pred, ADULT_AGE), d["age_va"], d["coh_va"])})
        print(f"  {arm}: {rows[-1]['pooled']:.3f} pooled, {rows[-1]['n_feat']} feat, "
              f"{rows[-1]['sec']} s", flush=True)
        torch.cuda.empty_cache()

    f32 = lambda *m: np.hstack(m).astype(np.float32)
    fit_arm("enet", Ztr.astype(np.float32), Zva.astype(np.float32))
    for pw, (e1, e2) in POWERS.items():
        # self control: A*A^e1 and A*A^e1*A^e2, no neighbors
        s_tr, s_va = standardize(np.hstack([Rtr ** (1 + e1), Rtr ** (1 + e1 + e2)]),
                                 np.hstack([Rva ** (1 + e1), Rva ** (1 + e1 + e2)]))
        fit_arm(f"self_{pw}", f32(Ztr, s_tr), f32(Zva, s_va))
        del s_tr, s_va
        for g, (e, W) in graphs.items():
            F1tr, F2tr, s1, s2 = path_feats(Rtr, e, W, p, e1, e2)
            F1va, F2va, _, _ = path_feats(Rva, e, W, p, e1, e2)
            F1tr, F1va = standardize(F1tr, F1va)
            F2tr, F2va = standardize(F2tr, F2va)
            fit_arm(f"path_{g}_{pw}", f32(Ztr, F1tr, F2tr), f32(Zva, F1va, F2va))
            fit_arm(f"path_{g}_{pw}_r", f32(Ztr, F1tr * s1, F2tr * s2), f32(Zva, F1va * s1, F2va * s2))
            del F1tr, F2tr, F1va, F2va
            for use_r in (False, True):
                G1tr, G2tr = nbr_feats(Rtr, W, e1, e2, use_r)
                G1va, G2va = nbr_feats(Rva, W, e1, e2, use_r)
                G1tr, G1va = standardize(G1tr, G1va)
                G2tr, G2va = standardize(G2tr, G2va)
                fit_arm(f"nbr_{g}_{pw}" + ("_r" if use_r else ""), f32(Ztr, G1tr, G2tr), f32(Zva, G1va, G2va))
                del G1tr, G2tr, G1va, G2va
    print(seed, fold, "directed edges:", e.shape[1], round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)

df = pd.DataFrame(rows)
print(df.groupby("arm")[["pooled", "cohort_mean", "n_nonzero_extra", "sec"]].mean().round(3))
