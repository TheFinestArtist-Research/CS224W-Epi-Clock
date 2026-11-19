"""Exploratory: GNN on a SAMPLE graph (population graph) stacked on ElasticNet.

Validation rows only. Nodes are samples. Edges only inside a cohort (a new cohort is a new graph
component, built from its own unlabelled samples). Input per node: PCA-q of the 2000 CpGs (fit on
inner-train rows) and the out-of-fold ElasticNet prediction. Target: the ElasticNet residual.
Output: ElasticNet + correction.

Graph arms (same model, same seed):
  knn     k nearest samples inside the cohort (cosine on the PCA features)
  full    every other sample of the cohort (mean aggregation = cohort mean)
  randin  random neighbours inside the cohort, same degree as knn
  cross   random neighbours from ANY cohort in the same split (no cohort context)
  none    no edges (an MLP on the same input)
Layer: h' = W_s h + W_d (h - mean_N h) + W_m mean_N h   (difference + mean channels).
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import ElasticNet, ElasticNetCV

REPO = Path(sys.argv[1]); CACHE = Path(sys.argv[2]); OUT = Path(sys.argv[3])
import os
SEEDS_MODEL = [int(v) for v in os.environ.get("REPS","0 1 2").split()]
ARMS = os.environ.get("ARMS","knn full randin cross none").split()
ONLY = os.environ.get("ONLY")
sys.path.insert(0, str(REPO / "src"))
from config import ADULT_AGE
from data import horvath_inverse, horvath_transform
from splits import make_folds
exec(open(Path(__file__).with_name("common.py")).read())
torch.set_num_threads(8)
Q, KNN, HID = 32, 10, 64
EPOCHS = int(os.environ.get("EPOCHS", "300"))


def build_edges(Z, groups, kind, rng):
    """Directed edges j->i (rows: src, dst) for one split; neighbours only inside a cohort."""
    if kind == "full":                       # complete graph inside each cohort, stored as group ids
        return ("groups", torch.as_tensor(np.unique(groups, return_inverse=True)[1], dtype=torch.long))
    src, dst = [], []
    idx_all = np.arange(len(Z))
    for c in np.unique(groups):
        r = np.flatnonzero(groups == c)
        n = len(r)
        if n < 2 or kind == "none":
            continue
        k = min(KNN, n - 1)
        if kind == "knn":
            Zn = Z[r] / np.linalg.norm(Z[r], axis=1, keepdims=True)
            S = Zn @ Zn.T
            np.fill_diagonal(S, -np.inf)
            nb = np.argsort(-S, axis=1)[:, :k]
        elif kind == "randin":
            nb = np.stack([rng.choice(np.delete(np.arange(n), i), k, replace=False) for i in range(n)])
        elif kind == "cross":
            nb = None
        if kind == "cross":
            s = np.stack([rng.choice(np.delete(idx_all, i), k, replace=False) for i in r]).ravel()
        else:
            s = r[nb].ravel()
        src.append(s); dst.append(np.repeat(r, k))
    if not src:
        return torch.zeros(2, 0, dtype=torch.long)
    return torch.as_tensor(np.vstack([np.concatenate(src), np.concatenate(dst)]), dtype=torch.long)


def neigh_mean(h, ei, n):
    """Mean of incoming neighbour states (zeros where a node has none)."""
    if isinstance(ei, tuple):                # cohort mean without the node itself
        g = ei[1]; G = int(g.max()) + 1
        tot = torch.zeros(G, h.shape[1], dtype=h.dtype).index_add_(0, g, h)
        cnt = torch.bincount(g, minlength=G).to(h.dtype)[:, None]
        nc = cnt[g]
        return (tot[g] - h) / (nc - 1).clamp_min(1), (nc > 1).to(h.dtype)
    if ei.shape[1] == 0:
        return torch.zeros_like(h), torch.zeros(n, 1)
    out = torch.zeros_like(h).index_add_(0, ei[1], h[ei[0]])
    deg = torch.bincount(ei[1], minlength=n).clamp_min(1).to(h.dtype)[:, None]
    has = (torch.bincount(ei[1], minlength=n) > 0).to(h.dtype)[:, None]
    return out / deg, has


class SampleGNN(torch.nn.Module):
    """Two difference/mean message-passing layers and a linear head (output starts at zero)."""

    def __init__(self, d_in, hid=HID, layers=2, dropout=0.2):
        super().__init__()
        self.inp = torch.nn.Linear(d_in, hid)
        self.ws = torch.nn.ModuleList([torch.nn.Linear(hid, hid) for _ in range(layers)])
        self.wd = torch.nn.ModuleList([torch.nn.Linear(hid, hid, bias=False) for _ in range(layers)])
        self.wm = torch.nn.ModuleList([torch.nn.Linear(hid, hid, bias=False) for _ in range(layers)])
        self.out = torch.nn.Linear(hid, 1)
        torch.nn.init.zeros_(self.out.weight); torch.nn.init.zeros_(self.out.bias)
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x, ei):
        h = torch.relu(self.inp(x))
        for ws, wd, wm in zip(self.ws, self.wd, self.wm):
            m, has = neigh_mean(h, ei, len(h))
            h = h + self.drop(torch.relu(ws(h) + has * (wd(h - m) + wm(m))))
        return self.out(h)[:, 0]


def train_predict(Ftr, rtr, ei_tr, sel_mask, Fva, ei_va, seed, lr=1e-3, wd=1e-3):
    """Train on nodes ~sel_mask, choose the epoch on nodes sel_mask (held-out training cohorts)."""
    torch.manual_seed(seed)
    model = SampleGNN(Ftr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    fit = torch.as_tensor(~sel_mask); sel = torch.as_tensor(sel_mask)
    # Epoch -1 = no correction (the head starts at zero), so the stack may fall back to ElasticNet.
    best, best_ep = (rtr[sel]).abs().mean().item(), -1
    best_state = {k: t.clone() for k, t in model.state_dict().items()}
    for ep in range(EPOCHS):
        model.train(); opt.zero_grad()
        loss = ((model(Ftr, ei_tr)[fit] - rtr[fit]) ** 2).mean()
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = ((model(Ftr, ei_tr)[sel] - rtr[sel]).abs()).mean().item()
        if v < best:
            best, best_ep = v, ep
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        return model(Fva, ei_va).numpy(), best_ep


rows = []
for f in sorted(CACHE.glob("s*_f*.npz")):
    seed, fold = int(f.stem[1]), int(f.stem[4])
    if ONLY and f.stem not in ONLY.split():
        continue
    d = load(f)
    y = horvath_transform(d["age_tr"], ADULT_AGE)
    sp = cv_splits(d, seed, fold)
    t0 = time.time()
    en = ElasticNetCV(l1_ratio=0.5, n_alphas=20, cv=sp, max_iter=3000, tol=1e-3, n_jobs=8).fit(d["A_tr"], y)
    yv = en.predict(d["A_va"])
    print("enet", round(time.time()-t0), flush=True)
    oof = np.empty_like(y)
    for a, b in sp:
        oof[b] = ElasticNet(alpha=en.alpha_, l1_ratio=0.5, max_iter=3000, tol=1e-3).fit(d["A_tr"][a], y[a]).predict(d["A_tr"][b])
    rows.append({"seed": seed, "fold": fold, "arm": "enet", "rep": 0,
                 **metrics(horvath_inverse(yv, ADULT_AGE), d["age_va"], d["coh_va"])})
    mu = d["A_tr"].mean(0)
    _, _, Vt = np.linalg.svd(d["A_tr"] - mu, full_matrices=False)
    P = Vt[:Q].T
    Ztr, Zva = (d["A_tr"] - mu) @ P, (d["A_va"] - mu) @ P
    sd = Ztr.std(0); Ztr, Zva = Ztr / sd, Zva / sd
    ys, ym = y.std(), y.mean()
    Ftr = torch.tensor(np.hstack([Ztr, ((oof - ym) / ys)[:, None]]), dtype=torch.float32)
    Fva = torch.tensor(np.hstack([Zva, ((yv - ym) / ys)[:, None]]), dtype=torch.float32)
    rtr = torch.tensor((y - oof) / ys, dtype=torch.float32)
    sel_mask = np.zeros(len(y), bool); sel_mask[sp[0][1]] = True     # one inner cohort group picks the epoch
    for kind in ARMS:
        for rep in SEEDS_MODEL:
            rng = np.random.default_rng(100 * rep + 7)
            ei_tr = build_edges(Ztr, d["coh_tr"], kind, rng)
            ei_va = build_edges(Zva, d["coh_va"], kind, rng)
            t1 = time.time()
            corr, ep = train_predict(Ftr, rtr, ei_tr, sel_mask, Fva, ei_va, seed=rep)
            p = horvath_inverse(yv + corr * ys, ADULT_AGE)
            rows.append({"seed": seed, "fold": fold, "arm": f"gnn_{kind}", "rep": rep, "epoch": ep,
                         **metrics(p, d["age_va"], d["coh_va"])})
            print(kind, rep, ep, round(time.time()-t1), "s", flush=True)
    print(seed, fold, round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
df = pd.DataFrame(rows)
print(df.groupby("arm")[["pooled", "cohort_mean", "offset_abs", "within_mae", "bias"]].mean().round(3))
