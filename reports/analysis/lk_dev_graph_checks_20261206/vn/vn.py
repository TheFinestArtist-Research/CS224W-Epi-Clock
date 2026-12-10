"""Exploratory, dev-only: does a virtual node (VN) help the GCN clock?

Same 15 dev units as pathprod/ (3 split seeds x 5 ComputAgeBench LSO folds), same cached top-2000
CpGs (standardized and mean-imputed on inner-train rows), same co-methylation graph
CorrelationGraph(0.45, 10) on inner-train rows and the same rewired control (seed 5000 + ...).
The outer test fold is never read.

Rows. Inner-train rows are split by study cohort: inner LSO fold 0 (make_folds seed
3000 + 1000 seed + fold, as the ElasticNet inner CV) = early-stopping rows, the rest = fit rows.
Every arm picks its epoch on the early-stopping rows and is scored on the validation rows (A_va),
which no arm sees during training or epoch choice. "oracle_*" = lowest validation MAE within the
early-stopped run (optimistic; trained on fewer rows than train_gnn.py, so not its val_mae).
GNN arms train on about 80% of inner-train rows; the ElasticNet "enet" arm of pathprod/ uses all of
them (alpha by 5-fold CV), so "skip" is the same-rows linear reference. The graph is built on all
inner-train rows (fit + early-stopping rows, X only), as in pathprod/.

Model = GNNClock (src/gnn_models.py, GCN, hidden 32, 2 layers, dropout 0.2) plus an optional VN
(OGB-like, Hu et al. 2020: LayerNorm or BatchNorm in the VN MLP, mean or attention pool of the
post-layer node states, no dropout on the VN path): a per-sample state g (start: learned vector vn0). Before each layer
g is added to every node state; after each layer g <- g + MLP(mean over nodes of h).
VN parts are created after the base model, so the shared weights start the same in every arm.
Readouts: "node" = the GNNClock node-specific readout + linear skip (VN MLP last layers start at 0,
so the model starts as the base GNN); "vn" = Linear(final g) + linear skip (head starts at 0,
the node readout is not used); "skip" = linear skip only (a linear clock trained the same way).
Training as train_gnn.fit_nn: AdamW lr 1e-3, wd 1e-4, batch 128, MSE on standardized transformed
age, grad clip 1.0, up to 150 epochs, patience 20, epoch -1 allowed. Same torch seed for all arms.
Usage: python vn.py <repo> <cache> <out.csv> [s0_f0,...] [arm,...]
"""
import copy, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn

REPO = Path(sys.argv[1]); CACHE = Path(sys.argv[2]); OUT = Path(sys.argv[3])
ONLY = set(sys.argv[4].split(",")) if len(sys.argv) > 4 and sys.argv[4] else None
ARMS_ONLY = set(sys.argv[5].split(",")) if len(sys.argv) > 5 else None
sys.path.insert(0, str(REPO / "src"))
from config import ADULT_AGE
from data import horvath_inverse, horvath_transform
from gnn_models import GNNClock
from graphs import CorrelationGraph, rewire_degree_preserving
from splits import make_folds

DEV = "cuda"
EPOCHS, PATIENCE, BATCH, LR, WD = 150, 20, 128, 1e-3, 1e-4

# arm -> (graph, use_vn, readout[, vn_norm, pool]); vn_norm "ln" (LayerNorm) or "bn" (BatchNorm1d, as
# OGB); pool "mean" or "att" (softmax attention over nodes, gate starts at 0 = mean pool).
# Arms added after the first run (review follow-ups): vnbn_*, vnattread_*.
ARMS = {
    "skip": ("none", False, "skip"),
    "gcn_none": ("none", False, "node"),
    "gcn_real": ("real", False, "node"),
    "gcn_rew": ("rew", False, "node"),
    "vn_none": ("none", True, "node"),
    "vn_real": ("real", True, "node"),
    "vn_rew": ("rew", True, "node"),
    "vnread_none": ("none", True, "vn"),
    "vnread_real": ("real", True, "vn"),
    "vnread_rew": ("rew", True, "vn"),
    "vnbn_none": ("none", True, "node", "bn"),
    "vnbn_real": ("real", True, "node", "bn"),
    "vnbn_rew": ("rew", True, "node", "bn"),
    "vnattread_none": ("none", True, "vn", "ln", "att"),
    "vnattread_real": ("real", True, "vn", "ln", "att"),
    "vnattread_rew": ("rew", True, "vn", "ln", "att"),
}


class VNClock(GNNClock):
    def __init__(self, n, hidden=32, num_layers=2, dropout=0.2, vn=False, readout="node",
                 vn_norm="ln", pool="mean"):
        super().__init__(n, "gcn", hidden, num_layers, dropout)   # same RNG draws as GNNClock
        self.use_vn, self.mode, self.pool = vn, readout, pool
        if vn:
            self.vn0 = nn.Parameter(torch.zeros(hidden))
            Norm = nn.LayerNorm if vn_norm == "ln" else nn.BatchNorm1d
            self.vn_mlps = nn.ModuleList(
                nn.Sequential(nn.Linear(hidden, hidden), Norm(hidden), nn.ReLU(),
                              nn.Linear(hidden, hidden)) for _ in range(num_layers))
            if readout == "node":       # start as the base GNN (g stays 0 until trained)
                for m in self.vn_mlps:
                    nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
            else:                       # VN readout: head starts at 0 (output = skip at start)
                self.vn_head = nn.Linear(hidden, 1)
                nn.init.zeros_(self.vn_head.weight); nn.init.zeros_(self.vn_head.bias)
            if pool == "att":           # one gate per layer; starts at 0 = mean pooling
                self.gates = nn.ModuleList(nn.Linear(hidden, 1) for _ in range(num_layers))
                for m in self.gates:
                    nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def pooled(self, h, layer):
        if self.pool == "mean":
            return h.mean(dim=1)
        a = torch.softmax(self.gates[layer](h).squeeze(-1), dim=1)     # [B, N]
        return (a.unsqueeze(-1) * h).sum(dim=1)

    def forward(self, x, edge_index, edge_type=None):
        lin = self.skip(x).squeeze(-1)
        if self.mode == "skip":
            return lin
        h = x.unsqueeze(-1) * self.value_proj + self.node_emb           # [B, N, H]
        g = self.vn0.expand(len(x), -1) if self.use_vn else None        # [B, H]
        for layer, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if self.use_vn:
                h = h + g[:, None, :]
            h = h + self.dropout(torch.relu(norm(self._message_pass(conv, h, edge_index, None))))
            if self.use_vn and (self.mode == "vn" or layer < len(self.convs) - 1):
                g = g + self.vn_mlps[layer](self.pooled(h, layer))
        if self.mode == "node":
            return (h * self.readout).sum(dim=(1, 2)) + lin
        return self.vn_head(g).squeeze(-1) + lin


def predict(model, A, ei, batch=512):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(A[i:i + batch], ei) for i in range(0, len(A), batch)]).cpu().numpy()


def metrics(pred_years, age, coh):
    e = pred_years - age
    df = pd.DataFrame({"e": e, "c": coh})
    return {"pooled": float(np.mean(np.abs(e))),
            "cohort_mean": float(df.groupby("c")["e"].apply(lambda v: np.mean(np.abs(v))).mean())}


def fit(model, ei, Xf, yf, Xes, age_es, Xva, age_va, y_mean, y_sd, seed):
    torch.manual_seed(seed)
    yt = torch.as_tensor((yf - y_mean) / y_sd, dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    years = lambda X: horvath_inverse(y_mean + predict(model, X, ei) * y_sd, ADULT_AGE)  # noqa: E731
    es_mae = lambda: float(np.mean(np.abs(years(Xes) - age_es)))                          # noqa: E731
    va_mae = lambda: float(np.mean(np.abs(years(Xva) - age_va)))                          # noqa: E731
    best, best_epoch, wait = es_mae(), -1, 0
    oracle, oracle_epoch = va_mae(), -1
    state = copy.deepcopy(model.state_dict())
    n = len(Xf)
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            loss = nn.functional.mse_loss(model(Xf[idx], ei), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        m, v = es_mae(), va_mae()
        if v < oracle:
            oracle, oracle_epoch = v, epoch
        if m < best - 1e-4:
            best, best_epoch, wait = m, epoch, 0
            state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(state)
    return {"es_mae": best, "best_epoch": best_epoch, "epochs_run": epoch + 1,
            "oracle_pooled": oracle, "oracle_epoch": oracle_epoch}, years(Xva)


rows = []
files = sorted(CACHE.glob("s*_f*.npz"))
if ONLY:
    files = [f for f in files if f.stem in ONLY]
for f in files:
    seed, fold = int(f.stem[1]), int(f.stem[4])
    t0 = time.time()
    z = np.load(f, allow_pickle=True)
    d = {k: z[k] for k in ("A_tr", "A_va", "age_tr", "age_va", "coh_tr", "coh_va", "don_tr")}
    inner = make_folds("lso", d["coh_tr"], d["don_tr"], 5, seed=3000 + 1000 * seed + fold)
    es, fi = inner == 0, inner != 0
    Ztr = torch.as_tensor(d["A_tr"], device=DEV)
    Xf, Xes, Xva = Ztr[fi], Ztr[es], torch.as_tensor(d["A_va"], device=DEV)
    y = horvath_transform(d["age_tr"], ADULT_AGE)
    yf = y[fi]
    y_mean, y_sd = float(yf.mean()), float(yf.std())
    p = Ztr.shape[1]
    cg = CorrelationGraph(0.45, 10).fit(Ztr.double().cpu())
    ei_real = cg.edge_index_.to(DEV)
    ei_rew = rewire_degree_preserving(cg.edge_index_.cpu(), p, seed=5000 + 1000 * seed + fold).to(DEV)
    graphs = {"real": ei_real, "rew": ei_rew, "none": torch.empty(2, 0, dtype=torch.long, device=DEV)}
    mseed = 9000 + 1000 * seed + fold
    print(f"s{seed}_f{fold}: fit {fi.sum()} rows ({len(set(d['coh_tr'][fi]))} cohorts), es {es.sum()} "
          f"({len(set(d['coh_tr'][es]))}), va {len(Xva)}; edges real {ei_real.shape[1]}, "
          f"rew {ei_rew.shape[1]}", flush=True)
    for arm, spec in ARMS.items():
        gk, vn, ro = spec[:3]
        extra = dict(zip(("vn_norm", "pool"), spec[3:]))
        if ARMS_ONLY and arm not in ARMS_ONLY:
            continue
        t1 = time.time()
        torch.manual_seed(mseed)
        model = VNClock(p, vn=vn, readout=ro, **extra).to(DEV)
        info, pred = fit(model, graphs[gk], Xf, yf, Xes, d["age_tr"][es], Xva, d["age_va"],
                         y_mean, y_sd, mseed)
        rows.append({"seed": seed, "fold": fold, "arm": arm, **info,
                     "sec": round(time.time() - t1, 1), **metrics(pred, d["age_va"], d["coh_va"])})
        r = rows[-1]
        print(f"  {arm:12s} va {r['pooled']:.3f} pooled {r['cohort_mean']:.3f} cm | es {r['es_mae']:.3f} "
              f"ep {r['best_epoch']}/{r['epochs_run']} | oracle {r['oracle_pooled']:.3f} "
              f"| {r['sec']} s", flush=True)
        del model
        torch.cuda.empty_cache()
    print(f"s{seed}_f{fold} done {round(time.time() - t0)} s", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)

print(pd.DataFrame(rows).groupby("arm", sort=False)[["pooled", "cohort_mean", "oracle_pooled",
                                                    "best_epoch"]].mean().round(3))
