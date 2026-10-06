"""GNN pilot: a GCN clock on a co-methylation graph vs. matched baselines and graph controls.

Same outer folds as the ElasticNet baseline (``results/splits/outer_folds.csv``).
For every outer fold, using training rows only:

1. Split the outer-training rows into inner-train and validation (about 1/6),
   with the same protocol as the outer split (by donor for ``random``, by
   study cohort for ``lso``).
2. On inner-train rows: keep the top-K CpGs by |Pearson r| with transformed age
   (<= 10% missing), impute and standardize, and build the co-methylation graph
   (``graphs.CorrelationGraph``).
3. Fit each model on inner-train rows. Pick the epoch (neural nets) or the
   penalty (ElasticNet) with the lowest validation error. No refit.
4. Predict the outer test fold and map back to years.

Models (all see exactly the same K CpGs and rows):
  enet               ElasticNet on the K CpGs (l1_ratio 0.5, 40-value alpha path)
  mlp                standalone MLP (+ linear skip)
  gcn                standalone GCN on the real co-methylation graph
  gcn_rewired        same, graph rewired with degrees kept (control)
  gcn_er             same, Erdos-Renyi graph with the same number of edges (control)
  gcn_empty          same, no edges: no message passing (control)
  gcn_prior          GCN on a prior-knowledge graph: CpGs linked if they map to the same
                     gene or to genes that interact in STRING v12 (score >= 700); no data used
  gcn_prior_rewired  same, prior graph rewired with degrees kept (control)
  enet+mlp           ElasticNet prediction + an MLP correction
  enet+gcn           ElasticNet prediction + a GCN correction (real graph)
  enet+gcn_*         corrections on the control graphs (optional)

"enet+" models start exactly at the ElasticNet prediction (their output layers
start at zero) and learn a correction (stacking). They train on out-of-fold
ElasticNet residuals of the inner-train rows (5 protocol-matched parts), so the
target looks like real test error. Validation picks the best epoch, and "no
correction" is allowed, so they can only beat ElasticNet if the correction helps
on held-out rows. The three controls answer: does any GCN gain come from the
real graph?

Outputs: results/gnn_pilot<tag>/ (predictions.csv.gz, folds.csv, metrics_*.csv,
config.json) and figures/fig_gnn_pilot<tag>.png.

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/train_gnn.py --seeds 0
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch

from baseline_elasticnet import AGE_BINS, AGE_LABELS, nested_feature_stats, prepare_design, top_k
from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, FIGURES_DIR, RESULTS_DIR
from data import donor_ids, horvath_inverse, horvath_transform, study_groups
from enet_gpu import enet_path_multi
from gnn_models import GCNClock, MLPClock
from gene_graph import knowledge_graph
from graphs import CorrelationGraph, graph_stats, random_graph_like, rewire_degree_preserving
from metrics import grouped_metrics
from splits import make_folds

MODELS = ("enet", "mlp", "gcn", "gcn_rewired", "gcn_er", "gcn_empty", "gcn_prior", "gcn_prior_rewired",
          "enet+mlp", "enet+gcn", "enet+gcn_prior",
          "enet+gcn_rewired", "enet+gcn_er", "enet+gcn_empty")
DEFAULT_MODELS = ("enet", "mlp", "gcn", "gcn_rewired", "gcn_er", "gcn_empty", "enet+mlp", "enet+gcn")
PROTOCOLS = ("random", "lso")


def fit_enet(A_tr, y_tr, A_va, y_va, crossfit, args):
    """ElasticNet path on inner-train rows; alpha with the lowest validation MSE.

    ``crossfit`` gives a fold ID (0..C-1) to every inner-train row. ElasticNet is
    also fit on each "all but one part" subset (same alpha path, solved in the same
    batch) to get out-of-fold predictions for the inner-train rows. Correction
    models learn from these out-of-fold residuals, which look like real test
    errors; in-sample residuals are too small and teach the correction only noise.

    Returns (predict function, out-of-fold predictions for inner-train rows, info).
    """
    At = torch.cat([A_tr, A_va]).float()
    yt = torch.as_tensor(np.concatenate([y_tr, y_va]), dtype=torch.float32, device=At.device)
    n_tr, C = len(y_tr), int(crossfit.max()) + 1
    cf = torch.as_tensor(crossfit, device=At.device)
    masks = torch.zeros(len(yt), C + 1, dtype=torch.float32, device=At.device)
    for k in range(C):
        masks[:n_tr, k] = (cf != k).float()
    masks[:n_tr, C] = 1.0                                              # last column: all inner-train rows
    ytr = yt[:n_tr]
    alpha_max = float((A_tr.float().T @ (ytr - ytr.mean())).abs().max()) / (n_tr * 0.5)
    alphas = np.geomspace(alpha_max, alpha_max * 1e-3, 40)
    coefs, icepts, _, _, _ = enet_path_multi(At, yt, masks, alphas, 0.5, 1e-4, 2000)
    pred_va = A_va.float() @ coefs[C].T + icepts[C]                    # [n_va, n_alphas]
    mse = ((pred_va - yt[n_tr:, None]) ** 2).mean(dim=0)
    best = int(torch.argmin(mse))
    w, b = coefs[C, best], icepts[C, best]
    oof = torch.empty(n_tr, device=At.device)
    for k in range(C):
        rows = torch.nonzero(cf == k).squeeze(1)
        oof[rows] = A_tr[rows].float() @ coefs[k, best] + icepts[k, best]
    return ((lambda A: (A.float() @ w + b).cpu().numpy()), oof.cpu().numpy(),
            {"best_alpha_index": best, "n_nonzero": int((w != 0).sum())})


def predict_nn(model, A, edge_index, batch=512):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(A[i:i + batch], edge_index) for i in range(0, len(A), batch)])


def fit_nn(model, edge_index, A_tr, y_tr, A_va, age_va, off_tr, off_va, y_sd, args, seed, residual=False):
    """Adam on (target - offset) / y_sd; keep the epoch with the lowest validation MAE (years).

    ``off_*`` is the starting prediction in transformed-age units: the training
    mean for a standalone model, or the ElasticNet prediction for a correction
    model. The state before any training ("epoch -1") is also a candidate.
    Returns a function A, offset -> prediction (transformed age) and info.
    """
    torch.manual_seed(seed)
    dev = A_tr.device
    yt = torch.as_tensor((y_tr - off_tr) / y_sd, dtype=torch.float32, device=dev)
    lr, wd, patience = ((args.res_lr, args.res_weight_decay, args.res_patience) if residual
                        else (args.lr, args.weight_decay, args.patience))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def val_mae():
        pred = horvath_inverse(off_va + predict_nn(model, A_va, edge_index).cpu().numpy() * y_sd, ADULT_AGE)
        return float(np.mean(np.abs(pred - age_va)))

    best, best_epoch, wait = val_mae(), -1, 0
    best_state = copy.deepcopy(model.state_dict())
    n = len(A_tr)
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            loss = torch.nn.functional.mse_loss(model(A_tr[idx], edge_index), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        mae = val_mae()
        if mae < best - 1e-4:
            best, best_epoch, wait = mae, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    predict = lambda A, off: off + predict_nn(model, A, edge_index).cpu().numpy() * y_sd  # noqa: E731
    return predict, {"best_epoch": best_epoch, "epochs_run": epoch + 1, "val_mae": best}


def run_fold(X, cpg_names, samples, cohorts, donors, folds, protocol, seed, fold, args):
    """All models on one outer fold. Returns a predictions frame and per-model info rows."""
    t0 = time.time()
    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"{protocol}_s{seed}"].to_numpy()
    tr_all, te = np.flatnonzero(f != fold), np.flatnonzero(f == fold)
    hold = make_folds(protocol, cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    tr, va = tr_all[hold != 0], tr_all[hold == 0]
    y_tr, y_va = horvath_transform(age[tr], ADULT_AGE), horvath_transform(age[va], ADULT_AGE)

    # Features and graph from inner-train rows only.
    miss, mean, corr = nested_feature_stats(X, tr, y_tr, np.arange(len(tr)) % 2)
    cols = top_k(miss[-1], corr[-1], args.k, args.max_missing)
    A_tr, c, s = prepare_design(X, tr, cols, mean[cols])
    A_va = prepare_design(X, va, cols, mean[cols], c, s)[0]
    A_te = prepare_design(X, te, cols, mean[cols], c, s)[0]
    A_tr, A_va, A_te = A_tr.float(), A_va.float(), A_te.float()
    graph = CorrelationGraph(args.threshold, args.max_degree).fit(A_tr)
    n = len(cols)
    gseed = 10_000 * seed + fold
    archs = {m.split("+")[-1] for m in args.models}
    edges = {"gcn": graph.edge_index_}
    if "gcn_rewired" in archs:
        edges["gcn_rewired"] = rewire_degree_preserving(graph.edge_index_, n, seed=gseed)
    if "gcn_er" in archs:
        edges["gcn_er"] = random_graph_like(graph.edge_index_, n, seed=gseed)
    edges["gcn_empty"] = torch.empty(2, 0, dtype=torch.long, device=A_tr.device)
    if archs & {"gcn_prior", "gcn_prior_rewired"}:
        prior, _ = knowledge_graph([cpg_names[c] for c in cols])
        edges["gcn_prior"] = prior.to(A_tr.device)
        edges["gcn_prior_rewired"] = rewire_degree_preserving(edges["gcn_prior"], n, seed=gseed)
    y_mean, y_sd = float(y_tr.mean()), float(y_tr.std())

    # ElasticNet on the same CpGs: a model of its own and the starting point of "enet+" models.
    # Correction models train on out-of-fold ElasticNet predictions (protocol-matched parts).
    crossfit = make_folds(protocol, cohorts[tr], donors[tr], 5, seed=3000 + 1000 * seed + fold)
    enet_predict, enet_oof, enet_info = fit_enet(A_tr, y_tr, A_va, y_va, crossfit, args)
    base = {"tr": enet_oof, "va": enet_predict(A_va), "te": enet_predict(A_te)}
    t_prep = time.time() - t0

    pred_rows, infos = [], []
    for m_idx, name in enumerate(args.models):
        t1 = time.time()
        arch = name.split("+")[-1]
        residual = name.startswith("enet+")
        if name == "enet":
            pred_t, extra, ei = base["te"], dict(enet_info), None
        else:
            ei = None if arch == "mlp" else edges[arch]
            model = (MLPClock(n, dropout=args.dropout) if arch == "mlp" else
                     GCNClock(n, hidden=args.hidden, num_layers=args.layers, dropout=args.dropout)).to(A_tr.device)
            if residual:
                model.zero_output()
                off = base
            else:
                off = {k: np.full(len(v), y_mean) for k, v in base.items()}
            predict, extra = fit_nn(model, ei, A_tr, y_tr, A_va, age[va], off["tr"], off["va"], y_sd, args,
                                    seed=100_000 * seed + 100 * fold + m_idx, residual=residual)
            pred_t = predict(A_te, off["te"])
        pred = horvath_inverse(pred_t, ADULT_AGE)
        info = {"protocol": protocol, "seed": seed, "fold": fold, "model": name,
                "n_train": len(tr), "n_val": len(va), "n_test": len(te), "k": n,
                "test_mae": float(np.mean(np.abs(pred - age[te]))),
                "time_s": round(time.time() - t1, 1), "prep_s": round(t_prep, 1), **extra}
        if ei is not None:
            info.update(graph_stats(ei, n))
        infos.append(info)
        pred_rows.append(pd.DataFrame({"SampleID": samples.index[te], "protocol": protocol, "seed": seed,
                                       "fold": fold, "model": name, "pred": pred}))
        print(f"  {protocol:6s} s{seed} f{fold} {name:12s} test MAE {info['test_mae']:.2f} "
              f"({info['time_s']:.0f}s{', ' + str(info.get('n_edges')) + ' edges' if ei is not None else ''})",
              flush=True)
    return pd.concat(pred_rows), infos


def summarize(pred: pd.DataFrame, out) -> pd.DataFrame:
    """Metrics per model and protocol (mean and SD over seeds) and the LSO - random gap."""
    cols = ["mae", "medae", "bias", "pearson_r"]
    pooled = grouped_metrics(pred, ["model", "protocol", "seed"])
    pooled.to_csv(out / "metrics_pooled.csv", index=False)
    summ = pooled.groupby(["model", "protocol"])[cols].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(out / "metrics_summary.csv", index=False)
    for by, name in [("DatasetID", "study"), ("age_group", "age_group")]:
        g = grouped_metrics(pred, ["model", "protocol", "seed", by])
        g.groupby(["model", "protocol", by], observed=True)[cols].mean().reset_index().to_csv(
            out / f"metrics_by_{name}.csv", index=False)
    return summ


def make_figure(out, path, models) -> None:
    """MAE per model and protocol, and the random-graph controls side by side."""
    import matplotlib.pyplot as plt

    import plot_style as ps

    pooled = pd.read_csv(out / "metrics_pooled.csv")
    ref = RESULTS_DIR / "elasticnet" / "metrics_summary.csv"
    ps.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.28})
    labels = {"enet": "ElasticNet", "mlp": "MLP", "gcn": "GCN\n(real graph)", "gcn_rewired": "GCN\n(rewired)",
              "gcn_er": "GCN\n(random ER)", "gcn_empty": "GCN\n(no edges)", "enet+mlp": "EN +\nMLP",
              "enet+gcn": "EN + GCN\n(real graph)", "enet+gcn_rewired": "EN + GCN\n(rewired)",
              "enet+gcn_er": "EN + GCN\n(random ER)", "enet+gcn_empty": "EN + GCN\n(no edges)",
              "gcn_prior": "GCN\n(gene/STRING)", "gcn_prior_rewired": "GCN (gene/\nSTRING rewired)",
              "enet+gcn_prior": "EN + GCN\n(gene/STRING)"}
    models = [m for m in models if m in set(pooled.model)]
    protocols = [p for p in PROTOCOLS if p in set(pooled.protocol)]
    n_seeds = pooled.seed.nunique()
    ax = axes[0]
    x = np.arange(len(models))
    w = 0.36
    for k, protocol in enumerate(protocols):
        sub = pooled[pooled.protocol == protocol].groupby("model")["mae"]
        means = np.array([sub.mean().get(m, np.nan) for m in models])
        sds = np.array([sub.std().get(m, 0.0) if n_seeds > 1 else 0.0 for m in models])
        xx = x + (k - 0.5) * (w + 0.04)
        ax.bar(xx, means, width=w, color=ps.PROTOCOL_COLORS[protocol], label=ps.PROTOCOL_LABELS[protocol])
        if n_seeds > 1:
            ax.errorbar(xx, means, yerr=np.nan_to_num(sds), fmt="none", ecolor=ps.INK, elinewidth=1, capsize=2.5)
        for xi, v in zip(xx, means):
            ax.text(xi, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=ps.INK_2)
    if ref.exists():
        r = pd.read_csv(ref, index_col=0)
        for protocol in protocols:
            v = r.loc[protocol, "mae_mean"]
            ax.axhline(v, color=ps.PROTOCOL_COLORS[protocol], lw=1, zorder=0)
            ax.text(len(models) - 0.45, v + 0.04, f"ElasticNet, 10k CpGs + refit: {v:.2f}", ha="right",
                    fontsize=7, color=ps.INK_2)
    ax.set_xticks(x, [labels.get(m, m) for m in models], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("MAE (years)")
    ax.set_ylim(0, np.nanmax(pooled.mae) * 1.25)
    ax.set_title(f"Test MAE, same {int(pd.read_csv(out / 'folds.csv').k.iloc[0]):,} CpGs for every model "
                 f"({n_seeds} seed{'s' if n_seeds != 1 else ''})")
    ax.legend(loc="upper left", fontsize=7.5)
    ps.panel_label(ax, "a")

    ax = axes[1]
    if len(protocols) < 2:  # the gap needs both protocols
        ax.set_axis_off()
        fig.savefig(path)
        plt.close(fig)
        print("wrote", path)
        return
    gap = pooled.pivot_table(index=["model", "seed"], columns="protocol", values="mae").reset_index()
    gap["gap"] = gap["lso"] - gap["random"]
    g = gap.groupby("model")["gap"]
    vals = np.array([g.mean().get(m, np.nan) for m in models])
    errs = np.array([g.std().get(m, 0.0) if n_seeds > 1 else 0.0 for m in models])
    ax.barh(np.arange(len(models)), vals, height=0.6, color=ps.ORANGE)
    if n_seeds > 1:
        ax.errorbar(vals, np.arange(len(models)), xerr=np.nan_to_num(errs), fmt="none", ecolor=ps.INK,
                    elinewidth=1, capsize=2.5)
    for yi, v in enumerate(vals):
        ax.text(v + 0.02, yi, f"+{v:.2f}", va="center", fontsize=7.5, color=ps.INK_2)
    ax.set_yticks(np.arange(len(models)), [labels.get(m, m).replace("\n", " ") for m in models], fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, np.nanmax(vals) * 1.35)
    ax.set_xlabel("MAE increase under leave-study-out (years)")
    ax.set_title("Study-shift gap (LSO - random)")
    ps.panel_label(ax, "b")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=list(PROTOCOLS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), choices=list(MODELS))
    ap.add_argument("--k", type=int, default=2000, help="CpGs (graph nodes) per fold")
    ap.add_argument("--max-missing", type=float, default=0.10)
    ap.add_argument("--threshold", type=float, default=0.45, help="|r| needed for a co-methylation edge")
    ap.add_argument("--max-degree", type=int, default=10, help="strongest partners kept per CpG")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--res-lr", type=float, default=1e-4, help="learning rate of correction models")
    ap.add_argument("--res-weight-decay", type=float, default=1e-2)
    ap.add_argument("--res-patience", type=int, default=40)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-tag", default="")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    out = RESULTS_DIR / f"gnn_pilot{args.out_tag}"
    out.mkdir(parents=True, exist_ok=True)
    fig_path = FIGURES_DIR / f"fig_gnn_pilot{args.out_tag}.png"
    if args.plot_only:
        make_figure(out, fig_path, list(MODELS))
        return

    t0 = time.time()
    X, cpg_names, samples = load_common_matrix()
    X = torch.from_numpy(X).to(args.device)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"
    cohorts, donors = study_groups(samples), donor_ids(samples)
    print(f"loaded X {tuple(X.shape)} on {args.device} in {time.time() - t0:.0f}s", flush=True)

    all_pred, all_info = [], []
    for seed in args.seeds:
        for protocol in args.protocols:
            for fold in args.folds:
                p, info = run_fold(X, cpg_names, samples, cohorts, donors, folds, protocol, seed, fold, args)
                all_pred.append(p)
                all_info += info
                pd.DataFrame(all_info).to_csv(out / "folds.csv", index=False)          # checkpoint
                pd.concat(all_pred).to_csv(out / "predictions_partial.csv.gz", index=False)

    pred = pd.concat(all_pred, ignore_index=True)
    pred = pred.merge(samples[["DatasetID", "Platform", "CellType", "Age"]].rename(columns={"Age": "age"}),
                      left_on="SampleID", right_index=True)
    pred["age_group"] = pd.cut(pred["age"], AGE_BINS, labels=AGE_LABELS, right=False)
    pred.to_csv(out / "predictions.csv.gz", index=False)
    (out / "predictions_partial.csv.gz").unlink(missing_ok=True)
    summ = summarize(pred, out)
    (out / "config.json").write_text(json.dumps({**vars(args), "runtime_min": round((time.time() - t0) / 60, 1)},
                                                indent=2))
    print(summ.round(3).to_string(index=False))
    make_figure(out, fig_path, args.models)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
