"""Graph and non-graph epigenetic clocks on the same CpGs, folds, and validation rows.

Same outer folds as the ElasticNet baseline (``results/splits/outer_folds.csv``).
For every outer fold, using training rows only:

1. Split the outer-training rows into inner-train and validation (about 1/6),
   with the same protocol as the outer split (by donor for ``random``, by
   study cohort for ``lso``).
2. On inner-train rows: keep the top-K CpGs by |Pearson r| with transformed age
   (<= 10% missing), impute and standardize, and build the graphs.
3. Fit each model on inner-train rows. Pick the epoch, boosting round, or
   penalty with the lowest validation error. No refit.
4. Predict the outer test fold and map back to years.

Model names are ``[enet+]<arch>[_<graph>]``:

  arch   enet       ElasticNet (l1_ratio 0.5, 40-value alpha path)
         lgbm       LightGBM (gradient-boosted trees)
         mlp        MLP (+ linear skip)
         genet      graph-penalized ElasticNet (``graph_linear``): the graph only
                    changes the penalty; its strength (0 = ElasticNet) and alpha
                    (7 values around the ElasticNet choice) are tuned on validation
         senet      graph-smoothed ElasticNet: each CpG value is mixed with the
                    signed mean of its graph neighbors, x_j + lam * m_j * (nbr_j - x_j),
                    then ElasticNet. m_j = 1, or 1 - reliability_j with ``@icc``
                    (unreliable probes borrow more from neighbors). lam (0 =
                    ElasticNet) and alpha are tuned on validation
         gcn, sage, gin, graphconv, gat, pna, rgcn
                    GNN clocks (``gnn_models.GNNClock``)
  graph  (none)     co-methylation graph (|r| >= threshold on inner-train rows)
         rewired    same graph, rewired with every degree kept (control)
         er         Erdos-Renyi G(n, p) graph with the same expected number of edges (control)
         empty      no edges (control)
         prior      CpGs linked if on the same gene or on genes linked in
                    STRING v12 (score >= 700); uses no methylation data
         prior_rewired  prior graph, rewired (control)
         typed      co-methylation, same-gene, and STRING edges as 3 relation
                    types (default for rgcn; other GNNs merge the types)
         typed_rewired  every relation rewired separately (control)
         typed_er   every relation replaced by an Erdos-Renyi graph with its expected
                    number of edges (control)
         typed_empty    no edges in any relation (control)
         typed_shuffled the same CpG pairs, with the relation labels moved between
                    pairs (control for the relation types)
  enet+  a correction to ElasticNet (stacking): the model's output layers start
         at zero and it trains on out-of-fold ElasticNet residuals of the
         inner-train rows (5 protocol-matched parts). Validation picks the best
         epoch and "no correction" is allowed.
  @...   optional training settings for this model only, e.g.
         ``mlp@lr=3e-3,weight_decay=1e-2,dropout=0.5``; several settings of one
         model in one run share the fold preparation (used for tuning).
         Two input settings (a teammate's ideas):
         ``cell=1``  add the 6 estimated blood-cell proportions
                     (``cell_composition``, --cell-reference) as covariates;
                     standardized and imputed with inner-train rows, then
                     clipped to +-``--cov-clip`` SDs (sorted-cell samples are
                     10+ SDs out). Neural nets take them through zero-initialized
                     weights (same initial weights as without them): a shift of
                     the first hidden layer / of every node state, plus the skip.
         ``cell=skip``  neural nets only: covariates enter the linear skip only.
         ``icc=real|shuffled``  use per-probe reliability (``probe_reliability``,
                     --icc-source) as the percentile rank among the selected
                     CpGs (missing = median). enet: column weights r^gamma
                     (= L1 penalty factors r^-gamma, L2 r^-2 gamma), gamma tuned on validation
                     (0 = ElasticNet); senet: the mixing m_j above; GNNs: the
                     reliability inputs of ``GNNClock``. ``shuffled`` permutes
                     the scores across CpGs (control).

Paired controls: models with the same arch share the random seed (initial
weights and batch order), so ``gcn`` and ``gcn_rewired`` differ only in the graph.

``--final`` trains on ALL training samples (validation: one of 6 sample-balanced groups of
whole cohorts) and predicts the ComputAgeBench benchmark samples, for ``benchmark_eval.py``.

Outputs: results/gnn_pilot<tag>/ (predictions.csv.gz, folds.csv, metrics_*.csv,
config.json) and figures/fig_gnn_pilot<tag>.png; with --final,
results/gnn_final<tag>/ (bench_predictions.csv.gz, fits.csv, config.json).
A run stops if its output folder already holds outputs of an earlier run (e.g. the
tracked results/gnn_pilot/ with the default empty tag): pick a new --out-tag,
continue a stopped run with --resume, or replace the old outputs with --overwrite.
A stopped --final run (no config.json, which is written last) has no fold
checkpoints: --resume runs it again from the first seed.

Device: ``--device`` defaults to "cuda" when PyTorch sees an NVIDIA GPU, else "cpu"
(with ``CS224W_REQUIRE_CUDA=1`` a missing GPU stops the run; see ``config.default_device``).

Run from the repo root, with your own tag (``_<initials>_<topic>``, e.g. ``_ac_linear``)::

    python src/train_gnn.py --seeds 0 --out-tag _<initials>_<topic>
    python src/train_gnn.py --models enet genet genet_rewired lgbm --out-tag _<initials>_<topic>
    python src/train_gnn.py --final --models enet gcn gcn_rewired --out-tag _<initials>_<topic>
"""

from __future__ import annotations

import argparse
import copy
import json
import time
import traceback
import warnings
import zlib

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import degree

from baseline_elasticnet import AGE_BINS, AGE_LABELS, nested_feature_stats, prepare_design, top_k
from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, FIGURES_DIR, RESULTS_DIR, default_device
from data import donor_ids, horvath_inverse, horvath_transform, study_groups
from enet_gpu import enet_path_multi
from gene_graph import knowledge_graph
from gnn_models import CONVS, GNNClock, MLPClock
from graph_linear import fit_graph_enet, signed_norm_adjacency
from graphs import CorrelationGraph, graph_stats, random_graph_like, rewire_degree_preserving, shuffle_relations
from metrics import grouped_metrics
from splits import make_folds

NO_GRAPH_ARCHS = ("enet", "lgbm", "mlp")
GRAPH_ARCHS = ("genet", "senet") + CONVS
GRAPHS = ("comethyl", "rewired", "er", "empty", "prior", "prior_rewired", "typed", "typed_rewired",
          "typed_er", "typed_empty", "typed_shuffled")
TYPED_GRAPHS = tuple(g for g in GRAPHS if g.startswith("typed"))
DEFAULT_MODELS = ("enet", "mlp", "gcn", "gcn_rewired", "gcn_er", "gcn_empty", "enet+mlp", "enet+gcn")
PROTOCOLS = ("random", "lso")
ARCH_LABELS = {"enet": "ElasticNet", "lgbm": "LightGBM", "mlp": "MLP", "genet": "Graph-EN",
               "senet": "Smoothed EN", "gcn": "GCN",
               "sage": "GraphSAGE", "gin": "GIN", "graphconv": "GraphConv", "gat": "GAT", "pna": "PNA",
               "rgcn": "RGCN"}
GRAPH_LABELS = {"comethyl": "real graph", "rewired": "rewired", "er": "Erdos-Renyi", "empty": "no edges",
                "prior": "gene/STRING", "prior_rewired": "gene/STRING rewired", "typed": "typed edges",
                "typed_rewired": "typed, rewired", "typed_er": "typed, Erdos-Renyi", "typed_empty": "typed, no edges",
                "typed_shuffled": "typed, relations shuffled"}


# PNA scales its aggregates by log(degree + 1) / mean log(degree + 1) over a degree histogram fixed
# at construction. Controls use the histogram of the graph they are made from: then all arms have
# the same constants and differ only in edges, and the empty graph does not give 0 / 0 (NaN).
PNA_DEG_FROM = {"rewired": "comethyl", "er": "comethyl", "empty": "comethyl", "prior_rewired": "prior",
                "typed_rewired": "typed", "typed_er": "typed", "typed_empty": "typed", "typed_shuffled": "typed"}


TUNABLE = ("lr", "weight_decay", "dropout", "hidden", "layers", "heads", "epochs", "patience", "batch",
           "res_lr", "res_weight_decay", "res_patience", "lgbm_rounds")
INPUTS = {"cell": ("0", "1", "skip"), "icc": ("none", "real", "shuffled")}   # per-model input settings (strings)


def model_args(name: str, args: argparse.Namespace) -> argparse.Namespace:
    """Copy of ``args`` with the ``@key=value,...`` settings of a model name applied."""
    _, _, spec = name.partition("@")
    out = copy.copy(args)
    for key, choices in INPUTS.items():
        if not hasattr(out, key):
            setattr(out, key, choices[0])
    for item in filter(None, spec.split(",")):
        key, _, value = item.partition("=")
        if key in INPUTS:
            if value not in INPUTS[key]:
                raise ValueError(f"{name}: {key}={value!r}; choose from {INPUTS[key]}")
            setattr(out, key, value)
            continue
        if key not in TUNABLE:
            raise ValueError(f"{name}: {key!r} cannot be set per model; choose from {TUNABLE + tuple(INPUTS)}")
        setattr(out, key, type(getattr(args, key))(float(value)) if isinstance(getattr(args, key), int)
                else float(value))
    _, arch, _ = parse_model(name)
    if out.cell != "0" and arch == "genet":
        raise ValueError(f"{name}: genet takes no covariates")
    if out.cell == "skip" and arch not in ("mlp",) + CONVS:
        raise ValueError(f"{name}: cell=skip is for neural nets (linear models and trees use cell=1)")
    if out.icc != "none" and arch in ("lgbm", "mlp", "genet"):
        raise ValueError(f"{name}: icc is defined for enet, senet and GNNs only")
    return out


def parse_model(name: str) -> tuple[bool, str, str | None]:
    """'enet+gcn_rewired@lr=3e-3' -> (residual=True, arch='gcn', graph='rewired')."""
    residual = name.startswith("enet+")
    arch, _, graph = name.partition("@")[0].removeprefix("enet+").partition("_")
    if arch in NO_GRAPH_ARCHS:
        if graph:
            raise ValueError(f"{name}: {arch} takes no graph")
        graph = None
    elif arch in GRAPH_ARCHS:
        graph = graph or ("typed" if arch == "rgcn" else "comethyl")
        if graph not in GRAPHS:
            raise ValueError(f"{name}: unknown graph {graph!r}; choose from {GRAPHS}")
    else:
        raise ValueError(f"{name}: unknown model {arch!r}; choose from {NO_GRAPH_ARCHS + GRAPH_ARCHS}")
    if residual and arch not in ("mlp",) + CONVS:
        raise ValueError(f"{name}: only neural nets can be ElasticNet corrections")
    return residual, arch, graph


def model_label(name: str, sep: str = "\n") -> str:
    """Short plot label, e.g. 'enet+gcn_rewired' -> 'EN + GCN\\n(rewired)'."""
    residual, arch, graph = parse_model(name)
    text = ("EN + " if residual else "") + ARCH_LABELS[arch]
    spec = name.partition("@")[2]
    return text + (f"{sep}({GRAPH_LABELS[graph]})" if graph else "") + (f"{sep}[{spec}]" if spec else "")


def graph_desc(cfg: dict) -> str:
    """The co-methylation graph settings of a run's config.json, for figure scope lines ('' if absent)."""
    if "threshold" not in cfg or "max_degree" not in cfg:
        return ""
    g = f"co-methylation |r| >= {cfg['threshold']:g}, top {cfg['max_degree']} partners per CpG"
    typed = any(parse_model(m)[1] == "rgcn" for m in cfg.get("models", []))
    return f"typed graph ({g}; same gene; STRING)" if typed else f"graph: {g}"


def model_seed(name: str, seed: int, fold: int) -> int:
    """Seed shared by all models with the same arch and residual flag (paired graph controls)."""
    residual, arch, _ = parse_model(name)
    return 100_000 * seed + 100 * fold + zlib.crc32(f"{residual}{arch}".encode()) % 97


def alpha_path(A_tr: torch.Tensor, y_tr: np.ndarray, l1_ratio: float = 0.5, n: int = 40) -> np.ndarray:
    """scikit-learn's alpha grid on standardized inner-train rows (largest first)."""
    y = torch.as_tensor(y_tr - y_tr.mean(), dtype=A_tr.dtype, device=A_tr.device)
    alpha_max = float((A_tr.T @ y).abs().max()) / (len(y_tr) * l1_ratio)
    return np.geomspace(alpha_max, alpha_max * 1e-3, n)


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
    alphas = alpha_path(A_tr.float(), y_tr)
    coefs, icepts, _, _, _ = enet_path_multi(At, yt, masks, alphas, 0.5, 1e-4, 2000)
    pred_va = A_va.float() @ coefs[C].T + icepts[C]                    # [n_va, n_alphas]
    mse = ((pred_va - yt[n_tr:, None]) ** 2).mean(dim=0)
    best = int(torch.argmin(mse))
    w, b = coefs[C, best], icepts[C, best]
    oof = torch.empty(n_tr, device=At.device)
    for k in range(C):
        rows = torch.nonzero(cf == k).squeeze(1)
        oof[rows] = A_tr[rows].float() @ coefs[k, best] + icepts[k, best]
    predict = lambda A: (A.float() @ w + b).cpu().numpy()  # noqa: E731
    predict.coef_, predict.intercept_ = w.cpu(), float(b)    # kept for explanations
    return predict, oof.cpu().numpy(), {"best_alpha_index": best, "n_nonzero": int((w != 0).sum())}


def fit_enet_grid(A_tr, y_tr, A_va, y_va, transforms: dict):
    """ElasticNet on transformed inputs; the transform and alpha with the lowest validation MSE.

    ``transforms`` maps an option value (e.g. a reliability exponent) to a function
    A -> A' that uses only fixed or inner-train quantities. Each option gets its own
    40-value alpha path on its transformed inner-train rows. The transforms here are
    affine, so the chosen model is also stored as one linear model on the original
    design (``predict.coef_``, ``predict.intercept_``) for explanations.
    """
    yt = torch.as_tensor(np.concatenate([y_tr, y_va]), dtype=torch.float32, device=A_tr.device)
    mask = torch.zeros(len(yt), 1, dtype=torch.float32, device=A_tr.device)
    mask[:len(y_tr)] = 1.0
    best = None
    for option, T in transforms.items():
        T_tr, T_va = T(A_tr).float(), T(A_va).float()
        coefs, icepts, _, _, _ = enet_path_multi(torch.cat([T_tr, T_va]), yt, mask, alpha_path(T_tr, y_tr),
                                                 0.5, 1e-4, 2000)
        mse = ((T_va @ coefs[0].T + icepts[0] - yt[len(y_tr):, None]) ** 2).mean(dim=0)
        k = int(torch.argmin(mse))
        if best is None or float(mse[k]) < best[0]:
            best = (float(mse[k]), option, k, coefs[0, k], icepts[0, k])
    _, option, k, w, b = best
    T = transforms[option]
    predict = lambda A: (T(A).float() @ w + b).cpu().numpy()  # noqa: E731
    p = A_tr.shape[1]
    eye = torch.eye(p, dtype=A_tr.dtype, device=A_tr.device)
    zero = torch.zeros(1, p, dtype=A_tr.dtype, device=A_tr.device)
    offset = T(zero).float()[0]
    predict.coef_ = ((T(eye).float() - offset) @ w).cpu()
    predict.intercept_ = float(offset @ w + b)
    return predict, {"best_option": option, "best_alpha_index": k, "n_nonzero": int((w != 0).sum())}


def reliability_weights(r: np.ndarray, gammas, n_extra: int, device) -> dict:
    """{gamma: A -> A * r^gamma} on the CpG columns (extra covariate columns keep weight 1)."""
    out = {}
    for g in gammas:
        w = torch.ones(len(r) + n_extra, dtype=torch.float32, device=device)
        w[:len(r)] = torch.as_tensor(np.asarray(r, dtype=np.float64) ** g, dtype=torch.float32, device=device)
        out[g] = lambda A, w=w: A * w
    return out


def neighbor_smoothers(S: torch.Tensor, m: np.ndarray, lams, A_tr: torch.Tensor) -> dict:
    """{lam: A -> standardized(x + lam * m * (P x - x))} with P the signed neighbor mean.

    ``S`` is the signed normalized adjacency of the graph (signs of r from inner-train
    rows); P = D^-1 sign(r) A, so a negatively correlated neighbor counts with its
    sign flipped. CpGs without neighbors are left unchanged. After smoothing, every
    CpG column is standardized again with inner-train statistics, so lam changes
    the inputs, not the penalty scale. Columns after the first len(m) (covariates)
    pass through.
    """
    n = len(m)
    sign = torch.sign(S).float()
    deg = sign.abs().sum(dim=1)
    P_T = (sign / deg.clamp_min(1)[:, None]).T.contiguous()             # x @ P_T = signed neighbor mean
    mix = torch.as_tensor(m, dtype=torch.float32, device=S.device) * (deg > 0).float()
    out = {}
    for lam in lams:
        if lam == 0:
            out[lam] = lambda A: A
            continue

        def raw(A, lam=lam):
            x = A[:, :n].float()
            return x + (x @ P_T - x) * (lam * mix)

        sm = raw(A_tr)
        center, scale = sm.mean(dim=0), sm.std(dim=0, unbiased=False).clamp_min(1e-6)

        def smooth(A, raw=raw, center=center, scale=scale):
            return torch.cat([(raw(A) - center) / scale, A[:, n:].float()], dim=1)

        out[lam] = smooth
    return out


def fit_lgbm(A_tr, y_tr, A_va, y_va, seed, args):
    """LightGBM on the same CpGs; the boosting round with the lowest validation MSE."""
    import lightgbm as lgb

    model = lgb.LGBMRegressor(n_estimators=args.lgbm_rounds, learning_rate=0.03, num_leaves=15,
                              min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.3,
                              reg_lambda=1.0, random_state=seed, n_jobs=args.lgbm_jobs, verbose=-1)
    model.fit(A_tr.cpu().numpy(), y_tr, eval_X=(A_va.cpu().numpy(),), eval_y=(y_va,),
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return (lambda A: model.predict(A.cpu().numpy())), {"best_epoch": int(model.best_iteration_)}


class EvalOutOfMemoryError(RuntimeError):
    """GPU memory ran out while predicting (``--eval-batch`` changes memory and float rounding only)."""


# Exit codes for queue scripts (protocol_p1.md section 8): what a stopped run needs next.
EXIT_NON_FINITE, EXIT_REWIRING, EXIT_TRAIN_OOM, EXIT_EVAL_OOM = 3, 4, 5, 6


def predict_nn(model, A, graph, batch=512):
    model.eval()
    try:
        with torch.no_grad():
            return torch.cat([model(A[i:i + batch], *graph) for i in range(0, len(A), batch)])
    except torch.OutOfMemoryError as e:
        raise EvalOutOfMemoryError(str(e)) from e


def check_finite(name: str, preds: dict, seed: int, fold) -> None:
    """Stop the run if a model's prediction on any target rows is not finite (protocol rule)."""
    bad = [t for t, v in preds.items() if not np.isfinite(v).all()]
    if bad:
        raise FloatingPointError(f"{name}: non-finite predictions on {bad} rows (seed {seed}, fold {fold})")


def fit_nn(model, graph, A_tr, y_tr, A_va, age_va, off_tr, off_va, y_sd, args, seed, residual=False):
    """AdamW on (target - offset) / y_sd; keep the epoch with the lowest validation MAE (years).

    ``graph`` is (edge_index, edge_type), both None for the MLP. ``off_*`` is the
    starting prediction in transformed-age units: the training mean for a
    standalone model, or the ElasticNet prediction for a correction model. The
    state before any training ("epoch -1") is also a candidate.
    Returns a function A, offset -> prediction (transformed age) and info.
    """
    torch.manual_seed(seed)
    dev = A_tr.device
    yt = torch.as_tensor((y_tr - off_tr) / y_sd, dtype=torch.float32, device=dev)
    lr, wd, patience = ((args.res_lr, args.res_weight_decay, args.res_patience) if residual
                        else (args.lr, args.weight_decay, args.patience))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def val_mae():
        pred = horvath_inverse(off_va + predict_nn(model, A_va, graph, args.eval_batch).cpu().numpy() * y_sd,
                               ADULT_AGE)
        return float(np.mean(np.abs(pred - age_va)))

    best, best_epoch, wait = val_mae(), -1, 0
    best_state = copy.deepcopy(model.state_dict())
    n = len(A_tr)
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            loss = torch.nn.functional.mse_loss(model(A_tr[idx], *graph), yt[idx])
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
    predict = lambda A, off: off + predict_nn(model, A, graph, args.eval_batch).cpu().numpy() * y_sd  # noqa: E731
    return predict, {"best_epoch": best_epoch, "epochs_run": epoch + 1, "val_mae": best}


def build_graphs(kinds: set[str], A_tr, cpg_names: list[str], gseed: int, args) -> dict:
    """Graphs over the selected CpGs, built from inner-train rows and prior knowledge only.

    Returns {kind: (edge_index, edge_type or None)} on the device of ``A_tr``.
    """
    n, dev = A_tr.shape[1], A_tr.device
    comethyl = CorrelationGraph(args.threshold, args.max_degree).fit(A_tr).edge_index_
    out = {"comethyl": (comethyl, None)}
    if "rewired" in kinds:
        out["rewired"] = (rewire_degree_preserving(comethyl, n, seed=gseed), None)
    if "er" in kinds:
        out["er"] = (random_graph_like(comethyl, n, seed=gseed), None)
    if "empty" in kinds:
        out["empty"] = (torch.empty(2, 0, dtype=torch.long, device=dev), None)
    if kinds & {"prior", "prior_rewired"}:
        prior = knowledge_graph(cpg_names)[0].to(dev)
        out["prior"] = (prior, None)
        out["prior_rewired"] = (rewire_degree_preserving(prior, n, seed=gseed), None)
    if kinds & set(TYPED_GRAPHS):
        parts = [comethyl] + [knowledge_graph(cpg_names, kinds=(k,))[0].to(dev) for k in ("same_gene", "string")]

        def typed(edge_sets):
            ei = torch.cat(edge_sets, dim=1)
            et = torch.cat([torch.full((e.shape[1],), r, dtype=torch.long, device=dev)
                            for r, e in enumerate(edge_sets)])
            return ei, et

        out["typed"] = typed(parts)
        out["typed_rewired"] = typed([rewire_degree_preserving(e, n, seed=gseed + r) for r, e in enumerate(parts)])
        if "typed_er" in kinds:   # seeds far apart: gseed + r would repeat a neighboring fold's draw
            out["typed_er"] = typed([random_graph_like(e, n, seed=gseed + 1_000_000 * r) for r, e in enumerate(parts)])
        if "typed_empty" in kinds:
            out["typed_empty"] = (torch.empty(2, 0, dtype=torch.long, device=dev),
                                  torch.empty(0, dtype=torch.long, device=dev))
        if "typed_shuffled" in kinds:
            out["typed_shuffled"] = shuffle_relations(*out["typed"], n, len(parts), seed=gseed)
    return out


def fit_models(X, cpg_names, tr, va, targets, protocol, cohorts, donors, age, seed, fold, args, tag,
               store: dict | None = None, feats: dict | None = None):
    """Select CpGs, build graphs, fit every model on ``tr`` (validation ``va``), predict ``targets``.

    Args:
        targets: {name: callable(cols, mean, center, scale, transform) -> design matrix (torch, on
            device)} for the rows to predict (outer test fold, or benchmark samples).
        tag: dict of identifiers copied into every info row (protocol, seed, fold).
        store: if a dict, it is filled with what is needed to explain the fitted
            models later: CpG names, imputation and scaling values, graphs,
            linear coefficients, and neural-net weights (all on the CPU).
        feats: optional extra inputs. ``cov``: [n_samples, C] raw covariates of the
            training samples (rows indexed like X), with ``target_cov`` {target: [rows, C]};
            ``icc``: [n_cpgs] per-probe reliability over all CpGs (NaN = unknown);
            ``qnorm``: [n_samples, G] per-sample quantile functions (``sample_quantiles``),
            with ``target_qnorm`` {target: [rows, G]} for targets outside X.

    Returns:
        preds {model: {target: predicted age in years}}, info rows (list of dicts).
    """
    t0 = time.time()
    y_tr, y_va = horvath_transform(age[tr], ADULT_AGE), horvath_transform(age[va], ADULT_AGE)

    # Features and graphs from inner-train rows only.
    dev = getattr(args, "device", None)                 # X stays on the CPU; blocks go to dev
    feats = feats or {}
    tf, t_tf = None, {}
    if feats.get("qnorm") is not None:                  # per-sample quantile normalization, target from tr
        from sample_quantiles import QuantileNormalizer

        tf = QuantileNormalizer(feats["qnorm"], tr)
        t_tf = {t: tf.with_rows(Q) for t, Q in feats.get("target_qnorm", {}).items()}
    # --qnorm-part separates the two effects of normalization: which CpGs the screen picks
    # (sel_tf) and the values the models see (val_tf).
    part = getattr(args, "qnorm_part", "both") if tf is not None else "both"
    sel_tf = None if part == "values" else tf
    val_tf = None if part == "selection" else tf
    miss, mean, corr = nested_feature_stats(X, tr, y_tr, np.arange(len(tr)) % 2, device=dev, transform=sel_tf)
    cols = top_k(miss[-1], corr[-1], args.k, args.max_missing)
    if val_tf is not sel_tf:                            # fill values from the inputs the models see
        mean = nested_feature_stats(X, tr, y_tr, np.arange(len(tr)) % 2, device=dev, transform=val_tf)[1]
    A_tr, c, s = prepare_design(X, tr, cols, mean[cols], device=dev, transform=val_tf)
    A_va = prepare_design(X, va, cols, mean[cols], c, s, device=dev, transform=val_tf)[0]
    A_tr, A_va = A_tr.float(), A_va.float()
    A_t = {name: make(cols, mean[cols], c, s, None if val_tf is None else t_tf.get(name, tf))
           for name, make in targets.items()}
    n = len(cols)
    kinds = {parse_model(m)[2] for m in args.models} - {None}
    graphs = build_graphs(kinds, A_tr, [cpg_names[j] for j in cols], 10_000 * seed + fold, args)
    y_mean, y_sd = float(y_tr.mean()), float(y_tr.std())

    # ElasticNet on the same CpGs: a model of its own and the starting point of "enet+" models.
    # Correction models train on out-of-fold ElasticNet predictions (protocol-matched parts).
    crossfit = make_folds(protocol, cohorts[tr], donors[tr], 5, seed=3000 + 1000 * seed + fold)
    enet_predict, enet_oof, enet_info = fit_enet(A_tr, y_tr, A_va, y_va, crossfit, args)
    base = {"tr": enet_oof, "va": enet_predict(A_va), **{t: enet_predict(A) for t, A in A_t.items()}}
    t_prep = time.time() - t0
    if store is not None:
        store.update(cpgs=[cpg_names[j] for j in cols], fill=mean[cols], center=c.cpu(), scale=s.cpu(),
                     graphs={k: (e.cpu(), None if t is None else t.cpu()) for k, (e, t) in graphs.items()},
                     models={"enet": {"coef": enet_predict.coef_, "intercept": enet_predict.intercept_}},
                     y_mean=y_mean, y_sd=y_sd, args=vars(args))

    # Optional inputs. Covariates: standardized and imputed with inner-train rows.
    # Reliability: percentile rank among the selected CpGs (no fitting, no ages).
    Z = None
    if feats.get("cov") is not None:
        cov = feats["cov"]
        mu, sd = np.nanmean(cov[tr], axis=0), np.nanstd(cov[tr], axis=0)
        sd = np.where(sd > 0, sd, 1.0)

        clip = getattr(args, "cov_clip", 0.0) or np.inf

        def zc(M):
            M = np.where(np.isnan(M), mu, M)
            return torch.as_tensor(np.clip((M - mu) / sd, -clip, clip), dtype=torch.float32, device=A_tr.device)

        Z = {"tr": zc(cov[tr]), "va": zc(cov[va]), **{t: zc(feats["target_cov"][t]) for t in A_t}}
    rel = {}
    if feats.get("icc") is not None:
        from scipy.stats import rankdata

        v = np.asarray(feats["icc"], dtype=np.float64)[cols]
        v = np.where(np.isnan(v), np.nanmedian(v), v)
        pct = rankdata(v) / len(v)                                      # (0, 1]
        rel = {"real": pct, "shuffled": np.random.default_rng(7000 + 1000 * seed + fold).permutation(pct)}
        if store is not None:
            store["reliability"] = rel

    preds, infos = {}, []
    run_args = args
    for name in run_args.models:
        t1 = time.time()
        args = model_args(name, run_args)
        residual, arch, gkind = parse_model(name)
        graph = graphs[gkind] if gkind else (None, None)
        ei = graph[0]
        mseed = model_seed(name, seed, fold)
        r = rel[args.icc] if args.icc != "none" else None
        if args.cell != "0":
            if Z is None:
                raise ValueError(f"{name}: cell=1 needs feats['cov']")
            Dtr, Dva = torch.cat([A_tr, Z["tr"]], dim=1), torch.cat([A_va, Z["va"]], dim=1)
            Dt = {t: torch.cat([A, Z[t]], dim=1) for t, A in A_t.items()}
        else:
            Dtr, Dva, Dt = A_tr, A_va, A_t
        n_extra = Dtr.shape[1] - n
        if arch == "enet" and r is None and not n_extra:
            out, extra = {t: base[t] for t in A_t}, dict(enet_info)
        elif arch == "enet" and r is None:
            predict, _, extra = fit_enet(Dtr, y_tr, Dva, y_va, crossfit, args)
            out = {t: predict(A) for t, A in Dt.items()}
        elif arch in ("enet", "senet"):
            if arch == "enet":
                transforms = reliability_weights(r, args.icc_gammas, n_extra, A_tr.device)
            else:
                m = np.ones(n) if r is None else 1.0 - r
                transforms = neighbor_smoothers(signed_norm_adjacency(ei, n, A_tr), m, args.smooth_lams, Dtr)
            predict, extra = fit_enet_grid(Dtr, y_tr, Dva, y_va, transforms)
            out = {t: predict(A) for t, A in Dt.items()}
            if store is not None:
                store["models"][name] = {"coef": predict.coef_, "intercept": predict.intercept_}
        elif arch == "lgbm":
            predict, extra = fit_lgbm(Dtr, y_tr, Dva, y_va, mseed, args)
            out = {t: predict(A) for t, A in Dt.items()}
        elif arch == "genet":
            S = signed_norm_adjacency(ei, n, A_tr)
            b = enet_info["best_alpha_index"]               # search alpha near the ElasticNet choice
            alphas = alpha_path(A_tr, y_tr)[max(0, b - 3):b + 4]
            predict, extra = fit_graph_enet(A_tr, y_tr, A_va, y_va, S, alphas)
            out = {t: predict(A) for t, A in A_t.items()}
            if store is not None:
                store["models"][name] = {"coef": predict.coef_, "intercept": predict.intercept_}
        else:
            torch.manual_seed(mseed)                    # initial weights depend on the seed only
            if arch == "mlp":
                model = MLPClock(n, dropout=args.dropout, num_covariates=n_extra,
                                 covariate_shift=args.cell != "skip")
            else:
                deg = None
                if arch == "pna":   # degree histogram of the graph the control is made from (see PNA_DEG_FROM)
                    ref = graphs[PNA_DEG_FROM.get(gkind, gkind)][0]
                    deg = torch.bincount(degree(ref[1], n, dtype=torch.long))
                model = GNNClock(n, arch, hidden=args.hidden, num_layers=args.layers, dropout=args.dropout,
                                 heads=args.heads, deg=deg, num_covariates=n_extra,
                                 covariate_shift=args.cell != "skip",
                                 reliability=None if r is None else torch.as_tensor(r, dtype=torch.float32))
            model = model.to(A_tr.device)
            if residual:
                model.zero_output()
                off = base
            else:
                off = {k: np.full(len(v), y_mean) for k, v in base.items()}
            predict, extra = fit_nn(model, graph, Dtr, y_tr, Dva, age[va], off["tr"], off["va"], y_sd, args,
                                    seed=mseed, residual=residual)
            out = {t: predict(A, off[t]) for t, A in Dt.items()}
            if getattr(model, "reliability", None) is not None:
                extra["rel_gate"] = [round(float(g), 4) for g in torch.tanh(model.rel_gate.detach())]
                extra["value_rel_norm"] = round(float(model.value_rel.detach().norm()), 4)
            if store is not None:
                store["models"][name] = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                                         "settings": {k: getattr(args, k) for k in TUNABLE + tuple(INPUTS)}}
        preds[name] = {t: horvath_inverse(v, ADULT_AGE) for t, v in out.items()}
        check_finite(name, preds[name], seed, fold)
        info = {**tag, "model": name, "n_train": len(tr), "n_val": len(va), "k": n,
                "time_s": round(time.time() - t1, 1), "prep_s": round(t_prep, 1), **extra}
        if ei is not None:
            info.update(graph_stats(ei, n))
        infos.append(info)
    return preds, infos


def run_fold(X, cpg_names, samples, cohorts, donors, folds, protocol, seed, fold, args, feats=None):
    """All models on one outer fold. Returns a predictions frame and per-model info rows."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"{protocol}_s{seed}"].to_numpy()
    tr_all, te = np.flatnonzero(f != fold), np.flatnonzero(f == fold)
    hold = make_folds(protocol, cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    tr, va = tr_all[hold != 0], tr_all[hold == 0]
    targets = {"te": lambda cols, fill, c, s, tf=None: prepare_design(X, te, cols, fill, c, s, device=args.device,
                                                                     transform=tf)[0].float()}
    if feats and feats.get("cov") is not None:
        feats = {**feats, "target_cov": {"te": feats["cov"][te]}}
    preds, infos = fit_models(X, cpg_names, tr, va, targets, protocol, cohorts, donors, age, seed, fold, args,
                              {"protocol": protocol, "seed": seed, "fold": fold}, feats=feats)
    rows = []
    for info in infos:
        pred = preds[info["model"]]["te"]
        info.update(n_test=len(te), test_mae=float(np.mean(np.abs(pred - age[te]))))
        rows.append(pd.DataFrame({"SampleID": samples.index[te], "protocol": protocol, "seed": seed,
                                  "fold": fold, "model": info["model"], "pred": pred}))
        edges = f", {info['n_edges']} edges" if "n_edges" in info else ""
        print(f"  {protocol:6s} s{seed} f{fold} {info['model']:18s} test MAE {info['test_mae']:.2f} "
              f"({info['time_s']:.0f}s{edges})", flush=True)
    return pd.concat(rows), infos


def run_final(X, cpg_names, samples, cohorts, donors, Xb, bench, seed, args, out, feats=None):
    """Fit on all training samples and predict the benchmark samples.

    Validation: one of 6 sample-balanced groups of whole cohorts.

    Also saves the fitted models to ``out/models_s<seed>.pt`` (small; the ones in
    results/gnn_final*/ are tracked in git). Load them with :func:`load_bundle`.
    ``feats`` as in :func:`fit_models`, with ``bench_cov`` for the benchmark rows.
    """
    from build_bench_matrix import gather_columns

    age = samples["Age"].to_numpy(dtype=np.float64)
    hold = make_folds("lso", cohorts, donors, 6, seed=5000 + seed)
    tr, va = np.flatnonzero(hold != 0), np.flatnonzero(hold == 0)

    def bench_design(cols, fill, c, s, tf=None):
        B = gather_columns(Xb, cols)                       # reads the memory-mapped matrix once
        A = prepare_design(B, np.arange(len(B)), np.arange(len(cols)), fill, c, s, transform=tf)[0]
        return torch.as_tensor(A, dtype=torch.float32, device=args.device)

    store = {}
    if feats and feats.get("cov") is not None:
        feats = {**feats, "target_cov": {"bench": feats["bench_cov"]}}
    if feats and feats.get("qnorm") is not None:
        feats = {**feats, "target_qnorm": {"bench": feats["qnorm_bench"]}}
    preds, infos = fit_models(X, cpg_names, tr, va, {"bench": bench_design}, "lso", cohorts, donors, age,
                              seed, 0, args, {"seed": seed}, store=store, feats=feats)
    torch.save({**store, "train_rows": tr, "val_rows": va}, out / f"models_s{seed}.pt")
    rows = [pd.DataFrame({"SampleID": bench.index, "seed": seed, "model": m, "pred": p["bench"]})
            for m, p in preds.items()]
    for info in infos:
        print(f"  final s{seed} {info['model']:18s} val {info.get('val_mae', float('nan')):.2f} "
              f"({info['time_s']:.0f}s)", flush=True)
    return pd.concat(rows), infos


# The only non-torch types inside models_s<seed>.pt: numpy arrays (float64 "fill", int64
# "train_rows" and "val_rows") and their dtypes. Checked on all 21 tracked results/gnn_final*/
# files. A new array type in the bundle stops load_bundle with an UnpicklingError that names
# the class; add it here only if it is a plain numpy data type. Built inside a function, so that
# importing this module works with numpy 1.x too (np._core exists only in numpy 2).
def bundle_globals() -> list:
    return [np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.Float64DType,
            np.dtypes.Int64DType]


def load_bundle(path) -> dict:
    """Load a ``models_s<seed>.pt`` file written by :func:`run_final`, on the CPU.

    ``weights_only=True``: these files are tracked in git, and a changed binary file cannot be
    reviewed in a PR diff. So the loader accepts only tensors, plain Python containers and the
    numpy types in :func:`bundle_globals`, and stops (``pickle.UnpicklingError``) on anything else
    instead of running code from the file.
    """
    with torch.serialization.safe_globals(bundle_globals()):
        return torch.load(path, map_location="cpu", weights_only=True)


def summarize(pred: pd.DataFrame, out) -> pd.DataFrame:
    """Metrics per model and protocol (mean and SD over seeds) and the LSO - random gap.

    The CSVs end lines with "\\n" on every system (pandas would write "\\r\\n" on Windows), so
    redoing the metrics of a tracked folder with --summarize-only leaves git status clean.
    """
    cols = ["mae", "medae", "bias", "pearson_r"]
    pooled = grouped_metrics(pred, ["model", "protocol", "seed"])
    pooled.to_csv(out / "metrics_pooled.csv", index=False, lineterminator="\n")
    summ = pooled.groupby(["model", "protocol"])[cols].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(out / "metrics_summary.csv", index=False, lineterminator="\n")
    for by, name in [("DatasetID", "study"), ("age_group", "age_group"), ("Platform", "platform"),
                     ("CellType", "celltype")]:
        g = grouped_metrics(pred, ["model", "protocol", "seed", by])
        g.groupby(["model", "protocol", by], observed=True)[cols].mean().reset_index().to_csv(
            out / f"metrics_by_{name}.csv", index=False, lineterminator="\n")
    return summ


def make_figure(out, path, models) -> None:
    """MAE per model and protocol, and the study-shift gap (only when both protocols ran)."""
    import re
    import textwrap

    import matplotlib.pyplot as plt

    import plot_style as ps

    pooled = pd.read_csv(out / "metrics_pooled.csv")
    ref = RESULTS_DIR / "elasticnet" / "metrics_summary.csv"
    config = out / "config.json"
    uses_graph = any(parse_model(m)[2] for m in models)
    gd = graph_desc(json.loads(config.read_text())) if config.exists() and uses_graph else ""
    ps.apply_style()
    models = [m for m in models if m in set(pooled.model)]
    protocols = [p for p in PROTOCOLS if p in set(pooled.protocol)]
    both = len(protocols) > 1
    if both:
        fig, axes = plt.subplots(1, 2, figsize=(max(12.5, 1.0 * len(models) + 4.5), 4.6),
                                 gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.28})
    else:                                               # no empty gap panel; one bar per model
        fig, ax = plt.subplots(figsize=(max(7.5, 1.3 * len(models) + 2.5), 4.6))
        axes = [ax]
    n_seeds = pooled.seed.nunique()
    ax = axes[0]
    x = np.arange(len(models))
    w = 0.36 if both else 0.55
    for k, protocol in enumerate(protocols):
        sub = pooled[pooled.protocol == protocol].groupby("model")["mae"]
        means = np.array([sub.mean().get(m, np.nan) for m in models])
        sds = np.array([sub.std().get(m, 0.0) if n_seeds > 1 else 0.0 for m in models])
        xx = x + ((k - 0.5) * (w + 0.04) if both else 0)
        ax.bar(xx, means, width=w, color=ps.PROTOCOL_COLORS[protocol], label=ps.PROTOCOL_LABELS[protocol])
        if n_seeds > 1:
            ax.errorbar(xx, means, yerr=np.nan_to_num(sds), fmt="none", ecolor=ps.INK, elinewidth=1, capsize=2.5)
        for xi, v, sd in zip(xx, means, np.nan_to_num(sds)):
            ax.text(xi, v + sd + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=ps.INK_2)
    if ref.exists():
        r = pd.read_csv(ref, index_col=0)
        for protocol in protocols:
            v = r.loc[protocol, "mae_mean"]
            ax.axhline(v, color=ps.PROTOCOL_COLORS[protocol], lw=1, ls="--", zorder=0,
                       label=f"ElasticNet, 10k CpGs, nested CV ({protocol}): {v:.2f}")
    wrap = lambda s: "\n".join(textwrap.fill(re.sub(r",(?=\S)", ", ", part), 15, break_on_hyphens=False,  # noqa: E731
                                             break_long_words=False) for part in s.split("\n"))
    ax.set_xticks(x, [wrap(model_label(m)) for m in models], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("MAE (years)")
    ax.set_ylim(0, np.nanmax(pooled.mae) * 1.35)
    ax.set_title(f"{out.name}{'; ' + gd if gd else ''}\nTest MAE, same "
                 f"{int(pd.read_csv(out / 'folds.csv').k.iloc[0]):,} CpGs for every model: pooled MAE"
                 + (f", mean and SD over {n_seeds} seeds" if n_seeds > 1 else " (1 seed, no SD)")
                 + "\n(descriptive; the graph test is the "
                 "cohort-level test of analyze_controls.py --cohort)", fontsize=9)
    ax.legend(loc="upper left", fontsize=7.5, ncol=2)
    if not both:                                        # the gap needs both protocols
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print("wrote", path)
        return
    ps.panel_label(ax, "a")

    ax = axes[1]
    gap = pooled.pivot_table(index=["model", "seed"], columns="protocol", values="mae").reset_index()
    gap["gap"] = gap["lso"] - gap["random"]
    g = gap.groupby("model")["gap"]
    vals = np.array([g.mean().get(m, np.nan) for m in models])
    errs = np.array([g.std().get(m, 0.0) if n_seeds > 1 else 0.0 for m in models])
    ax.barh(np.arange(len(models)), vals, height=0.6, color=ps.ORANGE)
    if n_seeds > 1:
        ax.errorbar(vals, np.arange(len(models)), xerr=np.nan_to_num(errs), fmt="none", ecolor=ps.INK,
                    elinewidth=1, capsize=2.5)
    for yi, (v, e) in enumerate(zip(vals, np.nan_to_num(errs))):
        ax.text(max(v + e, v) + 0.03, yi, f"{v:+.2f}", va="center", fontsize=7.5, color=ps.INK_2)
    ax.set_yticks(np.arange(len(models)), [model_label(m, " ") for m in models], fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(0, np.nanmin(vals - errs) * 1.1), np.nanmax(vals + errs) * 1.2)
    ax.set_xlabel("MAE increase under leave-study-out (years)")
    ax.set_title("Study-shift gap (LSO - random)")
    ps.panel_label(ax, "b")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


# Files a run writes into its output folder (pilot and --final runs).
RUN_OUTPUTS = ("predictions.csv.gz", "predictions_partial.csv.gz", "folds.csv", "metrics_summary.csv",
               "bench_predictions.csv.gz", "fits.csv", "config.json")


def check_output_folder(out, fig_path, args) -> None:
    """Stop if ``out`` (or the run's figure) already holds outputs of an earlier run.

    Without this check a teammate's first run with the default empty --out-tag would
    replace the tracked results/gnn_pilot/. Allowed: --overwrite; --plot-only and
    --summarize-only, which only redo the figure and metrics from the saved predictions;
    and --resume when ``out`` holds a stopped run:

    * pilot: its checkpoint files, or no finished run at all (a run killed before its
      first complete checkpoint: the folds run again). Finished means predictions.csv.gz,
      metrics_summary.csv, config.json or the figure exists (the tracked
      results/gnn_pilot_tune_*/ keep their predictions.csv.gz in the Data folder).
    * --final: no config.json, which is written last. It runs again from the first seed.
    """
    if args.overwrite or args.plot_only or args.summarize_only:
        return
    stopped = (out / "folds.csv").exists() and (out / "predictions_partial.csv.gz").exists()
    finished = (any((out / f).exists() for f in ("predictions.csv.gz", "metrics_summary.csv", "config.json"))
                or fig_path.exists())
    if args.resume and not args.final and (stopped or not finished):
        return  # continue the stopped run, or run again one killed before its first complete checkpoint
    final_done = (out / "config.json").exists()   # --final writes config.json last
    if args.resume and args.final and not final_done:
        return  # a stopped --final run: it runs again from the first seed
    found = [out / f for f in RUN_OUTPUTS if (out / f).exists()] + sorted(out.glob("models_s*.pt"))
    if not args.final and fig_path.exists():
        found.append(fig_path)
    if not found:
        return
    where = f"{out.parent.name}/{out.name}"
    names = ", ".join(p.name for p in found)
    if args.final and final_done:
        todo = "--resume reruns only a stopped --final run (no config.json). " if args.resume else ""
        todo += "It holds a finished --final run: pick a new folder with --out-tag, or add --overwrite to replace it."
    elif args.final:
        todo = ("It holds a stopped --final run (no config.json, which is written last): add --resume to run it "
                "again from the first seed, pick a new folder with --out-tag, or add --overwrite to start again.")
    elif stopped or not finished:
        todo = ("It holds a stopped run: add --resume to continue it, pick a new folder with --out-tag, "
                "or add --overwrite to start again.")
    else:
        todo = "--resume has no stopped run to continue there. " if args.resume else ""
        todo += ("Pick a new folder with --out-tag, redo only the metrics or figure with --summarize-only or "
                 "--plot-only, or add --overwrite to replace them.")
    raise SystemExit(f"{where} already holds outputs of an earlier run ({names}); this run would replace "
                     f"them. {todo} Example: --out-tag _<initials>_<topic> writes results/gnn_"
                     f"{'final' if args.final else 'pilot'}_<initials>_<topic>/.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=list(PROTOCOLS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), help="see the model names above")
    ap.add_argument("--final", action="store_true", help="train on all samples, predict the benchmark")
    ap.add_argument("--k", type=int, default=2000, help="CpGs (graph nodes) per fold")
    ap.add_argument("--max-missing", type=float, default=0.10)
    ap.add_argument("--threshold", type=float, default=0.45, help="|r| needed for a co-methylation edge")
    ap.add_argument("--max-degree", type=int, default=10, help="strongest partners kept per CpG")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4, help="GAT attention heads")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=512,
                    help="samples per forward pass when predicting, also on validation rows (memory; it can change "
                         "float rounding, about 1e-5 years, and so in a near tie the early-stopping epoch; "
                         "PNA/GAT may need less)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--res-lr", type=float, default=1e-4, help="learning rate of correction models")
    ap.add_argument("--res-weight-decay", type=float, default=1e-2)
    ap.add_argument("--res-patience", type=int, default=40)
    ap.add_argument("--lgbm-rounds", type=int, default=3000)
    ap.add_argument("--lgbm-jobs", type=int, default=6)
    ap.add_argument("--cell", default="0", choices=INPUTS["cell"], help="default for models without @cell=")
    ap.add_argument("--icc", default="none", choices=INPUTS["icc"], help="default for models without @icc=")
    ap.add_argument("--cell-reference", default="reinius", choices=["reinius", "salas"])
    ap.add_argument("--cov-clip", type=float, default=0.0,
                    help="clip standardized covariates to +-this many SDs (0 = no clipping)")
    ap.add_argument("--icc-source", default="sugden", choices=["sugden", "zhang", "bose"])
    ap.add_argument("--icc-gammas", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0],
                    help="reliability exponents tried by enet@icc (0 = ElasticNet)")
    ap.add_argument("--smooth-lams", nargs="+", type=float, default=[0.0, 0.25, 0.5, 1.0],
                    help="neighbor-mixing strengths tried by senet (0 = ElasticNet)")
    ap.add_argument("--sample-norm", default="none", choices=["none", "quantile"],
                    help="quantile-normalize every sample to the mean distribution of the inner-train rows "
                         "(all models; ``sample_quantiles``)")
    ap.add_argument("--qnorm-part", default="both", choices=["both", "selection", "values"],
                    help="with --sample-norm quantile: normalize for the CpG screen and the model inputs (both), "
                         "for the screen only (models see raw values), or for the inputs only (raw screen)")
    ap.add_argument("--bench-drop-low-coverage", action="store_true",
                    help="--final --sample-norm quantile: leave out benchmark samples with < 95%% of the common "
                         "CpGs observed (the 27K arrays, GSE156994 and GSE214297) instead of stopping")
    ap.add_argument("--device", default=default_device(),
                    help="'cuda' or 'cpu' (default: cuda if PyTorch sees an NVIDIA GPU, else cpu)")
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.0,
                    help="cap PyTorch's caching allocator at this fraction of the card (0 = no cap). The "
                         "CUDA context (about 0.5 GB) comes on top. Memory only: results differ no more than "
                         "two uncapped runs do. Without a cap the cache of a long PNA run grew to 13 GB and "
                         "spilled into system RAM when another job used the GPU")
    ap.add_argument("--out-tag", default="",
                    help="suffix of the output folder and figure, e.g. _<initials>_<topic> "
                         "(results/gnn_pilot_<initials>_<topic>/)")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--summarize-only", action="store_true", help="recompute metrics from predictions.csv.gz")
    ap.add_argument("--resume", action="store_true",
                    help="skip outer folds a stopped run already finished (--final: run a stopped run again "
                         "from the first seed)")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace the outputs of an earlier run in the output folder (otherwise the run stops). "
                         "Old files that this run does not write again stay, e.g. models_s3.pt after a 3-seed "
                         "--final run; delete the folder first to start clean")
    args = ap.parse_args()
    if args.qnorm_part != "both" and args.sample_norm != "quantile":
        ap.error("--qnorm-part needs --sample-norm quantile")
    for m in args.models:
        parse_model(m), model_args(m, args)             # fail early on a typo
    if args.gpu_mem_fraction and args.device.startswith("cuda") and torch.cuda.is_available():
        # At the cap the caching allocator frees its unused blocks and retries before it fails.
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)

    out = RESULTS_DIR / f"gnn_{'final' if args.final else 'pilot'}{args.out_tag}"
    fig_path = FIGURES_DIR / f"fig_gnn_pilot{args.out_tag}.png"
    check_output_folder(out, fig_path, args)
    out.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        pred = pd.read_csv(out / "predictions.csv.gz")
        pred["age_group"] = pd.Categorical(pred["age_group"], categories=AGE_LABELS, ordered=True)
        print(summarize(pred, out).round(3).to_string(index=False))
        return
    if args.plot_only:
        config = out / "config.json"
        make_figure(out, fig_path, json.loads(config.read_text())["models"] if config.exists() else args.models)
        return

    t0 = time.time()
    # X stays on the CPU (memory-mapped, shared through the OS file cache). Only column
    # blocks and the selected CpGs go to the GPU: the full matrix (5.4 GB) on a 16 GB
    # card left too little room, and Windows then spills GPU memory into system RAM.
    # X stays a numpy memmap so the readers can release its pages after each block
    # (memmap_pages.py); as a torch tensor it held all 5.4 GB in the working set.
    X, cpg_names, samples = load_common_matrix(mmap=True)
    # read-only memmap wrapped by torch.from_numpy inside the readers: we never write to X
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    print(f"mapped X {tuple(X.shape)} (CPU; compute on {args.device}) in {time.time() - t0:.0f}s", flush=True)
    margs = [model_args(m, args) for m in args.models]
    feats = {}
    if any(a.cell != "0" for a in margs):
        from cell_composition import load_cell_composition

        feats["cov"] = load_cell_composition("train", args.cell_reference).reindex(samples.index).to_numpy()
        print(f"cell proportions ({args.cell_reference}): {np.isnan(feats['cov']).any(axis=1).sum()} rows "
              "missing", flush=True)
    if any(a.icc != "none" for a in margs):
        from probe_reliability import load_probe_reliability

        feats["icc"] = load_probe_reliability(cpg_names, source=args.icc_source).to_numpy()
        print(f"probe reliability ({args.icc_source}): {np.isnan(feats['icc']).mean():.1%} of CpGs missing",
              flush=True)

    if args.sample_norm == "quantile":
        from sample_quantiles import load_sample_quantiles

        feats["qnorm"] = load_sample_quantiles("train")
        if len(feats["qnorm"]) != X.shape[0]:
            raise RuntimeError("sample_quantiles_train.npy does not match the matrix; rerun src/sample_quantiles.py")
        if args.final:
            feats["qnorm_bench"] = load_sample_quantiles("bench")

    all_pred, all_info = [], []
    if args.final:
        from build_bench_matrix import load_bench_matrix

        Xb, bench_cpgs, bench = load_bench_matrix()
        assert bench_cpgs == cpg_names, "benchmark and training CpG columns differ"
        if "qnorm_bench" in feats:
            from sample_quantiles import observed_fraction

            if len(feats["qnorm_bench"]) != Xb.shape[0]:
                raise RuntimeError("sample_quantiles_bench.npy does not match the matrix; rerun src/sample_quantiles.py")
            # A sample's quantile function uses its observed CpGs only. Samples that miss many
            # common CpGs (27K arrays: 92%) describe another CpG set than the training target,
            # and the map distorts them (e.g. beta 0.05 -> 0.6).
            low = bench[observed_fraction(Xb) < 0.95]
            if len(low) and not args.bench_drop_low_coverage:
                raise SystemExit("--sample-norm quantile is not valid for benchmark samples with < 95% of the "
                                 f"common CpGs observed: {low.DatasetID.value_counts().to_dict()} "
                                 "(--bench-drop-low-coverage leaves them out)")
            # Predicted with the rest (each sample is mapped on its own), then left out of the output.
            feats["bench_drop"] = set(low.index)
            print(f"leaving out {len(low)} benchmark samples with < 95% of the common CpGs observed "
                  f"({low.DatasetID.nunique()} studies)", flush=True)
        if "cov" in feats:
            feats["bench_cov"] = load_cell_composition("bench", args.cell_reference).reindex(bench.index).to_numpy()
        if args.resume:
            print("resume: a --final run has no fold checkpoints; it runs again from the first seed", flush=True)
        for seed in args.seeds:
            p, info = run_final(X, cpg_names, samples, cohorts, donors, Xb, bench, seed, args, out, feats=feats)
            all_pred.append(p[~p.SampleID.isin(feats.get("bench_drop", ()))])
            all_info += info
            pd.DataFrame(all_info).to_csv(out / "fits.csv", index=False)
            pd.concat(all_pred).to_csv(out / "bench_predictions.csv.gz", index=False)
        (out / "config.json").write_text(json.dumps({**vars(args), "runtime_min": round((time.time() - t0) / 60, 1)},
                                                    indent=2))
        print(f"done in {(time.time() - t0) / 60:.1f} min")
        return

    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"
    done = set()
    if args.resume and (out / "folds.csv").exists() and (out / "predictions_partial.csv.gz").exists():
        # Keep the outer folds that a stopped run finished for every requested model.
        prev_info = pd.read_csv(out / "folds.csv")
        prev_pred = pd.read_csv(out / "predictions_partial.csv.gz", float_precision="round_trip")  # exact floats
        prev_info = prev_info[prev_info.model.isin(args.models)]
        n_models = prev_info.groupby(["protocol", "seed", "fold"]).model.nunique()
        # A fold also needs its saved predictions: runs before 2026-10-16 wrote folds.csv first.
        saved = prev_pred[prev_pred.model.isin(args.models)].groupby(["protocol", "seed", "fold"]).model.nunique()
        done = {k for k, v in n_models.items() if v == len(set(args.models)) and saved.get(k, 0) == v}
        keep = lambda d: d[[k in done for k in zip(d.protocol, d.seed, d.fold)]]  # noqa: E731
        all_info = keep(prev_info).to_dict("records")
        base_cols = ["SampleID", "protocol", "seed", "fold", "model", "pred"]
        all_pred = [keep(prev_pred.loc[prev_pred.model.isin(args.models), base_cols])]
        print(f"resume: {len(done)} outer folds already done", flush=True)
    for seed in args.seeds:
        for protocol in args.protocols:
            for fold in args.folds:
                if (protocol, seed, fold) in done:
                    continue
                p, info = run_fold(X, cpg_names, samples, cohorts, donors, folds, protocol, seed, fold, args,
                                   feats=feats)
                all_pred.append(p)
                all_info += info
                # Checkpoint: predictions first, then folds.csv, so every fold in folds.csv has its
                # predictions (--resume keeps the folds listed in folds.csv).
                pd.concat(all_pred).to_csv(out / "predictions_partial.csv.gz", index=False)
                pd.DataFrame(all_info).to_csv(out / "folds.csv", index=False)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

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


def run_cli() -> None:
    """main() with distinct exit codes for the failures a queue must handle differently."""
    codes = ((FloatingPointError, EXIT_NON_FINITE, "a non-finite prediction"),
             (nx.NetworkXAlgorithmError, EXIT_REWIRING, "the degree-preserving rewiring failed"),
             (EvalOutOfMemoryError, EXIT_EVAL_OOM, "GPU memory ran out while predicting"),
             (torch.OutOfMemoryError, EXIT_TRAIN_OOM, "GPU memory ran out while training"))
    try:
        main()
    except tuple(c for c, _, _ in codes) as e:
        traceback.print_exc()
        code, what = next((n, w) for c, n, w in codes if isinstance(e, c))
        print(f"STOPPED (exit {code}): {what}", flush=True)
        raise SystemExit(code)


if __name__ == "__main__":
    run_cli()
