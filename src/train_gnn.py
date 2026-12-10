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
         GNN push, secondary family (sealed push runs only until the F2 freeze):
         signed     the co-methylation graph as 2 relations, r > 0 and r < 0; every GNN
                    layer has one conv per relation (relational layers; not for genet,
                    senet or rgcn)
         signed_rewired, signed_er, signed_empty  every relation rewired, replaced by an
                    Erdos-Renyi graph, or emptied, as for typed (controls)
         signed_shuffled  the same CpG pairs with their signs moved between pairs (control)
         ageadj     co-methylation of what age does not explain: |r| >= threshold between
                    the residuals of an OLS fit of each CpG on inner-train age
         ageadj_rewired, ageadj_er, ageadj_empty  its controls, as for the real graph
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

GNN push (S0, reports/plan/plan_gnn_push.md): the sealed mode flags (--val-only, --smoke,
--outer-after-f2, with --rotations, --reps, ...) and the new per-model knobs (--huber,
--mlp-width, ..., see ``PUSH_KNOBS``) are parsed; the sealed runs are :func:`main_push` (C4). A
knob in ``PENDING_KNOBS`` stops the run until its component lands. Until the F2 freeze, pilot and
--final runs refuse every push knob, a per-model k and every new graph kind
(:func:`check_pilot_closed`): they score test rows, and development makes no new test result.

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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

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
from graphs import (CorrelationGraph, age_adjusted_graph, graph_stats, laplacian_pe, random_graph_like,
                    rewire_degree_preserving, shuffle_relations, signed_relations, stack_relations)
from metrics import grouped_metrics
from splits import make_folds

NO_GRAPH_ARCHS = ("enet", "lgbm", "mlp")
GRAPH_ARCHS = ("genet", "senet") + CONVS
GRAPHS = ("comethyl", "rewired", "er", "empty", "prior", "prior_rewired", "typed", "typed_rewired",
          "typed_er", "typed_empty", "typed_shuffled",
          "signed", "signed_rewired", "signed_er", "signed_empty", "signed_shuffled",   # C7, secondary family
          "ageadj", "ageadj_rewired", "ageadj_er", "ageadj_empty")
TYPED_GRAPHS = tuple(g for g in GRAPHS if g.startswith("typed"))
SIGNED_GRAPHS = tuple(g for g in GRAPHS if g.startswith("signed"))   # relational layers, 2 relations
AGEADJ_GRAPHS = tuple(g for g in GRAPHS if g.startswith("ageadj"))   # need the inner-train ages
# Signed graphs need one conv per sign. genet and senet already use the sign of r
# (signed_norm_adjacency), so a signed graph would give the same fit as the plain one; rgcn has
# relation weights of its own, so it takes no relational layers (make_conv refuses it).
RELATIONAL_ARCHS = tuple(c for c in CONVS if c != "rgcn")
DEFAULT_MODELS = ("enet", "mlp", "gcn", "gcn_rewired", "gcn_er", "gcn_empty", "enet+mlp", "enet+gcn")
PROTOCOLS = ("random", "lso")
ARCH_LABELS = {"enet": "ElasticNet", "lgbm": "LightGBM", "mlp": "MLP", "genet": "Graph-EN",
               "senet": "Smoothed EN", "gcn": "GCN",
               "sage": "GraphSAGE", "gin": "GIN", "graphconv": "GraphConv", "gat": "GAT", "pna": "PNA",
               "rgcn": "RGCN"}
GRAPH_LABELS = {"comethyl": "real graph", "rewired": "rewired", "er": "Erdos-Renyi", "empty": "no edges",
                "prior": "gene/STRING", "prior_rewired": "gene/STRING rewired", "typed": "typed edges",
                "typed_rewired": "typed, rewired", "typed_er": "typed, Erdos-Renyi", "typed_empty": "typed, no edges",
                "typed_shuffled": "typed, relations shuffled",
                "signed": "signed (r > 0, r < 0)", "signed_rewired": "signed, rewired",
                "signed_er": "signed, Erdos-Renyi", "signed_empty": "signed, no edges",
                "signed_shuffled": "signed, signs shuffled", "ageadj": "age-adjusted",
                "ageadj_rewired": "age-adjusted, rewired", "ageadj_er": "age-adjusted, Erdos-Renyi",
                "ageadj_empty": "age-adjusted, no edges"}


# PNA scales its aggregates by log(degree + 1) / mean log(degree + 1) over a degree histogram fixed
# at construction. Controls use the histogram of the graph they are made from: then all arms have
# the same constants and differ only in edges, and the empty graph does not give 0 / 0 (NaN).
PNA_DEG_FROM = {"rewired": "comethyl", "er": "comethyl", "empty": "comethyl", "prior_rewired": "prior",
                "typed_rewired": "typed", "typed_er": "typed", "typed_empty": "typed", "typed_shuffled": "typed",
                "signed_rewired": "signed", "signed_er": "signed", "signed_empty": "signed",
                "signed_shuffled": "signed", "ageadj_rewired": "ageadj", "ageadj_er": "ageadj",
                "ageadj_empty": "ageadj"}

# Seed offsets of the control graphs of the push's graph kinds (C7), added to the unit's graph_seed;
# relation r of a signed control adds 1_000_000 * r more. Each kind and relation has its own block
# of 1,000,000, away from the pilot's offsets (0-2, and 1,000,000 x r for typed_er) and below the
# next rotation's block (10,000,000): no control reuses the draw of another kind or unit (S0
# critique finding 22; with one seed, a signed_er relation would be a subset or superset of the er
# graph, since erdos_renyi_graph thresholds the same uniform draws).
C7_SEED_OFFSETS = {"signed_rewired": 3_000_000, "signed_er": 5_000_000, "signed_shuffled": 7_000_000,
                   "ageadj_rewired": 8_000_000, "ageadj_er": 9_000_000}


def c7_control_seeds(gseed: int) -> dict:
    """{(kind, relation): seed} of the C7 control graphs of a unit with graph seed ``gseed``.

    Relation is 0 or 1 for the signed rewired and Erdos-Renyi graphs (one draw per sign), and
    None for the draws of a whole graph (signed_shuffled, ageadj_rewired, ageadj_er).
    """
    out = {}
    for kind, offset in C7_SEED_OFFSETS.items():
        if kind in ("signed_rewired", "signed_er"):
            out.update({(kind, r): gseed + offset + 1_000_000 * r for r in (0, 1)})
        else:
            out[(kind, None)] = gseed + offset
    return out


TUNABLE = (                  # numeric settings a model name can set with @key=value
    "lr",
    "weight_decay",
    "dropout",
    "hidden",
    "layers",
    "heads",
    "epochs",
    "patience",
    "batch",
    "res_lr",
    "res_weight_decay",
    "res_patience",
    "lgbm_rounds",
    "k",                     # per model only in sealed push runs (C4); fit_models refuses it
    "huber",
    "cohort_weight",
    "cosine",
    "noise",
    "skip_l1",
    "skip_wd",
    "skip_init",
    "rank",
    "readout_hidden",
    "mlp_width",
    "mlp_depth",
    "lap_pe",
    "lgbm_leaves",
    "lgbm_lr",
    "lgbm_colsample",
)
INPUTS = {"cell": ("0", "1", "skip"), "icc": ("none", "real", "shuffled")}   # per-model input settings (strings)

# Per-model knobs of the GNN push (S0) and their defaults, which give the pilot's behavior.
# Each is also a run-level flag (--huber, --mlp-width, ...). The S0 component that writes its
# code is in PENDING_KNOBS until it lands.
PUSH_KNOBS = {
    "huber": 0.0,            # Huber delta in target-SD units; 0 = MSE
    "cohort_weight": 0.0,    # row weight n_cohort^-a; 0 = every row weight 1
    "cosine": 0,             # 1 = cosine learning-rate schedule
    "noise": 0.0,            # SD of Gaussian noise added to training inputs; 0 = none
    "skip_l1": 0.0,          # L1 penalty on the skip weights
    "skip_wd": -1.0,         # weight decay of the skip; -1 = same as the other weights
    "skip_init": 0,          # 1 = the skip starts at the in-run ElasticNet
    "rank": 0,               # rank of a low-rank GNN readout; 0 = full N x H
    "readout_hidden": 0,     # width of an MLP readout of the GNN; 0 = off
    "mlp_width": 256,        # first MLP width (see mlp_widths)
    "mlp_depth": 2,          # MLP hidden layers
    "lap_pe": 0,             # Laplacian eigenvectors per node; 0 = off
    "lgbm_leaves": 15,       # LightGBM num_leaves
    "lgbm_lr": 0.03,         # LightGBM learning_rate
    "lgbm_colsample": 0.3,   # LightGBM colsample_bytree
}

# Knobs whose code is not written yet: model_args refuses a non-default value, so no knob is a
# silent no-op. Each component deletes only its own lines when its code lands.
PENDING_KNOBS: dict[str, str] = {}   # empty since C5-C7 and C13 landed

# Which models each per-model setting acts on (S0 amendment 6: a setting that does not act on
# its model is refused, so two configs never differ only in an ignored value).
#   all: every model; nn: MLP and GNNs, standalone or "enet+"; net: standalone MLP and GNNs
#   ("enet+" corrections train with the res_* settings, and their skip starts at zero);
#   res: "enet+" corrections only; gnn: GNN layers; gat: GAT only; mlp: MLP only; lgbm: LightGBM.
KNOB_SCOPE = {
    "lr": "net", "weight_decay": "net", "patience": "net",
    "res_lr": "res", "res_weight_decay": "res", "res_patience": "res",
    "dropout": "nn", "epochs": "nn", "batch": "nn",
    "hidden": "gnn", "layers": "gnn", "heads": "gat",
    "lgbm_rounds": "lgbm", "lgbm_leaves": "lgbm", "lgbm_lr": "lgbm", "lgbm_colsample": "lgbm",
    "k": "all",
    "huber": "nn", "cohort_weight": "nn", "cosine": "nn", "noise": "nn", "skip_l1": "nn", "skip_wd": "nn",
    "skip_init": "net",
    "rank": "gnn", "readout_hidden": "gnn", "lap_pe": "gnn",
    "mlp_width": "mlp", "mlp_depth": "mlp",
}

# The pilot's graph kinds (GRAPHS at commit 035c38c). Keep this list as it is: the push's new
# kinds (signed and age-adjusted graphs, C7) go into GRAPHS only. Pilot and --final runs refuse
# every other kind before F2, whatever its name (check_pilot_closed).
PILOT_GRAPHS = ("comethyl", "rewired", "er", "empty", "prior", "prior_rewired", "typed", "typed_rewired",
                "typed_er", "typed_empty", "typed_shuffled")

# Run-level flags of sealed push runs (C4) and their defaults. A pilot run would ignore them,
# so they need a push mode (check_pilot_closed).
PUSH_RUN_FLAGS = {"rotations": [0, 1, 2], "reps": [0], "shared_ids": None, "fold_models": None, "family": None,
                  "stage": None, "label_secondary": False}
PUSH_STAGES = ("S1", "S2", "S3", "S4", "smoke")
PILOT_SEEDS = (0, 1, 2)    # --seeds default: the pilot's fold seeds
INNER_SEEDS = (0, 1)       # S1-S4 run on lso_s0 and lso_s1, the fold seeds of the nested test (08:02)


def knob_applies(key: str, residual: bool, arch: str) -> bool:
    """True if the per-model setting ``key`` acts on a model with this arch and residual flag."""
    nn_arch = arch == "mlp" or arch in CONVS
    return {"all": True, "nn": nn_arch, "net": nn_arch and not residual, "res": nn_arch and residual,
            "gnn": arch in CONVS, "gat": arch == "gat", "mlp": arch == "mlp",
            "lgbm": arch == "lgbm"}[KNOB_SCOPE[key]]


def model_args(name: str, args: argparse.Namespace) -> argparse.Namespace:
    """Copy of ``args`` with the ``@key=value,...`` settings of a model name applied.

    Raises ValueError for a setting that does not act on this model (``KNOB_SCOPE``) or a
    non-integer value of an integer setting (``mlp@cosine=0.5``), and NotImplementedError for a
    push knob whose code has not landed yet (``PENDING_KNOBS``).
    """
    _, _, spec = name.partition("@")
    out = copy.copy(args)
    for key, choices in INPUTS.items():
        if not hasattr(out, key):
            setattr(out, key, choices[0])
    explicit = []
    for item in filter(None, spec.split(",")):
        key, _, value = item.partition("=")
        if key in INPUTS:
            if value not in INPUTS[key]:
                raise ValueError(f"{name}: {key}={value!r}; choose from {INPUTS[key]}")
            setattr(out, key, value)
            continue
        if key not in TUNABLE:
            raise ValueError(f"{name}: {key!r} cannot be set per model; choose from {TUNABLE + tuple(INPUTS)}")
        current = getattr(args, key) if hasattr(args, key) else PUSH_KNOBS.get(key, 0.0)
        number = float(value)
        if isinstance(current, int) and not number.is_integer():
            raise ValueError(f"{name}: {key}={value} must be a whole number (an integer setting is not rounded)")
        setattr(out, key, type(current)(number) if isinstance(current, int) else number)
        explicit.append(key)
    residual, arch, _ = parse_model(name)
    if out.cell != "0" and arch == "genet":
        raise ValueError(f"{name}: genet takes no covariates")
    if out.cell == "skip" and arch not in ("mlp",) + CONVS:
        raise ValueError(f"{name}: cell=skip is for neural nets (linear models and trees use cell=1)")
    if out.icc != "none" and arch in ("lgbm", "mlp", "genet"):
        raise ValueError(f"{name}: icc is defined for enet, senet and GNNs only")
    for key in explicit:
        if not knob_applies(key, residual, arch):
            raise ValueError(f"{name}: {key} does not act on this model (scope {KNOB_SCOPE[key]!r}, see "
                             "KNOB_SCOPE); \"enet+\" models take res_lr, res_weight_decay and res_patience")
    for key, component in PENDING_KNOBS.items():
        if getattr(out, key, PUSH_KNOBS[key]) != PUSH_KNOBS[key]:
            raise NotImplementedError(f"{name}: {key}={getattr(out, key)} lands with {component}")
    check_nn_options(name, out, residual, arch)         # fit_nn's training options (C5)
    check_model_options(name, out, residual, arch)      # model options (C6)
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
        if graph in SIGNED_GRAPHS and arch not in RELATIONAL_ARCHS:
            raise ValueError(f"{name}: signed graphs are for GNNs with one conv per sign {RELATIONAL_ARCHS}")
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


def check_unit(rep: int, rotation: int) -> None:
    """Stop on a model-seed rep or inner rotation outside 0-9 (the seed formulas below need it)."""
    if not (0 <= rep <= 9 and 0 <= rotation <= 9):
        raise ValueError(f"rep {rep} and rotation {rotation} must be in 0-9 (seed blocks would overlap)")


def model_seed(name: str, seed: int, fold: int, rep: int = 0, rotation: int = 0) -> int:
    """Seed shared by all models with the same arch and residual flag (paired graph controls).

    The graph is not part of the seed, so the arms of one model differ only in the graph.
    ``rep`` (model-seed rep) and ``rotation`` (inner rotation) are for sealed push runs; rep 0 and
    rotation 0 give the pilot's seed. Per arch the seeds of seeds 0-9, folds 0-4, rotations 0-9
    and reps 0-9 are all distinct (seed and fold stay below 1,000,000) and below 2^31.
    """
    check_unit(rep, rotation)
    residual, arch, _ = parse_model(name)
    return (100_000 * seed + 100 * fold + zlib.crc32(f"{residual}{arch}".encode()) % 97
            + 1_000_000 * rotation + 10_000_000 * rep)


def graph_seed(seed: int, fold: int, rep: int = 0, rotation: int = 0) -> int:
    """Seed of the control graphs (rewired, Erdos-Renyi, ...) of one unit; rep 0, rotation 0: pilot.

    ``build_graphs`` adds up to 2,000,000 for the typed Erdos-Renyi relations and up to 9,000,000
    for the push's graph kinds (``C7_SEED_OFFSETS``), which stays below the next rotation's block
    (10,000,000), so no unit draws another unit's graph.
    """
    check_unit(rep, rotation)
    return 10_000 * seed + fold + 10_000_000 * rotation + 100_000_000 * rep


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


LGBM_EARLY_STOP = 100    # fit_lgbm stops after this many rounds without a lower validation l2


def lgbm_round(l2) -> int:
    """fit_lgbm's rule on the validation l2 of each boosting round (index 0 = round 1).

    The first round with the lowest l2; the scan stops after ``LGBM_EARLY_STOP`` rounds without
    a strictly lower value, as LightGBM's early stopping does. Returns the index of the round.
    """
    best, pick = l2[0], 0
    for i in range(1, len(l2)):
        if l2[i] < best:
            best, pick = l2[i], i
        elif i - pick >= LGBM_EARLY_STOP:
            break
    return pick


def fit_lgbm(A_tr, y_tr, A_va, y_va, seed, args, age_va=None, cohorts_va=None):
    """LightGBM on the same CpGs; the boosting round with the lowest validation MSE.

    ``args.lgbm_leaves``, ``args.lgbm_lr`` and ``args.lgbm_colsample`` set num_leaves,
    learning_rate and colsample_bytree. Their defaults (15, 0.03, 0.3) are the pilot's values.
    LightGBM refuses a value out of range (leaves < 2, rate <= 0, a fraction outside (0, 1]) when
    the fit starts.

    With ``cohorts_va`` (push runs) the info also has ``val_mae_cohort_xsel`` (S0 amendment 11):
    on each half of the va cohorts the round is chosen by this fit's rule (:func:`lgbm_round` on
    the l2 of the transformed age), and the other half is scored in years (``age_va``). The
    prediction after each round is the sum of the first trees, so no extra fit is needed. After
    early stopping LightGBM keeps only the trees up to the chosen round, so a half chooses among
    those rounds.
    """
    import lightgbm as lgb

    model = lgb.LGBMRegressor(n_estimators=args.lgbm_rounds, learning_rate=args.lgbm_lr,
                              num_leaves=args.lgbm_leaves, min_child_samples=20, subsample=0.8, subsample_freq=1,
                              colsample_bytree=args.lgbm_colsample, reg_lambda=1.0, random_state=seed,
                              n_jobs=args.lgbm_jobs, verbose=-1)
    model.fit(A_tr.cpu().numpy(), y_tr, eval_X=(A_va.cpu().numpy(),), eval_y=(y_va,),
              callbacks=[lgb.early_stopping(LGBM_EARLY_STOP, verbose=False)])
    info = {"best_epoch": int(model.best_iteration_)}
    if cohorts_va is not None:
        booster, X_va = model.booster_, A_va.cpu().numpy()
        rounds = np.cumsum([booster.predict(X_va, start_iteration=i, num_iteration=1)
                            for i in range(booster.current_iteration())], axis=0)   # [rounds, va rows]
        info["val_mae_cohort_xsel"] = xsel_cohort_mae(horvath_inverse(rounds, ADULT_AGE), age_va, cohorts_va,
                                                      pick=lgbm_round, loss=(rounds - np.asarray(y_va)) ** 2)
    return (lambda A: model.predict(A.cpu().numpy())), info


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


# Training options of fit_nn (component C5). The MLP and the GNNs share fit_nn, so they share
# every option (the matched budget, plan section 4). Each option's default gives the pilot's
# training exactly (tests/test_golden_c0.py).
MIN_GAIN = 1e-4     # years: a later epoch must beat the best so far by more than this
NN_OPTIONS = ("huber", "cohort_weight", "cosine", "noise", "skip_l1", "skip_wd")


def check_nn_options(name: str, args, residual: bool, arch: str) -> None:
    """Stop on a training option of fit_nn that is out of range, or that a push run would ignore.

    Called by :func:`model_args`, so a bad setting stops a run before any data is loaded. A
    cosine schedule runs every epoch (fit_nn sets patience = epochs, S0 amendment 10). In a
    sealed push run its patience (``res_patience`` for "enet+" models) must therefore be at least
    the epochs: a smaller one would be ignored, and two configs that differ only in it would be
    the same fit with two config_ids.
    """
    if not (arch == "mlp" or arch in CONVS):
        return
    value = {key: getattr(args, key, PUSH_KNOBS[key]) for key in NN_OPTIONS}
    bad = [f"{key}={value[key]} (must be >= 0)" for key in ("huber", "cohort_weight", "noise", "skip_l1")
           if not value[key] >= 0]
    if value["cosine"] not in (0, 1):
        bad.append(f"cosine={value['cosine']} (0 or 1)")
    if not (value["skip_wd"] >= 0 or value["skip_wd"] == -1):
        bad.append(f"skip_wd={value['skip_wd']} (>= 0, or -1 for the same decay as the other weights)")
    if bad:
        raise ValueError(f"{name}: {', '.join(bad)}")
    key = "res_patience" if residual else "patience"
    patience, epochs = getattr(args, key, None), getattr(args, "epochs", None)
    if value["cosine"] == 1 and push_mode(args) and None not in (patience, epochs) and patience < epochs:
        raise ValueError(f"{name}: cosine=1 runs every epoch (patience = epochs, S0 amendment 10), but {key}="
                         f"{patience} < epochs={epochs}; set {key}={epochs}")


def row_weights(cohorts_tr: np.ndarray, a: float) -> np.ndarray | None:
    """Training-row weights n_cohort^-a, mean 1 over the inner-train rows; None for a = 0 (all 1).

    ``cohorts_tr`` holds the cohort label of each inner-train row. a = 1 gives every cohort the
    same total weight; a = 0.5 is halfway (on a log scale) between that and equal rows.
    """
    if a == 0:
        return None
    _, inv, counts = np.unique(np.asarray(cohorts_tr).astype(str), return_inverse=True, return_counts=True)
    w = counts[inv.reshape(-1)].astype(np.float64) ** -float(a)
    return w / w.mean()


def nn_loss(pred: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None, huber: float = 0.0) -> torch.Tensor:
    """fit_nn's training loss on standardized targets: squared error, or Huber with delta ``huber``.

    The Huber loss is taken times 2 (e^2 for |e| <= delta, 2 delta |e| - delta^2 beyond), so small
    errors give the same gradients as the squared error, and the gradient clipping and
    ``skip_l1`` act on both losses alike. ``w``: per-row weights (:func:`row_weights`); the loss is
    the batch mean of w times the per-row loss. With huber 0 and no weights this is exactly
    ``mse_loss`` (the pilot's loss).
    """
    F = torch.nn.functional
    if w is None:
        return 2 * F.huber_loss(pred, y, delta=huber) if huber > 0 else F.mse_loss(pred, y)
    per_row = (2 * F.huber_loss(pred, y, reduction="none", delta=huber) if huber > 0
               else F.mse_loss(pred, y, reduction="none"))
    return (w * per_row).mean()


def nn_param_groups(model, skip_wd: float):
    """AdamW parameters: one group (skip_wd < 0, the pilot), or the skip in a group of its own.

    With ``skip_wd >= 0``, skip.weight and skip.bias get weight decay ``skip_wd`` and the other
    parameters the model's weight decay. Decay pulls a skip that starts at the ElasticNet toward 0.
    """
    if skip_wd < 0:
        return model.parameters()
    skip = [model.skip.weight, model.skip.bias]
    ids = {id(p) for p in skip}
    return [{"params": [p for p in model.parameters() if id(p) not in ids]},
            {"params": skip, "weight_decay": float(skip_wd)}]


def pick_candidate(maes, patience: int | None = None) -> int:
    """fit_nn's epoch rule on validation MAEs in candidate order (index 0 = before training).

    A candidate replaces the best so far only if its MAE is lower by more than ``MIN_GAIN``.
    With ``patience``, the search stops after that many candidates in a row without a gain, as
    fit_nn's early stopping does; later candidates are not looked at. Returns the index of the
    chosen candidate (the epoch plus 1 in fit_nn).
    """
    best, pick, wait = maes[0], 0, 0
    for i in range(1, len(maes)):
        if maes[i] < best - MIN_GAIN:
            best, pick, wait = maes[i], i, 0
        else:
            wait += 1
            if patience is not None and wait >= patience:
                break
    return pick


def cohort_halves(cohorts) -> np.ndarray:
    """Split validation rows into two halves of whole cohorts: 0 or 1 per row.

    The cohorts, sorted by size (largest first, ties by label), are dealt to half 0 and half 1
    in turn. So the halves differ by at most one cohort and are close in rows, and the split
    depends on the labels and sizes only (not on the row order or a seed).
    """
    labels, inv, counts = np.unique(np.asarray(cohorts).astype(str), return_inverse=True, return_counts=True)
    order = sorted(range(len(labels)), key=lambda i: (-counts[i], labels[i]))
    half = np.empty(len(labels), dtype=np.int64)
    half[order] = np.arange(len(labels)) % 2
    return half[inv.reshape(-1)]


def xsel_cohort_mae(preds, age, cohorts, pick: Callable = pick_candidate, loss=None) -> float:
    """Cohort-mean MAE (years) when the candidate is chosen on the other half of the cohorts.

    S0 amendment 11: the standard inner score chooses the epoch (or alpha) on the same va rows
    that it scores. Here the va cohorts are split in two (:func:`cohort_halves`). On each half the
    candidate is chosen by ``pick`` on that half's pooled MAE, and the other half's rows are
    scored with it. The result is the mean over all va cohorts of each cohort's MAE, so every
    cohort is scored by a candidate chosen without it. It needs no extra fit. Disclosure only
    (PENDING, recommended): the gate and the selection use the standard score.

    Args:
        preds: [candidates, rows] predictions in years, in candidate order (fit_nn: before
            training, then epoch 0, 1, ...).
        age: [rows] ages in years; cohorts: [rows] cohort labels.
        pick: the selection rule on a vector of pooled MAEs (default :func:`pick_candidate`
            without patience; fit_nn passes its own patience, and the matched ElasticNet can
            pass an argmin).
        loss: optional [candidates, rows] losses; ``pick`` then gets their mean over the half's
            rows instead of the pooled MAE in years (fit_lgbm: the squared error on the
            transformed age, its own rule). The chosen candidate is still scored in years.

    Returns NaN with fewer than two cohorts.
    """
    preds, age = np.atleast_2d(np.asarray(preds, dtype=np.float64)), np.asarray(age, dtype=np.float64)
    cohorts = np.asarray(cohorts).astype(str)
    if preds.shape[1] != len(age) or len(cohorts) != len(age):
        raise ValueError(f"xsel: {preds.shape[1]} predictions, {len(age)} ages and {len(cohorts)} cohorts per row")
    choose = None if loss is None else np.atleast_2d(np.asarray(loss, dtype=np.float64))
    if choose is not None and choose.shape != preds.shape:
        raise ValueError(f"xsel: losses of shape {choose.shape} for predictions of shape {preds.shape}")
    half = cohort_halves(cohorts)
    if len(age) == 0 or half.max() == 0:
        return float("nan")
    err = np.abs(preds - age)
    choose = err if choose is None else choose
    out = np.empty(len(age))
    for h in (0, 1):
        on = half == h
        out[~on] = err[pick(choose[:, on].mean(axis=1)), ~on]
    return float(pd.Series(out).groupby(cohorts).mean().mean())


def fit_nn(model, graph, A_tr, y_tr, A_va, age_va, off_tr, off_va, y_sd, args, seed, residual=False, w_tr=None,
           cohorts_va=None):
    """AdamW on (target - offset) / y_sd; keep the epoch with the lowest validation MAE (years).

    ``graph`` is (edge_index, edge_type), both None for the MLP. ``off_*`` is the
    starting prediction in transformed-age units: the training mean for a
    standalone model, or the ElasticNet prediction for a correction model. The
    state before any training ("epoch -1") is also a candidate.

    Training options (component C5; each default gives the pilot's training, with no extra
    random draw), read from ``args``:
      huber          Huber loss with this delta in target-SD units (:func:`nn_loss`); 0 = MSE
      w_tr           per-row training weights (:func:`row_weights` of ``cohort_weight``)
      cosine         1 = cosine learning-rate schedule to 0 over all epochs, stepped after
                     every optimizer step; early stopping is then off (patience = epochs)
      noise          SD of Gaussian noise added to the CpG columns (not the covariates) of the
                     training batches; drawn from its own generator (seed + 1), so the batch
                     order and the dropout draws are those of noise 0; never at evaluation
      skip_l1        L1 penalty on the skip weights, added to the loss
      skip_wd        weight decay of the skip (:func:`nn_param_groups`); -1 = as the others
    ``cohorts_va``: the cohort label of each validation row. With it, the info also holds
    ``val_mae_cohort_xsel`` (:func:`xsel_cohort_mae`: on each half of the va cohorts, this
    epoch rule with the same patience); pilot runs do not pass it.

    Returns a function A, offset -> prediction (transformed age) and info.
    """
    torch.manual_seed(seed)
    dev = A_tr.device
    yt = torch.as_tensor((y_tr - off_tr) / y_sd, dtype=torch.float32, device=dev)
    lr, wd, patience = ((args.res_lr, args.res_weight_decay, args.res_patience) if residual
                        else (args.lr, args.weight_decay, args.patience))
    huber, noise, skip_l1, cosine, skip_wd = (getattr(args, key, PUSH_KNOBS[key])
                                              for key in ("huber", "noise", "skip_l1", "cosine", "skip_wd"))
    if cosine:
        patience = args.epochs                          # the schedule runs to its end (amendment 10)
    opt = torch.optim.AdamW(nn_param_groups(model, skip_wd), lr=lr, weight_decay=wd)
    n = len(A_tr)
    sched = None
    if cosine:
        steps = args.epochs * -(-n // args.batch)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=0.0)
    gen = None
    if noise > 0:
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed + 1)
        n_cpg = A_tr.shape[1] - model.num_covariates
    w = None if w_tr is None else torch.as_tensor(w_tr, dtype=torch.float32, device=dev)
    if w is not None and len(w) != n:
        raise ValueError(f"fit_nn: {len(w)} row weights for {n} training rows")
    path = None                                         # va predictions of every candidate (xsel)
    if cohorts_va is not None:
        if len(cohorts_va) != len(age_va):
            raise ValueError(f"fit_nn: {len(cohorts_va)} cohort labels for {len(age_va)} validation rows")
        path = []

    def val_mae():
        pred = horvath_inverse(off_va + predict_nn(model, A_va, graph, args.eval_batch).cpu().numpy() * y_sd,
                               ADULT_AGE)
        if path is not None:
            path.append(pred)
        return float(np.mean(np.abs(pred - age_va)))

    best, best_epoch, wait = val_mae(), -1, 0
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            x = A_tr[idx]
            if gen is not None:                         # a copy (index tensor), so A_tr stays clean
                x[:, :n_cpg] += noise * torch.randn(len(idx), n_cpg, generator=gen, device=dev)
            loss = nn_loss(model(x, *graph), yt[idx], None if w is None else w[idx], huber)
            if skip_l1:
                loss = loss + skip_l1 * model.skip.weight.abs().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()
        mae = val_mae()
        if mae < best - MIN_GAIN:
            best, best_epoch, wait = mae, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    predict = lambda A, off: off + predict_nn(model, A, graph, args.eval_batch).cpu().numpy() * y_sd  # noqa: E731
    info = {"best_epoch": best_epoch, "epochs_run": epoch + 1, "val_mae": best}
    if path is not None:                                # each half also stops after `patience` epochs
        info["val_mae_cohort_xsel"] = xsel_cohort_mae(np.stack(path), age_va, cohorts_va,
                                                      pick=lambda m: pick_candidate(m, patience))
    return predict, info


def build_graphs(kinds: set[str], A_tr, cpg_names: list[str], gseed: int, args, y_tr=None) -> dict:
    """Graphs over the selected CpGs, built from inner-train rows and prior knowledge only.

    ``y_tr``: the inner-train targets (transformed age), needed by the age-adjusted graphs
    (``AGEADJ_GRAPHS``); never validation or test ages. The real graphs use no seed; the controls
    use ``gseed`` (the pilot's kinds) or ``c7_control_seeds(gseed)`` (the push's kinds), so a new
    ``gseed`` (fold, rotation, rep) draws them again (P1 rule).
    Returns {kind: (edge_index, edge_type or None)} on the device of ``A_tr``; the signed kinds
    have edge types 0 (r > 0) and 1 (r < 0).
    """
    n, dev = A_tr.shape[1], A_tr.device
    cg = CorrelationGraph(args.threshold, args.max_degree).fit(A_tr)
    comethyl = cg.edge_index_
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
        out["typed"] = stack_relations(parts)
        out["typed_rewired"] = stack_relations([rewire_degree_preserving(e, n, seed=gseed + r)
                                                for r, e in enumerate(parts)])
        if "typed_er" in kinds:   # seeds far apart: gseed + r would repeat a neighboring fold's draw
            out["typed_er"] = stack_relations([random_graph_like(e, n, seed=gseed + 1_000_000 * r)
                                               for r, e in enumerate(parts)])
        if "typed_empty" in kinds:
            out["typed_empty"] = (torch.empty(2, 0, dtype=torch.long, device=dev),
                                  torch.empty(0, dtype=torch.long, device=dev))
        if "typed_shuffled" in kinds:
            out["typed_shuffled"] = shuffle_relations(*out["typed"], n, len(parts), seed=gseed)
    if kinds & set(SIGNED_GRAPHS):            # one relation per sign of r; controls per relation
        seeds, signs = c7_control_seeds(gseed), signed_relations(cg)
        out["signed"] = stack_relations(signs)
        if "signed_rewired" in kinds:
            out["signed_rewired"] = stack_relations([rewire_degree_preserving(e, n, seed=seeds["signed_rewired", r])
                                                     for r, e in enumerate(signs)])
        if "signed_er" in kinds:
            out["signed_er"] = stack_relations([random_graph_like(e, n, seed=seeds["signed_er", r])
                                                for r, e in enumerate(signs)])
        if "signed_empty" in kinds:
            out["signed_empty"] = (torch.empty(2, 0, dtype=torch.long, device=dev),
                                   torch.empty(0, dtype=torch.long, device=dev))
        if "signed_shuffled" in kinds:
            out["signed_shuffled"] = shuffle_relations(*out["signed"], n, len(signs),
                                                       seed=seeds["signed_shuffled", None])
    if kinds & set(AGEADJ_GRAPHS):            # residuals of an OLS fit on inner-train age
        if y_tr is None:
            raise ValueError(f"{sorted(kinds & set(AGEADJ_GRAPHS))}: the age-adjusted graphs need y_tr "
                             "(the inner-train ages)")
        seeds = c7_control_seeds(gseed)
        ageadj = age_adjusted_graph(A_tr, y_tr, args.threshold, args.max_degree).edge_index_
        out["ageadj"] = (ageadj, None)
        if "ageadj_rewired" in kinds:
            out["ageadj_rewired"] = (rewire_degree_preserving(ageadj, n, seed=seeds["ageadj_rewired", None]), None)
        if "ageadj_er" in kinds:
            out["ageadj_er"] = (random_graph_like(ageadj, n, seed=seeds["ageadj_er", None]), None)
        if "ageadj_empty" in kinds:
            out["ageadj_empty"] = (torch.empty(2, 0, dtype=torch.long, device=dev), None)
    return out


class GraphFailure:
    """A graph kind whose build failed in a push run (the degree-preserving rewiring of a control).

    It keeps the error's type and text, not the exception (its traceback would hold the build's
    tensors). :func:`fit_one` raises it again for a model that needs this kind, so only those
    fits fail (exit_4) and the other arms and the models without a graph run.
    """

    def __init__(self, error: BaseException):
        self.kind, self.text = type(error), str(error)

    def throw(self, name: str):
        """Raise the build's error for the model ``name``."""
        raise self.kind(f"{name}: its graph could not be built ({self.text})")


def build_graphs_each(kinds: set[str], A_tr, cpg_names: list[str], gseed: int, args, y_tr=None) -> dict:
    """:func:`build_graphs` for a push run, where a failed control fails only its own fits.

    All kinds are built in one call first (the graphs of ``build_graphs``). If the rewiring of
    one fails (``nx.NetworkXAlgorithmError``), each kind is built again on its own call; every
    kind keeps its own seed, so the graphs that do build are the same. A kind that fails again
    maps to a :class:`GraphFailure`.
    """
    try:
        return build_graphs(kinds, A_tr, cpg_names, gseed, args, y_tr=y_tr)
    except nx.NetworkXAlgorithmError:
        pass
    out = {}
    for kind in sorted(kinds):
        try:
            got = build_graphs({kind}, A_tr, cpg_names, gseed, args, y_tr=y_tr)
        except nx.NetworkXAlgorithmError as e:
            out[kind] = GraphFailure(e)
            continue
        for k, v in got.items():
            out.setdefault(k, v)
    return out


_PE_CACHE: dict = {}   # (edges sha1, n, d) -> Laplacian encodings; the arms of a unit repeat across configs


def node_encodings(edge_index: torch.Tensor, n: int, d: int) -> torch.Tensor:
    """``graphs.laplacian_pe`` of one graph, cached by the graph's content (at most 16 graphs).

    Returns a copy, so a model's ``pe`` buffer never shares memory with the cache.
    """
    import hashlib

    key = (hashlib.sha1(edge_index.detach().cpu().numpy().tobytes()).hexdigest(), tuple(edge_index.shape), n, d)
    if key not in _PE_CACHE:
        if len(_PE_CACHE) >= 16:
            _PE_CACHE.pop(next(iter(_PE_CACHE)))                      # drop the oldest
        _PE_CACHE[key] = laplacian_pe(edge_index, n, d)
    return _PE_CACHE[key].clone()


def graph_model_options(gkind: str, graphs: dict, n: int, args) -> dict:
    """Extra GNNClock arguments that depend on the graph arm; none for the pilot's kinds at lap_pe 0.

    Component C7: ``relational=True`` with 2 relations (one conv per sign of r) for the signed
    kinds, and ``pe`` ([n, args.lap_pe] Laplacian encodings of this arm's own graph, so every
    control arm gets its own; zeros for an arm without edges) when ``lap_pe > 0``.
    """
    out = {}
    if gkind in SIGNED_GRAPHS:
        out.update(relational=True, num_relations=2)
    d = getattr(args, "lap_pe", 0)
    if d > 0:
        out["pe"] = node_encodings(graphs[gkind][0], n, d)
    return out


def mlp_widths(width: int, depth: int) -> tuple[int, ...]:
    """Hidden widths of an MLP with ``depth`` layers: width, width / 4, ... (at least 8 each).

    ``mlp_widths(256, 2)`` is the pilot MLP's (256, 64). Used by component C6.
    """
    return tuple(max(8, width // 4 ** i) for i in range(depth))


def model_option(args, key: str):
    """The value of a C6 model knob in ``args``, or its default when ``args`` lacks it."""
    return getattr(args, key, PUSH_KNOBS[key])


def check_model_options(name: str, args, residual: bool, arch: str) -> None:
    """Stop on a value of a C6 model knob that the model cannot be built with (ValueError).

    Checks only the knobs that act on this model (``knob_applies``): a run-level knob that does not
    act on it is ignored by it. ``skip_init`` is 0 or 1; ``rank`` and ``readout_hidden`` are >= 0,
    and at most one of them is > 0; ``mlp_depth`` is >= 1 and ``mlp_width`` >= 8 (``mlp_widths``
    makes every layer at least 8 wide, so a smaller width would silently become 8).
    """
    def value(key):
        """The knob's value if it acts on this model, else its default."""
        return model_option(args, key) if knob_applies(key, residual, arch) else PUSH_KNOBS[key]

    problems = []
    if value("skip_init") not in (0, 1):
        problems.append(f"skip_init {value('skip_init')} (0 or 1)")
    rank, readout_hidden = value("rank"), value("readout_hidden")
    if rank < 0 or readout_hidden < 0 or (rank and readout_hidden):
        problems.append(f"rank {rank} and readout_hidden {readout_hidden} (each >= 0, at most one > 0)")
    if value("mlp_depth") < 1 or value("mlp_width") < 8:
        problems.append(f"mlp_width {value('mlp_width')} (>= 8) and mlp_depth {value('mlp_depth')} (>= 1)")
    if problems:
        raise ValueError(f"{name}: cannot build the model with {'; '.join(problems)}")


def build_model(arch: str, n: int, n_extra: int, args, r, graphs: dict, gkind: str | None, enet_start):
    """The MLP or GNN of one fit, with its initial weights (call ``torch.manual_seed`` first).

    The C6 knobs: the MLP has the hidden widths ``mlp_widths(mlp_width, mlp_depth)``; a GNN has
    the readout of ``rank`` (low rank) or ``readout_hidden`` (MLP readout), or the full one; with
    ``skip_init = 1`` the skip starts at the in-run ElasticNet (``start_skip``), so the model then
    starts as that ElasticNet. At their defaults the knobs give the pilot's models, with the same
    initial weights. An "enet+" correction does not take ``skip_init`` (``KNOB_SCOPE``): when it
    comes from the run level, :func:`fit_one` sets the correction's output to 0 after this anyway.

    Args:
        arch: "mlp" or a conv of :data:`CONVS`.
        n: CpGs (graph nodes); n_extra: covariate columns after them.
        args: the model's settings (:func:`model_args`).
        r: per-CpG reliability scores, or None.
        graphs, gkind: the unit's graphs and this model's graph kind (None for the MLP).
        enet_start: (coef, intercept, y_mean, y_sd) of the in-run ElasticNet, for a skip that
            starts at the ElasticNet (``skip_init``). Its coefficients cover the n CpGs only;
            covariate weights start at 0 as always. Only needed with ``skip_init = 1``.
    """
    if arch == "mlp":
        model = MLPClock(n, hidden=mlp_widths(model_option(args, "mlp_width"), model_option(args, "mlp_depth")),
                         dropout=args.dropout, num_covariates=n_extra, covariate_shift=args.cell != "skip")
    else:
        deg = None
        if arch == "pna":   # degree histogram of the graph the control is made from (see PNA_DEG_FROM)
            ref = graphs[PNA_DEG_FROM.get(gkind, gkind)][0]
            deg = torch.bincount(degree(ref[1], n, dtype=torch.long))
        model = GNNClock(n, arch, hidden=args.hidden, num_layers=args.layers, dropout=args.dropout,
                         heads=args.heads, deg=deg, num_covariates=n_extra,
                         covariate_shift=args.cell != "skip",
                         reliability=None if r is None else torch.as_tensor(r, dtype=torch.float32),
                         readout_rank=model_option(args, "rank"),
                         readout_hidden=model_option(args, "readout_hidden"),
                         **graph_model_options(gkind, graphs, n, args))
    if model_option(args, "skip_init"):
        if enet_start is None:
            raise ValueError("skip_init = 1 needs the in-run ElasticNet (enet_start)")
        model.start_skip(*enet_start)
    return model


@dataclass
class Prep:
    """What every model of one fit unit shares, built by :func:`prepare_fold` from inner-train rows.

    The unit is (fold seed, fold) in pilot runs, plus an inner rotation in sealed push runs.
    ``A_*`` are standardized designs (torch, on the device): inner-train, validation and each
    target. ``fill``, ``center`` and ``scale`` are the imputation and scaling values of the
    selected CpGs ``cols``. ``y_*`` are transformed ages. ``base`` holds the in-run ElasticNet's
    predictions (out-of-fold for "tr"). ``Z``: covariates per row set, or None. ``rel``:
    reliability scores. ``t_prep``: seconds for the CpG screen, the designs, the rep-0 graphs and
    the ElasticNet fit.
    """

    A_tr: torch.Tensor
    A_va: torch.Tensor
    A_t: dict
    cols: np.ndarray
    fill: np.ndarray
    center: torch.Tensor
    scale: torch.Tensor
    y_tr: np.ndarray
    y_va: np.ndarray
    y_mean: float
    y_sd: float
    crossfit: np.ndarray
    enet_predict: Callable
    enet_oof: np.ndarray
    enet_info: dict
    base: dict
    Z: dict | None
    rel: dict
    t_prep: float
    tr: np.ndarray
    va: np.ndarray
    cohorts_tr: np.ndarray
    age_va: np.ndarray
    cpgs: list
    seed: int
    fold: int
    rotation: int
    kinds: set
    args: argparse.Namespace
    cohorts_va: np.ndarray | None = None                # cohort labels of the va rows (C5: xsel score)
    _graphs: dict = field(default_factory=dict, repr=False)

    def graphs(self, rep: int = 0) -> dict:
        """{kind: (edge_index, edge_type)} for model-seed rep ``rep``, built once and cached.

        The control arms (rewired, Erdos-Renyi, ...) are drawn again for each rep with
        :func:`graph_seed` (spec question Q4). The real graphs use no seed, so every rep gets the
        same ones. Rep 0 of rotation 0 gives the pilot's graphs. In a push run a kind whose build
        fails is cached as a :class:`GraphFailure` (:func:`build_graphs_each`), so it is not
        rebuilt for every model and fails only the fits that need it.
        """
        if rep not in self._graphs:
            build = build_graphs_each if push_mode(self.args) else build_graphs
            gseed = graph_seed(self.seed, self.fold, rep, self.rotation)
            self._graphs[rep] = build(self.kinds, self.A_tr, self.cpgs, gseed, self.args, y_tr=self.y_tr)
        return self._graphs[rep]


def prepare_fold(X, cpg_names, tr, va, targets, protocol, cohorts, donors, age, seed, fold, args,
                 feats: dict | None = None, store: dict | None = None, k: int | None = None,
                 rotation: int = 0) -> Prep:
    """Select CpGs, impute and standardize, build the graphs and fit the in-run ElasticNet.

    Everything comes from the inner-train rows ``tr`` only. Arguments as in :func:`fit_models`,
    plus ``k`` (CpGs to select; default ``args.k``) and ``rotation`` (the inner rotation of a
    sealed push run; it enters only the graph and model seeds). With ``store``, the CpGs,
    scaling values, rep-0 graphs and ElasticNet are saved in it.
    """
    t0 = time.time()
    k = args.k if k is None else k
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
    cols = top_k(miss[-1], corr[-1], k, args.max_missing)
    if val_tf is not sel_tf:                            # fill values from the inputs the models see
        mean = nested_feature_stats(X, tr, y_tr, np.arange(len(tr)) % 2, device=dev, transform=val_tf)[1]
    A_tr, c, s = prepare_design(X, tr, cols, mean[cols], device=dev, transform=val_tf)
    A_va = prepare_design(X, va, cols, mean[cols], c, s, device=dev, transform=val_tf)[0]
    A_tr, A_va = A_tr.float(), A_va.float()
    A_t = {name: make(cols, mean[cols], c, s, None if val_tf is None else t_tf.get(name, tf))
           for name, make in targets.items()}
    n = len(cols)
    kinds = {parse_model(m)[2] for m in args.models} - {None}
    cpgs = [cpg_names[j] for j in cols]
    build = build_graphs_each if push_mode(args) else build_graphs     # push: a failed control fails its fits only
    graphs = build(kinds, A_tr, cpgs, graph_seed(seed, fold, 0, rotation), args, y_tr=y_tr)
    y_mean, y_sd = float(y_tr.mean()), float(y_tr.std())

    # ElasticNet on the same CpGs: a model of its own and the starting point of "enet+" models.
    # Correction models train on out-of-fold ElasticNet predictions (protocol-matched parts).
    crossfit = (push_crossfit(protocol, cohorts[tr], donors[tr], seed, fold) if push_mode(args)
                else make_folds(protocol, cohorts[tr], donors[tr], 5, seed=3000 + 1000 * seed + fold))
    enet_predict, enet_oof, enet_info = fit_enet(A_tr, y_tr, A_va, y_va, crossfit, args)
    base = {"tr": enet_oof, "va": enet_predict(A_va), **{t: enet_predict(A) for t, A in A_t.items()}}
    t_prep = time.time() - t0
    if store is not None:
        store.update(cpgs=cpgs, fill=mean[cols], center=c.cpu(), scale=s.cpu(),
                     graphs={g: (e.cpu(), None if t is None else t.cpu()) for g, (e, t) in graphs.items()},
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
    return Prep(A_tr=A_tr, A_va=A_va, A_t=A_t, cols=cols, fill=mean[cols], center=c, scale=s, y_tr=y_tr, y_va=y_va,
                y_mean=y_mean, y_sd=y_sd, crossfit=crossfit, enet_predict=enet_predict, enet_oof=enet_oof,
                enet_info=enet_info, base=base, Z=Z, rel=rel, t_prep=t_prep, tr=tr, va=va, cohorts_tr=cohorts[tr],
                age_va=age[va], cpgs=cpgs, seed=seed, fold=fold, rotation=rotation, kinds=kinds, args=args,
                cohorts_va=cohorts[va], _graphs={0: graphs})


GPU_PEAK_KEYS = ("gpu_peak_alloc_gb", "gpu_peak_reserved_gb")


def gpu_peak(device) -> dict:
    """Peak GPU memory (GB) since ``reset_peak_memory_stats``, for the info rows (0.0 on a CPU)."""
    if torch.device(device).type != "cuda":
        return dict.fromkeys(GPU_PEAK_KEYS, 0.0)
    return {"gpu_peak_alloc_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 3),
            "gpu_peak_reserved_gb": round(torch.cuda.max_memory_reserved(device) / 1e9, 3)}


def fit_one(prep: Prep, name: str, run_args, rep: int = 0, store: dict | None = None):
    """Fit one model on a prepared unit and predict every target.

    Args:
        prep: from :func:`prepare_fold`.
        name: model name, ``[enet+]<arch>[_<graph>][@settings]``.
        run_args: the run's arguments; the model's ``@`` settings are applied on top.
        rep: model-seed rep of a sealed push run; it shifts the model seed and redraws the
            control graphs (rep 0 = pilot).
        store: as in :func:`fit_models`; this adds the model's weights.

    Returns:
        ({target: predicted age in years}, info). The info has no tag (protocol, seed, fold);
        :func:`fit_models` adds it. It ends with the GPU peak memory of this fit (0.0 on the CPU).
    """
    t1 = time.time()
    args = model_args(name, run_args)
    residual, arch, gkind = parse_model(name)
    graphs = prep.graphs(rep) if gkind else {}         # a model without a graph needs none of them
    for kind in {gkind, PNA_DEG_FROM.get(gkind, gkind) if arch == "pna" else gkind} - {None}:
        if isinstance(graphs.get(kind), GraphFailure):  # push runs: a control whose rewiring failed
            graphs[kind].throw(name)
    graph = graphs[gkind] if gkind else (None, None)
    ei = graph[0]
    mseed = model_seed(name, prep.seed, prep.fold, rep, prep.rotation)
    r = prep.rel[args.icc] if args.icc != "none" else None
    A_tr, A_va, A_t, n, base = prep.A_tr, prep.A_va, prep.A_t, len(prep.cols), prep.base
    y_tr, y_va = prep.y_tr, prep.y_va
    if A_tr.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(A_tr.device)
    if args.cell != "0":
        if prep.Z is None:
            raise ValueError(f"{name}: cell=1 needs feats['cov']")
        Dtr, Dva = torch.cat([A_tr, prep.Z["tr"]], dim=1), torch.cat([A_va, prep.Z["va"]], dim=1)
        Dt = {t: torch.cat([A, prep.Z[t]], dim=1) for t, A in A_t.items()}
    else:
        Dtr, Dva, Dt = A_tr, A_va, A_t
    n_extra = Dtr.shape[1] - n
    if arch == "enet" and r is None and not n_extra:
        out, extra = {t: base[t] for t in A_t}, dict(prep.enet_info)
    elif arch == "enet" and r is None:
        predict, _, extra = fit_enet(Dtr, y_tr, Dva, y_va, prep.crossfit, args)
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
        predict, extra = fit_lgbm(Dtr, y_tr, Dva, y_va, mseed, args, age_va=prep.age_va,
                                  cohorts_va=prep.cohorts_va if push_mode(run_args) else None)   # xsel: push only
        out = {t: predict(A) for t, A in Dt.items()}
    elif arch == "genet":
        S = signed_norm_adjacency(ei, n, A_tr)
        b = prep.enet_info["best_alpha_index"]          # search alpha near the ElasticNet choice
        alphas = alpha_path(A_tr, y_tr)[max(0, b - 3):b + 4]
        predict, extra = fit_graph_enet(A_tr, y_tr, A_va, y_va, S, alphas)
        out = {t: predict(A) for t, A in A_t.items()}
        if store is not None:
            store["models"][name] = {"coef": predict.coef_, "intercept": predict.intercept_}
    else:
        torch.manual_seed(mseed)                        # initial weights depend on the seed only
        enet_start = (prep.enet_predict.coef_, prep.enet_predict.intercept_, prep.y_mean, prep.y_sd)
        model = build_model(arch, n, n_extra, args, r, graphs, gkind, enet_start).to(A_tr.device)
        if residual:
            model.zero_output()
            off = base
        else:
            off = {t: np.full(len(v), prep.y_mean) for t, v in base.items()}
        predict, extra = fit_nn(model, graph, Dtr, y_tr, Dva, prep.age_va, off["tr"], off["va"], prep.y_sd, args,
                                seed=mseed, residual=residual,
                                w_tr=row_weights(prep.cohorts_tr, getattr(args, "cohort_weight", 0.0)),
                                cohorts_va=prep.cohorts_va if push_mode(run_args) else None)   # xsel: push only
        out = {t: predict(A, off[t]) for t, A in Dt.items()}
        if getattr(model, "reliability", None) is not None:
            extra["rel_gate"] = [round(float(g), 4) for g in torch.tanh(model.rel_gate.detach())]
            extra["value_rel_norm"] = round(float(model.value_rel.detach().norm()), 4)
        if store is not None:
            store["models"][name] = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                                     "settings": {k: getattr(args, k) for k in TUNABLE + tuple(INPUTS)}}
    preds = {t: horvath_inverse(v, ADULT_AGE) for t, v in out.items()}
    check_finite(name, preds, prep.seed, prep.fold)
    info = {"model": name, "n_train": len(prep.tr), "n_val": len(prep.va), "k": n,
            "time_s": round(time.time() - t1, 1), "prep_s": round(prep.t_prep, 1), **extra}
    if ei is not None:
        info.update(graph_stats(ei, n))
    info.update(gpu_peak(A_tr.device))
    return preds, info


def fit_models(X, cpg_names, tr, va, targets, protocol, cohorts, donors, age, seed, fold, args, tag,
               store: dict | None = None, feats: dict | None = None):
    """Select CpGs, build graphs, fit every model on ``tr`` (validation ``va``), predict ``targets``.

    This is :func:`prepare_fold` and then :func:`fit_one` for each model (rep 0, rotation 0), as
    in the pilot and --final runs.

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
    for name in args.models:                            # one CpG set per run here; per-model k is C4's
        k = getattr(model_args(name, args), "k", args.k)
        if k != args.k:
            raise ValueError(f"{name}: a per-model k ({k}) works only in sealed push runs; this run uses --k {args.k}")
    prep = prepare_fold(X, cpg_names, tr, va, targets, protocol, cohorts, donors, age, seed, fold, args,
                        feats=feats, store=store)
    preds, infos = {}, []
    for name in args.models:
        preds[name], info = fit_one(prep, name, args, store=store)
        infos.append({**tag, **info})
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


def push_mode(args) -> bool:
    """True for a sealed push run: --val-only, --smoke or --outer-after-f2 (component C4)."""
    return bool(getattr(args, "val_only", False) or getattr(args, "smoke", False)
                or getattr(args, "outer_after_f2", False))


def freeze_f2_path() -> Path:
    """The F2 freeze file of the GNN push; until F2 (:func:`f2_problem`), pilot runs refuse push
    features."""
    return RESULTS_DIR / "dev_lk_push" / "freeze_F2.json"


def freeze_committed(path: Path) -> bool:
    """True if git tracks ``path`` in this clone and it has no uncommitted change (a test seam)."""
    import subprocess

    from config import AGENT_DIR

    try:
        rel = Path(path).resolve().relative_to(AGENT_DIR.resolve()).as_posix()
        tracked = subprocess.run(["git", "-C", str(AGENT_DIR), "ls-files", "--error-unmatch", "--", rel],
                                 capture_output=True)
        changed = subprocess.run(["git", "-C", str(AGENT_DIR), "diff", "--quiet", "HEAD", "--", rel],
                                 capture_output=True)
    except (ValueError, FileNotFoundError):
        return False
    return tracked.returncode == 0 and changed.returncode == 0


def f2_problem() -> str | None:
    """None once F2 has happened, else why not: freeze_F2.json must exist, pass
    ``push_io.read_freeze`` (its format, and every file it hashes unchanged) and be committed, as
    the S5 gates ask. A placeholder or a hand-written file does not open the pilot paths."""
    import push_io

    path = freeze_f2_path()
    if not path.exists():
        return f"{path} does not exist"
    try:
        push_io.read_freeze(path.parent)
    except SystemExit as e:
        return str(e)
    if not freeze_committed(path):
        return f"{path} is not committed"
    return None


def pilot_push_features(args) -> list[str]:
    """The push features in a run's arguments, as short descriptions (empty if none).

    A push knob with a non-default run-level value, any per-model push knob or ``@k``, or a
    model on a graph kind the pilot did not have (not in ``PILOT_GRAPHS``).
    """
    found = [f"--{key.replace('_', '-')} {getattr(args, key)}" for key, default in PUSH_KNOBS.items()
             if getattr(args, key, default) != default]
    for name in getattr(args, "models", []):
        base, _, spec = name.partition("@")
        keys = [item.partition("=")[0] for item in filter(None, spec.split(","))]
        found += [f"{name} ({key})" for key in keys if key == "k" or key in PUSH_KNOBS]
        graph = base.removeprefix("enet+").partition("_")[2]
        if graph and graph not in PILOT_GRAPHS:
            found.append(f"{name} (graph {graph}, not a pilot graph kind)")
    return found


def check_pilot_closed(args) -> None:
    """Stop a pilot or --final run that uses push features before F2 (S0 amendment 1).

    Pilot runs score the outer test folds, and --final runs predict the benchmark. The F1a
    entry of protocol_p1.md section 8 allows no new test result during the push's development,
    so until F2 (:func:`f2_problem`: a valid, committed freeze file) the push knobs, a per-model k
    and the new graph kinds run only in a sealed push mode. The push run flags (--rotations,
    --reps, ...) always need a push mode, because a pilot run would ignore them. Called before
    any data is loaded.
    """
    if push_mode(args):
        return
    flags = [f"--{key.replace('_', '-')}" for key, default in PUSH_RUN_FLAGS.items()
             if getattr(args, key, default) != default]
    if flags:
        raise SystemExit(f"{', '.join(flags)}: only for sealed push runs (--val-only, --smoke or --outer-after-f2); "
                         "a pilot or --final run would ignore them")
    found = pilot_push_features(args)
    if not found:
        return
    why = f2_problem()
    if why is not None:
        raise SystemExit("pilot and --final runs score test rows, so they are closed for push features until the "
                         f"F2 freeze ({why}): {', '.join(found)}. Use a sealed push run (--val-only) instead.")


def check_run_knobs(args) -> None:
    """Stop if a non-default run-level push knob acts on none of the run's models (amendment 6)."""
    parsed = [parse_model(m) for m in args.models]
    for key, default in PUSH_KNOBS.items():
        if getattr(args, key, default) != default and not any(knob_applies(key, r, a) for r, a, _ in parsed):
            raise SystemExit(f"--{key.replace('_', '-')} {getattr(args, key)} acts on none of the models {args.models}")


def build_parser() -> argparse.ArgumentParser:
    """The command-line arguments of train_gnn.py (tests read their defaults from here)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=list(PROTOCOLS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(PILOT_SEEDS),
                    help="fold seeds (lso_s<S>); push runs S1-S4 default to 0 1, the nested test's")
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
    # GNN push (S0): sealed push runs (main_push, component C4).
    ap.add_argument("--val-only", action="store_true",
                    help="sealed push run: inner rotations only, never an outer-test prediction (C4)")
    ap.add_argument("--smoke", action="store_true", help="sealed push smoke run: time and memory only (C4)")
    ap.add_argument("--outer-after-f2", action="store_true",
                    help="the S5 run on the outer test folds; needs results/dev_lk_push/freeze_F2.json (C4)")
    ap.add_argument("--rotations", nargs="+", type=int, default=list(PUSH_RUN_FLAGS["rotations"]),
                    help="inner rotations of a push run (rotation r validates on cohort group r)")
    ap.add_argument("--reps", nargs="+", type=int, default=list(PUSH_RUN_FLAGS["reps"]),
                    help="model-seed reps of a push run (each also redraws the control graphs)")
    ap.add_argument("--shared-ids", default=PUSH_RUN_FLAGS["shared_ids"],
                    help="list of the shared samples left out of every inner fit (push run)")
    ap.add_argument("--fold-models", default=PUSH_RUN_FLAGS["fold_models"],
                    help="CSV of the models to fit per fold seed and fold (push run)")
    ap.add_argument("--family", default=PUSH_RUN_FLAGS["family"], help="config family, e.g. G1 or sec_signed")
    ap.add_argument("--stage", default=PUSH_RUN_FLAGS["stage"], choices=PUSH_STAGES, help="push stage")
    ap.add_argument("--label-secondary", action="store_true",
                    help="allow a non-default graph (threshold, degree cap) in a sec_ family (push run)")
    # Per-model knobs of the push (also as @key=value); PENDING_KNOBS stop the run until they land.
    ap.add_argument("--huber", type=float, default=PUSH_KNOBS["huber"],
                    help="Huber delta in target-SD units; 0 = MSE loss (C5)")
    ap.add_argument("--cohort-weight", type=float, default=PUSH_KNOBS["cohort_weight"],
                    help="weight each training row by n_cohort^-a; 0 = equal rows (C5)")
    ap.add_argument("--cosine", type=int, default=PUSH_KNOBS["cosine"], help="1 = cosine learning-rate schedule (C5)")
    ap.add_argument("--noise", type=float, default=PUSH_KNOBS["noise"],
                    help="SD of Gaussian noise on the standardized training inputs; 0 = none (C5)")
    ap.add_argument("--skip-l1", type=float, default=PUSH_KNOBS["skip_l1"], help="L1 penalty on the skip weights (C5)")
    ap.add_argument("--skip-wd", type=float, default=PUSH_KNOBS["skip_wd"],
                    help="weight decay of the skip; -1 = same as the other weights (C5)")
    ap.add_argument("--skip-init", type=int, default=PUSH_KNOBS["skip_init"],
                    help="1 = the skip starts at the in-run ElasticNet (C6)")
    ap.add_argument("--rank", type=int, default=PUSH_KNOBS["rank"],
                    help="rank of a low-rank GNN readout; 0 = full nodes x hidden (C6)")
    ap.add_argument("--readout-hidden", type=int, default=PUSH_KNOBS["readout_hidden"],
                    help="width of an MLP readout of the GNN; 0 = off (C6)")
    ap.add_argument("--mlp-width", type=int, default=PUSH_KNOBS["mlp_width"],
                    help="first hidden width of the MLP; later layers are width / 4^i (C6)")
    ap.add_argument("--mlp-depth", type=int, default=PUSH_KNOBS["mlp_depth"], help="hidden layers of the MLP (C6)")
    ap.add_argument("--lap-pe", type=int, default=PUSH_KNOBS["lap_pe"],
                    help="Laplacian eigenvectors per node as GNN inputs; 0 = off (C7)")
    ap.add_argument("--lgbm-leaves", type=int, default=PUSH_KNOBS["lgbm_leaves"], help="LightGBM num_leaves (C13)")
    ap.add_argument("--lgbm-lr", type=float, default=PUSH_KNOBS["lgbm_lr"], help="LightGBM learning rate (C13)")
    ap.add_argument("--lgbm-colsample", type=float, default=PUSH_KNOBS["lgbm_colsample"],
                    help="LightGBM colsample_bytree (C13)")
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    if args.qnorm_part != "both" and args.sample_norm != "quantile":
        ap.error("--qnorm-part needs --sample-norm quantile")
    check_pilot_closed(args)                            # before any data is loaded (S0 amendment 1)
    if not (push_mode(args) and args.fold_models):      # else set_push_models checks the --fold-models models
        for m in args.models:
            parse_model(m)
            k = model_args(m, args).k                   # fail early on a typo, an ignored or a pending setting
            if k != args.k and not push_mode(args):     # fit_models would refuse it after the data load
                raise SystemExit(f"{m}: a per-model k works only in sealed push runs; this run uses --k {args.k}")
        check_run_knobs(args)
    if args.gpu_mem_fraction and args.device.startswith("cuda") and torch.cuda.is_available():
        # At the cap the caching allocator frees its unused blocks and retries before it fails.
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    if push_mode(args):
        return main_push(args)                          # sealed push run (C4): never scores test rows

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


# ---------------------------------------------------------------------------------------------
# Sealed push runs (S0 component C4; reports/plan/plan_gnn_push.md, protocol_p1.md section 8 F1a)
#
# --val-only (stages S1-S4): inner rotations only. The training rows of each outer fold are dealt
#   into 6 groups of whole cohorts, as in the pilot; rotation r validates on group r and trains on
#   the other 5, both without the shared samples (push_rotations.py). Every model predicts only
#   its va rows, and the outer-test ages are NaN in the copy that reaches the fits. The outputs go
#   to results/dev_lk_push/runs/<tag>/ in push_io's sealed format.
# --smoke: one unit and rep 0 with every epoch run; smoke/<tag>/smoke.csv with time and memory only.
# --outer-after-f2 (S5, after F2 only): rotation 0 of the frozen --fold-models, which also predicts
#   the outer-test rows (outer/<tag>/). No code here computes a metric on outer-test rows.

# Q1 (S5 refits leave the shared samples out too) is push_rotations.S5_DROP_SHARED, the one switch
# of train_gnn and matched_enet.
FOLD_MODELS_COLUMNS = ("fold_seed", "fold", "model")   # --fold-models: one row per model to fit
# The freeze file's format and the S5 commit rule are push_io's (read_freeze, s5_code_problems).
# Failures that end one fit, not the run (S0 amendment 8): exit code and cause, as in run_cli.
PUSH_FIT_ERRORS = ((FloatingPointError, EXIT_NON_FINITE, "a non-finite prediction"),
                   (nx.NetworkXAlgorithmError, EXIT_REWIRING, "the degree-preserving rewiring failed"),
                   (EvalOutOfMemoryError, EXIT_EVAL_OOM, "GPU memory ran out while predicting"),
                   (torch.OutOfMemoryError, EXIT_TRAIN_OOM, "GPU memory ran out while training"))
PUSH_FIT_ERROR_TYPES = tuple(c for c, _, _ in PUSH_FIT_ERRORS)


@dataclass
class PushConfig:
    """One planned (config, arm) of a push run.

    ``model`` is the full model name, ``arm`` its graph kind ("none" without a graph), ``k`` its
    CpG count, ``resolved`` the settings that define the config (:func:`push_settings`),
    ``config_id`` their hash (push_io), and ``units`` the (fold seed, fold) pairs it runs on.
    """

    model: str
    arch: str
    residual: bool
    arm: str
    k: int
    config_id: str
    resolved: dict
    units: list


@dataclass
class PushJob:
    """What every unit of a push run shares (built by :func:`main_push`, read by :func:`run_inner`).

    ``meta`` holds only the DatasetID and Platform of each sample (indexed by SampleID): ages
    reach the units only as the sealed copy (outer-test and shared ages NaN). ``writer`` is
    push_io's InnerWriter (kinds runs and outer); a smoke run collects ``smoke_rows`` instead.
    ``done``: the fits a resumed run skips.
    """

    args: argparse.Namespace
    kind: str
    out: Path
    plan: list
    writer: object
    done: set
    smoke_rows: list
    X: object
    cpg_names: list
    meta: pd.DataFrame
    cohorts: np.ndarray
    donors: np.ndarray
    folds: pd.DataFrame
    feats: dict
    drop: np.ndarray


def push_crossfit(protocol: str, cohorts_tr, donors_tr, seed: int, fold: int) -> np.ndarray:
    """The in-run ElasticNet's cross-fit parts in a push run (``push_rotations.crossfit_parts``).

    The pilot's parts wherever its balance bound can hold; a wider bound only where one cohort
    alone is over it (lso_s1 fold 4 rotation 2 with the 413-sample list). Pilot and --final runs
    keep their own call (prepare_fold).
    """
    from push_rotations import crossfit_parts

    return crossfit_parts(protocol, cohorts_tr, donors_tr, seed, fold)


def push_kind(args) -> str:
    """The push folder kind of a run: smoke, outer (S5) or runs (S1-S4)."""
    return "smoke" if args.smoke else "outer" if args.outer_after_f2 else "runs"


def check_push_args(args) -> str:
    """Check (and complete) the flags of a push run before anything is read or written.

    Refuses --final, --summarize-only, --plot-only and --overwrite; any protocol but LSO; a
    graph other than the P1 graph (|r| >= 0.45, 10 partners) unless the family is a secondary
    one (sec_..., with --label-secondary); --outer-after-f2 with --val-only or --smoke. --smoke
    implies --val-only and keeps one unit (the first fold seed, fold and rotation) and rep 0;
    --outer-after-f2 fits rotation 0 only. The parser's default --protocols (both) becomes lso,
    and in S1-S4 its default --seeds (0 1 2, also when given so) becomes 0 1: the inner screening
    runs on the fold seeds of the nested test (08:02 entry), never on lso_s2.
    Returns the folder kind (runs, smoke or outer); the --out-tag is checked too.
    """
    import push_io
    from push_grid import FAMILIES, MAX_DEGREE, THRESHOLD
    from push_rotations import ROTATIONS

    if args.outer_after_f2 and (args.val_only or args.smoke):
        raise SystemExit("--outer-after-f2 (S5) excludes --val-only and --smoke")
    for flag in ("final", "summarize_only", "plot_only", "overwrite"):
        if getattr(args, flag):
            raise SystemExit(f"--{flag.replace('_', '-')} does not go with a sealed push run (--val-only, --smoke, "
                             "--outer-after-f2): it writes only its sealed folder, and --resume continues it")
    if args.smoke:
        args.val_only = True                            # a smoke run is sealed too
    if list(args.protocols) == list(PROTOCOLS):         # the parser default (both protocols)
        args.protocols = ["lso"]
    if list(args.protocols) != ["lso"]:
        raise SystemExit(f"--protocols {' '.join(args.protocols)}: push runs are leave-study-out only "
                         "(--protocols lso)")
    if args.family not in FAMILIES:
        raise SystemExit(f"--family {args.family!r}: a push run names its config family, one of {FAMILIES}")
    secondary = args.family.startswith("sec_")
    if secondary != bool(args.label_secondary):
        raise SystemExit(f"--family {args.family} {'needs' if secondary else 'cannot take'} --label-secondary: "
                         "only the sec_ families are secondary (labeled 'chosen on inner graph effect')")
    if not secondary and (args.threshold, args.max_degree) != (THRESHOLD, MAX_DEGREE):
        why = ("decision 4: degree cap 30 is never selectable" if args.max_degree == 30
               else "the primary graph is fixed at F1a")
        raise SystemExit(f"--threshold {args.threshold:g} --max-degree {args.max_degree} in the primary family "
                         f"{args.family}: {why} (|r| >= {THRESHOLD}, {MAX_DEGREE} partners per CpG). Another graph "
                         "needs a sec_ family and --label-secondary.")
    if args.smoke:
        if args.stage not in (None, "smoke"):
            raise SystemExit(f"--smoke is its own stage, not {args.stage}")
        args.stage = "smoke"
        args.seeds, args.folds, args.rotations, args.reps = args.seeds[:1], args.folds[:1], args.rotations[:1], [0]
    elif args.outer_after_f2:
        if args.stage is not None:
            raise SystemExit("--stage names the inner stages S1-S4; an --outer-after-f2 run is S5")
        if list(args.rotations) == list(PUSH_RUN_FLAGS["rotations"]):
            args.rotations = [0]                        # S5 refits the rotation-0 split only
        if list(args.rotations) != [0]:
            raise SystemExit(f"--outer-after-f2 refits rotation 0 only, not --rotations {args.rotations}")
    elif args.stage not in ("S1", "S2", "S3", "S4"):
        raise SystemExit(f"--val-only needs --stage S1, S2, S3 or S4 (got {args.stage})")
    elif list(args.seeds) == list(PILOT_SEEDS):
        args.seeds = list(INNER_SEEDS)                  # the nested test's fold seeds, as matched_enet
    for flag, values in (("--seeds", args.seeds), ("--folds", args.folds), ("--rotations", args.rotations),
                         ("--reps", args.reps)):
        if len(set(values)) != len(values):
            raise SystemExit(f"{flag} lists a value twice: {values}")
    if any(r not in ROTATIONS for r in args.rotations):
        raise SystemExit(f"--rotations {args.rotations}: choose from {ROTATIONS} (groups 3-5 are never validation)")
    if any(not 0 <= r <= 9 for r in args.reps):
        raise SystemExit(f"--reps {args.reps}: choose from 0-9 (the seed blocks of model_seed)")
    if not 0.0 <= args.gpu_mem_fraction <= 1.0:
        raise SystemExit(f"--gpu-mem-fraction {args.gpu_mem_fraction}: a fraction of the card, 0 (no cap) to 1")
    kind = push_kind(args)
    push_io.run_dir(kind, args.out_tag)                 # stops unless the tag is _<initials>_<topic>
    return kind


def read_fold_models(path) -> pd.DataFrame:
    """The --fold-models table: one row per (fold_seed, fold, model) to fit (S4 winner reps, S5).

    Other columns may follow (for example C10's winners.csv columns); a ``config_id`` column is
    checked against the run's own config_ids (:func:`push_plan`).
    """
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"--fold-models {path}: no such file")
    F = pd.read_csv(path, dtype={"model": str, "config_id": str})
    missing = [c for c in FOLD_MODELS_COLUMNS if c not in F.columns]
    if missing:
        raise SystemExit(f"--fold-models {path}: missing columns {missing} (needs {list(FOLD_MODELS_COLUMNS)})")
    F = F.astype({"fold_seed": int, "fold": int})
    if F.empty or F.duplicated(list(FOLD_MODELS_COLUMNS)).any():
        raise SystemExit(f"--fold-models {path}: empty, or a (fold_seed, fold, model) row repeats")
    return F.reset_index(drop=True)


def check_push_models(models, family: str) -> None:
    """Stop on a model a push family may not fit (S0 amendment 15).

    Every family: the archs of push_grid.PRIMARY_ARCHS (GCN, GIN, GraphSAGE, the MLP, the in-run
    ElasticNet, LightGBM), alone or as "enet+" corrections. A primary family uses only the P1
    graph and its three controls (comethyl, rewired, er, empty); other graph kinds need a sec_
    family.
    """
    from push_grid import PRIMARY_ARCHS, PRIMARY_GRAPHS

    if len(set(models)) != len(models):
        raise SystemExit(f"--models lists a model twice: {list(models)}")
    secondary = family.startswith("sec_")
    for m in models:
        _, arch, graph = parse_model(m)
        if arch not in PRIMARY_ARCHS:
            raise SystemExit(f"{m}: push runs fit only the archs {[a for a in PRIMARY_ARCHS if a != 'menet']}")
        if graph is not None and graph not in PRIMARY_GRAPHS and not secondary:
            raise SystemExit(f"{m}: graph {graph!r} in the primary family {family}, which uses only {PRIMARY_GRAPHS} "
                             "(amendment 15); other graphs need a sec_ family and --label-secondary")


def set_push_models(args, fold_rows: pd.DataFrame | None) -> None:
    """Fix the run's model list: --models, or the models of --fold-models (then --models must be
    left at its default or name the same models). Checks every model as ``main`` does."""
    if fold_rows is not None:
        listed = list(dict.fromkeys(fold_rows.model))
        if list(args.models) != list(DEFAULT_MODELS) and set(args.models) != set(listed):
            raise SystemExit("--models and --fold-models name different models; give --fold-models alone")
        args.models = listed
        try:
            for m in listed:
                model_args(m, args)
        except (ValueError, NotImplementedError) as e:
            raise SystemExit(f"--fold-models: {e}") from None
        check_run_knobs(args)
    check_push_models(args.models, args.family)


def push_settings(name: str, args, shared_sha256: str | None) -> dict:
    """The settings that define a model's config, for ``push_io.config_id`` (S0 amendment 5).

    ``model_args(name, args)``: every run-level flag with the model's ``@`` settings applied, then
    only the settings that act on this model. Knobs outside the model's ``KNOB_SCOPE`` go (an MLP
    has no hidden size or readout rank, an "enet+" correction no lr), and so do run-level flags
    that act only on other models or options (LightGBM threads, the reliability exponents of
    enet@icc, covariate and quantile options that are off, --final options). So "--rank 4
    --models mlp gcn" gives the MLP the config_id it has without --rank. The eval batch is a
    resource setting, never in config_id (``push_io.ID_EXCLUDED``); the fit rows record it.
    """
    import push_io

    residual, arch, _ = parse_model(name)
    m = dict(vars(model_args(name, args)))
    for key in KNOB_SCOPE:
        if not knob_applies(key, residual, arch):
            m.pop(key, None)
    gone = {"bench_drop_low_coverage", "smooth_lams"}   # --final only; senet only (not a push arch)
    if arch != "lgbm":
        gone.add("lgbm_jobs")
    if m.get("cell", "0") == "0":
        gone |= {"cell_reference", "cov_clip"}
    if m.get("icc", "none") == "none" or arch != "enet":
        gone.add("icc_gammas")
    if m.get("icc", "none") == "none":
        gone.add("icc_source")
    if m.get("sample_norm", "none") == "none":
        gone.add("qnorm_part")
    for key in gone:
        m.pop(key, None)
    return push_io.resolved_settings(m, arch=arch, residual=residual, shared_sha256=shared_sha256)


def push_plan(args, fold_rows: pd.DataFrame | None, shared_sha256: str | None) -> list[PushConfig]:
    """One :class:`PushConfig` per model of the run, in --models order.

    Units: every (fold seed, fold) of --seeds x --folds, or the rows of --fold-models (which must
    lie inside them). Stops if two models are the same (config_id, arm), or if a ``config_id``
    column of --fold-models differs from the config_id this run computes (other run-level flags
    than the run that chose it). An S5 run needs that column in every row: its refit must be the
    frozen config, with the same flags and shared list.
    """
    import push_io

    every = [(s, f) for s in args.seeds for f in args.folds]
    plan = []
    for name in args.models:
        residual, arch, graph = parse_model(name)
        resolved = push_settings(name, args, shared_sha256)
        units = every
        if fold_rows is not None:
            rows = fold_rows[fold_rows.model == name]
            wanted = {(int(s), int(f)) for s, f in zip(rows.fold_seed, rows.fold)}
            outside = sorted(wanted - set(every))
            if outside:
                raise SystemExit(f"--fold-models: {name} at (fold seed, fold) {outside}, outside --seeds {args.seeds} "
                                 f"--folds {args.folds}")
            units = [u for u in every if u in wanted]
            cid = push_io.config_id(resolved)
            named = "config_id" in rows.columns and rows.config_id.notna().all()
            if args.outer_after_f2 and not named:
                raise SystemExit(f"--fold-models: {name} needs its frozen config_id in every row of an "
                                 "--outer-after-f2 run, so the S5 refit is checked to be the config chosen at F2")
            if "config_id" in rows.columns and (rows.config_id.dropna() != cid).any():
                raise SystemExit(f"--fold-models: {name} has config_id {sorted(set(rows.config_id))} there, but "
                                 f"{cid} with this run's flags; refit it with the flags of the run that chose it")
        plan.append(PushConfig(model=name, arch=arch, residual=residual, arm=graph or "none", k=int(resolved["k"]),
                               config_id=push_io.config_id(resolved), resolved=resolved, units=units))
    seen = {}
    for c in plan:
        other = seen.setdefault((c.config_id, c.arm), c.model)
        if other != c.model:
            raise SystemExit(f"{other} and {c.model} are the same config and arm (config_id {c.config_id}); "
                             "list it once")
    return plan


def load_push_shared(args) -> tuple[set, str]:
    """The shared-sample IDs and the list's sha256: --shared-ids, or push_shared.DEFAULT_LIST.

    The list is checked against its manifest (``push_shared.load_shared_ids``).
    """
    import push_shared

    path = Path(args.shared_ids) if args.shared_ids else push_shared.DEFAULT_LIST
    try:
        ids = push_shared.load_shared_ids(path)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"shared-sample list: {e}") from None
    return ids, push_shared.sha256_file(path)


def s5_git_facts(frozen_commit: str, paths) -> dict:
    """What the S5 gate needs from git (the test seam: tests replace this function).

    Returns ``head`` and ``clean`` (``push_io.git_state``), ``frozen`` (the full hash of
    ``frozen_commit``, or None if this clone does not have it), ``tracked`` ({path: True if
    committed}), ``ancestor`` (``frozen`` is HEAD or an ancestor of it) and ``changed`` (the paths
    that differ between ``frozen`` and HEAD, without results/third_party/; None if unknown). The
    last three come from ``push_io.commit_facts``, the git part of the shared S5 commit rule.
    """
    import subprocess

    import push_io
    from config import AGENT_DIR

    def git(*a):
        """Run git in the repo; return the completed process (never raises on a git error)."""
        return subprocess.run(["git", "-C", str(AGENT_DIR), *a], capture_output=True)

    state = push_io.git_state()
    facts = push_io.commit_facts(frozen_commit, "HEAD", AGENT_DIR)
    tracked = {}
    for p in paths:
        try:
            rel = Path(p).resolve().relative_to(AGENT_DIR.resolve()).as_posix()
        except ValueError:
            tracked[str(p)] = False
            continue
        tracked[str(p)] = git("ls-files", "--error-unmatch", "--", rel).returncode == 0
    return {"head": state["commit"], "clean": state["clean"], "frozen": facts["frozen"], "tracked": tracked,
            "ancestor": facts["ancestor"], "changed": facts["changed"]}


def check_outer_gate(args) -> dict:
    """The F2 gate of an --outer-after-f2 (S5) run; stops unless every check passes.

    Needs results/dev_lk_push/freeze_F2.json in push_io's format, with every file it hashes
    unchanged (``push_io.read_freeze``: registry.csv, C10's selection files, the S5 --fold-models
    files), committed together with registry.csv, and a clean tree. The --fold-models file must
    be committed and be one of the freeze file's ``fold_models`` (by sha256). The code must be the
    frozen code by the S5 commit rule (``push_io.s5_code_problems``): HEAD is the frozen commit,
    or a later commit that changes only push outputs, logs and documents, such as the commit that
    adds freeze_F2.json. Every --fold-models row names its frozen config_id (:func:`push_plan`).
    Returns what config.json records, with the S5 shared drop (``push_rotations.S5_DROP_SHARED``).
    """
    import push_io
    import push_rotations

    path = push_io.freeze_path()
    if not path.exists():
        raise SystemExit(f"--outer-after-f2 (S5) runs only after F2: {path} does not exist")
    if not args.fold_models:
        raise SystemExit("--outer-after-f2 needs --fold-models (the per-fold winners frozen at F2)")
    freeze = push_io.read_freeze()
    push_io.check_frozen_fold_models(freeze, args.fold_models)
    registry = push_io.registry_path()
    facts = s5_git_facts(freeze["commit"], [path, registry, Path(args.fold_models)])
    if not facts["clean"]:
        raise SystemExit("--outer-after-f2 runs from a clean tree: commit or remove the uncommitted changes first")
    untracked = [p for p, ok in facts["tracked"].items() if not ok]
    if untracked:
        raise SystemExit(f"--outer-after-f2: commit these files first: {untracked}")
    problems = push_io.s5_code_problems(freeze["commit"], facts["frozen"], facts["head"], facts["ancestor"],
                                        facts["changed"])
    if problems:
        raise SystemExit("--outer-after-f2: " + "; ".join(problems))
    return {"frozen_commit": facts["frozen"], "freeze_sha256": push_io.sha256_file(path),
            "s5_drop_shared": bool(push_rotations.S5_DROP_SHARED)}


def check_s5_eval_batch(args, plan: list) -> None:
    """Stop unless each S5 refit of a neural net predicts with the eval batch of the inner fit it
    repeats (spec section 7; S0 critique 23).

    The eval batch is a resource setting outside config_id (``push_io.ID_EXCLUDED``), so the
    queue's exit-6 retry can lower it within a config. It can change float rounding and so, in a
    near tie, the chosen epoch: an S5 refit at another eval batch might not be the selected inner
    fit. For each planned (config, arm) of the run's family, at each of its (fold seed, fold)
    units and the run's reps, the ok rotation-0 fits of registry.csv (frozen at F2) must have this
    run's --eval-batch. Fits without an inner one (the control arms' reps 1-2) are not checked.
    """
    import push_io

    nn = {(c.config_id, c.arm): c for c in plan if c.arch == "mlp" or c.arch in CONVS}
    reg = push_io.read_fits(push_io.registry_path())
    if not nn or reg.empty or "eval_batch" not in reg.columns:
        return
    num = {k: pd.to_numeric(reg[k], errors="coerce").to_numpy() for k in ("fold_seed", "fold", "rotation", "rep",
                                                                           "eval_batch")}
    keep = (reg.status == "ok").to_numpy() & (reg.family.astype(str) == str(args.family)).to_numpy()
    bad = []
    for i in np.flatnonzero(keep & (num["rotation"] == 0) & np.isfinite(num["eval_batch"])):
        c = nn.get((str(reg.config_id.iloc[i]), str(reg.arm.iloc[i])))
        unit, rep = (int(num["fold_seed"][i]), int(num["fold"][i])), int(num["rep"][i])
        if c is not None and unit in c.units and rep in args.reps and int(num["eval_batch"][i]) != args.eval_batch:
            bad.append(f"{c.model} s{unit[0]} f{unit[1]} rep{rep} at {int(num['eval_batch'][i])}")
    if bad:
        raise SystemExit(f"--outer-after-f2: an S5 refit predicts with the eval batch of the inner fit it repeats (it "
                         f"can change the chosen epoch), but this run has --eval-batch {args.eval_batch} and the inner "
                         f"fits {bad[:3]}{' ...' if len(bad) > 3 else ''}; refit them in an S5 run with their "
                         "eval batch")


def push_feats(args, models, samples: pd.DataFrame, cpg_names: list, n_rows: int) -> dict:
    """The optional inputs of a push run's models (as ``main`` loads them, without the benchmark)."""
    margs = [model_args(m, args) for m in models]
    feats = {}
    if any(a.cell != "0" for a in margs):
        from cell_composition import load_cell_composition

        feats["cov"] = load_cell_composition("train", args.cell_reference).reindex(samples.index).to_numpy()
    if any(a.icc != "none" for a in margs):
        from probe_reliability import load_probe_reliability

        feats["icc"] = load_probe_reliability(cpg_names, source=args.icc_source).to_numpy()
    if args.sample_norm == "quantile":
        from sample_quantiles import load_sample_quantiles

        feats["qnorm"] = load_sample_quantiles("train")
        if len(feats["qnorm"]) != n_rows:
            raise RuntimeError("sample_quantiles_train.npy does not match the matrix; rerun src/sample_quantiles.py")
    return feats


def rows_design(X, rows, device) -> Callable:
    """A ``targets`` entry of :func:`prepare_fold`: the standardized design of ``rows`` of X.

    The call of run_fold's test design, for other rows: the va rows of a push run (and, after F2
    only, the outer-test rows of an S5 run).
    """
    rows = np.asarray(rows)
    return lambda cols, fill, c, s, tf=None: prepare_design(X, rows, cols, fill, c, s, device=device,
                                                             transform=tf)[0].float()


def smoke_model_name(name: str, args) -> str:
    """The name a smoke run fits: a neural net gets patience = its epochs (res_patience for "enet+"
    corrections), set last so that it also overrides the model's own ``@patience``; every epoch
    runs, so the epoch count is not a validation result."""
    residual, arch, _ = parse_model(name)
    if arch != "mlp" and arch not in CONVS:
        return name
    key = "res_patience" if residual else "patience"
    return f"{name}{',' if '@' in name else '@'}{key}={model_args(name, args).epochs}"


def ram_peak_gb() -> float:
    """Peak RAM of this process in GB: the peak working set on Windows, else the max RSS."""
    import sys

    try:
        import psutil
    except ImportError:
        return float("nan")
    peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    if peak is not None:
        return round(peak / 1e9, 3)
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss          # kB on Linux, bytes on macOS
    return round(rss / (1e9 if sys.platform == "darwin" else 1e6), 3)


def free_gpu_memory(device) -> None:
    """Release the cached GPU memory of a finished or failed fit (nothing to do on the CPU).

    Call it outside an ``except`` block: until the block ends, the exception's traceback holds
    the failed fit's tensors, and their memory cannot be released.
    """
    import gc

    gc.collect()
    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def push_fit_error(err: BaseException) -> tuple[int, str, str]:
    """(exit code, cause, exception name) of a failure that ends one fit of a push run
    (``PUSH_FIT_ERRORS``). The caller keeps this, not the exception and its traceback."""
    return next((code, what, type(err).__name__) for c, code, what in PUSH_FIT_ERRORS if isinstance(err, c))


def smoke_row(job: PushJob, c: PushConfig, info: dict, prep_s: float, seconds: float, exit_code: int) -> dict:
    """One smoke.csv row: sizes, time and memory of a fit (push_io.SMOKE_COLUMNS), never a score."""
    a = model_args(c.model, job.args)
    gnn, nn_arch = c.arch in CONVS, c.arch == "mlp" or c.arch in CONVS
    epochs = info.get("epochs_run")
    return {"model": c.model, "arm": c.arm, "arch": c.arch, "k": info.get("k", c.k),
            "hidden": a.hidden if gnn else None, "layers": a.layers if gnn else None,
            "batch": a.batch if nn_arch else None, "eval_batch": a.eval_batch if nn_arch else None,
            "n_edges": info.get("n_edges"), "mean_degree": info.get("mean_degree"), "prep_s": round(prep_s, 2),
            "time_s": round(seconds, 2), "epochs_run": epochs,
            "sec_per_epoch": round(seconds / epochs, 3) if epochs else None,
            **{key: info.get(key) for key in GPU_PEAK_KEYS}, "ram_peak_gb": ram_peak_gb(), "exit_code": exit_code}


def print_smoke(tag: str, row: dict) -> None:
    """The console line of a smoke fit: the smoke.csv columns only."""
    def show(v, fmt):
        """``v`` formatted, or '-' when it is missing."""
        return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, fmt)

    print(f"smoke {tag}: k {row['k']}, prep {show(row['prep_s'], '.1f')} s, fit {show(row['time_s'], '.1f')} s, "
          f"{show(row['epochs_run'], '')} epochs, {show(row['sec_per_epoch'], '.2f')} s/epoch, GPU "
          f"{show(row['gpu_peak_alloc_gb'], '.2f')}/{show(row['gpu_peak_reserved_gb'], '.2f')} GB, RAM "
          f"{show(row['ram_peak_gb'], '.2f')} GB, exit {row['exit_code']}", flush=True)


def eval_batch_info(c: PushConfig, args) -> dict:
    """The eval batch of a neural net's fit, as a fit-row column ({} for other models).

    A resource setting, not part of config_id: a retry with a smaller one is the same config
    (push_queue's exit-6 retry), so each fit row records the eval batch it ran with.
    """
    return {"eval_batch": int(args.eval_batch)} if c.arch == "mlp" or c.arch in CONVS else {}


def record_failure(job: PushJob, unit: tuple, rep: int, c: PushConfig, failure: tuple, n_train: int,
                   seconds: float, prep_s: float | None, gpu: dict | None = None) -> None:
    """Record a fit that failed (S0 amendment 8): a status row (smoke: an exit code), and go on.

    ``failure`` is :func:`push_fit_error`'s (exit code, cause, exception name).
    """
    import push_io

    code, what, error = failure
    s, f, r = unit
    tag = f"s{s} f{f} r{r} rep{rep} {c.model}"
    if job.kind == "smoke":
        row = smoke_row(job, c, dict(gpu or {}), prep_s or 0.0, seconds, code)
        job.smoke_rows.append(row)
        push_io.write_smoke(job.out, job.smoke_rows)
        print_smoke(tag, row)
        return
    info = {"model": c.model, "n_train": n_train, "time_s": round(seconds, 1), "error": error, **(gpu or {}),
            **eval_batch_info(c, job.args)}
    if prep_s is not None:
        info["prep_s"] = round(prep_s, 1)
    status = push_io.exit_status(code)
    job.writer.write_fit(s, f, r, rep, c.config_id, c.arm, status=status, info=info)
    print(f"{tag} failed ({status}: {what}); recorded, going on", flush=True)


def fit_done(job: PushJob, unit: tuple, rep: int, c: PushConfig) -> bool:
    """True if a resumed run already has this fit (smoke: a smoke.csv row of the model)."""
    if job.kind == "smoke":
        return any(row.get("model") == c.model for row in job.smoke_rows)
    return (*unit, rep, c.config_id, c.arm) in job.done


def push_fit(job: PushJob, prep: Prep, c: PushConfig, unit: tuple, rep: int, te_ids, n_share: int) -> None:
    """Fit one (config, arm, rep) on a prepared unit and write it (or its failure).

    The GPU cache is emptied before the fit, so its reserved-memory peak is its own and not that
    of an earlier, larger fit (smoke runs compare these peaks across models).
    """
    import push_io

    s, f, r = unit
    args, tag = job.args, f"s{s} f{f} r{r} rep{rep} {c.model}"
    name = smoke_model_name(c.model, args) if job.kind == "smoke" else c.model
    free_gpu_memory(args.device)
    t1 = time.time()
    failure = None
    try:
        preds, info = fit_one(prep, name, args, rep=rep)
    except PUSH_FIT_ERROR_TYPES as e:
        failure = push_fit_error(e)
        gpu = gpu_peak(args.device)                     # the peak up to the failure (fit_one reset it)
    seconds = time.time() - t1
    if failure is not None:                             # the exception is gone: its tensors can be freed
        free_gpu_memory(args.device)
        record_failure(job, unit, rep, c, failure, len(prep.tr), seconds, prep.t_prep, gpu)
        return
    if job.kind == "smoke":
        row = smoke_row(job, c, info, prep.t_prep, seconds, 0)
        job.smoke_rows.append(row)
        push_io.write_smoke(job.out, job.smoke_rows)
        print_smoke(tag, row)
        return
    outer = job.kind == "outer"
    row = job.writer.write_fit(s, f, r, rep, c.config_id, c.arm, pred=preds["va"],
                               info={**info, "models_sharing_prep": n_share, **eval_batch_info(c, args)},
                               outer_pred=pd.Series(preds["te"], index=te_ids) if outer else None)
    gb = info.get("gpu_peak_reserved_gb", 0.0)
    if outer:                                           # S5: no score of any kind on the console
        print(f"{tag}: predictions written (va and outer rows), {info['time_s']:.0f} s, {gb:.1f} GB", flush=True)
    else:
        print(f"{tag} inner MAE {row['val_mae_pooled']:.2f} (cohort-mean {row['val_mae_cohort']:.2f}), "
              f"{info['time_s']:.0f} s, {gb:.1f} GB", flush=True)


def run_inner(job: PushJob, seed: int, fold: int, age_sealed: np.ndarray) -> None:
    """Every planned fit of one outer fold of a push run: rotations x CpG counts x reps x models.

    Rows (``push_rotations``): the pilot's 6 cohort groups of the outer-training rows; rotation r
    validates on group r and trains on the others, without the shared samples. For each distinct
    k of the fold's models, :func:`prepare_fold` gets ``targets`` with the va design only ("te"
    is added in an S5 run, after F2; a smoke run predicts nothing) and the ages ``age_sealed``, in
    which the outer-test and shared ages are NaN. Then :func:`fit_one` runs per rep and model; it
    checks that every prediction is finite. The writer gets the va rows (checked against the
    outer test fold), then each fit. A fit that fails (``PUSH_FIT_ERRORS``) gets a status row.
    """
    import push_io
    from push_rotations import hold_groups, outer_split, rotation_rows

    configs = [c for c in job.plan if (seed, fold) in c.units]
    if not configs:
        return
    args = job.args
    tr_all, te = outer_split(job.folds[f"lso_s{seed}"].to_numpy(), fold)
    if not np.isnan(age_sealed[te]).all():
        raise push_io.SealedError(f"s{seed} f{fold}: outer-test ages reached run_inner")
    te_ids = job.meta.index[te]
    hold = hold_groups("lso", job.cohorts, job.donors, tr_all, seed, fold)
    groups = {}
    for c in configs:                                   # one preparation per distinct k
        groups.setdefault(c.k, []).append(c)
    for r in args.rotations:
        tr, va = rotation_rows(tr_all, hold, r, job.drop, cohorts=job.cohorts)
        push_io.assert_no_outer_test_rows(job.meta.index[np.concatenate([tr, va])], te_ids)
        if job.writer is not None:
            job.writer.write_rows(seed, fold, r, push_io.rows_frame(job.meta.assign(Age=age_sealed), job.cohorts, va),
                                  te_ids=te_ids)
        for k, group in groups.items():
            todo = [(rep, c) for rep in args.reps for c in group if not fit_done(job, (seed, fold, r), rep, c)]
            if not todo:
                continue
            rows = {} if job.kind == "smoke" else {"va": va}
            if job.kind == "outer":
                rows["te"] = te                         # S5 only: F2 is checked (check_outer_gate)
            targets = {t: rows_design(job.X, idx, args.device) for t, idx in rows.items()}
            feats = job.feats
            if feats.get("cov") is not None:
                feats = {**feats, "target_cov": {t: feats["cov"][idx] for t, idx in rows.items()}}
            run_args = copy.copy(args)
            run_args.models = [c.model for c in group]  # the graph kinds this preparation builds
            t0 = time.time()
            failure = None
            try:
                prep = prepare_fold(job.X, job.cpg_names, tr, va, targets, "lso", job.cohorts, job.donors,
                                    age_sealed, seed, fold, run_args, feats=feats, k=k, rotation=r)
            except PUSH_FIT_ERROR_TYPES as e:          # e.g. a rewiring failure of rep 0's graphs
                failure = push_fit_error(e)
            if failure is not None:                     # freed once the exception is gone (free_gpu_memory)
                seconds = time.time() - t0
                free_gpu_memory(args.device)
                for rep, c in todo:
                    record_failure(job, (seed, fold, r), rep, c, failure, len(tr), 0.0, seconds)
                continue
            for rep, c in todo:
                push_fit(job, prep, c, (seed, fold, r), rep, te_ids, n_share=len(group) * len(args.reps))
            del prep
            free_gpu_memory(args.device)


def main_push(args) -> None:
    """A sealed push run (S0 component C4): --val-only (S1-S4), --smoke, or --outer-after-f2 (S5).

    Called by :func:`main` after its own checks (and the --gpu-mem-fraction cap). Before any data
    is read: the flags (:func:`check_push_args`), the models and their config_ids
    (:func:`push_plan`), the shared-sample list and, for S5, the F2 gate (:func:`check_outer_gate`).
    Then push_io writes config.json (``finished`` false; a resume must have the same args and
    commit) and configs.csv, the data is loaded as in ``main``, and the units run in --seeds,
    --folds, --rotations order (:func:`run_inner`). It never calls run_fold, summarize or
    make_figure and writes nothing outside results/dev_lk_push/<kind>/<tag>/.

    A fit that runs out of GPU memory while predicting gets status exit_6, and the run goes on
    (amendment 8). After every other fit, the run ends with exit 6 while such a fit can still be
    refit with a smaller eval batch: the queue then resumes it with half the eval batch, and a
    resume (kind runs) refits the exit_6 fits recorded at a larger eval batch
    (``push_io.done_keys``). Other failed fits stay recorded and are not refit.
    """
    import push_io
    from push_rotations import drop_mask, outer_split, s5_drop
    from push_shared import sha256_file

    kind = check_push_args(args)
    fold_rows = read_fold_models(args.fold_models) if args.fold_models else None
    set_push_models(args, fold_rows)
    shared_ids, shared_sha = load_push_shared(args)
    gate = check_outer_gate(args) if kind == "outer" else None
    plan = push_plan(args, fold_rows, shared_sha)
    if kind == "outer":
        check_s5_eval_batch(args, plan)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    for seed in args.seeds:
        col = f"lso_s{seed}"
        if col not in folds.columns:
            raise SystemExit(f"--seeds {seed}: outer_folds.csv has no column {col}")
        absent = sorted(set(args.folds) - set(folds[col]))
        if absent:
            raise SystemExit(f"--folds {absent}: not outer folds of {col}")
    out = push_io.run_dir(kind, args.out_tag)

    t0 = time.time()
    cfg = push_io.start_run(out, args, resume=args.resume, shared_sha256=shared_sha)
    extra = dict(gate or {})
    if args.fold_models:
        extra["fold_models_sha256"] = sha256_file(args.fold_models)
    if extra:
        cfg.update(extra)
        push_io.atomic_write(out / "config.json", (json.dumps(cfg, indent=2) + "\n").encode())
    writer, done, smoke_rows = None, set(), []
    if kind == "smoke":
        if args.resume and (out / "smoke.csv").exists():
            smoke_rows = pd.read_csv(out / "smoke.csv").to_dict("records")
    else:
        writer = push_io.InnerWriter(out)
        writer.set_configs([{"model": c.model, "arm": c.arm, "resolved": c.resolved, "fold_units": c.units,
                             "rotations": args.rotations, "reps": args.reps} for c in plan])
        retry = args.eval_batch if kind == "runs" else None   # S5 keeps its eval batch (F2 froze it)
        done = push_io.done_keys(out, retry_eval_batch=retry) if args.resume else set()
    print(f"sealed push run ({cfg['mode']}), stage {args.stage or 'S5'}, family {args.family}: "
          f"results/dev_lk_push/{kind}/{out.name}; {len(plan)} configs x arms; fold seeds {args.seeds}, folds "
          f"{args.folds}, rotations {args.rotations}, reps {args.reps}", flush=True)
    if args.resume:
        print(f"resume: {len(done) or len(smoke_rows)} fits already done", flush=True)

    X, cpg_names, samples = load_common_matrix(mmap=True)
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    print(f"mapped X {tuple(X.shape)} (CPU; compute on {args.device}) in {time.time() - t0:.0f}s", flush=True)
    if list(folds.index) != list(samples.index):
        raise RuntimeError("outer folds and matrix rows differ")
    drop = drop_mask(samples.index, shared_ids)
    if kind == "outer":
        drop = s5_drop(drop)                            # Q1: push_rotations.S5_DROP_SHARED
    age = samples["Age"].to_numpy(dtype=np.float64)
    job = PushJob(args=args, kind=kind, out=out, plan=plan, writer=writer, done=done, smoke_rows=smoke_rows, X=X,
                  cpg_names=cpg_names, meta=samples[["DatasetID", "Platform"]].copy(), cohorts=cohorts, donors=donors,
                  folds=folds, feats=push_feats(args, args.models, samples, cpg_names, len(samples)), drop=drop)
    for seed in args.seeds:
        for fold in args.folds:
            te = outer_split(folds[f"lso_s{seed}"].to_numpy(), fold)[1]
            age_sealed = age.copy()
            age_sealed[te] = np.nan                     # outer-test ages never reach a fit
            age_sealed[drop] = np.nan                   # nor do the ages of the left-out shared samples
            run_inner(job, seed, fold, age_sealed)
    push_io.finish_run(out)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
    oom = push_io.eval_oom_keys(out, args.eval_batch) if kind != "smoke" else set()
    if oom:
        print(f"STOPPED (exit {EXIT_EVAL_OOM}): {len(oom)} fits ran out of GPU memory while predicting at eval batch "
              f"{args.eval_batch}; a --resume with a smaller --eval-batch refits them", flush=True)
        raise SystemExit(EXIT_EVAL_OOM)


if __name__ == "__main__":
    run_cli()
