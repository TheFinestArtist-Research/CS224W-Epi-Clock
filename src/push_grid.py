"""Config grids of the GNN push (S0 component C9): results/dev_lk_push/grids/<family>.csv.

PROVISIONAL. The range table below (``NN_RANGES``, ``ENET_RANGES``, ``LGBM_RANGES`` and
``SEC_GRAPHS``) is a draft. F1b fixes it after the smoke test, which measures only time and
memory (reports/plan/plan_gnn_push.md section 5). Until then ``PROVISIONAL`` is True, the
manifest says so, and ``load_grid`` refuses the grids unless the caller allows a draft.

Rules (protocol_p1.md section 8, F1a; S0 spec C9 with amendments 2, 6, 7, 10 and 15):

- Ranges are literature defaults or round grids, never pilot winners. Each range names its
  source.
- Every clock type gets 24 configs (amendment 2):
  - GNN: G1 (16 rows: gcn, gin or sage with the linear skip) and G3 (8 rows, anchored to the
    ElasticNet: 4 ``enet+`` corrections and 4 with ``skip_init = 1``);
  - MLP (``mlp``): 24 rows, each the mirror of one G1 row (the first 16) or one G3 row (the
    last 8, as ``enet+mlp`` or ``mlp@skip_init=1``);
  - matched ElasticNet (``enet``, C8): the full grid of 4 k values x 6 l1_ratio values.
- An MLP row shares every non-graph knob with the GNN row it mirrors. Only width and depth map
  across: ``mlp_width = 4 x hidden`` and ``mlp_depth = layers`` (amendment 7).
- A row sets only the knobs that act on its model (amendment 6, ``applicable_knobs``):
  ``enet+`` rows draw res_lr, res_weight_decay and res_patience (not lr, weight_decay,
  patience or skip_init); MLP rows never set hidden, layers or the readout knobs; GNN rows never
  set mlp_width or mlp_depth.
- With ``cosine = 1``, patience (res_patience for ``enet+`` rows) equals epochs, and epochs come
  from {40, 80, 150}. With ``cosine = 0``, epochs stay at the cap of 150 and early stopping uses
  the drawn patience (amendment 10).
- Primary families (G1, G3, mlp, enet, lgbm) use only the P1 graph (|r| >= 0.45, at most 10
  partners per CpG), the arms comethyl, rewired, er and empty, and the archs of
  ``PRIMARY_ARCHS`` (amendment 15).
- Secondary families (sec_signed, sec_ageadj) repeat the first G1 row of each arch with the
  signed or the age-adjusted graph and that graph's own controls. They are labeled "chosen on
  inner graph effect" and never give a primary clock. Their runs pass ``--family <family>``
  and ``--label-secondary`` (spec C4), and their graph kinds land with C7.
- LightGBM (``lgbm``, 8 rows) is optional (third in the cut order) and is not a clock type of
  the nested test.

How rows are drawn: random search with balanced levels. For each knob, every level is used
equally often (up to one) among the rows that draw it, in an order shuffled by a ``numpy``
generator seeded with ``GRID_SEED`` and the family name. The global random state is never used.
A draw with two equal rows, or two equal MLP mirrors, is replaced by the next draw. The
ElasticNet and LightGBM grids are full factorial grids (no draw).

Each row has:
- ``model``: the real arm in train_gnn's ``[enet+]arch[_graph]@key=value,...`` form. ``k`` is
  always given; the other knobs only when they differ from their default (``DEFAULTS``).
- ``settings``: JSON with every knob that acts on the model, and the same knobs as columns.
- ``arms``: the graph kinds the config runs with (real arm first; ``none`` without a graph).
  ``arm_models`` gives their model names. The arms of a config share its config_id.
- ``config_id``: the grid's id, the first 10 hex digits of sha1 over (residual, arch, graph,
  settings, k, threshold, max_degree). The run-level config_id of push_io (C3) also covers
  run-level flags, so the two differ: join a grid with run outputs on ``model``. Read the column
  as a string (``load_grid`` does).
- ``threshold``, ``max_degree``: the graph flags of the run (in a primary family always the P1
  values, also for rows without a graph).
- ``mirror_of``: the config_id of the row it mirrors (MLP and secondary rows), else empty.

Outputs (results/dev_lk_push/grids/): <family>.csv for each family, ranges.csv (the range
table) and manifest.json (the sha256 of each file, the seed and the PROVISIONAL flag). The
script stops when the folder already holds a different grid, unless ``--replace`` (for F1b).
It reads no data and no run outputs, only its own grid folder.

Run from the repo root::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/push_grid.py
"""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import os
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from config import RESULTS_DIR

GRID_DIR = RESULTS_DIR / "dev_lk_push" / "grids"
PROVISIONAL = True                 # F1b sets False when it fixes the range table
GRID_SEED = 20261031               # fixed before any draw (the date of F1a)
MAX_DRAWS = 100                    # redraws allowed when a draw repeats a row
THRESHOLD, MAX_DEGREE = 0.45, 10   # the P1 graph, the only one in a primary family (F1a)
WIDTH_PER_HIDDEN = 4               # MLP mirror: mlp_width = 4 x hidden, mlp_depth = layers

GNN_ARCHS = ("gcn", "gin", "sage")
PRIMARY_ARCHS = ("gcn", "gin", "sage", "mlp", "enet", "menet", "lgbm")
PRIMARY_GRAPHS = ("comethyl", "rewired", "er", "empty")
ARMS = {"none": ("none",),
        "comethyl": PRIMARY_GRAPHS,
        "signed": ("signed", "signed_rewired", "signed_er", "signed_empty", "signed_shuffled"),
        "ageadj": ("ageadj", "ageadj_rewired", "ageadj_er", "ageadj_empty")}

PRIMARY_FAMILIES = ("G1", "G3", "mlp", "enet", "lgbm")
SECONDARY_FAMILIES = ("sec_signed", "sec_ageadj")
FAMILIES = PRIMARY_FAMILIES + SECONDARY_FAMILIES
FAMILY_SIZE = {"G1": 16, "G3": 8, "mlp": 24, "enet": 24, "lgbm": 8,
               "sec_signed": 3, "sec_ageadj": 3}
CLOCK_OF = {"G1": "gnn", "G3": "gnn", "mlp": "mlp", "enet": "enet", "lgbm": "lgbm",
            "sec_signed": "secondary", "sec_ageadj": "secondary"}
CONFIGS_PER_CLOCK = 24             # every clock type of the nested test (amendment 2)
NESTED_CLOCKS = ("gnn", "mlp", "enet")

# Defaults: train_gnn's argparse today plus the new keys of the spec's C0 table. A model name
# leaves out a knob at its default.
DEFAULTS = {
    "k": 2000,
    "hidden": 32,
    "layers": 2,
    "rank": 0,
    "readout_hidden": 0,
    "lap_pe": 0,
    "mlp_width": 256,
    "mlp_depth": 2,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "res_lr": 1e-4,
    "res_weight_decay": 1e-2,
    "dropout": 0.2,
    "batch": 128,
    "epochs": 150,
    "patience": 20,
    "res_patience": 40,
    "huber": 0.0,
    "cohort_weight": 0.0,
    "cosine": 0,
    "noise": 0.0,
    "skip_init": 0,
    "skip_l1": 0.0,
    "skip_wd": -1.0,
    "lgbm_leaves": 15,
    "lgbm_lr": 0.03,
    "lgbm_colsample": 0.3,
    "lgbm_rounds": 3000,
}
# The new per-model keys of the spec's C0 table (the others are in train_gnn.TUNABLE today).
C0_NEW_KNOBS = ("k", "huber", "cohort_weight", "cosine", "noise", "skip_l1", "skip_wd",
                "skip_init", "rank", "readout_hidden", "mlp_width", "mlp_depth", "lap_pe",
                "lgbm_leaves", "lgbm_lr", "lgbm_colsample")

# Which knobs act on which model (amendment 6). The canonical order of names and columns is
# the order of DEFAULTS, then the matched ElasticNet's knobs.
NN_COMMON = ("k", "dropout", "batch", "epochs", "huber", "cohort_weight", "cosine", "noise",
             "skip_l1", "skip_wd")
PLAIN_ONLY = ("lr", "weight_decay", "patience", "skip_init")     # enet+ models use res_* instead
RESIDUAL_ONLY = ("res_lr", "res_weight_decay", "res_patience")
GNN_ONLY = ("hidden", "layers", "rank", "readout_hidden", "lap_pe")   # graph knobs: not mirrored
MLP_ONLY = ("mlp_width", "mlp_depth")
LGBM_KNOBS = ("k", "lgbm_leaves", "lgbm_lr", "lgbm_colsample", "lgbm_rounds")
ENET_KNOBS = ("k", "l1_ratio", "max_iter", "n_alphas")        # matched_enet.py (C8)
KNOB_ORDER = tuple(DEFAULTS) + ("l1_ratio", "max_iter", "n_alphas")
KNOB_TYPES = {**{key: type(v) for key, v in DEFAULTS.items()}, "l1_ratio": float, "max_iter": int,
              "n_alphas": int}


class Range(NamedTuple):
    """One line of the range table: the levels, the rows that draw them, and their source."""

    values: tuple
    rows: str
    source: str


# -------------------------------------------------------------------------------------------
# RANGE TABLE: PROVISIONAL. F1b fixes it after the smoke test (time and memory only).
# Literature defaults or round grids only, never pilot winners (F1a).
# -------------------------------------------------------------------------------------------
NN_RANGES = {   # G1 and G3 draw these; MLP and secondary rows copy them from their GNN row
    "anchor": Range(("residual", "skip_init"), "G3",
                    "spec C9: enet+ correction or skip_init = 1; 4 rows each"),
    "arch": Range(GNN_ARCHS, "G1, G3", "plan section 2: R* is a GCN, GIN or GraphSAGE"),
    "k": Range((1000, 2000, 5000), "all",
               "round grid around P1's 2000; 5000 is the largest k of the smoke test"),
    "hidden": Range((32, 64, 128), "all",
                    "powers of 2 from P1's 32 to the smoke test's 128; MLP width = 4 x hidden"),
    "layers": Range((2, 3), "all",
                    "2 as in GCN (Kipf and Welling 2017); 3 = smoke-test maximum; "
                    "MLP depth = layers"),
    "readout": Range(("full", "rank16", "mlp64"), "all",
                     "spec C6 readouts: full N x H, low rank (rank = 16, a round power of 2) or "
                     "an MLP readout of width 64 (readout_hidden = 64, the smoke-test value)"),
    "lap_pe": Range((0,), "all",
                    "off: C7b is optional and first in the cut order; F1b adds a level only if "
                    "C7b has landed"),
    "lr": Range((3e-4, 1e-3, 3e-3), "rows without enet+",
                "half-decade grid around Adam's default 1e-3 (Kingma and Ba 2015)"),
    "weight_decay": Range((1e-5, 1e-4, 1e-3, 1e-2), "rows without enet+",
                          "decade grid up to AdamW's default 1e-2 (PyTorch)"),
    "res_lr": Range((1e-4, 3e-4, 1e-3), "enet+ rows",
                    "half-decade grid from a tenth of Adam's default to Adam's default"),
    "res_weight_decay": Range((1e-3, 1e-2, 1e-1), "enet+ rows",
                              "decade grid around AdamW's default 1e-2 (PyTorch)"),
    "dropout": Range((0.0, 0.2, 0.5), "all",
                     "none, light, and 0.5 as in GCN and GIN (Kipf and Welling 2017; "
                     "Xu et al. 2019)"),
    "batch": Range((64, 128), "all", "powers of 2 up to the smoke test's 128"),
    "cosine": Range((0, 1), "all", "spec C5: constant learning rate or cosine schedule"),
    "epochs": Range((40, 80, 150), "cosine = 1 (cosine = 0: the cap of 150)",
                    "amendment 10: with cosine, patience = epochs, so the schedule runs to its "
                    "end"),
    "patience": Range((20, 40), "cosine = 0, rows without enet+ (cosine = 1: = epochs)",
                      "round grid"),
    "res_patience": Range((20, 40), "cosine = 0, enet+ rows (cosine = 1: = epochs)", "round grid"),
    "huber": Range((0.0, 1.0), "all",
                   "0 = MSE; 1.0 = the default delta of torch.nn.HuberLoss (target-SD units)"),
    "cohort_weight": Range((0.0, 0.5, 1.0), "all",
                           "spec C5: none, square root, equal cohort totals (w = n_cohort^-a)"),
    "noise": Range((0.0, 0.1, 0.2), "all", "round grid, SD of the standardized inputs"),
    "skip_l1": Range((0.0, 1e-4, 1e-3), "all", "decade grid"),
    "skip_wd": Range((-1.0, 0.0), "all",
                     "spec C5: same decay as the other weights (-1), or none on the skip (0)"),
}
READOUTS = {"full": (0, 0), "rank16": (16, 0), "mlp64": (0, 64)}   # -> (rank, readout_hidden)
ENET_RANGES = {   # full grid: 4 x 6 = 24 configs
    "k": Range((1000, 2000, 5000, 10000), "enet",
               "round grid up to the 10k CpGs of the 10k-CpG ElasticNet bar"),
    "l1_ratio": Range((0.1, 0.5, 0.7, 0.9, 0.95, 0.99), "enet",
                      "scikit-learn's suggested list for ElasticNetCV, without the pure lasso"),
    "max_iter": Range((2000,), "enet", "as fit_enet (train_gnn.py:248)"),
    "n_alphas": Range((40,), "enet", "as alpha_path (train_gnn.py:221)"),
}
LGBM_RANGES = {   # full grid: 2 x 2 x 2 = 8 configs (optional family)
    "k": Range((2000, 5000), "lgbm", "round grid: P1's 2000 and the networks' largest k"),
    "lgbm_leaves": Range((15, 31), "lgbm", "the code's 15 and LightGBM's default 31"),
    "lgbm_lr": Range((0.03, 0.1), "lgbm", "the code's 0.03 and LightGBM's default 0.1"),
    "lgbm_colsample": Range((0.3,), "lgbm", "the code's 0.3"),
    "lgbm_rounds": Range((3000,), "lgbm", "the code's 3000, with early stopping after 100"),
}
# Secondary families: graph kind, threshold, max_degree. Both keep the P1 rules, so only the
# construction changes. F1b may lower the ageadj threshold if the smoke test shows that graph
# almost empty (spec C7; an edge count, not a score).
SEC_GRAPHS = {"sec_signed": ("signed", 0.45, 10), "sec_ageadj": ("ageadj", 0.45, 10)}


@dataclass
class Config:
    """One grid row: the model, every knob that acts on it, and the graph rules it runs with."""

    family: str
    arch: str               # gcn, gin, sage, mlp, menet or lgbm
    residual: bool          # an enet+ correction model
    graph: str              # the real arm's graph kind; "none" for models without a graph
    settings: dict          # every applicable knob, in KNOB_ORDER
    threshold: float = THRESHOLD
    max_degree: int = MAX_DEGREE
    mirror_of: str = ""     # config_id of the row this one mirrors


def applicable_knobs(arch: str, residual: bool) -> tuple[str, ...]:
    """The knobs that act on a model (amendment 6), in KNOB_ORDER. A row sets exactly these."""
    if arch == "menet":
        keys = ENET_KNOBS
    elif arch == "lgbm":
        keys = LGBM_KNOBS
    elif arch in GNN_ARCHS + ("mlp",):
        keys = (NN_COMMON + (RESIDUAL_ONLY if residual else PLAIN_ONLY)
                + (MLP_ONLY if arch == "mlp" else GNN_ONLY))
    else:
        raise ValueError(f"no grid for arch {arch!r}")
    if residual and arch not in GNN_ARCHS + ("mlp",):
        raise ValueError(f"only neural nets can be enet+ corrections, not {arch!r}")
    return tuple(key for key in KNOB_ORDER if key in keys)


def fmt(value) -> str:
    """A knob value as written in a model name or the range table (floats in repr form: 0.0003)."""
    return repr(value) if isinstance(value, float) else str(value)


def model_name(cfg: Config, arm: str | None = None) -> str:
    """train_gnn model name of one arm (default: the real arm), e.g. 'enet+gin_rewired@k=5000,...'.

    ``k`` is always written; another knob only when it differs from its default, so a name never
    sets a knob at its default (and the matched ElasticNet's knobs, which have no default here,
    are always written).
    """
    arm = cfg.graph if arm is None else arm
    if arm not in ARMS.get(cfg.graph, ()):
        raise ValueError(f"{arm!r} is not an arm of a {cfg.graph!r} config")
    suffix = "" if arm in ("none", "comethyl") else "_" + arm
    base = ("enet+" if cfg.residual else "") + cfg.arch + suffix
    keys = [key for key, v in cfg.settings.items()
            if key == "k" or key not in DEFAULTS or v != DEFAULTS[key]]
    return base + "@" + ",".join(f"{key}={fmt(cfg.settings[key])}" for key in keys)


def arm_models(cfg: Config) -> list[str]:
    """Model names of every arm of a config, the real arm first. The arms share one config_id."""
    return [model_name(cfg, arm) for arm in ARMS[cfg.graph]]


def parse_settings(model: str) -> dict:
    """The ``key=value`` settings of a model name, typed (``'gcn@k=5000,lr=0.0003'`` -> dict).

    A non-integer value of an integer knob (``k=1000.5``) raises ValueError: it is not rounded.
    """
    out = {}
    for item in filter(None, model.partition("@")[2].split(",")):
        key, _, value = item.partition("=")
        number = float(value)
        if KNOB_TYPES[key] is int and not number.is_integer():
            raise ValueError(f"{model}: {key}={value} must be a whole number")
        out[key] = int(number) if KNOB_TYPES[key] is int else number
    return out


def resolved_settings(model: str, arch: str, residual: bool) -> dict:
    """Every applicable knob of a model name: its settings, and defaults for the knobs left out."""
    given = parse_settings(model)
    keys = applicable_knobs(arch, residual)
    extra = set(given) - set(keys)
    if extra:
        raise ValueError(f"{model}: {sorted(extra)} do not act on this model")
    return {key: given[key] if key in given else DEFAULTS[key] for key in keys}


def config_id(cfg: Config) -> str:
    """Grid id: first 10 hex digits of sha1 over (residual, arch, graph, settings, k, rules)."""
    key = {"residual": cfg.residual, "arch": cfg.arch, "graph": cfg.graph,
           "settings": dict(sorted(cfg.settings.items())), "k": cfg.settings["k"],
           "threshold": cfg.threshold, "max_degree": cfg.max_degree}
    blob = json.dumps(key, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def family_rng(family: str) -> np.random.Generator:
    """The family's own generator: GRID_SEED and a CRC of the family name (no global state)."""
    return np.random.default_rng([GRID_SEED, zlib.crc32(family.encode())])


def balanced(rng: np.random.Generator, values: tuple, n: int) -> list:
    """n levels of ``values``, each used n // len(values) or one more times, in random order."""
    m = len(values)
    idx = np.concatenate([np.tile(np.arange(m), n // m), rng.choice(m, n % m, replace=False)])
    return [values[i] for i in rng.permutation(idx)]


def _fill(rng: np.random.Generator, rows: list[dict], key: str, values: tuple, where=None) -> None:
    """Draw ``key`` for the rows that ``where`` accepts (all by default), balanced among them."""
    idx = [i for i, r in enumerate(rows) if where is None or where(r)]
    for i, v in zip(idx, balanced(rng, values, len(idx))):
        rows[i][key] = v


def draw_gnn(family: str, n: int, rng: np.random.Generator) -> list[Config]:
    """One draw of a GNN family: G1 (no anchor) or G3 (half enet+ corrections, half skip_init = 1).

    The draw order is fixed: the anchor, then the knobs every row draws, then the knobs of the
    corrections or of the other rows, then epochs and patience by the cosine rule.
    """
    R = NN_RANGES
    anchors = balanced(rng, R["anchor"].values, n) if family == "G3" else ["none"] * n
    rows = [{"anchor": a} for a in anchors]
    for key in ("arch", "k", "hidden", "layers", "readout", "lap_pe", "dropout", "batch", "huber",
                "cohort_weight", "cosine", "noise", "skip_l1", "skip_wd"):
        _fill(rng, rows, key, R[key].values)

    def res(r):
        """An enet+ correction row (it draws the res_* knobs)."""
        return r["anchor"] == "residual"

    def plain(r):
        """A row without enet+ (it draws lr, weight_decay and patience)."""
        return r["anchor"] != "residual"

    for key in ("lr", "weight_decay"):
        _fill(rng, rows, key, R[key].values, plain)
    for key in ("res_lr", "res_weight_decay"):
        _fill(rng, rows, key, R[key].values, res)
    _fill(rng, rows, "epochs", R["epochs"].values, lambda r: r["cosine"] == 1)
    _fill(rng, rows, "patience", R["patience"].values, lambda r: plain(r) and r["cosine"] == 0)
    _fill(rng, rows, "res_patience", R["res_patience"].values,
          lambda r: res(r) and r["cosine"] == 0)

    out = []
    for r in rows:
        anchor, arch = r.pop("anchor"), r.pop("arch")
        residual = anchor == "residual"
        r["rank"], r["readout_hidden"] = READOUTS[r.pop("readout")]
        r.setdefault("epochs", DEFAULTS["epochs"])
        if r["cosine"] == 1:                      # amendment 10: the schedule runs to its end
            r["res_patience" if residual else "patience"] = r["epochs"]
        if not residual:
            r["skip_init"] = int(anchor == "skip_init")
        keys = applicable_knobs(arch, residual)
        _require(set(r) == set(keys), f"{family}: drawn knobs {sorted(set(r) ^ set(keys))}, {arch}")
        out.append(Config(family, arch, residual, "comethyl", {key: r[key] for key in keys}))
    return out


def mlp_mirror(cfg: Config) -> Config:
    """The MLP row of a GNN row: every non-graph knob copied, width 4 x hidden, depth = layers."""
    s = {key: v for key, v in cfg.settings.items() if key not in GNN_ONLY}
    s["mlp_width"] = WIDTH_PER_HIDDEN * cfg.settings["hidden"]
    s["mlp_depth"] = cfg.settings["layers"]
    settings = {key: s[key] for key in applicable_knobs("mlp", cfg.residual)}
    return Config("mlp", "mlp", cfg.residual, "none", settings, mirror_of=config_id(cfg))


def gnn_family(family: str) -> list[Config]:
    """G1 or G3: the first draw whose rows, and whose MLP mirrors, are all distinct."""
    rng = family_rng(family)
    for _ in range(MAX_DRAWS):
        cfgs = draw_gnn(family, FAMILY_SIZE[family], rng)
        names = {model_name(c) for c in cfgs}
        mirrors = {model_name(mlp_mirror(c)) for c in cfgs}
        if len(names) == len(mirrors) == len(cfgs):
            return cfgs
    raise RuntimeError(f"{family}: no draw with distinct rows in {MAX_DRAWS} tries")


def factorial(family: str, arch: str, ranges: dict) -> list[Config]:
    """Full grid over the levels of ``ranges`` (the last knob varies fastest)."""
    keys = applicable_knobs(arch, False)
    _require(set(ranges) == set(keys), f"{family}: ranges {sorted(ranges)}, knobs {keys}")
    return [Config(family, arch, False, "none", dict(zip(keys, values)))
            for values in itertools.product(*(ranges[key].values for key in keys))]


def secondary(family: str, g1: list[Config]) -> list[Config]:
    """The first G1 row of each arch, with the family's graph (signed or age-adjusted)."""
    graph, threshold, max_degree = SEC_GRAPHS[family]
    first = {}
    for c in g1:
        first.setdefault(c.arch, c)
    return [Config(family, c.arch, c.residual, graph, dict(c.settings), threshold, max_degree,
                   mirror_of=config_id(c)) for c in (first[a] for a in GNN_ARCHS)]


def build_grids() -> dict[str, list[Config]]:
    """Every family's rows, checked with ``check_grids``."""
    g1, g3 = gnn_family("G1"), gnn_family("G3")
    grids = {"G1": g1, "G3": g3, "mlp": [mlp_mirror(c) for c in g1 + g3],
             "enet": factorial("enet", "menet", ENET_RANGES),
             "lgbm": factorial("lgbm", "lgbm", LGBM_RANGES)}
    for family in SECONDARY_FAMILIES:
        grids[family] = secondary(family, g1)
    check_grids(grids)
    return grids


def _require(ok: bool, message: str) -> None:
    """Raise ValueError(message) unless ``ok`` (a check that ``python -O`` keeps)."""
    if not ok:
        raise ValueError(message)


def check_grids(grids: dict[str, list[Config]]) -> None:
    """Stop (ValueError) if a grid breaks a rule of the module docstring.

    Checked: the family sizes and 24 configs per clock type; the primary graph, arms and archs;
    the ``sec_`` prefix and the graph of ``SEC_GRAPHS``; only applicable knobs; distinct rows
    and config_ids; the MLP mirror rule; secondary rows are copies of G1 rows; the cosine rule.
    ``build_grids`` and ``write_grids`` call it, so a changed range table or a hand-made grid
    cannot be written when it breaks these rules.
    """
    _require(set(grids) == set(FAMILIES), f"families {sorted(grids)}")
    per_clock = {}
    for family, cfgs in grids.items():
        _require(len(cfgs) == FAMILY_SIZE[family], f"{family}: {len(cfgs)} rows")
        per_clock[CLOCK_OF[family]] = per_clock.get(CLOCK_OF[family], 0) + len(cfgs)
        for c in cfgs:
            _require(c.graph in ARMS, f"{family}: unknown graph {c.graph!r}")
        _require(len({model_name(c) for c in cfgs}) == len(cfgs), f"{family}: repeated rows")
        for c in cfgs:
            name = model_name(c)
            _require(c.family == family, f"{name}: family {c.family} in grid {family}")
            if family in PRIMARY_FAMILIES:   # the graph rules first, before the arch is used
                _require((c.threshold, c.max_degree) == (THRESHOLD, MAX_DEGREE),
                         f"{name}: a primary family uses |r| >= {THRESHOLD}, {MAX_DEGREE} partners")
                _require(c.arch in PRIMARY_ARCHS, f"{name}: arch {c.arch} in a primary family")
                _require(set(ARMS[c.graph]) <= set(PRIMARY_GRAPHS) | {"none"},
                         f"{name}: graph {c.graph} in a primary family")
            else:
                _require(family.startswith("sec_")
                         and (c.graph, c.threshold, c.max_degree) == SEC_GRAPHS[family],
                         f"{name}: a {family} row needs the graph of SEC_GRAPHS, "
                         f"{SEC_GRAPHS[family]}")
                _require(c.arch in GNN_ARCHS, f"{name}: arch {c.arch} in a secondary family")
            _require(tuple(c.settings) == applicable_knobs(c.arch, c.residual), f"{name}: knobs")
            if c.arch in GNN_ARCHS + ("mlp",):
                s = c.settings
                patience = s["res_patience" if c.residual else "patience"]
                if s["cosine"] == 1:
                    _require(patience == s["epochs"], f"{name}: cosine needs patience = epochs")
                    _require(s["epochs"] in NN_RANGES["epochs"].values,
                             f"{name}: cosine epochs outside {NN_RANGES['epochs'].values}")
                else:
                    _require(s["epochs"] == DEFAULTS["epochs"], f"{name}: epochs without cosine")
    for clock in NESTED_CLOCKS:
        n = per_clock.get(clock)
        _require(n == CONFIGS_PER_CLOCK, f"clock {clock}: {n} configs, not {CONFIGS_PER_CLOCK}")
    ids = [config_id(c) for cfgs in grids.values() for c in cfgs]
    _require(len(set(ids)) == len(ids), "repeated config_id")
    gnn = {config_id(c): c for c in grids["G1"] + grids["G3"]}
    _require([c.mirror_of for c in grids["mlp"]] == list(gnn),
             "the MLP rows must mirror the G1 rows, then the G3 rows, in order")
    for c in grids["mlp"]:
        expected = mlp_mirror(gnn[c.mirror_of])
        _require((c.residual, c.settings) == (expected.residual, expected.settings),
                 f"{model_name(c)}: not the mirror of {c.mirror_of}")
    g1 = {config_id(c): c for c in grids["G1"]}
    for family in SECONDARY_FAMILIES:
        for c in grids[family]:
            source = g1.get(c.mirror_of)
            _require(source is not None and (c.arch, c.residual, c.settings)
                     == (source.arch, source.residual, source.settings),
                     f"{model_name(c)}: not a copy of the G1 row {c.mirror_of!r}")


def grid_frame(cfgs: list[Config]) -> pd.DataFrame:
    """One family as a table: the id columns, the settings JSON, and one column per knob."""
    knobs = [key for key in KNOB_ORDER if key != "k" and any(key in c.settings for c in cfgs)]
    rows = [{"config_id": config_id(c), "family": c.family, "model": model_name(c),
             "k": c.settings["k"], "clock": CLOCK_OF[c.family], "arch": c.arch,
             "residual": c.residual, "graph": c.graph, "arms": " ".join(ARMS[c.graph]),
             "threshold": c.threshold, "max_degree": c.max_degree, "mirror_of": c.mirror_of,
             "settings": json.dumps(c.settings, separators=(",", ":")),
             **{key: c.settings.get(key, "") for key in knobs}} for c in cfgs]
    return pd.DataFrame(rows)


def range_frame() -> pd.DataFrame:
    """The range table as written to ranges.csv, with its status (PROVISIONAL until F1b)."""
    status = "PROVISIONAL" if PROVISIONAL else "fixed at F1b"

    def line(group, knob, values, rows, source):
        """One row of ranges.csv."""
        return {"status": status, "group": group, "knob": knob, "values": values, "rows": rows,
                "source": source}

    out = [line("primary", "graph", f"comethyl |r|>={THRESHOLD:g} max_degree {MAX_DEGREE}",
                " ".join(PRIMARY_FAMILIES),
                "F1a: the P1 default graph, fixed; degree cap 30 is never selectable")]
    out += [line("networks", knob, " ".join(fmt(v) for v in r.values), r.rows, r.source)
            for knob, r in NN_RANGES.items()]
    out.append(line("networks", "mlp_width", f"{WIDTH_PER_HIDDEN} x hidden", "mlp",
                    "amendment 7: width and depth map from the mirrored GNN row"))
    out.append(line("networks", "mlp_depth", "= layers", "mlp", "amendment 7"))
    for group, table in (("enet", ENET_RANGES), ("lgbm", LGBM_RANGES)):
        out += [line(group, knob, " ".join(fmt(v) for v in r.values), r.rows, r.source)
                for knob, r in table.items()]
    for family, (graph, threshold, max_degree) in SEC_GRAPHS.items():
        out.append(line(family, "graph", f"{graph} |r|>={threshold:g} max_degree {max_degree}",
                        "the first G1 row of each arch",
                        "spec C7; the P1 graph rules, so only the construction changes"))
    return pd.DataFrame(out)


def _csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV text with "\\n" line ends on every system."""
    return df.to_csv(index=False, lineterminator="\n").encode()


def _sha256(data: bytes) -> str:
    """Hex sha256 of some bytes."""
    return hashlib.sha256(data).hexdigest()


def render(grids: dict[str, list[Config]]) -> dict[str, bytes]:
    """File name -> bytes for every family and ranges.csv."""
    files = {f"{family}.csv": _csv_bytes(grid_frame(grids[family])) for family in FAMILIES}
    files["ranges.csv"] = _csv_bytes(range_frame())
    return files


def _atomic_write(path: Path, data: bytes) -> None:
    """Write through a temporary file and ``os.replace``, so a reader never sees half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_grids(out: Path, grids: dict[str, list[Config]] | None = None,
                replace: bool = False) -> bool:
    """Write the grids, ranges.csv and manifest.json into ``out``.

    Returns False (and writes nothing) when ``out`` already holds this exact grid. Stops
    (SystemExit) when it holds a different one, unless ``replace``; then the files of the old
    manifest that the new grid does not have are removed. Given ``grids`` must pass
    ``check_grids`` (ValueError otherwise, before anything is written).
    """
    if grids is None:
        grids = build_grids()
    else:
        check_grids(grids)
    files = render(grids)
    manifest = {"provisional": PROVISIONAL, "grid_seed": GRID_SEED,
                "script_sha256": _sha256(Path(__file__).read_bytes()),
                "files": {name: _sha256(data) for name, data in files.items()},
                "counts": {family: FAMILY_SIZE[family] for family in FAMILIES}}
    man_path = out / "manifest.json"
    old = json.loads(man_path.read_text()) if man_path.exists() else None
    present = [name for name in files if (out / name).exists()]
    if old is not None or present:
        same_manifest = old is not None and all(old.get(key) == manifest[key]
                                                for key in ("provisional", "grid_seed", "files"))
        same_files = all((out / name).exists() and (out / name).read_bytes() == data
                         for name, data in files.items())
        if same_manifest and same_files:
            return False
        if not replace:
            held = ", ".join(present) or "manifest.json"
            raise SystemExit(f"{out} already holds a different grid ({held}). Grids change only "
                             "at F1b: pass --replace then, or choose another --out.")
        for name in (old or {}).get("files", {}):
            if name not in files and (out / name).exists():
                (out / name).unlink()
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        _atomic_write(out / name, data)
    _atomic_write(man_path, (json.dumps(manifest, indent=1) + "\n").encode())
    return True


def load_grid(family: str, folder: Path = GRID_DIR,
              allow_provisional: bool = False) -> pd.DataFrame:
    """Read one family's grid after checking its sha256 against manifest.json.

    Refuses a PROVISIONAL grid unless ``allow_provisional`` (smoke tests and code checks only;
    S1-S4 runs use the grid fixed at F1b). ``config_id`` and ``mirror_of`` are strings (an id
    can be all digits), and ``settings`` holds dicts.
    """
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["provisional"] and not allow_provisional:
        raise RuntimeError(f"{folder} holds a PROVISIONAL grid: F1b fixes the ranges before S1")
    name = f"{family}.csv"
    if name not in manifest["files"]:
        raise KeyError(f"{family}: not in {folder / 'manifest.json'}")
    data = (folder / name).read_bytes()
    if _sha256(data) != manifest["files"][name]:
        raise RuntimeError(f"{folder / name} changed after it was written (its sha256 differs "
                           "from the manifest)")
    text = {col: str for col in ("config_id", "family", "model", "clock", "arch", "graph", "arms",
                                 "mirror_of")}
    df = pd.read_csv(io.BytesIO(data), dtype=text)
    df["mirror_of"] = df["mirror_of"].fillna("")
    df["settings"] = df["settings"].map(json.loads)
    return df


def main(argv: list[str] | None = None) -> None:
    """Write every family's grid (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=GRID_DIR,
                    help="output folder (default: %(default)s)")
    ap.add_argument("--replace", action="store_true",
                    help="replace a different grid in --out (only when F1b fixes the ranges)")
    args = ap.parse_args(argv)
    grids = build_grids()
    written = write_grids(args.out, grids, replace=args.replace)
    label = "PROVISIONAL grid (F1b fixes the ranges)" if PROVISIONAL else "grid fixed at F1b"
    counts = ", ".join(f"{family} {len(grids[family])}" for family in FAMILIES)
    print(f"{label}: {counts}; {'written to' if written else 'unchanged in'} {args.out}")
    per_clock = {clock: sum(len(grids[f]) for f in FAMILIES if CLOCK_OF[f] == clock)
                 for clock in NESTED_CLOCKS}
    print("configs per clock type: " + ", ".join(f"{clock} {n}" for clock, n in per_clock.items()))


if __name__ == "__main__":
    main()
