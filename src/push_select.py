"""Inner selection of the GNN push before F2 (S0 component C10, with C10b).

The push (reports/plan/plan_gnn_push.md; protocol_p1.md section 8, the F1a and 08:02 entries)
chooses every clock on inner validation rows only. This script reads the registry
(results/dev_lk_push/registry.csv, written by ``push_registry.py collect``) and the inner
predictions of the runs it lists, and writes results/dev_lk_push/selection/:

  scores_unit.csv       per config, arm, reps and fold unit (s, f): the unit score
  scores_config.csv     per config, arm and reps: the across-fold score
  gate.csv              the S2 gate, pooled and per fold unit (amendment 4)
  shortlist.csv         S4: the top 3 configs of each passing GNN family and of the MLP
  winners.csv           the per-fold winners of the nested test (GNN, MLP, matched ElasticNet)
  blend_w.csv           w per (s, f) for H* and H_MLP, on the 3-rep ensembles
  frozen_rstar.json     the push decision, the frozen R* and its w, the C10b pick, provenance
  graph_effect_sec.csv  C10b: the inner graph effect of the sec_ configs

Scale. Every score is an inner cohort-mean MAE in years: the mean over cohorts of each cohort's
mean absolute error, on inner validation (va) rows. The pooled MAE (the mean over va rows) is kept
for ties and for the record. "Cohort" is the merged cohort label (``data.study_groups``). Every CSV
names the scale (``mae_scale``) and the ElasticNet version of its comparison (``enet_version``),
F1a's wording rule.

Terms.
- A config is a (family, config_id) pair. push_io's config_id leaves out the graph kind, so a
  sec_ config has the config_id of the G1 row it copies (interface point 2). Every table here
  keys on the family as well, and a sec_ config is never merged with its G1 row.
- An arm is the graph kind: "comethyl" (the real P1 graph) and its controls "rewired", "er" and
  "empty"; "signed", "signed_rewired", ... for sec_ configs; "none" without a graph.
- A fit is one config, arm and rep at fold seed s, outer fold f and inner rotation r.
- A fold unit (s, f) is the 3 rotations of one outer fold together. Each cohort of inner groups
  0-2 is in exactly one rotation, so the unit score is the cohort-mean MAE over all of them.
- The across-fold score of a config is the mean of its 10 unit scores (lso_s0 and lso_s1, outer
  folds 0-4). It is used for the pooled gate, the shortlist and the frozen R* only.
- Complete (amendment 8): a config is complete at (s, f) when all 3 rotations have an ok fit,
  and complete when all 30 fits are ok. Only complete configs enter the pooled gate and the
  shortlist; only configs complete at (s, f) are candidates there. The same rule holds for
  every clock type.

Steps (spec section 5 with amendments 4, 8, 11, 15 and 16):
1. Scores of rep 0 of every config, of reps 1 and 2 where S4 ran them, and of the 3-rep ensemble
   (the mean of the predictions in years, Q5; ``push_io.ensemble``). The matched ElasticNet is
   deterministic: its ensemble is its rep 0 (Q6), so it has no ensemble rows of its own.
2. Gate (F1a, amendment 4). Pooled: a family passes if the best across-fold score of its
   complete configs is at most the matched ElasticNet's best + 0.30 years. Per unit: a family
   passes at (s, f) if the best unit score of its configs complete at (s, f) is at most the
   matched ElasticNet's best unit score at (s, f) + 0.30. The pooled gate of the GNN families (G1,
   G3) is the go/no-go of the push (go if one passes) and decides the shortlist. ``NESTED_GATE``
   decides the candidates of the per-fold GNN winner (PENDING, recommended "per_unit": then a
   fold's candidates use only that fold's own inner scores). Where the push goes but no GNN family
   passes at (s, f), ``NESTED_GATE_EMPTY`` decides. It is not one of the written rules, so the
   default follows amendment 4 as written ("no_winner": no family is a candidate there, the fold
   unit has no GNN winner, and F2 cannot be frozen until Leonardo decides). "all_families" (every
   GNN family is a candidate there, ungated, flagged ``gate_fallback`` in gate.csv, winners.csv and
   frozen_rstar.json) is one constant away and needs a section-8 entry first. gate.csv holds both
   gates. MLP and LightGBM gate rows are reported only: the MLP is the comparator clock and always
   goes on, so it needs no fallback; LightGBM is not a clock of the nested test.
3. Shortlist (S4): the top 3 complete configs by across-fold score of each GNN family that
   passes the pooled gate, and of the MLP. S4 runs their reps 1-2 on all 30 fits.
4. Per-fold winners (the nested test): for each (s, f) and clock, the argmin of the rep-0 unit
   score among the configs complete at (s, f), on the real arm. GNN: the gcn, gin and sage
   configs of G1 and G3 whose family passes ``NESTED_GATE`` there (or of both, with the fallback
   option above), and only if the push goes; MLP: the mlp family; matched ElasticNet: the enet
   family (arch menet). Ties: the lower pooled MAE, then the config_id. A fold with no candidate
   gets status no_candidate. S4 runs reps 1-2 of each winner on its own (s, f).
5. w per (s, f) for H* (GNN winner) and H_MLP (MLP winner): H(w) = w x clock + (1 - w) x the
   matched ElasticNet winner of (s, f), in years, on identical va rows (checked); the clock is
   its 3-rep ensemble. w is the argmin over {0, 0.05, ..., 1} of the unit score; ties go to the w
   closer to 0.5, then to the smaller w. Without reps 1-2 the row has status needs_reps.
6. Frozen R*: the best across-fold score of the 3-rep ensemble among the shortlisted GNN
   configs (ties as above). It waits (status needs_reps) while a shortlisted GNN config has
   neither a complete 3-rep ensemble nor a failed rep 1-2 fit; a config with a failed fit is
   left out (amendment 8). Frozen w: one w for all 30 fits, the argmin of the across-fold score
   of R* blended with the frozen matched ElasticNet (the complete enet config with the best
   across-fold score). Both are descriptive (they run on lso_s0-s9 in S5).
7. C10b, the secondary family (F1a: "chosen on inner graph effect"; this rule is fixed before
   S3). The real arm of a sec_ config is its family's graph (signed or ageadj) and its controls
   are the other arms of that graph in ``push_grid.ARMS``, the same for every config of the
   family; other arms are not used. Per control: d(s, f) = unit score of the control minus unit
   score of the real arm, rep 0, so d > 0 means the real graph has the lower inner MAE (the sign
   of section 4). The config's graph effect is the smallest mean d over its controls (the real
   graph must beat every control). It is defined only when the real arm and every control are
   complete on all 30 fits, so a variant cannot gain by skipping a control. The reported variant
   is the config with the largest graph effect; ties: the lower real-arm across-fold score, then
   the family, then the config_id. Only configs on their family's graph (``push_grid.SEC_GRAPHS``:
   |r| >= 0.45, 10 partners) can be picked: degree cap 30 is never selectable (F1a), so a labeled
   secondary run with another graph is reported (``selectable`` False), never ranked.

Budget (amendment 2, F1a's matched budget). Every clock type of the nested test has the same number
of planned configs (``push_grid.CONFIGS_PER_CLOCK``, 24): the distinct (family, config_id) of its
real arm in the registry, whatever their outcome. Another count stops the selection, so a stray
config (a rerun with another run-level flag gets a new config_id) cannot enlarge one clock's
candidates. Failed fits stay allowed through the completeness rule (amendment 8).

The standard score decides every choice (amendment 11, PENDING). ``val_mae_cohort_xsel`` (the
epoch or alpha chosen on half the va cohorts and scored on the other half) is reported only. With
``SELECTION_SCORE = "xsel"`` the rep-0 choices (gate, shortlist, winners, C10b) use it instead;
ensembles and blends always use the standard score, since xsel needs per-epoch predictions.

Never selected for a primary clock: a sec_ config, a graph kind other than comethyl, rewired, er
and empty, an arch outside gcn, gin, sage, mlp, enet, menet and lgbm (amendment 15: the parsed
model name, not only the family label), a max_degree other than 10 or a threshold other than
0.45. A primary-family row that breaks these rules stops the script (a guard failed upstream).

Guards. It reads only registry.csv and, of each run that the registry lists, the header line of
each CSV and, through ``push_io.load_inner``, config.json, configs.csv, inner_fits.csv and the
inner/ and rows/ files. It refuses any run folder outside results/dev_lk_push/runs/, any file
named predictions*.csv.gz or outer_* in a run folder, any file that is not in the sealed format,
and any column that could hold an outer-test metric (``push_io.check_columns``). The registry's
ok fits must be exactly the fits with predictions, with the same scores, and reps 1-2 of a
config must be under the family of its rep 0.
Nothing here computes, prints or writes a metric on outer-test rows. Once
results/dev_lk_push/freeze_F2.json exists it writes nothing, and it does not change gate.csv,
shortlist.csv or winners.csv without ``--replace``.

The --fold-models files of S4 and S5 (``--write-fold-models s4`` or ``s5``): train_gnn's
--fold-models tables (fold_seed, fold, model and the config_id the run must give it), one CSV per
family in the selection folder, named fold_models_<stage>_<family>.csv. They hold the real arm
only in S4 and every graph arm in S5. Both read only this script's own outputs (winners.csv,
shortlist.csv, frozen_rstar.json), and only while they are the ones it wrote from the current
registry.csv. The writes are atomic; a file with other content, or an earlier file of the stage
that would not be written again, stops them unless ``--replace``.
- s4 (after S1-S3): reps 1-2 of the real arm of each GNN and MLP per-fold winner on its own fold
  unit, and of each shortlisted config on all 10 fold units (one row where both apply: one fit
  has one source). The matched ElasticNet is deterministic and has no reps 1-2 (Q6).
- s5 (after S4 and the selection again; only for a selection that --freeze accepts): every GNN
  per-fold winner with a row per arm (real, rewired, er, empty; ``push_grid.arm_models``), every
  MLP per-fold winner, and the frozen R* with its four arms on lso_s0-s9 (descriptive), a file of
  its own (fold_models_s5_rstar.csv). The matched ElasticNet winners refit from winners.csv. It
  prints the paths to pass to ``--freeze --fold-models``: S5 runs only files frozen at F2.

F2 (once, after the selection, the registry and the code are committed): ``--freeze`` writes
results/dev_lk_push/freeze_F2.json in push_io's format (``push_io.write_freeze``): the commit,
the sha256 of registry.csv, winners.csv, blend_w.csv, frozen_rstar.json and the S5 --fold-models
files (``--fold-models``, besides winners.csv), the frozen R* and w. It refuses a selection that
push_score could not score (``freeze_problems``): R* and w must be frozen (status ok), and every
fold unit needs an ok winner of each clock and an ok w of each blend. The --fold-models files must
be exactly the ones ``--write-fold-models s5`` writes for this selection, unchanged
(``check_s5_fold_models``): none missing, none stale, no other file.

Run from the repo root (after ``python src/push_registry.py collect``)::

    python src/push_select.py
    python src/push_select.py --write-fold-models s4      # after S1-S3: the S4 runs
    python src/push_select.py --write-fold-models s5      # after S4 and the selection again
    python src/push_select.py --freeze --fold-models <the paths that --write-fold-models s5 printed>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

import push_grid
import push_io
from push_rotations import ROTATIONS

# PENDING decisions (Leonardo); each other option is one constant away (s0_amendments.md).
NESTED_GATE = "per_unit"        # amendment 4: "per_unit" (recommended) or "pooled"
SELECTION_SCORE = "standard"    # amendment 11: "standard" (recommended) or "xsel"
# No GNN family passes the per-unit gate at (s, f) while the push goes. Not a written rule (it needs
# Leonardo's decision in a section-8 entry): "no_winner" follows amendment 4 as written (no GNN
# winner there, so F2 waits); "all_families" makes every GNN family a candidate there, flagged
# gate_fallback.
NESTED_GATE_EMPTY = "no_winner"
NESTED_GATES = ("per_unit", "pooled")
NESTED_GATE_EMPTIES = ("all_families", "no_winner")
SELECTION_SCORES = {"standard": "val_mae_cohort", "xsel": "val_mae_cohort_xsel"}

GATE_MARGIN = 0.30              # F1a: within 0.3 years of the matched ElasticNet
GATE_TOL = 1e-9                 # float slack of the gate comparison, in years
W_TIE_TOL = 1e-9                # blend scores this close are a tie, in years
FOLD_SEEDS = (0, 1)             # lso_s0 and lso_s1 (08:02 entry)
FOLDS = (0, 1, 2, 3, 4)
FOLD_UNITS = tuple((s, f) for s in FOLD_SEEDS for f in FOLDS)
REPS = (0, 1, 2)                # every clock is a 3-model-seed ensemble (F1a)
ENSEMBLE = "0+1+2"              # the ``reps`` label of the 3-rep ensemble rows
SHORTLIST_SIZE = 3
W_GRID = tuple(round(0.05 * i, 2) for i in range(21))

GATED_FAMILIES = ("G1", "G3")   # the GNN families
# Planned configs per clock type of the nested test (amendment 2). None: push_grid.CONFIGS_PER_CLOCK
# (read at call time) for each of NESTED_CLOCKS.
BUDGET: dict | None = None
# The wording of every output (F1a): the MAE scale and the ElasticNet version of each comparison.
MAE_SCALE = "inner cohort-mean MAE, years, on inner validation rows (val_mae_pooled: pooled MAE, years)"
ENET_VERSION = "matched ElasticNet (src/matched_enet.py, family enet, arch menet)"
NO_ENET = "none (no ElasticNet in this comparison)"
CLOCK_ARCHS = {"gnn": push_grid.GNN_ARCHS, "mlp": ("mlp",), "enet": ("menet",), "lgbm": ("lgbm",),
               "secondary": push_grid.GNN_ARCHS}
REAL_ARM = {"gnn": "comethyl", "mlp": "none", "enet": "none", "lgbm": "none"}
NESTED_CLOCKS = push_grid.NESTED_CLOCKS         # ("gnn", "mlp", "enet")
BLENDS = {"H_star": "gnn", "H_MLP": "mlp"}
NO_GRAPH_ARCHS = ("enet", "menet", "mlp", "lgbm")
P1_GRAPH = (push_grid.THRESHOLD, push_grid.MAX_DEGREE)    # |r| >= 0.45, at most 10 partners

# A run folder may hold none of these (they would be outer-test predictions).
FORBIDDEN_FILE = re.compile(r"^(predictions.*\.csv\.gz|outer_.*)$")
OUTPUTS = ("scores_unit.csv", "scores_config.csv", "gate.csv", "shortlist.csv", "winners.csv",
           "blend_w.csv", "graph_effect_sec.csv", "frozen_rstar.json")
GUARDED = ("gate.csv", "shortlist.csv", "winners.csv")    # changed only with --replace
# The --fold-models files of the S4 and S5 runs (``write_fold_models``).
FOLD_MODEL_STAGES = ("s4", "s5")
FOLD_MODEL_COLUMNS = ["fold_seed", "fold", "clock", "family", "config_id", "arm", "model", "role"]
REP_CLOCKS = ("gnn", "mlp")             # clocks with model-seed reps (the matched ElasticNet: one fit)
FROZEN_FOLD_SEEDS = tuple(range(10))    # S5 refits the frozen R* on lso_s0-s9 (descriptive, F1a)

CONFIG = ["family", "config_id"]
FIT = CONFIG + ["arm", "rep", "fold_seed", "fold", "rotation"]
UNIT = CONFIG + ["arm", "rep", "fold_seed", "fold"]
INFO = ["clock", "model", "arch", "residual", "k"]
GATE_COLUMNS = ["gate", "decides", "family", "clock", "fold_seed", "fold", "score", "n_configs", "best_config_id",
                "best_model", "best_score", "best_pooled", "enet_config_id", "enet_model", "enet_score", "gap",
                "margin", "passes", "gate_fallback"]
BLEND_COLUMNS = ["fold_seed", "fold", "blend", "clock", "clock_family", "clock_config_id", "clock_model",
                 "enet_config_id", "enet_model", "n_reps", "n_val", "w", "val_mae_cohort", "val_mae_pooled",
                 "val_mae_cohort_w0", "val_mae_cohort_w1", "status"]


# ---------------------------------------------------------------------------------------------
# Paths and input guards


def selection_dir() -> Path:
    """results/dev_lk_push/selection/ (read at call time, so tests can move ``RESULTS_DIR``)."""
    return push_io.push_root() / "selection"


def check_run_folder(path) -> Path:
    """Return ``path`` if C10 may read it: a run folder under results/dev_lk_push/runs/ that holds
    only the sealed files of kind runs, with no test-like column. Stop otherwise."""
    path = Path(path)
    kind, _ = push_io.locate(path)
    if kind != "runs":
        raise SystemExit(f"{path}: the inner selection reads only results/dev_lk_push/runs/<tag>/, not "
                         f"kind {kind}")
    if not (path / "config.json").exists():
        raise SystemExit(f"{path}: no config.json (not a push run folder, or it is missing)")
    files = [p for p in sorted(path.rglob("*")) if p.is_file() and not push_io.TMP_RE.match(p.name)]
    bad = [p.relative_to(path).as_posix() for p in files if FORBIDDEN_FILE.match(p.name)]
    if bad:
        raise push_io.SealedError(f"{path} holds files that would be outer-test predictions: {bad[:3]}")
    other = [n for n in push_io.unexpected_files(path) if not push_io.TMP_RE.match(Path(n).name)]
    if other:
        raise push_io.SealedError(f"{path} holds files outside the sealed format: {other[:3]}")
    for p in files:
        if p.name.endswith((".csv", ".csv.gz")):
            push_io.check_columns(pd.read_csv(p, nrows=0).columns)
    return path


def read_registry(path=None) -> pd.DataFrame:
    """The fits of kind runs in registry.csv, with typed unit columns.

    Stops on a test-like column, an unknown kind, or no fit. Queue jobs that stopped before
    writing a plan have no config_id; they are left out here (the registry keeps them).
    """
    path = Path(path or push_io.registry_path())
    if not path.exists():
        raise SystemExit(f"{path} does not exist: run python src/push_registry.py collect first")
    push_io.check_columns(pd.read_csv(path, nrows=0).columns)
    reg = push_io.read_fits(path)
    if "kind" not in reg.columns:
        raise SystemExit(f"{path} is not a registry (no kind column)")
    kinds = set(reg["kind"].dropna()) - {"runs", "smoke"}
    if kinds or reg["kind"].isna().any():
        raise SystemExit(f"{path}: rows of unknown kind {sorted(map(str, kinds))}; the registry holds runs and smoke "
                         "rows only")
    reg = reg[(reg["kind"] == "runs") & reg["config_id"].notna()].copy()
    if reg.empty:
        raise SystemExit(f"{path} lists no inner fit")
    for c in ("fold_seed", "fold", "rotation", "rep", "k"):
        reg[c] = pd.to_numeric(reg[c]).astype(int)
    reg["residual"] = reg["residual"].map(lambda v: str(v).strip().lower() == "true")
    for c in ("threshold", "max_degree", "val_mae_cohort", "val_mae_pooled", "val_mae_cohort_xsel"):
        reg[c] = pd.to_numeric(reg[c], errors="coerce") if c in reg.columns else np.nan
    return reg.reset_index(drop=True)


def parse_model_name(name: str) -> tuple[bool, str, str]:
    """(residual, arch, graph kind) of a model name; graph "none" for a model without a graph.

    'enet+gin_rewired@k=5000' -> (True, 'gin', 'rewired'); 'gcn_signed_er@...' -> (False, 'gcn',
    'signed_er'); 'menet@k=1000,...' -> (False, 'menet', 'none'). A suffix on a model without a
    graph is returned as its graph, so the check against the arm column fails.
    """
    base = str(name).partition("@")[0]
    residual = base.startswith("enet+")
    arch, _, graph = base.removeprefix("enet+").partition("_")
    if arch in NO_GRAPH_ARCHS:
        return residual, arch, graph or "none"
    return residual, arch, graph or ("typed" if arch == "rgcn" else "comethyl")


def clock_of(family: str, arch: str) -> str:
    """The clock type of a config: gnn, mlp, enet, lgbm or secondary by its family, or "other"
    when its arch is not one of that clock's (an in-run reference model in a run of the family)."""
    clock = push_grid.CLOCK_OF[family]
    return clock if arch in CLOCK_ARCHS[clock] else "other"


def _close(a, b) -> bool:
    """True if two graph values are equal (floats from CSV text)."""
    return a is not None and not (isinstance(a, float) and math.isnan(a)) and math.isclose(float(a), float(b))


def config_table(fits: pd.DataFrame) -> pd.DataFrame:
    """One row per (family, config_id, arm) with its clock, checked (amendment 15).

    Stops on an unknown family, a model name that disagrees with its arch, residual flag or arm,
    and on a primary-family row with a graph kind, arch, threshold or max_degree outside the
    P1 rules. sec_ rows get the clock "secondary" and are never candidates of a primary clock.
    """
    cols = CONFIG + ["arm", "model", "arch", "residual", "k", "threshold", "max_degree"]
    C = fits.sort_values(["run_tag", "fold_seed", "fold", "rotation", "rep"], kind="mergesort")
    C = C[cols].drop_duplicates(CONFIG + ["arm"]).reset_index(drop=True)
    again = fits[CONFIG + ["arm", "arch", "residual", "k"]].drop_duplicates()
    if len(again) != len(C):
        raise push_io.SealedError("one (family, config_id, arm) has two archs, residual flags or k values")
    unknown = sorted(set(map(str, C.family)) - set(push_grid.FAMILIES))
    if unknown or C.family.isna().any():
        raise SystemExit(f"registry rows with unknown families {unknown}: every push run needs --family, one of "
                         f"{push_grid.FAMILIES}")
    clocks = []
    for c in C.itertuples(index=False):
        residual, arch, graph = parse_model_name(c.model)
        if (residual, arch, graph) != (bool(c.residual), str(c.arch), str(c.arm)):
            raise push_io.SealedError(f"{c.family} {c.config_id}: model {c.model} parses as ({residual}, {arch}, "
                                      f"{graph}), but the run stored ({c.residual}, {c.arch}, {c.arm})")
        if c.family in push_grid.PRIMARY_FAMILIES:
            if arch not in push_grid.PRIMARY_ARCHS or graph not in push_grid.PRIMARY_GRAPHS + ("none",):
                raise SystemExit(f"{c.family} {c.config_id} ({c.model}): a primary family takes only the archs "
                                 f"{push_grid.PRIMARY_ARCHS} and the graphs {push_grid.PRIMARY_GRAPHS} "
                                 "(amendment 15)")
            for key, want in zip(("threshold", "max_degree"), P1_GRAPH):
                value = getattr(c, key)
                given = not (value is None or (isinstance(value, float) and math.isnan(value)))
                if (given or arch not in NO_GRAPH_ARCHS) and not _close(value, want):
                    raise SystemExit(f"{c.family} {c.config_id} ({c.model}): {key} {value}; a primary family uses "
                                     f"the P1 graph only (|r| >= {P1_GRAPH[0]}, at most {P1_GRAPH[1]} partners)")
        clocks.append(clock_of(c.family, arch))
    return C.assign(clock=clocks)


def fit_status(fits: pd.DataFrame) -> pd.DataFrame:
    """One row per planned fit: ok if a run has it ok, failed if a run recorded an exit code,
    else not_run. A fit that failed in one run and was refit in a later one (a retry with a
    smaller eval batch has the same config_id) is ok, with the scores of its ok fit. Stops if two
    runs both hold the same fit ok (C3's rule)."""
    ok = fits[fits.status == "ok"]
    dup = ok.duplicated(FIT, keep=False)
    if dup.any():
        d = ok[dup].iloc[0]
        tags = sorted(ok[dup & (ok.config_id == d.config_id) & (ok.arm == d.arm)].run_tag.unique())
        raise push_io.SealedError(f"runs {tags} both hold the fit {d.family} {d.config_id} {d.arm} rep {d.rep} at "
                                  f"{push_io.unit_name(d.fold_seed, d.fold, d.rotation)}")
    rank = fits.status.map(lambda s: 0 if s == "ok" else 1 if str(s).startswith("exit_") else 2)
    first = fits.assign(_rank=rank).sort_values("_rank", kind="mergesort").drop_duplicates(FIT)
    first = first.assign(outcome=first._rank.map({0: "ok", 1: "failed", 2: "not_run"}))
    keep = FIT + ["outcome", "val_mae_cohort", "val_mae_pooled", "val_mae_cohort_xsel"]
    return first[keep].reset_index(drop=True)


def check_rep_labels(fits: pd.DataFrame) -> None:
    """Stop if a config arm has fits of reps 1-2 but no rep-0 fit under the same family.

    S4 adds reps 1-2 to configs whose rep 0 ran in S1-S3. Everything here keys on (family,
    config_id), so reps written under another --family would never join their rep 0, and the
    3-rep ensemble of that config would be missing without a word.
    """
    orphans = sorted(_keys(fits[fits.rep != 0], CONFIG + ["arm"]) - _keys(fits[fits.rep == 0], CONFIG + ["arm"]))
    if orphans:
        raise SystemExit(f"{len(orphans)} config arm(s) have reps 1-2 but no rep 0 under the same family, e.g. "
                         f"{orphans[0]}: an S4 run must give each config its own family (one job per family)")


# ---------------------------------------------------------------------------------------------
# Scores


def cohort_errors(pred: pd.DataFrame) -> pd.DataFrame:
    """Per fit and cohort: the sum of absolute errors in years (err_sum) and the row count (n).

    ``pred`` is a ``push_io.load_inner`` table (any number of fits). Everything else is computed
    from this table, so fits of one fold unit may come from different runs.
    """
    p = pred.assign(err=(pred.pred.astype(np.float64) - pred.age.astype(np.float64)).abs())
    if not np.isfinite(p.err).all():
        raise ValueError("non-finite predictions or ages")
    g = p.groupby(FIT + ["cohort"], sort=True).err
    return pd.DataFrame({"err_sum": g.sum(), "n": g.size()}).reset_index()


def fit_scores(E: pd.DataFrame) -> pd.DataFrame:
    """Per fit: cohort-mean and pooled MAE in years over its va rows, n_cohorts and n_val."""
    e = E.assign(mae=E.err_sum / E.n)
    g = e.groupby(FIT, sort=True)
    return pd.DataFrame({"val_mae_cohort": g.mae.mean(), "val_mae_pooled": g.err_sum.sum() / g.n.sum(),
                         "n_cohorts": g.size(), "n_val": g.n.sum()}).reset_index()


def unit_scores(E: pd.DataFrame, xsel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per (family, config_id, arm, rep, fold unit): the unit score over its rotations.

    val_mae_cohort is the mean over all cohorts of the unit's rotations of their MAE (each cohort
    is in one rotation; this stops otherwise), val_mae_pooled the MAE over all its va rows.
    ``complete`` is True when every rotation of ``ROTATIONS`` is there. ``xsel`` (FIT columns and
    val_mae_cohort_xsel per rotation) gives val_mae_cohort_xsel: the per-rotation values
    weighted by their cohort counts (NaN if a rotation has none). ``reps`` is the rep as text.
    """
    if E.groupby(UNIT + ["cohort"]).rotation.nunique().gt(1).any():
        raise ValueError("a cohort is in more than one rotation of a fold unit")
    e = E.assign(mae=E.err_sum / E.n)
    g = e.groupby(UNIT, sort=True)
    out = pd.DataFrame({"n_rotations": g.rotation.nunique(), "n_val": g.n.sum(), "n_cohorts": g.size(),
                        "val_mae_cohort": g.mae.mean(), "val_mae_pooled": g.err_sum.sum() / g.n.sum(),
                        "_rot": g.rotation.agg(lambda r: tuple(sorted(set(r))))}).reset_index()
    out["complete"] = out.pop("_rot") == tuple(sorted(ROTATIONS))
    out["val_mae_cohort_xsel"] = np.nan
    if xsel is not None and len(out):
        f = fit_scores(E)[FIT + ["n_cohorts"]].merge(xsel[FIT + ["val_mae_cohort_xsel"]], on=FIT, how="left")
        f["_w"] = f.n_cohorts * f.val_mae_cohort_xsel
        gx = f.groupby(UNIT, sort=True)
        x = (gx._w.sum(min_count=1) / gx.n_cohorts.sum()).where(gx.val_mae_cohort_xsel.count() == gx.size())
        out = out.drop(columns="val_mae_cohort_xsel").merge(x.rename("val_mae_cohort_xsel").reset_index(),
                                                             on=UNIT, how="left")
    out["reps"] = out.rep.astype(str)
    return out


def config_scores(units: pd.DataFrame, fold_units=FOLD_UNITS) -> pd.DataFrame:
    """Per (family, config_id, arm, reps): the across-fold score over ``fold_units``.

    val_mae_cohort (and val_mae_pooled, val_mae_cohort_xsel) is the mean of the unit scores when
    the config is complete on every fold unit (all rotations), else NaN. n_units_complete
    counts its complete fold units.
    """
    want = pd.MultiIndex.from_tuples(list(fold_units), names=["fold_seed", "fold"])
    rows = []
    for key, g in units.groupby(CONFIG + ["arm", "reps"], sort=True):
        g = g.set_index(["fold_seed", "fold"])
        g = g[g.index.isin(want)]
        done = g[g.complete]
        complete = len(done) == len(want)
        row = dict(zip(CONFIG + ["arm", "reps"], key), n_units=len(g), n_units_complete=len(done),
                   complete=complete)
        for c in ("val_mae_cohort", "val_mae_pooled", "val_mae_cohort_xsel"):
            row[c] = float(done[c].mean()) if complete else np.nan
        rows.append(row)
    cols = CONFIG + ["arm", "reps", "n_units", "n_units_complete", "complete", "val_mae_cohort", "val_mae_pooled",
                     "val_mae_cohort_xsel"]
    return pd.DataFrame(rows, columns=cols)


def score_column(score: str | None = None) -> str:
    """The column that decides the rep-0 choices (``SELECTION_SCORE``)."""
    score = score or SELECTION_SCORE
    if score not in SELECTION_SCORES:
        raise ValueError(f"SELECTION_SCORE {score!r}: choose from {tuple(SELECTION_SCORES)}")
    return SELECTION_SCORES[score]


def ranked(frame: pd.DataFrame, score: str) -> pd.DataFrame:
    """Rows best first by the tie rule: the lower ``score``, the lower pooled MAE, the config_id
    (then the family, so the order never depends on the input order). NaN scores are dropped."""
    f = frame[frame[score].notna()]
    return f.sort_values([score, "val_mae_pooled", "config_id", "family"], kind="mergesort").reset_index(drop=True)


def real_rows(frame: pd.DataFrame, configs: pd.DataFrame, clock: str, reps: str = "0") -> pd.DataFrame:
    """The real-arm rows of one clock type with the given ``reps`` label, with the config info."""
    info = configs[CONFIG + ["arm"] + INFO]
    f = frame.merge(info, on=CONFIG + ["arm"], how="inner", validate="many_to_one")
    return f[(f.clock == clock) & (f.arm == REAL_ARM[clock]) & (f.reps == reps)]


# ---------------------------------------------------------------------------------------------
# Gate, shortlist and winners


def _gate_row(gate: str, family: str, clock: str, cand: pd.DataFrame, enet: pd.DataFrame, score: str,
              decides: str, unit=(None, None)) -> dict:
    """One gate.csv row: the best candidate of a family against the best matched ElasticNet."""
    best, ebest = ranked(cand, score), ranked(enet, score)
    row = {"gate": gate, "decides": decides, "family": family, "clock": clock, "fold_seed": unit[0], "fold": unit[1],
           "score": score, "n_configs": len(best), "best_config_id": None, "best_model": None, "best_score": np.nan,
           "best_pooled": np.nan, "enet_config_id": None, "enet_model": None, "enet_score": np.nan,
           "gap": np.nan, "margin": GATE_MARGIN, "passes": False, "gate_fallback": False}
    if len(ebest):
        row.update(enet_config_id=ebest.config_id[0], enet_model=ebest.model[0], enet_score=ebest[score][0])
    if len(best):
        row.update(best_config_id=best.config_id[0], best_model=best.model[0], best_score=best[score][0],
                   best_pooled=best.val_mae_pooled[0])
    if len(best) and len(ebest):
        row["gap"] = row["best_score"] - row["enet_score"]
        row["passes"] = bool(row["gap"] <= GATE_MARGIN + GATE_TOL)
    return row


def gate_table(units: pd.DataFrame, cfg: pd.DataFrame, configs: pd.DataFrame, nested_gate: str | None = None,
               score: str | None = None, fold_units=FOLD_UNITS, nested_gate_empty: str | None = None) -> pd.DataFrame:
    """gate.csv: the pooled gate per family and the per-unit gate per family and fold unit.

    Families: every primary family with a clock of its own except the matched ElasticNet (G1,
    G3, mlp, lgbm), rep 0, real arm. ``decides`` says what a row decides: the pooled rows of G1
    and G3 decide the go/no-go of the push and the shortlist; the rows of ``nested_gate``
    decide the per-fold GNN candidates; the others are reported only. ``gate_fallback`` marks
    the per-unit rows of G1 and G3 at a fold unit where the push goes but neither passes, when
    ``nested_gate_empty`` is "all_families": every GNN family is a candidate there. Stops if the
    matched ElasticNet has no complete config.
    """
    nested_gate, col = nested_gate or NESTED_GATE, score_column(score)
    empty = nested_gate_empty or NESTED_GATE_EMPTY
    if nested_gate not in NESTED_GATES:
        raise ValueError(f"NESTED_GATE {nested_gate!r}: choose from {NESTED_GATES}")
    if empty not in NESTED_GATE_EMPTIES:
        raise ValueError(f"NESTED_GATE_EMPTY {empty!r}: choose from {NESTED_GATE_EMPTIES}")
    enet_cfg = real_rows(cfg, configs, "enet")
    enet_cfg = enet_cfg[enet_cfg.complete]
    if ranked(enet_cfg, col).empty:
        raise SystemExit("the matched ElasticNet (family enet) has no config with all 30 inner fits ok: the gate "
                         "cannot be evaluated")
    enet_unit = real_rows(units, configs, "enet")
    rows = []
    families = [f for f in push_grid.PRIMARY_FAMILIES if f != "enet" and f in set(configs.family)]
    for family in families:
        clock = push_grid.CLOCK_OF[family]
        gated = family in GATED_FAMILIES
        c = real_rows(cfg, configs, clock)
        c = c[(c.family == family) & c.complete]
        pooled_role = ("go_no_go+shortlist" + ("+nested_candidates" if nested_gate == "pooled" else "")) if gated \
            else "reported"
        rows.append(_gate_row("pooled", family, clock, c, enet_cfg, col, pooled_role))
        u = real_rows(units, configs, clock)
        u = u[(u.family == family) & u.complete]
        unit_role = "nested_candidates" if gated and nested_gate == "per_unit" else "reported"
        for s, f in fold_units:
            here = (u.fold_seed == s) & (u.fold == f)
            e = enet_unit[(enet_unit.fold_seed == s) & (enet_unit.fold == f) & enet_unit.complete]
            rows.append(_gate_row("per_unit", family, clock, u[here], e, col, unit_role, (s, f)))
    G = pd.DataFrame(rows, columns=GATE_COLUMNS)
    for c in ("fold_seed", "fold", "n_configs"):
        G[c] = G[c].astype("Int64")
    if nested_gate == "per_unit" and empty == "all_families" and push_go(G):
        per = G[(G.gate == "per_unit") & G.family.isin(GATED_FAMILIES)]
        none_pass = ~per.groupby(["fold_seed", "fold"]).passes.transform("any").astype(bool)
        G.loc[per.index[none_pass.to_numpy()], "gate_fallback"] = True
    return G


def push_go(gate: pd.DataFrame) -> bool:
    """The go/no-go of the push: True if a GNN family passes the pooled gate (F1a)."""
    g = gate[(gate.gate == "pooled") & gate.family.isin(GATED_FAMILIES)]
    return bool(g.passes.any())


def gnn_families(gate: pd.DataFrame, unit: tuple, nested_gate: str | None = None) -> tuple[set, bool]:
    """(the GNN families whose configs are candidates at fold unit ``unit``, whether the gate
    fallback gave them). No family while the push stops; else the families that pass
    ``nested_gate`` there, or every GNN family where gate.csv flags the fold unit
    ``gate_fallback``."""
    nested_gate = nested_gate or NESTED_GATE
    if not push_go(gate):
        return set(), False
    g = gate[(gate.gate == nested_gate) & gate.family.isin(GATED_FAMILIES)]
    if nested_gate == "per_unit":
        g = g[(g.fold_seed == unit[0]) & (g.fold == unit[1])]
    if g.gate_fallback.astype(bool).any():
        return set(GATED_FAMILIES), True
    return set(g[g.passes.astype(bool)].family), False


def shortlist_table(cfg: pd.DataFrame, configs: pd.DataFrame, gate: pd.DataFrame, score: str | None = None,
                    size: int = SHORTLIST_SIZE) -> pd.DataFrame:
    """shortlist.csv: the top ``size`` complete configs (rep 0, real arm, across-fold score) of
    each GNN family that passes the pooled gate, and of the MLP (always). LightGBM is not a clock
    of the nested test and is not shortlisted."""
    col = score_column(score)
    passing = set(gate[(gate.gate == "pooled") & gate.passes].family)
    parts = []
    for family in [f for f in GATED_FAMILIES if f in passing] + ["mlp"]:
        clock = push_grid.CLOCK_OF[family]
        c = real_rows(cfg, configs, clock)
        top = ranked(c[(c.family == family) & c.complete], col).head(size)
        parts.append(top.assign(rank=np.arange(1, len(top) + 1)))
    cols = ["family", "clock", "rank", "config_id", "arm", "model", "arch", "residual", "k", "val_mae_cohort",
            "val_mae_pooled", "val_mae_cohort_xsel"]
    S = pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)
    return S.assign(reps_needed="1 2", fits="all 30")


def candidates(units: pd.DataFrame, configs: pd.DataFrame, gate: pd.DataFrame, clock: str, unit: tuple,
               nested_gate: str | None = None, score: str | None = None) -> pd.DataFrame:
    """The candidates of one clock at fold unit ``unit``: rep 0, real arm, complete there, with a
    score; for the GNN, only configs of the families of ``gnn_families`` (those that pass
    ``nested_gate`` there, or all by the gate fallback), and only if the push goes."""
    nested_gate, col = nested_gate or NESTED_GATE, score_column(score)
    s, f = unit
    u = real_rows(units, configs, clock)
    u = u[(u.fold_seed == s) & (u.fold == f) & u.complete & u[col].notna()]
    if clock == "gnn":
        u = u[u.family.isin(gnn_families(gate, unit, nested_gate)[0])]
    return u


def winners_table(units: pd.DataFrame, configs: pd.DataFrame, gate: pd.DataFrame, nested_gate: str | None = None,
                  score: str | None = None, fold_units=FOLD_UNITS) -> pd.DataFrame:
    """winners.csv: per fold unit and clock (gnn, mlp, enet) the argmin of the rep-0 unit score
    among ``candidates`` (ties: the lower pooled MAE, then the config_id). ``gate_fallback``:
    the GNN candidates of the fold unit are every GNN family (no family passed its gate)."""
    nested_gate, col = nested_gate or NESTED_GATE, score_column(score)
    rows = []
    for s, f in fold_units:
        fallback = gnn_families(gate, (s, f), nested_gate)[1]
        for clock in NESTED_CLOCKS:
            c = ranked(candidates(units, configs, gate, clock, (s, f), nested_gate, score), col)
            row = {"fold_seed": s, "fold": f, "clock": clock, "config_id": None, "model": None, "k": None,
                   "family": None, "arm": REAL_ARM[clock], "arch": None, "residual": None,
                   "val_mae_cohort": np.nan, "val_mae_pooled": np.nan, "val_mae_cohort_xsel": np.nan,
                   "n_candidates": len(c), "gate": nested_gate if clock == "gnn" else "none",
                   "gate_fallback": bool(fallback and clock == "gnn"), "status": "no_candidate"}
            if len(c):
                w = c.iloc[0]
                row.update({k: w[k] for k in ("config_id", "model", "k", "family", "arch", "residual",
                                              "val_mae_cohort", "val_mae_pooled", "val_mae_cohort_xsel")},
                           status="ok")
                row["k"], row["residual"] = int(row["k"]), bool(row["residual"])
            rows.append(row)
    W = pd.DataFrame(rows)
    W["k"] = W["k"].astype("Int64")
    return W


# ---------------------------------------------------------------------------------------------
# Ensembles and blends


def in_keys(frame: pd.DataFrame, cols, keys) -> np.ndarray:
    """Boolean mask of the rows of ``frame`` whose values in ``cols`` form a tuple in ``keys``."""
    return np.fromiter((t in keys for t in zip(*(frame[c] for c in cols))), dtype=bool, count=len(frame))


def ensemble_units(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The 3-rep ensembles of ``pred`` (a load_inner table): (predictions, unit scores).

    Per family (so a sec_ config never meets its G1 row), ``push_io.ensemble`` averages the
    predictions of reps 0-2 in years and leaves out the fits without all reps. A deterministic
    fit (the matched ElasticNet) is its rep 0 (Q6) and gets no ensemble rows here. The unit scores
    have rep -1 and ``reps`` = ENSEMBLE.
    """
    preds, scores = [], []
    nondet = pred[~pred.arch.isin(push_io.DETERMINISTIC_ARCHS)]
    for _, p in nondet.groupby("family", sort=True):
        e = push_io.ensemble(p, REPS, drop_incomplete=True)
        if e.empty:
            continue
        preds.append(e)
        scores.append(unit_scores(cohort_errors(e.assign(rep=-1))).assign(reps=ENSEMBLE))
    if not preds:
        return pd.DataFrame(columns=[c for c in pred.columns if c not in ("rep", "run_tag")] + ["n_reps"]), \
            pd.DataFrame(columns=UNIT + ["reps"])
    return pd.concat(preds, ignore_index=True), pd.concat(scores, ignore_index=True)


def blend_curve(clock: pd.DataFrame, enet: pd.DataFrame) -> pd.DataFrame:
    """H(w) = w x clock + (1 - w) x matched ElasticNet, in years, for every w of ``W_GRID``.

    ``clock`` and ``enet`` hold fold_seed, fold, rotation, SampleID, pred, age and cohort. They
    must hold exactly the same va rows (ValueError otherwise). For each w: val_mae_cohort is the
    mean over fold units of the unit cohort-mean MAE (one unit: its unit score), val_mae_pooled
    the mean over fold units of the unit pooled MAE.
    """
    key = ["fold_seed", "fold", "rotation", "SampleID"]
    a = clock.set_index(key).sort_index()
    b = enet.set_index(key).sort_index()
    if a.index.duplicated().any() or b.index.duplicated().any():
        raise ValueError("blend: a va row appears twice")
    if not a.index.equals(b.index):
        n = len(a.index.symmetric_difference(b.index))
        raise ValueError(f"blend: the clock and matched ElasticNet row sets differ ({n} rows in one only)")
    if not (np.array_equal(a.age.to_numpy(np.float64), b.age.to_numpy(np.float64))
            and (a.cohort.astype(str).to_numpy() == b.cohort.astype(str).to_numpy()).all()):
        raise ValueError("blend: the clock and matched ElasticNet rows have different ages or cohorts")
    c, e, age = a.pred.to_numpy(np.float64), b.pred.to_numpy(np.float64), a.age.to_numpy(np.float64)
    w = np.asarray(W_GRID, dtype=np.float64)
    err = pd.DataFrame(np.abs(np.outer(c, w) + np.outer(e, 1.0 - w) - age[:, None]))   # rows x grid
    s, f = a.index.get_level_values("fold_seed").to_numpy(), a.index.get_level_values("fold").to_numpy()
    per_cohort = err.groupby([s, f, a.cohort.astype(str).to_numpy()], sort=True).mean()
    unit_cm = per_cohort.groupby(level=[0, 1], sort=True).mean()
    unit_pooled = err.groupby([s, f], sort=True).mean()
    return pd.DataFrame({"w": list(W_GRID), "val_mae_cohort": unit_cm.mean(axis=0).to_numpy(),
                         "val_mae_pooled": unit_pooled.mean(axis=0).to_numpy()})


def choose_w(curve: pd.DataFrame) -> pd.Series:
    """The row of ``curve`` with the lowest val_mae_cohort; ties (within ``W_TIE_TOL``) go to the
    w closer to 0.5, then to the smaller w."""
    best = curve.val_mae_cohort.min()
    tied = curve[curve.val_mae_cohort <= best + W_TIE_TOL]
    dist = (tied.w - 0.5).abs().round(9)
    return tied.assign(_d=dist).sort_values(["_d", "w"], kind="mergesort").iloc[0].drop("_d")


def _unit_pred(pred: pd.DataFrame, family: str, cid: str, arm: str, unit=None) -> pd.DataFrame:
    """The predictions of one config and arm (all fold units, or one)."""
    m = (pred.family == family) & (pred.config_id == cid) & (pred.arm == arm)
    if unit is not None:
        m &= (pred.fold_seed == unit[0]) & (pred.fold == unit[1])
    return pred[m]


def blend_table(winners: pd.DataFrame, ens_pred: pd.DataFrame, rep0_pred: pd.DataFrame) -> pd.DataFrame:
    """blend_w.csv: per fold unit, w of H* (GNN winner) and H_MLP (MLP winner) against the matched
    ElasticNet winner of that unit. The clock is its 3-rep ensemble (status needs_reps without
    all reps on the 3 rotations); the ElasticNet is its rep 0."""
    rows = []
    for (s, f), w in winners.groupby(["fold_seed", "fold"], sort=True):
        win = w.set_index("clock")
        en = win.loc["enet"]
        for blend, clock in BLENDS.items():
            c = win.loc[clock]
            row = {"fold_seed": s, "fold": f, "blend": blend, "clock": clock, "clock_family": c.family,
                   "clock_config_id": c.config_id, "clock_model": c.model, "enet_config_id": en.config_id,
                   "enet_model": en.model, "n_reps": len(REPS), "n_val": np.nan, "w": np.nan,
                   "val_mae_cohort": np.nan, "val_mae_pooled": np.nan, "val_mae_cohort_w0": np.nan,
                   "val_mae_cohort_w1": np.nan, "status": "no_winner"}
            if c.status == "ok" and en.status == "ok":
                cp = _unit_pred(ens_pred, c.family, c.config_id, c.arm, (s, f))
                ep = _unit_pred(rep0_pred[rep0_pred.rep == 0], en.family, en.config_id, en.arm, (s, f))
                if cp.rotation.nunique() < len(ROTATIONS):
                    row["status"] = "needs_reps"
                else:
                    curve = blend_curve(cp, ep)
                    pick = choose_w(curve)
                    row.update(n_val=len(cp), w=float(pick.w), val_mae_cohort=float(pick.val_mae_cohort),
                               val_mae_pooled=float(pick.val_mae_pooled),
                               val_mae_cohort_w0=float(curve.val_mae_cohort.iloc[0]),
                               val_mae_cohort_w1=float(curve.val_mae_cohort.iloc[-1]), status="ok")
            rows.append(row)
    B = pd.DataFrame(rows, columns=BLEND_COLUMNS)
    B["n_val"] = B["n_val"].astype("Int64")
    return B


# ---------------------------------------------------------------------------------------------
# C10b: the secondary family


def secondary_effects(units: pd.DataFrame, cfg: pd.DataFrame, configs: pd.DataFrame, score: str | None = None,
                      fold_units=FOLD_UNITS) -> pd.DataFrame:
    """graph_effect_sec.csv: the inner graph effect of every sec_ config (C10b, rep 0).

    The real arm of a config is its family's graph (``push_grid.SEC_GRAPHS``) and its controls
    are the other arms of that graph in ``push_grid.ARMS``; there is one row per control, also
    for a control that never ran (n_units 0). Per control: d(s, f) = unit score of the control -
    unit score of the real arm, over the fold units where both are complete; d_mean, d_sd, d_min,
    d_max and n_units. A config's ``effect`` is its smallest d_mean, defined only when the real
    arm and every control are complete on every fold unit. ``threshold`` and ``max_degree`` are
    the real arm's graph; ``selectable`` is True only on the family's graph of
    ``push_grid.SEC_GRAPHS`` (F1a: degree cap 30 is never selectable, only a labeled arm). The
    picked config (``picked``) has the largest effect among the selectable ones; ties: the lower
    real-arm across-fold score, then the family, then the config_id.
    """
    col = score_column(score)
    want = set(fold_units)
    sec = configs[configs.family.isin(push_grid.SECONDARY_FAMILIES)]
    cols = ["family", "config_id", "model", "threshold", "max_degree", "selectable", "real_arm", "control_arm",
            "n_units", "d_mean", "d_sd", "d_min", "d_max", "real_score", "control_score", "effect", "rank", "picked"]
    if sec.empty:
        return pd.DataFrame(columns=cols)
    u = units[(units.reps == "0") & units.family.isin(push_grid.SECONDARY_FAMILIES) & units.complete]
    u = u[in_keys(u, ["fold_seed", "fold"], want)]
    by_arm = {key: g.set_index(["fold_seed", "fold"])[col] for key, g in u.groupby(CONFIG + ["arm"], sort=True)}
    c0 = cfg[cfg.reps == "0"].set_index(CONFIG + ["arm"])[col]
    none = pd.Series(dtype=np.float64, index=pd.MultiIndex.from_tuples([], names=["fold_seed", "fold"]))
    rows = []
    for (family, cid), arms in sec.groupby(CONFIG, sort=True):
        graph, threshold, max_degree = push_grid.SEC_GRAPHS[family]
        real, *controls = push_grid.ARMS[graph]
        ru = by_arm.get((family, cid, real), none)
        a = arms.set_index("arm")
        g = a.loc[real] if real in a.index else a.iloc[0]          # the graph of the run, from any arm
        on_graph = _close(g.threshold, threshold) and _close(g.max_degree, max_degree)
        for arm in controls:
            d = (by_arm.get((family, cid, arm), none) - ru).dropna()
            rows.append({"family": family, "config_id": cid, "model": a.model.get(real), "threshold": g.threshold,
                         "max_degree": g.max_degree, "selectable": bool(on_graph),
                         "real_arm": real, "control_arm": arm, "n_units": len(d),
                         "d_mean": float(d.mean()) if len(d) else np.nan,
                         "d_sd": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
                         "d_min": float(d.min()) if len(d) else np.nan,
                         "d_max": float(d.max()) if len(d) else np.nan,
                         "real_score": c0.get((family, cid, real), np.nan),
                         "control_score": c0.get((family, cid, arm), np.nan)})
    G = pd.DataFrame(rows, columns=cols[:15])
    full = (G.n_units == len(want)) & np.isfinite(G.real_score.astype(float)) & np.isfinite(
        G.control_score.astype(float))
    E = G.assign(_full=full).groupby(CONFIG, sort=True).agg(
        effect=("d_mean", "min"), _full=("_full", "all"), real_score=("real_score", "first"),
        selectable=("selectable", "all")).reset_index()
    E["effect"] = E.effect.where(E._full)
    # assign with a function: a Series assigned to an empty frame would bring its rows along.
    order = E[E.effect.notna() & E.selectable].assign(_neg=lambda f: -f.effect).sort_values(
        ["_neg", "real_score", "family", "config_id"], kind="mergesort")
    E["rank"] = pd.Series(np.arange(1, len(order) + 1), index=order.index).reindex(E.index).astype("Int64")
    E["picked"] = (E["rank"] == 1).fillna(False).astype(bool)
    G = G.merge(E[CONFIG + ["effect", "rank", "picked"]], on=CONFIG, how="left")
    return G[cols]


# ---------------------------------------------------------------------------------------------
# The whole selection


def rstar_candidates(shortlist: pd.DataFrame, cfg: pd.DataFrame, configs: pd.DataFrame, status: pd.DataFrame,
                     fold_units=FOLD_UNITS) -> list[dict]:
    """The shortlisted GNN configs with the state of their 3-rep ensemble on the fold units:
    complete, failed (a rep 1-2 fit failed, so it cannot be complete; amendment 8) or pending
    (reps still to run)."""
    ens = real_rows(cfg, configs, "gnn", ENSEMBLE)
    done = _keys(ens[ens.complete], CONFIG)
    st = status[(status.rep != 0) & (status.arm == REAL_ARM["gnn"]) & (status.outcome == "failed")]
    failed = _keys(st[in_keys(st, ["fold_seed", "fold"], set(fold_units))], CONFIG)
    out = []
    for c in shortlist[shortlist.clock == "gnn"].itertuples(index=False):
        key = (str(c.family), str(c.config_id))
        state = "complete" if key in done else "failed" if key in failed else "pending"
        out.append({"family": c.family, "config_id": c.config_id, "model": c.model, "ensemble": state})
    return out


def frozen_record(shortlist: pd.DataFrame, cfg: pd.DataFrame, configs: pd.DataFrame, status: pd.DataFrame,
                  ens_pred: pd.DataFrame, rep0_pred: pd.DataFrame, go: bool, score: str | None = None,
                  fold_units=FOLD_UNITS) -> dict:
    """The frozen R* (the best 3-rep ensemble across-fold score among the shortlisted GNN
    configs), the frozen matched ElasticNet (the complete enet config with the best across-fold
    score, rep 0) and the frozen w (one w on all 30 fits), with a status: ok, push_stopped,
    no_shortlist, no_enet or needs_reps. R* waits (needs_reps) while a shortlisted GNN config is
    pending (``rstar_candidates``) or none is complete, so it is never the best of a part of the
    shortlist."""
    col = score_column(score)
    out = {"status": None, "rstar": None, "frozen_enet": None, "w": None, "w_val_mae_cohort": None,
           "w_val_mae_pooled": None, "rstar_candidates": []}
    en = real_rows(cfg, configs, "enet")
    ebest = ranked(en[en.complete], col)
    if ebest.empty:
        return {**out, "status": "no_enet"}
    e = ebest.iloc[0]
    out["frozen_enet"] = {"family": e.family, "config_id": e.config_id, "arm": e.arm, "model": e.model,
                          "k": int(e.k), "val_mae_cohort": float(e.val_mae_cohort),
                          "val_mae_pooled": float(e.val_mae_pooled)}
    if not go:
        return {**out, "status": "push_stopped"}
    gnn = shortlist[shortlist.clock == "gnn"]
    if gnn.empty:
        return {**out, "status": "no_shortlist"}
    out["rstar_candidates"] = cands = rstar_candidates(shortlist, cfg, configs, status, fold_units)
    ens = real_rows(cfg, configs, "gnn", ENSEMBLE)
    ens = ens.merge(gnn[["family", "config_id"]], on=CONFIG)
    best = ranked(ens[ens.complete], "val_mae_cohort")
    if best.empty or any(c["ensemble"] == "pending" for c in cands):
        return {**out, "status": "needs_reps"}
    r = best.iloc[0]
    out["rstar"] = {"family": r.family, "config_id": r.config_id, "arm": r.arm, "model": r.model,
                    "arch": r.arch, "residual": bool(r.residual), "k": int(r.k), "n_reps": len(REPS),
                    "val_mae_cohort": float(r.val_mae_cohort), "val_mae_pooled": float(r.val_mae_pooled),
                    "anchored": bool(r.family == "G3" or r.residual or "skip_init=1" in r.model)}
    want = set(fold_units)
    cp = _unit_pred(ens_pred, r.family, r.config_id, r.arm)
    ep = _unit_pred(rep0_pred[rep0_pred.rep == 0], e.family, e.config_id, e.arm)
    cp = cp[in_keys(cp, ["fold_seed", "fold"], want)]
    ep = ep[in_keys(ep, ["fold_seed", "fold"], want)]
    pick = choose_w(blend_curve(cp, ep))
    out.update(status="ok", w=float(pick.w), w_val_mae_cohort=float(pick.val_mae_cohort),
               w_val_mae_pooled=float(pick.val_mae_pooled))
    return out


def selection(fits: pd.DataFrame, E: pd.DataFrame, load: Callable[[set], pd.DataFrame],
              nested_gate: str | None = None, score: str | None = None, fold_units=FOLD_UNITS,
              nested_gate_empty: str | None = None, budget: dict | bool | None = None) -> dict:
    """Every output table from the registry fits, the cohort errors of pass 1 and a loader of
    predictions (pass 2: ``load(keys)`` returns the load_inner rows of the (family, config_id,
    arm) keys). ``budget``: {clock: planned configs} (default ``BUDGET``, see
    :func:`check_budget`); False skips the check (tests of the other rules on small worlds).
    Returns {file name: DataFrame or dict}."""
    nested_gate, col = nested_gate or NESTED_GATE, score_column(score)
    empty = nested_gate_empty or NESTED_GATE_EMPTY
    configs = config_table(fits)
    status = fit_status(fits)
    check_rep_labels(fits)
    if budget is False:
        planned = planned_counts(configs)
    else:
        planned = check_budget(configs, budget if isinstance(budget, dict) else None)
    units = unit_scores(E, status[status.outcome == "ok"])
    cfg = config_scores(units, fold_units)
    gate = gate_table(units, cfg, configs, nested_gate, score, fold_units, empty)
    go = push_go(gate)
    short = shortlist_table(cfg, configs, gate, score)
    win = winners_table(units, configs, gate, nested_gate, score, fold_units)

    # Pass 2: the predictions of every config with reps 1-2, and of the ElasticNet winners and
    # the frozen ElasticNet (rep 0).
    ok = status[status.outcome == "ok"]
    reps_keys = {tuple(map(str, k)) for k in ok[ok.rep != 0][CONFIG + ["arm"]].drop_duplicates()
                 .itertuples(index=False)}
    en = real_rows(cfg, configs, "enet")
    enet_rows = pd.concat([win[(win.clock == "enet") & (win.status == "ok")][CONFIG + ["arm"]],
                           ranked(en[en.complete], col).head(1)[CONFIG + ["arm"]]])
    enet_keys = {tuple(map(str, k)) for k in enet_rows.itertuples(index=False)}
    pred = load(reps_keys | enet_keys)
    ens_pred, ens_units = ensemble_units(pred[in_keys(pred, CONFIG + ["arm"], reps_keys)])
    if len(ens_units):
        units = pd.concat([units, ens_units], ignore_index=True)
        cfg = pd.concat([cfg, config_scores(ens_units, fold_units)], ignore_index=True)
    blend = blend_table(win, ens_pred, pred)
    frozen = frozen_record(short, cfg, configs, status, ens_pred, pred, go, score, fold_units)
    sec = secondary_effects(units, cfg, configs, score, fold_units)
    picked = sec[sec.picked].iloc[0] if len(sec) and sec.picked.any() else None
    fallback = win[(win.clock == "gnn") & win.gate_fallback]
    frozen.update(nested_gate=nested_gate, nested_gate_empty=empty, selection_score=score or SELECTION_SCORE,
                  gate_margin=GATE_MARGIN, push_go=go, fold_units=[list(u) for u in fold_units],
                  gate_fallback_units=[[int(s), int(f)] for s, f in zip(fallback.fold_seed, fallback.fold)],
                  planned_configs=planned, complete_configs=complete_counts(cfg, configs),
                  passing_families_pooled=sorted(set(gate[(gate.gate == "pooled") & gate.passes
                                                          & gate.family.isin(GATED_FAMILIES)].family)),
                  secondary=None if picked is None else {
                      "family": picked.family, "config_id": picked.config_id, "model": picked.model,
                      "threshold": float(picked.threshold), "max_degree": int(picked.max_degree),
                      "real_arm": picked.real_arm, "effect": float(picked.effect),
                      "label": "chosen on inner graph effect"})
    return label_outputs({"scores_unit.csv": _with_info(units, configs),
                          "scores_config.csv": _config_out(cfg, configs, status), "gate.csv": gate,
                          "shortlist.csv": short, "winners.csv": win, "blend_w.csv": blend,
                          "graph_effect_sec.csv": sec, "frozen_rstar.json": frozen})


def _enet_named(config_ids) -> list[str]:
    """The ElasticNet version of rows that compare with the matched ElasticNet config of
    ``config_ids`` (``NO_ENET`` where there is none)."""
    return [f"{ENET_VERSION}, config {c}" if isinstance(c, str) and c else NO_ENET for c in config_ids]


def label_outputs(outputs: dict) -> dict:
    """Every CSV with ``mae_scale`` and ``enet_version`` columns (F1a: name the MAE scale and the
    ElasticNet version in every comparison). gate.csv and blend_w.csv compare with the matched
    ElasticNet config of each row; the other tables name it on the matched ElasticNet's own rows
    (clock enet) and say "none" elsewhere (they compare configs of one clock, or graph arms)."""
    out = dict(outputs)
    for name, frame in outputs.items():
        if not name.endswith(".csv"):
            continue
        if name in ("gate.csv", "blend_w.csv"):
            enet = _enet_named(frame.enet_config_id)
        elif "clock" in frame.columns:
            enet = _enet_named([c if k == "enet" else None for c, k in zip(frame.config_id, frame.clock)])
        else:
            enet = [NO_ENET] * len(frame)
        out[name] = frame.assign(mae_scale=MAE_SCALE, enet_version=enet)
    return out


def planned_counts(configs: pd.DataFrame) -> dict:
    """The planned configs of each nested clock type: the distinct (family, config_id) of its real
    arm in the registry (``config_table``), whatever their outcome (ok, failed or not run)."""
    return {clock: len(_keys(configs[(configs.clock == clock) & (configs.arm == REAL_ARM[clock])], CONFIG))
            for clock in NESTED_CLOCKS}


def check_budget(configs: pd.DataFrame, budget: dict | None = None) -> dict:
    """Stop unless every clock type of the nested test has its planned number of configs
    (amendment 2; F1a's matched budget: "the same number of configs"). ``budget``: {clock:
    count}; default ``BUDGET``, else ``push_grid.CONFIGS_PER_CLOCK`` (24) for each clock. A stray
    config (an extra job, or a rerun with another run-level flag, which gets a new config_id)
    would otherwise enlarge one clock's candidates. Returns the counts."""
    want = budget or BUDGET or dict.fromkeys(NESTED_CLOCKS, push_grid.CONFIGS_PER_CLOCK)
    counts = planned_counts(configs)
    off = {c: (n, want[c]) for c, n in counts.items() if n != want[c]}
    if off:
        raise SystemExit("the matched budget gives each clock type of the nested test the same planned configs; "
                         + ", ".join(f"{c}: {n} in the registry, not {w}" for c, (n, w) in off.items())
                         + ". Remove the stray run from results/dev_lk_push/runs/ (and collect again), or finish "
                         "the missing jobs")
    return counts


def complete_counts(cfg: pd.DataFrame, configs: pd.DataFrame) -> dict:
    """The number of complete configs (rep 0, real arm) of each nested clock type.

    The matched budget gives each clock type 24 configs (amendment 2). A retry of a failed fit
    with a smaller eval batch keeps its config_id (the eval batch is a resource setting, not in
    push_io's config_id), so it completes its config instead of adding one (``fit_status``).
    The counts are reported, not enforced.
    """
    return {clock: int(real_rows(cfg, configs, clock).complete.sum()) for clock in NESTED_CLOCKS}


def _with_info(units: pd.DataFrame, configs: pd.DataFrame) -> pd.DataFrame:
    """scores_unit.csv: the unit scores with the config info, in a fixed order."""
    u = units.merge(configs[CONFIG + ["arm"] + INFO], on=CONFIG + ["arm"], how="left", validate="many_to_one")
    cols = ["family", "clock", "config_id", "arm", "model", "arch", "residual", "k", "reps", "fold_seed", "fold",
            "n_rotations", "complete", "n_val", "n_cohorts", "val_mae_cohort", "val_mae_pooled",
            "val_mae_cohort_xsel"]
    return u.sort_values(["family", "config_id", "arm", "reps", "fold_seed", "fold"], kind="mergesort")[cols] \
        .reset_index(drop=True)


def _config_out(cfg: pd.DataFrame, configs: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """scores_config.csv: the across-fold scores with the config info and the fit outcomes of
    each single rep (ok, failed, not_run)."""
    c = cfg.merge(configs, on=CONFIG + ["arm"], how="left", validate="many_to_one")
    n = status.assign(reps=status.rep.astype(str)).groupby(CONFIG + ["arm", "reps"]).outcome.value_counts() \
        .unstack(fill_value=0).reindex(columns=["ok", "failed", "not_run"], fill_value=0)
    n.columns = ["n_fits_ok", "n_fits_failed", "n_fits_not_run"]
    c = c.merge(n.reset_index(), on=CONFIG + ["arm", "reps"], how="left")
    for k in ("n_fits_ok", "n_fits_failed", "n_fits_not_run"):
        c[k] = c[k].astype("Int64")
    cols = ["family", "clock", "config_id", "arm", "model", "arch", "residual", "k", "threshold", "max_degree", "reps",
            "n_units", "n_units_complete", "complete", "val_mae_cohort", "val_mae_pooled", "val_mae_cohort_xsel",
            "n_fits_ok", "n_fits_failed", "n_fits_not_run"]
    return c.sort_values(["family", "config_id", "arm", "reps"], kind="mergesort")[cols].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Reading the runs


def _keys(frame: pd.DataFrame, cols) -> set:
    """The distinct rows of ``cols`` as a set of tuples (ints for the unit columns)."""
    d = frame[cols].drop_duplicates()
    return {tuple(int(v) if c in ("fold_seed", "fold", "rotation", "rep") else str(v) for c, v in zip(cols, row))
            for row in d.itertuples(index=False)}


def read_runs(fits: pd.DataFrame) -> tuple[list[Path], pd.DataFrame]:
    """Pass 1 over the runs that the registry lists: (run folders, cohort errors).

    Each folder is checked (``check_run_folder``) and read alone with ``push_io.load_inner``.
    Its fits with predictions must be exactly its ok fits in the registry (else the registry is
    stale), the per-fit scores must match the registry's, and every run must have the same va
    rows for a unit.
    """
    folders, parts, unit_rows = [], [], {}
    for tag in sorted(fits.run_tag.unique()):
        d = check_run_folder(push_io.run_dir("runs", tag))
        folders.append(d)
        P = push_io.load_inner([d])
        have = _keys(P, FIT)
        want = _keys(fits[(fits.run_tag == tag) & (fits.status == "ok")], FIT)
        if have != want:
            raise SystemExit(f"{d}: {len(have - want)} fit(s) with predictions are not ok in registry.csv and "
                             f"{len(want - have)} ok fit(s) there have no predictions; rerun python "
                             "src/push_registry.py collect")
        rows = P[["fold_seed", "fold", "rotation", "SampleID", "cohort", "age"]].drop_duplicates()
        for (s, f, r), R in rows.groupby(["fold_seed", "fold", "rotation"], sort=True):
            R = R.sort_values("SampleID").reset_index(drop=True)
            if R.SampleID.duplicated().any():
                raise push_io.SealedError(f"{d}: unit {push_io.unit_name(s, f, r)} has one SampleID with two cohorts "
                                          "or ages")
            prev = unit_rows.setdefault((s, f, r), R)
            if not prev.equals(R):
                raise push_io.SealedError(f"unit {push_io.unit_name(s, f, r)}: the va rows differ between runs")
        E = cohort_errors(P)
        chk = fit_scores(E).merge(fits[fits.run_tag == tag][FIT + ["val_mae_cohort", "val_mae_pooled"]], on=FIT,
                                  suffixes=("", "_reg"))
        off = ~(np.isclose(chk.val_mae_cohort, chk.val_mae_cohort_reg, atol=1e-4, rtol=0)
                & np.isclose(chk.val_mae_pooled, chk.val_mae_pooled_reg, atol=1e-4, rtol=0))
        if off.any():
            raise push_io.SealedError(f"{d}: {int(off.sum())} fit(s) score differently from their inner_fits.csv row")
        parts.append(E)
        del P
    E = pd.concat(parts, ignore_index=True)
    for (s, f), keys in pd.DataFrame(list(unit_rows), columns=["s", "f", "r"]).groupby(["s", "f"]):
        cohorts = pd.concat([unit_rows[(s, f, r)].assign(rotation=r) for r in keys.r])
        if cohorts.groupby("cohort").rotation.nunique().gt(1).any():
            raise push_io.SealedError(f"fold unit s{s} f{f}: a cohort is in two rotations")
    return folders, E


def loader(folders: list[Path], fits: pd.DataFrame) -> Callable[[set], pd.DataFrame]:
    """Pass 2: a function that returns the load_inner rows of some (family, config_id, arm) keys.
    It reads one run folder at a time, and only the folders whose ok fits include such a key."""
    ok = fits[fits.status == "ok"]
    held = {tag: _keys(g, CONFIG + ["arm"]) for tag, g in ok.groupby("run_tag")}

    def load(keys: set) -> pd.DataFrame:
        """The predictions of ``keys`` from the run folders that hold them."""
        parts = []
        for d in folders:
            if held.get("_" + d.name, set()) & keys:
                P = push_io.load_inner([d])
                parts.append(P[in_keys(P, CONFIG + ["arm"], keys)])
        return pd.concat(parts, ignore_index=True) if parts else push_io.load_inner([])
    return load


# ---------------------------------------------------------------------------------------------
# Writing


def _csv(frame: pd.DataFrame) -> bytes:
    """CSV bytes with "\\n" line ends; stops on a test-like column."""
    push_io.check_columns(frame.columns)
    return frame.to_csv(index=False, lineterminator="\n").encode()


def _sha256(data: bytes) -> str:
    """Hex sha256 of some bytes."""
    return hashlib.sha256(data).hexdigest()


def _json_default(o):
    """JSON form of the numpy and pandas values in frozen_rstar.json."""
    if isinstance(o, (np.integer, np.floating, np.bool_)):
        return o.item()
    if o is pd.NA:
        return None
    raise TypeError(f"{o!r} of type {type(o).__name__} cannot go into frozen_rstar.json")


def write_selection(outputs: dict, inputs: dict, replace: bool = False) -> Path:
    """Write the outputs into results/dev_lk_push/selection/ (atomic writes).

    Stops once F2 has happened (the freeze file exists), and when gate.csv, shortlist.csv or
    winners.csv would change, unless ``replace``. frozen_rstar.json gets the inputs (registry
    sha256, run tags) and the sha256 of every other output.
    """
    if push_io.freeze_path().exists():
        raise SystemExit(f"{push_io.freeze_path()} exists: the selection is frozen at F2 and is not written again")
    out = selection_dir()
    files = {name: _csv(outputs[name]) for name in OUTPUTS if name.endswith(".csv")}
    changed = [n for n in GUARDED if (out / n).exists() and (out / n).read_bytes() != files[n]]
    if changed and not replace:
        raise SystemExit(f"{out}: {changed} would change. The S4 runs follow these files; rerun with --replace only "
                         "if the change is meant (for example after more S2 fits)")
    record = dict(outputs["frozen_rstar.json"])
    record.update(inputs=inputs, outputs={n: _sha256(b) for n, b in files.items()},
                  script_sha256=_sha256(Path(__file__).read_bytes()), scale="inner cohort-mean MAE, years")
    files["frozen_rstar.json"] = (json.dumps(record, indent=1, sort_keys=True, default=_json_default,
                                             allow_nan=False) + "\n").encode()
    for name, data in files.items():
        push_io.atomic_write(out / name, data)
    return out


def run(replace: bool = False, nested_gate: str | None = None, score: str | None = None) -> dict:
    """Read the registry and the runs it lists, select, write. Returns the outputs."""
    if push_io.freeze_path().exists():
        raise SystemExit(f"{push_io.freeze_path()} exists: the selection is frozen at F2 and is not written again")
    reg_path = push_io.registry_path()
    fits = read_registry(reg_path)
    folders, E = read_runs(fits)
    outputs = selection(fits, E, loader(folders, fits), nested_gate, score)
    inputs = {"registry_sha256": _sha256(reg_path.read_bytes()), "runs": sorted(fits.run_tag.unique())}
    write_selection(outputs, inputs, replace)
    return outputs


def freeze(fold_models=()) -> dict:
    """F2: write results/dev_lk_push/freeze_F2.json for the selection as it is (once).

    Stops unless the tree is clean (the frozen code is HEAD) and the selection is the one this
    script wrote from the current registry.csv (the input and output sha256 in
    frozen_rstar.json). ``fold_models``: the S5 --fold-models files besides winners.csv, which
    must be exactly the files ``--write-fold-models s5`` writes for this selection, unchanged
    (``check_s5_fold_models``). The format is push_io's (``push_io.write_freeze``). Commit
    freeze_F2.json next: S5 then runs at that later commit, which the S5 commit rule accepts.
    """
    if push_io.freeze_path().exists():
        raise SystemExit(f"{push_io.freeze_path()} exists: F2 happens once")
    state = push_io.git_state()
    if not state["clean"]:
        raise SystemExit("F2 freezes committed code: commit the code, registry.csv and the selection first (the "
                         "tree has uncommitted changes)")
    out = selection_dir()
    record = check_selection(out)
    problems = freeze_problems(record, out)
    if problems:
        raise SystemExit("F2 fixes R*, w and the per-fold winners, and happens once; this selection cannot be "
                         "scored yet: " + "; ".join(problems))
    check_s5_fold_models(out, record, fold_models)
    return push_io.write_freeze(state["commit"], fold_models)


def check_s5_fold_models(out: Path, record: dict, fold_models) -> None:
    """Stop unless ``fold_models`` (selection/winners.csv may be among them) are exactly the files
    ``--write-fold-models s5`` writes for the selection in ``out``, each with the bytes it would
    write now.

    F2 happens once, and an S5 run takes only a --fold-models file frozen at F2. So a missing
    file (no S5 run of a family's winners, or of the frozen R*), a stale one (written before the
    selection changed) or any other file (an S4 file, a hand-made one) would stay frozen for good.
    """
    want = {p.resolve(): _csv(T) for p, T in stage_tables("s5", out, record).items()}
    given = [Path(p).resolve() for p in fold_models]
    other = [str(p) for p in given if p not in want and p != (out / "winners.csv").resolve()]
    missing = [p.name for p in want if p not in given]
    stale = [p.name for p, data in want.items() if p in given and (not p.is_file() or p.read_bytes() != data)]
    problems = ([f"missing {missing}"] if missing else []) + ([f"other files {other}"] if other else []) + (
        [f"{stale} differ from the files of this selection (written before it changed?)"] if stale else [])
    if problems:
        raise SystemExit("F2 freezes the S5 --fold-models files of this selection, as python src/push_select.py "
                         "--write-fold-models s5 writes them (rerun it, then give the paths it prints): "
                         + "; ".join(problems))


def check_selection(out: Path) -> dict:
    """frozen_rstar.json of the selection in ``out``, if this script wrote the selection from the
    current registry.csv and no output changed since (the input and output sha256 that
    frozen_rstar.json records). Stops otherwise."""
    path = out / "frozen_rstar.json"
    if not path.exists():
        raise SystemExit(f"{path} does not exist: run python src/push_select.py first")
    record = json.loads(path.read_text(encoding="utf-8"))
    reg = push_io.registry_path()
    if not reg.exists() or (record.get("inputs") or {}).get("registry_sha256") != _sha256(reg.read_bytes()):
        raise SystemExit("the selection was written from another registry.csv: rerun python src/push_select.py")
    changed = [n for n, d in (record.get("outputs") or {}).items()
               if not (out / n).exists() or _sha256((out / n).read_bytes()) != d]
    if changed:
        raise SystemExit(f"{changed} changed after this script wrote them: rerun python src/push_select.py")
    return record


def freeze_problems(record: dict, out: Path) -> list[str]:
    """Why the selection in ``out`` cannot be frozen at F2 (empty: it can).

    F1a: F2 fixes R*, w and the commit. So frozen_rstar.json needs status ok (a pending R*, a
    stopped push or no shortlist is not frozen), and, as push_score needs to score the nested
    test, winners.csv a row with status ok for every fold unit and clock (gnn, mlp, enet), and
    blend_w.csv one for every fold unit and blend (H*, H_MLP).
    """
    problems = []
    if record.get("status") != "ok":
        problems.append(f"frozen_rstar.json has status {record.get('status')!r}, not ok (no frozen R* and w)")
    W = pd.read_csv(out / "winners.csv", dtype={"clock": str, "status": str})
    B = pd.read_csv(out / "blend_w.csv", dtype={"clock": str, "status": str})
    for name, T, want in (("winners.csv", W, NESTED_CLOCKS), ("blend_w.csv", B, tuple(BLENDS.values()))):
        ok = {(int(s), int(f), c) for s, f, c, st in zip(T.fold_seed, T.fold, T.clock, T.status) if st == "ok"}
        missing = [(s, f, c) for s, f in FOLD_UNITS for c in want if (s, f, c) not in ok]
        if missing:
            problems.append(f"{name}: no row with status ok for {len(missing)} (fold seed, fold, clock), e.g. "
                            f"{missing[:3]}")
    return problems


# ---------------------------------------------------------------------------------------------
# The --fold-models files of the S4 and S5 runs


def gnn_arm_models(model: str, family: str) -> list[str]:
    """The model names of every graph arm of a GNN config, the real arm first
    (``push_grid.arm_models``): 'gcn@k=1000' -> ['gcn@k=1000', 'gcn_rewired@k=1000',
    'gcn_er@k=1000', 'gcn_empty@k=1000']. The arms share the config's settings, so they share its
    config_id. Stops unless ``model`` is the real arm of a GNN config written as push_grid writes
    it (k given, no other knob at its default value), so the real arm is the model selected."""
    residual, arch, graph = parse_model_name(model)
    if arch not in push_grid.GNN_ARCHS or graph != REAL_ARM["gnn"]:
        raise SystemExit(f"{family} {model}: not the real arm of a GNN config ({push_grid.GNN_ARCHS}, graph "
                         f"{REAL_ARM['gnn']})")
    try:
        settings = push_grid.parse_settings(model)
    except (KeyError, ValueError) as e:
        raise SystemExit(f"{family} {model}: its settings cannot be read ({e!r})") from None
    names = push_grid.arm_models(push_grid.Config(family, arch, residual, graph, settings))
    if names[0] != model:
        raise SystemExit(f"{family} {model}: push_grid writes this config as {names[0]}, so its arms would not be "
                         "the arms of the selected model")
    return names


def _fold_model_tables(rows: list[dict]) -> dict[str, pd.DataFrame]:
    """The rows as one --fold-models table per family (sorted). Stops if a (fold_seed, fold,
    model) repeats in a table (train_gnn's reader refuses that): one model name with two
    config_ids, from runs with other run-level flags."""
    if not rows:
        return {}
    T = pd.DataFrame(rows)
    out = {}
    for key, F in T.groupby("family", sort=True):
        F = F[FOLD_MODEL_COLUMNS].reset_index(drop=True)
        dup = F[F.duplicated(["fold_seed", "fold", "model"], keep=False)]
        if len(dup):
            d = dup.iloc[0]
            raise SystemExit(f"{d.model} at fold seed {d.fold_seed} fold {d.fold} has the config_ids "
                             f"{sorted(set(dup.config_id[dup.model == d.model]))}: one model, two configs")
        out[str(key)] = F
    return out


def _fold_model_row(s, f, clock: str, family: str, config_id: str, model: str, role: str) -> dict:
    """One --fold-models row; the arm is the graph kind of the model name ("none" without one)."""
    return {"fold_seed": int(s), "fold": int(f), "clock": clock, "family": family, "config_id": config_id,
            "arm": parse_model_name(model)[2], "model": model, "role": role}


def s4_fold_models(winners: pd.DataFrame, shortlist: pd.DataFrame, fold_units=FOLD_UNITS) -> dict:
    """The S4 --fold-models tables, {family: rows}, real arm only (the S4 runs fit reps 1-2).

    Rows: each ok GNN and MLP per-fold winner on its own fold unit (role "winner"), so w is chosen
    on the 3-rep ensemble that S5 deploys (Q6), and each shortlisted config on every fold unit
    (role "shortlist"), so the frozen R* is chosen on 3-rep ensembles of all 30 fits. A config
    that is both at a fold unit has one row ("winner+shortlist"): one fit has one source. Per
    fold unit the winner comes first, then the shortlist by family and rank.
    """
    W = winners[(winners.status == "ok") & winners.clock.isin(REP_CLOCKS)]
    S = shortlist[shortlist.clock.isin(REP_CLOCKS)].sort_values(["family", "rank"], kind="mergesort")
    rows = []
    for s, f in fold_units:
        here = W[(W.fold_seed == s) & (W.fold == f)]
        unit = {}
        for c, role in [(w, "winner") for w in here.itertuples(index=False)] + \
                [(c, "shortlist") for c in S.itertuples(index=False)]:
            key = (str(c.family), str(c.config_id))
            if key in unit:
                if unit[key]["model"] != c.model:
                    raise SystemExit(f"{key}: winners.csv and shortlist.csv name it {unit[key]['model']} and "
                                     f"{c.model}")
                unit[key]["role"] += "+" + role
                continue
            unit[key] = _fold_model_row(s, f, c.clock, c.family, c.config_id, c.model, role)
        rows += unit.values()
    return _fold_model_tables(rows)


def s5_fold_models(winners: pd.DataFrame, rstar: dict | None) -> dict:
    """The S5 --fold-models tables, {family: rows}, plus {"rstar": rows} for the frozen R*.

    Rows: each GNN per-fold winner with a row per graph arm (real, rewired, er, empty; the arms of
    one unit together, real first) and each MLP per-fold winner, all with the winner's config_id
    (role "winner"); the frozen R* with its four arms on every fold of ``FROZEN_FOLD_SEEDS``
    (role "frozen_rstar"). The matched ElasticNet refits from winners.csv (matched_enet.py reads its
    menet rows). Every GNN and MLP winner must have status ok (``freeze_problems`` checks it).
    """
    W = winners[winners.clock.isin(REP_CLOCKS)].sort_values(["fold_seed", "fold", "clock"], kind="mergesort")
    bad = W[W.status != "ok"]
    if len(bad):
        b = bad.iloc[0]
        raise SystemExit(f"winners.csv: no {b.clock} winner at fold seed {b.fold_seed} fold {b.fold} (status "
                         f"{b.status}); S5 refits every per-fold winner")
    rows = []
    for w in W.itertuples(index=False):
        models = gnn_arm_models(w.model, w.family) if w.clock == "gnn" else [w.model]
        rows += [_fold_model_row(w.fold_seed, w.fold, w.clock, w.family, w.config_id, m, "winner") for m in models]
    out = _fold_model_tables(rows)
    if rstar is not None:
        arms = gnn_arm_models(rstar["model"], rstar["family"])
        rows = [_fold_model_row(s, f, "gnn", rstar["family"], rstar["config_id"], m, "frozen_rstar")
                for s in FROZEN_FOLD_SEEDS for f in FOLDS for m in arms]
        (out["rstar"],) = _fold_model_tables(rows).values()
    return out


def fold_models_path(stage: str, key: str) -> Path:
    """selection/fold_models_<stage>_<family, lower case, or rstar>.csv."""
    return selection_dir() / f"fold_models_{stage}_{key.lower()}.csv"


def write_fold_models(stage: str, replace: bool = False) -> dict[Path, pd.DataFrame]:
    """Write the --fold-models files of the S4 or S5 runs (``stage`` "s4" or "s5") into
    results/dev_lk_push/selection/ with atomic writes; returns {path: table}.

    It reads only winners.csv, shortlist.csv (S4) and frozen_rstar.json (S5), and only while
    they are the ones this script wrote from the current registry.csv (``check_selection``); no
    file of the S1-S4 runs, and nothing about outer-test rows. It stops once F2 has happened,
    and in S5 when --freeze would refuse the selection (``freeze_problems``): F2 freezes these
    files with it. A file with other content, or an earlier file of the stage that is not written
    again, stops it unless ``replace`` (that earlier file is then removed). It writes nothing
    when it stops.
    """
    if stage not in FOLD_MODEL_STAGES:
        raise ValueError(f"stage {stage!r}: choose from {FOLD_MODEL_STAGES}")
    if push_io.freeze_path().exists():
        raise SystemExit(f"{push_io.freeze_path()} exists: the selection is frozen at F2, and so are the S5 "
                         "--fold-models files")
    out = selection_dir()
    record = check_selection(out)
    tables = stage_tables(stage, out, record)
    files = {p: _csv(T) for p, T in tables.items()}
    old = sorted(set(out.glob(f"fold_models_{stage}_*.csv")) - set(files))
    changed = [p.name for p, data in files.items() if p.exists() and p.read_bytes() != data]
    if (changed or old) and not replace:
        raise SystemExit(f"{out}: {changed} would change and {[p.name for p in old]} would be left out. Runs may "
                         "follow these files; rerun with --replace only if the change is meant")
    for p in old:
        p.unlink()
    for p, data in files.items():
        push_io.atomic_write(p, data)
    return tables


def stage_tables(stage: str, out: Path, record: dict) -> dict[Path, pd.DataFrame]:
    """{path: table} of the --fold-models files of ``stage`` for the selection in ``out``
    (``record``: its frozen_rstar.json, from ``check_selection``). Reads winners.csv and, in S4,
    shortlist.csv. S5 stops when --freeze would refuse the selection (``freeze_problems``)."""
    text = {c: str for c in ("clock", "family", "config_id", "model", "status")}
    W = pd.read_csv(out / "winners.csv", dtype=text)
    if stage == "s4":
        tables = s4_fold_models(W, pd.read_csv(out / "shortlist.csv", dtype=text))
    else:
        problems = freeze_problems(record, out)
        if problems:
            raise SystemExit("the S5 --fold-models files are frozen at F2 with the selection, and --freeze would "
                             "refuse this selection: " + "; ".join(problems))
        tables = s5_fold_models(W, record["rstar"])
    if not tables:
        raise SystemExit(f"nothing for {stage.upper()} to run: winners.csv has no ok GNN or MLP winner and "
                         "shortlist.csv is empty")
    return {fold_models_path(stage, key): T for key, T in tables.items()}


def fold_model_lines(stage: str, written: dict) -> list[str]:
    """Console lines after ``write_fold_models``: each file with its row counts and the run that
    takes it; for S5, the matched ElasticNet's run and the --freeze command that freezes them."""
    lines = [f"wrote {len(written)} {stage.upper()} --fold-models files in {selection_dir()} (give each run its "
             "own --out-tag):"]
    for path, T in written.items():
        seeds = " ".join(map(str, sorted(set(T.fold_seed))))
        folds = " ".join(map(str, sorted(set(T.fold))))
        roles = ", ".join(f"{k} {v}" for k, v in T.role.value_counts().sort_index().items())
        mode = "--val-only --stage S4" if stage == "s4" else "--outer-after-f2"
        reps = "--rotations 0 1 2 --reps 1 2" if stage == "s4" else "--reps 0 1 2"
        lines += [f"  {path.name}: family {T.family.iloc[0]}, {len(T)} rows ({roles})",
                  f"    python src/train_gnn.py {mode} --family {T.family.iloc[0]} --seeds {seeds} --folds {folds} "
                  f"{reps} --fold-models {path}"]
    if stage == "s5":
        units = " ".join(map(str, FOLD_SEEDS)), " ".join(map(str, FOLDS))
        lines += [f"  the matched ElasticNet winners: python src/matched_enet.py --outer-after-f2 --fold-seeds "
                  f"{units[0]} --folds {units[1]} --fold-models {selection_dir() / 'winners.csv'}",
                  "commit them with registry.csv and the selection, then freeze (F2) with:",
                  "  python src/push_select.py --freeze --fold-models " + " ".join(map(str, written))]
    return lines


def summary_lines(outputs: dict) -> list[str]:
    """Short console lines: the gates, the push decision, counts and the frozen picks (inner
    scores only). Every score says "inner" on its own line, so a line cut from the console
    cannot be read as a test result."""
    G, W, B = outputs["gate.csv"], outputs["winners.csv"], outputs["blend_w.csv"]
    fr = outputs["frozen_rstar.json"]
    lines = [f"inner selection: {fr['selection_score']} inner cohort-mean MAE (years) on inner validation rows; "
             f"nested gate {fr['nested_gate']}"]
    for g in G[G.gate == "pooled"].itertuples(index=False):
        lines.append(f"  pooled gate {g.family}: best inner {g.best_score:.3f} vs matched ElasticNet inner "
                     f"{g.enet_score:.3f} + {GATE_MARGIN:.2f} -> {'pass' if g.passes else 'fail'} ({g.decides})")
    for family, g in G[G.gate == "per_unit"].groupby("family", sort=False):
        lines.append(f"  per-unit gate {family} (inner scores of each fold unit): passes at {int(g.passes.sum())} of "
                     f"{len(g)} fold units ({g.decides.iloc[0]})")
    lines.append(f"push: {'go' if fr['push_go'] else 'stop'}")
    if fr.get("gate_fallback_units"):
        units = ", ".join(f"s{s} f{f}" for s, f in fr["gate_fallback_units"])
        lines.append(f"  gate fallback ({fr['nested_gate_empty']}): no GNN family passed the per-unit gate at "
                     f"{units}; every GNN family was a candidate there")
    counts = ", ".join(f"{k} {v}" for k, v in fr["complete_configs"].items())
    lines.append(f"  complete configs per clock: {counts} (the grid has {push_grid.CONFIGS_PER_CLOCK} each)")
    for clock, w in W.groupby("clock", sort=False):
        lines.append(f"  winners {clock}: {int((w.status == 'ok').sum())} of {len(w)} fold units")
    if len(B):
        lines.append(f"  blends: {', '.join(f'{k} {v}' for k, v in B.status.value_counts().sort_index().items())}")
    r = fr.get("rstar")
    lines.append(f"frozen R*: {fr['status']}" + (f", {r['model']} ({r['family']}), w {fr['w']:.2f}" if r else ""))
    if fr["rstar_candidates"]:
        states = pd.Series([c["ensemble"] for c in fr["rstar_candidates"]]).value_counts().sort_index()
        lines.append("  shortlisted GNN configs by 3-rep ensemble: " + ", ".join(f"{k} {v}" for k, v in states.items()))
    s = fr.get("secondary")
    lines.append("secondary pick (chosen on inner graph effect): " + (
        f"{s['model']} ({s['family']}), inner graph effect {s['effect']:+.3f}" if s else "none"))
    return lines


def main(argv: list[str] | None = None) -> None:
    """CLI: select on the registry and the runs it lists; write results/dev_lk_push/selection/."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replace", action="store_true",
                    help="allow gate.csv, shortlist.csv or winners.csv to change (only when the change is meant); "
                         "with --write-fold-models: allow its files to change")
    ap.add_argument("--write-fold-models", choices=FOLD_MODEL_STAGES,
                    help="write the --fold-models files of the S4 or S5 runs (one per family) into the selection "
                         "folder, from the selection as it is")
    ap.add_argument("--freeze", action="store_true",
                    help="F2: write results/dev_lk_push/freeze_F2.json for the current selection (once)")
    ap.add_argument("--fold-models", nargs="+", default=[],
                    help="with --freeze: the S5 --fold-models files besides selection/winners.csv (exactly the "
                         "files that --write-fold-models s5 wrote for this selection)")
    args = ap.parse_args(argv)
    if args.fold_models and not args.freeze:
        ap.error("--fold-models goes with --freeze")
    if args.write_fold_models and args.freeze:
        ap.error("--write-fold-models and --freeze are two steps: write the S5 files, commit them, then freeze")
    if args.write_fold_models:
        written = write_fold_models(args.write_fold_models, args.replace)
        print("\n".join(fold_model_lines(args.write_fold_models, written)))
        return
    if args.freeze:
        doc = freeze(args.fold_models)
        print(f"wrote {push_io.freeze_path()}: commit {doc['commit']}, {len(doc['sha256'])} frozen files "
              f"({len(doc['fold_models'])} S5 --fold-models files); commit it before S5")
        return
    outputs = run(replace=args.replace)
    print("\n".join(summary_lines(outputs)))
    print(f"wrote {selection_dir()}")


if __name__ == "__main__":
    main()
