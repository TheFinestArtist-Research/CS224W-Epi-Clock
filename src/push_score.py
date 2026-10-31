"""Final scoring of the GNN push, after F2 (S0 component C11). Run once.

Rules: reports/plan/protocol_p1.md section 8, the F1a entry (2026-10-31 07:33) and its open items
decided at 08:02; reports/plan/plan_gnn_push.md section 3A. Where they differ, the entries win.

This is the only push script that computes a metric on outer-test rows. It refuses to run
(SystemExit, before it reads any outer-test prediction) unless all of these hold:

* results/dev_lk_push/freeze_F2.json exists in push_io's format and every file it hashes
  (registry.csv, selection/winners.csv, blend_w.csv, frozen_rstar.json, the S5 --fold-models
  files) is unchanged (``push_io.read_freeze``);
* every S5 run folder given (kind outer, ``--outer-after-f2``) was made from a clean tree at a
  commit that passes the S5 commit rule (``push_io.check_s5_code``: the frozen commit, or a later
  commit that changes only push outputs, logs and documents, such as the one that adds
  freeze_F2.json), finished, and holds only the sealed files of its kind; all of them record the
  same S5 shared drop (``s5_drop_shared``: push_rotations.S5_DROP_SHARED, Q1), so every clock is
  refit on the same rows;
* the scoring code (``SCORING_CODE``) is the code of the frozen commit, HEAD descends from that
  commit, and the freeze file and the files it hashes are committed unchanged
  (``code_changed_since``, ``uncommitted``; the test seam);
* results/dev_lk_push/score/ holds no earlier scoring (test folds are scored once).

Primary test (ComputAgeBench, 44 cohorts, LSO), fully nested on lso_s0 and lso_s1 (10 outer folds):

* every clock is a 3-model-seed ensemble: the mean of the predictions in years over reps 0-2
  (``push_io.ensemble``; the matched ElasticNet is deterministic, so its rep 0 is the ensemble);
* R* is the GNN per-fold winner (winners.csv, clock ``gnn``) on the real graph arm. H* (the
  "GNN-ElasticNet blend") is w x R* + (1 - w) x matched ElasticNet in years, with the w of its own
  fold (blend_w.csv). The MLP clock and H_MLP are built the same way (clock ``mlp``);
* bars: the 10k-CpG ElasticNet (results/elasticnet/predictions.csv.gz, protocol lso, seeds 0 and
  1) and the matched ElasticNet (the per-fold winner of clock ``enet``, refit in S5);
* every outer-test row is scored, the shared samples included; no cohort is dropped;
* per (fold seed, cohort) MAE, then for the 4 pairs (2 bars x {R*, H*}):
  D = MAE(bar) - MAE(clock); ``analyze_controls.cohort_stats`` (the two-way cluster-robust t test
  over (fold seed, fold) units and cohorts, df = min(10, 44) - 1 = 9); Holm over the 4 p_cluster;
* "beats" (``beats``): Holm p < 0.05, mean d > 0, and a lower pooled MAE (the mean over the two
  fold seeds of each seed's pooled MAE).

Also reported, not used to decide: every clock (R*, H*, MLP, H_MLP, matched ElasticNet) against
both bars (mean d, CIs, unadjusted p); H* vs H_MLP; all tables without GSE147740 (sensitivity);
the graph reading of R* and H* (D_k = MAE(arm k) - MAE(real) for the rewired, ER and empty arms,
Holm over the 3 controls, the section-4 rule of ``analyze_controls.verdicts``; the per-fold
winner was chosen on the real arm's inner scores, which can favor the real graph); and, with
``--frozen-run``, the frozen R* on lso_s0-s9 against the 10k-CpG ElasticNet on the fold seeds
both have (descriptive: R* was chosen on inner scores pooled across folds).

Every output names the MAE scale (``mae_scale``) and the ElasticNet version (``enet_version``).

Inputs from C10 (results/dev_lk_push/selection/):

  winners.csv  fold_seed, fold, clock, config_id, model, k, gate_fallback, status: one row per
               (fold seed, fold) and clock in ``push_grid.NESTED_CLOCKS`` (gnn, mlp, enet),
               every one with status ok; config_id is push_io's run-level id, the id of the S5
               refit; gate_fallback marks a GNN winner chosen among every GNN family because no
               family passed the per-unit gate there (push_select's ``NESTED_GATE_EMPTY``)
  blend_w.csv  fold_seed, fold, clock, w, status: one row per (fold seed, fold) and clock in
               ``BLEND_CLOCKS`` (gnn for H*, mlp for H_MLP), status ok, 0 <= w <= 1

Outputs (results/dev_lk_push/score/): primary.csv, descriptive.csv, graph.csv, cohort_mae.csv,
pooled_mae.csv, winners_used.csv (with the family, anchoring and gate fallback of each GNN and
MLP winner), clock_predictions.csv.gz, frozen_rstar.csv (with --frozen-run) and manifest.json
(inputs and their sha256, the frozen commit, scales and ElasticNet versions, the fold units whose
GNN winner came from the gate fallback, and the S5 run folders under outer/ that were not
scored). The scoring always writes them: there is no dry run, so the test folds are scored once.

The S5 refit of a winner must have the winner's run-level config_id (the same resolved knobs and
run-level flags; the eval batch, a resource setting, is not part of it); a refit under another
id is not found, and the scoring stops.

Run from the repo root, once, after F2 and the S5 runs::

    python src/push_score.py --runs _lk_s5_gnn _lk_s5_mlp _lk_s5_enet --frozen-run _lk_s5_rstar \\
        --enet10k results/elasticnet/predictions.csv.gz results/elasticnet_lk_s5/predictions.csv.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_controls as ac
import push_io
from config import AGENT_DIR
from push_grid import CLOCK_OF, NESTED_CLOCKS

NESTED_SEEDS = (0, 1)              # lso_s0 and lso_s1 (08:02 entry); lso_s1 is never cut
N_FOLDS = 5
EXPECTED_UNITS = len(NESTED_SEEDS) * N_FOLDS
EXPECTED_DF = EXPECTED_UNITS - 1   # min(10 units, 44 cohorts) - 1 = 9
REPS = (0, 1, 2)                   # every clock is a 3-model-seed ensemble
ALPHA = 0.05                       # Holm p below this, with d > 0 and a lower pooled MAE: "beats"
MARGIN = 0.3                       # equivalence margin in years (section 4; the graph reading)
ENET10K_TOP_K = 10000
# config.json keys that change a 10k-CpG ElasticNet fit. Every file of the bar (the pilot's lso
# seeds 0-2, the S5 seeds 3-9) must agree on them, so the bar is one ElasticNet version.
ENET10K_SAME = ("top_k", "max_missing", "l1_ratio", "n_alphas", "eps", "tol", "max_iter", "inner_folds", "n_folds",
                "nested_screening")
REAL_ARM = "comethyl"
CONTROLS = ac.PRIMARY_KINDS        # rewired, er, empty: the three controls of the reading rule
GNN_ARMS = (REAL_ARM,) + CONTROLS
NO_ARM = "none"
BLEND_CLOCKS = ("gnn", "mlp")      # blend_w.csv: gnn -> H*, mlp -> H_MLP
ARCHS_OF_CLOCK = {"gnn": ("gcn", "gin", "sage"), "mlp": ("mlp",), "enet": ("menet",)}
FAMILIES_OF_CLOCK = {c: tuple(f for f, k in CLOCK_OF.items() if k == c) for c in NESTED_CLOCKS}

# Series names in the outputs. A control arm of R* or H* is "<clock>_<arm>" (e.g. Rstar_rewired).
BARS = ("enet10k", "menet")
PRIMARY_CLOCKS = ("Rstar", "Hstar")
REPORTED_CLOCKS = ("Rstar", "Hstar", "mlp", "Hmlp", "menet")
GRAPH_CLOCKS = ("Rstar", "Hstar")
FROZEN = "Rstar_frozen"

SCALE_COHORT = "cohort-mean MAE, years"
SCALE_POOLED = "pooled MAE, years (mean over the fold seeds of each seed's pooled MAE)"
SCALE_CELL = "MAE per (fold seed, cohort), years"
SCALE_PRED = "years"
NO_ENET = "none (no ElasticNet in this comparison)"
SUBSET_ALL = "all"
SUBSET_SENS = f"without {ac.DOMINANT_COHORT}"     # sensitivity analysis, never decides
GRAPH_NOTE = ("the GNN winner was chosen on the real arm's inner scores, which can favor the real graph "
              "(protocol_p1.md section 8, 2026-10-31 08:02)")
# The ElasticNet inside an anchored clock (skip_init = 1 or an enet+ residual; spec C6 note).
ANCHOR = ("anchor: the in-run ElasticNet of each fit (train_gnn.fit_enet on that fit's CpGs and training rows), "
          "not the matched ElasticNet")

# The modules whose code the scoring runs; they must equal the frozen commit's.
SCORING_CODE = ("src/push_score.py", "src/push_io.py", "src/analyze_controls.py", "src/push_grid.py",
                "src/data.py", "src/config.py")
# The freeze file is push_io's (format in its docstring; read_freeze checks it and its files).
WINNER_COLUMNS = ("fold_seed", "fold", "clock", "config_id", "model", "k", "gate_fallback", "status")
BLEND_COLUMNS = ("fold_seed", "fold", "clock", "w", "status")


# ---------------------------------------------------------------------------------------------
# Paths and labels


def results_dir() -> Path:
    """The results folder (``push_io.RESULTS_DIR``, read at call time so tests can move it)."""
    return push_io.RESULTS_DIR


def score_dir() -> Path:
    """results/dev_lk_push/score/: the outputs of the one scoring."""
    return push_io.push_root() / "score"


def selection_dir() -> Path:
    """results/dev_lk_push/selection/: C10's outputs (winners.csv, blend_w.csv)."""
    return push_io.push_root() / "selection"


def default_enet10k() -> Path:
    """The 10k-CpG ElasticNet predictions of the pilot (lso seeds 0-2)."""
    return results_dir() / "elasticnet" / "predictions.csv.gz"


def as_run_dir(run) -> Path:
    """An S5 run folder from its --out-tag (``_lk_s5_gnn``) or its path."""
    if isinstance(run, str) and run.startswith("_"):
        return push_io.run_dir("outer", run)
    return Path(run)


def rel(path) -> str:
    """``path`` relative to the repo root when it is inside it (POSIX), else as given."""
    p = Path(path).resolve()
    try:
        return p.relative_to(AGENT_DIR.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def series_name(clock: str, arm: str) -> str:
    """The output name of a clock on one arm: the clock itself on the real or no-graph arm."""
    return clock if arm in (REAL_ARM, NO_ARM) else f"{clock}_{arm}"


def sha256_file(path) -> str:
    """The sha256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def series_clock(name) -> str:
    """The clock of an output series: ``FROZEN`` for the frozen R* and its arms, else the part
    before the first "_" (Rstar_rewired -> Rstar)."""
    name = str(name)
    return FROZEN if name == FROZEN or name.startswith(FROZEN + "_") else name.split("_")[0]


def enet_of(series, versions: dict) -> str:
    """The ElasticNet versions that enter the given series (a bar, the matched ElasticNet, a blend
    with it, or the anchor of an ElasticNet-anchored clock), or ``NO_ENET``.

    ``versions["anchored"]`` lists the clocks (Rstar, Hstar, mlp, Hmlp, Rstar_frozen) whose
    predictions hold an anchor (``ANCHOR``: the in-run ElasticNet of an enet+ residual or of
    skip_init = 1), so an anchored R* is never labeled "no ElasticNet" (F1a wording).
    """
    found = []
    for name in series:
        clock = series_clock(name)
        if clock == "enet10k":
            found.append(versions["enet10k"])
        elif clock in ("menet", "Hstar", "Hmlp"):
            found.append(versions["menet"])
        if clock in versions.get("anchored", ()):
            found.append(ANCHOR)
    return "; ".join(dict.fromkeys(found)) or NO_ENET


def beats(p_holm: float, d: float, clock_pooled: float, bar_pooled: float) -> bool:
    """The F1a rule: a clock "beats" a bar only if Holm p < 0.05, d > 0 and a lower pooled MAE."""
    return bool(p_holm < ALPHA and d > 0 and clock_pooled < bar_pooled)


# ---------------------------------------------------------------------------------------------
# The F2 gate (nothing below reads an outer-test prediction before it passes)


def _git(repo: Path, *args) -> subprocess.CompletedProcess:
    """Run git in ``repo``; stop if git is missing."""
    try:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    except FileNotFoundError:
        raise SystemExit("git not found: push_score checks the frozen commit") from None


def _repo_paths(paths, repo: Path) -> tuple[list[str], list[str]]:
    """(repo-relative POSIX paths, problems for paths outside the repo)."""
    out, problems = [], []
    for p in paths:
        p = Path(p)
        if not p.is_absolute():
            out.append(p.as_posix())
            continue
        try:
            out.append(p.resolve().relative_to(repo.resolve()).as_posix())
        except ValueError:
            problems.append(f"{p} is outside the repo {repo}")
    return out, problems


def code_changed_since(commit: str, paths, repo=None) -> list[str]:
    """Problems if the files ``paths`` (repo-relative) differ from ``commit`` (empty list: none).

    Checks that the commit exists, that HEAD descends from it, that every file is in it, and
    that the working tree (staged or not) equals it for these files. Tests replace this function.
    """
    repo = Path(repo or AGENT_DIR)
    paths, problems = _repo_paths(paths, repo)
    if _git(repo, "cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
        return problems + [f"the frozen commit {commit} is not in {repo}"]
    if _git(repo, "merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
        problems.append(f"HEAD does not descend from the frozen commit {commit}")
    for p in paths:
        if _git(repo, "cat-file", "-e", f"{commit}:{p}").returncode != 0:
            problems.append(f"{p} is not in the frozen commit")
    r = _git(repo, "diff", "--name-only", "--no-ext-diff", commit, "--", *paths)
    if r.returncode != 0:
        problems.append(f"git diff against {commit} failed: {r.stderr.decode(errors='replace').strip()}")
    problems += [f"{p} differs from the frozen commit" for p in r.stdout.decode().split() if r.returncode == 0]
    return problems


def uncommitted(paths, repo=None) -> list[str]:
    """Problems if one of ``paths`` is not committed or differs from HEAD (empty list: none).

    Tests replace this function.
    """
    repo = Path(repo or AGENT_DIR)
    paths, problems = _repo_paths(paths, repo)
    for p in paths:
        if _git(repo, "ls-files", "--error-unmatch", "--", p).returncode != 0:
            problems.append(f"{p} is not committed")
    r = _git(repo, "diff", "--name-only", "--no-ext-diff", "HEAD", "--", *paths)
    problems += [f"{p} has uncommitted changes" for p in r.stdout.decode().split() if r.returncode == 0]
    return problems


def read_freeze(need_frozen: bool = False) -> dict:
    """freeze_F2.json, checked by ``push_io.read_freeze`` (its format and the sha256 of every file
    it hashes); with ``need_frozen`` it must name the frozen R*'s config_id."""
    path = push_io.freeze_path()
    if not path.exists():
        raise SystemExit(f"push_score runs only after F2: {path} does not exist")
    freeze = push_io.read_freeze()
    if need_frozen and freeze["frozen_rstar"] is None:
        raise SystemExit(f"--frozen-run needs frozen_rstar.config_id in {path}")
    return freeze


def check_s5_run(out: Path, commit: str) -> dict:
    """Stop unless ``out`` is a finished S5 run (kind outer) from a clean tree, made at a commit
    that passes the S5 commit rule for the frozen ``commit`` (``push_io.check_s5_code``)."""
    kind, _ = push_io.locate(out)
    if kind != "outer":
        raise SystemExit(f"{out}: push_score reads S5 runs (results/dev_lk_push/outer/<tag>/) only")
    if not (out / "config.json").exists():
        raise SystemExit(f"{out}: no config.json")
    cfg = push_io.read_config(out)
    try:
        push_io.check_s5_code(commit, str(cfg.get("commit")))
    except SystemExit as e:
        raise SystemExit(f"{out}: made at commit {cfg.get('commit')}, not the frozen commit {commit} or a later "
                         f"commit that changes only push outputs, logs and documents ({e})") from None
    if cfg.get("clean") is not True or any(r.get("clean") is not True for r in cfg.get("resumes", [])):
        raise SystemExit(f"{out}: made from a tree with uncommitted changes")
    if cfg.get("finished") is not True:
        raise SystemExit(f"{out}: the run did not finish")
    bad = push_io.unexpected_files(out)
    if bad:
        raise SystemExit(f"{out}: files outside the sealed S5 format: {bad[:5]}")
    return cfg


def frozen_files(freeze: dict) -> list[Path]:
    """freeze_F2.json and every file it hashes."""
    return [push_io.freeze_path()] + [push_io.push_root() / rel for rel in freeze["sha256"]]


def check_gate(run_dirs, need_frozen: bool = False) -> dict:
    """The F2 gate: every check of the module docstring. Returns the freeze dict, or stops."""
    freeze = read_freeze(need_frozen)
    drops = {}
    for d in run_dirs:
        drops[rel(d)] = check_s5_run(d, freeze["commit"]).get("s5_drop_shared")
    missing = [d for d, v in drops.items() if not isinstance(v, bool)]
    if missing:
        raise SystemExit(f"S5 runs {missing} do not record s5_drop_shared (the S5 shared drop, Q1)")
    if len(set(drops.values())) > 1:
        raise SystemExit(f"the S5 runs differ in s5_drop_shared ({drops}): their clocks were refit on different "
                         "rows (push_rotations.S5_DROP_SHARED, Q1)")
    problems = code_changed_since(freeze["commit"], SCORING_CODE) + uncommitted(frozen_files(freeze))
    if problems:
        raise SystemExit("push_score runs only with the frozen code and committed F2 files:\n  "
                         + "\n  ".join(problems))
    out = score_dir()
    if out.exists() and any(p.is_file() for p in out.rglob("*")):
        raise SystemExit(f"{out} already holds a scoring: the test folds are scored once")
    return freeze


# ---------------------------------------------------------------------------------------------
# Inputs


def load_samples() -> pd.DataFrame:
    """Every ComputAgeBench training sample: age (years), cohort (the LSO unit) and lso_s* folds.

    Reads results/splits/outer_folds.csv and the meta table of the data folder (``load_meta``).
    The cohort is the merged label of ``data.study_groups``; it must equal the folds file's.
    """
    from data import load_meta, study_groups

    folds = pd.read_csv(results_dir() / "splits" / "outer_folds.csv", index_col=0)
    folds.index = folds.index.astype(str)
    meta = load_meta("train")
    if set(meta.index.astype(str)) != set(folds.index):
        raise SystemExit("the meta table and results/splits/outer_folds.csv hold different samples")
    meta = meta.set_axis(meta.index.astype(str)).loc[folds.index]
    if not np.array_equal(np.asarray(study_groups(meta)).astype(str), folds["cohort"].to_numpy().astype(str)):
        raise SystemExit("the cohort column of outer_folds.csv is not data.study_groups")
    out = pd.DataFrame({"age": meta["Age"].to_numpy(dtype=np.float64), "cohort": folds["cohort"].astype(str)},
                       index=folds.index)
    for c in folds.columns:
        if c.startswith("lso_s"):
            out[c] = folds[c].astype(int)
    return out


def check_samples(samples: pd.DataFrame, seeds) -> pd.DataFrame:
    """Stop unless ``samples`` has finite ages, a cohort and the lso_s<seed> fold of every seed."""
    need = ["age", "cohort"] + [f"lso_s{s}" for s in seeds]
    missing = [c for c in need if c not in samples.columns]
    if missing:
        raise ValueError(f"the sample table lacks {missing}")
    if samples.index.duplicated().any() or not np.isfinite(samples.age.to_numpy(dtype=np.float64)).all():
        raise ValueError("the sample table has duplicated SampleIDs or non-finite ages")
    for s in seeds:
        if (samples.groupby("cohort")[f"lso_s{s}"].nunique() > 1).any():
            raise ValueError(f"lso_s{s}: a cohort is split across outer folds")
    return samples.set_axis(samples.index.astype(str))


def read_selection() -> tuple[dict, dict]:
    """winners.csv and blend_w.csv of C10: {(s, f, clock): winner row} and {(s, f, clock): w}.

    Every (fold seed, fold) needs a winner of each clock and a w of each blend, all with status
    ok (a unit without a GNN winner, or a w that waits for reps, stops the scoring). A winner's
    ``gate_fallback`` is read as a bool.
    """
    W = pd.read_csv(selection_dir() / "winners.csv", dtype={"config_id": str, "clock": str, "model": str,
                                                            "status": str})
    B = pd.read_csv(selection_dir() / "blend_w.csv", dtype={"clock": str, "status": str})
    for name, T, cols in (("winners.csv", W, WINNER_COLUMNS), ("blend_w.csv", B, BLEND_COLUMNS)):
        missing = [c for c in cols if c not in T.columns]
        if missing:
            raise SystemExit(f"selection/{name} lacks the columns {missing}")
        bad = T[T.status != "ok"]
        if len(bad):
            units = sorted({(int(r.fold_seed), int(r.fold), r.clock, r.status) for r in bad.itertuples()})
            raise SystemExit(f"selection/{name}: rows without status ok (fold seed, fold, clock, status): {units[:5]}")
    if W.gate_fallback.isna().any() or not W.gate_fallback.astype(str).isin(["True", "False"]).all():
        raise SystemExit("selection/winners.csv: gate_fallback must be True or False in every row")
    W["gate_fallback"] = W.gate_fallback.astype(str) == "True"
    winners, blend = {}, {}
    for r in W.to_dict("records"):
        key = (int(r["fold_seed"]), int(r["fold"]), r["clock"])
        if key in winners:
            raise SystemExit(f"selection/winners.csv: two winners for {key}")
        winners[key] = r
    for r in B.to_dict("records"):
        key = (int(r["fold_seed"]), int(r["fold"]), r["clock"])
        w = float(r["w"])
        if key in blend or not 0.0 <= w <= 1.0:
            raise SystemExit(f"selection/blend_w.csv: a second w or a w outside [0, 1] for {key}")
        blend[key] = w
    for s in NESTED_SEEDS:
        for f in range(N_FOLDS):
            gaps = [c for c in NESTED_CLOCKS if (s, f, c) not in winners]
            gaps += [f"w of {c}" for c in BLEND_CLOCKS if (s, f, c) not in blend]
            if gaps:
                raise SystemExit(f"selection: fold seed {s}, fold {f} has no {gaps} (clocks {NESTED_CLOCKS}, "
                                 f"blends {BLEND_CLOCKS})")
    return winners, blend


def load_outer(run_dirs) -> pd.DataFrame:
    """Outer-test predictions of S5 runs as one long table.

    Columns: run_tag, fold_seed, fold, SampleID, config_id, arm, rep, pred (years), family, arch,
    residual, k, model, settings. Only fits whose last inner_fits.csv row has status ok are kept;
    every such fit must have its outer predictions. Stops if two runs hold the same fit.
    """
    parts = []
    for d in map(Path, run_dirs):
        cfg, C = push_io.read_config(d), push_io.read_configs(d)
        last = {}
        for row in push_io.read_fits(d / "inner_fits.csv").to_dict("records"):
            last[push_io.fit_key(row)] = row["status"]
        ok = {k for k, v in last.items() if v == "ok"}
        found = set()
        for path in sorted(d.glob("outer_s*_f*.csv.gz")):
            m = push_io.OUTER_RE.match(path.name)
            if m is None:
                continue
            s, f = map(int, m.groups())
            P = pd.read_csv(path, dtype={"SampleID": str, "config_id": str, "arm": str})
            keys = list(zip([s] * len(P), [f] * len(P), [0] * len(P), P.rep.astype(int), P.config_id, P.arm))
            P = P[[k in ok for k in keys]]
            found |= {k for k in set(keys) if k in ok}
            parts.append(P.assign(run_tag=cfg.get("run_tag", "_" + d.name), fold_seed=s, fold=f)
                         .merge(C[["config_id", "arm", "family", "arch", "residual", "k", "model", "settings"]],
                                on=["config_id", "arm"], how="left", validate="many_to_one"))
        if ok - found:
            raise SystemExit(f"{d}: {len(ok - found)} fit(s) have an ok row but no outer predictions")
    cols = ["run_tag", "fold_seed", "fold", "SampleID", "config_id", "arm", "rep", "pred", "family", "arch",
            "residual", "k", "model", "settings"]
    if not parts:
        return pd.DataFrame(columns=cols)
    out = pd.concat(parts, ignore_index=True)[cols]
    if out.family.isna().any():
        raise SystemExit("outer predictions of a config that is not in its run's configs.csv")
    if out.duplicated(["fold_seed", "fold", "config_id", "arm", "rep", "SampleID"]).any():
        raise SystemExit("two S5 runs hold the same fit")
    return out


def load_enet10k(paths, seeds, samples: pd.DataFrame) -> pd.DataFrame:
    """The 10k-CpG ElasticNet bar: lso predictions of the fold ``seeds`` (all lso seeds if None).

    Each file is a baseline_elasticnet.py predictions.csv.gz whose config.json (next to it) has
    top_k 10,000 and no --quick, and all files agree on the fit settings ``ENET10K_SAME`` (one
    ElasticNet version). Only SampleID, protocol, seed, fold, pred and age are read. A (seed,
    SampleID) in two files must have the same prediction. Every seed kept must cover every
    sample, with the folds of results/splits/outer_folds.csv and the ages of the sample table.
    Returns fold_seed, fold, SampleID, clock "enet10k", arm "none", pred.
    """
    paths = [Path(p) for p in paths]
    settings = {}
    for p in paths:
        cfg_path = p.parent / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        if cfg.get("top_k") != ENET10K_TOP_K:
            raise SystemExit(f"{p}: not the 10k-CpG ElasticNet (config.json top_k {cfg.get('top_k')})")
        if cfg.get("quick"):
            raise SystemExit(f"{p}: a --quick run of the ElasticNet (fold 0 only)")
        settings[p] = {k: cfg.get(k) for k in ENET10K_SAME}
    first = settings[paths[0]] if paths else None
    if any(s != first for s in settings.values()):
        raise SystemExit("the 10k-CpG ElasticNet files differ in their fit settings (config.json "
                         f"{list(ENET10K_SAME)}): they are not one ElasticNet version")
    parts = []
    for p in paths:
        E = pd.read_csv(p, usecols=["SampleID", "protocol", "seed", "fold", "pred", "age"], dtype={"SampleID": str})
        parts.append(E[E.protocol == "lso"].drop(columns="protocol"))
    E = pd.concat(parts, ignore_index=True)
    if seeds is not None:
        E = E[E.seed.isin(list(seeds))]
    dup = E.duplicated(["seed", "SampleID"], keep=False)
    if dup.any():
        g = E[dup].groupby(["seed", "SampleID"]).pred.agg(lambda x: float(x.max() - x.min()))
        if (g > 1e-9).any():
            raise SystemExit("two 10k-CpG ElasticNet files disagree on a prediction")
        E = E.drop_duplicates(["seed", "SampleID"])
    out = []
    for s, g in E.groupby("seed"):
        if set(g.SampleID) != set(samples.index) or f"lso_s{s}" not in samples.columns:
            raise SystemExit(f"10k-CpG ElasticNet, lso seed {s}: the predictions do not cover every sample")
        g = g.set_index("SampleID").loc[samples.index]
        if not np.array_equal(g.fold.to_numpy(dtype=int), samples[f"lso_s{s}"].to_numpy(dtype=int)):
            raise SystemExit(f"10k-CpG ElasticNet, lso seed {s}: folds differ from results/splits/outer_folds.csv")
        if not np.allclose(g.age.to_numpy(dtype=np.float64), samples.age.to_numpy(), rtol=0, atol=1e-6):
            raise SystemExit(f"10k-CpG ElasticNet, lso seed {s}: ages differ from the sample table")
        out.append(pd.DataFrame({"fold_seed": int(s), "fold": g.fold.to_numpy(dtype=int), "SampleID": g.index,
                                 "clock": "enet10k", "arm": NO_ARM, "pred": g.pred.to_numpy(dtype=np.float64)}))
    if seeds is not None and sorted(int(x) for x in E.seed.unique()) != sorted(seeds):
        raise SystemExit(f"10k-CpG ElasticNet: lso seeds {sorted(seeds)} needed, found {sorted(E.seed.unique())}")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["fold_seed", "fold", "SampleID", "clock", "arm", "pred"])


# ---------------------------------------------------------------------------------------------
# Clocks


def _clock_rows(ens: pd.DataFrame, s: int, f: int, cid: str, clock: str, arm: str, te: pd.Index) -> pd.Series:
    """The ensemble predictions (years) of one winner on one arm at (s, f), indexed by SampleID.

    The config is found by its run-level config_id, its arm and a family of its clock type (a
    secondary config shares the id of the G1 row it copies). It must cover exactly the outer test
    fold ``te``: every row is scored.
    """
    g = ens[(ens.fold_seed == s) & (ens.fold == f) & (ens.config_id == cid) & (ens.arm == arm)
            & ens.family.isin(FAMILIES_OF_CLOCK[clock])]
    if g.empty:
        raise SystemExit(f"no S5 predictions of the {clock} winner {cid} (arm {arm}) at fold seed {s}, fold {f}, "
                         f"in a family of {FAMILIES_OF_CLOCK[clock]}")
    if not g.arch.isin(ARCHS_OF_CLOCK[clock]).all():
        raise SystemExit(f"the {clock} winner {cid} has arch {sorted(set(g.arch))}, not one of {ARCHS_OF_CLOCK[clock]}")
    p = g.set_index("SampleID").pred
    if p.index.duplicated().any() or set(p.index) != set(te):
        raise SystemExit(f"the {clock} winner {cid} (arm {arm}) at fold seed {s}, fold {f} does not predict exactly "
                         f"the {len(te)} outer-test rows ({len(p)} predictions)")
    return p.loc[te].astype(np.float64)


def anchored(rows: pd.DataFrame) -> bool:
    """True for an ElasticNet-anchored GNN or MLP: family G3, an enet+ residual or the skip that
    starts at the ElasticNet weights (F1a wording; the MLP mirrors G3, amendment 2)."""
    r = rows.iloc[0]
    settings = json.loads(r.settings) if isinstance(r.settings, str) else {}
    return bool(r.family == "G3" or str(r.residual) == "True" or float(settings.get("skip_init", 0)) == 1)


def clock_predictions(outer: pd.DataFrame, winners: dict, blend: dict, samples: pd.DataFrame,
                      seeds=NESTED_SEEDS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The clocks of the nested test on every outer-test row, and the winners used.

    Ensembles: the mean of reps 0-2 in years per (fold seed, fold, config, arm, SampleID)
    (``push_io.ensemble``; rep 0 alone for the deterministic matched ElasticNet). Per (s, f):
    Rstar (+ its control arms) = the GNN winner; Hstar (+ arms) = w x Rstar + (1 - w) x menet with
    the gnn w of (s, f); mlp; Hmlp = w x mlp + (1 - w) x menet with the mlp w of (s, f); menet.
    Returns (predictions: fold_seed, fold, SampleID, clock, arm, series, config_id, w, pred;
    winners: fold_seed, fold, clock, config_id, family, arch, anchored, gate_fallback, w).
    """
    wanted = {(s, f, winners[(s, f, c)]["config_id"]) for s in seeds for f in range(N_FOLDS) for c in NESTED_CLOCKS}
    keep = [(s, f, c) in wanted for s, f, c in zip(outer.fold_seed, outer.fold, outer.config_id)]
    ens = push_io.ensemble(outer[keep].assign(rotation=0), reps=REPS)
    rows, used = [], []
    for s in seeds:
        fold_ids = samples[f"lso_s{s}"].to_numpy()
        for f in range(N_FOLDS):
            te = samples.index[fold_ids == f]
            cid = {c: str(winners[(s, f, c)]["config_id"]) for c in NESTED_CLOCKS}
            for c in NESTED_CLOCKS:
                info = ens[(ens.fold_seed == s) & (ens.fold == f) & (ens.config_id == cid[c])
                           & ens.family.isin(FAMILIES_OF_CLOCK[c])]
                if info.empty:
                    raise SystemExit(f"no S5 predictions of the {c} winner {cid[c]} at fold seed {s}, fold {f}, "
                                     f"in a family of {FAMILIES_OF_CLOCK[c]}")
                if int(info.k.iloc[0]) != int(winners[(s, f, c)]["k"]):
                    raise SystemExit(f"the {c} winner {cid[c]} at fold seed {s}, fold {f}: k differs from winners.csv")
                used.append({"fold_seed": s, "fold": f, "clock": c, "config_id": cid[c],
                             "model": winners[(s, f, c)]["model"], "family": info.family.iloc[0],
                             "arch": info.arch.iloc[0], "anchored": anchored(info) if c in ("gnn", "mlp") else False,
                             "gate_fallback": bool(winners[(s, f, c)]["gate_fallback"]),
                             "w": blend.get((s, f, c), np.nan)})
            R = {arm: _clock_rows(ens, s, f, cid["gnn"], "gnn", arm, te) for arm in GNN_ARMS}
            M = _clock_rows(ens, s, f, cid["mlp"], "mlp", NO_ARM, te)
            E = _clock_rows(ens, s, f, cid["enet"], "enet", NO_ARM, te)
            wg, wm = blend[(s, f, "gnn")], blend[(s, f, "mlp")]
            parts = [("Rstar", arm, cid["gnn"], np.nan, R[arm]) for arm in GNN_ARMS]
            # Blends average predictions in years (Q5); every arm of H* uses the w of its fold.
            parts += [("Hstar", arm, f"{cid['gnn']}+{cid['enet']}", wg, wg * R[arm] + (1 - wg) * E)
                      for arm in GNN_ARMS]
            parts += [("mlp", NO_ARM, cid["mlp"], np.nan, M),
                      ("Hmlp", NO_ARM, f"{cid['mlp']}+{cid['enet']}", wm, wm * M + (1 - wm) * E),
                      ("menet", NO_ARM, cid["enet"], np.nan, E)]
            for clock, arm, c_id, w, p in parts:
                rows.append(pd.DataFrame({"fold_seed": s, "fold": f, "SampleID": te, "clock": clock, "arm": arm,
                                          "series": series_name(clock, arm), "config_id": c_id, "w": w,
                                          "pred": p.to_numpy(dtype=np.float64)}))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(used)


# ---------------------------------------------------------------------------------------------
# Statistics


def cell_mae(pred: pd.DataFrame, samples: pd.DataFrame):
    """Per (fold seed, cohort) MAE in years of every series, and what ``cohort_stats`` needs.

    ``pred``: fold_seed, fold, SampleID, series, pred. Returns (mae: rows (seed, cohort), one
    column per series; fold: the outer fold of each (seed, cohort); n: samples per cohort;
    pooled: rows fold seed, one column per series, the MAE over all rows of that seed).
    Every series must have every cell.
    """
    p = pred[["fold_seed", "fold", "SampleID", "series", "pred"]].merge(
        samples[["age", "cohort"]], left_on="SampleID", right_index=True, how="left", validate="many_to_one")
    if p.age.isna().any():
        raise ValueError("predictions for samples that are not in the sample table")
    p["err"] = (p.pred.astype(np.float64) - p.age).abs()
    if not np.isfinite(p.err).all():
        raise ValueError("non-finite predictions")
    mae = p.groupby(["fold_seed", "cohort", "series"]).err.mean().unstack("series")
    mae.index = mae.index.set_names(["seed", "cohort"])
    if mae.isna().any().any():
        raise ValueError(f"series without some (fold seed, cohort) cells: {list(mae.columns[mae.isna().any()])}")
    fold = p.groupby(["fold_seed", "cohort"]).fold.agg(["min", "max"])
    if (fold["min"] != fold["max"]).any():
        raise ValueError("a cohort is split across outer folds")
    fold = fold["min"].rename("fold")
    fold.index = fold.index.set_names(["seed", "cohort"])
    n = samples[samples.cohort.isin(set(p.cohort))].groupby("cohort").size()
    pooled = p.groupby(["fold_seed", "series"]).err.mean().unstack("series")
    return mae, fold, n, pooled


def paired(mae: pd.DataFrame, fold: pd.Series, n: pd.Series, model: str, ref: str, margin: float = MARGIN) -> dict:
    """``cohort_stats`` of D = MAE(ref) - MAE(model) per (seed, cohort) cell (positive: the model
    is better), with the cohort-mean MAE of both (the mean over cohorts of the seed-averaged
    cohort MAE)."""
    D = mae[ref] - mae[model]
    st = ac.cohort_stats(D, fold, n, margin)
    cm = mae[[model, ref]].groupby(level="cohort").mean()
    return {"model_mae_cohort_mean": float(cm[model].mean()), "ref_mae_cohort_mean": float(cm[ref].mean()), **st}


def subsets(pred: pd.DataFrame, samples: pd.DataFrame):
    """(name, predictions) for all cohorts and for the sensitivity subset without GSE147740."""
    sens = set(samples.index[samples.cohort == ac.DOMINANT_COHORT])
    return [(SUBSET_ALL, pred), (SUBSET_SENS, pred[~pred.SampleID.isin(sens)])]


def primary_table(pred: pd.DataFrame, samples: pd.DataFrame, desc: dict, versions: dict) -> pd.DataFrame:
    """The primary test: 4 pairs (2 bars x {R*, H*}) per subset, Holm over the 4, and "beats"."""
    out = []
    for subset, p in subsets(pred, samples):
        mae, fold, n, pooled = cell_mae(p, samples)
        rows = []
        for bar in BARS:
            for clock in PRIMARY_CLOCKS:
                st = paired(mae, fold, n, clock, bar)
                if subset == SUBSET_ALL and (st["n_units"] != EXPECTED_UNITS or st["df"] != EXPECTED_DF):
                    raise ValueError(f"the primary test needs {EXPECTED_UNITS} (fold seed, fold) units and df "
                                     f"{EXPECTED_DF}; {clock} vs {bar} has {st['n_units']} units, df {st['df']}")
                rows.append({"subset": subset, "decides": subset == SUBSET_ALL, "clock": clock,
                             "clock_desc": desc[clock], "bar": bar, "bar_version": versions[bar],
                             "enet_version": enet_of([bar, clock], versions), "mae_scale": SCALE_COHORT,
                             "clock_mae_cohort_mean": st.pop("model_mae_cohort_mean"),
                             "bar_mae_cohort_mean": st.pop("ref_mae_cohort_mean"), **st,
                             "pooled_scale": SCALE_POOLED, "clock_pooled_mae": float(pooled[clock].mean()),
                             "bar_pooled_mae": float(pooled[bar].mean()),
                             "fold_seeds": " ".join(str(int(s)) for s in pooled.index)})
        # The Holm family: these 4 pairs.
        p_holm = ac.holm(np.array([r["p_cluster"] for r in rows]))
        for r, ph in zip(rows, p_holm):
            r["p_holm"] = float(ph)
            r["beats"] = beats(ph, r["mean_diff"], r["clock_pooled_mae"], r["bar_pooled_mae"])
        out += rows
    return pd.DataFrame(out)


def descriptive_table(pred: pd.DataFrame, samples: pd.DataFrame, desc: dict, versions: dict) -> pd.DataFrame:
    """Section-5 rows (mean d, CIs, unadjusted p; not used to decide): every clock against both
    bars, and H* against H_MLP (D = MAE(H_MLP) - MAE(H*))."""
    out = []
    for subset, p in subsets(pred, samples):
        mae, fold, n, pooled = cell_mae(p, samples)
        todo = [(c, b, "vs_bar") for b in BARS for c in REPORTED_CLOCKS if c != b]
        todo.append(("Hstar", "Hmlp", "blend_vs_blend"))
        for clock, ref, kind in todo:
            st = paired(mae, fold, n, clock, ref)
            out.append({"subset": subset, "kind": kind, "clock": clock, "clock_desc": desc[clock], "reference": ref,
                        "reference_desc": desc[ref], "enet_version": enet_of([ref, clock], versions),
                        "mae_scale": SCALE_COHORT,
                        "clock_mae_cohort_mean": st.pop("model_mae_cohort_mean"),
                        "reference_mae_cohort_mean": st.pop("ref_mae_cohort_mean"), **st,
                        "pooled_scale": SCALE_POOLED, "clock_pooled_mae": float(pooled[clock].mean()),
                        "reference_pooled_mae": float(pooled[ref].mean())})
    return pd.DataFrame(out)


def graph_table(pred: pd.DataFrame, samples: pd.DataFrame, clocks, desc: dict, versions: dict,
                run: str = "nested") -> pd.DataFrame:
    """The graph reading: D_k = MAE(arm k) - MAE(real) for k in rewired, er, empty (positive: the
    real graph has the lower error), Holm over the 3 controls of each clock, the section-4 rule."""
    out = []
    for subset, p in subsets(pred, samples):
        mae, fold, n, _ = cell_mae(p, samples)
        for clock in clocks:
            rows = []
            for k in CONTROLS:
                st = paired(mae, fold, n, clock, f"{clock}_{k}")
                rows.append({"run": run, "subset": subset, "kind": "control", "clock": clock,
                             "clock_desc": desc[clock], "control": k, "reference": f"{clock}_{k}",
                             "enet_version": enet_of([clock], versions),
                             "mae_scale": SCALE_COHORT, "real_mae_cohort_mean": st.pop("model_mae_cohort_mean"),
                             "control_mae_cohort_mean": st.pop("ref_mae_cohort_mean"), **st})
            # The Holm family: the 3 controls of this clock.
            p_holm = ac.holm(np.array([r["p_cluster"] for r in rows]))
            for r, ph in zip(rows, p_holm):
                r["p_holm"] = float(ph)
            out += rows
    T = pd.DataFrame(out)
    # ``verdicts`` reads the control kind from a model name; the per-fold winners differ in arch,
    # so it gets placeholder names "gcn_<kind>" that carry only the kind.
    v = ac.verdicts(T.assign(model=T.clock, reference="gcn_" + T.control))
    reading = {(r.subset, r.model): r.verdict for r in v.itertuples()}
    T["reading"] = [reading.get((s, c), "") for s, c in zip(T.subset, T.clock)]
    T["note"] = GRAPH_NOTE
    return T


def cohort_mae_table(pred: pd.DataFrame, samples: pd.DataFrame, versions: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Long tables of the per-(fold seed, cohort) MAE and the per-seed pooled MAE of each series."""
    mae, fold, n, pooled = cell_mae(pred, samples)
    enet = {s: enet_of([s], versions) for s in mae.columns}
    C = mae.reset_index().melt(id_vars=["seed", "cohort"], var_name="series", value_name="mae")
    C = C.merge(fold.reset_index(), on=["seed", "cohort"]).assign(
        n_samples=lambda d: d.cohort.map(n), mae_scale=SCALE_CELL, enet_version=lambda d: d.series.map(enet))
    P = pooled.reset_index().melt(id_vars=["fold_seed"], var_name="series", value_name="pooled_mae")
    P = P.rename(columns={"fold_seed": "seed"})
    P = P.assign(mae_scale="pooled MAE of one fold seed, years", enet_version=lambda d: d.series.map(enet))
    return C, P


def frozen_table(outer: pd.DataFrame, freeze: dict, samples: pd.DataFrame, enet_paths, versions: dict) -> pd.DataFrame:
    """The frozen R* on the fold seeds of its S5 run (descriptive): against the 10k-CpG ElasticNet
    on the fold seeds both have, and its graph reading when the run has the three control arms."""
    cid = str(freeze["frozen_rstar"]["config_id"])
    g = outer[(outer.config_id == cid) & outer.family.isin(FAMILIES_OF_CLOCK["gnn"])]
    if g.empty or REAL_ARM not in set(g.arm):
        raise SystemExit(f"the frozen-R* run has no real-arm predictions of config {cid}")
    ens = push_io.ensemble(g.assign(rotation=0), reps=REPS)
    bar = load_enet10k(enet_paths, None, samples)
    seeds = sorted(set(ens.fold_seed) & set(bar.fold_seed))
    if not seeds:
        raise SystemExit("the frozen R* and the 10k-CpG ElasticNet share no fold seed")
    arms = [a for a in GNN_ARMS if a in set(ens.arm)]
    rows = []
    for s in seeds:
        fold_ids = samples[f"lso_s{s}"].to_numpy()
        for f in range(N_FOLDS):
            te = samples.index[fold_ids == f]
            for arm in arms:
                p = _clock_rows(ens, s, f, cid, "gnn", arm, te)
                rows.append(pd.DataFrame({"fold_seed": s, "fold": f, "SampleID": te, "clock": FROZEN, "arm": arm,
                                          "series": series_name(FROZEN, arm), "pred": p.to_numpy()}))
    pred = pd.concat(rows + [bar[bar.fold_seed.isin(seeds)].assign(series="enet10k")], ignore_index=True)
    desc = {FROZEN: "frozen R* (one config chosen on inner scores pooled across folds"
                    + (f"; ElasticNet-anchored GNN, {ANCHOR}" if anchored(g) else "") + "), 3-model-seed ensemble"}
    versions = {**versions, "anchored": [FROZEN] if anchored(g) else []}     # its own anchor, not the nested R*'s
    out = []
    for subset, p in subsets(pred, samples):
        mae, fold, n, pooled = cell_mae(p, samples)
        st = paired(mae, fold, n, FROZEN, "enet10k")
        out.append({"subset": subset, "kind": "vs_bar", "clock": FROZEN, "clock_desc": desc[FROZEN],
                    "reference": "enet10k", "enet_version": enet_of(["enet10k", FROZEN], versions),
                    "mae_scale": SCALE_COHORT,
                    "clock_mae_cohort_mean": st.pop("model_mae_cohort_mean"),
                    "reference_mae_cohort_mean": st.pop("ref_mae_cohort_mean"), **st,
                    "pooled_scale": SCALE_POOLED, "clock_pooled_mae": float(pooled[FROZEN].mean()),
                    "reference_pooled_mae": float(pooled["enet10k"].mean())})
    T = pd.DataFrame(out)
    if set(CONTROLS) <= set(arms):
        G = graph_table(pred, samples, [FROZEN], desc, versions, run="frozen")
        T = pd.concat([T, G.drop(columns=["run"])], ignore_index=True)
    return T.assign(fold_seeds=" ".join(map(str, seeds)), descriptive=True,
                    note="descriptive only: the frozen R* was chosen on inner scores pooled across folds")


# ---------------------------------------------------------------------------------------------
# Main


def anchor_kind(winners_used: pd.DataFrame, clock: str, name: str) -> str:
    """``name`` with its F1a anchoring label: "ElasticNet-anchored GNN" when every per-fold winner
    of ``clock`` is anchored, the count when only some are, and the anchor's ElasticNet version."""
    g = winners_used[winners_used.clock == clock]
    n_anch = int(g.anchored.sum())
    if n_anch == 0:
        return name
    if n_anch == len(g):
        kind = f"ElasticNet-anchored {name}"
    else:
        kind = f"{name} ({n_anch} of {len(g)} per-fold winners ElasticNet-anchored)"
    return f"{kind} ({ANCHOR})"


def describe(winners_used: pd.DataFrame, versions: dict) -> dict:
    """One description per clock (``clock_desc``), with the F1a names (R* anchored or not)."""
    return {"Rstar": f"R*: {anchor_kind(winners_used, 'gnn', 'GNN')}, per-fold winner on the real graph arm, "
                     "3-model-seed ensemble",
            "Hstar": "H*: GNN-ElasticNet blend, w x R* + (1 - w) x matched ElasticNet in years, w of each outer fold",
            "mlp": f"MLP: {anchor_kind(winners_used, 'mlp', 'MLP')}, per-fold winner, 3-model-seed ensemble",
            "Hmlp": "H_MLP: MLP-ElasticNet blend, w x MLP + (1 - w) x matched ElasticNet in years, w of each fold",
            "menet": versions["menet"], "enet10k": versions["enet10k"]}


def _csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV with "\\n" line ends."""
    return df.to_csv(index=False, lineterminator="\n").encode()


def score(runs, frozen_run=None, enet10k=None, samples: pd.DataFrame | None = None) -> dict:
    """The one scoring after F2. ``runs``: the S5 run folders (or --out-tags) of the nested winners;
    ``frozen_run``: the S5 run of the frozen R* on lso_s0-s9 (optional, descriptive);
    ``enet10k``: the 10k-CpG ElasticNet prediction files (default results/elasticnet/);
    ``samples``: the sample table (default ``load_samples()``). Returns the tables by name.

    It always writes results/dev_lk_push/score/ before it prints, so a second call is refused by
    the gate: there is no way to compute the test result without recording it.
    """
    run_dirs = [as_run_dir(r) for r in runs]
    frozen_dir = as_run_dir(frozen_run) if frozen_run else None
    enet_paths = [Path(p) for p in (enet10k or [default_enet10k()])]
    freeze = check_gate(run_dirs + ([frozen_dir] if frozen_dir else []), need_frozen=frozen_dir is not None)
    winners, blend = read_selection()
    samples = check_samples(load_samples() if samples is None else samples, NESTED_SEEDS)
    outer = load_outer(run_dirs)
    pred, used = clock_predictions(outer, winners, blend, samples)
    bar = load_enet10k(enet_paths, NESTED_SEEDS, samples)
    pred = pd.concat([pred, bar.assign(series="enet10k", config_id="", w=np.nan)], ignore_index=True)
    enet = used[used.clock == "enet"]
    enet_runs = sorted(set(outer.run_tag[outer.config_id.isin(set(enet.config_id))
                                         & outer.family.isin(FAMILIES_OF_CLOCK["enet"])]))
    versions = {"enet10k": f"10k-CpG ElasticNet (src/baseline_elasticnet.py, top {ENET10K_TOP_K:,} CpGs; "
                           f"{', '.join(rel(p) for p in enet_paths)})",
                "menet": "matched ElasticNet (src/matched_enet.py; per-fold winner of its grid on inner scores, "
                         f"refit in S5 run {', '.join(enet_runs)})",
                # clocks with an ElasticNet-anchored per-fold winner (some or all): they name ANCHOR
                "anchored": [c for c, k in (("Rstar", "gnn"), ("Hstar", "gnn"), ("mlp", "mlp"), ("Hmlp", "mlp"))
                             if used[used.clock == k].anchored.any()]}
    desc = describe(used, versions)
    tables = {"primary": primary_table(pred, samples, desc, versions),
              "descriptive": descriptive_table(pred, samples, desc, versions),
              "graph": graph_table(pred, samples, GRAPH_CLOCKS, desc, versions)}
    tables["cohort_mae"], tables["pooled_mae"] = cohort_mae_table(pred, samples, versions)
    tables["winners_used"] = used.assign(mae_scale="none (no MAE in this table)",
                                         enet_version=[versions["menet"] if c == "enet" else ANCHOR if a else NO_ENET
                                                       for c, a in zip(used.clock, used.anchored)])
    tables["clock_predictions"] = pred.merge(samples[["age", "cohort"]], left_on="SampleID", right_index=True).assign(
        mae_scale=f"none (predictions in {SCALE_PRED}, no MAE)",
        enet_version=lambda d: d.series.map(lambda x: enet_of([x], versions)))
    if frozen_dir is not None:
        tables["frozen_rstar"] = frozen_table(load_outer([frozen_dir]), freeze, samples, enet_paths, versions)
    write_outputs(tables, freeze, run_dirs, frozen_dir, enet_paths, versions)
    report(tables)
    return tables


def staging_dir() -> Path:
    """results/dev_lk_push/.score_staging/: where ``write_outputs`` writes before the rename."""
    return push_io.push_root() / ".score_staging"


def _rename_dir(src: Path, dst: Path) -> None:
    """Rename the folder ``src`` to ``dst`` in one step (retried a few times: on Windows a virus
    scanner can hold a new file for a moment)."""
    for attempt in range(10):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.1 * (attempt + 1))


def write_outputs(tables: dict, freeze: dict, run_dirs, frozen_dir, enet_paths, versions: dict) -> Path:
    """Write the tables and manifest.json into results/dev_lk_push/score/, all or nothing.

    Everything the manifest needs (the input hashes, ``push_io.git_state``, the S5 folders not
    scored) is computed before the first write. The files go into ``staging_dir()``, which is
    renamed to score/ at the end. A failure or a kill on the way leaves no partial score/ (it
    would block the one scoring for good: ``check_gate``), only the staging folder, which the
    next call removes.
    """
    out = score_dir()
    names = {"primary": "primary.csv", "descriptive": "descriptive.csv", "graph": "graph.csv",
             "cohort_mae": "cohort_mae.csv", "pooled_mae": "pooled_mae.csv", "winners_used": "winners_used.csv",
             "frozen_rstar": "frozen_rstar.csv"}
    data = {}
    for key, name in names.items():
        if key not in tables:
            continue
        if not {"mae_scale", "enet_version"} <= set(tables[key].columns):
            raise ValueError(f"{name}: every output names the MAE scale and the ElasticNet version")
        data[name] = _csv_bytes(tables[key])
    # gzip with mtime 0: the same table gives the same bytes
    data["clock_predictions.csv.gz"] = gzip.compress(
        tables["clock_predictions"].to_csv(index=False, lineterminator="\n").encode(), mtime=0)
    files = {name: hashlib.sha256(d).hexdigest() for name, d in data.items()}
    inputs = {rel(p): sha256_file(p) for p in frozen_files(freeze) + list(enet_paths)}
    scored = run_dirs + ([frozen_dir] if frozen_dir else [])
    for d in scored:
        for p in sorted(d.rglob("*")):
            if p.is_file():
                inputs[rel(p)] = sha256_file(p)
    # Disclosure: every other S5 run folder (a retry under a new --out-tag, a stopped run, ...).
    outer_root, used, unscored = push_io.push_root() / "outer", {Path(d).resolve() for d in scored}, []
    if outer_root.exists():
        unscored = sorted(rel(p) for p in outer_root.iterdir() if p.is_dir() and p.resolve() not in used)
    manifest = {"scored_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "frozen_commit": freeze["commit"], "git": push_io.git_state(),
                "gate_fallback_units": fallback_units(tables["winners_used"]),
                "rule": "protocol_p1.md section 8, F1a (2026-10-31 07:33) and the 08:02 entry",
                "nested_fold_seeds": list(NESTED_SEEDS), "reps": list(REPS), "alpha": ALPHA, "margin": MARGIN,
                "mae_scales": {"tests": SCALE_COHORT, "beats_pooled": SCALE_POOLED, "cells": SCALE_CELL},
                "enet_versions": {"enet10k": versions["enet10k"], "menet": versions["menet"], "anchor": ANCHOR},
                "anchored_clocks": versions["anchored"], "runs": [rel(d) for d in run_dirs],
                "frozen_run": rel(frozen_dir) if frozen_dir else None, "outer_runs_not_scored": unscored,
                "inputs_sha256": inputs, "outputs_sha256": files}
    data["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    stage = staging_dir()
    if stage.exists():                                  # left by a call that failed or was killed
        shutil.rmtree(stage)
    for name, d in data.items():
        push_io.atomic_write(stage / name, d)
    if out.exists():                                    # check_gate: no file in it, so nothing is lost
        if any(p.is_file() for p in out.rglob("*")):
            raise SystemExit(f"{out} already holds a scoring: the test folds are scored once")
        shutil.rmtree(out)
    _rename_dir(stage, out)
    return out


def fallback_units(winners_used: pd.DataFrame) -> list[list[int]]:
    """[[fold seed, fold], ...] whose GNN winner came from the gate fallback (no GNN family passed
    the per-unit gate there, so every GNN family was a candidate)."""
    g = winners_used[(winners_used.clock == "gnn") & winners_used.gate_fallback.astype(bool)]
    return [[int(s), int(f)] for s, f in zip(g.fold_seed, g.fold)]


def report(tables: dict) -> None:
    """Print the primary test and the graph readings, with the MAE scale and ElasticNet version."""
    P = tables["primary"]
    print(f"Primary test (nested lso_s0 + lso_s1, {EXPECTED_UNITS} units, df {EXPECTED_DF}); scale: {SCALE_COHORT}; "
          f"d = MAE(bar) - MAE(clock); Holm over the 4 pairs; pooled scale: {SCALE_POOLED}")
    fb = fallback_units(tables["winners_used"])
    print("  GNN winners from the gate fallback (no GNN family passed the per-unit gate; every GNN family was a "
          "candidate): " + (", ".join(f"s{s} f{f}" for s, f in fb) if fb else "none"))
    for r in P[P.subset == SUBSET_ALL].drop_duplicates("bar").itertuples():
        print(f"  bar {r.bar}: {r.bar_version}")
    for r in P.itertuples():
        verdict = "beats" if r.beats else "does not beat (within this search space and budget)"
        print(f"  [{r.subset}] {r.clock} vs {r.bar}: d = {r.mean_diff:+.3f} (95% CI {r.ci95_low:+.3f} to "
              f"{r.ci95_high:+.3f}), Holm p = {r.p_holm:.3g}; pooled MAE {r.clock_pooled_mae:.3f} vs "
              f"{r.bar_pooled_mae:.3f}: {verdict}{'' if r.decides else ' [sensitivity, does not decide]'}")
    G = tables["graph"].drop_duplicates(["subset", "clock"])
    print(f"Graph reading (section-4 rule, Holm over 3 controls; scale: {SCALE_COHORT}); {GRAPH_NOTE}")
    for r in G.itertuples():
        print(f"  [{r.subset}] {r.clock} (ElasticNet: {r.enet_version}): {r.reading}")


def main(argv: list[str] | None = None) -> None:
    """CLI: the one scoring after F2 (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="--out-tags of the S5 runs of the per-fold winners")
    ap.add_argument("--frozen-run", help="--out-tag of the S5 run of the frozen R* on lso_s0-s9 (descriptive)")
    ap.add_argument("--enet10k", nargs="+", help="10k-CpG ElasticNet predictions.csv.gz files "
                                                 "(default results/elasticnet/predictions.csv.gz)")
    args = ap.parse_args(argv)
    paths = [Path(p) if Path(p).is_absolute() else AGENT_DIR / p for p in args.enet10k] if args.enet10k else None
    score(args.runs, args.frozen_run, paths)
    print(f"wrote {score_dir()}")


if __name__ == "__main__":
    main()
