"""Matched ElasticNet of the GNN push (S0 component C8), tuned on the networks' inner rows.

The push (reports/plan/plan_gnn_push.md; protocol_p1.md section 8, F1a) compares every clock with
a "matched ElasticNet": an ElasticNet that gets the same inner splits, selection rule and metric,
and number of configs as the MLP and the GNN. This script fits it. It is always sealed: it reads
no outer-test row, and it computes, prints and writes no metric on outer-test rows.

For each fold seed s (outer folds lso_s<s>), outer fold f and inner rotation r:

1. Rows (``push_rotations``, C2): the outer-training rows are dealt into 6 groups of whole
   cohorts, as in the pilot; group r is the inner validation set (va), the other 5 groups the
   inner training set (tr). The shared samples (``push_shared``, C1) are dropped from both after
   the groups are formed. The ages reach the fits only through a sealed copy, in which the outer
   test fold and the shared samples are NaN: ``main`` passes ``run_unit`` that copy and the
   samples' DatasetID and Platform, never the sample table with its ages.
2. CpG screen, once per unit for every k: ``nested_feature_stats`` on the tr rows (two halves),
   then ``top_k`` per k. This is exactly train_gnn's screen (``prepare_fold``).
3. Design per k: ``prepare_design`` on tr (imputation and scaling values from tr), then on va.
4. Per config (k, l1_ratio, max_iter, n_alphas): one ``enet_path_multi`` call on the tr rows only,
   over ``alpha_path`` (train_gnn's 40-value grid, largest alpha first), tol 1e-4.
5. Alpha: the one with the lowest pooled va MAE in years (S0 amendment 11, the networks' epoch
   rule; ties go to the larger alpha). ``ALPHA_RULE = "mse"`` gives fit_enet's rule (va MSE in
   transformed age) instead. No cohort cross-fit is needed: nothing is predicted out of fold.
6. ``val_mae_cohort_xsel`` (amendment 11; disclosure only, PENDING): the va cohorts are split
   into the two halves of whole cohorts that the networks use (``train_gnn.cohort_halves``);
   alpha is chosen on one half and scored on the other, then swapped. It is the mean over all va
   cohorts of each cohort's MAE at the alpha chosen on the other half. It needs no extra fit (the
   va predictions of every alpha are kept in memory).

The fit is deterministic, so a config has rep 0 only; its "3-seed ensemble" is the fit itself
(spec Q6; ``push_io.ensemble`` takes rep 0 alone for arch ``menet``).

Outputs: the sealed format of ``push_io`` (C3) under results/dev_lk_push/runs/<tag>/, with arch
``menet``, arm ``none`` and rep 0. inner_fits.csv rows hold the alpha, its index, an at-grid-edge
flag, n_nonzero, the convergence flag, time and GPU peak. A fit that fails (GPU out of memory,
non-finite predictions) gets a row with its status (exit_5, exit_3; amendment 8) and the run goes
on. The run's config_id hashes every setting that changes a fit (``config_settings``).

Modes:
- default: S1-S4 inner fits (kind runs).
- ``--smoke``: time and memory only (kind smoke). One unit (the first fold seed, fold and
  rotation); smoke.csv gets the allowlist columns of ``push_io.SMOKE_COLUMNS``. No prediction and
  no score is written or printed. A PROVISIONAL grid is allowed only here.
- ``--outer-after-f2`` (S5): runs only after F2. It needs results/dev_lk_push/freeze_F2.json
  (push_io's format), ``--fold-models`` (winners.csv, or another file frozen at F2), the frozen
  code by the S5 commit rule with a clean tree, and the freeze file, registry.csv and the
  --fold-models file tracked in git (``f2_gate``). Rotation 0 only.
  The shared samples stay out of tr and va (Q1, ``push_rotations.S5_DROP_SHARED``, the switch
  train_gnn reads too; config.json records it), so each S5 fit is the inner rotation-0 fit; it
  also predicts the outer test fold (outer_s<S>_f<F>.csv.gz). No metric.

Configs come from the grid (``--grid``, push_grid.py's enet.csv, checked against its manifest),
from ``--models`` (``menet@k=...,l1_ratio=...,max_iter=...,n_alphas=...``), or from
``--fold-models`` (rows fold_seed, fold, model; only menet rows are used).

``--gpu-mem-fraction`` caps PyTorch's GPU memory (amendment 9), so an over-size config fails fast
with exit_5 instead of spilling into system RAM.

Run from the repo root::

    python src/matched_enet.py --fold-seeds 0 1 --folds 0 1 2 3 4 --rotations 0 1 2 \\
        --grid results/dev_lk_push/grids/enet.csv --family enet --stage S1 --out-tag _lk_s1_enet
    python src/matched_enet.py --smoke --grid results/dev_lk_push/grids/enet.csv \\
        --out-tag _lk_smoke_enet
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import push_grid
import push_io
import push_rotations
from baseline_elasticnet import nested_feature_stats, prepare_design, top_k
from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, AGENT_DIR, RESULTS_DIR, default_device
from data import donor_ids, horvath_inverse, horvath_transform, study_groups
from enet_gpu import enet_path_multi
from push_rotations import ROTATIONS, drop_mask, hold_groups, outer_split, rotation_rows, s5_drop
from push_shared import DEFAULT_LIST, load_shared_ids, sha256_file
from train_gnn import EXIT_NON_FINITE, EXIT_TRAIN_OOM, alpha_path, gpu_peak
from train_gnn import cohort_halves as nn_cohort_halves

ARCH, ARM, FAMILY, REP = "menet", "none", "enet", 0
GRID_KNOBS = push_grid.ENET_KNOBS          # ("k", "l1_ratio", "max_iter", "n_alphas"), each per config
PROTOCOL = "lso"                            # push runs are leave-study-out only
TOL = 1e-4                                  # duality-gap tolerance, as train_gnn.fit_enet
ALPHA_RULES = ("mae", "mse")
ALPHA_RULE = "mae"     # amendment 11: pooled va MAE in years; "mse" = fit_enet's va MSE (transformed age)
STAGES = ("S1", "S2", "S3", "S4", "S5", "smoke")
FOLD_MODEL_COLUMNS = ("fold_seed", "fold", "model")
# The freeze file's format and the S5 commit rule are push_io's (read_freeze, check_s5_code).
STATUS_OF = {EXIT_TRAIN_OOM: "exit_5", EXIT_NON_FINITE: "exit_3"}


class NonFinitePrediction(FloatingPointError):
    """A fit gave a non-finite prediction (recorded as exit_3; the run goes on)."""


# ---------------------------------------------------------------------------------------------
# Configs


def canonical_model(settings: dict) -> str:
    """The grid's name of a config: 'menet@k=1000,l1_ratio=0.1,max_iter=2000,n_alphas=40'."""
    cfg = push_grid.Config(FAMILY, ARCH, False, "none", {key: settings[key] for key in GRID_KNOBS})
    return push_grid.model_name(cfg)


def parse_menet(model: str) -> dict:
    """The settings of a ``menet@...`` name, typed and checked (every grid knob, nothing else)."""
    base, _, spec = str(model).partition("@")
    if base != ARCH:
        raise ValueError(f"{model}: matched_enet fits only {ARCH}@k=...,l1_ratio=...,max_iter=...,n_alphas=...")
    try:
        settings = push_grid.parse_settings(model)
    except (KeyError, ValueError) as e:
        raise ValueError(f"{model}: cannot read its settings ({e})") from None
    if set(settings) != set(GRID_KNOBS):
        raise ValueError(f"{model}: needs exactly the settings {GRID_KNOBS}, has {sorted(settings)}")
    if not (settings["k"] >= 1 and 0.0 < settings["l1_ratio"] <= 1.0 and settings["max_iter"] >= 1
            and settings["n_alphas"] >= 1):
        raise ValueError(f"{model}: k, max_iter and n_alphas must be >= 1 and 0 < l1_ratio <= 1")
    return {key: settings[key] for key in GRID_KNOBS}


def config_settings(settings: dict, args) -> dict:
    """The resolved settings that define one config, for ``push_io.config_id``.

    The grid knobs, plus every run-level value that changes the fit: the missing-value cap of
    the screen, the solver tolerance and the alpha rule. Labels and the plan (stage, fold seeds,
    rotations, --out-tag ...) and memory settings are left out, so the S5 refit of a config has
    the config_id of its S1 fit.
    """
    knobs = {**{key: settings[key] for key in GRID_KNOBS}, "max_missing": float(args.max_missing), "tol": TOL,
             "alpha_rule": ALPHA_RULE}
    return push_io.resolved_settings(knobs, arch=ARCH, residual=False, shared_sha256=args.shared_sha256)


def read_grid(path: Path, allow_provisional: bool) -> list[str]:
    """Model names of an enet grid file, checked against its manifest (``push_grid.load_grid``).

    A PROVISIONAL grid (before F1b) is refused unless ``allow_provisional`` (smoke runs), and so is
    a grid file that its folder's manifest.json does not list or that is missing.
    """
    path = Path(path)
    try:
        grid = push_grid.load_grid(path.stem, path.parent, allow_provisional=allow_provisional)
    except (RuntimeError, KeyError, OSError, ValueError) as e:
        raise SystemExit(f"--grid {path}: {e}") from None
    bad = grid[(grid.family != FAMILY) | (grid.arch != ARCH)]
    if len(bad):
        raise SystemExit(f"--grid {path}: rows {bad.model.tolist()[:3]} are not matched ElasticNet configs "
                         f"(family {FAMILY}, arch {ARCH})")
    return grid.model.tolist()


def read_fold_models(path: Path) -> pd.DataFrame:
    """The menet rows of a fold-models file (columns fold_seed, fold, model; optional config_id)."""
    F = pd.read_csv(path, dtype={"model": str, "config_id": str})
    missing = [c for c in FOLD_MODEL_COLUMNS if c not in F.columns]
    if missing:
        raise SystemExit(f"--fold-models {path}: missing columns {missing}")
    F = F[F.model.str.partition("@")[0] == ARCH].copy()
    if F.empty:
        raise SystemExit(f"--fold-models {path}: no {ARCH} rows")
    F["fold_seed"], F["fold"] = F.fold_seed.astype(int), F.fold.astype(int)
    return F.reset_index(drop=True)


def load_configs(args) -> list[dict]:
    """The run's configs: model (canonical name), settings, resolved settings, config_id and units.

    ``units`` is None (every unit of the run) or, with --fold-models, the (fold seed, fold) pairs
    the config is listed for, among the run's fold seeds and folds. A ``config_id`` given in
    --fold-models must be the one this run computes; an S5 run (--outer-after-f2) needs it in
    every menet row, so its refit is checked to be the config chosen at F2 (the same settings,
    shared list and screen), as in train_gnn's ``push_plan``.
    """
    def checked(name) -> dict:
        """parse_menet, with a refusal instead of a ValueError."""
        try:
            return parse_menet(name)
        except ValueError as e:
            raise SystemExit(str(e)) from None

    units_of = None
    if args.fold_models is not None:
        units_of = {}                                   # canonical model name -> [(fold seed, fold), ...]
        for row in read_fold_models(args.fold_models).to_dict("records"):
            settings = checked(row["model"])
            name, unit = canonical_model(settings), (int(row["fold_seed"]), int(row["fold"]))
            if unit in units_of.setdefault(name, []):
                raise SystemExit(f"--fold-models: {name} is listed twice for fold seed {unit[0]} fold {unit[1]}")
            units_of[name].append(unit)
            given = row.get("config_id")
            named = isinstance(given, str) and bool(given)
            if getattr(args, "outer_after_f2", False) and not named:
                raise SystemExit(f"--fold-models: {name} needs its frozen config_id in every row of an "
                                 "--outer-after-f2 run, so the S5 refit is checked to be the config chosen at F2")
            if named and given != push_io.config_id(config_settings(settings, args)):
                raise SystemExit(f"--fold-models: {name} has config_id {given}, but this run gives it another one "
                                 "(other settings, shared list or code)")
        names = list(units_of)
    elif args.grid is not None:
        names = read_grid(args.grid, allow_provisional=args.smoke)
    else:
        names = list(args.models)
    configs, seen = [], set()
    for name in names:
        settings = checked(name)
        model = canonical_model(settings)
        if model in seen:
            raise SystemExit(f"{model} is listed twice")
        seen.add(model)
        units = None
        if units_of is not None:
            units = sorted(u for u in set(units_of[model]) if u[0] in args.fold_seeds and u[1] in args.folds)
            if not units:
                continue
        resolved = config_settings(settings, args)
        configs.append({"model": model, "settings": settings, "resolved": resolved,
                        "config_id": push_io.config_id(resolved), "units": units})
    if not configs:
        raise SystemExit("no matched ElasticNet config to fit in the requested fold seeds and folds")
    return configs


# ---------------------------------------------------------------------------------------------
# One fit


def screen(X, tr, y_tr, ks, max_missing: float, device) -> tuple[dict, np.ndarray]:
    """CpGs per k from the tr rows only, as train_gnn.prepare_fold: ({k: cols}, fill values).

    One pass over X (``nested_feature_stats`` with two halves of tr) gives every k.
    """
    miss, mean, corr = nested_feature_stats(X, tr, y_tr, np.arange(len(tr)) % 2, device=device)
    return {k: top_k(miss[-1], corr[-1], k, max_missing) for k in ks}, mean


def design(X, rows_fit, cols, fill, device, *others):
    """Standardized float32 designs: ``rows_fit`` (it gives the scaling values), then ``others``."""
    A, c, s = prepare_design(X, rows_fit, cols, fill[cols], device=device)
    return (A.float(),) + tuple(prepare_design(X, rows, cols, fill[cols], c, s, device=device)[0].float()
                                for rows in others)


def solve_path(A_tr: torch.Tensor, y_tr: np.ndarray, l1_ratio: float, n_alphas: int, max_iter: int,
               tol: float = TOL) -> dict:
    """The ElasticNet path on the tr rows only: alphas (largest first), coefs, intercepts and the
    solver's iterations, gaps and convergence flags."""
    alphas = alpha_path(A_tr, y_tr, l1_ratio, n_alphas)
    y = torch.as_tensor(y_tr, dtype=torch.float32, device=A_tr.device)
    mask = torch.ones(len(y_tr), 1, dtype=torch.float32, device=A_tr.device)
    coefs, icepts, iters, gaps, conv = enet_path_multi(A_tr, y, mask, alphas, l1_ratio, tol, max_iter)
    return {"alphas": alphas, "coefs": coefs[0], "icepts": icepts[0], "iters": iters[:, 0], "gaps": gaps[:, 0],
            "converged": conv[:, 0]}


def selection_loss(pred_t: torch.Tensor, y_t: torch.Tensor, pred_y: np.ndarray, age: np.ndarray, rule: str,
                   rows=None) -> np.ndarray:
    """The selection loss of every alpha on the va rows ``rows`` (default all); lower is better.

    ``mae``: pooled MAE in years (amendment 11). ``mse``: MSE in transformed age, computed as in
    train_gnn.fit_enet. Non-finite values become +inf, so they are never chosen.
    """
    if rule == "mae":
        rows = slice(None) if rows is None else rows
        loss = np.abs(pred_y[rows] - age[rows, None]).mean(axis=0)
    elif rule == "mse":
        idx = slice(None) if rows is None else torch.as_tensor(np.asarray(rows), device=pred_t.device)
        loss = ((pred_t[idx] - y_t[idx, None]) ** 2).mean(dim=0).cpu().numpy()
    else:
        raise ValueError(f"alpha rule {rule!r}: choose from {ALPHA_RULES}")
    return np.where(np.isfinite(loss), loss, np.inf)


def pick(loss: np.ndarray) -> int:
    """The index of the lowest loss; ties go to the first (the larger alpha)."""
    return int(np.argmin(loss))


def cohort_halves(cohorts) -> np.ndarray | None:
    """Half (0 or 1) of each va row, by whole cohorts; None with fewer than 2 cohorts.

    The networks' halves (``train_gnn.cohort_halves``: cohorts by size, largest first, dealt to
    half 0 and half 1 in turn), so the matched ElasticNet, the MLP and the GNN get the same halves
    of the same va rows (amendment 11: the same rule and metric).
    """
    cohorts = np.asarray(cohorts).astype(str)
    if len(np.unique(cohorts)) < 2:
        return None
    return nn_cohort_halves(cohorts)


def xsel_cohort_mae(pred_t, y_t, pred_y: np.ndarray, age: np.ndarray, cohorts, rule: str) -> float:
    """``val_mae_cohort_xsel`` (amendment 11): alpha chosen on one half of the va cohorts, scored on
    the other half, then swapped.

    Returns the mean over all va cohorts of each cohort's MAE (years) at the alpha chosen on the
    half it is not in; NaN with fewer than 2 va cohorts. ``pred_y`` [n_va, n_alphas] holds the va
    predictions of every alpha in years (``pred_t`` the same in transformed age).
    """
    half = cohort_halves(cohorts)
    if half is None:
        return float("nan")
    cohorts = np.asarray(cohorts).astype(str)
    per_cohort = []
    for h in (0, 1):
        chosen = pick(selection_loss(pred_t, y_t, pred_y, age, rule, np.flatnonzero(half == h)))
        other = np.flatnonzero(half != h)
        err = np.abs(pred_y[other, chosen] - age[other])
        per_cohort += pd.Series(err).groupby(cohorts[other]).mean().tolist()
    return float(np.mean(per_cohort))


def fit_config(A_tr, y_tr, A_va, age_va, cohorts_va, settings: dict,
               rule: str | None = None) -> tuple[dict, np.ndarray]:
    """One matched ElasticNet fit on the tr rows; alpha chosen on the va rows.

    Returns (fit, va predictions in years). ``fit`` holds the chosen coefficients (``coef``,
    ``intercept``) and the info columns of inner_fits.csv. Raises NonFinitePrediction when the
    chosen alpha's va predictions are not finite.
    """
    rule = ALPHA_RULE if rule is None else rule
    t0 = time.time()
    path = solve_path(A_tr, y_tr, settings["l1_ratio"], settings["n_alphas"], settings["max_iter"])
    pred_t = A_va @ path["coefs"].T + path["icepts"]                  # [n_va, n_alphas], transformed age
    pred_y = horvath_inverse(pred_t.cpu().numpy(), ADULT_AGE)          # the same in years
    y_t = torch.as_tensor(horvath_transform(age_va, ADULT_AGE), dtype=torch.float32, device=A_va.device)
    best = pick(selection_loss(pred_t, y_t, pred_y, age_va, rule))
    pred = pred_y[:, best]
    if not np.isfinite(pred).all():
        raise NonFinitePrediction(f"non-finite va predictions at alpha index {best}")
    w = path["coefs"][best]
    info = {"alpha": float(path["alphas"][best]), "alpha_index": best,
            "at_grid_edge": bool(best in (0, len(path["alphas"]) - 1)), "converged": bool(path["converged"][best]),
            "n_nonzero": int((w != 0).sum()), "n_iter": int(path["iters"][best]),
            "rel_gap": float(path["gaps"][best]), "n_path_not_converged": int((~path["converged"]).sum()),
            "val_mae_cohort_xsel": xsel_cohort_mae(pred_t, y_t, pred_y, age_va, cohorts_va, rule),
            "time_s": round(time.time() - t0, 2)}
    return {"coef": w, "intercept": path["icepts"][best], "info": info}, pred


def predict_years(A: torch.Tensor, fit: dict) -> np.ndarray:
    """Predictions in years of a fit's chosen model on a design."""
    return horvath_inverse((A @ fit["coef"] + fit["intercept"]).cpu().numpy(), ADULT_AGE)


# ---------------------------------------------------------------------------------------------
# Memory and failures


def apply_gpu_mem_fraction(args) -> bool:
    """Cap PyTorch's caching allocator at ``--gpu-mem-fraction`` of the card (amendment 9).

    Returns True when a cap was set (a CUDA device and a fraction above 0).
    """
    if args.gpu_mem_fraction and str(args.device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
        return True
    return False


def reset_gpu_peak(device) -> None:
    """Start a new GPU peak-memory window (nothing on the CPU)."""
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def free_memory(device) -> None:
    """Release what a failed fit left: Python garbage, then PyTorch's cached GPU blocks."""
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def failure_code(e: BaseException) -> int | None:
    """The exit code of a per-fit failure (5: GPU out of memory, 3: non-finite), or None."""
    if isinstance(e, torch.OutOfMemoryError):
        return EXIT_TRAIN_OOM
    if isinstance(e, FloatingPointError):
        return EXIT_NON_FINITE
    return None


def ram_peak_gb() -> float:
    """Peak memory of this process in GB: the peak working set on Windows, else the largest RSS."""
    import psutil

    peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    if peak is not None:
        return round(peak / 1e9, 3)
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss          # kB on Linux, bytes on macOS
    return round(rss / (1e9 if sys.platform == "darwin" else 1e6), 3)


# ---------------------------------------------------------------------------------------------
# The S5 gate


def git_tracked(paths) -> list[bool]:
    """For each path, whether git tracks it in this clone (a test seam, like push_io.git_state)."""
    out = []
    for p in paths:
        r = subprocess.run(["git", "-C", str(AGENT_DIR), "ls-files", "--error-unmatch", "--", str(p)],
                           capture_output=True)
        out.append(r.returncode == 0)
    return out


def f2_gate(fold_models) -> dict:
    """Stop unless an S5 run (--outer-after-f2) may start; returns the freeze file's content.

    Needed: results/dev_lk_push/freeze_F2.json in push_io's format with every file it hashes
    unchanged (``push_io.read_freeze``); code that passes the S5 commit rule
    (``push_io.check_s5_code``: the frozen commit, or a later one that changes only push outputs,
    logs and documents) with a clean tree; a --fold-models file frozen at F2 (winners.csv or
    another file of the freeze file's ``fold_models``); the freeze file, registry.csv and the
    --fold-models file tracked in git.
    """
    path = push_io.freeze_path()
    if not path.exists():
        raise SystemExit(f"--outer-after-f2 runs only after F2: {path} does not exist")
    if fold_models is None:
        raise SystemExit("--outer-after-f2 needs --fold-models (the frozen winners.csv)")
    freeze = push_io.read_freeze()
    state = push_io.git_state()
    try:
        push_io.check_s5_code(freeze["commit"], state["commit"])
    except SystemExit as e:
        raise SystemExit(f"--outer-after-f2: the code is not the frozen code ({e})") from None
    if not state["clean"]:
        raise SystemExit("--outer-after-f2: the working tree has uncommitted changes; run from the frozen commit")
    push_io.check_frozen_fold_models(freeze, fold_models)
    registry = push_io.registry_path()
    if not all(git_tracked([path, registry, Path(fold_models)])):
        raise SystemExit(f"--outer-after-f2: {path.name}, {registry.name} and the --fold-models file must be "
                         "committed before S5")
    return freeze


# ---------------------------------------------------------------------------------------------
# Runs


def unit_line(s: int, f: int, r: int, model: str) -> str:
    """'s0 f1 r2 rep0 <model>': the start of every per-fit line."""
    return f"s{s} f{f} r{r} rep{REP} {model}"


def sealed_ages(age, folds, s: int, f: int, drop) -> np.ndarray:
    """A copy of the ages in which the outer test fold of (s, f) and the dropped shared samples
    are NaN: the only ages ``run_unit`` gets (critique 23)."""
    out = np.asarray(age, dtype=np.float64).copy()
    out[outer_split(folds[f"{PROTOCOL}_s{s}"].to_numpy(), f)[1]] = np.nan   # no outer-test age is passed on
    out[np.asarray(drop, dtype=bool)] = np.nan                             # nor a dropped shared sample's
    return out


def run_unit(X, meta, age_sealed, cohorts, donors, folds, drop, s: int, f: int, r: int, configs: list[dict], args,
             writer=None, done=frozenset(), smoke: SmokeLog | None = None) -> None:
    """Fit every config of one unit (fold seed s, outer fold f, rotation r) and write each fit.

    ``meta``: the DatasetID and Platform of each sample (indexed by SampleID), without ages.
    ``age_sealed``: the ages of :func:`sealed_ages` for (s, f), NaN on the outer test fold and
    on the shared rows ``drop`` (no drop in S5 when ``push_rotations.S5_DROP_SHARED`` is off).
    ``configs``: the configs planned at (s, f); fits in ``done`` are skipped. The outer test rows
    ``te`` never reach a reader before F2: only the tr and va rows are read from X. With a writer
    of kind outer (S5), the te rows are predicted after the fit, never scored. With ``smoke``
    (smoke mode), each fit adds a time and memory row to smoke.csv and nothing else is written.
    The GPU peak of a fit is the peak since the start of its unit (screen, designs and fits so
    far): the memory the unit needs. A failed step frees memory after its ``except`` block, when
    the traceback no longer holds the step's tensors.
    """
    outer = writer is not None and writer.kind == "outer"
    tr_all, te = outer_split(folds[f"{PROTOCOL}_s{s}"].to_numpy(), f)
    if not np.isnan(age_sealed[te]).all():
        raise push_io.SealedError(f"unit s{s} f{f} r{r}: outer-test ages reached run_unit")
    hold = hold_groups(PROTOCOL, cohorts, donors, tr_all, s, f)
    tr, va = rotation_rows(tr_all, hold, r, drop, cohorts=cohorts)
    ids, te_ids = meta.index, meta.index[te]
    push_io.assert_no_outer_test_rows(ids[np.concatenate([tr, va])], te_ids)
    if not (np.isfinite(age_sealed[tr]).all() and np.isfinite(age_sealed[va]).all()):
        raise push_io.SealedError(f"unit s{s} f{f} r{r}: a tr or va row is an outer-test or shared row")
    todo = [c for c in configs if (s, f, r, REP, c["config_id"], ARM) not in done]
    if not todo:
        return
    if writer is not None:
        writer.write_rows(s, f, r, push_io.rows_frame(meta.assign(Age=age_sealed), cohorts, va), te_ids=te_ids)
    dev = args.device
    reset_gpu_peak(dev)
    t0 = time.time()
    y_tr = horvath_transform(age_sealed[tr], ADULT_AGE)
    age_va, cohorts_va = age_sealed[va], np.asarray(cohorts)[va]
    ks = sorted({c["settings"]["k"] for c in todo})
    failed = None                                                 # (exit code, error name) of a failed step
    try:
        cols_of, fill = screen(X, tr, y_tr, ks, args.max_missing, dev)
    except Exception as e:                                        # the screen of the unit failed
        code = failure_code(e)
        if code is None:
            raise
        failed = (code, type(e).__name__)
    if failed is not None:
        free_memory(dev)
        for c in todo:
            record_failure(writer, smoke, s, f, r, c, *failed, len(tr), {})
        return
    screen_s = time.time() - t0
    for k in ks:
        group = [c for c in todo if c["settings"]["k"] == k]
        t1, cols = time.time(), cols_of[k]
        try:
            A = design(X, tr, cols, fill, dev, va, *([te] if outer else []))
        except Exception as e:
            code = failure_code(e)
            if code is None:
                raise
            failed = (code, type(e).__name__)
        if failed is not None:
            free_memory(dev)
            for c in group:
                record_failure(writer, smoke, s, f, r, c, *failed, len(tr), {"k": len(cols)})
            failed = None
            continue
        A_tr, A_va = A[0], A[1]
        prep_s = screen_s / len(ks) + (time.time() - t1)          # this k's share of the unit preparation
        cost = {"k": len(cols), "prep_s": round(prep_s, 2), "models_sharing_prep": len(group)}
        for c in group:
            try:
                fit, pred = fit_config(A_tr, y_tr, A_va, age_va, cohorts_va, c["settings"])
                outer_pred = None
                if outer:                                         # S5 only (after F2): predicted, never scored
                    outer_pred = pd.Series(predict_years(A[2], fit), index=te_ids)
                    if not np.isfinite(outer_pred.to_numpy()).all():
                        raise NonFinitePrediction("non-finite outer predictions")
            except Exception as e:
                code = failure_code(e)
                if code is None:
                    raise
                failed = (code, type(e).__name__)
            if failed is not None:
                free_memory(dev)
                record_failure(writer, smoke, s, f, r, c, *failed, len(tr), cost)
                failed = None
                continue
            info = {"n_train": len(tr), **cost, **fit["info"], **gpu_peak(dev)}
            if smoke is not None:
                smoke.add(s, f, r, smoke_row(c, info, exit_code=0))
                continue
            row = writer.write_fit(s, f, r, REP, c["config_id"], ARM, pred=pred, info=info, outer_pred=outer_pred)
            print(fit_line(s, f, r, c["model"], row, outer), flush=True)
        del A, A_tr, A_va


def record_failure(writer, smoke: SmokeLog | None, s, f, r, c: dict, code: int, error: str, n_train: int,
                   cost: dict) -> None:
    """Write the status row of a failed fit (amendment 8), or its smoke row, and say so.

    ``error`` is the name of the exception's class (the exception itself is not kept, so the
    failed step's tensors can be freed).
    """
    status = STATUS_OF[code]
    if smoke is not None:
        smoke.add(s, f, r, smoke_row(c, {**cost}, exit_code=code))
        return
    info = {"n_train": n_train, **cost, "error": error}
    writer.write_fit(s, f, r, REP, c["config_id"], ARM, status=status, info=info)
    print(f"{unit_line(s, f, r, c['model'])} failed ({status}: {error}), recorded; going on", flush=True)


def fit_line(s, f, r, model: str, row: dict, outer: bool) -> str:
    """The per-fit line: inner va MAE (S1-S4 only), alpha index, time and GPU peak."""
    alpha = f"alpha {row['alpha_index']}"
    cost = f"{row['time_s']:.0f} s, {row['gpu_peak_reserved_gb']:.1f} GB"
    if outer:                                                     # S5: no score at all on the console
        return f"{unit_line(s, f, r, model)} done, {alpha}, {cost}"
    return (f"{unit_line(s, f, r, model)} inner MAE {row['val_mae_pooled']:.2f} (cohort-mean "
            f"{row['val_mae_cohort']:.2f}), {alpha}, {cost}")


def smoke_row(c: dict, info: dict, exit_code: int) -> dict:
    """One smoke.csv row: time and memory only (``push_io.SMOKE_COLUMNS``)."""
    row = {"model": c["model"], "arch": ARCH, "k": info.get("k"), "prep_s": info.get("prep_s"),
           "time_s": info.get("time_s"), "gpu_peak_alloc_gb": info.get("gpu_peak_alloc_gb"),
           "gpu_peak_reserved_gb": info.get("gpu_peak_reserved_gb"), "ram_peak_gb": ram_peak_gb(),
           "exit_code": int(exit_code), "config_id": c["config_id"], "arm": ARM}
    return {k: v for k, v in row.items() if v is not None}


def smoke_line(s, f, r, row: dict) -> str:
    """The console line of a smoke fit: the smoke.csv columns, nothing else."""
    return f"smoke {unit_line(s, f, r, row['model'])} " + ", ".join(
        f"{k} {row[k]}" for k in ("k", "prep_s", "time_s", "gpu_peak_reserved_gb", "ram_peak_gb", "exit_code")
        if k in row)


class SmokeLog:
    """The rows of a smoke run. smoke.csv is rewritten after every fit (``push_io.write_smoke``),
    so a crash keeps the rows of the fits that finished."""

    def __init__(self, out):
        self.out, self.rows = Path(out), []

    def add(self, s, f, r, row: dict) -> None:
        """Keep one smoke row, write smoke.csv with every row so far, and print the row."""
        self.rows.append(row)
        push_io.write_smoke(self.out, self.rows)
        print(smoke_line(s, f, r, row), flush=True)


def plan_units(args) -> list[tuple[int, int, int]]:
    """The units of the run, in visiting order: fold seeds, then folds, then rotations."""
    return [(s, f, r) for s in args.fold_seeds for f in args.folds for r in args.rotations]


def build_parser() -> argparse.ArgumentParser:
    """The command-line arguments (tests read their defaults from here)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold-seeds", nargs="+", type=int, default=[0, 1], help="outer fold seeds (lso_s<S>)")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4], help="outer folds")
    ap.add_argument("--rotations", nargs="+", type=int, default=None,
                    help="inner rotations (default 0 1 2; S5: 0 only)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--grid", type=Path, help="push_grid.py's enet grid (results/dev_lk_push/grids/enet.csv)")
    src.add_argument("--models", nargs="+", help="menet@k=...,l1_ratio=...,max_iter=...,n_alphas=... names")
    src.add_argument("--fold-models", type=Path,
                     help="CSV with fold_seed, fold, model (S5: the frozen winners.csv); only menet rows are fit")
    ap.add_argument("--family", default=FAMILY, help=f"config family; only {FAMILY!r}")
    ap.add_argument("--stage", default=None, choices=STAGES, help="push stage (default: smoke or S5 by mode)")
    ap.add_argument("--out-tag", required=True, help="_<initials>_<topic>; output results/dev_lk_push/<kind>/<tag>/")
    ap.add_argument("--shared-ids", type=Path, default=DEFAULT_LIST,
                    help="the shared-sample list (push_shared.py), dropped from every tr and va")
    ap.add_argument("--max-missing", type=float, default=0.10, help="largest missing fraction of a screened CpG")
    ap.add_argument("--device", default=default_device(),
                    help="'cuda' or 'cpu' (default: cuda if PyTorch sees an NVIDIA GPU, else cpu)")
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.0,
                    help="cap PyTorch's GPU memory at this fraction of the card (0 = no cap; amendment 9)")
    ap.add_argument("--smoke", action="store_true", help="time and memory only, on one unit (smoke.csv)")
    ap.add_argument("--outer-after-f2", action="store_true",
                    help="S5 after F2: rotation-0 refits that also predict the outer test fold (no metric)")
    ap.add_argument("--resume", action="store_true", help="continue a stopped run (same args and commit)")
    return ap


def check_args(args) -> str:
    """Stop (SystemExit) on any flag a sealed run does not allow, before any data is loaded.

    Fills the derived defaults (rotations, stage). Returns the output kind (runs, smoke, outer).
    """
    push_io.check_tag(args.out_tag)
    if args.family != FAMILY:
        raise SystemExit(f"--family {args.family!r}: matched_enet fits the {FAMILY!r} family only")
    if args.smoke and args.outer_after_f2:
        raise SystemExit("--smoke and --outer-after-f2 exclude each other")
    if args.smoke and args.resume:
        raise SystemExit("--smoke has no --resume: run the short smoke test again under a new --out-tag")
    kind = "smoke" if args.smoke else "outer" if args.outer_after_f2 else "runs"
    if args.rotations is None:
        args.rotations = [0] if kind == "outer" else list(ROTATIONS)
    if kind == "outer" and args.rotations != [0]:
        raise SystemExit("--outer-after-f2 refits rotation 0 only")
    for name in ("fold_seeds", "folds", "rotations"):
        values = getattr(args, name)
        if len(set(values)) != len(values) or min(values) < 0:
            raise SystemExit(f"--{name.replace('_', '-')} {values}: non-negative values, each once")
    if not set(args.rotations) <= set(ROTATIONS):
        raise SystemExit(f"--rotations {args.rotations}: choose from {ROTATIONS} (groups 3-5 are never validation)")
    want = {"smoke": "smoke", "outer": "S5"}.get(kind)
    if args.stage is None:
        if want is None:
            raise SystemExit("--stage is required (S1-S4)")
        args.stage = want
    if (args.stage in ("smoke", "S5") or want is not None) and args.stage != want:
        raise SystemExit(f"--stage {args.stage} does not fit this mode ({kind})")
    if not 0.0 <= args.gpu_mem_fraction <= 1.0:
        raise SystemExit("--gpu-mem-fraction must be in [0, 1]")
    if not 0.0 <= args.max_missing <= 1.0:
        raise SystemExit("--max-missing must be in [0, 1]")
    return kind


def main(argv: list[str] | None = None) -> None:
    """Fit the matched ElasticNet configs on every unit of the run (see the module docstring)."""
    args = build_parser().parse_args(argv)
    kind = check_args(args)
    if kind == "outer":
        f2_gate(args.fold_models)                       # before any data is loaded
    shared = load_shared_ids(args.shared_ids)
    args.shared_sha256 = sha256_file(args.shared_ids)
    configs = load_configs(args)
    units = plan_units(args)
    if kind == "smoke":
        units = units[:1]
    out = push_io.run_dir(kind, args.out_tag)
    run_args = {k: v for k, v in vars(args).items() if k != "shared_sha256"}
    cfg = push_io.start_run(out, run_args, resume=args.resume, shared_sha256=args.shared_sha256)
    if kind == "outer":                                 # the S5 shared drop, as train_gnn records it
        cfg["s5_drop_shared"] = bool(push_rotations.S5_DROP_SHARED)
        push_io.atomic_write(out / "config.json", (json.dumps(cfg, indent=2) + "\n").encode())
    capped = apply_gpu_mem_fraction(args)

    t0 = time.time()
    X, cpg_names, samples = load_common_matrix(mmap=True)
    # read-only memmap wrapped by torch.from_numpy inside the readers: we never write to X
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    if list(folds.index) != list(samples.index):
        raise SystemExit("outer folds and matrix rows differ")
    drop = drop_mask(samples.index, shared)
    if kind == "outer":
        drop = s5_drop(drop)                            # Q1: push_rotations.S5_DROP_SHARED
    meta = samples[["DatasetID", "Platform"]].copy()    # run_unit gets ages only as a sealed copy
    age = samples["Age"].to_numpy(dtype=np.float64)
    print(f"matched_enet: mapped X {tuple(X.shape)} (CPU; compute on {args.device}"
          f"{f', GPU memory cap {args.gpu_mem_fraction:g}' if capped else ''}) in {time.time() - t0:.0f}s; "
          f"{len(configs)} configs, {len(units)} units, {int(drop.sum())} shared samples left out -> "
          f"results/dev_lk_push/{kind}/{out.name}", flush=True)

    writer, done, smoke = None, frozenset(), None
    if kind == "smoke":
        smoke = SmokeLog(out)
    else:
        writer = push_io.InnerWriter(out)
        all_units = sorted({(s, f) for s, f, _ in units})
        writer.set_configs([{"model": c["model"], "arm": ARM, "resolved": c["resolved"], "family": FAMILY,
                             "fold_units": c["units"] if c["units"] is not None else all_units,
                             "rotations": args.rotations, "reps": [REP]} for c in configs])
        done = frozenset(push_io.done_keys(out)) if args.resume else frozenset()
        if done:
            print(f"resume: {len(done)} fits already done", flush=True)
    for s, f, r in units:
        here = [c for c in configs if c["units"] is None or (s, f) in c["units"]]
        if here:
            run_unit(X, meta, sealed_ages(age, folds, s, f, drop), cohorts, donors, folds, drop, s, f, r, here, args,
                     writer=writer, done=done, smoke=smoke)
        free_memory(args.device)
    push_io.finish_run(out)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


def run_cli() -> None:
    """main() with train_gnn's exit codes for a failure outside the per-fit handling."""
    try:
        main()
    except (torch.OutOfMemoryError, FloatingPointError) as e:
        traceback.print_exc()
        code = failure_code(e)
        print(f"STOPPED (exit {code})", flush=True)
        raise SystemExit(code)


if __name__ == "__main__":
    run_cli()
