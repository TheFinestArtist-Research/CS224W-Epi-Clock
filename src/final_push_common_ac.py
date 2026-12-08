"""Shared, leak-checked primitives for the CS224W final push (Tracks 1-4).

Provides:
- Cohort-disjoint inner-unit preparation with safe 5-rotation support (keeping cohort
  group 1 permanently excluded as the development scoring set, and outer-test rows
  completely unloaded).
- Cohort-grouped closed-form SVD RidgeCV baseline on standardized CpG panels.
- Neural clock fitting with explicit cohort-mean validation MAE selection, separate
  fold/model/graph/rotation seeds, and dual transformed-age + year-scale exports.
- ``SupportSubsetWrapper`` and ``weights_only=True`` bundle save/reload verification.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn

from baseline_elasticnet import prepare_design
from config import ADULT_AGE
from data import horvath_inverse
from gnn_models import GNNClock, MLPClock
from splits import make_folds
from train_gnn import (
    Prep,
    build_parser,
    check_finite,
    gpu_peak,
    graph_seed,
    load_bundle,
    model_seed,
    predict_nn,
    prepare_fold,
)

ROTATION_VAL_GROUPS = (0, 2, 3, 4, 5)
VAL_GROUP_TO_ROT_ID = {0: 0, 2: 1, 3: 2, 4: 3, 5: 4}


def cohort_mean_mae(err: np.ndarray, cohorts: np.ndarray) -> float:
    """Equal-cohort-weight mean absolute error (protocol section 4 scale)."""
    err_arr = np.abs(np.asarray(err, dtype=np.float64))
    _, inv, counts = np.unique(np.asarray(cohorts), return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=err_arr, minlength=len(counts))
    return float(np.mean(sums / counts))


def pooled_mae(err: np.ndarray) -> float:
    """Sample-weighted (pooled) mean absolute error."""
    return float(np.mean(np.abs(np.asarray(err, dtype=np.float64))))


def git_commit(repo_root: Path | None = None) -> str:
    """Return HEAD, with '+dirty' for tracked edits or untracked Python code under src.

    Untracked result folders alone do not affect source provenance. Python source is
    executable code regardless of its filesystem executable permission bit.
    """
    cwd = str(repo_root) if repo_root is not None else None
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        untracked_source = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "-z", "--", ":(top)src/"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        has_untracked_python = any(
            name.endswith(".py") for name in untracked_source.split("\0") if name
        )
        return head + ("+dirty" if dirty or has_untracked_python else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def subset_prep_with_graphs(prep: Prep, idx: np.ndarray, kinds: set[str] | None = None) -> Prep:
    """Restrict ``prep`` to column positions ``idx`` inside ``prep.cols`` with optional graph kinds."""
    idx = np.asarray(idx, dtype=np.int64)
    t = torch.as_tensor(idx, device=prep.A_tr.device, dtype=torch.long)
    return dataclasses.replace(
        prep,
        A_tr=prep.A_tr[:, t],
        A_va=prep.A_va[:, t],
        A_t={k: A[:, t] for k, A in prep.A_t.items()},
        cols=prep.cols[idx],
        fill=prep.fill[idx],
        center=prep.center[t],
        scale=prep.scale[t],
        cpgs=[prep.cpgs[int(j)] for j in idx],
        kinds=set(kinds) if kinds is not None else set(),
        _graphs={} if kinds else {0: {}},
    )


def prepare_inner_unit(
    X: np.ndarray,
    cpg_names: list[str],
    samples: pd.DataFrame,
    cohorts: np.ndarray,
    donors: np.ndarray,
    folds: pd.DataFrame,
    fold_seed: int,
    outer_fold: int,
    val_group: int = 0,
    k: int = 2000,
    device: str | torch.device = "cpu",
    graph_kinds: set[str] | None = None,
) -> tuple[Prep, dict[str, np.ndarray]]:
    """Prepare one inner development unit without ever loading outer-test rows.

    Partition of outer-training cohorts (6 sample-balanced whole-cohort groups):
      - group 1: permanently excluded scoring set ``sc`` across all rotations.
      - ``val_group`` in {0, 2, 3, 4, 5}: inner validation set ``va``.
      - remaining 4 groups in {0, 2, 3, 4, 5} \\ {val_group}: inner fitting set ``fit``.
    """
    if val_group not in VAL_GROUP_TO_ROT_ID:
        raise ValueError(f"val_group must be in {ROTATION_VAL_GROUPS}, got {val_group} (group 1 is scoring)")
    rot_id = VAL_GROUP_TO_ROT_ID[val_group]

    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"lso_s{fold_seed}"].to_numpy()
    tr_all = np.flatnonzero(f != outer_fold)
    te_outer = np.flatnonzero(f == outer_fold)
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * fold_seed + outer_fold)

    sc = tr_all[hold == 1]
    va = tr_all[hold == val_group]
    fit = tr_all[(hold != 1) & (hold != val_group)]

    # Strict row and cohort disjointness checks
    assert len(set(fit) & set(va)) == 0
    assert len(set(fit) & set(sc)) == 0
    assert len(set(va) & set(sc)) == 0
    assert len(set(tr_all) & set(te_outer)) == 0
    assert len(set(cohorts[fit]) & set(cohorts[va])) == 0, "fitting and validation share a cohort"
    assert len(set(cohorts[fit]) & set(cohorts[sc])) == 0, "fitting and scoring share a cohort"
    assert len(set(cohorts[va]) & set(cohorts[sc])) == 0, "validation and scoring share a cohort"

    models_for_kinds = ["enet", "mlp"]
    if graph_kinds:
        for gk in sorted(graph_kinds):
            models_for_kinds.append("gcn" if gk == "comethyl" else f"gcn_{gk}")
    args = build_parser().parse_args(
        ["--models", *models_for_kinds, "--k", str(k), "--device", str(device)]
    )

    targets = {
        "va": lambda cols, fill, c, s, tf=None: prepare_design(
            X, va, cols, fill, c, s, device=device, transform=tf
        )[0].float(),
        "sc": lambda cols, fill, c, s, tf=None: prepare_design(
            X, sc, cols, fill, c, s, device=device, transform=tf
        )[0].float(),
    }
    prep = prepare_fold(
        X,
        cpg_names,
        fit,
        va,
        targets,
        "random",
        cohorts,
        donors,
        age,
        fold_seed,
        outer_fold,
        args,
        rotation=rot_id,
    )
    partitions = {
        "fit": fit,
        "va": va,
        "sc": sc,
        "age_fit": age[fit],
        "age_va": age[va],
        "age_sc": age[sc],
        "cohorts_fit": cohorts[fit],
        "cohorts_va": cohorts[va],
        "cohorts_sc": cohorts[sc],
    }
    return prep, partitions


def fit_ridge_grouped_cv(
    A_tr: torch.Tensor | np.ndarray,
    y_tr: np.ndarray,
    cohorts_tr: np.ndarray,
    donors_tr: np.ndarray | None = None,
    alphas: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[Callable[[torch.Tensor | np.ndarray], np.ndarray], np.ndarray, float, dict]:
    """Closed-form float64 SVD RidgeCV on standardized fitting rows with 5-fold cohort CV."""
    X = A_tr.detach().cpu().numpy().astype(np.float64) if isinstance(A_tr, torch.Tensor) else np.asarray(A_tr, dtype=np.float64)
    y = np.asarray(y_tr, dtype=np.float64)
    if alphas is None:
        alphas = np.geomspace(1.0, 1e5, 20)
    else:
        alphas = np.asarray(alphas, dtype=np.float64)

    uniq_c = np.unique(cohorts_tr)
    n_splits = min(5, len(uniq_c))
    if n_splits >= 2:
        from sklearn.model_selection import GroupKFold

        gkf = GroupKFold(n_splits=n_splits)
        cv_folds = np.empty(len(y), dtype=np.int64)
        for f_idx, (_, va_idx) in enumerate(gkf.split(X, y, groups=cohorts_tr)):
            cv_folds[va_idx] = f_idx
    else:
        cv_folds = np.arange(len(y)) % 5

    mse_sum = np.zeros(len(alphas), dtype=np.float64)
    n_eval = 0
    for f_id in range(int(cv_folds.max()) + 1):
        va_m = cv_folds == f_id
        tr_m = ~va_m
        if not np.any(va_m) or not np.any(tr_m):
            continue
        X_f, y_f = X[tr_m], y[tr_m]
        X_v, y_v = X[va_m], y[va_m]
        xm, ym = X_f.mean(axis=0), float(y_f.mean())
        Xc = X_f - xm
        yc = y_f - ym
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        uty = U.T @ yc
        # [r, n_alphas]
        factors = s[:, None] / (s[:, None] ** 2 + alphas[None, :])
        W = Vt.T @ (factors * uty[:, None])
        preds = (X_v - xm) @ W + ym
        mse_sum += np.sum((preds - y_v[:, None]) ** 2, axis=0)
        n_eval += len(y_v)

    best_idx = int(np.argmin(mse_sum / max(n_eval, 1)))
    best_alpha = float(alphas[best_idx])

    xm, ym = X.mean(axis=0), float(y.mean())
    Xc = X - xm
    yc = y - ym
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    w = Vt.T @ ((s / (s ** 2 + best_alpha)) * (U.T @ yc))
    b = float(ym - xm @ w)

    def predict(A_in: torch.Tensor | np.ndarray) -> np.ndarray:
        M = A_in.detach().cpu().numpy().astype(np.float64) if isinstance(A_in, torch.Tensor) else np.asarray(A_in, dtype=np.float64)
        return M @ w + b

    return predict, w.astype(np.float32), b, {"best_alpha": best_alpha, "best_alpha_index": best_idx}


def fit_nn_cohort_select(
    model: nn.Module,
    graph: tuple[torch.Tensor | None, torch.Tensor | None],
    A_tr: torch.Tensor,
    y_tr: np.ndarray,
    A_va: torch.Tensor,
    age_va: np.ndarray,
    cohorts_va: np.ndarray,
    targets: dict[str, torch.Tensor],
    y_mean: float,
    y_sd: float,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 300,
    patience: int = 30,
    batch: int = 64,
    eval_batch: int = 2048,
    seed: int = 0,
    select_by: str = "cohort",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, torch.Tensor], dict]:
    """Train ``model`` with AdamW and select checkpoint by validation cohort-mean (or pooled) MAE.

    Returns:
        preds_f: {target_name: transformed-age predictions (float64 ndarray)}, including 'va'.
        preds_yr: {target_name: age predictions in years (float64 ndarray)}, including 'va'.
        best_state_cpu: state_dict on CPU for the selected checkpoint.
        info: dict with best_epoch, epochs_run, val_cohort_mae, val_pooled_mae, and peak GPU stats.
    """
    if select_by not in ("cohort", "pooled"):
        raise ValueError(f"select_by must be 'cohort' or 'pooled', got {select_by!r}")
    dev = A_tr.device
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    torch.manual_seed(seed)
    yt = torch.as_tensor((y_tr - y_mean) / y_sd, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def eval_va() -> tuple[float, float]:
        raw_va = predict_nn(model, A_va, graph, eval_batch).cpu().numpy().astype(np.float64)
        f_va = y_mean + raw_va * y_sd
        yr_va = horvath_inverse(f_va, ADULT_AGE)
        err = yr_va - age_va
        return cohort_mean_mae(err, cohorts_va), pooled_mae(err)

    c_mae, p_mae = eval_va()
    best_metric = c_mae if select_by == "cohort" else p_mae
    best_c_mae, best_p_mae = c_mae, p_mae
    best_epoch = -1
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    wait = 0
    n = len(A_tr)
    epochs_run = 0

    for epoch in range(epochs):
        epochs_run = epoch + 1
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            loss = torch.nn.functional.mse_loss(model(A_tr[idx], *graph), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        c_mae, p_mae = eval_va()
        cur = c_mae if select_by == "cohort" else p_mae
        if cur < best_metric - 1e-4:
            best_metric = cur
            best_c_mae, best_p_mae = c_mae, p_mae
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    all_inputs = {"va": A_va, **targets}
    preds_f: dict[str, np.ndarray] = {}
    preds_yr: dict[str, np.ndarray] = {}
    for tname, Amat in all_inputs.items():
        raw = predict_nn(model, Amat, graph, eval_batch).cpu().numpy().astype(np.float64)
        f_pred = y_mean + raw * y_sd
        yr_pred = horvath_inverse(f_pred, ADULT_AGE)
        if not np.all(np.isfinite(yr_pred)):
            raise FloatingPointError(f"Non-finite prediction in target {tname!r}")
        preds_f[tname] = f_pred
        preds_yr[tname] = yr_pred

    info = {
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "val_cohort_mae": round(best_c_mae, 6),
        "val_pooled_mae": round(best_p_mae, 6),
        **gpu_peak(dev),
    }
    return preds_f, preds_yr, best_state, info


class SupportSubsetWrapper(nn.Module):
    """Wraps a support-restricted MLPClock or GNNClock so it accepts full k-CpG design matrices."""

    def __init__(
        self,
        base_model: nn.Module,
        support_idx: torch.Tensor | np.ndarray,
        full_num_cpgs: int,
        num_covariates: int = 0,
    ):
        super().__init__()
        self.base_model = base_model
        self.register_buffer("support_idx", torch.as_tensor(support_idx, dtype=torch.long))
        self.full_num_cpgs = int(full_num_cpgs)
        self.num_covariates = int(num_covariates)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_cpg = x[:, : self.full_num_cpgs][:, self.support_idx]
        if self.num_covariates > 0:
            x_cov = x[:, self.full_num_cpgs : self.full_num_cpgs + self.num_covariates]
            x_sub = torch.cat([x_cpg, x_cov], dim=1)
        else:
            x_sub = x_cpg
        return self.base_model(x_sub, edge_index, edge_type)


def reconstruct_model_from_entry(entry: dict, device: str | torch.device = "cpu") -> tuple[nn.Module, tuple]:
    """Reconstruct a SupportSubsetWrapper (or full-width neural clock) and graph from a bundle entry."""
    arch = entry["arch"]
    n_sub = int(entry["num_sub_cpgs"])
    n_full = int(entry["full_num_cpgs"])
    n_cov = int(entry.get("num_covariates", 0))
    st = entry["settings"]
    if arch == "mlp":
        base = MLPClock(
            n_sub,
            hidden=(int(st.get("mlp_width", 256)), int(st.get("mlp_width2", 64))),
            dropout=float(st.get("dropout", 0.2)),
            num_covariates=n_cov,
        )
        graph = (None, None)
    else:
        base = GNNClock(
            n_sub,
            arch,
            hidden=int(st.get("hidden", 32)),
            num_layers=int(st.get("layers", 2)),
            dropout=float(st.get("dropout", 0.2)),
            heads=int(st.get("heads", 4)),
            num_covariates=n_cov,
        )
        ei = entry["edge_index"].to(device)
        et = entry["edge_type"].to(device) if entry.get("edge_type") is not None else None
        graph = (ei, et)
    wrapper = SupportSubsetWrapper(base, entry["support_idx"], n_full, num_covariates=n_cov)
    wrapper.load_state_dict(entry["state_dict"])
    wrapper.to(device)
    wrapper.eval()
    return wrapper, graph


def verify_bundle_reload(bundle_path: Path, A_check: torch.Tensor, expected_preds_f: dict[str, np.ndarray], atol: float = 1e-5) -> dict:
    """Verify every saved model against independent pre-save predictions.

    Reload uses ``train_gnn.load_bundle`` (weights_only=True). Model names must
    match exactly, and each prediction must be a finite vector with one value per
    check row; neither omitted models nor NumPy broadcasting can pass the gate.
    """
    if (
        isinstance(atol, (bool, np.bool_))
        or not isinstance(atol, (int, float, np.integer, np.floating))
        or not np.isfinite(atol)
        or atol < 0
    ):
        raise ValueError("atol must be a finite, nonnegative real number")
    if not isinstance(A_check, torch.Tensor) or A_check.ndim != 2 or 0 in A_check.shape:
        raise ValueError("A_check must be a nonempty two-dimensional tensor")
    if A_check.is_complex():
        raise ValueError("A_check must be real-valued")
    A_cpu = A_check.detach().cpu().float()
    if not bool(torch.isfinite(A_cpu).all()):
        raise ValueError("A_check must contain only finite values")

    b = load_bundle(bundle_path)
    models = b.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("Bundle must contain a nonempty models dictionary")
    if not isinstance(expected_preds_f, dict):
        raise ValueError("Expected predictions must be a dictionary covering every saved model")
    if any(not isinstance(name, str) for name in (*models, *expected_preds_f)):
        raise ValueError("Saved and expected model names must be strings")
    if set(models) != set(expected_preds_f):
        missing = sorted(set(models) - set(expected_preds_f))
        extra = sorted(set(expected_preds_f) - set(models))
        raise ValueError(f"Model coverage mismatch: missing expectations={missing}; extra expectations={extra}")

    def prediction_vector(values, name: str, source: str) -> np.ndarray:
        arr = np.asarray(values)
        if np.iscomplexobj(arr):
            raise ValueError(f"{source} predictions for {name} must be real-valued")
        arr = np.asarray(arr, dtype=np.float64)
        if arr.shape != (A_cpu.shape[0],):
            raise ValueError(
                f"{source} prediction shape for {name}: {arr.shape}; expected {(A_cpu.shape[0],)}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"{source} predictions for {name} must contain only finite values")
        return arr

    expected = {
        name: prediction_vector(values, name, "Expected")
        for name, values in expected_preds_f.items()
    }
    y_mean = float(b["y_mean"])
    y_sd = float(b["y_sd"])
    if not np.isfinite([y_mean, y_sd]).all():
        raise ValueError("Bundle age normalization must contain only finite values")
    max_diffs: dict[str, float] = {}
    for name, m in models.items():
        if not isinstance(m, dict) or m.get("kind") not in {"linear", "neural"}:
            raise ValueError(f"Unsupported model kind for {name}")
        if m["kind"] == "linear":
            coef = m["coef"].detach().cpu().double().numpy()
            if coef.ndim != 1 or not 0 < len(coef) <= A_cpu.shape[1]:
                raise ValueError(f"Invalid linear coefficient shape for {name}: {coef.shape}")
            icept = float(m["intercept"])
            n_feat = len(coef)
            pred_f = A_cpu[:, :n_feat].double().numpy() @ coef + icept
        else:
            wrapper, graph = reconstruct_model_from_entry(m, device="cpu")
            raw = predict_nn(wrapper, A_cpu, graph, batch=512).cpu().numpy().astype(np.float64)
            pred_f = y_mean + raw * y_sd
        pred_f = prediction_vector(pred_f, name, "Reloaded")
        with np.errstate(over="ignore", invalid="ignore"):
            diff = float(np.max(np.abs(pred_f - expected[name])))
        if not np.isfinite(diff):
            raise AssertionError(f"Bundle reload mismatch for {name}: nonfinite max_abs_diff")
        if diff > atol:
            raise AssertionError(f"Bundle reload mismatch for {name}: max_abs_diff={diff:.3e} > {atol:.3e}")
        max_diffs[name] = diff
    return max_diffs


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write ``df`` to a temporary sibling file and atomically replace ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve .gz compression inference by keeping suffix at the end of tmp name
    if path.name.endswith(".csv.gz"):
        tmp = path.with_name(path.name[: -len(".csv.gz")] + ".tmp.csv.gz")
    else:
        tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomic_write_json(obj: dict, path: Path) -> None:
    """Write ``obj`` as JSON to a temporary sibling file and atomically replace ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def prepare_or_resume_run_dir(out_dir: Path, resume: bool, lock_spec: dict) -> Path:
    """Create ``out_dir/units`` or verify matching ``run_lock.json`` when ``--resume`` is passed."""
    lock_path = out_dir / "run_lock.json"
    if out_dir.exists() and any(out_dir.iterdir()):
        if not resume:
            raise SystemExit(f"{out_dir} already exists and is non-empty; choose a fresh --out-tag or pass --resume")
        if not lock_path.exists():
            raise SystemExit(f"Cannot --resume {out_dir}: missing {lock_path}")
        stored = json.loads(lock_path.read_text(encoding="utf-8"))
        if stored != lock_spec:
            raise SystemExit(f"Cannot --resume {out_dir}: config mismatch!\nstored={stored}\ncurrent={lock_spec}")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(lock_spec, lock_path)
    units_root = out_dir / "units"
    units_root.mkdir(parents=True, exist_ok=True)
    return units_root


def mark_unit_done(unit_dir: Path, meta: dict | None = None) -> None:
    """Atomically write the final DONE marker after all per-unit tables have been replaced."""
    atomic_write_json(meta or {"status": "done"}, unit_dir / "DONE")
