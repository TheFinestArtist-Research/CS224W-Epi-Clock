"""Track 1 (Milestone New Direction 1): Cross-Platform Probe Reconstruction -> Frozen Clocks.

Tests whether graph-based multi-hop feature propagation or a mask-aware GNN imputer rescues
cross-study age prediction of frozen clocks (``mlp_S``, ``enet``, ``blend_50_50``) when
realistic microarray probe blocks are missing (primary endpoint: ``mlp_S`` cohort-mean MAE
under ``gpl8490_27k`` on held-out inner scoring cohorts).

Strict design invariants (incorporating Codex's 2026-12-07 review):
- Outer-test rows are never loaded in inner-LSO mode.
- Clocks (``enet``, ``mlp_S``, ``blend_50_50``) are fit and frozen on unmasked fitting/validation
  rows before any imputer is evaluated.
- Naturally missing entries in raw beta matrices are never treated as observed zeros and never
  included in reconstruction MSE denominators; observed set per sample i is
  ``P_2000 & platform_panel & finite_raw_i``.
- Every imputer clamps observed entries, maps predictions to beta space clipped to [0, 1], and
  re-standardizes with the fitting parameters before clock evaluation.
- Disconnected unknown components under signed-Laplacian diffusion provably return 0.0 (the
  fitting mean).
- Sparse GMRF precision matrices on both real and degree-preserving rewired supports are fit
  with the identical fixed-budget convex Gaussian log-likelihood solver and verified symmetric
  positive definite via Cholesky factorization.
- Neural imputers (``mask_mlp``, ``mask_gnn``, ``mask_gnn_rewired``, ``mask_gnn_er``,
  ``mask_gnn_empty``) share identical log-uniform Bernoulli/block training mask draws (without
  using platform probe IDs in training loss), target loss on genuinely finite artificially
  hidden entries, and select learning rate / early stopping on validation ``gpl8490_27k`` MAE
  (evaluating transfer to held-out studies under a known target platform).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
import warnings

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
import torch
from torch import nn

from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, DATA_DIR, RESULTS_DIR, default_device
from data import donor_ids, horvath_inverse, study_groups
from gene_graph import cpg_gene_map
from final_push_common_ac import (
    atomic_write_csv,
    atomic_write_json,
    cohort_mean_mae,
    fit_nn_cohort_select,
    git_commit,
    mark_unit_done,
    pooled_mae,
    prepare_inner_unit,
    prepare_or_resume_run_dir,
    subset_prep_with_graphs,
)
from gnn_models import MLPClock
from graphs import CorrelationGraph, random_graph_like, rewire_degree_preserving
import kaggle_altumage
import reference_clocks
from train_gnn import graph_seed, model_seed

PRIMARY_MASK = "gpl8490_27k"
GAMMA_GRID = (0.01, 0.1, 1.0)
RIDGE_ALPHA_GRID = (1.0, 10.0, 100.0, 500.0)
NEURAL_IMPUTER_LRS = (1e-3, 3e-4)


def load_gpl8490_probes() -> set[str]:
    """Parse Illumina HumanMethylation27 (GPL8490) probe IDs after the [Assay] header."""
    path = DATA_DIR / "external/graphage_kaggle/cpgsite-info/GPL8490_HumanMethylation27_270596_v.1.2.csv"
    probes: set[str] = set()
    with open(path, encoding="utf-8", errors="replace") as f:
        in_assay = False
        for line in f:
            if line.startswith("[Assay]"):
                in_assay = True
                next(f, None)
                continue
            if in_assay:
                if line.startswith("["):
                    break
                tok = line.split(",", 1)[0].strip()
                if tok.startswith("cg"):
                    probes.add(tok)
    if not probes:
        raise RuntimeError(f"Failed to parse GPL8490 probes from {path}")
    return probes


def load_classical_clock_probes() -> set[str]:
    """Union of CpG probes across HorvathV1, Hannum, PhenoAgeV1, and HorvathV2."""
    union: set[str] = set()
    for _, (csv_name, _) in reference_clocks.CLOCKS.items():
        df_c = reference_clocks.read_wheel_csv(csv_name)
        cpg_col = [
            c
            for c in df_c.columns
            if "cpg" in c.lower() or "probe" in c.lower() or df_c[c].astype(str).str.startswith("cg").any()
        ][0]
        union |= {s for s in df_c[cpg_col].dropna().astype(str) if s.startswith("cg")}
    return union


def build_panel_masks(panel_cpgs: list[str], gmap: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
    """Return deterministic boolean masks (True = included on platform panel) over ``panel_cpgs``."""
    gpl27 = load_gpl8490_probes()
    alt20k = set(kaggle_altumage.load_altumage_cpgs())
    clocks4 = load_classical_clock_probes()

    if gmap is None:
        gmap = cpg_gene_map()
    # Deterministic 10 Mb genomic-window checkerboard (~50% contiguous block dropout)
    block50 = np.zeros(len(panel_cpgs), dtype=bool)
    for idx, c in enumerate(panel_cpgs):
        if c in gmap.index:
            pos = gmap.loc[c, "pos"]
            if pd.notna(pos):
                block50[idx] = (int(float(pos)) // 10_000_000) % 2 == 0
            else:
                block50[idx] = (idx % 2) == 0
        else:
            block50[idx] = (idx % 2) == 0

    return {
        "gpl8490_27k": np.array([c in gpl27 for c in panel_cpgs], dtype=bool),
        "altumage_20k": np.array([c in alt20k for c in panel_cpgs], dtype=bool),
        "genomic_block_50pct": block50,
        "classical_clocks_667": np.array([c in clocks4 for c in panel_cpgs], dtype=bool),
    }


def build_signed_laplacian(edge_index: torch.Tensor, edge_weights: torch.Tensor, num_nodes: int) -> np.ndarray:
    """Build symmetric signed Laplacian L_signed = D_{|W|} - W in float64 (guaranteed PSD)."""
    W = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    if edge_index.numel() > 0:
        src = edge_index[0].detach().cpu().numpy()
        dst = edge_index[1].detach().cpu().numpy()
        w = edge_weights.detach().cpu().numpy().astype(np.float64)
        W[src, dst] = w
        W = 0.5 * (W + W.T)
        np.fill_diagonal(W, 0.0)
    d = np.sum(np.abs(W), axis=1)
    return np.diag(d) - W


def solve_conditional_system(
    M_full: np.ndarray,
    Z_obs_zero: np.ndarray,
    obs_mask: np.ndarray,
) -> np.ndarray:
    """Solve M_{UU} z_U = -M_{UO} z_O per unique sample observation mask, clamping z_O.

    Works identically for regularized signed Laplacians ``M = gamma * I + L_signed`` and
    SPD precision matrices ``M = Theta``. If ``obs_mask`` has zero observed nodes, returns 0.0.
    """
    N, K = Z_obs_zero.shape
    out = np.array(Z_obs_zero, dtype=np.float64, copy=True)
    # Group rows with identical boolean observation patterns for fast batched Cholesky solves
    packed = np.packbits(obs_mask, axis=1)
    _, inv = np.unique(packed, axis=0, return_inverse=True)
    for g_id in range(int(inv.max()) + 1):
        rows = np.flatnonzero(inv == g_id)
        om = obs_mask[rows[0]]
        O_idx = np.flatnonzero(om)
        U_idx = np.flatnonzero(~om)
        if len(U_idx) == 0:
            continue
        if len(O_idx) == 0:
            out[np.ix_(rows, U_idx)] = 0.0
            continue
        M_UU = M_full[np.ix_(U_idx, U_idx)]
        M_UO = M_full[np.ix_(U_idx, O_idx)]
        rhs = -(M_UO @ out[np.ix_(rows, O_idx)].T)  # [|U|, n_rows]
        try:
            L_chol = np.linalg.cholesky(M_UU)
            sol = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, rhs))
        except np.linalg.LinAlgError:
            sol = np.linalg.solve(M_UU + 1e-6 * np.eye(len(U_idx)), rhs)
        out[np.ix_(rows, U_idx)] = sol.T
    return out


def fit_spd_gmrf_on_support(
    S_cov: np.ndarray,
    edge_index: torch.Tensor,
    num_nodes: int,
    shrinkage: float = 0.10,
    max_iter: int = 45,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, dict]:
    """Fit a certified SPD precision matrix Theta on undirected support ``edge_index`` U diag.

    Minimizes the strictly convex Gaussian negative log-likelihood
        f(Theta) = -log det(Theta) + tr(S_shrunk @ Theta)
    over symmetric matrices with Theta_{ij} = 0 outside ``edge_index`` U diag, using
    Cholesky-guarded projected gradient with Armijo backtracking. Identical estimator for
    real and rewired supports.
    """
    K = num_nodes
    S_reg = (1.0 - shrinkage) * np.asarray(S_cov, dtype=np.float64) + shrinkage * np.eye(K, dtype=np.float64)
    S_reg = 0.5 * (S_reg + S_reg.T)

    mask = np.eye(K, dtype=bool)
    if edge_index.numel() > 0:
        src = edge_index[0].detach().cpu().numpy()
        dst = edge_index[1].detach().cpu().numpy()
        mask[src, dst] = True
        mask[dst, src] = True

    dev = torch.device(device)
    S_t = torch.as_tensor(S_reg, dtype=torch.float64, device=dev)
    mask_t = torch.as_tensor(mask, dtype=torch.bool, device=dev)

    diag_init = 1.0 / torch.clamp(torch.diag(S_t), min=1e-4)
    Theta = torch.diag(diag_init)

    def obj_and_inv(T: torch.Tensor) -> tuple[float | None, torch.Tensor | None]:
        L, info = torch.linalg.cholesky_ex(T)
        if int(info.item()) != 0:
            return None, None
        logdet = 2.0 * torch.sum(torch.log(torch.diagonal(L)))
        val = float((-logdet + torch.sum(S_t * T)).item())
        T_inv = torch.cholesky_inverse(L)
        return val, T_inv

    cur_val, T_inv = obj_and_inv(Theta)
    assert cur_val is not None and T_inv is not None, "Initial diagonal Theta must be SPD"
    init_val = cur_val
    step = 0.25
    iters_run = 0
    last_gnorm = 0.0

    for it_idx in range(max_iter):
        grad = (S_t - T_inv) * mask_t
        grad = 0.5 * (grad + grad.T)
        gnorm2 = float(torch.sum(grad * grad).item())
        last_gnorm = float(np.sqrt(gnorm2))
        if gnorm2 < 1e-8:
            break
        accepted = False
        for _bt in range(15):
            cand = Theta - step * grad
            cand = 0.5 * (cand + cand.T)
            val_c, inv_c = obj_and_inv(cand)
            if val_c is not None and val_c <= cur_val - 1e-4 * step * gnorm2:
                Theta, cur_val, T_inv = cand, val_c, inv_c
                step = min(step * 1.2, 1.0)
                accepted = True
                iters_run = it_idx + 1
                break
            step *= 0.5
        if not accepted:
            break

    Theta_np = Theta.detach().cpu().numpy()
    Theta_np = 0.5 * (Theta_np + Theta_np.T)
    # Final strict SPD & support verification
    np.linalg.cholesky(Theta_np)
    off_support_max = float(np.max(np.abs(Theta_np[~mask]))) if np.any(~mask) else 0.0
    assert off_support_max == 0.0, f"Non-zero entry outside support: {off_support_max}"
    return Theta_np, {
        "init_nll": round(init_val, 4),
        "final_nll": round(cur_val, 4),
        "gmrf_iters": iters_run,
        "gmrf_grad_norm": round(last_gnorm, 5),
        "shrinkage": shrinkage,
    }


class MaskDenoisingMLP(nn.Module):
    """Non-graph mask-aware denoising MLP taking [z_obs_zero, obs_mask] -> reconstructed z."""

    def __init__(self, num_nodes: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.num_nodes = num_nodes
        self.net = nn.Sequential(
            nn.Linear(2 * num_nodes, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_nodes),
        )

    def forward(self, z_obs: torch.Tensor, obs_mask: torch.Tensor, edge_index: torch.Tensor | None = None) -> torch.Tensor:
        inp = torch.cat([z_obs * obs_mask, obs_mask], dim=1)
        pred = self.net(inp)
        return torch.where(obs_mask > 0.5, z_obs, pred)


class MaskGraphImputer(nn.Module):
    """Mask-aware static-graph GNN imputer operating in [B, N, H] mode with clamped observations.

    Uses exact symmetric degree-normalized static adjacency multiplication (avoiding [B, |E|, H]
    edge-message materialization) and reduces identically to self-linear updates when edge_index is empty.
    """

    def __init__(self, num_nodes: int, hidden: int = 64, num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_proj = nn.Linear(2, hidden)
        self.node_emb = nn.Parameter(torch.randn(num_nodes, hidden) * 0.05)
        self.root_lins = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(num_layers))
        self.rel_lins = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(num_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden, 1)
        # Per-node global context summary so even empty-edge / isolated nodes have matched global pooling capacity
        self.global_ctx = nn.Linear(hidden, hidden)
        self._adj_cache: tuple[tuple[int, int, str], torch.Tensor | None] | None = None

    def _normalized_adj(self, edge_index: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        if edge_index is None or edge_index.numel() == 0:
            return None
        key = (int(edge_index.data_ptr()), int(edge_index.numel()), str(device))
        if self._adj_cache is not None and self._adj_cache[0] == key:
            return self._adj_cache[1]
        A = torch.zeros((self.num_nodes, self.num_nodes), dtype=dtype, device=device)
        ei = edge_index.to(device)
        A[ei[0], ei[1]] = 1.0
        A = torch.maximum(A, A.T)
        A.fill_diagonal_(0.0)
        deg = A.sum(dim=1)
        deg_inv_sqrt = torch.where(deg > 0, deg.clamp_min(1e-12).rsqrt(), torch.zeros_like(deg))
        A_norm = ((deg_inv_sqrt.unsqueeze(1) * A) * deg_inv_sqrt.unsqueeze(0)).contiguous()
        self._adj_cache = (key, A_norm)
        return A_norm

    def forward(self, z_obs: torch.Tensor, obs_mask: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        B, N = z_obs.shape
        x_in = torch.stack([z_obs * obs_mask, obs_mask], dim=-1)  # [B, N, 2]
        h = self.in_proj(x_in) + self.node_emb.unsqueeze(0)
        obs_denom = obs_mask.sum(dim=1, keepdim=True).clamp_min(1.0).unsqueeze(-1)
        ctx = self.global_ctx((h * obs_mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / obs_denom)
        h = h + ctx
        A_norm = self._normalized_adj(edge_index, h.device, h.dtype)
        for l_root, l_rel, norm in zip(self.root_lins, self.rel_lins, self.norms):
            upd = l_root(h)
            if A_norm is not None:
                rel_h = l_rel(h)  # [B, N, H]
                H_dim = rel_h.shape[-1]
                flat = rel_h.transpose(0, 1).reshape(N, B * H_dim)
                agg = torch.mm(A_norm, flat).reshape(N, B, H_dim).transpose(0, 1)
                upd = upd + agg
            h = h + self.dropout(torch.nn.functional.gelu(norm(upd)))
        pred = self.out_proj(h).squeeze(-1)
        return torch.where(obs_mask > 0.5, z_obs, pred)


def sample_training_masks(
    batch_size: int,
    num_nodes: int,
    gen: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Vectorized mask-training draw (1 = kept/visible, 0 = artificially hidden), holding out platform IDs."""
    rng_dev = gen.device
    u = torch.rand(batch_size, generator=gen, device=rng_dev)
    log_keep = torch.empty((batch_size, 1), device=rng_dev).uniform_(
        float(np.log(0.05)), float(np.log(0.85)), generator=gen
    )
    keep_probs = torch.exp(log_keep)  # [B, 1]

    bern_masks = torch.rand((batch_size, num_nodes), generator=gen, device=rng_dev) < keep_probs
    n_blocks = 8
    blk_size = max(1, (num_nodes + n_blocks - 1) // n_blocks)
    blk_keep = torch.rand((batch_size, n_blocks), generator=gen, device=rng_dev) < keep_probs
    blk_masks = blk_keep.repeat_interleave(blk_size, dim=1)[:, :num_nodes]

    use_bern = (u < 0.65).unsqueeze(1)
    masks = torch.where(use_bern, bern_masks, blk_masks)

    # Guarantee at least 1 observed and at least 1 hidden entry per row
    none_obs = ~masks.any(dim=1)
    if bool(none_obs.any()):
        r_idx = torch.nonzero(none_obs, as_tuple=False).squeeze(-1)
        c_idx = torch.randint(0, num_nodes, (len(r_idx),), generator=gen, device=rng_dev)
        masks[r_idx, c_idx] = True
    all_obs = masks.all(dim=1)
    if bool(all_obs.any()):
        r_idx = torch.nonzero(all_obs, as_tuple=False).squeeze(-1)
        c_idx = torch.randint(0, num_nodes, (len(r_idx),), generator=gen, device=rng_dev)
        masks[r_idx, c_idx] = False
    return masks if masks.device == device else masks.to(device)


def train_neural_imputer(
    model: nn.Module,
    edge_index: torch.Tensor,
    Z_fit_raw: torch.Tensor,
    finite_fit: torch.Tensor,
    eval_val_mae_fn,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 80,
    patience: int = 15,
    batch: int = 64,
    seed: int = 0,
) -> tuple[nn.Module, dict]:
    """Train MaskDenoisingMLP or MaskGraphImputer strictly on originally finite artificially hidden entries."""
    dev = Z_fit_raw.device
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev.type if dev.type == "cuda" else "cpu").manual_seed(seed + 777)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = eval_val_mae_fn(model, edge_index)
    best_epoch = -1
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    wait = 0
    n, K = Z_fit_raw.shape

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen, device=gen.device).to(dev)
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            fin_b = finite_fit[idx]  # [B, K] bool: genuinely measured in raw training data
            art_keep = sample_training_masks(len(idx), K, gen, dev)
            obs_b = fin_b & art_keep
            target_b = fin_b & (~art_keep)
            if not bool(target_b.any()):
                continue
            z_in = torch.where(obs_b, Z_fit_raw[idx], torch.zeros_like(Z_fit_raw[idx]))
            z_pred = model(z_in, obs_b.float(), edge_index)
            diff2 = (z_pred - Z_fit_raw[idx]) ** 2
            loss = diff2[target_b].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            val_m = eval_val_mae_fn(model, edge_index)
            if val_m < best_val - 1e-4:
                best_val = val_m
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience // 2:
                    break

    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_epoch, "val_27k_mlp_cohort_mae": round(best_val, 6), "lr": lr}


def standardize_and_clip_imputed(
    Z_hat: np.ndarray,
    raw_betas: np.ndarray,
    obs_mask: np.ndarray,
    center_np: np.ndarray,
    scale_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Clamp observed positions, map to clipped beta [0, 1], and re-standardize identically for every arm."""
    Z_clean = np.array(Z_hat, dtype=np.float64, copy=True)
    if Z_clean.shape != raw_betas.shape or not np.isfinite(Z_clean).all():
        raise FloatingPointError("Imputer output must match raw input shape and be finite before clipping")
    if not np.isfinite(center_np).all() or not np.isfinite(scale_np).all() or np.any(scale_np <= 0):
        raise FloatingPointError("Imputer preprocessing must have finite centers and positive finite scales")
    beta_hat = np.clip(Z_clean * scale_np[None, :] + center_np[None, :], 0.0, 1.0)
    # Clamp observed finite measurements to exact raw beta
    beta_hat = np.where(obs_mask, raw_betas, beta_hat)
    Z_std = (beta_hat - center_np[None, :]) / scale_np[None, :]
    return beta_hat, Z_std


def evaluate_masked_split(
    Z_hat: np.ndarray,
    raw_betas: np.ndarray,
    panel_mask: np.ndarray,
    center_np: np.ndarray,
    scale_np: np.ndarray,
    S_idx: np.ndarray,
    age_true: np.ndarray,
    cohorts_split: np.ndarray,
    predict_enet_f,
    predict_mlp_s_f,
) -> dict:
    """Compute downstream clock errors and strictly finite withheld beta MSE for one imputer & mask."""
    finite_raw = np.isfinite(raw_betas)
    obs_mask = finite_raw & panel_mask[None, :]
    withheld_finite = finite_raw & (~panel_mask[None, :])

    beta_hat, Z_std = standardize_and_clip_imputed(Z_hat, raw_betas, obs_mask, center_np, scale_np)

    # Downstream frozen clocks
    f_enet = predict_enet_f(Z_std)
    f_mlp = predict_mlp_s_f(Z_std[:, S_idx])
    f_blend = 0.5 * f_enet + 0.5 * f_mlp
    for label, pred_f in (("enet", f_enet), ("mlp_S", f_mlp), ("blend50", f_blend)):
        if np.asarray(pred_f).shape != np.asarray(age_true).shape or not np.isfinite(pred_f).all():
            raise FloatingPointError(f"Invalid transformed-age predictions for {label}")
    if not np.isfinite(age_true).all():
        raise FloatingPointError("Age targets must be finite")

    yr_enet = horvath_inverse(f_enet, ADULT_AGE)
    yr_mlp = horvath_inverse(f_mlp, ADULT_AGE)
    yr_blend = horvath_inverse(f_blend, ADULT_AGE)
    for label, pred_yr in (("enet", yr_enet), ("mlp_S", yr_mlp), ("blend50", yr_blend)):
        if not np.isfinite(pred_yr).all():
            raise FloatingPointError(f"Nonfinite age predictions for {label}")

    # Finite withheld beta MSE on S and on full P_2000
    sq_err = np.where(withheld_finite, (beta_hat - np.where(finite_raw, raw_betas, 0.0)) ** 2, 0.0)
    withheld_S = withheld_finite[:, S_idx]
    sq_err_S = sq_err[:, S_idx]

    denom_all = int(withheld_finite.sum())
    denom_S = int(withheld_S.sum())
    mse_all = float(sq_err.sum() / denom_all) if denom_all > 0 else float("nan")
    mse_S = float(sq_err_S.sum() / denom_S) if denom_S > 0 else float("nan")

    # Cohort-balanced beta MSE on S (matching E16's cohort-equal convention)
    sample_denom_S = withheld_S.sum(axis=1)
    valid_s = sample_denom_S > 0
    if np.any(valid_s):
        per_sample_mse_S = sq_err_S[valid_s].sum(axis=1) / sample_denom_S[valid_s]
        cohort_mse_S = float(pd.Series(per_sample_mse_S).groupby(cohorts_split[valid_s]).mean().mean())
    else:
        cohort_mse_S = float("nan")

    return {
        "mlp_S_cohort_mae": cohort_mean_mae(yr_mlp - age_true, cohorts_split),
        "mlp_S_pooled_mae": pooled_mae(yr_mlp - age_true),
        "enet_cohort_mae": cohort_mean_mae(yr_enet - age_true, cohorts_split),
        "enet_pooled_mae": pooled_mae(yr_enet - age_true),
        "blend50_cohort_mae": cohort_mean_mae(yr_blend - age_true, cohorts_split),
        "blend50_pooled_mae": pooled_mae(yr_blend - age_true),
        "beta_mse_S_cohort": cohort_mse_S,
        "beta_mse_S_pooled": mse_S,
        "beta_mse_P2000_pooled": mse_all,
        "n_obs_P2000_panel": int(panel_mask.sum()),
        "n_obs_S_panel": int(panel_mask[S_idx].sum()),
        "n_withheld_finite_S": denom_S,
        "n_withheld_finite_P2000": denom_all,
        "yr_mlp": yr_mlp,
        "yr_enet": yr_enet,
        "yr_blend": yr_blend,
    }


def run_unit(
    X: np.ndarray,
    cpg_names: list[str],
    samples: pd.DataFrame,
    cohorts: np.ndarray,
    donors: np.ndarray,
    folds: pd.DataFrame,
    gmap: pd.DataFrame,
    fold_seed: int,
    outer_fold: int,
    k: int,
    device: str,
) -> tuple[list[dict], pd.DataFrame]:
    """Run all Track 1 imputers and masks on one inner unit (seed, fold)."""
    t_u0 = time.time()
    prep, parts = prepare_inner_unit(
        X, cpg_names, samples, cohorts, donors, folds, fold_seed, outer_fold, val_group=0, k=k, device=device
    )
    fit_rows, va_rows, sc_rows = parts["fit"], parts["va"], parts["sc"]
    age_va, age_sc = parts["age_va"], parts["age_sc"]
    cohorts_va, cohorts_sc = parts["cohorts_va"], parts["cohorts_sc"]

    coef = prep.enet_predict.coef_.numpy()
    S_idx = np.flatnonzero(coef != 0).astype(np.int64)
    K = len(prep.cols)
    dev = torch.device(device)

    # Freeze unmasked clocks: enet on P_2000 and cohort-selected mlp_S on S
    prep_S = subset_prep_with_graphs(prep, S_idx)
    mseed_mlp = model_seed("mlp", fold_seed, outer_fold, rep=0, rotation=0)
    torch.manual_seed(mseed_mlp)
    mlp_s_model = MLPClock(len(S_idx)).to(dev)
    _, _, _, mlp_info = fit_nn_cohort_select(
        mlp_s_model,
        (None, None),
        prep_S.A_tr,
        prep_S.y_tr,
        prep_S.A_va,
        age_va,
        cohorts_va,
        {"sc": prep_S.A_t["sc"]},
        prep_S.y_mean,
        prep_S.y_sd,
        seed=mseed_mlp,
        select_by="cohort",
    )
    mlp_s_model.eval()

    def predict_enet_f(Z_np: np.ndarray) -> np.ndarray:
        t_in = torch.as_tensor(Z_np, dtype=torch.float32, device=dev)
        return prep.enet_predict(t_in).astype(np.float64)

    def predict_mlp_s_f(Z_S_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t_in = torch.as_tensor(Z_S_np, dtype=torch.float32, device=dev)
            out = mlp_s_model(t_in).detach().cpu().numpy().astype(np.float64)
        return prep_S.y_mean + out * prep_S.y_sd

    # Raw beta submatrices for fit, va, sc on prep.cols (strictly preserving natural NaNs)
    raw_fit = np.asarray(X[fit_rows][:, prep.cols], dtype=np.float64)
    raw_va = np.asarray(X[va_rows][:, prep.cols], dtype=np.float64)
    raw_sc = np.asarray(X[sc_rows][:, prep.cols], dtype=np.float64)
    center_np = prep.center.detach().cpu().numpy().astype(np.float64)
    scale_np = prep.scale.detach().cpu().numpy().astype(np.float64)

    def make_obs_inputs(raw_mat: np.ndarray, pmask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fin = np.isfinite(raw_mat)
        om = fin & pmask[None, :]
        z_obs = np.where(om, (np.where(fin, raw_mat, center_np[None, :]) - center_np[None, :]) / scale_np[None, :], 0.0)
        return z_obs, om

    masks = build_panel_masks(prep.cpgs, gmap=gmap)
    pmask_primary = masks[PRIMARY_MASK]

    # 1. Fit real co-methylation graph & controls on A_tr (fitting rows only)
    gseed = graph_seed(fold_seed, outer_fold, rep=0, rotation=0)
    cg = CorrelationGraph(threshold=0.45, max_degree=10).fit(prep.A_tr)
    ei_real = cg.edge_index_
    # Pairwise Pearson correlation matrix on fitting rows for weight lookup
    Xc = prep.A_tr.double() - prep.A_tr.double().mean(dim=0)
    Xc = Xc / Xc.norm(dim=0).clamp_min(1e-12)
    C_fit = (Xc.T @ Xc).detach().cpu().numpy()
    np.fill_diagonal(C_fit, 0.0)

    ei_rew = rewire_degree_preserving(ei_real, K, seed=gseed)
    ei_er = random_graph_like(ei_real, K, seed=gseed)
    ei_empty = torch.empty((2, 0), dtype=torch.long, device=dev)

    w_real = torch.as_tensor(C_fit[ei_real[0].cpu().numpy(), ei_real[1].cpu().numpy()], dtype=torch.float64)
    w_rew_fit = torch.as_tensor(C_fit[ei_rew[0].cpu().numpy(), ei_rew[1].cpu().numpy()], dtype=torch.float64)
    w_er_fit = torch.as_tensor(C_fit[ei_er[0].cpu().numpy(), ei_er[1].cpu().numpy()], dtype=torch.float64)

    # Sensitivity control: randomly permute undirected signed weights from real graph onto rewired undirected edges
    und_real = ei_real[:, ei_real[0] < ei_real[1]].cpu().numpy()
    und_rew = ei_rew[:, ei_rew[0] < ei_rew[1]].cpu().numpy()
    w_und_real = C_fit[und_real[0], und_real[1]]
    rng_perm = np.random.default_rng(gseed + 31337)
    w_und_perm = rng_perm.permutation(w_und_real)
    ei_rew_perm = torch.as_tensor(
        np.concatenate([und_rew, und_rew[::-1]], axis=1), dtype=torch.long, device=dev
    )
    w_rew_perm = torch.as_tensor(np.concatenate([w_und_perm, w_und_perm]), dtype=torch.float64)

    L_real = build_signed_laplacian(ei_real, w_real, K)
    L_rew_fit = build_signed_laplacian(ei_rew, w_rew_fit, K)
    L_rew_perm = build_signed_laplacian(ei_rew_perm, w_rew_perm, K)
    L_er_fit = build_signed_laplacian(ei_er, w_er_fit, K)

    # 2. Fit Dense Ledoit-Wolf statistical baseline on A_tr
    t_lw0 = time.time()
    A_tr_np = prep.A_tr.detach().cpu().numpy().astype(np.float64)
    lw = LedoitWolf().fit(A_tr_np)
    Sigma_lw = lw.covariance_
    Theta_lw = np.linalg.inv(Sigma_lw + 1e-4 * np.eye(K, dtype=np.float64))
    Theta_lw = 0.5 * (Theta_lw + Theta_lw.T)
    np.linalg.cholesky(Theta_lw)
    t_lw = time.time() - t_lw0

    # 3. Fit Common Constrained-SPD Sparse GMRF on edge-budget-matched partial-correlation support & rewired support
    t_gmrf0 = time.time()
    n_und_edges = int(und_real.shape[1])
    d_inv = 1.0 / np.sqrt(np.clip(np.diag(Theta_lw), 1e-12, None))
    pcorr = np.abs(Theta_lw * np.outer(d_inv, d_inv))
    iu_r, iu_c = np.triu_indices(K, k=1)
    top_e = np.argsort(-pcorr[iu_r, iu_c], kind="stable")[:n_und_edges]
    src_p, dst_p = iu_r[top_e], iu_c[top_e]
    ei_prec = torch.as_tensor(
        np.vstack([np.concatenate([src_p, dst_p]), np.concatenate([dst_p, src_p])]),
        dtype=torch.long,
        device=dev,
    )
    ei_prec_rew = rewire_degree_preserving(ei_prec, K, seed=gseed + 500)
    Theta_gmrf_real, gmrf_real_info = fit_spd_gmrf_on_support(Sigma_lw, ei_prec, K, device=dev)
    Theta_gmrf_rew, gmrf_rew_info = fit_spd_gmrf_on_support(Sigma_lw, ei_prec_rew, K, device=dev)
    t_gmrf = time.time() - t_gmrf0

    # Select gamma for each Laplacian arm on inner-validation primary mask (gpl8490_27k)
    z_va_prim, om_va_prim = make_obs_inputs(raw_va, pmask_primary)

    def select_gamma(L_mat: np.ndarray) -> tuple[float, float]:
        best_g, best_m = GAMMA_GRID[0], float("inf")
        for g in GAMMA_GRID:
            M = L_mat + g * np.eye(K, dtype=np.float64)
            z_h = solve_conditional_system(M, z_va_prim, om_va_prim)
            ev = evaluate_masked_split(
                z_h, raw_va, pmask_primary, center_np, scale_np, S_idx, age_va, cohorts_va, predict_enet_f, predict_mlp_s_f
            )
            if ev["mlp_S_cohort_mae"] < best_m - 1e-6:
                best_m = ev["mlp_S_cohort_mae"]
                best_g = g
        return best_g, best_m

    gamma_real, _ = select_gamma(L_real)
    gamma_rew_fit, _ = select_gamma(L_rew_fit)
    gamma_rew_perm, _ = select_gamma(L_rew_perm)
    gamma_er_fit, _ = select_gamma(L_er_fit)

    # 4. Fit Mask-Aware Neural Imputers (mask_mlp, mask_gnn, mask_gnn_rewired, mask_gnn_er, mask_gnn_empty)
    finite_fit_t = torch.as_tensor(np.isfinite(raw_fit), dtype=torch.bool, device=dev)
    Z_fit_raw_t = torch.as_tensor(
        np.where(np.isfinite(raw_fit), (np.nan_to_num(raw_fit, nan=0.0) - center_np[None, :]) / scale_np[None, :], 0.0),
        dtype=torch.float32,
        device=dev,
    )
    z_va_prim_t = torch.as_tensor(z_va_prim, dtype=torch.float32, device=dev)
    om_va_prim_t = torch.as_tensor(om_va_prim, dtype=torch.float32, device=dev)

    def predict_neural_batched(mod: nn.Module, z_mat: torch.Tensor, om_mat: torch.Tensor, ei: torch.Tensor, batch_sz: int = 256) -> np.ndarray:
        mod.eval()
        chunks = []
        with torch.no_grad():
            for i_b in range(0, len(z_mat), batch_sz):
                chunks.append(
                    mod(z_mat[i_b : i_b + batch_sz], om_mat[i_b : i_b + batch_sz], ei).detach().cpu().numpy().astype(np.float64)
                )
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, z_mat.shape[1]), dtype=np.float64)

    def val_eval_neural(mod: nn.Module, ei: torch.Tensor) -> float:
        zh = predict_neural_batched(mod, z_va_prim_t, om_va_prim_t, ei)
        ev = evaluate_masked_split(
            zh, raw_va, pmask_primary, center_np, scale_np, S_idx, age_va, cohorts_va, predict_enet_f, predict_mlp_s_f
        )
        return float(ev["mlp_S_cohort_mae"])

    neural_specs = [
        ("mask_mlp", lambda: MaskDenoisingMLP(K).to(dev), ei_empty),
        ("mask_gnn", lambda: MaskGraphImputer(K).to(dev), ei_real),
        ("mask_gnn_rewired", lambda: MaskGraphImputer(K).to(dev), ei_rew),
        ("mask_gnn_er", lambda: MaskGraphImputer(K).to(dev), ei_er),
        ("mask_gnn_empty", lambda: MaskGraphImputer(K).to(dev), ei_empty),
    ]
    trained_neural: dict[str, tuple[nn.Module, torch.Tensor, dict, float]] = {}
    imputers_seed = 500_000 + 10_000 * fold_seed + 100 * outer_fold
    for arm_name, builder, ei_arm in neural_specs:
        t_n0 = time.time()
        best_mod, best_info, best_v = None, {}, float("inf")
        for lr_cand in NEURAL_IMPUTER_LRS:
            torch.manual_seed(imputers_seed)
            mod_c = builder()
            mod_c, inf_c = train_neural_imputer(
                mod_c, ei_arm, Z_fit_raw_t, finite_fit_t, val_eval_neural, lr=lr_cand, seed=imputers_seed
            )
            if inf_c["val_27k_mlp_cohort_mae"] < best_v - 1e-6:
                best_v = inf_c["val_27k_mlp_cohort_mae"]
                best_mod = copy.deepcopy(mod_c)
                best_info = inf_c
        assert best_mod is not None
        trained_neural[arm_name] = (best_mod, ei_arm, best_info, time.time() - t_n0)

    # 5. Fit Panel-Specific Multi-Output Ridge per declared mask (measuring fit + inference time)
    def fit_panel_ridge(pmask: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        t_p0 = time.time()
        O_p = np.flatnonzero(pmask)
        U_p = np.flatnonzero(~pmask)
        if len(O_p) == 0 or len(U_p) == 0:
            return np.zeros((len(O_p), len(U_p))), np.zeros(len(U_p)), 0.0, 0.0
        X_O = A_tr_np[:, O_p]
        Y_U = A_tr_np[:, U_p]
        xm = X_O.mean(axis=0)
        ym = Y_U.mean(axis=0)
        U_svd, s_svd, Vt_svd = np.linalg.svd(X_O - xm, full_matrices=False)
        uty = U_svd.T @ (Y_U - ym)

        z_va_m, om_va_m = make_obs_inputs(raw_va, pmask)
        best_a, best_m = RIDGE_ALPHA_GRID[0], float("inf")
        best_W = None
        for a in RIDGE_ALPHA_GRID:
            W_a = Vt_svd.T @ ((s_svd[:, None] / (s_svd[:, None] ** 2 + a)) * uty)
            zh = np.array(z_va_m, copy=True)
            zh[:, U_p] = (z_va_m[:, O_p] - xm[None, :]) @ W_a + ym[None, :]
            ev = evaluate_masked_split(
                zh, raw_va, pmask, center_np, scale_np, S_idx, age_va, cohorts_va, predict_enet_f, predict_mlp_s_f
            )
            if ev["mlp_S_cohort_mae"] < best_m - 1e-6:
                best_m = ev["mlp_S_cohort_mae"]
                best_a = a
                best_W = W_a
        assert best_W is not None
        b_vec = ym - xm @ best_W
        return best_W, b_vec, best_a, time.time() - t_p0

    # Also record unmasked scoring reference
    unmasked_ev = evaluate_masked_split(
        np.zeros_like(raw_sc), raw_sc, np.ones(K, dtype=bool), center_np, scale_np, S_idx, age_sc, cohorts_sc, predict_enet_f, predict_mlp_s_f
    )

    unit_rows: list[dict] = []
    pred_frames: list[pd.DataFrame] = []

    for mname, pmask in masks.items():
        W_pr, b_pr, alpha_pr, fit_s_pr = fit_panel_ridge(pmask)
        z_sc_obs, om_sc = make_obs_inputs(raw_sc, pmask)
        U_panel = np.flatnonzero(~pmask)
        O_panel = np.flatnonzero(pmask)

        def count_disconnected(ei_cur: torch.Tensor) -> int:
            if ei_cur.numel() == 0:
                return int((~pmask).sum())
            has_e = np.zeros((K, K), dtype=bool)
            has_e[ei_cur[0].cpu().numpy(), ei_cur[1].cpu().numpy()] = True
            G_u = nx.from_numpy_array(has_e)
            cnt = 0
            for comp in nx.connected_components(G_u):
                comp_arr = np.array(list(comp), dtype=int)
                if not np.any(pmask[comp_arr]):
                    cnt += int((~pmask[comp_arr]).sum())
            return cnt

        disconn_by_graph = {
            "real": count_disconnected(ei_real),
            "rewired": count_disconnected(ei_rew),
            "er": count_disconnected(ei_er),
            "prec": count_disconnected(ei_prec),
            "prec_rew": count_disconnected(ei_prec_rew),
            "empty": int((~pmask).sum()),
            "dense": 0,
        }

        arm_runners = [
            ("unmasked_oracle_ref", lambda: (np.where(np.isfinite(raw_sc), (np.nan_to_num(raw_sc, nan=0.0) - center_np[None, :]) / scale_np[None, :], 0.0), 0.0, {"n_disconnected_P2000": 0})),
            ("mean_impute", lambda: (z_sc_obs, 0.0, {"n_disconnected_P2000": disconn_by_graph["empty"]})),
            ("ledoit_wolf_dense", lambda: (solve_conditional_system(Theta_lw, z_sc_obs, om_sc), t_lw, {"n_disconnected_P2000": 0})),
            (
                "panel_ridge",
                lambda: (
                    _apply_panel_ridge(z_sc_obs, om_sc, O_panel, U_panel, W_pr, b_pr),
                    fit_s_pr,
                    {"selected_param": alpha_pr, "n_disconnected_P2000": 0},
                ),
            ),
            (
                "comethyl_fp",
                lambda: (
                    solve_conditional_system(L_real + gamma_real * np.eye(K), z_sc_obs, om_sc),
                    0.0,
                    {"selected_param": gamma_real, "n_disconnected_P2000": disconn_by_graph["real"]},
                ),
            ),
            (
                "comethyl_rewired_fp",
                lambda: (
                    solve_conditional_system(L_rew_fit + gamma_rew_fit * np.eye(K), z_sc_obs, om_sc),
                    0.0,
                    {"selected_param": gamma_rew_fit, "n_disconnected_P2000": disconn_by_graph["rewired"]},
                ),
            ),
            (
                "comethyl_rewired_permw_fp",
                lambda: (
                    solve_conditional_system(L_rew_perm + gamma_rew_perm * np.eye(K), z_sc_obs, om_sc),
                    0.0,
                    {"selected_param": gamma_rew_perm, "n_disconnected_P2000": disconn_by_graph["rewired"]},
                ),
            ),
            (
                "comethyl_er_fp",
                lambda: (
                    solve_conditional_system(L_er_fit + gamma_er_fit * np.eye(K), z_sc_obs, om_sc),
                    0.0,
                    {"selected_param": gamma_er_fit, "n_disconnected_P2000": disconn_by_graph["er"]},
                ),
            ),
            ("gmrf_spd_fp", lambda: (solve_conditional_system(Theta_gmrf_real, z_sc_obs, om_sc), t_gmrf, {**gmrf_real_info, "n_disconnected_P2000": disconn_by_graph["prec"]})),
            ("gmrf_rewired_spd_fp", lambda: (solve_conditional_system(Theta_gmrf_rew, z_sc_obs, om_sc), t_gmrf, {**gmrf_rew_info, "n_disconnected_P2000": disconn_by_graph["prec_rew"]})),
        ]
        n_disconn_map = {
            "mask_mlp": disconn_by_graph["empty"],
            "mask_gnn": disconn_by_graph["real"],
            "mask_gnn_rewired": disconn_by_graph["rewired"],
            "mask_gnn_er": disconn_by_graph["er"],
            "mask_gnn_empty": disconn_by_graph["empty"],
        }
        for n_arm, (mod_n, ei_n, inf_n, fit_s_n) in trained_neural.items():
            def _make_n_fn(m=mod_n, e=ei_n, inf=inf_n, fs=fit_s_n, an=n_arm):
                zt = torch.as_tensor(z_sc_obs, dtype=torch.float32, device=dev)
                omt = torch.as_tensor(om_sc, dtype=torch.float32, device=dev)
                zh = predict_neural_batched(m, zt, omt, e)
                return zh, fs, {"selected_param": inf["lr"], "best_epoch": inf["best_epoch"], "n_disconnected_P2000": n_disconn_map[an]}
            arm_runners.append((n_arm, _make_n_fn))

        for arm_name, fn in arm_runners:
            t_inf0 = time.time()
            z_hat, fit_sec, extra_meta = fn()
            inf_sec = time.time() - t_inf0
            eff_mask = np.ones(K, dtype=bool) if arm_name == "unmasked_oracle_ref" else pmask
            ev = evaluate_masked_split(
                z_hat, raw_sc, eff_mask, center_np, scale_np, S_idx, age_sc, cohorts_sc, predict_enet_f, predict_mlp_s_f
            )
            yr_mlp = ev.pop("yr_mlp")
            yr_enet = ev.pop("yr_enet")
            yr_blend = ev.pop("yr_blend")
            unit_rows.append(
                {
                    "fold_seed": fold_seed,
                    "outer_fold": outer_fold,
                    "mask": mname,
                    "is_primary_mask": mname == PRIMARY_MASK,
                    "mask_regime": "ood_extreme_stress" if mname == "classical_clocks_667" else "cross_platform_panel",
                    "arm": arm_name,
                    "n_fit": len(fit_rows),
                    "n_val": len(va_rows),
                    "n_score": len(sc_rows),
                    "n_S": len(S_idx),
                    "fit_s": round(fit_sec, 3),
                    "infer_s": round(inf_sec, 4),
                    "unmasked_mlp_S_cohort_mae": round(unmasked_ev["mlp_S_cohort_mae"], 6),
                    **extra_meta,
                    **ev,
                }
            )
            if mname == PRIMARY_MASK:
                pred_frames.append(
                    pd.DataFrame(
                        {
                            "SampleID": samples.index[sc_rows],
                            "cohort": cohorts_sc,
                            "fold_seed": fold_seed,
                            "outer_fold": outer_fold,
                            "mask": mname,
                            "arm": arm_name,
                            "age": age_sc,
                            "pred_mlp_S": yr_mlp,
                            "pred_enet": yr_enet,
                            "pred_blend50": yr_blend,
                        }
                    )
                )

    print(
        f"Track1 s{fold_seed} f{outer_fold}: |S|={len(S_idx)}, 27k_obs_P2000={int(pmask_primary.sum())}, "
        f"27k_obs_S={int(pmask_primary[S_idx].sum())} ({time.time() - t_u0:.1f}s)",
        flush=True,
    )
    return unit_rows, pd.concat(pred_frames, ignore_index=True)


def _apply_panel_ridge(
    z_obs: np.ndarray,
    obs_mask: np.ndarray,
    O_panel: np.ndarray,
    U_panel: np.ndarray,
    W: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    out = np.array(z_obs, dtype=np.float64, copy=True)
    if len(O_panel) > 0 and len(U_panel) > 0:
        pred_u = z_obs[:, O_panel] @ W + b[None, :]
        # Clamp any entry in U_panel that happened to be observed, otherwise fill
        out[:, U_panel] = np.where(obs_mask[:, U_panel], z_obs[:, U_panel], pred_u)
    return out


def summarize_track1(units_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate mean/SD across units per (mask, arm) and paired differences on primary endpoint."""
    metrics = [
        "mlp_S_cohort_mae",
        "mlp_S_pooled_mae",
        "enet_cohort_mae",
        "blend50_cohort_mae",
        "beta_mse_S_cohort",
        "beta_mse_S_pooled",
    ]
    summ = units_df.groupby(["mask", "arm"], sort=False)[metrics].agg(["mean", "std"]).round(5)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index().assign(
        n_units=units_df.groupby(["mask", "arm"], sort=False).size().to_numpy()
    )

    paired_rows: list[dict] = []
    for mname, mdf in units_df.groupby("mask", sort=False):
        wide = mdf.pivot_table(
            index=["fold_seed", "outer_fold"], columns="arm", values="mlp_S_cohort_mae"
        )
        for ref in ("mean_impute", "comethyl_rewired_fp", "gmrf_rewired_spd_fp", "mask_gnn_rewired", "mask_gnn_empty", "mask_mlp", "ledoit_wolf_dense", "panel_ridge"):
            if ref not in wide.columns:
                continue
            for arm in wide.columns:
                if arm == ref or arm == "unmasked_oracle_ref":
                    continue
                d = (wide[arm] - wide[ref]).dropna()
                paired_rows.append(
                    {
                        "mask": mname,
                        "arm": arm,
                        "reference": ref,
                        "endpoint": "mlp_S_cohort_mae",
                        "n_units": len(d),
                        "mean_diff": round(float(d.mean()), 5),
                        "sd_diff": round(float(d.std()), 5),
                        "units_arm_lower_mae": int((d < 0).sum()),
                    }
                )
    return summ, pd.DataFrame(paired_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--resume", action="store_true", help="resume from existing per-unit checkpoints in out dir")
    ap.add_argument("--out-tag", required=True)
    opts = ap.parse_args()

    out = RESULTS_DIR / f"cross_platform_prop{opts.out_tag}"
    commit_sha = git_commit()
    lock_spec = {
        "track": "track1_cross_platform_prop",
        "seeds": [int(x) for x in opts.seeds],
        "folds": [int(x) for x in opts.folds],
        "k": int(opts.k),
        "commit": commit_sha,
    }
    units_root = prepare_or_resume_run_dir(out, bool(opts.resume), lock_spec)

    t0 = time.time()
    X, cpg_names, samples = load_common_matrix(mmap=True)
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    gmap = cpg_gene_map()

    all_row_frames: list[pd.DataFrame] = []
    for s in opts.seeds:
        for f in opts.folds:
            udir = units_root / f"s{int(s)}_f{int(f)}"
            if opts.resume and (udir / "DONE").exists():
                print(f"Skipping completed unit s{s} f{f} (DONE marker present)", flush=True)
                all_row_frames.append(pd.read_csv(udir / "rows.csv"))
                continue
            u_rows, p_df = run_unit(X, cpg_names, samples, cohorts, donors, folds, gmap, s, f, opts.k, str(opts.device))
            u_df = pd.DataFrame(u_rows)
            atomic_write_csv(u_df, udir / "rows.csv")
            atomic_write_csv(p_df, udir / "predictions.csv.gz")
            mark_unit_done(udir, {"fold_seed": int(s), "outer_fold": int(f)})
            all_row_frames.append(u_df)
            atomic_write_csv(pd.concat(all_row_frames, ignore_index=True), out / "units.csv")

    units_df = pd.concat(all_row_frames, ignore_index=True)
    summ_df, paired_df = summarize_track1(units_df)
    atomic_write_csv(units_df, out / "units.csv")
    atomic_write_csv(summ_df, out / "summary.csv")
    atomic_write_csv(paired_df, out / "paired.csv")
    pred_parts = [pd.read_csv(units_root / f"s{int(s)}_f{int(f)}" / "predictions.csv.gz") for s in opts.seeds for f in opts.folds]
    atomic_write_csv(pd.concat(pred_parts, ignore_index=True), out / "predictions_primary_27k.csv.gz")
    atomic_write_json(
        {
            **vars(opts),
            "device": str(opts.device),
            "primary_mask": PRIMARY_MASK,
            "primary_endpoint": "mlp_S_cohort_mae",
            "gamma_grid": list(GAMMA_GRID),
            "ridge_alpha_grid": list(RIDGE_ALPHA_GRID),
            "neural_imputer_lrs": list(NEURAL_IMPUTER_LRS),
            "commit": commit_sha,
            "torch": torch.__version__,
            "runtime_min": round((time.time() - t0) / 60.0, 2),
            "command": " ".join([sys.executable, *sys.argv]),
        },
        out / "config.json",
    )
    print("\n=== Track 1 Primary Mask (gpl8490_27k) Summary ===")
    print(summ_df[summ_df["mask"] == PRIMARY_MASK].to_string(index=False))
    print(f"Track 1 complete in {(time.time() - t0) / 60.0:.2f} min")


if __name__ == "__main__":
    main()
