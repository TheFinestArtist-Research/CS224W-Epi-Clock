"""Track 2 (Milestone New Direction 2): Bipartite Biological & CGI/Promoter Module GNN on S.

Isolates bipartite biological/annotation topology, low-fitting-age-correlation extra-panel
reference features, and fitting-only age-conditioned cohort-invariance regularization across
a clean 2x2 factorial design on ElasticNet's active support S:

  (reference features off vs on) x (age-conditioned cohort-dispersion penalty off vs on)

across real bipartite modules, bipartite degree-preserving rewired controls (preserving exact
per-CpG module count and per-module CpG size), an empty-module control, and matched non-graph
ElasticNet and MLPClock baselines receiving the identical reference features and penalty budget.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
import warnings
import zipfile

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch import nn

from baseline_elasticnet import nested_feature_stats
from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, DATA_DIR, RESULTS_DIR, default_device
from data import donor_ids, horvath_inverse, study_groups
from gene_graph import cpg_gene_map
from final_push_common_ac import (
    atomic_write_csv,
    atomic_write_json,
    cohort_mean_mae,
    git_commit,
    mark_unit_done,
    pooled_mae,
    prepare_inner_unit,
    prepare_or_resume_run_dir,
    subset_prep_with_graphs,
)
from gnn_models import MLPClock
from train_gnn import fit_enet, graph_seed, model_seed

CGI_BINS = ("Island", "N_Shore", "S_Shore", "N_Shelf", "S_Shelf", "non_cgi")
CORAL_GRID = (0.1, 1.0)
REF_ABS_CORR_MAX = 0.02
MIN_FINITE_REF_PER_BIN = 5


def load_annotation_tables(common_cpgs: list[str]) -> dict:
    """Load deterministic HM450 CGI/TSS annotations, GenAge, CellAge, and STRING edges."""
    hm_path = DATA_DIR / "external/infinium/HM450.hg38.manifest.gencode.v36.tsv.gz"
    hm = pd.read_csv(
        hm_path,
        sep="\t",
        usecols=["probeID", "distToTSS", "CGIposition"],
        low_memory=False,
    ).drop_duplicates(subset=["probeID"], keep="first").set_index("probeID")

    cgi_bin_arr = np.empty(len(common_cpgs), dtype=np.int64)
    cgi_to_id = {name: i for i, name in enumerate(CGI_BINS)}
    promoter_arr = np.zeros(len(common_cpgs), dtype=bool)

    hm_sub = hm.reindex(common_cpgs)
    for idx, (pos_val, tss_val) in enumerate(zip(hm_sub["CGIposition"], hm_sub["distToTSS"])):
        if pd.isna(pos_val) or str(pos_val) not in cgi_to_id:
            cgi_bin_arr[idx] = cgi_to_id["non_cgi"]
        else:
            cgi_bin_arr[idx] = cgi_to_id[str(pos_val)]

        is_prom = False
        if pd.notna(tss_val):
            for tok in str(tss_val).split(";"):
                tok = tok.strip()
                if not tok or tok == "NA":
                    continue
                try:
                    if abs(int(float(tok))) <= 1500:
                        is_prom = True
                        break
                except ValueError:
                    continue
        promoter_arr[idx] = is_prom

    with zipfile.ZipFile(DATA_DIR / "external/genage/human_genes.zip") as zf:
        with zf.open("genage_human.csv") as fh:
            ga_df = pd.read_csv(fh)
    genage_genes = {str(s).strip() for s in ga_df["symbol"].dropna() if str(s).strip()}

    with zipfile.ZipFile(DATA_DIR / "external/cellage/cellAge.zip") as zf:
        with zf.open("cellage3.tsv") as fh:
            ca_df = pd.read_csv(fh, sep="\t")
    cellage_by_effect: dict[str, set[str]] = {"Induces": set(), "Inhibits": set(), "Unclear": set()}
    for sym, eff in zip(ca_df["Gene symbol"], ca_df["Senescence Effect"]):
        if pd.notna(sym) and pd.notna(eff) and str(eff) in cellage_by_effect:
            cellage_by_effect[str(eff)].add(str(sym).strip())

    gmap_df = cpg_gene_map().reindex(common_cpgs)
    cpg_genes: list[tuple[str, ...]] = []
    for raw_g in gmap_df["genes"]:
        if pd.isna(raw_g):
            cpg_genes.append(())
        else:
            uniq = tuple(sorted({t.strip() for t in str(raw_g).split(";") if t.strip() and t.strip() != "nan"}))
            cpg_genes.append(uniq)

    str_df = pd.read_parquet(DATA_DIR / "processed/string_gene_edges.parquet")
    str_df = str_df[str_df["score"] >= 700]

    return {
        "cgi_bin_id": cgi_bin_arr,
        "is_promoter_1500": promoter_arr,
        "cpg_genes": cpg_genes,
        "genage_genes": genage_genes,
        "cellage_by_effect": cellage_by_effect,
        "string_edges": str_df,
    }


def build_bipartite_modules_on_S(
    S_global_cols: np.ndarray,
    P2000_global_cols: np.ndarray,
    annot: dict,
    min_string_cpgs_in_S: int = 3,
) -> tuple[np.ndarray, list[str], dict]:
    """Build deterministic binary incidence matrix B [|S|, M] over S from local annotations."""
    n_S = len(S_global_cols)
    cgi_S = annot["cgi_bin_id"][S_global_cols]
    prom_S = annot["is_promoter_1500"][S_global_cols]
    genes_S = [annot["cpg_genes"][int(c)] for c in S_global_cols]

    cols_B: list[np.ndarray] = []
    mod_names: list[str] = []

    # 1. 12 CGI/promoter annotation modules (keep non-empty modules in S)
    for b_id, b_name in enumerate(CGI_BINS):
        for p_flag, p_label in ((True, "promoter1500"), (False, "distal_or_unannot")):
            mem = (cgi_S == b_id) & (prom_S == p_flag)
            if int(mem.sum()) >= 1:
                cols_B.append(mem.astype(np.float32))
                mod_names.append(f"annot__{b_name}__{p_label}")

    # 2. GenAge & CellAge modules
    ga_set = annot["genage_genes"]
    mem_ga = np.array([any(g in ga_set for g in gs) for gs in genes_S], dtype=bool)
    if int(mem_ga.sum()) >= 2:
        cols_B.append(mem_ga.astype(np.float32))
        mod_names.append("curated__genage_human")

    for eff_name, eff_genes in sorted(annot["cellage_by_effect"].items()):
        mem_ca = np.array([any(g in eff_genes for g in gs) for gs in genes_S], dtype=bool)
        if int(mem_ca.sum()) >= 2:
            cols_B.append(mem_ca.astype(np.float32))
            mod_names.append(f"curated__cellage_{eff_name.lower()}")

    # 3. Deterministic STRING v12 (score >= 700) greedy modularity communities among panel genes
    panel_genes = sorted({g for c in P2000_global_cols for g in annot["cpg_genes"][int(c)]})
    panel_gene_set = set(panel_genes)
    str_df = annot["string_edges"]
    sub_e = str_df[str_df["gene_a"].isin(panel_gene_set) & str_df["gene_b"].isin(panel_gene_set)]
    G_str = nx.Graph()
    G_str.add_nodes_from(panel_genes)
    for ga, gb in zip(sub_e["gene_a"], sub_e["gene_b"]):
        if ga != gb:
            u, v = (ga, gb) if ga < gb else (gb, ga)
            G_str.add_edge(u, v)
    if G_str.number_of_edges() > 0:
        comms = list(nx.algorithms.community.greedy_modularity_communities(G_str))
        # Sort communities deterministically by size desc then lexicographically smallest gene
        comms_sorted = sorted(comms, key=lambda cset: (-len(cset), min(cset)))
        for c_idx, cset in enumerate(comms_sorted):
            if len(cset) < 2:
                continue
            mem_st = np.array([any(g in cset for g in gs) for gs in genes_S], dtype=bool)
            if int(mem_st.sum()) >= min_string_cpgs_in_S:
                cols_B.append(mem_st.astype(np.float32))
                mod_names.append(f"string_comm_{c_idx:02d}")

    B = np.stack(cols_B, axis=1)  # [|S|, M]
    cpg_deg = B.sum(axis=1)
    mod_sizes = B.sum(axis=0)
    stats = {
        "n_modules": int(B.shape[1]),
        "n_bipartite_edges": int(B.sum()),
        "n_isolated_cpgs": int((cpg_deg == 0).sum()),
        "mean_cpg_modules": round(float(cpg_deg.mean()), 3),
        "median_module_size": round(float(np.median(mod_sizes)), 2),
        "max_module_size": int(mod_sizes.max()),
    }
    return B, mod_names, stats


def rewire_bipartite_incidence(B: np.ndarray, seed: int, swaps_per_edge: int = 12) -> tuple[np.ndarray, float]:
    """Degree-preserving bipartite edge swaps preserving exact CpG degrees and module sizes."""
    n_cpg, n_mod = B.shape
    B_new = B.astype(np.int8, copy=True)
    edges = np.argwhere(B_new > 0)  # [E, 2]
    n_edges = len(edges)
    rng = np.random.default_rng(seed)
    if n_edges >= 2:
        n_trials = swaps_per_edge * n_edges
        for _ in range(n_trials):
            i1, i2 = rng.integers(0, n_edges, size=2)
            if i1 == i2:
                continue
            u1, m1 = edges[i1]
            u2, m2 = edges[i2]
            if u1 == u2 or m1 == m2:
                continue
            if B_new[u1, m2] == 0 and B_new[u2, m1] == 0:
                B_new[u1, m1] = 0
                B_new[u2, m2] = 0
                B_new[u1, m2] = 1
                B_new[u2, m1] = 1
                edges[i1, 1] = m2
                edges[i2, 1] = m1

    assert np.array_equal(B_new.sum(axis=1), B.astype(np.int64).sum(axis=1)), "CpG degrees changed"
    assert np.array_equal(B_new.sum(axis=0), B.astype(np.int64).sum(axis=0)), "Module sizes changed"
    inter = int(np.logical_and(B > 0, B_new > 0).sum())
    union = int(np.logical_or(B > 0, B_new > 0).sum())
    jaccard_sim = float(inter / max(union, 1))
    return B_new.astype(np.float32), jaccard_sim


def compute_low_corr_reference_features(
    X: np.ndarray,
    fit_rows: np.ndarray,
    target_row_sets: dict[str, np.ndarray],
    y_fit: np.ndarray,
    P2000_cols: np.ndarray,
    cgi_bin_id: np.ndarray,
    max_missing: float = 0.10,
    abs_corr_max: float = REF_ABS_CORR_MAX,
    max_per_bin: int = 500,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict]:
    """Compute 6-bin low-fitting-age-correlation reference summaries from fitting rows only.

    Selects CpGs outside ``P2000_cols`` with fitting missingness <= ``max_missing`` and
    fitting ``|r(CpG, F(age))| < abs_corr_max`` (capped deterministically to lowest |r| up to
    ``max_per_bin`` per CGI bin for compact memory/bundle provenance).
    """
    miss, mean_all, corr = nested_feature_stats(
        X, fit_rows, y_fit, np.arange(len(fit_rows)) % 2, device=device
    )
    miss_full = miss[-1]
    abs_r_full = np.abs(corr[-1])
    in_p2000 = np.zeros(len(miss_full), dtype=bool)
    in_p2000[P2000_cols] = True

    eligible = (~in_p2000) & (miss_full <= max_missing) & np.isfinite(abs_r_full) & (abs_r_full < abs_corr_max)
    ref_cols_by_bin: dict[int, np.ndarray] = {}
    for b_id in range(len(CGI_BINS)):
        cand = np.flatnonzero(eligible & (cgi_bin_id == b_id))
        if len(cand) > max_per_bin:
            order = np.argsort(abs_r_full[cand], kind="stable")[:max_per_bin]
            cand = np.sort(cand[order])
        ref_cols_by_bin[b_id] = cand.astype(np.int64)

    all_ref_cols = np.concatenate([ref_cols_by_bin[b] for b in range(len(CGI_BINS))])
    bin_slices: list[tuple[int, int]] = []
    pos = 0
    for b_id in range(len(CGI_BINS)):
        cnt = len(ref_cols_by_bin[b_id])
        bin_slices.append((pos, pos + cnt))
        pos += cnt

    raw_fit_ref = np.asarray(X[fit_rows][:, all_ref_cols], dtype=np.float64)
    c_ref = np.nanmean(raw_fit_ref, axis=0)
    s_ref = np.nanstd(raw_fit_ref, axis=0)
    s_ref = np.where(s_ref > 1e-8, s_ref, 1.0)

    def summarize_rows(rows: np.ndarray) -> np.ndarray:
        raw_m = np.asarray(X[rows][:, all_ref_cols], dtype=np.float64)
        fin = np.isfinite(raw_m)
        z_m = np.where(fin, (np.where(fin, raw_m, c_ref[None, :]) - c_ref[None, :]) / s_ref[None, :], 0.0)
        out_bins = np.zeros((len(rows), len(CGI_BINS)), dtype=np.float64)
        for b_id, (lo, hi) in enumerate(bin_slices):
            if hi <= lo:
                continue
            cnt_b = fin[:, lo:hi].sum(axis=1)
            sum_b = z_m[:, lo:hi].sum(axis=1)
            out_bins[:, b_id] = np.where(cnt_b >= MIN_FINITE_REF_PER_BIN, sum_b / np.maximum(cnt_b, 1), 0.0)
        return out_bins

    fit_bins = summarize_rows(fit_rows)
    mu_b = fit_bins.mean(axis=0)
    sd_b = fit_bins.std(axis=0)
    sd_b = np.where(sd_b > 1e-8, sd_b, 1.0)

    dev = torch.device(device)
    out_tensors: dict[str, torch.Tensor] = {
        "fit": torch.as_tensor(np.clip((fit_bins - mu_b) / sd_b, -5.0, 5.0), dtype=torch.float32, device=dev)
    }
    for k_name, r_idx in target_row_sets.items():
        tb = summarize_rows(r_idx)
        out_tensors[k_name] = torch.as_tensor(
            np.clip((tb - mu_b) / sd_b, -5.0, 5.0), dtype=torch.float32, device=dev
        )

    meta = {
        "n_ref_total": int(len(all_ref_cols)),
        "ref_counts_per_bin": {CGI_BINS[b]: int(len(ref_cols_by_bin[b])) for b in range(len(CGI_BINS))},
        "ref_cols_by_bin": {CGI_BINS[b]: ref_cols_by_bin[b].tolist() for b in range(len(CGI_BINS))},
        "abs_corr_max": abs_corr_max,
        "min_finite_per_bin": MIN_FINITE_REF_PER_BIN,
    }
    return out_tensors, meta


class BipartiteModuleClock(nn.Module):
    """Bipartite CpG <-> Module neural clock on S with linear/MLP skip and hidden activation hook."""

    def __init__(
        self,
        num_cpgs: int,
        incidence: np.ndarray | torch.Tensor,
        hidden: int = 32,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_covariates: int = 0,
        empty_edges: bool = False,
    ):
        super().__init__()
        self.num_cpgs = int(num_cpgs)
        self.num_covariates = int(num_covariates)
        self.empty_edges = bool(empty_edges)

        B_mat = torch.as_tensor(incidence, dtype=torch.float32)  # [N, M]
        num_mods = B_mat.shape[1]
        deg_cpg = B_mat.sum(dim=1, keepdim=True).clamp_min(1.0)
        deg_mod = B_mat.sum(dim=0, keepdim=True).clamp_min(1.0)
        # Normalized pooling CpG -> Module [M, N] and broadcast Module -> CpG [N, M]
        self.register_buffer("P_c2m", (B_mat / deg_mod).T.contiguous())
        self.register_buffer("P_m2c", (B_mat / deg_cpg).contiguous())

        self.val_proj = nn.Parameter(torch.randn(hidden) * 0.1)
        self.cpg_emb = nn.Parameter(torch.randn(num_cpgs, hidden) * 0.1)
        self.mod_emb = nn.Parameter(torch.randn(num_mods, hidden) * 0.05)

        self.c2m_lin = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(num_layers))
        self.m2c_lin = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(num_layers))
        self.c_norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(num_layers))
        self.m_norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)

        self.readout = nn.Parameter(torch.zeros(num_cpgs, hidden))
        self.skip = nn.Linear(num_cpgs, 1)
        if num_covariates > 0:
            self.cov_proj = nn.Parameter(torch.zeros(num_covariates, hidden))
            self.cov_skip = nn.Parameter(torch.zeros(num_covariates))

    def forward_with_modules(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pred [B], module_summary [B, M]) for optional fitting-only invariance penalty."""
        x_cpg = x[:, : self.num_cpgs]
        z_cov = x[:, self.num_cpgs : self.num_cpgs + self.num_covariates]

        h_c = x_cpg.unsqueeze(-1) * self.val_proj + self.cpg_emb.unsqueeze(0)  # [B, N, H]
        if self.num_covariates > 0:
            h_c = h_c + (z_cov @ self.cov_proj).unsqueeze(1)

        h_m = self.mod_emb.unsqueeze(0).expand(len(x), -1, -1)  # [B, M, H]
        if not self.empty_edges:
            for l_c2m, l_m2c, mn, cn in zip(self.c2m_lin, self.m2c_lin, self.m_norms, self.c_norms):
                # Pool CpGs -> Modules: [B, M, N] @ [B, N, H] -> [B, M, H]
                pooled_m = torch.einsum("mn,bnh->bmh", self.P_c2m, h_c)
                h_m = h_m + self.dropout(torch.relu(mn(l_c2m(pooled_m))))
                # Broadcast Modules -> CpGs: [N, M] @ [B, M, H] -> [B, N, H]
                back_c = torch.einsum("nm,bmh->bnh", self.P_m2c, h_m)
                h_c = h_c + self.dropout(torch.relu(cn(l_m2c(back_c))))
        else:
            # Self-update only when edges are empty (exact capacity/parameter control)
            for l_m2c, cn in zip(self.m2c_lin, self.c_norms):
                h_c = h_c + self.dropout(torch.relu(cn(l_m2c(h_c))))

        out = (h_c * self.readout.unsqueeze(0)).sum(dim=(1, 2)) + self.skip(x_cpg).squeeze(-1)
        if self.num_covariates > 0:
            out = out + z_cov @ self.cov_skip
        mod_act = h_m.mean(dim=-1) if not self.empty_edges else h_c.mean(dim=-1)
        return out, mod_act

    def forward(self, x: torch.Tensor, edge_index=None, edge_type=None) -> torch.Tensor:
        return self.forward_with_modules(x)[0]


def age_conditioned_cohort_penalty(
    acts: torch.Tensor,
    y_batch: torch.Tensor,
    cohort_ids_batch: torch.Tensor,
    min_cohort_n: int = 4,
) -> torch.Tensor:
    """Fitting-only age-residualized cohort-mean dispersion penalty (uses zero test labels/cohorts)."""
    B, D = acts.shape
    if B < 2 * min_cohort_n:
        return acts.new_tensor(0.0)
    # Residualize activations linearly against [1, y_batch] with 1e-3 ridge stabilization
    ones = torch.ones((B, 1), dtype=acts.dtype, device=acts.device)
    X_age = torch.cat([ones, y_batch.unsqueeze(1)], dim=1)  # [B, 2]
    gram = X_age.T @ X_age + 1e-3 * torch.eye(2, dtype=acts.dtype, device=acts.device)
    beta_age = torch.linalg.solve(gram, X_age.T @ acts)  # [2, D]
    acts_resid = acts - X_age @ beta_age  # [B, D]

    uniq_c, inv, counts = torch.unique(cohort_ids_batch, return_inverse=True, return_counts=True)
    valid_mask = counts >= min_cohort_n
    n_valid = int(valid_mask.sum().item())
    if n_valid < 2:
        return acts.new_tensor(0.0)

    c_sums = torch.zeros((len(uniq_c), D), dtype=acts.dtype, device=acts.device)
    c_sums.index_add_(0, inv, acts_resid)
    c_means = c_sums[valid_mask] / counts[valid_mask].to(acts.dtype).unsqueeze(1)
    return (c_means * c_means).mean()


def fit_module_or_mlp_model(
    model_builder,
    A_tr: torch.Tensor,
    y_tr: np.ndarray,
    cohorts_tr_int: torch.Tensor,
    A_va: torch.Tensor,
    age_va: np.ndarray,
    cohorts_va: np.ndarray,
    A_sc: torch.Tensor,
    y_mean: float,
    y_sd: float,
    coral_weights: tuple[float, ...],
    seed: int,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 250,
    patience: int = 30,
    batch: int = 128,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit model across ``coral_weights`` and pick best checkpoint/lambda strictly by validation cohort MAE."""
    dev = A_tr.device
    yt = torch.as_tensor((y_tr - y_mean) / y_sd, dtype=torch.float32, device=dev)

    best_overall_val = float("inf")
    best_va_f = None
    best_sc_f = None
    best_meta: dict = {}

    for lam in coral_weights:
        torch.manual_seed(seed)
        model = model_builder().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        def eval_split_f(A_in: torch.Tensor) -> np.ndarray:
            model.eval()
            with torch.no_grad():
                raw = model(A_in).detach().cpu().numpy().astype(np.float64)
            pred_f = y_mean + raw * y_sd
            if pred_f.shape != (len(A_in),) or not np.isfinite(pred_f).all():
                raise FloatingPointError("Module/MLP predictions must be a finite vector")
            if not np.isfinite(horvath_inverse(pred_f, ADULT_AGE)).all():
                raise FloatingPointError("Module/MLP age predictions must be finite")
            return pred_f

        va_yr0 = horvath_inverse(eval_split_f(A_va), ADULT_AGE)
        best_lam_val = cohort_mean_mae(va_yr0 - age_va, cohorts_va)
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_ep = -1
        wait = 0
        n = len(A_tr)

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, batch):
                idx = perm[i : i + batch]
                if hasattr(model, "forward_with_modules"):
                    pred_b, acts_b = model.forward_with_modules(A_tr[idx])
                else:
                    # MLPClock hidden activations for matched MLP CORAL control
                    x_in = A_tr[idx]
                    if model.num_covariates:
                        xc, zc = x_in[:, : model.num_inputs], x_in[:, model.num_inputs :]
                        h1 = model.net[0](xc) + (zc @ model.cov_in if model.cov_in is not None else 0.0)
                        acts_b = torch.relu(h1)
                        pred_b = model.net[1:](h1).squeeze(-1) + model.skip(xc).squeeze(-1) + zc @ model.cov_skip
                    else:
                        h1 = model.net[0](x_in)
                        acts_b = torch.relu(h1)
                        pred_b = model.net[1:](h1).squeeze(-1) + model.skip(x_in).squeeze(-1)

                mse = torch.nn.functional.mse_loss(pred_b, yt[idx])
                if lam > 0.0:
                    pen = age_conditioned_cohort_penalty(acts_b, yt[idx], cohorts_tr_int[idx])
                    loss = mse + lam * pen
                else:
                    loss = mse
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            va_yr = horvath_inverse(eval_split_f(A_va), ADULT_AGE)
            c_mae = cohort_mean_mae(va_yr - age_va, cohorts_va)
            if c_mae < best_lam_val - 1e-4:
                best_lam_val = c_mae
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        model.load_state_dict(best_state)
        va_f_final = eval_split_f(A_va)
        sc_f_final = eval_split_f(A_sc)
        if best_lam_val < best_overall_val - 1e-6:
            best_overall_val = best_lam_val
            best_va_f = va_f_final
            best_sc_f = sc_f_final
            best_meta = {
                "selected_coral_lam": lam,
                "best_epoch": best_ep,
                "val_cohort_mae": round(best_lam_val, 6),
            }

    assert best_va_f is not None and best_sc_f is not None
    return best_va_f, best_sc_f, best_meta


def run_unit(
    X: np.ndarray,
    cpg_names: list[str],
    samples: pd.DataFrame,
    cohorts: np.ndarray,
    donors: np.ndarray,
    folds: pd.DataFrame,
    annot: dict,
    fold_seed: int,
    outer_fold: int,
    n_reps: int,
    k: int,
    device: str,
) -> tuple[list[dict], pd.DataFrame]:
    """Run all Track 2 2x2 factorial arms and controls on one inner development unit."""
    t0 = time.time()
    prep, parts = prepare_inner_unit(
        X, cpg_names, samples, cohorts, donors, folds, fold_seed, outer_fold, val_group=0, k=k, device=device
    )
    fit_rows, va_rows, sc_rows = parts["fit"], parts["va"], parts["sc"]
    age_va, age_sc = parts["age_va"], parts["age_sc"]
    cohorts_fit, cohorts_va, cohorts_sc = parts["cohorts_fit"], parts["cohorts_va"], parts["cohorts_sc"]

    S_idx = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0).astype(np.int64)
    S_global = prep.cols[S_idx]
    dev = torch.device(device)

    B_real, mod_names, mod_stats = build_bipartite_modules_on_S(S_global, prep.cols, annot)
    gseed = graph_seed(fold_seed, outer_fold, rep=0, rotation=0)
    B_rew0, jacc0 = rewire_bipartite_incidence(B_real, seed=gseed + 101)
    B_rew1, jacc1 = rewire_bipartite_incidence(B_real, seed=gseed + 202)

    ref_tensors, ref_meta = compute_low_corr_reference_features(
        X,
        fit_rows,
        {"va": va_rows, "sc": sc_rows},
        prep.y_tr,
        prep.cols,
        annot["cgi_bin_id"],
        device=dev,
    )
    n_ref_cov = ref_tensors["fit"].shape[1]

    prep_S = subset_prep_with_graphs(prep, S_idx)
    A_tr_S, A_va_S, A_sc_S = prep_S.A_tr, prep_S.A_va, prep_S.A_t["sc"]
    A_tr_S_ref = torch.cat([A_tr_S, ref_tensors["fit"]], dim=1)
    A_va_S_ref = torch.cat([A_va_S, ref_tensors["va"]], dim=1)
    A_sc_S_ref = torch.cat([A_sc_S, ref_tensors["sc"]], dim=1)

    _, uniq_fit_inv = np.unique(cohorts_fit, return_inverse=True)
    cohorts_tr_int = torch.as_tensor(uniq_fit_inv, dtype=torch.long, device=dev)

    unit_rows: list[dict] = []
    pred_frames: list[pd.DataFrame] = []

    def record_arm(arm_name: str, va_yr: np.ndarray, sc_yr: np.ndarray, extra: dict) -> None:
        for split, pred, age in (("va", va_yr, age_va), ("sc", sc_yr, age_sc)):
            if np.asarray(pred).shape != np.asarray(age).shape or not np.isfinite(pred).all():
                raise FloatingPointError(f"Invalid age predictions for {arm_name}/{split}")
            if not np.isfinite(age).all():
                raise FloatingPointError(f"Nonfinite age targets for {arm_name}/{split}")
        unit_rows.append(
            {
                "fold_seed": fold_seed,
                "outer_fold": outer_fold,
                "arm": arm_name,
                "n_S": len(S_idx),
                **mod_stats,
                "rew0_jaccard": round(jacc0, 4),
                "rew1_jaccard": round(jacc1, 4),
                "n_ref_probes": ref_meta["n_ref_total"],
                "val_cohort_mae": round(cohort_mean_mae(va_yr - age_va, cohorts_va), 6),
                "val_pooled_mae": round(pooled_mae(va_yr - age_va), 6),
                "score_cohort_mae": round(cohort_mean_mae(sc_yr - age_sc, cohorts_sc), 6),
                "score_pooled_mae": round(pooled_mae(sc_yr - age_sc), 6),
                **extra,
            }
        )
        pred_frames.append(
            pd.DataFrame(
                {
                    "SampleID": samples.index[sc_rows],
                    "cohort": cohorts_sc,
                    "fold_seed": fold_seed,
                    "outer_fold": outer_fold,
                    "arm": arm_name,
                    "age": age_sc,
                    "pred": sc_yr,
                }
            )
        )

    # 1. ElasticNet baselines (unmodified P_2000 and P_2000 + 6 reference covariates)
    enet_va = horvath_inverse(prep.base["va"], ADULT_AGE)
    enet_sc = horvath_inverse(prep.base["sc"], ADULT_AGE)
    record_arm("enet", enet_va, enet_sc, {"uses_ref": False, "coral_mode": "none"})

    A_tr_full_ref = torch.cat([prep.A_tr, ref_tensors["fit"]], dim=1)
    A_va_full_ref = torch.cat([prep.A_va, ref_tensors["va"]], dim=1)
    A_sc_full_ref = torch.cat([prep.A_t["sc"], ref_tensors["sc"]], dim=1)
    pred_enet_ref, _, _ = fit_enet(A_tr_full_ref, prep.y_tr, A_va_full_ref, prep.y_va, prep.crossfit, prep.args)
    record_arm(
        "enet_ref",
        horvath_inverse(pred_enet_ref(A_va_full_ref), ADULT_AGE),
        horvath_inverse(pred_enet_ref(A_sc_full_ref), ADULT_AGE),
        {"uses_ref": True, "coral_mode": "none"},
    )

    # 2. Neural 2x2 factorial arms averaged across n_reps decoupled model seeds (in Horvath F(age) space)
    factorial_arms = [
        ("mlp_S", False, (0.0,), lambda cov: MLPClock(len(S_idx), num_covariates=cov)),
        ("mlp_S_ref", True, (0.0,), lambda cov: MLPClock(len(S_idx), num_covariates=cov)),
        ("mlp_S_coral", False, CORAL_GRID, lambda cov: MLPClock(len(S_idx), num_covariates=cov)),
        ("mlp_S_ref_coral", True, CORAL_GRID, lambda cov: MLPClock(len(S_idx), num_covariates=cov)),
        ("biomod_raw", False, (0.0,), lambda cov: BipartiteModuleClock(len(S_idx), B_real, num_covariates=cov)),
        ("biomod_rewired0_raw", False, (0.0,), lambda cov: BipartiteModuleClock(len(S_idx), B_rew0, num_covariates=cov)),
        ("biomod_rewired1_raw", False, (0.0,), lambda cov: BipartiteModuleClock(len(S_idx), B_rew1, num_covariates=cov)),
        ("biomod_empty_raw", False, (0.0,), lambda cov: BipartiteModuleClock(len(S_idx), B_real, num_covariates=cov, empty_edges=True)),
        ("biomod_ref", True, (0.0,), lambda cov: BipartiteModuleClock(len(S_idx), B_real, num_covariates=cov)),
        ("biomod_rewired0_ref", True, (0.0,), lambda cov: BipartiteModuleClock(len(S_idx), B_rew0, num_covariates=cov)),
        ("biomod_rewired1_ref", True, (0.0,), lambda cov: BipartiteModuleClock(len(S_idx), B_rew1, num_covariates=cov)),
        ("biomod_empty_ref", True, (0.0,), lambda cov: BipartiteModuleClock(len(S_idx), B_real, num_covariates=cov, empty_edges=True)),
        ("biomod_coral", False, CORAL_GRID, lambda cov: BipartiteModuleClock(len(S_idx), B_real, num_covariates=cov)),
        ("biomod_rewired0_coral", False, CORAL_GRID, lambda cov: BipartiteModuleClock(len(S_idx), B_rew0, num_covariates=cov)),
        ("biomod_rewired1_coral", False, CORAL_GRID, lambda cov: BipartiteModuleClock(len(S_idx), B_rew1, num_covariates=cov)),
        ("biomod_empty_coral", False, CORAL_GRID, lambda cov: BipartiteModuleClock(len(S_idx), B_real, num_covariates=cov, empty_edges=True)),
        ("biomod_ref_coral", True, CORAL_GRID, lambda cov: BipartiteModuleClock(len(S_idx), B_real, num_covariates=cov)),
        ("biomod_rewired0_ref_coral", True, CORAL_GRID, lambda cov: BipartiteModuleClock(len(S_idx), B_rew0, num_covariates=cov)),
        ("biomod_rewired1_ref_coral", True, CORAL_GRID, lambda cov: BipartiteModuleClock(len(S_idx), B_rew1, num_covariates=cov)),
        ("biomod_empty_ref_coral", True, CORAL_GRID, lambda cov: BipartiteModuleClock(len(S_idx), B_real, num_covariates=cov, empty_edges=True)),
    ]

    for arm_name, use_ref, c_grid, builder in factorial_arms:
        Dtr = A_tr_S_ref if use_ref else A_tr_S
        Dva = A_va_S_ref if use_ref else A_va_S
        Dsc = A_sc_S_ref if use_ref else A_sc_S
        n_cov = n_ref_cov if use_ref else 0
        arch_seed_tag = "mlp" if arm_name.startswith("mlp") else "gcn"

        va_f_reps, sc_f_reps, sel_lams = [], [], []
        for rep in range(n_reps):
            mseed = model_seed(arch_seed_tag, fold_seed, outer_fold, rep=rep, rotation=0)
            va_f_r, sc_f_r, meta_r = fit_module_or_mlp_model(
                lambda b=builder, nc=n_cov: b(nc),
                Dtr,
                prep_S.y_tr,
                cohorts_tr_int,
                Dva,
                age_va,
                cohorts_va,
                Dsc,
                prep_S.y_mean,
                prep_S.y_sd,
                coral_weights=c_grid,
                seed=mseed,
            )
            va_f_reps.append(va_f_r)
            sc_f_reps.append(sc_f_r)
            sel_lams.append(meta_r["selected_coral_lam"])

        va_ens = horvath_inverse(np.mean(va_f_reps, axis=0), ADULT_AGE)
        sc_ens = horvath_inverse(np.mean(sc_f_reps, axis=0), ADULT_AGE)
        record_arm(
            arm_name,
            va_ens,
            sc_ens,
            {
                "uses_ref": use_ref,
                "coral_mode": "tuned" if len(c_grid) > 1 else "none",
                "mean_selected_coral_lam": round(float(np.mean(sel_lams)), 4),
            },
        )

    print(
        f"Track2 s{fold_seed} f{outer_fold}: |S|={len(S_idx)}, M={mod_stats['n_modules']} modules, "
        f"rew_jacc={jacc0:.3f}/{jacc1:.3f} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    prov = {
        "fold_seed": fold_seed,
        "outer_fold": outer_fold,
        "module_names": mod_names,
        "module_sizes": B_real.sum(axis=0).astype(int).tolist(),
        "ref_cpgs_by_bin": {
            b_k: [cpg_names[int(ci)] for ci in c_list] for b_k, c_list in ref_meta["ref_cols_by_bin"].items()
        },
    }
    return unit_rows, pd.concat(pred_frames, ignore_index=True), prov


def summarize_track2(units_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize Track 2 arms and paired contrasts isolating topology, reference probes, and CORAL."""
    cols = ["score_cohort_mae", "score_pooled_mae", "val_cohort_mae"]
    summ = units_df.groupby("arm", sort=False)[cols].agg(["mean", "std"]).round(5)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index().assign(n_units=units_df.groupby("arm", sort=False).size().to_numpy())

    wide = units_df.pivot_table(index=["fold_seed", "outer_fold"], columns="arm", values="score_cohort_mae")
    pairs = [
        ("biomod_raw", "mlp_S"),
        ("biomod_raw", "biomod_rewired0_raw"),
        ("biomod_raw", "biomod_empty_raw"),
        ("biomod_ref", "mlp_S_ref"),
        ("biomod_ref", "biomod_rewired0_ref"),
        ("biomod_ref", "biomod_empty_ref"),
        ("biomod_coral", "mlp_S_coral"),
        ("biomod_coral", "biomod_rewired0_coral"),
        ("biomod_ref_coral", "mlp_S_ref_coral"),
        ("biomod_ref_coral", "biomod_rewired0_ref_coral"),
        ("biomod_ref_coral", "biomod_rewired1_ref_coral"),
        ("biomod_ref_coral", "biomod_empty_ref_coral"),
        ("mlp_S_ref", "mlp_S"),
        ("enet_ref", "enet"),
    ]
    p_rows = []
    for arm, ref in pairs:
        if arm in wide.columns and ref in wide.columns:
            d = (wide[arm] - wide[ref]).dropna()
            p_rows.append(
                {
                    "arm": arm,
                    "reference": ref,
                    "scale": "score_cohort_mae",
                    "n_units": len(d),
                    "mean_diff": round(float(d.mean()), 5),
                    "sd_diff": round(float(d.std()), 5),
                    "units_arm_lower_mae": int((d < 0).sum()),
                }
            )
    return summ, pd.DataFrame(p_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-reps", type=int, default=3, help="decoupled model/graph seed reps per unit")
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--resume", action="store_true", help="resume from per-unit checkpoints")
    ap.add_argument("--out-tag", required=True)
    opts = ap.parse_args()

    out = RESULTS_DIR / f"bio_module_deconf{opts.out_tag}"
    commit_sha = git_commit()
    lock_spec = {
        "track": "track2_bio_module_deconf",
        "seeds": [int(x) for x in opts.seeds],
        "folds": [int(x) for x in opts.folds],
        "n_reps": int(opts.n_reps),
        "k": int(opts.k),
        "commit": commit_sha,
    }
    units_root = prepare_or_resume_run_dir(out, bool(opts.resume), lock_spec)

    t0 = time.time()
    X, cpg_names, samples = load_common_matrix(mmap=True)
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    annot = load_annotation_tables(cpg_names)

    all_row_frames: list[pd.DataFrame] = []
    for s in opts.seeds:
        for f in opts.folds:
            udir = units_root / f"s{int(s)}_f{int(f)}"
            if opts.resume and (udir / "DONE").exists():
                print(f"Skipping completed unit s{s} f{f} (DONE marker present)", flush=True)
                all_row_frames.append(pd.read_csv(udir / "rows.csv"))
                continue
            u_rows, p_df, prov = run_unit(
                X, cpg_names, samples, cohorts, donors, folds, annot, s, f, opts.n_reps, opts.k, str(opts.device)
            )
            u_df = pd.DataFrame(u_rows)
            atomic_write_csv(u_df, udir / "rows.csv")
            atomic_write_csv(p_df, udir / "predictions.csv.gz")
            atomic_write_json(prov, udir / "provenance.json")
            mark_unit_done(udir, {"fold_seed": int(s), "outer_fold": int(f)})
            all_row_frames.append(u_df)
            atomic_write_csv(pd.concat(all_row_frames, ignore_index=True), out / "units.csv")

    units_df = pd.concat(all_row_frames, ignore_index=True)
    summ_df, paired_df = summarize_track2(units_df)
    atomic_write_csv(units_df, out / "units.csv")
    atomic_write_csv(summ_df, out / "summary.csv")
    atomic_write_csv(paired_df, out / "paired.csv")
    pred_parts = [pd.read_csv(units_root / f"s{int(s)}_f{int(f)}" / "predictions.csv.gz") for s in opts.seeds for f in opts.folds]
    atomic_write_csv(pd.concat(pred_parts, ignore_index=True), out / "predictions.csv.gz")
    atomic_write_json(
        {
            **vars(opts),
            "device": str(opts.device),
            "cgi_bins": list(CGI_BINS),
            "coral_grid": list(CORAL_GRID),
            "ref_abs_corr_max": REF_ABS_CORR_MAX,
            "min_finite_ref_per_bin": MIN_FINITE_REF_PER_BIN,
            "commit": commit_sha,
            "torch": torch.__version__,
            "runtime_min": round((time.time() - t0) / 60.0, 2),
            "command": " ".join([sys.executable, *sys.argv]),
        },
        out / "config.json",
    )
    print("\n=== Track 2 Summary ===")
    print(summ_df.to_string(index=False))
    print("\n=== Track 2 Paired Contrasts ===")
    print(paired_df.to_string(index=False))
    print(f"Track 2 complete in {(time.time() - t0) / 60.0:.2f} min")


if __name__ == "__main__":
    main()
