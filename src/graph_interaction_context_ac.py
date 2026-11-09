"""Closed-form graph interaction corrections to a frozen compact MLP.

Exploratory inner development experiment; this module does not authorize a run.
No outer-test row is loaded. One unchanged E4 MLP trajectory supplies both
historical checkpoint selectors. Eight full-rank ridge correction blocks use
only the frozen pooled-selected checkpoint and pooled validation MAE in years.
Primary: real products empirically residualized against their own [1,x_S**2].
Raw real products are a prespecified secondary candidate with matched rewires.
Only generated data are used by --self-check-only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import outside_pc_context_ac as e4
from baseline_elasticnet import prepare_design
from bipartite_gates_ac import partition_anchor_edges, rewire_bipartite_outside
from build_common_cpgs import load_common_matrix
from config import RESULTS_DIR, default_device
from data import donor_ids, horvath_inverse, study_groups
from enet_support_ac import cohort_mean_mae, git_commit
from gcn_subset_controls_ac import cpg_list_sha256
from gnn_models import MLPClock
from selection_metric_ac import (
    ENET_ARMS, evaluate_enet_selectors, fit_nn_dual, prepare_fold_with_enet_capture,
)
from splits import make_folds
from train_gnn import build_parser, check_finite, fit_one, model_seed, predict_nn

BLAS_THREADS = 4
SCALE_FLOOR = 1e-6
REWIRE_SEED_BASES = (70_000, 80_000)
SWAPS_PER_EDGE = 10
PINNED_HELPERS = {
    "outside_pc_context_ac.py": "4fbf81be6f7afd4e4e28cb8dde183c9e99ce150b6c17e1315522f8fbca62d786",
    "selection_metric_ac.py": "acb5263090eb0cac9fddf38533075c5c8542fe8e67a50f58de0235a5aaf4c8cd",
    "bipartite_gates_ac.py": "b1f23e06d2d02440349bb1b9fce0576f4e902b1258268f04a55515eee06657ac",
}
HEADS = (
    ("mlp_S_ridge_neigh_linear", "out_linear"),
    ("mlp_S_ridge_neigh_product", "out_product"),
    ("mlp_S_ridge_neigh_resid_product", "out_resid_product"),
    ("mlp_S_ridge_neigh_product_rew0", "out_product_rew0"),
    ("mlp_S_ridge_neigh_product_rew1", "out_product_rew1"),
    ("mlp_S_ridge_neigh_resid_product_rew0", "out_resid_product_rew0"),
    ("mlp_S_ridge_neigh_resid_product_rew1", "out_resid_product_rew1"),
    ("mlp_S_ridge_square", "square"),
)
SELECTORS = ("sel_pooled", "sel_cohort")
RIDGE_GRID = (None,) + tuple(float(10.0 ** exponent) for exponent in range(4, -5, -1))
REFERENCE_ARMS = ENET_ARMS + tuple(f"mlp_S__{sel}" for sel in SELECTORS)
ARMS = REFERENCE_ARMS + tuple(f"{name}__sel_pooled" for name, _ in HEADS)
assert len(ARMS) == 13 and len(RIDGE_GRID) == 10


def utc_now():
    """Return a timestamp read from the UTC clock."""
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path):
    """Hash an explicitly named local artifact."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_hash(value):
    """Hash array shape, dtype and exact contiguous contents."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    a = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(json.dumps([list(a.shape), a.dtype.str], separators=(",", ":")).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def ordered_hash(values):
    """Hash ordered identifiers without an ambiguous delimiter encoding."""
    return hashlib.sha256(json.dumps(list(map(str, values)), separators=(",", ":")).encode()).hexdigest()


def source_hashes():
    """Record every currently imported first-party Python source in src."""
    here = Path(__file__).resolve()
    paths = {here}
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.parent == here.parent and path.suffix == ".py":
                paths.add(path)
    return {p.name: sha256(p) for p in sorted(paths)}


def mapping_hash(mapping):
    """Hash a canonical JSON mapping for a launch-time dependency pin."""
    return hashlib.sha256(json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    """Atomically write finite JSON to a new experiment's artifact directory."""
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def parameter_hash(model, shared_only=False):
    """Hash named initial parameters, optionally excluding the zero context path."""
    values = {}
    for name, value in model.named_parameters():
        if not shared_only or name not in {"cov_in", "cov_skip"}:
            values[name] = array_hash(value)
    return mapping_hash(values)


def validate_edges(edges, n_total, support):
    """Validate a simple directed outside-to-support graph and return exact degrees."""
    edges = np.asarray(edges)
    if edges.dtype != np.int64 or edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("edges must be an int64 [E,2] array")
    if len(edges) and (edges.min() < 0 or edges.max() >= n_total):
        raise ValueError("edge endpoint outside screened panel")
    inside = np.zeros(n_total, dtype=bool)
    inside[support] = True
    if len(edges) and (inside[edges[:, 0]].any() or not inside[edges[:, 1]].all()):
        raise ValueError("edge is not outside-S to S")
    if len(np.unique(edges, axis=0)) != len(edges):
        raise ValueError("duplicate directed edge")
    src = np.bincount(edges[:, 0], minlength=n_total)
    dst = np.bincount(edges[:, 1], minlength=n_total)
    return src.astype(np.int64), dst.astype(np.int64)


def make_graphs(edge_index, n_total, support, seed, fold):
    """Reuse E1's filtered topology and independent simple double-edge-swap controls."""
    real, _ = partition_anchor_edges(edge_index, n_total, support)
    real = np.ascontiguousarray(real, dtype=np.int64)
    src_ref, dst_ref = validate_edges(real, n_total, support)
    if len(real) < 2:
        raise ValueError("outside graph has fewer than two edges")
    graphs = {"real": real}
    info = {"real": {"rewire_seed": -1, "swaps_tried": 0, "swaps_accepted": 0}}
    for repeat, base in enumerate(REWIRE_SEED_BASES):
        key = f"rew{repeat}"
        rseed = base + 1000 * seed + fold
        edges, diagnostics = rewire_bipartite_outside(
            real, n_total, support, seed=rseed, swaps_per_edge=SWAPS_PER_EDGE,
        )
        graphs[key] = np.ascontiguousarray(edges, dtype=np.int64)
        info[key] = {**diagnostics, "rewire_seed": rseed}
    original = set(map(tuple, real.tolist()))
    arrays, records = {}, []
    for key, edges in graphs.items():
        src, dst = validate_edges(edges, n_total, support)
        if not np.array_equal(src, src_ref) or not np.array_equal(dst, dst_ref):
            raise ValueError("rewiring changed source use or target degrees")
        overlap = len(original.intersection(map(tuple, edges.tolist()))) / len(real)
        if key != "real" and (info[key]["swaps_accepted"] < 1 or overlap == 1.0):
            raise ValueError("rewired control did not change the graph")
        arrays[f"edges_{key}"] = edges
        arrays[f"source_degree_{key}"] = src
        arrays[f"target_degree_{key}"] = dst
        records.append({
            "seed": int(seed), "fold": int(fold), "graph_kind": key,
            **info[key], "edge_count": len(edges), "distinct_pairs": len(edges),
            "duplicate_fraction": 0.0, "source_usage_preserved": True,
            "target_degree_preserved": True, "real_edge_overlap_frac": overlap,
            "isolated_anchors": int((dst[support] == 0).sum()),
            "edges_sha256": array_hash(edges), "source_degree_sha256": array_hash(src),
            "target_degree_sha256": array_hash(dst),
        })
    overlap_rew = len(set(map(tuple, graphs["rew0"].tolist())).intersection(
        map(tuple, graphs["rew1"].tolist()))) / len(real)
    if overlap_rew == 1.0:
        raise ValueError("the two fixed rewires are identical; no redraw is permitted")
    for record in records:
        record["rew0_rew1_overlap_frac"] = overlap_rew
    return graphs, arrays, records


def neighbor_mean(design, edges, n_total, support):
    """Return unsigned unweighted outside means; isolated anchor columns stay zero."""
    _, target_degree = validate_edges(edges, n_total, support)
    matrix = np.zeros((n_total, len(support)), dtype=np.float64)
    local = {int(global_column): j for j, global_column in enumerate(support)}
    for source, target in edges:
        matrix[source, local[int(target)]] = 1.0 / target_degree[target]
    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
        return tuple(np.asarray(x, dtype=np.float64) @ matrix for x in design)


def fit_block(raw_blocks, kind, square_blocks=None):
    """Project products on their own square if requested, then fit column scaling."""
    blocks = tuple(np.array(x, dtype=np.float64, copy=True) for x in raw_blocks)
    if any(x.ndim != 2 or x.shape[1] != blocks[0].shape[1] or not np.isfinite(x).all() for x in blocks):
        raise ValueError("invalid correction feature blocks")
    arrays, diag = {}, {"context_kind": kind, "source_dim": int(blocks[0].shape[1]),
                        "projection": "own_intercept_and_square" if square_blocks is not None else "none"}
    if square_blocks is not None:
        square = tuple(np.asarray(x, dtype=np.float64) for x in square_blocks)
        if any(q.shape != h.shape or not np.isfinite(q).all() for q, h in zip(square, blocks)):
            raise ValueError("invalid square projection blocks")
        h_mean, q_mean = blocks[0].mean(axis=0), square[0].mean(axis=0)
        hc, qc = blocks[0] - h_mean, square[0] - q_mean
        denominator = np.square(qc).sum(axis=0)
        slope = np.divide((hc * qc).sum(axis=0), denominator,
                          out=np.zeros_like(denominator), where=denominator > 0)
        intercept = h_mean - slope * q_mean
        blocks = tuple(h - (intercept + q * slope) for h, q in zip(blocks, square))
        residual_centered = blocks[0] - blocks[0].mean(axis=0)
        denom_corr = np.linalg.norm(residual_centered, axis=0) * np.linalg.norm(qc, axis=0)
        original_norm = np.linalg.norm(hc, axis=0) * np.linalg.norm(qc, axis=0)
        valid = denom_corr > np.maximum(1e-12, 1e-10 * original_norm)
        correlations = np.divide((residual_centered * qc).sum(axis=0), denom_corr,
                                 out=np.zeros_like(denom_corr), where=valid)
        orthogonality = float(np.abs(correlations[valid]).max()) if valid.any() else 0.0
        if orthogonality > 1e-8:
            raise ValueError("fitting product residual is not orthogonal to its own square")
        arrays.update({"product_center": h_mean, "square_center": q_mean,
                       "projection_slope": slope, "projection_intercept": intercept})
        diag.update({"projection_constant_square_columns": int((denominator == 0).sum()),
                     "projection_valid_correlation_columns": int(valid.sum()),
                     "projection_max_abs_square_corr": orthogonality,
                     "projection_max_abs_residual_mean": float(np.abs(blocks[0].mean(axis=0)).max())})
    center = blocks[0].mean(axis=0)
    raw_sd = blocks[0].std(axis=0, ddof=0)
    scale = np.maximum(raw_sd, SCALE_FLOOR)
    normalized = tuple((x - center) / scale for x in blocks)
    constant = raw_sd == 0
    for value in normalized:
        value[:, constant] = 0.0
    arrays.update({"column_center": center, "column_raw_sd": raw_sd, "column_scale": scale,
                   "column_constant": constant.astype(np.uint8),
                   "column_floored": (raw_sd < SCALE_FLOOR).astype(np.uint8)})
    if any(not np.isfinite(x).all() for x in (*normalized, *arrays.values())):
        raise FloatingPointError("non-finite correction transform")
    diag.update({"constant_columns": int((raw_sd == 0).sum()),
                 "floored_columns": int((raw_sd < SCALE_FLOOR).sum()),
                 "fit_score_max_abs_mean": float(np.abs(normalized[0].mean(axis=0)).max()),
                 "transform_sha256": mapping_hash({key: array_hash(value) for key, value in arrays.items()}),
                 "fit_features_sha256": array_hash(normalized[0])})
    return normalized, diag, arrays


def build_blocks(prep, support, graphs):
    """Build all eight correction blocks with no age or validation-label argument."""
    designs = tuple(x.detach().cpu().numpy().astype(np.float64, copy=True)
                    for x in (prep.A_tr, prep.A_va, prep.A_t["sc"]))
    anchors = tuple(x[:, support] for x in designs)
    squares = tuple(x * x for x in anchors)
    means = {key: neighbor_mean(designs, edges, designs[0].shape[1], support) for key, edges in graphs.items()}
    products = {key: tuple(x * m for x, m in zip(anchors, value)) for key, value in means.items()}
    output, records, arrays = {}, [], {}
    for _, kind in HEADS:
        graph_key = "rew0" if kind.endswith("rew0") else "rew1" if kind.endswith("rew1") else "real"
        raw = squares if kind == "square" else means["real"] if kind == "out_linear" else products[graph_key]
        projection = squares if "resid_product" in kind else None
        values, record, transform = fit_block(raw, kind, projection)
        output[kind] = values
        records.append(record)
        arrays.update({f"{kind}__{key}": value for key, value in transform.items()})
        if "product" in kind:
            h = raw[0] - raw[0].mean(axis=0)
            q = squares[0] - squares[0].mean(axis=0)
            denominator = np.linalg.norm(h, axis=0) * np.linalg.norm(q, axis=0)
            valid = denominator > 1e-12
            correlation = np.divide((h * q).sum(axis=0), denominator,
                                    out=np.zeros_like(denominator), where=valid)
            arrays[f"{kind}__raw_product_square_corr"] = correlation
            arrays[f"{kind}__raw_product_square_corr_valid"] = valid.astype(np.uint8)
            record["raw_product_square_valid_columns"] = int(valid.sum())
            record["raw_product_square_mean_abs_corr"] = float(np.abs(correlation[valid]).mean()) if valid.any() else None
    return output, records, arrays


def fit_ridge_path(z_fit, residual, z_val, base_val_transformed, age_val, y_sd, off_val_predictions):
    """Solve all positive ridge penalties once per block; select by validation-year MAE."""
    n, p = z_fit.shape
    if n == 0 or p == 0 or any(not np.isfinite(x).all() for x in (z_fit, residual, z_val)):
        raise ValueError("invalid ridge inputs")
    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
        gram = z_fit.T @ z_fit / n
        rhs = z_fit.T @ residual / n
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        projected_rhs = eigenvectors.T @ rhs
        coefficients = np.zeros((len(RIDGE_GRID), p), dtype=np.float64)
        records = []
        for index, penalty in enumerate(RIDGE_GRID):
            if penalty is not None:
                denominator = eigenvalues + penalty
                if np.any(denominator <= 0):
                    raise ValueError("ridge normal equation is not positive definite")
                coefficients[index] = eigenvectors @ (projected_rhs / denominator)
            beta = coefficients[index]
            fit_correction, val_correction = z_fit @ beta, z_val @ beta
            errors = residual - fit_correction
            data_loss = float(np.square(errors).mean() / 2)
            penalty_loss = 0.0 if penalty is None else float(penalty * np.square(beta).sum() / 2)
            val_predictions = off_val_predictions if penalty is None else horvath_inverse(base_val_transformed + y_sd * val_correction)
            val_mae = float(np.abs(val_predictions - age_val).mean())
            gradient = None if penalty is None else gram @ beta + penalty * beta - rhs
            stationarity = None if gradient is None else float(np.abs(gradient).max())
            relative = None if gradient is None else float(np.linalg.norm(gradient) / max(np.linalg.norm(rhs), 1e-30))
            if relative is not None and relative > 1e-7:
                raise ValueError("ridge solution fails its relative stationarity check")
            records.append({"candidate_index": index, "candidate": "off" if penalty is None else f"ridge_{penalty:g}",
                            "ridge_lambda": penalty, "fit_data_loss": data_loss, "fit_penalty": penalty_loss,
                            "fit_objective": data_loss + penalty_loss, "stationarity_max_abs": stationarity,
                            "stationarity_relative_l2": relative, "val_mae_pooled": val_mae,
                            "coefficient_l2": float(np.linalg.norm(beta)),
                            "fit_correction_rms": float(np.sqrt(np.square(fit_correction).mean())),
                            "val_correction_rms": float(np.sqrt(np.square(val_correction).mean())),
                            "gram_min_eigenvalue": float(eigenvalues[0]), "gram_max_eigenvalue": float(eigenvalues[-1]),
                            "residual_fit_mean": float(residual.mean())})
    if (not np.isfinite(coefficients).all()
            or any(not np.isfinite(value) for record in records for value in record.values()
                   if isinstance(value, (int, float)))):
        raise FloatingPointError("non-finite ridge path")
    selected = int(np.argmin([record["val_mae_pooled"] for record in records]))
    for record in records:
        record["selected"] = record["candidate_index"] == selected
    return coefficients, records, selected


def transformed_base(model, design, mean, sd, eval_batch):
    """Preserve inherited float32 multiply followed by float64 offset exactly."""
    raw = predict_nn(model, design, (None, None), eval_batch).cpu().numpy()
    return np.full(len(design), mean) + raw * sd


def membership_records(prep, cpg_names, samples, cohorts, fit, va, sc, support, seed, fold):
    """Save ordered screened identities and all inner row memberships for independent audit."""
    n_total = prep.A_tr.shape[1]
    outside = np.setdiff1d(np.arange(n_total, dtype=np.int64), support)
    columns = pd.Index(cpg_names).get_indexer(prep.cpgs).astype(np.int64)
    if (columns < 0).any() or len(set(columns)) != n_total:
        raise ValueError("screened CpG identity mapping is not unique")
    member = {"seed": int(seed), "fold": int(fold), "screen_cpgs": list(map(str, prep.cpgs)),
              "screen_global_columns": columns.tolist(), "support_positions": support.tolist(),
              "outside_positions": outside.tolist(), "n_screen": int(n_total),
              "cpg_sha256_S": cpg_list_sha256(prep.cpgs, support), "cpg_sha256_O": cpg_list_sha256(prep.cpgs, outside),
              "screen_sha256": ordered_hash(prep.cpgs), "target_mean": float(prep.y_mean), "target_sd": float(prep.y_sd)}
    arrays = {"screen_cpgs": np.asarray(prep.cpgs, dtype=str), "screen_global_columns": columns,
              "support_positions": support, "outside_positions": outside}
    for label, rows in (("fit", fit), ("validation", va), ("scoring", sc)):
        member[f"{label}_rows"] = rows.tolist()
        member[f"{label}_sample_ids"] = list(map(str, samples.index[rows]))
        member[f"{label}_cohorts"] = list(map(str, cohorts[rows]))
        member[f"{label}_rows_sha256"] = array_hash(rows.astype(np.int64))
        arrays[f"{label}_rows"] = rows.astype(np.int64)
    common = {"n_fit": len(fit), "n_val": len(va), "n_score": len(sc),
              "n_val_cohorts": len(set(cohorts[va])), "n_score_cohorts": len(set(cohorts[sc])),
              "n_S": len(support), "n_O": len(outside), "cpg_sha256_S": member["cpg_sha256_S"],
              "cpg_sha256_O": member["cpg_sha256_O"], "screen_sha256": member["screen_sha256"]}
    return member, arrays, common


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args):
    """Fit one unchanged MLP and eight convex heads without scoring-based selection."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    outer = folds[f"lso_s{seed}"].to_numpy()
    tr_all = np.flatnonzero(outer != fold)
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    va, sc, fit = tr_all[hold == 0], tr_all[hold == 1], tr_all[hold >= 2]
    for a, b in ((fit, va), (fit, sc), (va, sc)):
        if set(cohorts[a]) & set(cohorts[b]):
            raise ValueError("fitting/validation/scoring cohorts overlap")

    def scoring_design(cols, fill, center, scale, tf=None):
        """Transform scoring features with fitting-only quantities."""
        return prepare_design(X, sc, cols, fill, center, scale, device=args.device)[0].float()

    prep, alphas, native_path = prepare_fold_with_enet_capture(
        X, cpg_names, fit, va, {"sc": scoring_design}, "random", cohorts, donors, age, seed, fold, args,
    )
    native_reference, _ = fit_one(prep, "enet", args)
    predictions, infos = evaluate_enet_selectors(prep, alphas, native_path, cohorts[va], cohorts[sc], age[sc])
    if not np.array_equal(predictions[ENET_ARMS[0]], native_reference["sc"]):
        raise ValueError("captured native EN prediction differs from inherited reference")
    n_total = int(prep.A_tr.shape[1])
    support = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0).astype(np.int64)
    if len(support) < 1 or not np.isfinite(prep.y_sd) or prep.y_sd <= 0:
        raise ValueError("empty support or invalid target scale")
    membership, arrays, common = membership_records(prep, cpg_names, samples, cohorts, fit, va, sc, support, seed, fold)
    index = torch.as_tensor(support, dtype=torch.long, device=args.device)
    designs = (prep.A_tr[:, index], prep.A_va[:, index], prep.A_t["sc"][:, index])
    mseed = model_seed("mlp", seed, fold)
    torch.manual_seed(mseed)
    model = MLPClock(len(support), dropout=args.dropout).to(args.device)
    initial_hash = parameter_hash(model)
    n_params = sum(p.numel() for p in model.parameters())
    offsets = [np.full(len(rows), prep.y_mean) for rows in (fit, va, sc)]
    start = time.monotonic()
    pred_p, pred_c, info_p, info_c, model_p, model_c = fit_nn_dual(
        model, (None, None), designs[0], prep.y_tr, designs[1], prep.age_va, cohorts[va], designs[2],
        *offsets, prep.y_sd, args, seed=mseed,
    )
    fit_seconds = time.monotonic() - start
    for info in infos:
        info.update({"context_kind": "full_enet", "q": 0, "source_dim": n_total,
                     "n_inputs": n_total, "n_params": n_total + 1, "basis_sha256": "none",
                     "transform_sha256": "none", "var_explained_frac": None,
                     "cov_in_fro_norm": 0.0, "cov_skip_l2_norm": 0.0})
    for selector, pred, selected_info in zip(SELECTORS, (pred_p, pred_c), (info_p, info_c)):
        arm = f"mlp_S__{selector}"
        predictions[arm] = pred
        error = pred - age[sc]
        infos.append({"seed": int(seed), "fold": int(fold), "arm": arm, "base_model": "mlp_S",
                      "trajectory": "mlp_S", "numerical_repeat": 0, "selector": selector,
                      "mseed": int(mseed), "n_inputs": len(support), "n_params": n_params,
                      "fit_s": fit_seconds, "context_kind": "none", "q": 0, "source_dim": 0,
                      "basis_sha256": "none", "transform_sha256": "none", "var_explained_frac": 0.0,
                      "basis_ortho_max_err": 0.0, "fit_score_max_abs_mean": 0.0,
                      "fit_score_max_abs_sd_err": 0.0, "cov_in_fro_norm": 0.0, "cov_skip_l2_norm": 0.0,
                      "initial_state_sha256": initial_hash, **selected_info,
                      "score_mae": float(np.abs(error).mean()), "score_mae_cohort": cohort_mean_mae(error, cohorts[sc])})
    backbone_hash = parameter_hash(model_p)
    base_fit = transformed_base(model_p, designs[0], prep.y_mean, prep.y_sd, args.eval_batch)
    base_val = transformed_base(model_p, designs[1], prep.y_mean, prep.y_sd, args.eval_batch)
    base_val_years = horvath_inverse(base_val)
    if float(np.abs(base_val_years - prep.age_va).mean()) != info_p["val_mae_pooled"]:
        raise ValueError("frozen baseline validation prediction does not reproduce selected checkpoint")
    residual = (np.asarray(prep.y_tr, dtype=np.float64) - base_fit) / prep.y_sd
    graphs, graph_arrays, graph_records = make_graphs(prep.graphs(0)["comethyl"][0], n_total, support, seed, fold)
    arrays.update(graph_arrays)
    blocks, context_records, transform_arrays = build_blocks(prep, support, graphs)
    arrays.update(transform_arrays)
    context_by_kind = {row["context_kind"]: row for row in context_records}
    graph_by_kind = {row["graph_kind"]: row for row in graph_records}
    choices, path_records = {}, []
    # Only fitting and validation inputs enter each candidate path and selector.
    for name, kind in HEADS:
        coefficients, records, selected = fit_ridge_path(
            blocks[kind][0], residual, blocks[kind][1], base_val, prep.age_va, prep.y_sd, base_val_years,
        )
        choices[kind] = (coefficients[selected], records[selected])
        arrays[f"{kind}__coefficient_path"] = coefficients
        arrays[f"{kind}__selected_coefficients"] = coefficients[selected].copy()
        for record in records:
            record.update({"seed": int(seed), "fold": int(fold), "arm": f"{name}__sel_pooled", "context_kind": kind})
        path_records.extend(records)
        context_by_kind[kind].update({"selected_candidate_index": selected,
                                     "selected_coefficients_sha256": array_hash(coefficients[selected]),
                                     "coefficient_path_sha256": array_hash(coefficients)})
    # No correction scoring prediction is made until all eight validation choices are fixed.
    base_score = transformed_base(model_p, designs[2], prep.y_mean, prep.y_sd, args.eval_batch)
    if not np.array_equal(horvath_inverse(base_score), pred_p):
        raise ValueError("frozen baseline scoring prediction does not reproduce original")
    for name, kind in HEADS:
        beta, selected = choices[kind]
        off = selected["candidate_index"] == 0
        correction = blocks[kind][2] @ beta
        pred = pred_p.copy() if off else horvath_inverse(base_score + prep.y_sd * correction)
        val_pred = base_val_years if off else horvath_inverse(base_val + prep.y_sd * (blocks[kind][1] @ beta))
        arm = f"{name}__sel_pooled"
        check_finite(arm, {"sc": pred}, seed, fold)
        predictions[arm] = pred
        error = pred - age[sc]
        graph_kind = "none" if kind == "square" else "rew0" if kind.endswith("rew0") else "rew1" if kind.endswith("rew1") else "real"
        infos.append({"seed": int(seed), "fold": int(fold), "arm": arm, "base_model": name,
                      "trajectory": "fixed_mlp_S_plus_ridge", "numerical_repeat": 0, "selector": "sel_pooled",
                      "mseed": int(mseed), "backbone_arm": "mlp_S__sel_pooled", "backbone_sha256": backbone_hash,
                      "base_best_epoch": info_p["best_epoch"], "base_epochs_run": info_p["epochs_run"],
                      "n_inputs": len(support), "n_params": n_params + len(support),
                      "backbone_n_params": n_params, "n_correction_features": len(support),
                      "trainable_backbone_params": 0, "q": 0, "basis_sha256": "none",
                      **context_by_kind[kind], "graph_kind": graph_kind,
                      "edges_sha256": "none" if graph_kind == "none" else graph_by_kind[graph_kind]["edges_sha256"],
                      "ridge_candidate_index": selected["candidate_index"], "ridge_lambda": selected["ridge_lambda"],
                      "correction_enabled": not off, "val_mae": selected["val_mae_pooled"],
                      "val_mae_pooled": selected["val_mae_pooled"], "val_mae_cohort": cohort_mean_mae(val_pred - prep.age_va, cohorts[va]),
                      "fit_data_loss": selected["fit_data_loss"], "fit_penalty": selected["fit_penalty"],
                      "fit_objective": selected["fit_objective"], "stationarity_max_abs": selected["stationarity_max_abs"],
                      "stationarity_relative_l2": selected["stationarity_relative_l2"],
                      "coefficient_l2": selected["coefficient_l2"], "fit_correction_rms": selected["fit_correction_rms"],
                      "val_correction_rms": selected["val_correction_rms"],
                      "score_correction_rms": float(np.sqrt(np.square(correction).mean())),
                      "val_prediction_change_mae_years": float(np.abs(val_pred - base_val_years).mean()),
                      "score_prediction_change_mae_years": float(np.abs(pred - pred_p).mean()),
                      "score_prediction_change_max_abs_years": float(np.abs(pred - pred_p).max()),
                      "score_mae": float(np.abs(error).mean()), "score_mae_cohort": cohort_mean_mae(error, cohorts[sc])})
    if parameter_hash(model_p) != backbone_hash:
        raise ValueError("ridge correction changed frozen MLP weights")
    frames = []
    for info in infos:
        info.update(common)
        frames.append(pd.DataFrame({"SampleID": samples.index[sc], "cohort": cohorts[sc], "seed": seed,
                                    "fold": fold, "arm": info["arm"], "age": age[sc], "pred": predictions[info["arm"]]}))
    if len(infos) != len(ARMS) or {i["arm"] for i in infos} != set(ARMS):
        raise ValueError("unit coverage differs from fixed13 outputs")
    for record in context_records:
        record.update({"seed": int(seed), "fold": int(fold)})
    membership.update({"backbone_sha256": backbone_hash, "base_best_epoch": info_p["best_epoch"]})
    return pd.concat(frames, ignore_index=True), infos, membership, graph_records, context_records, arrays, path_records


def summarize(units):
    """Summarize every arm and fixed candidate-minus-reference contrasts descriptively."""
    summary = units.groupby("arm", sort=False)[["score_mae", "score_mae_cohort"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary["n_units"] = units.groupby("arm", sort=False).size().to_numpy()
    wide = units.pivot(index=["seed", "fold"], columns="arm", values=["score_mae", "score_mae_cohort"])
    pairs = []
    for candidate in ("mlp_S_ridge_neigh_resid_product__sel_pooled", "mlp_S_ridge_neigh_product__sel_pooled"):
        for reference in ARMS:
            if reference == candidate:
                continue
            for scale in ("score_mae_cohort", "score_mae"):
                values = wide[(scale, candidate)] - wide[(scale, reference)]
                row = {"arm": candidate, "reference": reference, "scale": scale, "n_units": len(values),
                       "family": "primary" if "resid_product" in candidate else "secondary_raw_product",
                       "mean_diff": float(values.mean()), "median_diff": float(values.median()),
                       "sd_diff": float(values.std()), "units_arm_better": int((values < 0).sum()),
                       "units_exact_tie": int((values == 0).sum())}
                for seed, value in values.groupby(level="seed").mean().items():
                    row[f"seed_{seed}_mean_diff"] = float(value)
                row["sd_across_seed_means"] = float(values.groupby(level="seed").mean().std())
                pairs.append(row)
    return summary, pd.DataFrame(pairs)


def write_jsonl(path, records):
    """Write finite first-party audit records."""
    with Path(path).open("w") as output:
        for record in records:
            output.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def save_unit_artifacts(out, seed, fold, membership, graphs, contexts, arrays):
    """Save numeric/unicode graph and head arrays and bind them to JSON records."""
    relative = f"artifacts/unit_s{seed}_f{fold}.npz"
    path = Path(out) / relative
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise ValueError("unit artifact already exists")
    for key, value in arrays.items():
        a = np.asarray(value)
        if a.dtype.kind not in "iufUS" or (a.dtype.kind in "iuf" and not np.isfinite(a).all()):
            raise ValueError(f"invalid auditable array {key}")
    np.savez_compressed(path, **arrays)
    binding = {"artifact_path": relative, "artifact_sha256": sha256(path), "artifact_bytes": path.stat().st_size}
    for record in [membership, *graphs, *contexts]:
        record.update(binding)
    return binding


def environment():
    """Record runtime/backend settings without changing the inherited training recipe."""
    return {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
            "pandas": pd.__version__, "cuda_runtime": torch.version.cuda,
            "torch_num_threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision()}


def synthetic_algebra_checks(rng):
    """Check empirical projection, exact ridge scaling, ties and held-row invariance."""
    from threadpoolctl import threadpool_info

    anchors = tuple(rng.normal(size=(n, 24)) for n in (80, 25, 30))
    squares = tuple(x * x for x in anchors)
    products = tuple(3 + 2 * q + rng.normal(size=q.shape) for q in squares)
    z, diag, transform = fit_block(products, "generated_residual", squares)
    changed = (products[0], products[1] * 100, products[2] - 500)
    changed_squares = (squares[0], squares[1] + 100, squares[2] * 20)
    z2, diag2, _ = fit_block(changed, "generated_residual", changed_squares)
    assert np.array_equal(z[0], z2[0]) and diag["transform_sha256"] == diag2["transform_sha256"]
    assert diag["projection_max_abs_square_corr"] < 1e-8
    for j in range(24):
        direct = np.linalg.lstsq(np.column_stack([np.ones(80), squares[0][:, j]]), products[0][:, j], rcond=None)[0]
        assert np.allclose(direct, [transform["projection_intercept"][j], transform["projection_slope"][j]], atol=1e-12, rtol=1e-12)
    residual = rng.normal(size=80)
    base = np.full(25, 1.2)
    base_years = horvath_inverse(base)
    val_age = base_years + rng.normal(size=25)
    before = [(v["filepath"], v["num_threads"]) for v in threadpool_info() if v["user_api"] == "blas"]
    path, records, selected = fit_ridge_path(z[0], residual, z[1], base, val_age, 0.5, base_years)
    after = [(v["filepath"], v["num_threads"]) for v in threadpool_info() if v["user_api"] == "blas"]
    assert before == after and selected == int(np.argmin([r["val_mae_pooled"] for r in records]))
    for j, penalty in enumerate(RIDGE_GRID[1:], start=1):
        direct = np.linalg.solve(z[0].T @ z[0] + len(z[0]) * penalty * np.eye(24), z[0].T @ residual)
        assert np.allclose(path[j], direct, atol=1e-11, rtol=1e-10)
        data_loss = np.square(residual - z[0] @ path[j]).mean() / 2
        expected = data_loss + penalty * np.square(path[j]).sum() / 2
        assert abs(records[j]["fit_objective"] - expected) < 1e-12
    _, tied, choice = fit_ridge_path(np.zeros_like(z[0]), residual, np.zeros_like(z[1]), base, val_age, 0.5, base_years)
    assert choice == 0 and all(row["val_mae_pooled"] == tied[0]["val_mae_pooled"] for row in tied)
    constant = tuple(np.ones_like(q) for q in squares)
    _, constant_diag, constant_transform = fit_block(products, "constant_square", constant)
    assert constant_diag["projection_constant_square_columns"] == 24
    assert np.count_nonzero(constant_transform["projection_slope"]) == 0
    flat_blocks = (np.ones((80, 24)), rng.normal(size=(25, 24)), rng.normal(size=(30, 24)))
    flat, _, flat_transform = fit_block(flat_blocks, "constant_feature")
    assert all(np.count_nonzero(value) == 0 for value in flat)
    assert np.all(flat_transform["column_constant"] == 1)
    return {"projection_matches_direct_ols": True, "fitting_only_transform_invariance": True,
            "ridge_matches_n_scaled_direct_solve": True, "half_mse_objective_verified": True,
            "off_first_exact_ties": True, "blas_threads_restored": True}


def self_check():
    """Run generated CPU data only, including full schema and exact five-reference parity."""
    from types import SimpleNamespace
    from unittest.mock import patch
    import tempfile
    from data import horvath_transform

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rng = np.random.default_rng(20261108)
        checks = synthetic_algebra_checks(rng)
        n, p, n_s = 300, 80, 24
        X = rng.normal(size=(n, p)).astype(np.float32)
        cpgs = np.asarray([f"cg_generated_{j}" for j in range(p)])
        samples = pd.DataFrame({"Age": 45 + 8 * np.tanh(X[:, 0]) + rng.normal(size=n)}, index=[f"generated_{i}" for i in range(n)])
        cohorts = np.repeat(np.asarray([f"cohort_{i:02d}" for i in range(30)]), 10)
        donors = np.asarray([f"donor_{i}" for i in range(n)])
        folds = pd.DataFrame({"lso_s0": np.repeat(np.arange(30) % 5, 10)}, index=samples.index)
        support = np.arange(n_s, dtype=np.int64)
        edges = np.asarray([(n_s + (3 * j + t) % (p - n_s), j) for j in range(n_s - 1) for t in range(3)], dtype=np.int64)
        edge_index = torch.tensor(np.concatenate([edges, edges[:, ::-1]], axis=0).T)
        graphs, graph_arrays, _ = make_graphs(edge_index, p, support, 0, 0)
        graphs2, _, _ = make_graphs(edge_index, p, support, 0, 0)
        assert all(np.array_equal(graphs[key], graphs2[key]) for key in graphs)
        means = neighbor_mean((X[:80], X[80:100], X[100:120]), edges, p, support)
        assert all(np.count_nonzero(m[:, -1]) == 0 for m in means)
        for j in range(n_s - 1):
            expected = X[:80, edges[edges[:, 1] == j, 0]].astype(np.float64).mean(axis=1)
            assert np.allclose(means[0][:, j], expected, atol=1e-15, rtol=1e-15)
        for key in graphs:
            assert graph_arrays[f"target_degree_{key}"][n_s - 1] == 0
        for bad in (np.concatenate([edges, edges[:1]]), np.asarray([[0, n_s]], dtype=np.int64)):
            try:
                validate_edges(bad, p, support)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid graph accepted")

        def synthetic_prepare(data, names, fit, va, targets, protocol, groups, donor, age, seed, fold, args):
            """Supply a generated fixed native path and fitting-only designs without project I/O."""
            outer_train = np.flatnonzero(folds[f"lso_s{seed}"].to_numpy() != fold)
            hold = make_folds("lso", groups[outer_train], donor[outer_train], 6, seed=2000 + 1000 * seed + fold)
            sc = outer_train[hold == 1]
            center, scale = data[fit].mean(axis=0), data[fit].std(axis=0)
            atr, ava, asc = (torch.tensor((data[idx] - center) / scale, dtype=torch.float32) for idx in (fit, va, sc))
            yt, yv = horvath_transform(age[fit]), horvath_transform(age[va])
            coefs = torch.zeros((3, 4, p), dtype=torch.float32)
            for j in range(4):
                coefs[:, j, :n_s] = torch.linspace(0.001, 0.02, n_s) * (j + 1)
            intercepts = torch.full((3, 4), float(yt.mean()), dtype=torch.float32)
            mse = ((ava @ coefs[-1].T + intercepts[-1] - torch.tensor(yv, dtype=torch.float32)[:, None]) ** 2).mean(dim=0)
            best = int(mse.argmin())

            def native_predict(a):
                """Apply the generated path's validation-selected original model."""
                return (a.float() @ coefs[-1, best] + intercepts[-1, best]).numpy()

            def fixed_graphs(ignored_seed):
                """Return the generated fitting graph without file access."""
                return {"comethyl": (edge_index, None)}

            native_predict.coef_ = coefs[-1, best]
            native_predict.intercept_ = float(intercepts[-1, best])
            prep = SimpleNamespace(A_tr=atr, A_va=ava, A_t={"sc": asc}, cpgs=names, y_tr=yt, y_va=yv,
                                   age_va=age[va], y_mean=float(yt.mean()), y_sd=float(yt.std()), enet_predict=native_predict,
                                   enet_info={"best_alpha_index": best}, seed=seed, fold=fold, graphs=fixed_graphs)
            path = (coefs, intercepts, torch.ones((4, 3), dtype=torch.int64), torch.zeros((4, 3)), torch.ones((4, 3), dtype=torch.bool))
            return prep, np.array([0.01, 0.1, 1.0, 10.0]), path

        def synthetic_native(prep, model, args):
            """Return native predictions using the generated reference only."""
            assert model == "enet"
            return {"sc": horvath_inverse(prep.enet_predict(prep.A_t["sc"]))}, {}

        args = build_parser().parse_args(["--models", "enet", "mlp", "gcn", "--device", "cpu", "--k", str(p)])
        args.epochs, args.patience, args.batch, args.eval_batch = 2, 2, 64, 128
        module = sys.modules[__name__]
        with patch.object(module, "prepare_fold_with_enet_capture", synthetic_prepare), patch.object(module, "fit_one", synthetic_native), \
                patch.object(e4, "prepare_fold_with_enet_capture", synthetic_prepare), patch.object(e4, "fit_one", synthetic_native):
            output = run_unit(X, cpgs, samples, cohorts, donors, folds, 0, 0, args)
            pred, infos, member, graph_records, context_records, arrays, ridge_records = output
            reference, reference_infos = e4.run_unit(X, cpgs, samples, cohorts, donors, folds, 0, 0, args)
            changed = samples.copy()
            changed.iloc[member["scoring_rows"], changed.columns.get_loc("Age")] += 100
            changed_output = run_unit(X, cpgs, changed, cohorts, donors, folds, 0, 0, args)
        assert len(infos) == 13 and set(pred.arm) == set(ARMS) and len(ridge_records) == 80
        assert len(pred) == 13 * len(member["scoring_rows"])
        assert np.array_equal(pred.pred.to_numpy(), changed_output[0].pred.to_numpy())
        assert all(np.array_equal(value, changed_output[5][key]) for key, value in arrays.items())
        assert ridge_records == changed_output[-1]
        fields = ["best_epoch", "epochs_run", "best_epoch_pooled", "best_epoch_cohort", "best_alpha_index",
                  "alpha", "n_nonzero", "chosen_converged", "chosen_rel_gap", "chosen_iters", "path_not_converged",
                  "path_max_rel_gap", "val_mse_transformed", "val_mae", "val_mae_pooled", "val_mae_cohort",
                  "n_inputs", "n_params", "n_S", "n_O", "cpg_sha256_S", "cpg_sha256_O"]
        for arm in REFERENCE_ARMS:
            assert np.array_equal(pred[pred.arm == arm].pred.to_numpy(), reference[reference.arm == arm].pred.to_numpy())
            own, old = next(r for r in infos if r["arm"] == arm), next(r for r in reference_infos if r["arm"] == arm)
            for key in fields:
                if key in old:
                    assert own[key] == old[key], (arm, key)
        baseline = pred[pred.arm == "mlp_S__sel_pooled"].pred.to_numpy()
        for row in infos[5:]:
            if not row["correction_enabled"]:
                assert np.array_equal(pred[pred.arm == row["arm"]].pred.to_numpy(), baseline)
        with tempfile.TemporaryDirectory(prefix="graph_interaction_synthetic_") as temporary:
            binding = save_unit_artifacts(temporary, 0, 0, member, graph_records, context_records, arrays)
            with np.load(Path(temporary) / binding["artifact_path"], allow_pickle=False) as saved:
                assert set(saved.files) == set(arrays) and all(np.array_equal(saved[key], value) for key, value in arrays.items())
            write_jsonl(Path(temporary) / "memberships.jsonl", [member])
            write_jsonl(Path(temporary) / "graphs.jsonl", graph_records)
            write_jsonl(Path(temporary) / "contexts.jsonl", context_records)
        summary, paired = summarize(pd.DataFrame(infos))
        assert len(summary) == 13 and len(paired) == 48
        return {"status": "passed", "generated_data_only": True, "device": "cpu", "output_arms": 13,
                "synthetic_prediction_rows": len(pred), "exact_e4_reference_arms": 5, "ridge_path_rows": 80,
                "graph_degrees_and_duplicates": True, "isolated_anchor_means_zero": True,
                "deterministic_rewiring": True, "scoring_label_independence": True,
                "npz_allow_pickle_false_roundtrip": True, **checks}
    finally:
        torch.set_num_threads(old_threads)


def main(argv=None):
    """Run only an explicitly pinned new experiment, or generated-data checks."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-check-only", action="store_true")
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--k", type=int, choices=[2000], default=2000)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=default_device())
    parser.add_argument("--out-tag", default="")
    parser.add_argument("--expected-script-sha256")
    parser.add_argument("--expected-dependencies-sha256")
    opts = parser.parse_args(argv)
    hashes = source_hashes()
    dependencies = {key: value for key, value in hashes.items() if key != Path(__file__).name}
    if opts.describe:
        print(json.dumps({"script_sha256": sha256(__file__), "source_sha256": hashes,
                          "dependencies_sha256": mapping_hash(dependencies), "arms": list(ARMS)}, indent=2))
        return
    if opts.self_check_only:
        print(json.dumps(self_check(), indent=2, allow_nan=False))
        return
    if opts.expected_script_sha256 != sha256(__file__) or opts.expected_dependencies_sha256 != mapping_hash(dependencies):
        raise SystemExit("exact script and dependency pins are required before any data loading")
    if any(hashes.get(key) != value for key, value in PINNED_HELPERS.items()):
        raise SystemExit("frozen E1/E2/E4 helper drift")
    if not re.fullmatch(r"_ac_[A-Za-z0-9_-]+", opts.out_tag):
        raise SystemExit("a new --out-tag beginning _ac_ is required")
    if (not opts.seeds or not opts.folds or len(set(opts.seeds)) != len(opts.seeds)
            or len(set(opts.folds)) != len(opts.folds) or not set(opts.seeds) <= {0, 1, 2}
            or not set(opts.folds) <= set(range(5))):
        raise SystemExit("invalid or duplicated seed/fold axes")
    out = RESULTS_DIR / f"graph_interaction_context{opts.out_tag}"
    if out.exists():
        raise SystemExit(f"refusing existing output folder {out}")
    args = build_parser().parse_args(["--models", "enet", "mlp", "gcn", "--k", str(opts.k), "--device", str(opts.device)])
    out.mkdir(parents=True)
    start = time.monotonic()
    cfg = {**vars(opts), "status": "running", "created_at": utc_now(), "command": shlex.join([sys.executable, *sys.argv]),
           "commit": git_commit(), "script_sha256": sha256(__file__), "source_sha256": hashes,
           "dependencies_sha256": mapping_hash(dependencies), "environment": environment(), "training_args": vars(args),
           "blas_threads": BLAS_THREADS, "column_scale_floor": SCALE_FLOOR, "ridge_grid": list(RIDGE_GRID),
           "ridge_objective": "||r-Zb||^2/(2*n_fit) + lambda*||b||^2/2; no extra intercept",
           "base_prediction_convention": "float64 offset + inherited float32 MLP output times y_sd; r=(transformed_y-base_transformed)/y_sd in float64",
           "projection": "per anchor empirical fitting-row OLS of raw x*m on [1,x^2]; constant square uses intercept only",
           "rewire_seed_bases": list(REWIRE_SEED_BASES), "swaps_per_edge": SWAPS_PER_EDGE,
           "minimum_accepted_swaps": 1, "require_mutually_distinct_graphs": True,
           "graph_aggregation": "unsigned unweighted outside-S mean; isolated anchors zero; CPU float64",
           "arms": list(ARMS), "output_arms": list(ARMS), "neural_trajectories_per_unit": 1,
           "primary_arm": "mlp_S_ridge_neigh_resid_product__sel_pooled",
           "secondary_arm": "mlp_S_ridge_neigh_product__sel_pooled", "primary_selector": "sel_pooled",
           "primary_metric": "equal-unit mean cohort MAE", "expected_arm_units": len(opts.seeds) * len(opts.folds) * len(ARMS),
           "rows": "fit groups2-5, validation group0, scoring group1 of outer-training rows; no outer-test row loaded"}
    write_json(out / "config.json", cfg)
    try:
        X, cpg_names, samples = load_common_matrix(mmap=True)
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
        cohorts, donors = study_groups(samples), donor_ids(samples)
        folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
        if list(folds.index) != list(samples.index):
            raise ValueError("outer fold rows differ from matrix rows")
        all_predictions, all_infos, memberships, graph_records, context_records, ridge_records = [], [], [], [], [], []
        for seed in opts.seeds:
            for fold in opts.folds:
                pred, infos, member, graphs, contexts, arrays, path = run_unit(
                    X, cpg_names, samples, cohorts, donors, folds, seed, fold, args,
                )
                binding = save_unit_artifacts(out, seed, fold, member, graphs, contexts, arrays)
                for info in infos:
                    info.update(binding)
                all_predictions.append(pred)
                all_infos.extend(infos)
                memberships.append(member)
                graph_records.extend(graphs)
                context_records.extend(contexts)
                ridge_records.extend(path)
                pd.DataFrame(all_infos).to_csv(out / "units.csv", index=False)
                print(f"completed seed={seed} fold={fold}; {len(all_infos)}/{cfg['expected_arm_units']} outputs", flush=True)
        predictions = pd.concat(all_predictions, ignore_index=True)
        units = pd.DataFrame(all_infos)
        if len(units) != cfg["expected_arm_units"] or not np.isfinite(predictions[["age", "pred"]].to_numpy()).all():
            raise ValueError("incomplete or non-finite run")
        predictions.to_csv(out / "predictions.csv.gz", index=False)
        summary, paired = summarize(units)
        summary.to_csv(out / "summary.csv", index=False)
        paired.to_csv(out / "paired.csv", index=False)
        pd.DataFrame(ridge_records).to_csv(out / "ridge_path.csv", index=False)
        write_jsonl(out / "memberships.jsonl", memberships)
        write_jsonl(out / "graphs.jsonl", graph_records)
        write_jsonl(out / "contexts.jsonl", context_records)
        if source_hashes() != hashes:
            raise RuntimeError("source drift during execution")
        cfg.update({"status": "complete", "completed_at": utc_now(), "completed_arm_units": len(units),
                    "prediction_rows": len(predictions), "ridge_path_rows": len(ridge_records),
                    "elapsed_seconds": time.monotonic() - start})
        write_json(out / "config.json", cfg)
    except BaseException as exc:
        cfg.update({"status": "failed", "failed_at": utc_now(), "error_type": type(exc).__name__,
                    "elapsed_seconds": time.monotonic() - start})
        write_json(out / "config.json", cfg)
        raise


if __name__ == "__main__":
    main()


