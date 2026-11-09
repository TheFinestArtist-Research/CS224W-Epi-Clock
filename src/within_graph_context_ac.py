"""E9: fitting-cohort-centered edges with frozen E8 predictions and ridge recipe.

Only graph construction changes. Every predictor receives original standardized
values. Describe and generated checks never call project loaders. Five EN/MLP
references and the square correction retain their E8 identities.
"""
from __future__ import annotations

import argparse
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

import graph_interaction_context_ac as e8
from graph_interaction_context_ac import (
    BLAS_THREADS, SCALE_FLOOR, REWIRE_SEED_BASES, SWAPS_PER_EDGE, RIDGE_GRID,
    ENET_ARMS, SELECTORS, RESULTS_DIR, default_device, build_parser, git_commit,
    prepare_design, prepare_fold_with_enet_capture, fit_one, evaluate_enet_selectors,
    make_folds, membership_records, model_seed, MLPClock, parameter_hash, fit_nn_dual,
    cohort_mean_mae, transformed_base, horvath_inverse, build_blocks, fit_ridge_path,
    check_finite, array_hash, mapping_hash, ordered_hash, sha256, utc_now, write_json,
    write_jsonl, save_unit_artifacts, environment, donor_ids, study_groups,
    make_graphs, neighbor_mean, validate_edges, synthetic_algebra_checks,
)
from graphs import CorrelationGraph

E8_SHA = "cf9eaad931e25f32af504ed635d85db664d0d6602cd9120f14de3e3dd1c86849"
PLAN_SHA = "f289dba51bb6952e1d64844c8cac25d8e78d644e905132491e29dc9b795367dd"
PLAN = Path(__file__).resolve().parents[1] / "reports/analysis/ac_within_graph_20261108/PLAN.md"
PINNED_HELPERS = {**e8.PINNED_HELPERS, "graph_interaction_context_ac.py": E8_SHA}
HEADS = tuple((name if kind == "square" else name.replace("mlp_S_ridge_", "mlp_S_wc_ridge_", 1), kind)
              for name, kind in e8.HEADS)
REFERENCE_ARMS = e8.REFERENCE_ARMS
CONTINUITY_ARMS = REFERENCE_ARMS + ("mlp_S_ridge_square__sel_pooled",)
ARMS = REFERENCE_ARMS + tuple(f"{name}__sel_pooled" for name, _ in HEADS)
assert len(ARMS) == 13 and len(set(ARMS)) == 13


def source_hashes():
    """Include E9 and every imported first-party dependency in the launch pin."""
    hashes = e8.source_hashes()
    hashes[Path(__file__).name] = sha256(__file__)
    return hashes


def center_fitting_cohorts(design, cohort_labels):
    """Center all fitting rows within existing cohort labels, without held-row inputs."""
    if isinstance(design, torch.Tensor):
        design = design.detach().cpu().numpy()
    raw = np.array(design, dtype=np.float64, copy=True)
    labels = np.asarray(cohort_labels, dtype=str)
    if raw.ndim != 2 or labels.shape != (len(raw),) or not len(raw) or not np.isfinite(raw).all():
        raise ValueError("invalid fitting-only centering inputs")
    unique, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    means = np.empty((len(unique), raw.shape[1]), dtype=np.float64)
    centered = raw.copy()
    post_means = np.empty_like(means)
    for position in range(len(unique)):
        rows = inverse == position
        means[position] = raw[rows].mean(axis=0)
        centered[rows] -= means[position]
        post_means[position] = centered[rows].mean(axis=0)
    singleton_rows = counts[inverse] == 1
    if np.count_nonzero(centered[singleton_rows]):
        raise ValueError("singleton cohort rows did not center to exact zero")
    maximum_error = float(np.abs(post_means).max())
    tolerance = 1e-10 * max(1.0, float(np.abs(raw).max()))
    if not np.isfinite(centered).all() or maximum_error > tolerance:
        raise ValueError("within-fitting-cohort centering check failed")
    arrays = {
        "centering_cohort_labels": unique,
        "centering_cohort_counts": counts.astype(np.int64),
        "centering_cohort_index": inverse.astype(np.int64),
        "centering_cohort_means": means,
        "centering_post_means": post_means,
        "centering_column_max_abs_cohort_mean": np.abs(post_means).max(axis=0),
        "centering_cohort_max_abs_column_mean": np.abs(post_means).max(axis=1),
    }
    record = {
        "centering_population": "all fitting rows; existing study_groups cohort labels",
        "n_centered_rows": len(raw), "n_centered_cohorts": len(unique),
        "cohort_labels": unique.tolist(), "cohort_counts": counts.tolist(),
        "singleton_cohorts": int((counts == 1).sum()), "singleton_rows": int(singleton_rows.sum()),
        "centering_max_abs_cohort_mean": maximum_error, "centering_check_tolerance": tolerance,
        "centering_max_abs_global_column_mean": float(np.abs(centered.mean(axis=0)).max()),
        "fitting_float64_sha256": array_hash(raw), "centered_fit_sha256": array_hash(centered),
        "centering_means_sha256": array_hash(means), "centering_labels_sha256": ordered_hash(labels),
        "centering_cohort_index_sha256": array_hash(inverse.astype(np.int64)),
    }
    return centered, arrays, record


def centered_correlation_graph(centered):
    """Apply inherited CorrelationGraph(0.45,10) on CPU float64 with scoped threads."""
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(BLAS_THREADS)
        with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
            graph = CorrelationGraph(threshold=0.45, max_degree=10).fit(
                torch.as_tensor(centered, dtype=torch.float64, device="cpu"))
    finally:
        torch.set_num_threads(old_threads)
    if not bool(torch.isfinite(graph.edge_weight_).all()):
        raise FloatingPointError("non-finite centered edge weight")
    return graph


def full_graph_arrays(edge_index, n_total):
    """Validate symmetric simple full-panel edges and return exact endpoint degrees."""
    pairs = np.ascontiguousarray(edge_index.detach().cpu().numpy().T, dtype=np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("invalid full graph shape")
    if len(pairs) and (pairs.min() < 0 or pairs.max() >= n_total or np.any(pairs[:, 0] == pairs[:, 1])):
        raise ValueError("invalid full graph endpoint")
    edge_set = set(map(tuple, pairs.tolist()))
    if len(edge_set) != len(pairs) or any((v, u) not in edge_set for u, v in edge_set):
        raise ValueError("full graph is not simple and symmetric")
    source = np.bincount(pairs[:, 0], minlength=n_total).astype(np.int64)
    target = np.bincount(pairs[:, 1], minlength=n_total).astype(np.int64)
    if not np.array_equal(source, target):
        raise ValueError("full graph endpoint degrees disagree")
    return pairs, source


def within_graphs(prep, fit_cohorts, raw_edge_index, support, seed, fold):
    """Construct centered edges while retaining exact original E8 graph identities."""
    n_total = prep.A_tr.shape[1]
    original_hash = array_hash(prep.A_tr)
    centered, arrays, record = center_fitting_cohorts(prep.A_tr, fit_cohorts)
    centered_graph = centered_correlation_graph(centered)
    graphs, control_arrays, graph_records = make_graphs(centered_graph.edge_index_, n_total, support, seed, fold)
    arrays.update(control_arrays)
    raw_full, raw_degree = full_graph_arrays(raw_edge_index, n_total)
    wc_full, wc_degree = full_graph_arrays(centered_graph.edge_index_, n_total)
    raw_outside, _ = e8.partition_anchor_edges(raw_edge_index, n_total, support)
    raw_source, raw_target = validate_edges(raw_outside, n_total, support)
    arrays.update({"full_edges_raw_e8": raw_full, "full_degree_raw_e8": raw_degree,
                   "full_edges_wc": wc_full, "full_degree_wc": wc_degree,
                   "full_edge_weights_wc": centered_graph.edge_weight_.cpu().numpy().copy(),
                   "edges_raw_e8": raw_outside, "source_degree_raw_e8": raw_source,
                   "target_degree_raw_e8": raw_target})
    raw_set, wc_set = set(map(tuple, raw_outside.tolist())), set(map(tuple, graphs["real"].tolist()))
    shared = len(raw_set & wc_set)
    record.update({"seed": int(seed), "fold": int(fold), "threshold": 0.45, "max_degree_before_symmetrization": 10,
                   "graph_device": "cpu", "graph_dtype": "float64", "graph_torch_threads": BLAS_THREADS,
                   "aggregation_values": "original standardized values on fitting, validation and scoring rows",
                   "prepared_fit_sha256": original_hash, "prepared_validation_sha256": array_hash(prep.A_va),
                   "prepared_scoring_sha256": array_hash(prep.A_t["sc"]),
                   "target_fit_sha256": array_hash(prep.y_tr), "target_validation_sha256": array_hash(prep.y_va),
                   "raw_full_directed_edges": len(raw_full), "centered_full_directed_edges": len(wc_full),
                   "raw_full_undirected_edges": len(raw_full) // 2, "centered_full_undirected_edges": len(wc_full) // 2,
                   "raw_full_isolated_nodes": int((raw_degree == 0).sum()), "centered_full_isolated_nodes": int((wc_degree == 0).sum()),
                   "raw_full_edges_sha256": array_hash(raw_full), "raw_full_degree_sha256": array_hash(raw_degree),
                   "centered_full_edges_sha256": array_hash(wc_full), "centered_full_degree_sha256": array_hash(wc_degree),
                   "raw_e8_edges_sha256": array_hash(raw_outside), "raw_e8_source_degree_sha256": array_hash(raw_source),
                   "raw_e8_target_degree_sha256": array_hash(raw_target), "raw_e8_outside_edge_count": len(raw_outside),
                   "centered_outside_edge_count": len(graphs["real"]), "shared_outside_edge_count": shared,
                   "shared_fraction_of_raw_outside": shared / len(raw_set) if raw_set else 0.0,
                   "shared_fraction_of_centered_outside": shared / len(wc_set) if wc_set else 0.0,
                   "raw_e8_outside_isolated_anchors": int((raw_target[support] == 0).sum()),
                   "centered_outside_isolated_anchors": int((control_arrays["target_degree_real"][support] == 0).sum()),
                   "historical_graph_identity_scope": "E8 saved outside-S bipartite arrays; full raw graph is newly recorded, not historically compared"})
    if array_hash(prep.A_tr) != original_hash:
        raise ValueError("graph construction mutated original predictor inputs")
    for graph_record in graph_records:
        graph_record["graph_construction"] = "fitting_cohort_centered"
        graph_record["raw_e8_edges_sha256"] = record["raw_e8_edges_sha256"]
    return graphs, arrays, graph_records, record


def centering_self_check(rng):
    """Check centering on fixed prepared columns, singletons and original-value means."""
    labels = np.repeat(np.asarray(["merged_A_B", "cohort_C", "cohort_D", "cohort_E", "single_F", "single_G", "single_H"]),
                       [23, 23, 23, 23, 1, 1, 1])
    latent = rng.normal(size=(len(labels), 4))
    raw = latent[:, np.arange(32) % 4] + rng.normal(scale=0.2, size=(len(labels), 32))
    unique, index = np.unique(labels, return_inverse=True)
    raw += rng.normal(scale=5, size=(len(unique), 32))[index]
    raw_copy = raw.copy()
    centered, arrays, diag = center_fitting_cohorts(raw, labels)
    shifted = raw + rng.normal(scale=50, size=(len(unique), 32))[index]
    centered_shifted, arrays_shifted, diag_shifted = center_fitting_cohorts(shifted, labels)
    assert np.array_equal(raw, raw_copy)
    assert np.allclose(centered, centered_shifted, atol=5e-14, rtol=5e-14)
    assert diag["n_centered_rows"] == len(raw) and diag["singleton_rows"] == 3
    assert diag["singleton_cohorts"] == 3 and int(arrays["centering_cohort_counts"].sum()) == len(raw)
    assert np.count_nonzero(centered[-3:]) == 0
    assert np.array_equal(arrays["centering_cohort_labels"], unique)
    before_threads = torch.get_num_threads()
    graph, shifted_graph = centered_correlation_graph(centered), centered_correlation_graph(centered_shifted)
    assert torch.get_num_threads() == before_threads
    assert torch.equal(graph.edge_index_, shifted_graph.edge_index_)
    assert np.allclose(graph.edge_weight_.numpy(), shifted_graph.edge_weight_.numpy(), atol=1e-12, rtol=1e-12)
    support = np.arange(8, dtype=np.int64)
    graphs, _, _ = make_graphs(graph.edge_index_, 32, support, 0, 0)
    aggregate = neighbor_mean((raw, raw[:10], raw[-10:]), graphs["real"], 32, support)[0]
    wrong = neighbor_mean((centered, centered[:10], centered[-10:]), graphs["real"], 32, support)[0]
    assert np.max(np.abs(aggregate - wrong)) > 1
    for j, anchor in enumerate(support):
        sources = graphs["real"][graphs["real"][:, 1] == anchor, 0]
        expected = raw[:, sources].mean(axis=1) if len(sources) else np.zeros(len(raw))
        assert np.allclose(aggregate[:, j], expected, atol=1e-12, rtol=1e-12)
    for invalid in (torch.zeros((2, 0), dtype=torch.long),
                    torch.tensor([[8, 0, 8, 1], [0, 8, 1, 8]], dtype=torch.long)):
        try:
            make_graphs(invalid, 32, support, 0, 0)
        except ValueError:
            pass
        else:
            raise AssertionError("empty or unswappable graph was accepted")
    return {"all_fitting_rows_kept": True, "singleton_rows_exact_zero": True,
            "fixed_prepared_column_graph_offset_invariance": True,
            "original_value_aggregation_verified": True, "graph_threads_restored": True,
            "empty_and_unswappable_graphs_rejected": True}


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args):
    """Fit one unchanged MLP and eight convex heads without scoring-based selection."""
    if args.threshold != 0.45 or args.max_degree != 10:
        raise ValueError("E9 graph parameters are frozen at threshold0.45/max_degree10")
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
    graphs, graph_arrays, graph_records, centering_record = within_graphs(
        prep, cohorts[fit], prep.graphs(0)["comethyl"][0], support, seed, fold,
    )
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
    centering_record.update({key: membership[key] for key in (
        "fit_rows_sha256", "validation_rows_sha256", "scoring_rows_sha256", "screen_sha256",
        "cpg_sha256_S", "cpg_sha256_O", "target_mean", "target_sd", "backbone_sha256", "base_best_epoch")})
    return pd.concat(frames, ignore_index=True), infos, membership, graph_records, context_records, arrays, path_records, centering_record


def summarize(units):
    """Summarize every arm and fixed candidate-minus-reference contrasts descriptively."""
    summary = units.groupby("arm", sort=False)[["score_mae", "score_mae_cohort"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary["n_units"] = units.groupby("arm", sort=False).size().to_numpy()
    wide = units.pivot(index=["seed", "fold"], columns="arm", values=["score_mae", "score_mae_cohort"])
    pairs = []
    for candidate in ("mlp_S_wc_ridge_neigh_resid_product__sel_pooled", "mlp_S_wc_ridge_neigh_product__sel_pooled"):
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
        print(json.dumps({"script_sha256": sha256(__file__), "source_sha256": hashes, "plan_sha256": PLAN_SHA, "e8_runner_sha256": E8_SHA,
                          "dependencies_sha256": mapping_hash(dependencies), "arms": list(ARMS)}, indent=2))
        return
    if opts.self_check_only:
        print(json.dumps(self_check(), indent=2, allow_nan=False))
        return
    if opts.expected_script_sha256 != sha256(__file__) or opts.expected_dependencies_sha256 != mapping_hash(dependencies):
        raise SystemExit("exact script and dependency pins are required before any data loading")
    if sha256(PLAN) != PLAN_SHA:
        raise SystemExit("E9 plan drift")
    if any(hashes.get(key) != value for key, value in PINNED_HELPERS.items()):
        raise SystemExit("frozen E8 or inherited helper drift")
    if not re.fullmatch(r"_ac_[A-Za-z0-9_-]+", opts.out_tag):
        raise SystemExit("a new --out-tag beginning _ac_ is required")
    if (not opts.seeds or not opts.folds or len(set(opts.seeds)) != len(opts.seeds)
            or len(set(opts.folds)) != len(opts.folds) or not set(opts.seeds) <= {0, 1, 2}
            or not set(opts.folds) <= set(range(5))):
        raise SystemExit("invalid or duplicated seed/fold axes")
    out = RESULTS_DIR / f"within_graph_context{opts.out_tag}"
    if out.exists():
        raise SystemExit(f"refusing existing output folder {out}")
    args = build_parser().parse_args(["--models", "enet", "mlp", "gcn", "--k", str(opts.k), "--device", str(opts.device)])
    out.mkdir(parents=True)
    start = time.monotonic()
    cfg = {**vars(opts), "status": "running", "created_at": utc_now(), "command": shlex.join([sys.executable, *sys.argv]),
           "commit": git_commit(), "script_sha256": sha256(__file__), "source_sha256": hashes, "plan_sha256": PLAN_SHA, "e8_runner_sha256": E8_SHA,
           "dependencies_sha256": mapping_hash(dependencies), "environment": environment(), "training_args": vars(args),
           "blas_threads": BLAS_THREADS, "column_scale_floor": SCALE_FLOOR, "ridge_grid": list(RIDGE_GRID),
           "ridge_objective": "||r-Zb||^2/(2*n_fit) + lambda*||b||^2/2; no extra intercept",
           "base_prediction_convention": "float64 offset + inherited float32 MLP output times y_sd; r=(transformed_y-base_transformed)/y_sd in float64",
           "projection": "per anchor empirical fitting-row OLS of raw x*m on [1,x^2]; constant square uses intercept only",
           "rewire_seed_bases": list(REWIRE_SEED_BASES), "swaps_per_edge": SWAPS_PER_EDGE,
           "minimum_accepted_swaps": 1, "require_mutually_distinct_graphs": True,
           "graph_aggregation": "unsigned unweighted outside-S mean of ORIGINAL values; isolated anchors zero; CPU float64",
           "graph_construction": "all fitting rows centered within study_groups cohorts; CPU float64; threshold0.45/max_degree10",
           "arms": list(ARMS), "output_arms": list(ARMS), "neural_trajectories_per_unit": 1,
           "primary_arm": "mlp_S_wc_ridge_neigh_resid_product__sel_pooled",
           "secondary_arm": "mlp_S_wc_ridge_neigh_product__sel_pooled", "primary_selector": "sel_pooled",
           "primary_metric": "equal-unit mean cohort MAE", "expected_arm_units": len(opts.seeds) * len(opts.folds) * len(ARMS),
           "rows": "fit groups2-5, validation group0, scoring group1 of outer-training rows; no outer-test row loaded"}
    write_json(out / "config.json", cfg)
    try:
        from build_common_cpgs import load_common_matrix
        X, cpg_names, samples = load_common_matrix(mmap=True)
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
        cohorts, donors = study_groups(samples), donor_ids(samples)
        folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
        if list(folds.index) != list(samples.index):
            raise ValueError("outer fold rows differ from matrix rows")
        all_predictions, all_infos, memberships, graph_records, context_records, ridge_records, center_records = [], [], [], [], [], [], []
        for seed in opts.seeds:
            for fold in opts.folds:
                pred, infos, member, graphs, contexts, arrays, path, centering_record = run_unit(
                    X, cpg_names, samples, cohorts, donors, folds, seed, fold, args,
                )
                binding = save_unit_artifacts(out, seed, fold, member, graphs, contexts, arrays)
                centering_record.update(binding)
                center_records.append(centering_record)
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
        write_jsonl(out / "centering.jsonl", center_records)
        if source_hashes() != hashes:
            raise RuntimeError("source drift during execution")
        cfg.update({"status": "complete", "completed_at": utc_now(), "completed_arm_units": len(units),
                    "prediction_rows": len(predictions), "ridge_path_rows": len(ridge_records), "centering_rows": len(center_records),
                    "elapsed_seconds": time.monotonic() - start})
        write_json(out / "config.json", cfg)
    except BaseException as exc:
        cfg.update({"status": "failed", "failed_at": utc_now(), "error_type": type(exc).__name__,
                    "elapsed_seconds": time.monotonic() - start})
        write_json(out / "config.json", cfg)
        raise


def self_check():
    """Run generated CPU data only, including full schema and six-reference E8 parity."""
    from types import SimpleNamespace
    from unittest.mock import patch
    import tempfile
    from data import horvath_transform

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rng = np.random.default_rng(20261108)
        checks = synthetic_algebra_checks(rng)
        checks.update(centering_self_check(rng))
        n, p, n_s = 300, 80, 24
        latent = rng.normal(size=(n, 8))
        X = (latent[:, np.arange(p) % 8] + rng.normal(scale=0.25, size=(n, p))).astype(np.float32)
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
                patch.object(e8, "prepare_fold_with_enet_capture", synthetic_prepare), patch.object(e8, "fit_one", synthetic_native):
            output = run_unit(X, cpgs, samples, cohorts, donors, folds, 0, 0, args)
            pred, infos, member, graph_records, context_records, arrays, ridge_records, centering_record = output
            reference_output = e8.run_unit(X, cpgs, samples, cohorts, donors, folds, 0, 0, args)
            reference, reference_infos = reference_output[:2]
            changed = samples.copy()
            changed.iloc[member["scoring_rows"], changed.columns.get_loc("Age")] += 100
            changed_output = run_unit(X, cpgs, changed, cohorts, donors, folds, 0, 0, args)
        assert len(infos) == 13 and set(pred.arm) == set(ARMS) and len(ridge_records) == 80
        assert len(pred) == 13 * len(member["scoring_rows"])
        assert np.array_equal(pred.pred.to_numpy(), changed_output[0].pred.to_numpy())
        assert all(np.array_equal(value, changed_output[5][key]) for key, value in arrays.items())
        assert ridge_records == changed_output[6]
        assert centering_record == changed_output[7]
        assert member == reference_output[2]
        for new_key, old_key in (("edges_raw_e8", "edges_real"), ("source_degree_raw_e8", "source_degree_real"), ("target_degree_raw_e8", "target_degree_real")):
            assert np.array_equal(arrays[new_key], reference_output[5][old_key])
        for key in (k for k in arrays if k.startswith("square__")):
            assert np.array_equal(arrays[key], reference_output[5][key])
        fields = ["best_epoch", "epochs_run", "best_epoch_pooled", "best_epoch_cohort", "best_alpha_index",
                  "alpha", "n_nonzero", "chosen_converged", "chosen_rel_gap", "chosen_iters", "path_not_converged",
                  "path_max_rel_gap", "val_mse_transformed", "val_mae", "val_mae_pooled", "val_mae_cohort",
                  "n_inputs", "n_params", "n_S", "n_O", "cpg_sha256_S", "cpg_sha256_O",
                  "ridge_candidate_index", "ridge_lambda", "correction_enabled", "backbone_sha256", "base_best_epoch"]
        for arm in CONTINUITY_ARMS:
            assert np.array_equal(pred[pred.arm == arm].pred.to_numpy(), reference[reference.arm == arm].pred.to_numpy())
            own, old = next(r for r in infos if r["arm"] == arm), next(r for r in reference_infos if r["arm"] == arm)
            for key in fields:
                if key in old:
                    assert own[key] == old[key], (arm, key)
        baseline = pred[pred.arm == "mlp_S__sel_pooled"].pred.to_numpy()
        for row in infos[5:]:
            if not row["correction_enabled"]:
                assert np.array_equal(pred[pred.arm == row["arm"]].pred.to_numpy(), baseline)
        with tempfile.TemporaryDirectory(prefix="within_graph_synthetic_") as temporary:
            binding = save_unit_artifacts(temporary, 0, 0, member, graph_records, context_records, arrays)
            with np.load(Path(temporary) / binding["artifact_path"], allow_pickle=False) as saved:
                assert set(saved.files) == set(arrays) and all(np.array_equal(saved[key], value) for key, value in arrays.items())
            write_jsonl(Path(temporary) / "memberships.jsonl", [member])
            write_jsonl(Path(temporary) / "graphs.jsonl", graph_records)
            write_jsonl(Path(temporary) / "contexts.jsonl", context_records)
        summary, paired = summarize(pd.DataFrame(infos))
        assert len(summary) == 13 and len(paired) == 48
        return {"status": "passed", "generated_data_only": True, "device": "cpu", "output_arms": 13,
                "synthetic_prediction_rows": len(pred), "exact_e8_continuity_arms": 6, "ridge_path_rows": 80,
                "graph_degrees_and_duplicates": True, "isolated_anchor_means_zero": True,
                "deterministic_rewiring": True, "scoring_label_independence": True,
                "npz_allow_pickle_false_roundtrip": True, "original_raw_bipartite_identity": True,
                "square_transform_and_path_exact": True, "all_memberships_targets_backbone_exact": True, **checks}
    finally:
        torch.set_num_threads(old_threads)


if __name__ == "__main__":
    main()
