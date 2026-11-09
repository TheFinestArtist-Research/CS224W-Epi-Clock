"""E13: fitting-only input reconstruction through the unchanged compact MLP.

This runner preserves all six E8 references, freezes the selected backbone, and
selects five input variants on validation rows before selected scoring inference.
This source does not authorize an experiment launch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import resource
import shlex
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

import graph_interaction_context_ac as e8
import frozen_input_denoise_ac as denoise
from graph_interaction_context_ac import (
    BLAS_THREADS, SCALE_FLOOR, RIDGE_GRID, ENET_ARMS, SELECTORS,
    RESULTS_DIR, default_device, build_parser, git_commit, prepare_design,
    prepare_fold_with_enet_capture, fit_one, evaluate_enet_selectors,
    make_folds, membership_records, model_seed, MLPClock, parameter_hash, fit_nn_dual,
    cohort_mean_mae, transformed_base, horvath_inverse, fit_block, fit_ridge_path,
    check_finite, array_hash, mapping_hash, ordered_hash, sha256, utc_now, write_json,
    write_jsonl, save_unit_artifacts, environment, donor_ids, study_groups,
)

E8_SHA = "cf9eaad931e25f32af504ed635d85db664d0d6602cd9120f14de3e3dd1c86849"
E8_AUDIT_SHA = "1e02710b4121c8abfd5afa8458630bb1166111ed5b64bf98942f41e50cd4cbdd"
PLAN_SHA = "5518ba8ba9e374aec624d72ae815e88ee857388a35a9b87e8533d59102093d1b"
PLAN = Path(__file__).resolve().parents[1] / "reports/analysis/ac_frozen_input_denoise_20261108/PLAN.md"
PINNED_HELPERS = {**e8.PINNED_HELPERS, "graph_interaction_context_ac.py": E8_SHA}
HEADS = (
    ("mlp_S_input_backup_real", "real"),
    ("mlp_S_input_backup_rew0", "rew0"),
    ("mlp_S_input_backup_rew1", "rew1"),
    ("mlp_S_input_pca16", "pca16"),
    ("mlp_S_input_shrink", "shrink"),
)
SQUARE_ARM = "mlp_S_ridge_square__sel_pooled"
REFERENCE_ARMS = e8.REFERENCE_ARMS + (SQUARE_ARM,)
ARMS = REFERENCE_ARMS + tuple(name + "__sel_pooled" for name, _ in HEADS)
PRIMARY = "mlp_S_input_backup_real__sel_pooled"
assert len(ARMS) == len(set(ARMS)) == 11


def source_hashes():
    """Fingerprint this runner, its input helper and inherited first-party code."""
    hashes = e8.source_hashes()
    hashes[Path(__file__).name] = sha256(__file__)
    for name in PINNED_HELPERS:
        hashes[name] = sha256(Path(__file__).parent / name)
    hashes["frozen_input_denoise_ac.py"] = sha256(Path(__file__).parent / "frozen_input_denoise_ac.py")
    return hashes


def input_diagnostics(original, transformed):
    """Describe float64 transformed inputs and their actual float32 inference cast."""
    original, transformed = np.asarray(original, dtype=np.float64), np.asarray(transformed, dtype=np.float64)
    if original.shape != transformed.shape or not np.isfinite(transformed).all():
        raise ValueError("invalid transformed input")
    difference = transformed - original
    cast = transformed.astype(np.float32)
    if not np.isfinite(cast).all():
        raise ValueError("nonfinite float32 inference input")
    return {"input_sha256": array_hash(transformed), "input_float32_sha256": array_hash(cast),
            "input_perturbation_rms": float(np.sqrt(np.mean(difference ** 2))),
            "input_perturbation_max_abs": float(np.max(np.abs(difference))),
            "input_exact_identity": bool(np.array_equal(transformed, original)),
            "input_float32_exact_identity": bool(np.array_equal(cast, original.astype(np.float32)))}


def predict_input(model, values, mean, sd, args):
    """Use the unchanged batched neural arithmetic after the declared float32 cast."""
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite representation before inference")
    tensor = torch.as_tensor(values, dtype=torch.float32, device=args.device)
    return horvath_inverse(transformed_base(model, tensor, mean, sd, args.eval_batch))


def save_backbone_arrays(model, arrays):
    """Save numeric state tensors and names without pickle or changing model state."""
    state = model.state_dict()
    arrays["backbone__names"] = np.asarray(list(state), dtype=str)
    arrays["backbone__parameter_names"] = np.asarray([name for name, _ in model.named_parameters()], dtype=str)
    for index, value in enumerate(state.values()):
        arrays[f"backbone__tensor_{index:03d}"] = value.detach().cpu().numpy().copy()


def select_alpha_path(prediction_path, validation_age):
    """Choose the first exact minimum of the fixed eight-candidate year-MAE path."""
    path = np.asarray(prediction_path, dtype=np.float64)
    age = np.asarray(validation_age, dtype=np.float64)
    if path.shape != (8, len(age)) or not np.isfinite(path).all() or not np.isfinite(age).all():
        raise ValueError("invalid validation prediction path")
    metrics = np.abs(path - age[None, :]).mean(axis=1)
    selected = int(np.argmin(metrics))
    return selected, int(np.count_nonzero(metrics == metrics[selected])), metrics


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args):
    """Reproduce E8 and select five frozen-input variants using validation only."""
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
    panel_designs = tuple(value.detach().cpu().numpy().astype(np.float64, copy=True)
                          for value in (prep.A_tr, prep.A_va, prep.A_t["sc"]))
    design_hashes = tuple(array_hash(value) for value in panel_designs)
    base_score = transformed_base(model_p, designs[2], prep.y_mean, prep.y_sd, args.eval_batch)
    if not np.array_equal(horvath_inverse(base_score), pred_p):
        raise ValueError("frozen scoring baseline differs from the original reference")
    bases = (base_fit, base_val, base_score)
    graphs, graph_arrays, graph_records = e8.make_graphs(prep.graphs(0)["comethyl"][0], n_total, support, seed, fold)
    arrays.update(graph_arrays)
    models, transform_arrays, transform_diagnostics = denoise.fit_models(panel_designs[0], support, graphs)
    if set(models) != {kind for _, kind in HEADS}:
        raise ValueError("input helper outputs differ from five fixed variants")
    for key, value in transform_arrays.items():
        if key in arrays and not np.array_equal(arrays[key], value):
            raise ValueError(f"helper artifact collides with membership: {key}")
        value = np.asarray(value)
        arrays[key] = value.astype(np.uint8) if value.dtype.kind == "b" else value
    context_records = []
    # The legacy square path uses the exact E8 transforms, solver and arithmetic.
    square_raw = tuple(value[:, support] ** 2 for value in panel_designs)
    square_blocks, square_context, square_arrays = fit_block(square_raw, "square")
    square_coefficients, square_path, square_index = fit_ridge_path(
        square_blocks[0], residual, square_blocks[1], base_val, prep.age_va, prep.y_sd, base_val_years,
    )
    square_beta, square_selected = square_coefficients[square_index], square_path[square_index]
    square_context.update({"selected_candidate_index": square_index,
                           "selected_coefficients_sha256": array_hash(square_beta),
                           "coefficient_path_sha256": array_hash(square_coefficients)})
    arrays.update({"square__" + key: value for key, value in square_arrays.items()})
    arrays.update({"square__coefficient_path": square_coefficients, "square__selected_coefficients": square_beta.copy()})
    context_records.append(square_context)
    for record in square_path:
        record.update({"seed": int(seed), "fold": int(fold), "arm": SQUARE_ARM, "context_kind": "square"})

    arrays.update({"validation_age": np.asarray(prep.age_va, dtype=np.float64),
                   "validation_base_age": base_val_years.copy(),
                   "base_transformed_fit": base_fit.copy(), "base_transformed_validation": base_val.copy(),
                   "base_transformed_scoring": base_score.copy()})
    save_backbone_arrays(model_p, arrays)
    alpha_records, choices = [], {}
    anchor_designs = tuple(values[:, support] for values in panel_designs)
    base_fit_years = horvath_inverse(base_fit)
    # Only fitting and validation inputs enter these paths. Scoring transforms
    # and predictions are evaluated only after all five selectors are fixed.
    for name, kind in HEADS:
        path, fitting_predictions, records = [], [], []
        for alpha_index, alpha in enumerate(denoise.ALPHA_GRID):
            fit_input = models[kind].transform(panel_designs[0], float(alpha))
            val_input = models[kind].transform(panel_designs[1], float(alpha))
            if alpha_index == 0:
                if not np.array_equal(fit_input, anchor_designs[0]) or not np.array_equal(val_input, anchor_designs[1]):
                    raise ValueError("alpha zero failed exact input identity")
                fit_prediction, val_prediction = base_fit_years.copy(), base_val_years.copy()
            else:
                fit_prediction = predict_input(model_p, fit_input, prep.y_mean, prep.y_sd, args)
                val_prediction = predict_input(model_p, val_input, prep.y_mean, prep.y_sd, args)
            path.append(val_prediction)
            fitting_predictions.append(fit_prediction)
            records.append({"seed": int(seed), "fold": int(fold), "arm": name + "__sel_pooled",
                            "context_kind": kind, "alpha_index": alpha_index, "alpha": float(alpha),
                            "val_mae_pooled": float(np.mean(np.abs(val_prediction - prep.age_va))),
                            "val_mae_cohort": cohort_mean_mae(val_prediction - prep.age_va, cohorts[va]),
                            "fit_prediction_sha256": array_hash(fit_prediction),
                            "val_prediction_sha256": array_hash(val_prediction),
                            "fit_prediction_change_mae_years": float(np.mean(np.abs(fit_prediction - base_fit_years))),
                            "val_prediction_change_mae_years": float(np.mean(np.abs(val_prediction - base_val_years))),
                            "fit_prediction_exact_baseline": bool(np.array_equal(fit_prediction, base_fit_years)),
                            "val_prediction_exact_baseline": bool(np.array_equal(val_prediction, base_val_years)),
                            **{"fit_" + key: value for key, value in input_diagnostics(anchor_designs[0], fit_input).items()},
                            **{"val_" + key: value for key, value in input_diagnostics(anchor_designs[1], val_input).items()}})
        path = np.stack(path)
        if path.shape != (8, len(va)) or not np.isfinite(path).all():
            raise ValueError("invalid validation alpha path")
        selected, ties, metrics = select_alpha_path(path, prep.age_va)
        if not np.array_equal(metrics, np.asarray([record["val_mae_pooled"] for record in records])):
            raise ValueError("validation metric path disagrees with selector")
        for record in records:
            record.update({"selected": record["alpha_index"] == selected, "minimum_tie_count": ties})
        arrays[kind + "__validation_prediction_path"] = path
        arrays[kind + "__selected_fit_predictions"] = fitting_predictions[selected].copy()
        arrays[kind + "__selected_alpha_index"] = np.asarray([selected], dtype=np.int64)
        choices[kind] = (selected, records[selected], path[selected].copy())
        alpha_records.extend(records)
    if len(alpha_records) != 40 or len(square_path) != 10:
        raise ValueError("expected40 alpha candidates plus10 separate legacy ridge candidates")

    # Every input alpha and the historical square selector are now fixed.
    square_off = square_index == 0
    square_correction = square_blocks[2] @ square_beta
    square_prediction = pred_p.copy() if square_off else horvath_inverse(base_score + prep.y_sd * square_correction)
    square_val = base_val_years if square_off else horvath_inverse(base_val + prep.y_sd * (square_blocks[1] @ square_beta))
    predictions[SQUARE_ARM] = square_prediction
    square_error = square_prediction - age[sc]
    infos.append({"seed": int(seed), "fold": int(fold), "arm": SQUARE_ARM, "base_model": "mlp_S_ridge_square",
                  "trajectory": "fixed_mlp_S_plus_ridge", "numerical_repeat": 0, "selector": "sel_pooled",
                  "mseed": int(mseed), "backbone_arm": "mlp_S__sel_pooled", "backbone_sha256": backbone_hash,
                  "base_best_epoch": info_p["best_epoch"], "base_epochs_run": info_p["epochs_run"],
                  "n_inputs": len(support), "n_params": n_params + len(support), "backbone_n_params": n_params,
                  "n_correction_features": len(support), "trainable_backbone_params": 0, "q": 0, "basis_sha256": "none",
                  **square_context, "graph_kind": "none", "edges_sha256": "none",
                  "ridge_candidate_index": square_index, "ridge_lambda": square_selected["ridge_lambda"], "correction_enabled": not square_off,
                  "val_mae": square_selected["val_mae_pooled"], "val_mae_pooled": square_selected["val_mae_pooled"],
                  "val_mae_cohort": cohort_mean_mae(square_val - prep.age_va, cohorts[va]),
                  **{key: square_selected[key] for key in ("fit_data_loss", "fit_penalty", "fit_objective", "stationarity_max_abs",
                     "stationarity_relative_l2", "coefficient_l2", "fit_correction_rms", "val_correction_rms")},
                  "score_correction_rms": float(np.sqrt(np.square(square_correction).mean())),
                  "val_prediction_change_mae_years": float(np.abs(square_val - base_val_years).mean()),
                  "score_prediction_change_mae_years": float(np.abs(square_prediction - pred_p).mean()),
                  "score_prediction_change_max_abs_years": float(np.abs(square_prediction - pred_p).max()),
                  "score_mae": float(np.abs(square_error).mean()), "score_mae_cohort": cohort_mean_mae(square_error, cohorts[sc])})

    graph_by_kind = {record["graph_kind"]: record for record in graph_records}
    for name, kind in HEADS:
        selected, chosen, val_prediction = choices[kind]
        alpha = float(denoise.ALPHA_GRID[selected])
        score_input = models[kind].transform(panel_designs[2], alpha)
        if selected == 0:
            if not np.array_equal(score_input, anchor_designs[2]):
                raise ValueError("selected alpha zero changed scoring inputs")
            prediction = pred_p.copy()
        else:
            prediction = predict_input(model_p, score_input, prep.y_mean, prep.y_sd, args)
        arm = name + "__sel_pooled"
        check_finite(arm, {"sc": prediction}, seed, fold)
        predictions[arm] = prediction
        arrays[kind + "__selected_scoring_predictions"] = prediction.copy()
        score_diagnostics = {"score_" + key: value for key, value in input_diagnostics(anchor_designs[2], score_input).items()}
        context = {"seed": int(seed), "fold": int(fold), "context_kind": kind,
                   "selected_alpha_index": selected, "selected_alpha": alpha,
                   "minimum_tie_count": chosen["minimum_tie_count"],
                   "validation_prediction_path_sha256": array_hash(arrays[kind + "__validation_prediction_path"]),
                   "selected_fit_predictions_sha256": array_hash(arrays[kind + "__selected_fit_predictions"]),
                   "selected_scoring_predictions_sha256": array_hash(prediction),
                   "fit_prediction_exact_baseline": chosen["fit_prediction_exact_baseline"],
                   "val_prediction_exact_baseline": chosen["val_prediction_exact_baseline"],
                   "score_prediction_exact_baseline": bool(np.array_equal(prediction, pred_p)),
                   "nonzero_alpha_exact_scoring_baseline": bool(selected != 0 and np.array_equal(prediction, pred_p)),
                   "selected_alpha_zero": selected == 0,
                   "source_dim": n_total, "inference_input_dtype": "float32", "representation_dtype": "float64",
                   **{key: value for key, value in chosen.items() if key.startswith(("fit_input_", "val_input_"))},
                   **score_diagnostics}
        context_records.append(context)
        graph_kind = kind if kind in graphs else "none"
        error = prediction - age[sc]
        infos.append({"seed": int(seed), "fold": int(fold), "arm": arm, "base_model": name,
                      "trajectory": "fixed_mlp_S_input_transform", "numerical_repeat": 0, "selector": "sel_pooled",
                      "mseed": int(mseed), "backbone_arm": "mlp_S__sel_pooled", "backbone_sha256": backbone_hash,
                      "base_best_epoch": info_p["best_epoch"], "base_epochs_run": info_p["epochs_run"],
                      "n_inputs": len(support), "n_params": n_params, "backbone_n_params": n_params,
                      "trainable_backbone_params": 0, "n_age_residual_correction_parameters": 0,
                      "q": 16 if kind == "pca16" else 0, "basis_sha256": "see_transform_artifacts" if kind == "pca16" else "none",
                      **context, "graph_kind": graph_kind,
                      "edges_sha256": "none" if graph_kind == "none" else graph_by_kind[graph_kind]["edges_sha256"],
                      "val_mae": chosen["val_mae_pooled"], "val_mae_pooled": chosen["val_mae_pooled"],
                      "val_mae_cohort": chosen["val_mae_cohort"],
                      "fit_prediction_change_mae_years": chosen["fit_prediction_change_mae_years"],
                      "val_prediction_change_mae_years": chosen["val_prediction_change_mae_years"],
                      "score_prediction_change_mae_years": float(np.mean(np.abs(prediction - pred_p))),
                      "score_prediction_change_max_abs_years": float(np.max(np.abs(prediction - pred_p))),
                      "score_mae": float(np.abs(error).mean()), "score_mae_cohort": cohort_mean_mae(error, cohorts[sc])})
    final_backbone_hash = parameter_hash(model_p)
    if final_backbone_hash != backbone_hash or tuple(array_hash(value) for value in panel_designs) != design_hashes:
        raise ValueError("input transformation mutated frozen inputs or MLP parameters")
    raw_edges = graphs["real"]
    arrays.update({"edges_raw_e8": raw_edges.copy(), "source_degree_raw_e8": graph_arrays["source_degree_real"].copy(),
                   "target_degree_raw_e8": graph_arrays["target_degree_real"].copy()})
    membership.update({"backbone_sha256": backbone_hash, "base_best_epoch": info_p["best_epoch"]})
    discovery_record = {"seed": int(seed), "fold": int(fold),
                        "helper_diagnostics": transform_diagnostics,
                        "raw_e8_edges_sha256": array_hash(raw_edges),
                        "raw_e8_source_degree_sha256": array_hash(arrays["source_degree_raw_e8"]),
                        "raw_e8_target_degree_sha256": array_hash(arrays["target_degree_raw_e8"]),
                        "raw_e8_outside_edge_count": len(raw_edges),
                        "prepared_fit_sha256": array_hash(prep.A_tr), "prepared_validation_sha256": array_hash(prep.A_va),
                        "prepared_scoring_sha256": array_hash(prep.A_t["sc"]), "target_fit_sha256": array_hash(prep.y_tr),
                        "target_validation_sha256": array_hash(prep.y_va), "normalized_fitting_residual_sha256": array_hash(residual),
                        "base_transformed_fit_sha256": array_hash(base_fit), "base_transformed_validation_sha256": array_hash(base_val),
                        "base_transformed_scoring_sha256": array_hash(base_score),
                        "baseline_input_sha256": {role: array_hash(values) for role, values in
                                                   zip(("fit", "validation", "scoring"), anchor_designs)},
                        "baseline_input_float32_sha256": {role: array_hash(values.astype(np.float32)) for role, values in
                                                           zip(("fit", "validation", "scoring"), anchor_designs)},
                        "backbone_before_inference_sha256": backbone_hash, "backbone_after_inference_sha256": final_backbone_hash,
                        "initial_state_sha256": initial_hash, "all_alpha_choices_before_selected_scoring": True,
                        "selected_state_saved_as_numeric_arrays": True, "new_alpha_path_rows": len(alpha_records),
                        "legacy_ridge_path_rows": len(square_path),
                        **{key: membership[key] for key in ("fit_rows_sha256", "validation_rows_sha256", "scoring_rows_sha256",
                           "screen_sha256", "cpg_sha256_S", "cpg_sha256_O", "target_mean", "target_sd", "backbone_sha256", "base_best_epoch")}}
    frames = []
    for info in infos:
        info.update(common)
        check_finite(info["arm"], {"sc": predictions[info["arm"]]}, seed, fold)
        frames.append(pd.DataFrame({"SampleID": samples.index[sc], "cohort": cohorts[sc], "seed": seed,
                                    "fold": fold, "arm": info["arm"], "age": age[sc], "pred": predictions[info["arm"]]}))
    for record in context_records:
        record.update({"seed": int(seed), "fold": int(fold)})
    if len(infos) != 11 or tuple(info["arm"] for info in infos) != ARMS:
        raise ValueError("unit output coverage/order differs from fixed11 arms")
    if len(context_records) != 6:
        raise ValueError("expected five input contexts and one legacy square context")
    return pd.concat(frames, ignore_index=True), infos, membership, graph_records, context_records, arrays, square_path, discovery_record, alpha_records


def summarize(units):
    """Report every output and paired primary contrasts without independent-unit inference."""
    summary = units.groupby("arm", sort=False)[["score_mae", "score_mae_cohort"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary["n_units"] = units.groupby("arm", sort=False).size().to_numpy()
    wide = units.pivot(index=["seed", "fold"], columns="arm", values=["score_mae", "score_mae_cohort"])
    candidate = PRIMARY
    pairs = []
    for reference in ARMS:
        if reference == candidate:
            continue
        for scale in ("score_mae_cohort", "score_mae"):
            values = wide[(scale, candidate)] - wide[(scale, reference)]
            row = {"arm": candidate, "reference": reference, "scale": scale, "n_units": len(values),
                   "family": "primary", "mean_diff": float(values.mean()), "median_diff": float(values.median()),
                   "sd_diff": float(values.std()), "units_arm_better": int((values < 0).sum()),
                   "units_exact_tie": int((values == 0).sum())}
            for seed, value in values.groupby(level="seed").mean().items():
                row[f"seed_{seed}_mean_diff"] = float(value)
            row["sd_across_seed_means"] = float(values.groupby(level="seed").mean().std())
            pairs.append(row)
    return summary, pd.DataFrame(pairs)


def memory_diagnostics(device):
    """Report process high-water RSS and PyTorch allocator peaks without resetting them."""
    native = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "linux":
        rss_bytes = int(native * 1024)
    elif sys.platform == "darwin":
        rss_bytes = int(native)
    else:
        raise RuntimeError("unsupported platform for unambiguous peak RSS units")
    cuda = str(device).startswith("cuda")
    return {"peak_process_rss_bytes": rss_bytes,
            "peak_process_rss_scope": "RUSAGE_SELF process lifetime high-water mark, including imports and input loading",
            "torch_cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if cuda else None,
            "torch_cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if cuda else None,
            "torch_cuda_memory_scope": "PyTorch allocator peak since process start; no reset; excludes non-PyTorch device allocations"}


def main(argv=None):
    """Run an explicitly pinned new experiment, or generated-data checks only."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-check-only", action="store_true")
    parser.add_argument("--self-check-output", help="new directory retaining generated-only complete artifacts")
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
                          "plan_sha256": PLAN_SHA, "e8_runner_sha256": E8_SHA,
                          "dependencies_sha256": mapping_hash(dependencies), "arms": list(ARMS),
                          "alpha_path_rows_per_unit": 40, "legacy_ridge_path_rows_per_unit": 10}, indent=2))
        return
    if opts.self_check_only:
        print(json.dumps(self_check(opts.self_check_output), indent=2, allow_nan=False))
        return
    if opts.self_check_output:
        raise SystemExit("--self-check-output requires --self-check-only")
    if opts.expected_script_sha256 != sha256(__file__) or opts.expected_dependencies_sha256 != mapping_hash(dependencies):
        raise SystemExit("exact script and dependency pins are required before any data loading")
    if sha256(PLAN) != PLAN_SHA:
        raise SystemExit("E13 plan drift")
    if any(hashes.get(key) != value for key, value in PINNED_HELPERS.items()):
        raise SystemExit("frozen E8 or inherited helper drift")
    if not re.fullmatch(r"_ac_[A-Za-z0-9_-]+", opts.out_tag):
        raise SystemExit("a new --out-tag beginning _ac_ is required")
    if (not opts.seeds or not opts.folds or len(set(opts.seeds)) != len(opts.seeds)
            or len(set(opts.folds)) != len(opts.folds) or not set(opts.seeds) <= {0, 1, 2}
            or not set(opts.folds) <= set(range(5))):
        raise SystemExit("invalid or duplicated seed/fold axes")
    out = RESULTS_DIR / f"input_denoise_context{opts.out_tag}"
    if out.exists():
        raise SystemExit(f"refusing existing output folder {out}")
    args = build_parser().parse_args(["--models", "enet", "mlp", "gcn", "--k", str(opts.k), "--device", str(opts.device)])
    out.mkdir(parents=True)
    start = time.monotonic()
    cfg = {**vars(opts), "status": "running", "created_at": utc_now(),
           "command": shlex.join([sys.executable, *sys.argv]), "commit": git_commit(),
           "script_sha256": sha256(__file__), "source_sha256": hashes, "plan_sha256": PLAN_SHA,
           "e8_runner_sha256": E8_SHA, "e8_completed_audit_sha256": E8_AUDIT_SHA,
           "dependencies_sha256": mapping_hash(dependencies), "environment": environment(), "training_args": vars(args),
           "blas_threads": BLAS_THREADS, "column_scale_floor": SCALE_FLOOR, "ridge_grid": list(RIDGE_GRID),
           "helper_sha256": hashes["frozen_input_denoise_ac.py"], "alpha_grid": list(map(float, denoise.ALPHA_GRID)),
           "pca_rank": 16, "pca_minimum_relative_singular_value": 1e-10,
           "base_prediction_convention": "float64 offset + inherited float32 MLP output times y_sd; unchanged inverse transform",
           "representation_dtype": "float64", "inference_input_dtype": "float32", "new_age_residual_fits": 0,
           "input_selection": "first minimum pooled validation year MAE; increasing alpha grid, exact off cache",
           "alpha_path_rows_per_unit": 40, "ridge_path_rows_per_unit": 10, "context_records_per_unit": 6,
           "rewire_seed_bases": list(e8.REWIRE_SEED_BASES), "swaps_per_edge": e8.SWAPS_PER_EDGE,
           "minimum_accepted_swaps": 1, "require_mutually_distinct_graphs": True,
           "graph_aggregation": "signed fitting-Pearson-weighted neighbor mean; exact E8 outside-to-S edges",
           "backup_normalization": "match actual fitting anchor mean and population SD, then normalize each positive blend",
           "shrinkage": "fitting-mean-preserving uniform input shrinkage; no restandardization",
           "arms": list(ARMS), "output_arms": list(ARMS), "neural_trajectories_per_unit": 1,
           "primary_arm": PRIMARY, "primary_selector": "sel_pooled", "primary_metric": "equal-unit mean cohort MAE",
           "expected_arm_units": len(opts.seeds) * len(opts.folds) * len(ARMS),
           "rows": "fit groups2-5, validation group0, scoring group1 of outer-training rows; outer-test rows excluded"}
    write_json(out / "config.json", cfg)
    try:
        from build_common_cpgs import load_common_matrix
        X, cpg_names, samples = load_common_matrix(mmap=True)
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
        cohorts, donors = study_groups(samples), donor_ids(samples)
        folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
        if list(folds.index) != list(samples.index):
            raise ValueError("outer fold rows differ from matrix rows")
        all_predictions, all_infos, memberships, graph_records = [], [], [], []
        context_records, ridge_records, discovery_records, alpha_records = [], [], [], []
        for seed in opts.seeds:
            for fold in opts.folds:
                pred, infos, member, graphs, contexts, arrays, path, discovery_record, alpha_path = run_unit(
                    X, cpg_names, samples, cohorts, donors, folds, seed, fold, args)
                binding = save_unit_artifacts(out, seed, fold, member, graphs, contexts, arrays)
                discovery_record.update(binding)
                discovery_records.append(discovery_record)
                for info in infos:
                    info.update(binding)
                all_predictions.append(pred)
                all_infos.extend(infos)
                memberships.append(member)
                graph_records.extend(graphs)
                context_records.extend(contexts)
                ridge_records.extend(path)
                alpha_records.extend(alpha_path)
                pd.DataFrame(all_infos).to_csv(out / "units.csv", index=False)
                print(f"completed seed={seed} fold={fold}; {len(all_infos)}/{cfg['expected_arm_units']} outputs", flush=True)
        predictions = pd.concat(all_predictions, ignore_index=True)
        units = pd.DataFrame(all_infos)
        if (len(units) != cfg["expected_arm_units"] or len(ridge_records) != len(memberships) * 10
                or len(alpha_records) != len(memberships) * 40 or len(context_records) != len(memberships) * 6
                or len(graph_records) != len(memberships) * 3
                or not np.isfinite(predictions[["age", "pred"]].to_numpy()).all()):
            raise ValueError("incomplete or non-finite run")
        predictions.to_csv(out / "predictions.csv.gz", index=False)
        summary, paired = summarize(units)
        summary.to_csv(out / "summary.csv", index=False)
        paired.to_csv(out / "paired.csv", index=False)
        pd.DataFrame(ridge_records).to_csv(out / "ridge_path.csv", index=False)
        pd.DataFrame(alpha_records).to_csv(out / "alpha_path.csv", index=False)
        write_jsonl(out / "memberships.jsonl", memberships)
        write_jsonl(out / "graphs.jsonl", graph_records)
        write_jsonl(out / "contexts.jsonl", context_records)
        write_jsonl(out / "discovery.jsonl", discovery_records)
        if sha256(PLAN) != PLAN_SHA:
            raise RuntimeError("plan drift during execution")
        if source_hashes() != hashes:
            raise RuntimeError("source drift during execution")
        cfg.update({"status": "complete", "completed_at": utc_now(), "completed_arm_units": len(units),
                    "prediction_rows": len(predictions), "ridge_path_rows": len(ridge_records),
                    "alpha_path_rows": len(alpha_records), "discovery_rows": len(discovery_records),
                    **memory_diagnostics(opts.device), "elapsed_seconds": time.monotonic() - start})
        write_json(out / "config.json", cfg)
    except BaseException as exc:
        cfg.update({"status": "failed", "failed_at": utc_now(), "error_type": type(exc).__name__,
                    "elapsed_seconds": time.monotonic() - start})
        write_json(out / "config.json", cfg)
        raise


def self_check(fixture_directory=None):
    """Run complete generated CPU units, unchanged references and selection-isolation checks."""
    from types import SimpleNamespace
    from unittest.mock import patch
    import tempfile
    from contextlib import redirect_stdout
    from io import StringIO
    import copy
    import shutil
    from data import horvath_transform

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rng = np.random.default_rng(20261108)
        checks = denoise.self_check()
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
        original_fit_models = denoise.fit_models
        transform_events = []
        observed = {}

        def tracked_prepare(*positional, **named):
            """Remember only generated role identities for call-order verification."""
            result = synthetic_prepare(*positional, **named)
            prep = result[0]
            observed["fit"] = array_hash(prep.A_tr.detach().cpu().numpy().astype(np.float64))
            observed["val"] = array_hash(prep.A_va.detach().cpu().numpy().astype(np.float64))
            observed["score"] = array_hash(prep.A_t["sc"].detach().cpu().numpy().astype(np.float64))
            return result

        class TrackedTransform:
            """Enforce that all validation candidates precede any scoring transform."""
            def __init__(self, kind, model):
                """Wrap one generated fitted transform without changing its arithmetic."""
                self.kind, self.model = kind, model

            def transform(self, values, alpha):
                """Record role and alpha, rejecting an early or repeated scoring curve."""
                digest = array_hash(values)
                role = next(key for key, value in observed.items() if value == digest)
                if role == "score":
                    assert sum(event[0] == "val" for event in transform_events) == 40
                    assert not any(event[0] == "score" and event[1] == self.kind for event in transform_events)
                transform_events.append((role, self.kind, alpha))
                return self.model.transform(values, alpha)

        def tracked_fit_models(*positional, **named):
            """Wrap generated transforms to check held-out inference order."""
            models, arrays, diagnostics = original_fit_models(*positional, **named)
            return {kind: TrackedTransform(kind, model) for kind, model in models.items()}, arrays, diagnostics

        with patch.object(module, "prepare_fold_with_enet_capture", tracked_prepare), patch.object(module, "fit_one", synthetic_native), \
                patch.object(e8, "prepare_fold_with_enet_capture", synthetic_prepare), patch.object(e8, "fit_one", synthetic_native), \
                patch.object(denoise, "fit_models", tracked_fit_models):
            output = run_unit(X, cpgs, samples, cohorts, donors, folds, 0, 0, args)
            assert len(transform_events) == 85 and sum(event[0] == "score" for event in transform_events) == 5
            pred, infos, member, graph_records, contexts, arrays, ridge_records, discovery, alpha_records = output
            reference_output = e8.run_unit(X, cpgs, samples, cohorts, donors, folds, 0, 0, args)
            reference, reference_infos = reference_output[:2]
            changed = samples.copy()
            changed.iloc[member["scoring_rows"], changed.columns.get_loc("Age")] += 100
            transform_events.clear()
            changed_output = run_unit(X, cpgs, changed, cohorts, donors, folds, 0, 0, args)
        assert len(infos) == 11 and set(pred.arm) == set(ARMS)
        assert len(ridge_records) == 10 and len(alpha_records) == 40
        assert len(pred) == 11 * len(member["scoring_rows"])
        assert np.array_equal(pred.pred.to_numpy(), changed_output[0].pred.to_numpy())
        assert all(np.array_equal(value, changed_output[5][key]) for key, value in arrays.items())
        assert ridge_records == changed_output[6] and alpha_records == changed_output[8]
        assert discovery == changed_output[7] and member == reference_output[2]
        for key in (key for key in reference_output[5] if key.startswith(("edges_", "source_degree_", "target_degree_", "square__"))):
            assert np.array_equal(arrays[key], reference_output[5][key]), key
        assert ridge_records == [record for record in reference_output[6] if record["context_kind"] == "square"]
        fields = ["best_epoch", "epochs_run", "best_epoch_pooled", "best_epoch_cohort", "best_alpha_index",
                  "alpha", "n_nonzero", "chosen_converged", "chosen_rel_gap", "chosen_iters", "path_not_converged",
                  "path_max_rel_gap", "val_mse_transformed", "val_mae", "val_mae_pooled", "val_mae_cohort",
                  "n_inputs", "n_params", "n_S", "n_O", "cpg_sha256_S", "cpg_sha256_O",
                  "ridge_candidate_index", "ridge_lambda", "correction_enabled", "backbone_sha256", "base_best_epoch"]
        for arm in REFERENCE_ARMS:
            assert np.array_equal(pred[pred.arm == arm].pred.to_numpy(), reference[reference.arm == arm].pred.to_numpy())
            own, old = next(row for row in infos if row["arm"] == arm), next(row for row in reference_infos if row["arm"] == arm)
            for key in fields:
                if key in old:
                    assert own[key] == old[key], (arm, key)
        baseline = pred[pred.arm == "mlp_S__sel_pooled"].pred.to_numpy()
        for name, kind in HEADS:
            assert np.array_equal(arrays[kind + "__validation_prediction_path"][0], arrays["validation_base_age"])
            row = next(row for row in infos if row["arm"] == name + "__sel_pooled")
            if row["selected_alpha_zero"]:
                assert np.array_equal(arrays[kind + "__selected_scoring_predictions"], baseline)
        for selected in range(8):
            path = np.full((8, 5), 10.0)
            path[selected] = 1.0
            chosen, ties, _ = select_alpha_path(path, np.ones(5))
            assert chosen == selected and ties == 1
        assert select_alpha_path(np.zeros((8, 5)), np.ones(5))[:2] == (0, 8)
        path = np.full((8, 5), 10.0)
        path[2] = path[6] = 1.0
        assert select_alpha_path(path, np.ones(5))[:2] == (2, 2)
        saved_names = arrays["backbone__names"].tolist()
        saved_parameters = set(arrays["backbone__parameter_names"].tolist())
        state_hash = mapping_hash({name: array_hash(arrays[f"backbone__tensor_{i:03d}"])
                                  for i, name in enumerate(saved_names) if name in saved_parameters})
        assert state_hash == discovery["backbone_before_inference_sha256"] == discovery["backbone_after_inference_sha256"]
        with tempfile.TemporaryDirectory(prefix="input_denoise_arrays_") as temporary:
            bound = copy.deepcopy(output)
            binding = save_unit_artifacts(temporary, 0, 0, bound[2], bound[3], bound[4], bound[5])
            with np.load(Path(temporary) / binding["artifact_path"], allow_pickle=False) as saved:
                assert set(saved.files) == set(arrays)
                for key, value in arrays.items():
                    assert np.array_equal(saved[key], value)
        import build_common_cpgs
        current_hashes = source_hashes()
        dependencies = {key: value for key, value in current_hashes.items() if key != Path(__file__).name}
        launch = ["--seeds", "0", "--folds", "0", "--device", "cpu", "--out-tag", "_ac_generated",
                  "--expected-script-sha256", sha256(__file__), "--expected-dependencies-sha256", mapping_hash(dependencies)]
        with tempfile.TemporaryDirectory(prefix="input_denoise_main_") as temporary:
            with patch.object(module, "RESULTS_DIR", Path(temporary)), patch.object(module, "PLAN_SHA", sha256(PLAN)), \
                    patch.object(build_common_cpgs, "load_common_matrix", return_value=(X, cpgs, samples)), \
                    patch.object(pd, "read_csv", return_value=folds), patch.object(module, "run_unit", return_value=copy.deepcopy(output)), \
                    patch.object(module, "study_groups", return_value=cohorts), patch.object(module, "donor_ids", return_value=donors), \
                    redirect_stdout(StringIO()):
                main(launch)
            run = Path(temporary) / "input_denoise_context_ac_generated"
            config = json.loads((run / "config.json").read_text())
            assert config["status"] == "complete" and config["completed_arm_units"] == 11
            assert config["alpha_path_rows"] == 40 and config["ridge_path_rows"] == 10
            assert len(pd.read_csv(run / "alpha_path.csv")) == 40
            assert len(pd.read_csv(run / "ridge_path.csv")) == 10
            assert len(pd.read_csv(run / "predictions.csv.gz")) == len(pred)
            if fixture_directory is not None:
                shutil.copytree(run, Path(fixture_directory))
            with patch.object(module, "RESULTS_DIR", Path(temporary)), patch.object(module, "PLAN_SHA", sha256(PLAN)), \
                    patch.object(build_common_cpgs, "load_common_matrix", side_effect=AssertionError("overwrite attempted")):
                try:
                    main(launch)
                except SystemExit as error:
                    assert "refusing existing output" in str(error)
                else:
                    raise AssertionError("existing run accepted")
        with tempfile.TemporaryDirectory(prefix="input_denoise_bad_pin_") as temporary:
            with patch.object(module, "RESULTS_DIR", Path(temporary)), \
                    patch.object(build_common_cpgs, "load_common_matrix", side_effect=AssertionError("data loaded before source gate")):
                try:
                    main(["--out-tag", "_ac_generated_bad_pin"])
                except SystemExit as error:
                    assert "exact script and dependency pins" in str(error)
                else:
                    raise AssertionError("missing source pin accepted")
            assert not list(Path(temporary).iterdir())
        real_sha256 = sha256
        plan_reads = {"count": 0}

        def drifting_plan_sha256(path):
            """Simulate only a completion-time plan change on generated artifacts."""
            if Path(path).resolve() == PLAN.resolve():
                plan_reads["count"] += 1
                if plan_reads["count"] > 1:
                    return "0" * 64
            return real_sha256(path)

        with tempfile.TemporaryDirectory(prefix="input_denoise_completion_pin_") as temporary:
            with patch.object(module, "RESULTS_DIR", Path(temporary)), patch.object(module, "PLAN_SHA", real_sha256(PLAN)), \
                    patch.object(module, "sha256", side_effect=drifting_plan_sha256), \
                    patch.object(build_common_cpgs, "load_common_matrix", return_value=(X, cpgs, samples)), \
                    patch.object(pd, "read_csv", return_value=folds), patch.object(module, "run_unit", return_value=copy.deepcopy(output)), \
                    patch.object(module, "study_groups", return_value=cohorts), patch.object(module, "donor_ids", return_value=donors), \
                    redirect_stdout(StringIO()):
                try:
                    main(launch)
                except RuntimeError as error:
                    assert str(error) == "plan drift during execution"
                else:
                    raise AssertionError("completion plan drift accepted")
            failed = json.loads((Path(temporary) / "input_denoise_context_ac_generated/config.json").read_text())
            assert failed["status"] == "failed" and "completed_at" not in failed
        summary, paired = summarize(pd.DataFrame(infos))
        assert len(summary) == 11 and len(paired) == 20
        return {"status": "passed", "generated_data_only": True, "device": "cpu", "output_arms": 11,
                "synthetic_prediction_rows": len(pred), "exact_e8_continuity_arms": 6,
                "legacy_ridge_path_rows": 10, "alpha_path_rows": 40, "graph_arrays_exact": True,
                "all_selections_before_selected_scoring": True, "one_selected_scoring_transform_per_arm": True,
                "scoring_label_independence": True, "all_alpha_selection_modes_and_ties": True,
                "npz_allow_pickle_false_roundtrip": True, "saved_numeric_state_hash_matches": True,
                "mocked_main_artifact_schema": True, "immutable_output_gate": True, "source_gate_precedes_data": True,
                "completion_pin_failure_prevents_complete_status": True,
                "square_transform_and_path_exact": True, "all_memberships_targets_backbone_exact": True,
                "helper_checks": checks}
    finally:
        torch.set_num_threads(old_threads)


if __name__ == "__main__":
    main()
