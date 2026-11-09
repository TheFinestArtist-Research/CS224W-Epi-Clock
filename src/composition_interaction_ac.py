"""E11: composition-dependent product corrections to the fixed compact MLP.

All learned feature transforms use fitting rows only. All validation choices precede correction
scoring. Five original EN/MLP outputs and the legacy S-square correction retain
their E8 identities. This source does not authorize an experiment launch.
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
import composition_ridge_ac as products
from config import PROCESSED_DIR
import pyarrow.parquet as pq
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
PLAN_SHA = "83d7daafd8d7e0c978b9dc55ee8406dbe9082f78d65c9eb610031258729afd01"
PLAN = Path(__file__).resolve().parents[1] / "reports/analysis/ac_composition_interaction_20261108/PLAN.md"
DERIVATION_SOURCE_SHA = "d3dc44f85277a070fb0f02edeaf0b0c4cd5bc644f1bc56dc5b930d8a34b98ad4"
PINNED_HELPERS = {**e8.PINNED_HELPERS, "graph_interaction_context_ac.py": E8_SHA,
                  "cell_composition.py": DERIVATION_SOURCE_SHA}
INPUT_SHA256 = {"cell_composition_train.parquet": "880696649a5e60ca420161fa09b82879302291db8a9eb77df748d01930d680d4",
                "train_common_samples.tsv": "295abe1506e8f10dc76aa3e99f8489a1350a1372dc73d8c8a161d6fd53ae7e83"}
SAMPLE_ORDER_SHA = "a966b357922535f55c42f03554dd1053d005990145016fbcfd7b2cf87bf0cc0c"
FRACTION_COLUMNS = tuple("reinius__" + value for value in
                         ("neutrophil", "nk_cell", "b_cell", "cd4_t_cell", "cd8_t_cell", "monocyte"))
QUALITY_COLUMNS = ("reinius__raw_sum", "reinius__rmse", "reinius__intercept_fit_offset",
                   "sample__median_beta", "sample__frac_beta_gt_0.8")
HEADS = tuple(("mlp_S_context_ridge_" + kind, kind) for kind in
              ("A0", "Ac", "Afull", "cell_products", "cell_perm0", "cell_perm1", "pc_products"))
SQUARE_ARM = "mlp_S_ridge_square__sel_pooled"
REFERENCE_ARMS = e8.REFERENCE_ARMS + (SQUARE_ARM,)
ARMS = REFERENCE_ARMS + tuple(name + "__sel_pooled" for name, _ in HEADS)
PRIMARY = "mlp_S_context_ridge_cell_products__sel_pooled"
assert len(ARMS) == len(set(ARMS)) == 13


def source_hashes():
    """Fingerprint this runner, numerical helper, derivation source and inherited code."""
    hashes = e8.source_hashes()
    hashes[Path(__file__).name] = sha256(__file__)
    hashes["cell_composition.py"] = sha256(Path(__file__).parent / "cell_composition.py")
    return hashes


def validate_context_table(table, sample_ids):
    """Align explicitly required fields and reject missing, duplicate or invalid context."""
    ids = pd.Index(sample_ids)
    if not ids.is_unique or not table.index.is_unique or not table.columns.is_unique:
        raise ValueError("context/sample IDs or column names are duplicated")
    if ids.hasnans or table.index.hasnans or set(ids) != set(table.index):
        raise ValueError("context sample IDs do not match original samples")
    required = list(FRACTION_COLUMNS + QUALITY_COLUMNS)
    if not set(required) <= set(table.columns):
        raise ValueError("required composition/quality field missing; no rebuild permitted")
    aligned = table.loc[ids, required].to_numpy(dtype=np.float64)
    if not np.isfinite(aligned).all():
        raise ValueError("nonfinite composition/quality context; no imputation permitted")
    fractions, quality = aligned[:, :6].copy(), aligned[:, 6:].copy()
    if ((fractions < 0) | (fractions > 1)).any() or np.max(np.abs(fractions.sum(axis=1) - 1)) > 1e-6:
        raise ValueError("stored fractions violate unit-simplex tolerance; no renormalization permitted")
    return fractions, quality


def verify_context_hashes():
    """Check existing covariate and original row-list inputs without rebuilding data."""
    actual = {name: sha256(PROCESSED_DIR / name) for name in INPUT_SHA256}
    if actual != INPUT_SHA256:
        raise ValueError("frozen composition/sample source input hash differs")
    return actual


def load_context_inputs():
    """Read the pinned existing eleven covariates and sample IDs before any model fit."""
    hashes = verify_context_hashes()
    sample_path = PROCESSED_DIR / "train_common_samples.tsv"
    ids_frame = pd.read_csv(sample_path, sep="\t", usecols=["SampleID"], dtype=str)
    ids = ids_frame["SampleID"].to_numpy()
    if len(ids) != 7418 or ordered_hash(ids) != SAMPLE_ORDER_SHA:
        raise ValueError("original7418 sample ID order differs")
    path = PROCESSED_DIR / "cell_composition_train.parquet"
    schema = pq.read_schema(path)
    if len(schema.names) != len(set(schema.names)):
        raise ValueError("duplicate stored context field names")
    table = pd.read_parquet(path, columns=list(FRACTION_COLUMNS + QUALITY_COLUMNS))
    fractions, quality = validate_context_table(table, ids)
    if verify_context_hashes() != hashes:
        raise ValueError("context inputs changed during reading")
    return {"sample_ids": ids, "fractions": fractions, "quality": quality,
            "input_sha256": hashes, "sample_ids_sha256": ordered_hash(ids),
            "fractions_sha256": array_hash(fractions), "quality_sha256": array_hash(quality)}


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, context_inputs):
    """Fit one unchanged MLP and eight convex heads without scoring-based selection."""
    if not np.array_equal(context_inputs["sample_ids"], samples.index.to_numpy()):
        raise ValueError("context rows differ from inherited sample order")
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
    roles = (fit, va, sc)
    fractions = tuple(context_inputs["fractions"][rows].copy() for rows in roles)
    quality = tuple(context_inputs["quality"][rows].copy() for rows in roles)
    blocks, context_records, feature_arrays, diagnostics = products.build_features(
        panel_designs, (base_fit, base_val, base_score), fractions, quality,
        tuple(cohorts[rows] for rows in roles), roles, support, seed, fold,
    )
    if set(blocks) != {kind for _, kind in HEADS}:
        raise ValueError("helper feature blocks differ from the fixed seven outputs")
    arrays.update(feature_arrays)
    context_by_kind = {record["context_kind"]: record for record in context_records}
    if len(context_records) != 7 or set(context_by_kind) != set(blocks):
        raise ValueError("helper context metadata coverage differs")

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

    choices, nested_path, path_arrays = products.fit_nested_paths(
        blocks, residual, base_val, prep.age_va, prep.y_sd, base_val_years,
    )
    arrays.update(path_arrays)
    arrays.update({"validation_age": np.asarray(prep.age_va, dtype=np.float64),
                   "validation_base_age": base_val_years.copy()})
    kind_to_arm = {kind: name + "__sel_pooled" for name, kind in HEADS}
    for record in nested_path:
        record.update({"seed": int(seed), "fold": int(fold), "arm": kind_to_arm[record["context_kind"]]})
    path_records = square_path + nested_path
    if len(path_records) != 215:
        raise ValueError("path coverage differs from ten legacy plus205 hierarchical candidates")

    # Every correction selector has completed before any correction scoring prediction.
    chosen_predictions, chosen_corrections = products.predict_choices(choices, blocks, base_score, prep.y_sd, pred_p)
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

    for name, kind in HEADS:
        choice, context = choices[kind], context_by_kind[kind]
        selected, beta = choice["record"], choice["beta"]
        prediction, correction = chosen_predictions[kind], chosen_corrections[kind]
        val_prediction = choice["val_predictions"]
        arm = kind_to_arm[kind]
        check_finite(arm, {"sc": prediction}, seed, fold)
        predictions[arm] = prediction
        error = prediction - age[sc]
        width = choice["design_width"]
        context.update({"selected_candidate_index": choice["selected_index"],
                        "selected_coefficients_sha256": array_hash(beta),
                        "coefficient_path_sha256": array_hash(choice["coefficient_path"]),
                        "validation_prediction_path_sha256": array_hash(choice["val_prediction_path"])})
        infos.append({"seed": int(seed), "fold": int(fold), "arm": arm, "base_model": name,
                      "trajectory": "fixed_mlp_S_plus_composition_nested_ridge", "numerical_repeat": 0, "selector": "sel_pooled",
                      "mseed": int(mseed), "backbone_arm": "mlp_S__sel_pooled", "backbone_sha256": backbone_hash,
                      "base_best_epoch": info_p["best_epoch"], "base_epochs_run": info_p["epochs_run"],
                      "n_inputs": width, "n_params": n_params + width, "backbone_n_params": n_params,
                      "n_correction_features": width, "n_additive_features": choice["n_additive_features"],
                      "n_extension_features": choice["n_extension_features"], "selected_fitted_parameters": choice["selected_fitted_parameters"],
                      "trainable_backbone_params": 0, "q": 0, "basis_sha256": "none", **context,
                      "graph_kind": "none", "edges_sha256": "none",
                      "ridge_candidate_index": choice["selected_index"], "ridge_lambda": selected["ridge_lambda"],
                      "candidate_family": selected["candidate_family"], "primitive_kind": selected["primitive_kind"],
                      "source_candidate_index": selected["source_candidate_index"], "stationarity_space": selected["stationarity_space"],
                      "correction_enabled": selected["candidate_family"] != "off",
                      "val_mae": selected["val_mae_pooled"], "val_mae_pooled": selected["val_mae_pooled"],
                      "val_mae_cohort": cohort_mean_mae(val_prediction - prep.age_va, cohorts[va]),
                      **{key: selected[key] for key in ("fit_data_loss", "fit_penalty", "fit_objective", "stationarity_max_abs",
                         "stationarity_relative_l2", "coefficient_l2", "fit_correction_rms", "val_correction_rms")},
                      "score_correction_rms": float(np.sqrt(np.square(correction).mean())),
                      "val_prediction_change_mae_years": float(np.abs(val_prediction - base_val_years).mean()),
                      "score_prediction_change_mae_years": float(np.abs(prediction - pred_p).mean()),
                      "score_prediction_change_max_abs_years": float(np.abs(prediction - pred_p).max()),
                      "score_mae": float(np.abs(error).mean()), "score_mae_cohort": cohort_mean_mae(error, cohorts[sc])})
    if parameter_hash(model_p) != backbone_hash or tuple(array_hash(value) for value in panel_designs) != design_hashes:
        raise ValueError("context correction mutated frozen inputs or MLP parameters")
    raw_edges, _ = e8.partition_anchor_edges(prep.graphs(0)["comethyl"][0], n_total, support)
    raw_source, raw_target = e8.validate_edges(raw_edges, n_total, support)
    arrays.update({"edges_raw_e8": raw_edges, "source_degree_raw_e8": raw_source, "target_degree_raw_e8": raw_target,
                   "context_sample_ids": np.asarray(context_inputs["sample_ids"], dtype=str),
                   "fraction_column_names": np.asarray(FRACTION_COLUMNS), "quality_column_names": np.asarray(QUALITY_COLUMNS)})
    membership.update({"backbone_sha256": backbone_hash, "base_best_epoch": info_p["best_epoch"]})
    context_record = {"seed": int(seed), "fold": int(fold), **diagnostics,
                      "context_input_sha256": context_inputs["input_sha256"], "sample_ids_sha256": context_inputs["sample_ids_sha256"],
                      "all_fractions_sha256": context_inputs["fractions_sha256"], "all_quality_sha256": context_inputs["quality_sha256"],
                      "raw_e8_edges_sha256": array_hash(raw_edges), "raw_e8_source_degree_sha256": array_hash(raw_source),
                      "raw_e8_target_degree_sha256": array_hash(raw_target), "raw_e8_outside_edge_count": len(raw_edges),
                      "prepared_fit_sha256": array_hash(prep.A_tr), "prepared_validation_sha256": array_hash(prep.A_va),
                      "prepared_scoring_sha256": array_hash(prep.A_t["sc"]), "target_fit_sha256": array_hash(prep.y_tr),
                      "target_validation_sha256": array_hash(prep.y_va), "normalized_fitting_residual_sha256": array_hash(residual),
                      "base_transformed_fit_sha256": array_hash(base_fit), "base_transformed_validation_sha256": array_hash(base_val),
                      "base_transformed_scoring_sha256": array_hash(base_score),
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
    if len(infos) != 13 or tuple(info["arm"] for info in infos) != ARMS:
        raise ValueError("unit output coverage/order differs from fixed13 arms")
    return pd.concat(frames, ignore_index=True), infos, membership, context_records, arrays, path_records, context_record


def summarize(units):
    """Report every output and paired primary contrasts without independent-unit inference."""
    summary = units.groupby("arm", sort=False)[["score_mae", "score_mae_cohort"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    summary["n_units"] = units.groupby("arm", sort=False).size().to_numpy()
    wide = units.pivot(index=["seed", "fold"], columns="arm", values=["score_mae", "score_mae_cohort"])
    candidate = PRIMARY
    pairs = []
    comparisons = [(PRIMARY, reference, "primary") for reference in ARMS if reference != PRIMARY]
    comparisons += [("mlp_S_context_ridge_Ac__sel_pooled", "mlp_S_context_ridge_A0__sel_pooled", "additive_composition"),
                    ("mlp_S_context_ridge_Afull__sel_pooled", "mlp_S_context_ridge_Ac__sel_pooled", "additive_quality")]
    for candidate, reference, family in comparisons:
        for scale in ("score_mae_cohort", "score_mae"):
            values = wide[(scale, candidate)] - wide[(scale, reference)]
            row = {"arm": candidate, "reference": reference, "scale": scale, "n_units": len(values),
                   "family": family, "mean_diff": float(values.mean()), "median_diff": float(values.median()),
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
        raise SystemExit("E11 plan drift")
    if any(hashes.get(key) != value for key, value in PINNED_HELPERS.items()):
        raise SystemExit("frozen E8 or inherited helper drift")
    if not re.fullmatch(r"_ac_[A-Za-z0-9_-]+", opts.out_tag):
        raise SystemExit("a new --out-tag beginning _ac_ is required")
    if (not opts.seeds or not opts.folds or len(set(opts.seeds)) != len(opts.seeds)
            or len(set(opts.folds)) != len(opts.folds) or not set(opts.seeds) <= {0, 1, 2}
            or not set(opts.folds) <= set(range(5))):
        raise SystemExit("invalid or duplicated seed/fold axes")
    out = RESULTS_DIR / f"composition_interaction{opts.out_tag}"
    if out.exists():
        raise SystemExit(f"refusing existing output folder {out}")
    args = build_parser().parse_args(["--models", "enet", "mlp", "gcn", "--k", str(opts.k), "--device", str(opts.device)])
    context_inputs = load_context_inputs()
    out.mkdir(parents=True)
    start = time.monotonic()
    cfg = {**vars(opts), "status": "running", "created_at": utc_now(), "command": shlex.join([sys.executable, *sys.argv]),
           "commit": git_commit(), "script_sha256": sha256(__file__), "source_sha256": hashes, "plan_sha256": PLAN_SHA, "e8_runner_sha256": E8_SHA,
           "dependencies_sha256": mapping_hash(dependencies), "environment": environment(), "training_args": vars(args),
           "blas_threads": BLAS_THREADS, "column_scale_floor": SCALE_FLOOR, "ridge_grid": list(RIDGE_GRID),
           "ridge_objective": "||r-Zb||^2/(2*n_fit) + lambda*||b||^2/2; no extra intercept",
           "base_prediction_convention": "float64 offset + inherited float32 MLP output times y_sd; r=(transformed_y-base_transformed)/y_sd in float64",
           "helper_sha256": hashes["composition_ridge_ac.py"],
           "context_input_sha256": dict(context_inputs["input_sha256"]),
           "context_input_paths": {name: str(PROCESSED_DIR / name) for name in INPUT_SHA256},
           "context_sample_ids_sha256": context_inputs["sample_ids_sha256"],
           "context_fractions_sha256": context_inputs["fractions_sha256"], "context_quality_sha256": context_inputs["quality_sha256"],
           "fraction_columns": list(FRACTION_COLUMNS), "quality_columns": list(QUALITY_COLUMNS),
           "fraction_sum_tolerance": 1e-6, "fraction_renormalization": False, "context_imputation": False,
           "product_scale": 1 / np.sqrt(5), "contrast": "fixed6x5 Helmert; fitting-centered contrasts for products",
           "permutation_seed_bases": [101000, 102000], "permutation_scope": "whole fraction vectors within cohort and role; no redraw",
           "pc_components": 5, "pc_relative_rank_threshold": 1e-10, "pc_scores": "fitting-centered X_S; deterministic signs; no whitening",
           "new_solver": "primal Gram if p<=n, otherwise dual; samelambda objective, no eigentruncation",
           "correction_selection": "first pooled validation-year MAE minimum; off,A0,Ac,Afull,joint fixed hierarchy",
           "ridge_path_rows_per_unit": 215, "context_records_per_unit": 8,
           "arms": list(ARMS), "output_arms": list(ARMS), "neural_trajectories_per_unit": 1,
           "primary_arm": PRIMARY, "primary_selector": "sel_pooled",
           "primary_metric": "equal-unit mean cohort MAE", "expected_arm_units": len(opts.seeds) * len(opts.folds) * len(ARMS),
           "rows": "fit groups2-5, validation group0, scoring group1 of outer-training rows; outer-test rows excluded from fitting, validation and correction scoring"}
    write_json(out / "config.json", cfg)
    try:
        from build_common_cpgs import load_common_matrix
        X, cpg_names, samples = load_common_matrix(mmap=True)
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
        if not np.array_equal(samples.index.to_numpy(), context_inputs["sample_ids"]):
            raise ValueError("loaded matrix sample IDs differ from pinned context order")
        cohorts, donors = study_groups(samples), donor_ids(samples)
        folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
        if list(folds.index) != list(samples.index):
            raise ValueError("outer fold rows differ from matrix rows")
        all_predictions, all_infos, memberships, context_records, ridge_records, composition_records = [], [], [], [], [], []
        for seed in opts.seeds:
            for fold in opts.folds:
                pred, infos, member, contexts, arrays, path, composition_record = run_unit(
                    X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, context_inputs,
                )
                binding = save_unit_artifacts(out, seed, fold, member, [], contexts, arrays)
                composition_record.update(binding)
                composition_records.append(composition_record)
                for info in infos:
                    info.update(binding)
                all_predictions.append(pred)
                all_infos.extend(infos)
                memberships.append(member)
                context_records.extend(contexts)
                ridge_records.extend(path)
                pd.DataFrame(all_infos).to_csv(out / "units.csv", index=False)
                print(f"completed seed={seed} fold={fold}; {len(all_infos)}/{cfg['expected_arm_units']} outputs", flush=True)
        predictions = pd.concat(all_predictions, ignore_index=True)
        units = pd.DataFrame(all_infos)
        if (len(units) != cfg["expected_arm_units"] or len(ridge_records) != len(memberships) * 215
                or len(context_records) != len(memberships) * 8
                or not np.isfinite(predictions[["age", "pred"]].to_numpy()).all()):
            raise ValueError("incomplete or non-finite run")
        predictions.to_csv(out / "predictions.csv.gz", index=False)
        summary, paired = summarize(units)
        summary.to_csv(out / "summary.csv", index=False)
        paired.to_csv(out / "paired.csv", index=False)
        pd.DataFrame(ridge_records).to_csv(out / "ridge_path.csv", index=False)
        write_jsonl(out / "memberships.jsonl", memberships)
        write_jsonl(out / "contexts.jsonl", context_records)
        write_jsonl(out / "composition.jsonl", composition_records)
        if (verify_context_hashes() != context_inputs["input_sha256"]
                or array_hash(context_inputs["fractions"]) != context_inputs["fractions_sha256"]
                or array_hash(context_inputs["quality"]) != context_inputs["quality_sha256"]):
            raise RuntimeError("context inputs changed during execution")
        if source_hashes() != hashes:
            raise RuntimeError("source drift during execution")
        cfg.update({"status": "complete", "completed_at": utc_now(), "completed_arm_units": len(units),
                    "prediction_rows": len(predictions), "ridge_path_rows": len(ridge_records), "composition_rows": len(composition_records),
                    **memory_diagnostics(opts.device),
                    "elapsed_seconds": time.monotonic() - start})
        write_json(out / "config.json", cfg)
    except BaseException as exc:
        cfg.update({"status": "failed", "failed_at": utc_now(), "error_type": type(exc).__name__,
                    "elapsed_seconds": time.monotonic() - start})
        write_json(out / "config.json", cfg)
        raise


def context_loader_checks():
    """Exercise context validation and frozen-input gates on temporary generated tables."""
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    module = sys.modules[__name__]
    rng = np.random.default_rng(17)
    ids = np.asarray([f"context_generated_{i}" for i in range(7418)])
    f = rng.dirichlet(np.ones(6), size=len(ids)).astype(np.float32)
    q = rng.normal(size=(len(ids), 5)).astype(np.float32)
    table = pd.DataFrame(np.column_stack((f, q)), columns=FRACTION_COLUMNS + QUALITY_COLUMNS,
                         index=pd.Index(ids, name="SampleID"))
    actual_f, actual_q = validate_context_table(table.iloc[::-1], ids)
    np.testing.assert_array_equal(actual_f, f.astype(np.float64))
    np.testing.assert_array_equal(actual_q, q.astype(np.float64))
    for defect in ("duplicate_id", "missing_id", "duplicate_column", "missing_column", "nan", "fraction_range", "fraction_sum"):
        broken = table.copy()
        if defect == "duplicate_id":
            broken.index = pd.Index([ids[0], *ids[:-1]])
        elif defect == "missing_id":
            broken = broken.iloc[:-1]
        elif defect == "duplicate_column":
            broken = pd.concat((broken, broken.iloc[:, :1]), axis=1)
        elif defect == "missing_column":
            broken = broken.drop(columns=[QUALITY_COLUMNS[0]])
        elif defect == "nan":
            broken.iloc[0, -1] = np.nan
        elif defect == "fraction_range":
            broken.iloc[0, 0] = -0.1
        else:
            broken.iloc[0, :6] = 0.1
        try:
            validate_context_table(broken, ids)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid context accepted: " + defect)
    with TemporaryDirectory(prefix="composition_loader_synthetic_") as tmp:
        directory = Path(tmp)
        table.to_parquet(directory / "cell_composition_train.parquet")
        pd.DataFrame({"SampleID": ids}).to_csv(directory / "train_common_samples.tsv", sep="\t", index=False)
        pins = {name: sha256(directory / name) for name in INPUT_SHA256}
        with patch.object(module, "PROCESSED_DIR", directory), patch.object(module, "INPUT_SHA256", pins), \
                patch.object(module, "SAMPLE_ORDER_SHA", ordered_hash(ids)):
            context = load_context_inputs()
            np.testing.assert_array_equal(context["fractions"], f.astype(np.float64))
            np.testing.assert_array_equal(context["quality"], q.astype(np.float64))
            with patch.object(module, "SAMPLE_ORDER_SHA", "0" * 64):
                try:
                    load_context_inputs()
                except ValueError:
                    pass
                else:
                    raise AssertionError("wrong ID order hash accepted")
            (directory / "cell_composition_train.parquet").write_bytes(b"changed generated file")
            with patch.object(pd, "read_parquet", side_effect=AssertionError("read before source gate")):
                try:
                    load_context_inputs()
                except ValueError:
                    pass
                else:
                    raise AssertionError("changed input accepted")
    return {"exact_input_alignment_and_cast": True, "invalid_context_and_hash_gates": True,
            "no_fraction_renormalization_or_imputation": True}


def self_check():
    """Run generated CPU data only, including full schema and six-reference E8 parity."""
    from types import SimpleNamespace
    from unittest.mock import patch
    import tempfile
    from contextlib import redirect_stdout
    from io import StringIO
    from data import horvath_transform

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rng = np.random.default_rng(20261108)
        checks = products.self_check()["checks"]
        checks.update(context_loader_checks())
        n, p, n_s = 300, 80, 24
        X = rng.normal(size=(n, p)).astype(np.float32)
        cpgs = np.asarray([f"cg_generated_{j}" for j in range(p)])
        samples = pd.DataFrame({"Age": 45 + 8 * np.tanh(X[:, 0]) + rng.normal(size=n)}, index=[f"generated_{i}" for i in range(n)])
        cohorts = np.repeat(np.asarray([f"cohort_{i:02d}" for i in range(30)]), 10)
        donors = np.asarray([f"donor_{i}" for i in range(n)])
        folds = pd.DataFrame({"lso_s0": np.repeat(np.arange(30) % 5, 10)}, index=samples.index)
        fraction_values = rng.dirichlet(np.ones(6), size=n).astype(np.float32).astype(np.float64)
        quality_values = rng.normal(size=(n, 5)).astype(np.float32).astype(np.float64)
        context_inputs = {"sample_ids": samples.index.to_numpy(), "fractions": fraction_values, "quality": quality_values,
                          "input_sha256": dict(INPUT_SHA256), "sample_ids_sha256": ordered_hash(samples.index),
                          "fractions_sha256": array_hash(fraction_values), "quality_sha256": array_hash(quality_values)}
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
        with patch.object(module, "prepare_fold_with_enet_capture", synthetic_prepare), patch.object(module, "fit_one", synthetic_native), \
                patch.object(e8, "prepare_fold_with_enet_capture", synthetic_prepare), patch.object(e8, "fit_one", synthetic_native):
            output = run_unit(X, cpgs, samples, cohorts, donors, folds, 0, 0, args, context_inputs)
            pred, infos, member, context_records, arrays, ridge_records, composition_record = output
            reference_output = e8.run_unit(X, cpgs, samples, cohorts, donors, folds, 0, 0, args)
            reference, reference_infos = reference_output[:2]
            changed = samples.copy()
            changed.iloc[member["scoring_rows"], changed.columns.get_loc("Age")] += 100
            changed_output = run_unit(X, cpgs, changed, cohorts, donors, folds, 0, 0, args, context_inputs)
        assert len(infos) == 13 and set(pred.arm) == set(ARMS) and len(ridge_records) == 215
        assert len(pred) == 13 * len(member["scoring_rows"])
        assert np.array_equal(pred.pred.to_numpy(), changed_output[0].pred.to_numpy())
        assert all(np.array_equal(value, changed_output[4][key]) for key, value in arrays.items())
        assert ridge_records == changed_output[5]
        assert composition_record == changed_output[6]
        assert member == reference_output[2]
        for new_key, old_key in (("edges_raw_e8", "edges_real"), ("source_degree_raw_e8", "source_degree_real"), ("target_degree_raw_e8", "target_degree_real")):
            assert np.array_equal(arrays[new_key], reference_output[5][old_key])
        for key in (k for k in arrays if k.startswith("square__")):
            assert np.array_equal(arrays[key], reference_output[5][key])
        expected_square = [r for r in reference_output[6] if r["context_kind"] == "square"]
        assert [r for r in ridge_records if r["context_kind"] == "square"] == expected_square
        for kind, previous, length in (("Ac", "A0", 10), ("Afull", "Ac", 19),
                                        *((kind, "Afull", 28) for _, kind in HEADS[3:])):
            np.testing.assert_array_equal(arrays[kind + "__validation_prediction_path"][:length],
                                          arrays[previous + "__validation_prediction_path"])
        fields = ["best_epoch", "epochs_run", "best_epoch_pooled", "best_epoch_cohort", "best_alpha_index",
                  "alpha", "n_nonzero", "chosen_converged", "chosen_rel_gap", "chosen_iters", "path_not_converged",
                  "path_max_rel_gap", "val_mse_transformed", "val_mae", "val_mae_pooled", "val_mae_cohort",
                  "n_inputs", "n_params", "n_S", "n_O", "cpg_sha256_S", "cpg_sha256_O",
                  "ridge_candidate_index", "ridge_lambda", "correction_enabled", "backbone_sha256", "base_best_epoch"]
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
        with tempfile.TemporaryDirectory(prefix="composition_graph_synthetic_") as temporary:
            binding = save_unit_artifacts(temporary, 0, 0, member, [], context_records, arrays)
            with np.load(Path(temporary) / binding["artifact_path"], allow_pickle=False) as saved:
                assert set(saved.files) == set(arrays) and all(np.array_equal(saved[key], value) for key, value in arrays.items())
            write_jsonl(Path(temporary) / "memberships.jsonl", [member])
            write_jsonl(Path(temporary) / "contexts.jsonl", context_records)
            composition_record.update(binding)
            write_jsonl(Path(temporary) / "composition.jsonl", [composition_record])
        # Exercise exported config and schema with the already generated unit.
        import build_common_cpgs
        hashes = source_hashes()
        dependencies = {key: value for key, value in hashes.items() if key != Path(__file__).name}
        with tempfile.TemporaryDirectory(prefix="composition_main_synthetic_") as temporary:
            with patch.object(module, "RESULTS_DIR", Path(temporary)), \
                    patch.object(build_common_cpgs, "load_common_matrix", return_value=(X, cpgs, samples)), \
                    patch.object(pd, "read_csv", return_value=folds), patch.object(module, "run_unit", return_value=output), \
                    patch.object(module, "study_groups", return_value=cohorts), patch.object(module, "donor_ids", return_value=donors), \
                    patch.object(module, "load_context_inputs", return_value=context_inputs), \
                    patch.object(module, "verify_context_hashes", return_value=dict(INPUT_SHA256)), redirect_stdout(StringIO()):
                main(["--seeds", "0", "--folds", "0", "--device", "cpu", "--out-tag", "_ac_synthetic",
                      "--expected-script-sha256", sha256(__file__), "--expected-dependencies-sha256", mapping_hash(dependencies)])
            result = Path(temporary) / "composition_interaction_ac_synthetic"
            config = json.loads((result / "config.json").read_text())
            assert config["status"] == "complete" and config["completed_arm_units"] == 13
            assert config["peak_process_rss_bytes"] > 0 and config["torch_cuda_peak_allocated_bytes"] is None
            assert config["torch_cuda_peak_reserved_bytes"] is None
            assert config["ridge_path_rows"] == 215 and config["prediction_rows"] == len(pred)
            assert config["plan_sha256"] == PLAN_SHA and config["helper_sha256"] == hashes["composition_ridge_ac.py"]
            assert len((result / "composition.jsonl").read_text().splitlines()) == 1
            assert len((result / "contexts.jsonl").read_text().splitlines()) == 8
        summary, paired = summarize(pd.DataFrame(infos))
        assert len(summary) == 13 and len(paired) == 28
        assert len(context_records) == 8
        return {"status": "passed", "generated_data_only": True, "device": "cpu", "output_arms": 13,
                "synthetic_prediction_rows": len(pred), "exact_e8_continuity_arms": 6, "ridge_path_rows": 215,
                "all_selections_before_correction_scoring": True,
                "scoring_label_independence": True,
                "npz_allow_pickle_false_roundtrip": True, "mocked_main_artifact_schema": True, "original_raw_bipartite_identity": True,
                "square_transform_and_path_exact": True, "all_memberships_targets_backbone_exact": True, **checks}
    finally:
        torch.set_num_threads(old_threads)

if __name__ == "__main__":
    main()
