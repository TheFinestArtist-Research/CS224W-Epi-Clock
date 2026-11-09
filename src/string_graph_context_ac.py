"""E12: separately weighted STRING edge-product corrections to the fixed compact MLP.

Annotation pairings are frozen before correction fitting. All validation choices precede correction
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
import string_products_ac as products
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
PLAN_SHA = "1a7053695a9dd781c6346dc083edaf9ea029ac805943b2472b55976657846a15"
PLAN = Path(__file__).resolve().parents[1] / "reports/analysis/ac_string_products_20261108/PLAN.md"
PINNED_HELPERS = {**e8.PINNED_HELPERS, "graph_interaction_context_ac.py": E8_SHA,
                  "composition_ridge_ac.py": "e42b7c6e4f01c961c5d7336162dbeef8afaf30655e1e7452f1313289f345c189",
                  "gene_graph.py": "7cc026e4ccab77cae5fd6d32bdce07a67178c05dcb6746c9f5578772793676d7",
                  "bipartite_gates_ac.py": "b1f23e06d2d02440349bb1b9fce0576f4e902b1258268f04a55515eee06657ac",
                  "config.py": "23ecb2aa9c1d57dcdb917de11f7dc55c6a81b87b39680cb24ebf948d0ff64bf7"}
HEADS = (
    ("mlp_S_string_ridge_A", "additive"),
    ("mlp_S_string_ridge_products", "real"),
    ("mlp_S_string_ridge_products_rew0", "rew0"),
    ("mlp_S_string_ridge_products_rew1", "rew1"),
    ("mlp_S_string_ridge_endpoint_squares", "endpoint_squares"),
    ("mlp_S_string_ridge_within_s_products", "within_s"),
)
SQUARE_ARM = "mlp_S_ridge_square__sel_pooled"
REFERENCE_ARMS = e8.REFERENCE_ARMS + (SQUARE_ARM,)
ARMS = REFERENCE_ARMS + tuple(name + "__sel_pooled" for name, _ in HEADS)
PRIMARY = "mlp_S_string_ridge_products__sel_pooled"
assert len(ARMS) == len(set(ARMS)) == 12


def source_hashes():
    """Fingerprint this runner, its numerical helper and inherited first-party code."""
    hashes = e8.source_hashes()
    hashes[Path(__file__).name] = sha256(__file__)
    for name in PINNED_HELPERS:
        hashes[name] = sha256(Path(__file__).parent / name)
    return hashes


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, annotation_inputs):
    """Fit one unchanged MLP and seven convex heads without scoring-based selection."""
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
    discovery = products.build_graphs(prep.cpgs, support, seed, fold, annotation_inputs)
    graphs, graph_records = discovery["graphs"], discovery["graph_records"]
    blocks, context_records, feature_arrays, feature_diagnostics = products.build_features(panel_designs, bases, support, discovery)
    if set(blocks) != {kind for _, kind in HEADS}:
        raise ValueError("helper feature blocks differ from the fixed six outputs")
    arrays.update(discovery["arrays"])
    arrays.update(feature_arrays)
    context_by_kind = {record["context_kind"]: record for record in context_records}
    if len(context_records) != 6 or set(context_by_kind) != set(blocks):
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

    choices, joint_path, path_arrays = products.fit_joint_paths(
        blocks, residual, base_val, prep.age_va, prep.y_sd, base_val_years,
    )
    arrays.update(path_arrays)
    arrays.update({"validation_age": np.asarray(prep.age_va, dtype=np.float64),
                   "validation_base_age": base_val_years.copy()})
    kind_to_arm = {kind: name + "__sel_pooled" for name, kind in HEADS}
    for record in joint_path:
        record.update({"seed": int(seed), "fold": int(fold), "arm": kind_to_arm[record["context_kind"]]})
    path_records = square_path + joint_path
    if len(path_records) != 115:
        raise ValueError("path coverage differs from ten legacy plus105 nested candidates")

    # Every correction selector above has completed before any correction score.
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

    selected_sources = np.asarray(discovery["outside_sources"], dtype=np.int64)
    graph_by_kind = {record["graph_kind"]: record for record in graph_records}
    for name, kind in HEADS:
        choice, context = choices[kind], context_by_kind[kind]
        selected, beta = choice["record"], choice["beta"]
        prediction, correction = chosen_predictions[kind], chosen_corrections[kind]
        val_prediction = choice["val_predictions"]
        arm = kind_to_arm[kind]
        check_finite(arm, {"sc": prediction}, seed, fold)
        predictions[arm] = prediction
        error = prediction - age[sc]
        family = selected["candidate_family"]
        n_additive, n_extension = choice["n_additive_features"], choice["n_extension_features"]
        context.update({"selected_candidate_index": choice["selected_index"],
                        "selected_coefficients_sha256": array_hash(beta),
                        "coefficient_path_sha256": array_hash(choice["coefficient_path"]),
                        "validation_prediction_path_sha256": array_hash(choice["val_prediction_path"])})
        graph_kind = {"real": "real", "rew0": "rew0", "rew1": "rew1"}.get(kind, "none")
        infos.append({"seed": int(seed), "fold": int(fold), "arm": arm, "base_model": name,
                      "trajectory": "fixed_mlp_S_plus_nested_ridge", "numerical_repeat": 0, "selector": "sel_pooled",
                      "mseed": int(mseed), "backbone_arm": "mlp_S__sel_pooled", "backbone_sha256": backbone_hash,
                      "base_best_epoch": info_p["best_epoch"], "base_epochs_run": info_p["epochs_run"],
                      "n_inputs": n_additive + n_extension, "n_params": n_params + n_additive + n_extension,
                      "backbone_n_params": n_params, "n_correction_features": n_additive + n_extension,
                      "n_additive_features": n_additive, "n_extension_features": n_extension,
                      "n_predictor_cpgs": len(support) + len(selected_sources), "n_U": len(selected_sources),
                      "cpg_sha256_U": e8.cpg_list_sha256(prep.cpgs, selected_sources),
                      "selected_fitted_parameters": 0 if family == "off" else n_additive if family == "additive" else n_additive + n_extension,
                      "trainable_backbone_params": 0, "q": 0, "basis_sha256": "none", **context,
                      "additive_transform_sha256": context_by_kind["additive"]["transform_sha256"],
                      "graph_kind": graph_kind, "edges_sha256": "none" if graph_kind == "none" else graph_by_kind[graph_kind]["edges_sha256"],
                      "ridge_candidate_index": choice["selected_index"], "ridge_lambda": selected["ridge_lambda"],
                      "candidate_family": family, "source_candidate_index": selected["source_candidate_index"],
                      **{key: selected[key] for key in ("primitive_kind", "solver_mode", "solver_dimension", "primitive_design_width") if key in selected},
                      "stationarity_space": selected["stationarity_space"], "correction_enabled": family != "off",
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
        raise ValueError("discovery/correction mutated frozen inputs or MLP parameters")
    raw_edges, _ = e8.partition_anchor_edges(prep.graphs(0)["comethyl"][0], n_total, support)
    raw_source, raw_target = e8.validate_edges(raw_edges, n_total, support)
    arrays.update({"edges_raw_e8": raw_edges, "source_degree_raw_e8": raw_source, "target_degree_raw_e8": raw_target,
                   "selected_outside_sources": selected_sources})
    membership.update({"backbone_sha256": backbone_hash, "base_best_epoch": info_p["best_epoch"]})
    discovery_record = {"seed": int(seed), "fold": int(fold), **discovery["diagnostics"],
                        "feature_diagnostics": feature_diagnostics,
                        "annotation_provenance": annotation_inputs["provenance"],
                        "n_U": len(selected_sources), "selected_outside_sources": selected_sources.tolist(),
                        "cpg_sha256_U": e8.cpg_list_sha256(prep.cpgs, selected_sources),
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
    if len(infos) != 12 or tuple(info["arm"] for info in infos) != ARMS:
        raise ValueError("unit output coverage/order differs from the fixed12 arms")
    return pd.concat(frames, ignore_index=True), infos, membership, graph_records, context_records, arrays, path_records, discovery_record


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
        raise SystemExit("E12 plan drift")
    if any(hashes.get(key) != value for key, value in PINNED_HELPERS.items()):
        raise SystemExit("frozen E8 or inherited helper drift")
    if not re.fullmatch(r"_ac_[A-Za-z0-9_-]+", opts.out_tag):
        raise SystemExit("a new --out-tag beginning _ac_ is required")
    if (not opts.seeds or not opts.folds or len(set(opts.seeds)) != len(opts.seeds)
            or len(set(opts.folds)) != len(opts.folds) or not set(opts.seeds) <= {0, 1, 2}
            or not set(opts.folds) <= set(range(5))):
        raise SystemExit("invalid or duplicated seed/fold axes")
    out = RESULTS_DIR / f"string_graph_context{opts.out_tag}"
    if out.exists():
        raise SystemExit(f"refusing existing output folder {out}")
    args = build_parser().parse_args(["--models", "enet", "mlp", "gcn", "--k", str(opts.k), "--device", str(opts.device)])
    annotation_inputs = products.load_annotation_inputs()
    out.mkdir(parents=True)
    start = time.monotonic()
    cfg = {**vars(opts), "status": "running", "created_at": utc_now(), "command": shlex.join([sys.executable, *sys.argv]),
           "commit": git_commit(), "script_sha256": sha256(__file__), "source_sha256": hashes, "plan_sha256": PLAN_SHA, "e8_runner_sha256": E8_SHA,
           "dependencies_sha256": mapping_hash(dependencies), "environment": environment(), "training_args": vars(args),
           "blas_threads": BLAS_THREADS, "column_scale_floor": SCALE_FLOOR, "ridge_grid": list(RIDGE_GRID),
           "ridge_objective": "||r-Zb||^2/(2*n_fit) + lambda*||b||^2/2; no extra intercept",
           "base_prediction_convention": "float64 offset + inherited float32 MLP output times y_sd; r=(transformed_y-base_transformed)/y_sd in float64",
           "helper_sha256": hashes["string_products_ac.py"],
           "annotation_provenance": annotation_inputs["provenance"],
           "within_pair_seed_base": 99000, "string_min_score": 700, "string_max_degree": 10,
           "string_kinds": ["string"], "feature_output_scale": 1.0,
           "new_solver": "primal Gram if p<=n, otherwise dual; same-lambda objective, no eigentruncation",
           "correction_selection": "first pooled validation-year MAE minimum; off, cached A, joint candidates",
           "additive_features": "X_S,X_U,B; U unique STRING outside sources in increasing panel-position order",
           "ridge_path_rows_per_unit": 115, "context_records_per_unit": 7,
           "rewire_seed_bases": list(e8.REWIRE_SEED_BASES), "swaps_per_edge": e8.SWAPS_PER_EDGE,
           "minimum_accepted_swaps": 1, "require_mutually_distinct_graphs": True,
           "graph_aggregation": "one separate raw source*anchor product per canonical edge; no aggregation; CPU float64",
           "graph_construction": "pinned annotation-only full-panel STRING score700/top10 before outside-to-S extraction; two degree-preserving rewires",
           "arms": list(ARMS), "output_arms": list(ARMS), "neural_trajectories_per_unit": 1,
           "primary_arm": "mlp_S_string_ridge_products__sel_pooled", "primary_selector": "sel_pooled",
           "primary_metric": "equal-unit mean cohort MAE", "expected_arm_units": len(opts.seeds) * len(opts.folds) * len(ARMS),
           "rows": "fit groups2-5, validation group0, scoring group1 of outer-training rows; outer-test rows excluded from fitting, validation and correction scoring"}
    write_json(out / "config.json", cfg)
    try:
        from build_common_cpgs import load_common_matrix
        X, cpg_names, samples = load_common_matrix(mmap=True)
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
        cohorts, donors = study_groups(samples), donor_ids(samples)
        folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
        if list(folds.index) != list(samples.index):
            raise ValueError("outer fold rows differ from matrix rows")
        all_predictions, all_infos, memberships, graph_records, context_records, ridge_records, discovery_records = [], [], [], [], [], [], []
        for seed in opts.seeds:
            for fold in opts.folds:
                pred, infos, member, graphs, contexts, arrays, path, discovery_record = run_unit(
                    X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, annotation_inputs,
                )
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
                pd.DataFrame(all_infos).to_csv(out / "units.csv", index=False)
                print(f"completed seed={seed} fold={fold}; {len(all_infos)}/{cfg['expected_arm_units']} outputs", flush=True)
        predictions = pd.concat(all_predictions, ignore_index=True)
        units = pd.DataFrame(all_infos)
        if (len(units) != cfg["expected_arm_units"] or len(ridge_records) != len(memberships) * 115
                or len(context_records) != len(memberships) * 7 or len(graph_records) != len(memberships) * 3
                or not np.isfinite(predictions[["age", "pred"]].to_numpy()).all()):
            raise ValueError("incomplete or non-finite run")
        predictions.to_csv(out / "predictions.csv.gz", index=False)
        summary, paired = summarize(units)
        summary.to_csv(out / "summary.csv", index=False)
        paired.to_csv(out / "paired.csv", index=False)
        pd.DataFrame(ridge_records).to_csv(out / "ridge_path.csv", index=False)
        write_jsonl(out / "memberships.jsonl", memberships)
        write_jsonl(out / "graphs.jsonl", graph_records)
        write_jsonl(out / "contexts.jsonl", context_records)
        write_jsonl(out / "discovery.jsonl", discovery_records)
        products.verify_annotation_inputs(annotation_inputs)
        if sha256(PLAN) != PLAN_SHA:
            raise RuntimeError("plan drift during execution")
        if source_hashes() != hashes:
            raise RuntimeError("source drift during execution")
        cfg.update({"status": "complete", "completed_at": utc_now(), "completed_arm_units": len(units),
                    "prediction_rows": len(predictions), "ridge_path_rows": len(ridge_records), "discovery_rows": len(discovery_records),
                    **memory_diagnostics(opts.device),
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
    from contextlib import redirect_stdout
    from io import StringIO
    from data import horvath_transform

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rng = np.random.default_rng(20261108)
        checks = products.self_check()["checks"]
        n, p, n_s = 300, 80, 24
        X = rng.normal(size=(n, p)).astype(np.float32)
        cpgs = np.asarray([f"cg_generated_{j}" for j in range(p)])
        samples = pd.DataFrame({"Age": 45 + 8 * np.tanh(X[:, 0]) + rng.normal(size=n)}, index=[f"generated_{i}" for i in range(n)])
        cohorts = np.repeat(np.asarray([f"cohort_{i:02d}" for i in range(30)]), 10)
        donors = np.asarray([f"donor_{i}" for i in range(n)])
        folds = pd.DataFrame({"lso_s0": np.repeat(np.arange(30) % 5, 10)}, index=samples.index)
        support = np.arange(n_s, dtype=np.int64)
        annotation_inputs, annotation_table = products.generated_annotation_inputs(cpgs, support, 0, 0)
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
                patch.object(e8, "prepare_fold_with_enet_capture", synthetic_prepare), patch.object(e8, "fit_one", synthetic_native), \
                patch.object(products, "read_annotation_rows", return_value=annotation_table):
            output = run_unit(X, cpgs, samples, cohorts, donors, folds, 0, 0, args, annotation_inputs)
            pred, infos, member, graph_records, context_records, arrays, ridge_records, discovery_record = output
            reference_output = e8.run_unit(X, cpgs, samples, cohorts, donors, folds, 0, 0, args)
            reference, reference_infos = reference_output[:2]
            changed = samples.copy()
            changed.iloc[member["scoring_rows"], changed.columns.get_loc("Age")] += 100
            changed_output = run_unit(X, cpgs, changed, cohorts, donors, folds, 0, 0, args, annotation_inputs)
        assert len(infos) == 12 and set(pred.arm) == set(ARMS) and len(ridge_records) == 115
        assert len(pred) == 12 * len(member["scoring_rows"])
        assert np.array_equal(pred.pred.to_numpy(), changed_output[0].pred.to_numpy())
        assert all(np.array_equal(value, changed_output[5][key]) for key, value in arrays.items())
        assert ridge_records == changed_output[6]
        assert discovery_record == changed_output[7]
        assert member == reference_output[2]
        for new_key, old_key in (("edges_raw_e8", "edges_real"), ("source_degree_raw_e8", "source_degree_real"), ("target_degree_raw_e8", "target_degree_real")):
            assert np.array_equal(arrays[new_key], reference_output[5][old_key])
        for key in (k for k in arrays if k.startswith("square__")):
            assert np.array_equal(arrays[key], reference_output[5][key])
        expected_square = [r for r in reference_output[6] if r["context_kind"] == "square"]
        assert [r for r in ridge_records if r["context_kind"] == "square"] == expected_square
        for _, kind in HEADS[1:]:
            np.testing.assert_array_equal(arrays[kind + "__validation_prediction_path"][:10],
                                          arrays["additive__validation_prediction_path"])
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
        with tempfile.TemporaryDirectory(prefix="string_graph_synthetic_") as temporary:
            binding = save_unit_artifacts(temporary, 0, 0, member, graph_records, context_records, arrays)
            with np.load(Path(temporary) / binding["artifact_path"], allow_pickle=False) as saved:
                assert set(saved.files) == set(arrays) and all(np.array_equal(saved[key], value) for key, value in arrays.items())
            write_jsonl(Path(temporary) / "memberships.jsonl", [member])
            write_jsonl(Path(temporary) / "graphs.jsonl", graph_records)
            write_jsonl(Path(temporary) / "contexts.jsonl", context_records)
            discovery_record.update(binding)
            write_jsonl(Path(temporary) / "discovery.jsonl", [discovery_record])
        # Exercise exported config and schema with the already generated unit.
        import build_common_cpgs
        hashes = source_hashes()
        dependencies = {key: value for key, value in hashes.items() if key != Path(__file__).name}
        with tempfile.TemporaryDirectory(prefix="string_main_synthetic_") as temporary:
            with patch.object(module, "RESULTS_DIR", Path(temporary)), \
                    patch.object(build_common_cpgs, "load_common_matrix", return_value=(X, cpgs, samples)), \
                    patch.object(pd, "read_csv", return_value=folds), patch.object(module, "run_unit", return_value=output), \
                    patch.object(module, "study_groups", return_value=cohorts), patch.object(module, "donor_ids", return_value=donors), \
                    patch.object(products, "load_annotation_inputs", return_value=annotation_inputs), \
                    patch.object(products, "verify_annotation_inputs", return_value=None), redirect_stdout(StringIO()):
                main(["--seeds", "0", "--folds", "0", "--device", "cpu", "--out-tag", "_ac_synthetic",
                      "--expected-script-sha256", sha256(__file__), "--expected-dependencies-sha256", mapping_hash(dependencies)])
            result = Path(temporary) / "string_graph_context_ac_synthetic"
            config = json.loads((result / "config.json").read_text())
            assert config["status"] == "complete" and config["completed_arm_units"] == 12
            assert config["peak_process_rss_bytes"] > 0 and config["torch_cuda_peak_allocated_bytes"] is None
            assert config["torch_cuda_peak_reserved_bytes"] is None
            assert config["ridge_path_rows"] == 115 and config["prediction_rows"] == len(pred)
            assert config["plan_sha256"] == PLAN_SHA and config["helper_sha256"] == hashes["string_products_ac.py"]
            assert len((result / "discovery.jsonl").read_text().splitlines()) == 1
            assert len((result / "contexts.jsonl").read_text().splitlines()) == 7
        # A failed final pin check must never publish a complete run.
        with tempfile.TemporaryDirectory(prefix="string_completion_gate_synthetic_") as temporary:
            with patch.object(module, "RESULTS_DIR", Path(temporary)), \
                    patch.object(build_common_cpgs, "load_common_matrix", return_value=(X, cpgs, samples)), \
                    patch.object(pd, "read_csv", return_value=folds), patch.object(module, "run_unit", return_value=output), \
                    patch.object(module, "study_groups", return_value=cohorts), patch.object(module, "donor_ids", return_value=donors), \
                    patch.object(products, "load_annotation_inputs", return_value=annotation_inputs), \
                    patch.object(products, "verify_annotation_inputs", side_effect=ValueError("generated completion pin rejection")), \
                    redirect_stdout(StringIO()):
                try:
                    main(["--seeds", "0", "--folds", "0", "--device", "cpu", "--out-tag", "_ac_generated_completion_reject",
                          "--expected-script-sha256", sha256(__file__), "--expected-dependencies-sha256", mapping_hash(dependencies)])
                except ValueError as error:
                    assert str(error) == "generated completion pin rejection"
                else:
                    raise AssertionError("completion pin failure accepted")
            failed = json.loads((Path(temporary) / "string_graph_context_ac_generated_completion_reject/config.json").read_text())
            assert failed["status"] == "failed" and "completed_at" not in failed
        # A rejected annotation/inventory gate must precede matrix loading and fitting.
        with tempfile.TemporaryDirectory(prefix="string_gate_synthetic_") as temporary:
            with patch.object(module, "RESULTS_DIR", Path(temporary)), \
                    patch.object(products, "load_annotation_inputs", side_effect=ValueError("generated pin rejection")), \
                    patch.object(build_common_cpgs, "load_common_matrix", side_effect=AssertionError("matrix loaded before annotation gate")), \
                    patch.object(module, "run_unit", side_effect=AssertionError("fit before annotation gate")):
                try:
                    main(["--seeds", "0", "--folds", "0", "--device", "cpu", "--out-tag", "_ac_generated_reject",
                          "--expected-script-sha256", sha256(__file__), "--expected-dependencies-sha256", mapping_hash(dependencies)])
                except ValueError as error:
                    assert str(error) == "generated pin rejection"
                else:
                    raise AssertionError("annotation gate failure accepted")
            assert not (Path(temporary) / "string_graph_context_ac_generated_reject").exists()
        summary, paired = summarize(pd.DataFrame(infos))
        assert len(summary) == 12 and len(paired) == 22
        assert len(context_records) == 7 and len(graph_records) == 3
        return {"status": "passed", "generated_data_only": True, "device": "cpu", "output_arms": 12,
                "synthetic_prediction_rows": len(pred), "exact_e8_continuity_arms": 6, "ridge_path_rows": 115,
                "graph_degrees_and_duplicates": True, "all_selections_before_correction_scoring": True,
                "deterministic_rewiring": True, "scoring_label_independence": True,
                "npz_allow_pickle_false_roundtrip": True, "mocked_main_artifact_schema": True, "annotation_gate_precedes_model_data_and_fits": True, "completion_pin_failure_prevents_complete_status": True, "original_raw_bipartite_identity": True,
                "square_transform_and_path_exact": True, "all_memberships_targets_backbone_exact": True, **checks}
    finally:
        torch.set_num_threads(old_threads)

if __name__ == "__main__":
    main()
