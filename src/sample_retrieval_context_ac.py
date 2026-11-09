"""E14: fitting-participant retrieval around the unchanged compact MLP.

Only fitting rows enter the bank. All seven validation choices precede selected
scoring inference. Completed E13 baseline continuity is a required input gate.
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
import sample_retrieval_ac as retrieval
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
E13_RUNNER_SHA = "6937ddb099d5fd729198b09e4f4258af340d855d69a065c468218f9916f0a5a8"
E13_PLAN_SHA = "5518ba8ba9e374aec624d72ae815e88ee857388a35a9b87e8533d59102093d1b"
PLAN_SHA = "b35d68385e76f005744de4943d75639f4a992e0c8073f05e1655005466a9ae8f"
PLAN = Path(__file__).resolve().parents[1] / "reports/analysis/ac_sample_retrieval_20261108/PLAN.md"
PINNED_HELPERS = {**e8.PINNED_HELPERS, "graph_interaction_context_ac.py": E8_SHA}
HEADS = (
    ("mlp_S_knn32_target", "target"),
    ("mlp_S_knn32_mlp_pred", "mlp_pred"),
    ("mlp_S_knn32_scalar_b_target", "scalar_b_target"),
    ("mlp_S_knn32_cohort_mean_target", "cohort_mean_target"),
    ("mlp_S_knn32_target_perm0", "perm0"),
    ("mlp_S_knn32_target_perm1", "perm1"),
    ("mlp_S_global_target_mean", "global_target_mean"),
)
SQUARE_ARM = "mlp_S_ridge_square__sel_pooled"
REFERENCE_ARMS = e8.REFERENCE_ARMS + (SQUARE_ARM,)
ARMS = REFERENCE_ARMS + tuple(name + "__sel_pooled" for name, _ in HEADS)
PRIMARY = "mlp_S_knn32_target__sel_pooled"
assert len(ARMS) == len(set(ARMS)) == 13


def source_hashes():
    """Fingerprint this runner, its retrieval helper and inherited first-party code."""
    hashes = e8.source_hashes()
    hashes[Path(__file__).name] = sha256(__file__)
    for name in PINNED_HELPERS:
        hashes[name] = sha256(Path(__file__).parent / name)
    hashes["sample_retrieval_ac.py"] = sha256(Path(__file__).parent / "sample_retrieval_ac.py")
    return hashes


def safe_parent_path(value):
    """Reject closed paths and lexical symlinks before resolving a parent input."""
    path = Path(value).expanduser()
    path = path if path.is_absolute() else Path.cwd() / path
    if (".." in path.parts or "runs_with_test_metrics" in path.parts or "Agent" in path.parts
            or any(re.fullmatch(r"(?:train_log_.*\.csv|history_.*\.json|q_.*\.log)", part) for part in path.parts)):
        raise ValueError("closed or unsafe parent path")
    for component in (path, *path.parents):
        if component.is_symlink():
            raise ValueError("symlinked parent path is not permitted")
    return path.resolve()


def verify_parent_e13(parent):
    """Recheck immutable parent audit and all relative input bindings without parsing scores."""
    if sha256(parent["audit_path"]) != parent["audit_sha256"]:
        raise ValueError("E13 completed audit changed")
    root = Path(parent["run"])
    for name, digest in parent["input_sha256"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe parent relative input")
        path = safe_parent_path(root / relative)
        if not path.is_file() or path.is_symlink() or root not in path.resolve().parents or sha256(path) != digest:
            raise ValueError("E13 bound input changed: " + name)


def load_parent_e13(run, audit_path, expected_sha256):
    """Require audited full E13 completion before loading any new project-data matrix."""
    if not expected_sha256 or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise ValueError("explicit completed E13 audit SHA256 is required")
    if run is None or audit_path is None:
        raise ValueError("explicit E13 run and audit paths are required")
    run, audit_path = safe_parent_path(run), safe_parent_path(audit_path)
    if not run.name.startswith("input_denoise_context_ac_") or "smoke" in run.name:
        raise ValueError("E13 parent must name a full run")
    if sha256(audit_path) != expected_sha256:
        raise ValueError("E13 audit SHA256 differs")
    audit = json.loads(audit_path.read_text())
    if (audit.get("valid") is not True or audit.get("scope") != "full"
            or audit.get("fixed_screen_evaluated") is not True
            or (audit.get("arm_units"), audit.get("prediction_rows"), audit.get("alpha_path_rows"), audit.get("ridge_path_rows"))
            != (165, 162789, 600, 150)):
        raise ValueError("E13 parent lacks successful full completion")
    provenance = audit.get("provenance", {})
    if (provenance.get("completed_before_prediction_read") is not True
            or provenance.get("plan_sha256") != E13_PLAN_SHA
            or provenance.get("source_sha256", {}).get("input_denoise_context_ac.py") != E13_RUNNER_SHA):
        raise ValueError("E13 parent source/provenance differs")
    required = {"config.json", "units.csv", "predictions.csv.gz", "summary.csv", "paired.csv",
                "memberships.jsonl", "graphs.jsonl", "contexts.jsonl", "discovery.jsonl",
                "ridge_path.csv", "alpha_path.csv"}
    required.update(f"artifacts/unit_s{seed}_f{fold}.npz" for seed in range(3) for fold in range(5))
    if set(audit.get("input_sha256", {})) != required:
        raise ValueError("incomplete E13 parent input manifest")
    parent = {"run": str(run), "recorded_audit_run": audit["run"], "audit_path": str(audit_path),
              "audit_sha256": expected_sha256, "input_sha256": audit["input_sha256"],
              "source_sha256": provenance["source_sha256"], "plan_sha256": E13_PLAN_SHA,
              "runtime_root_relocation_explicit": str(run) != audit["run"]}
    verify_parent_e13(parent)
    config = json.loads((run / "config.json").read_text())
    if (config.get("status") != "complete" or config.get("seeds") != [0, 1, 2]
            or config.get("folds") != list(range(5)) or config.get("script_sha256") != E13_RUNNER_SHA
            or config.get("plan_sha256") != E13_PLAN_SHA
            or config.get("source_sha256") != provenance["source_sha256"]):
        raise ValueError("bound E13 config is not the expected completed parent")
    members = [json.loads(line) for line in (run / "memberships.jsonl").read_text().splitlines()]
    discoveries = [json.loads(line) for line in (run / "discovery.jsonl").read_text().splitlines()]
    expected_units = {(seed, fold) for seed in range(3) for fold in range(5)}
    member_map = {(int(row["seed"]), int(row["fold"])): row for row in members}
    discovery_map = {(int(row["seed"]), int(row["fold"])): row for row in discoveries}
    if len(members) != 15 or len(discoveries) != 15 or set(member_map) != expected_units or set(discovery_map) != expected_units:
        raise ValueError("E13 parent baseline coverage differs")
    parent["members"] = member_map
    parent["discoveries"] = discovery_map
    return parent


def parent_provenance(parent):
    """Expose bound parent identities without copying candidate outcomes into config."""
    return {key: value for key, value in parent.items() if key not in {"members", "discoveries"}}


def check_parent_unit(parent, seed, fold, member, inputs, bases, backbone_hash, initial_hash, best_epoch):
    """Check common baseline inputs and predictions exactly before building a retrieval bank."""
    previous_member = parent["members"][seed, fold]
    previous = parent["discoveries"][seed, fold]
    for key, value in member.items():
        if previous_member.get(key) != value:
            raise ValueError("E13 parent membership/preparation mismatch: " + key)
    if (previous["backbone_sha256"] != backbone_hash or previous["initial_state_sha256"] != initial_hash
            or previous["base_best_epoch"] != best_epoch):
        raise ValueError("E13 parent backbone identity mismatch")
    path = Path(parent["run"]) / previous["artifact_path"]
    if sha256(path) != parent["input_sha256"][previous["artifact_path"]]:
        raise ValueError("E13 parent unit artifact changed")
    with np.load(path, allow_pickle=False) as arrays:
        for role, values, prediction in zip(("fit", "validation", "scoring"), inputs, bases):
            if (array_hash(values.astype(np.float64)) != previous["baseline_input_sha256"][role]
                    or array_hash(values.astype(np.float32)) != previous["baseline_input_float32_sha256"][role]):
                raise ValueError("E13 parent prepared S inputs differ: " + role)
            if not np.array_equal(prediction, arrays["base_transformed_" + role]):
                raise ValueError("E13 parent transformed baseline differs: " + role)
    return {"valid": True, "parent_audit_sha256": parent["audit_sha256"],
            "parent_unit_artifact_sha256": parent["input_sha256"][previous["artifact_path"]],
            "prepared_role_hashes_matched": 6, "transformed_prediction_arrays_matched": 3,
            "backbone_sha256": backbone_hash, "initial_state_sha256": initial_hash}


def save_backbone_arrays(model, arrays):
    """Save numeric selected-state tensors without pickle or changing model state."""
    state = model.state_dict()
    arrays["backbone__names"] = np.asarray(list(state), dtype=str)
    arrays["backbone__parameter_names"] = np.asarray([name for name, _ in model.named_parameters()], dtype=str)
    for index, value in enumerate(state.values()):
        arrays[f"backbone__tensor_{index:03d}"] = value.detach().cpu().numpy().copy()


def blend_years(base_transformed, retrieved_value, alpha, original_years):
    """Apply one positive transformed-age blend, or copy the exact original cache."""
    if float(alpha) == 0.0:
        return np.asarray(original_years, dtype=np.float64).copy()
    base, value = np.asarray(base_transformed, dtype=np.float64), np.asarray(retrieved_value, dtype=np.float64)
    if base.shape != value.shape or not np.isfinite(base).all() or not np.isfinite(value).all():
        raise ValueError("nonfinite or misaligned retrieval values")
    return horvath_inverse((1.0 - float(alpha)) * base + float(alpha) * value)


def select_alpha_path(prediction_path, validation_age):
    """Choose the first exact minimum of the fixed nine-candidate year-MAE path."""
    path, age = np.asarray(prediction_path, dtype=np.float64), np.asarray(validation_age, dtype=np.float64)
    if path.shape != (9, len(age)) or not np.isfinite(path).all() or not np.isfinite(age).all():
        raise ValueError("invalid validation prediction path")
    metrics = np.abs(path - age[None, :]).mean(axis=1)
    selected = int(np.argmin(metrics))
    return selected, int(np.count_nonzero(metrics == metrics[selected])), metrics


def merge_arrays(destination, values, prefix=""):
    """Merge finite auditable arrays without silently replacing inherited identities."""
    for key, value in values.items():
        name = prefix + key
        value = np.asarray(value)
        if value.dtype.kind == "b":
            value = value.astype(np.uint8)
        if name in destination and not np.array_equal(destination[name], value):
            raise ValueError("artifact name collision: " + name)
        destination[name] = value


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, parent):
    """Reproduce E8 and select seven fixed-bank retrieval variants on validation only."""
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
    support_designs = tuple(value.detach().cpu().numpy().copy() for value in designs)
    if any(value.dtype != np.float32 for value in support_designs):
        raise ValueError("inherited prepared S dtype is not float32")
    parent_check = check_parent_unit(parent, seed, fold, membership, support_designs, bases,
                                     backbone_hash, initial_hash, info_p["best_epoch"])
    bank, bank_arrays, bank_diagnostics = retrieval.fit_bank(
        support_designs[0], np.asarray(prep.y_tr, dtype=np.float64), base_fit,
        np.asarray(fit, dtype=np.int64), np.asarray(cohorts[fit], dtype=str), seed, fold)
    merge_arrays(arrays, bank_arrays)
    val_values, val_arrays, val_diagnostics = bank.query(
        support_designs[1], base_val, np.asarray(va, dtype=np.int64), np.asarray(cohorts[va], dtype=str))
    if set(val_values) != {kind for _, kind in HEADS}:
        raise ValueError("retrieval helper values differ from fixed seven outputs")
    merge_arrays(arrays, val_arrays, "validation__")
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
                   "base_transformed_scoring": base_score.copy(),
                   "prepared_S_fit": support_designs[0], "prepared_S_validation": support_designs[1],
                   "prepared_S_scoring": support_designs[2], "fit_age": age[fit].copy(),
                   "fit_transformed_target": np.asarray(prep.y_tr, dtype=np.float64),
                   "fit_sample_ids": np.asarray(samples.index[fit], dtype=str),
                   "validation_sample_ids": np.asarray(samples.index[va], dtype=str),
                   "scoring_sample_ids": np.asarray(samples.index[sc], dtype=str),
                   "retrieval_alpha_grid": np.asarray(retrieval.ALPHA_GRID, dtype=np.float64)})
    save_backbone_arrays(model_p, arrays)
    alpha_records, choices = [], {}
    # Only the fitting bank and validation features/ages enter these paths.
    # The scoring query graph is not built until all seven choices are fixed.
    for name, kind in HEADS:
        records, path = [], []
        values = np.asarray(val_values[kind], dtype=np.float64)
        for index, alpha in enumerate(retrieval.ALPHA_GRID):
            prediction = blend_years(base_val, values, float(alpha), base_val_years)
            path.append(prediction)
            records.append({"seed": int(seed), "fold": int(fold), "arm": name + "__sel_pooled",
                            "context_kind": kind, "alpha_index": index, "alpha": float(alpha),
                            "val_mae_pooled": float(np.mean(np.abs(prediction - prep.age_va))),
                            "val_mae_cohort": cohort_mean_mae(prediction - prep.age_va, cohorts[va]),
                            "val_prediction_sha256": array_hash(prediction),
                            "val_prediction_exact_baseline": bool(np.array_equal(prediction, base_val_years)),
                            "val_prediction_change_mae_years": float(np.mean(np.abs(prediction - base_val_years))),
                            "val_prediction_change_max_abs_years": float(np.max(np.abs(prediction - base_val_years))),
                            "retrieved_value_sha256": array_hash(values)})
        path = np.stack(path)
        selected, ties, metrics = select_alpha_path(path, prep.age_va)
        if not np.array_equal(metrics, np.asarray([row["val_mae_pooled"] for row in records])):
            raise ValueError("validation metric path disagrees with selector")
        for row in records:
            row.update({"selected": row["alpha_index"] == selected, "minimum_tie_count": ties})
        arrays[kind + "__validation_prediction_path"] = path
        arrays[kind + "__selected_alpha_index"] = np.asarray([selected], dtype=np.int64)
        choices[kind] = (selected, records[selected], path[selected].copy())
        alpha_records.extend(records)
    if len(choices) != 7 or len(alpha_records) != 63 or len(square_path) != 10:
        raise ValueError("expected63 alpha candidates plus10 separate legacy ridge candidates")

    # Every retrieval alpha and the historical square choice are now fixed.
    score_values, score_arrays, score_diagnostics = bank.query(
        support_designs[2], base_score, np.asarray(sc, dtype=np.int64), np.asarray(cohorts[sc], dtype=str))
    if set(score_values) != set(val_values):
        raise ValueError("selected-scoring retrieval values differ from validation variants")
    merge_arrays(arrays, score_arrays, "scoring__")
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
        selected, chosen, val_prediction = choices[kind]
        alpha = float(retrieval.ALPHA_GRID[selected])
        values = np.asarray(score_values[kind], dtype=np.float64)
        prediction = blend_years(base_score, values, alpha, pred_p)
        arm = name + "__sel_pooled"
        check_finite(arm, {"sc": prediction}, seed, fold)
        predictions[arm] = prediction
        arrays[kind + "__selected_scoring_predictions"] = prediction.copy()
        context = {"seed": int(seed), "fold": int(fold), "context_kind": kind,
                   "selected_alpha_index": selected, "selected_alpha": alpha,
                   "minimum_tie_count": chosen["minimum_tie_count"],
                   "validation_prediction_path_sha256": array_hash(arrays[kind + "__validation_prediction_path"]),
                   "selected_scoring_predictions_sha256": array_hash(prediction),
                   "val_prediction_exact_baseline": chosen["val_prediction_exact_baseline"],
                   "score_prediction_exact_baseline": bool(np.array_equal(prediction, pred_p)),
                   "nonzero_alpha_exact_scoring_baseline": bool(selected != 0 and np.array_equal(prediction, pred_p)),
                   "selected_alpha_zero": selected == 0, "retrieval_k": 32,
                   "validation_retrieved_value_sha256": array_hash(np.asarray(val_values[kind], dtype=np.float64)),
                   "scoring_retrieved_value_sha256": array_hash(values),
                   "val_retrieved_minus_base_mean_transformed": float(np.mean(val_values[kind] - base_val)),
                   "score_retrieved_minus_base_mean_transformed": float(np.mean(values - base_score)),
                   "val_retrieved_minus_base_rms_transformed": float(np.sqrt(np.mean((val_values[kind] - base_val) ** 2))),
                   "score_retrieved_minus_base_rms_transformed": float(np.sqrt(np.mean((values - base_score) ** 2))),
                   "bank_size": len(fit), "source_dim": len(support), "representation_dtype": "float64"}
        context_records.append(context)
        error = prediction - age[sc]
        infos.append({"seed": int(seed), "fold": int(fold), "arm": arm, "base_model": name,
                      "trajectory": "fixed_mlp_S_fitting_bank_retrieval", "numerical_repeat": 0, "selector": "sel_pooled",
                      "mseed": int(mseed), "backbone_arm": "mlp_S__sel_pooled", "backbone_sha256": backbone_hash,
                      "base_best_epoch": info_p["best_epoch"], "base_epochs_run": info_p["epochs_run"],
                      "n_inputs": len(support), "n_params": n_params, "backbone_n_params": n_params,
                      "trainable_backbone_params": 0, "n_age_residual_correction_parameters": 0,
                      "q": 0, "basis_sha256": "none", **context,
                      "val_mae": chosen["val_mae_pooled"], "val_mae_pooled": chosen["val_mae_pooled"],
                      "val_mae_cohort": chosen["val_mae_cohort"],
                      "val_prediction_change_mae_years": chosen["val_prediction_change_mae_years"],
                      "score_prediction_change_mae_years": float(np.mean(np.abs(prediction - pred_p))),
                      "score_prediction_change_max_abs_years": float(np.max(np.abs(prediction - pred_p))),
                      "score_mae": float(np.abs(error).mean()), "score_mae_cohort": cohort_mean_mae(error, cohorts[sc])})
    final_backbone_hash = parameter_hash(model_p)
    if final_backbone_hash != backbone_hash or tuple(array_hash(value) for value in panel_designs) != design_hashes:
        raise ValueError("retrieval mutated prepared inputs or MLP parameters")
    membership.update({"backbone_sha256": backbone_hash, "base_best_epoch": info_p["best_epoch"]})
    discovery_record = {"seed": int(seed), "fold": int(fold), "bank_diagnostics": bank_diagnostics,
                        "query_diagnostics": {"validation": val_diagnostics, "scoring": score_diagnostics},
                        "parent_e13_continuity": parent_check,
                        "prepared_fit_sha256": array_hash(prep.A_tr), "prepared_validation_sha256": array_hash(prep.A_va),
                        "prepared_scoring_sha256": array_hash(prep.A_t["sc"]), "target_fit_sha256": array_hash(prep.y_tr),
                        "target_validation_sha256": array_hash(prep.y_va), "normalized_fitting_residual_sha256": array_hash(residual),
                        "base_transformed_fit_sha256": array_hash(base_fit), "base_transformed_validation_sha256": array_hash(base_val),
                        "base_transformed_scoring_sha256": array_hash(base_score),
                        "baseline_input_sha256": {role: array_hash(values.astype(np.float64)) for role, values in
                                                   zip(("fit", "validation", "scoring"), support_designs)},
                        "baseline_input_float32_sha256": {role: array_hash(values) for role, values in
                                                           zip(("fit", "validation", "scoring"), support_designs)},
                        "backbone_before_inference_sha256": backbone_hash, "backbone_after_inference_sha256": final_backbone_hash,
                        "initial_state_sha256": initial_hash, "all_alpha_choices_before_selected_scoring": True,
                        "selected_state_saved_as_numeric_arrays": True, "prepared_S_saved_losslessly": True,
                        "new_alpha_path_rows": len(alpha_records), "legacy_ridge_path_rows": len(square_path),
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
    if len(infos) != 13 or tuple(info["arm"] for info in infos) != ARMS or len(context_records) != 8:
        raise ValueError("unit output coverage differs from fixed13 arms/eight contexts")
    return pd.concat(frames, ignore_index=True), infos, membership, context_records, arrays, square_path, discovery_record, alpha_records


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
    parser.add_argument("--e13-run", type=Path)
    parser.add_argument("--e13-audit", type=Path)
    parser.add_argument("--e13-audit-sha256")
    opts = parser.parse_args(argv)
    hashes = source_hashes()
    dependencies = {key: value for key, value in hashes.items() if key != Path(__file__).name}
    if opts.describe:
        print(json.dumps({"script_sha256": sha256(__file__), "source_sha256": hashes,
                          "plan_sha256": PLAN_SHA, "e8_runner_sha256": E8_SHA,
                          "dependencies_sha256": mapping_hash(dependencies), "arms": list(ARMS),
                          "alpha_path_rows_per_unit": 63, "legacy_ridge_path_rows_per_unit": 10}, indent=2))
        return
    if opts.self_check_only:
        print(json.dumps(self_check(opts.self_check_output), indent=2, allow_nan=False))
        return
    if opts.self_check_output:
        raise SystemExit("--self-check-output requires --self-check-only")
    if opts.expected_script_sha256 != sha256(__file__) or opts.expected_dependencies_sha256 != mapping_hash(dependencies):
        raise SystemExit("exact script and dependency pins are required before any data loading")
    if sha256(PLAN) != PLAN_SHA:
        raise SystemExit("E14 plan drift")
    if any(hashes.get(key) != value for key, value in PINNED_HELPERS.items()):
        raise SystemExit("frozen E8 or inherited helper drift")
    if not re.fullmatch(r"_ac_[A-Za-z0-9_-]+", opts.out_tag):
        raise SystemExit("a new --out-tag beginning _ac_ is required")
    if (not opts.seeds or not opts.folds or len(set(opts.seeds)) != len(opts.seeds)
            or len(set(opts.folds)) != len(opts.folds) or not set(opts.seeds) <= {0, 1, 2}
            or not set(opts.folds) <= set(range(5))):
        raise SystemExit("invalid or duplicated seed/fold axes")
    out = RESULTS_DIR / f"sample_retrieval_context{opts.out_tag}"
    if out.exists():
        raise SystemExit(f"refusing existing output folder {out}")
    parent = load_parent_e13(opts.e13_run, opts.e13_audit, opts.e13_audit_sha256)
    args = build_parser().parse_args(["--models", "enet", "mlp", "gcn", "--k", str(opts.k), "--device", str(opts.device)])
    out.mkdir(parents=True)
    start = time.monotonic()
    option_values = {key: str(value) if isinstance(value, Path) else value for key, value in vars(opts).items()}
    cfg = {**option_values, "status": "running", "created_at": utc_now(),
           "command": shlex.join([sys.executable, *sys.argv]), "commit": git_commit(),
           "script_sha256": sha256(__file__), "source_sha256": hashes, "plan_sha256": PLAN_SHA,
           "e8_runner_sha256": E8_SHA, "e8_completed_audit_sha256": E8_AUDIT_SHA,
           "dependencies_sha256": mapping_hash(dependencies), "environment": environment(), "training_args": vars(args),
           "blas_threads": BLAS_THREADS, "column_scale_floor": SCALE_FLOOR, "ridge_grid": list(RIDGE_GRID),
           "helper_sha256": hashes["sample_retrieval_ac.py"], "alpha_grid": list(map(float, retrieval.ALPHA_GRID)),
           "retrieval_k": 32, "permutation_seed_bases": [91000, 92000], "parent_e13": parent_provenance(parent),
           "base_prediction_convention": "float64 offset + inherited float32 MLP output times y_sd; unchanged inverse transform",
           "value_scale": "Horvath-transformed age", "blend_arithmetic": "float64 (1-alpha)*B + alpha*V; alpha0 exact original age cache",
           "neighbor_metric": "direct float64 squared differences summed in support-column order; sort distance then global fitting-row index",
           "neighbor_weight": 1.0 / 32, "bank_roles": "fitting only; no query-to-query edges or query-batch statistics",
           "representation_dtype": "float64", "prepared_S_saved_dtype": "float32", "inference_input_dtype": "float32",
           "new_age_residual_fits": 0, "input_selection": "first minimum pooled validation year MAE; increasing alpha grid",
           "alpha_path_rows_per_unit": 63, "ridge_path_rows_per_unit": 10, "context_records_per_unit": 8,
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
        all_predictions, all_infos, memberships = [], [], []
        context_records, ridge_records, discovery_records, alpha_records = [], [], [], []
        for seed in opts.seeds:
            for fold in opts.folds:
                pred, infos, member, contexts, arrays, path, discovery_record, alpha_path = run_unit(
                    X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, parent)
                binding = save_unit_artifacts(out, seed, fold, member, [], contexts, arrays)
                discovery_record.update(binding)
                discovery_records.append(discovery_record)
                for info in infos:
                    info.update(binding)
                all_predictions.append(pred)
                all_infos.extend(infos)
                memberships.append(member)
                context_records.extend(contexts)
                ridge_records.extend(path)
                alpha_records.extend(alpha_path)
                pd.DataFrame(all_infos).to_csv(out / "units.csv", index=False)
                print(f"completed seed={seed} fold={fold}; {len(all_infos)}/{cfg['expected_arm_units']} outputs", flush=True)
        predictions = pd.concat(all_predictions, ignore_index=True)
        units = pd.DataFrame(all_infos)
        if (len(units) != cfg["expected_arm_units"] or len(ridge_records) != len(memberships) * 10
                or len(alpha_records) != len(memberships) * 63 or len(context_records) != len(memberships) * 8
                or not np.isfinite(predictions[["age", "pred"]].to_numpy()).all()):
            raise ValueError("incomplete or non-finite run")
        predictions.to_csv(out / "predictions.csv.gz", index=False)
        summary, paired = summarize(units)
        summary.to_csv(out / "summary.csv", index=False)
        paired.to_csv(out / "paired.csv", index=False)
        pd.DataFrame(ridge_records).to_csv(out / "ridge_path.csv", index=False)
        pd.DataFrame(alpha_records).to_csv(out / "alpha_path.csv", index=False)
        write_jsonl(out / "memberships.jsonl", memberships)
        write_jsonl(out / "contexts.jsonl", context_records)
        write_jsonl(out / "discovery.jsonl", discovery_records)
        verify_parent_e13(parent)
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
    """Exercise generated complete units, completed-parent gates and query isolation."""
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
        checks = retrieval.self_check()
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
        original_fit_bank, original_select = retrieval.fit_bank, select_alpha_path
        state = {"selected": 0, "query_roles": []}
        captured = {}

        def capture_parent(parent, seed, fold, member, inputs, bases, backbone, initial, epoch):
            """Capture generated common baselines to construct a synthetic E13 parent."""
            captured.update({"member": copy.deepcopy(member), "inputs": [value.copy() for value in inputs],
                             "bases": [value.copy() for value in bases], "backbone": backbone,
                             "initial": initial, "epoch": epoch})
            return {"valid": True, "generated_parent_capture": True}

        def tracked_select(*positional):
            """Count completed selectors before the generated scoring query."""
            answer = original_select(*positional)
            state["selected"] += 1
            return answer

        class TrackedBank:
            """Check that a scoring query follows all seven validation choices."""
            def __init__(self, bank):
                """Wrap the real generated helper bank without altering it."""
                self.bank = bank

            def query(self, values, base, rows, groups):
                """Permit exactly one validation and one selected-scoring query."""
                role = "validation" if state["selected"] == 0 else "scoring"
                if role == "scoring":
                    assert state["selected"] == 7 and state["query_roles"] == ["validation"]
                else:
                    assert state["query_roles"] == []
                state["query_roles"].append(role)
                return self.bank.query(values, base, rows, groups)

        def tracked_fit_bank(*positional, **named):
            """Wrap the generated bank to monitor query timing."""
            bank, arrays, diagnostics = original_fit_bank(*positional, **named)
            return TrackedBank(bank), arrays, diagnostics

        with patch.object(module, "prepare_fold_with_enet_capture", synthetic_prepare), patch.object(module, "fit_one", synthetic_native), \
                patch.object(module, "check_parent_unit", capture_parent), patch.object(module, "select_alpha_path", tracked_select), \
                patch.object(retrieval, "fit_bank", tracked_fit_bank):
            captured_output = run_unit(X, cpgs, samples, cohorts, donors, folds, 0, 0, args, {})
        captured["target_fit_sha256"] = array_hash(captured_output[4]["fit_transformed_target"])
        assert state["selected"] == 7 and state["query_roles"] == ["validation", "scoring"]
        with tempfile.TemporaryDirectory(prefix="retrieval_parent_generated_") as parent_temporary:
            parent_home = Path(str(fixture_directory) + "_parent") if fixture_directory is not None else Path(parent_temporary) / "parent"
            if parent_home.exists():
                raise ValueError("generated parent fixture directory already exists")
            parent_run = parent_home / "input_denoise_context_ac_generated_parent"
            (parent_run / "artifacts").mkdir(parents=True)
            source_map = {"input_denoise_context_ac.py": E13_RUNNER_SHA}
            parent_config = {"status": "complete", "seeds": [0, 1, 2], "folds": list(range(5)),
                             "script_sha256": E13_RUNNER_SHA, "plan_sha256": E13_PLAN_SHA,
                             "source_sha256": source_map, "completed_arm_units": 165,
                             "prediction_rows": 162789, "alpha_path_rows": 600, "ridge_path_rows": 150,
                             "generated_only": True}
            write_json(parent_run / "config.json", parent_config)
            parent_members, parent_discoveries = [], []
            for generated_seed in range(3):
                for generated_fold in range(5):
                    relative = f"artifacts/unit_s{generated_seed}_f{generated_fold}.npz"
                    np.savez_compressed(parent_run / relative, **{
                        "base_transformed_" + role: values for role, values in
                        zip(("fit", "validation", "scoring"), captured["bases"])})
                    identity = {"seed": generated_seed, "fold": generated_fold, "artifact_path": relative,
                                "artifact_sha256": sha256(parent_run / relative),
                                "artifact_bytes": (parent_run / relative).stat().st_size}
                    parent_members.append({**captured["member"], **identity,
                                           "backbone_sha256": captured["backbone"], "base_best_epoch": captured["epoch"]})
                    parent_discoveries.append({**identity, "backbone_sha256": captured["backbone"],
                                               "initial_state_sha256": captured["initial"], "base_best_epoch": captured["epoch"],
                                               "target_fit_sha256": captured["target_fit_sha256"],
                                               "baseline_input_sha256": {role: array_hash(values.astype(np.float64)) for role, values in
                                                                          zip(("fit", "validation", "scoring"), captured["inputs"])},
                                               "baseline_input_float32_sha256": {role: array_hash(values.astype(np.float32)) for role, values in
                                                                                  zip(("fit", "validation", "scoring"), captured["inputs"])}})
            write_jsonl(parent_run / "memberships.jsonl", parent_members)
            write_jsonl(parent_run / "discovery.jsonl", parent_discoveries)
            for filename in ("units.csv", "predictions.csv.gz", "summary.csv", "paired.csv", "graphs.jsonl",
                             "contexts.jsonl", "ridge_path.csv", "alpha_path.csv"):
                (parent_run / filename).write_bytes(b"generated-only opaque parent binding\n")
            paths = [path for path in parent_run.iterdir() if path.is_file()]
            paths.extend((parent_run / "artifacts").iterdir())
            parent_hashes = {str(path.relative_to(parent_run)): sha256(path) for path in paths}
            parent_audit = {"valid": True, "scope": "full", "fixed_screen_evaluated": True,
                            "arm_units": 165, "prediction_rows": 162789, "alpha_path_rows": 600, "ridge_path_rows": 150,
                            "run": "/generated_original_mount/input_denoise_context_ac_generated_parent",
                            "provenance": {"completed_before_prediction_read": True, "plan_sha256": E13_PLAN_SHA,
                                           "source_sha256": source_map}, "input_sha256": parent_hashes,
                            "generated_only": True}
            parent_audit_path = parent_home / "audit.json"
            write_json(parent_audit_path, parent_audit)
            parent_sha = sha256(parent_audit_path)
            parent = load_parent_e13(parent_run, parent_audit_path, parent_sha)
            assert parent["runtime_root_relocation_explicit"] is True
            for which in ("input", "prediction"):
                altered_inputs = [value.copy() for value in captured["inputs"]]
                altered_bases = [value.copy() for value in captured["bases"]]
                if which == "input":
                    altered_inputs[1][0, 0] += 1
                else:
                    altered_bases[1][0] += 1
                try:
                    check_parent_unit(parent, 0, 0, captured["member"], altered_inputs, altered_bases,
                                      captured["backbone"], captured["initial"], captured["epoch"])
                except ValueError:
                    pass
                else:
                    raise AssertionError("changed parent baseline continuity accepted: " + which)
            for invalid in ("/tmp/runs_with_test_metrics/closed", "/tmp/Agent/closed"):
                try:
                    safe_parent_path(invalid)
                except ValueError:
                    pass
                else:
                    raise AssertionError("closed parent path accepted")
            link = parent_home / "alias"
            link.symlink_to(parent_run, target_is_directory=True)
            try:
                safe_parent_path(link / "config.json")
            except ValueError:
                pass
            else:
                raise AssertionError("symlinked parent component accepted")
            link.unlink()
            for bad_audit in ({**parent_audit, "valid": False}, {**parent_audit, "scope": "smoke"},
                              {**parent_audit, "arm_units": 11}):
                rejected = parent_home / "rejected.json"
                write_json(rejected, bad_audit)
                try:
                    load_parent_e13(parent_run, rejected, sha256(rejected))
                except ValueError:
                    pass
                else:
                    raise AssertionError("incomplete parent accepted")
            with patch.object(module, "prepare_fold_with_enet_capture", synthetic_prepare), patch.object(module, "fit_one", synthetic_native), \
                    patch.object(e8, "prepare_fold_with_enet_capture", synthetic_prepare), patch.object(e8, "fit_one", synthetic_native), \
                    patch.object(module, "select_alpha_path", tracked_select), patch.object(retrieval, "fit_bank", tracked_fit_bank):
                state.update({"selected": 0, "query_roles": []})
                output = run_unit(X, cpgs, samples, cohorts, donors, folds, 0, 0, args, parent)
                pred, infos, member, contexts, arrays, ridge_records, discovery, alpha_records = output
                reference_output = e8.run_unit(X, cpgs, samples, cohorts, donors, folds, 0, 0, args)
                reference, reference_infos = reference_output[:2]
                changed = samples.copy()
                changed.iloc[member["scoring_rows"], changed.columns.get_loc("Age")] += 100
                state.update({"selected": 0, "query_roles": []})
                changed_output = run_unit(X, cpgs, changed, cohorts, donors, folds, 0, 0, args, parent)
            assert len(infos) == 13 and set(pred.arm) == set(ARMS) and len(contexts) == 8
            assert len(ridge_records) == 10 and len(alpha_records) == 63
            assert len(pred) == 13 * len(member["scoring_rows"])
            assert np.array_equal(pred.pred.to_numpy(), changed_output[0].pred.to_numpy())
            assert all(np.array_equal(value, changed_output[4][key]) for key, value in arrays.items())
            assert ridge_records == changed_output[5] and alpha_records == changed_output[7]
            assert discovery == changed_output[6] and member == reference_output[2]
            for key in (key for key in reference_output[5] if key.startswith("square__")):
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
            for selected in range(9):
                path = np.full((9, 5), 10.0)
                path[selected] = 1.0
                chosen, ties, _ = select_alpha_path(path, np.ones(5))
                assert chosen == selected and ties == 1
            assert select_alpha_path(np.zeros((9, 5)), np.ones(5))[:2] == (0, 9)
            path = np.full((9, 5), 10.0)
            path[2] = path[8] = 1.0
            assert select_alpha_path(path, np.ones(5))[:2] == (2, 2)
            transformed = np.asarray([-1.0, 0.0, 1.0, 4.0])
            targets = np.asarray([0.1, 0.2, 1.2, 2.0])
            original = horvath_inverse(transformed)
            assert np.array_equal(blend_years(transformed, targets, 0.0, original), original)
            assert np.array_equal(blend_years(transformed, targets, 1.0, original), horvath_inverse(targets))
            np.testing.assert_array_equal(blend_years(transformed, targets, .2, original),
                                          horvath_inverse(.8 * transformed + .2 * targets))
            saved_names = arrays["backbone__names"].tolist()
            saved_parameters = set(arrays["backbone__parameter_names"].tolist())
            saved_hash = mapping_hash({name: array_hash(arrays[f"backbone__tensor_{i:03d}"])
                                       for i, name in enumerate(saved_names) if name in saved_parameters})
            assert saved_hash == discovery["backbone_before_inference_sha256"] == discovery["backbone_after_inference_sha256"]
            for role in ("fit", "validation", "scoring"):
                assert arrays["prepared_S_" + role].dtype == np.float32
                assert array_hash(arrays["prepared_S_" + role]) == discovery["baseline_input_float32_sha256"][role]
            with tempfile.TemporaryDirectory(prefix="retrieval_arrays_generated_") as temporary:
                bound = copy.deepcopy(output)
                binding = save_unit_artifacts(temporary, 0, 0, bound[2], [], bound[3], bound[4])
                with np.load(Path(temporary) / binding["artifact_path"], allow_pickle=False) as saved:
                    assert set(saved.files) == set(arrays)
                    for key, value in arrays.items():
                        assert np.array_equal(saved[key], value)
            original_marker = (parent_run / "units.csv").read_bytes()
            (parent_run / "units.csv").write_bytes(original_marker + b"generated change")
            try:
                verify_parent_e13(parent)
            except ValueError:
                pass
            else:
                raise AssertionError("changed bound parent accepted")
            (parent_run / "units.csv").write_bytes(original_marker)
            verify_parent_e13(parent)
            import build_common_cpgs
            current_hashes = source_hashes()
            dependencies = {key: value for key, value in current_hashes.items() if key != Path(__file__).name}
            launch = ["--seeds", "0", "--folds", "0", "--device", "cpu", "--out-tag", "_ac_generated",
                      "--expected-script-sha256", sha256(__file__), "--expected-dependencies-sha256", mapping_hash(dependencies),
                      "--e13-run", str(parent_run), "--e13-audit", str(parent_audit_path), "--e13-audit-sha256", parent_sha]
            with tempfile.TemporaryDirectory(prefix="retrieval_main_generated_") as temporary:
                with patch.object(module, "RESULTS_DIR", Path(temporary)), patch.object(module, "PLAN_SHA", sha256(PLAN)), \
                        patch.object(build_common_cpgs, "load_common_matrix", return_value=(X, cpgs, samples)), \
                        patch.object(pd, "read_csv", return_value=folds), patch.object(module, "run_unit", return_value=copy.deepcopy(output)), \
                        patch.object(module, "study_groups", return_value=cohorts), patch.object(module, "donor_ids", return_value=donors), \
                        redirect_stdout(StringIO()):
                    main(launch)
                generated_run = Path(temporary) / "sample_retrieval_context_ac_generated"
                config = json.loads((generated_run / "config.json").read_text())
                assert config["status"] == "complete" and config["completed_arm_units"] == 13
                assert config["alpha_path_rows"] == 63 and config["ridge_path_rows"] == 10
                assert len(pd.read_csv(generated_run / "alpha_path.csv")) == 63
                assert len(pd.read_csv(generated_run / "ridge_path.csv")) == 10
                assert len(pd.read_csv(generated_run / "predictions.csv.gz")) == len(pred)
                if fixture_directory is not None:
                    shutil.copytree(generated_run, Path(fixture_directory))
                with patch.object(module, "RESULTS_DIR", Path(temporary)), patch.object(module, "PLAN_SHA", sha256(PLAN)), \
                        patch.object(build_common_cpgs, "load_common_matrix", side_effect=AssertionError("overwrite attempted")):
                    try:
                        main(launch)
                    except SystemExit as error:
                        assert "refusing existing output" in str(error)
                    else:
                        raise AssertionError("existing run accepted")
            with tempfile.TemporaryDirectory(prefix="retrieval_parent_gate_generated_") as temporary:
                with patch.object(module, "RESULTS_DIR", Path(temporary)), patch.object(module, "PLAN_SHA", sha256(PLAN)), \
                        patch.object(module, "load_parent_e13", side_effect=ValueError("generated parent rejection")), \
                        patch.object(build_common_cpgs, "load_common_matrix", side_effect=AssertionError("data loaded before parent gate")):
                    try:
                        main(launch)
                    except ValueError as error:
                        assert str(error) == "generated parent rejection"
                    else:
                        raise AssertionError("parent gate bypassed")
                assert not list(Path(temporary).iterdir())
            with tempfile.TemporaryDirectory(prefix="retrieval_parent_completion_generated_") as temporary:
                with patch.object(module, "RESULTS_DIR", Path(temporary)), patch.object(module, "PLAN_SHA", sha256(PLAN)), \
                        patch.object(module, "load_parent_e13", return_value=parent), \
                        patch.object(module, "verify_parent_e13", side_effect=ValueError("generated parent completion drift")), \
                        patch.object(build_common_cpgs, "load_common_matrix", return_value=(X, cpgs, samples)), \
                        patch.object(pd, "read_csv", return_value=folds), patch.object(module, "run_unit", return_value=copy.deepcopy(output)), \
                        patch.object(module, "study_groups", return_value=cohorts), patch.object(module, "donor_ids", return_value=donors), \
                        redirect_stdout(StringIO()):
                    try:
                        main(launch)
                    except ValueError as error:
                        assert str(error) == "generated parent completion drift"
                    else:
                        raise AssertionError("completion parent drift accepted")
                failed = json.loads((Path(temporary) / "sample_retrieval_context_ac_generated/config.json").read_text())
                assert failed["status"] == "failed" and "completed_at" not in failed
            summary, paired = summarize(pd.DataFrame(infos))
            assert len(summary) == 13 and len(paired) == 24
        return {"status": "passed", "generated_data_only": True, "device": "cpu", "output_arms": 13,
                "synthetic_prediction_rows": len(pred), "exact_e8_continuity_arms": 6,
                "legacy_ridge_path_rows": 10, "alpha_path_rows": 63,
                "all_selections_before_scoring_query": True, "one_validation_and_one_scoring_query": True,
                "scoring_label_independence": True, "all_alpha_selection_modes_and_ties": True,
                "transformed_scale_blends_and_exact_off": True, "npz_allow_pickle_false_roundtrip": True,
                "saved_numeric_state_hash_matches": True, "lossless_original_dtype_prepared_S": True,
                "mocked_main_artifact_schema": True, "immutable_output_gate": True,
                "parent_gate_precedes_data": True, "parent_root_relocation_by_bound_hash": True,
                "changed_parent_rejected": True, "closed_and_symlinked_parent_paths_rejected": True,
                "changed_parent_S_and_baseline_predictions_rejected": True,
                "completion_parent_failure_prevents_complete_status": True,
                "square_transform_and_path_exact": True, "all_memberships_targets_backbone_exact": True,
                "helper_checks": checks}
    finally:
        torch.set_num_threads(old_threads)


if __name__ == "__main__":
    main()
