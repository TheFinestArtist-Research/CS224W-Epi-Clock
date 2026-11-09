"""Analyze only a completed, audited 15-unit E5 run; never fit a model.

No run path is opened by --self-check-only. The audit and complete config are
checked before units.csv is read. Objective comparisons retain the panel's
reference alpha; only penalized full-panel Adam and native MSE-selected full EN
were fitted to the same explicit objective.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
E5_SHA = "9544bbc7c94993ca3cbb8e2d2d189b454a86055dfe792888bb942afc550a8857"
E2_SHA = "acb5263090eb0cac9fddf38533075c5c8542fe8e67a50f58de0235a5aaf4c8cd"
UNIT = ["seed", "fold"]
SELECTORS = ("sel_cohort", "sel_pooled")
TRAJECTORIES = ("lin_adam_2000", "lin_adam_pen_2000", "lin_adam_S", "mlp_S")
NATIVE = tuple(f"{prefix}__{selector}" for prefix in ("enet", "enet_S")
               for selector in ("sel_pooled_mse", "sel_pooled_mae", "sel_cohort_mae"))
ARMS = NATIVE + tuple(f"{trajectory}__{selector}" for trajectory in TRAJECTORIES for selector in SELECTORS)
OBJECTIVE_FIELDS = ("fit_data_loss", "fit_l1_pen", "fit_l2_pen", "fit_total_enet_obj")
SCALE = "native Horvath-transformed-age ElasticNet objective / y_sd**2"
EXPECTED_UNITS = {(s, f) for s in range(3) for f in range(5)}


def sha256(path):
    """Hash one explicitly selected completed input or analysis source."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    """Fail before producing analysis outputs when a completion or consistency check fails."""
    if not condition:
        raise ValueError(message)


def bool_column(values):
    """Read CSV booleans strictly without treating the string 'False' as true."""
    result = values.astype(str).str.lower().map({"true": True, "false": False})
    require(result.notna().all(), f"invalid boolean values in {values.name}")
    return result.astype(bool)


def load_completed(run, audit_dir):
    """Require a complete full run and its passing audit before reading any performance row."""
    run, audit_dir = run.resolve(), audit_dir.resolve()
    require(run.is_relative_to(ROOT / "results") and run.name.startswith("linear_opt_check_codex_ac"),
            "expected an explicitly named Codex E5 AC run under results/")
    require(audit_dir.is_relative_to(ROOT / "reports") and "e5" in audit_dir.name,
            "expected the explicitly supplied E5 audit directory under reports/")
    paths = {"audit": audit_dir / "audit.json", "config": run / "config.json"}
    for path in paths.values():
        require(path.resolve().parent == path.parent, "input symlink outside its directory refused")
    audit = json.loads(paths["audit"].read_text())
    config = json.loads(paths["config"].read_text())
    require(config.get("status") == "complete", "E5 config must be complete before score tables are read")
    require(audit.get("valid") is True and Path(audit["run"]).resolve() == run,
            "audit_e5 must pass for this exact run")
    for section in ("source_hash_checks", "configuration_checks", "structure_checks",
                    "e2_reference_checks", "e2_reference_validation"):
        require(audit.get(section, {}).get("valid") is True, f"missing passing audit section: {section}")
    require(config.get("script_sha256") == E5_SHA and
            audit["source_hash_checks"].get("e5_script_sha256") == E5_SHA, "unexpected frozen E5 source")
    require(config.get("source_sha256", {}).get("selection_metric_ac.py") == E2_SHA and
            audit["source_hash_checks"].get("selection_metric_ac_sha256") == E2_SHA,
            "unexpected frozen E2 trainer")
    require(set(config.get("seeds", [])) == {0, 1, 2} and len(config["seeds"]) == 3
            and set(config.get("folds", [])) == set(range(5)) and len(config["folds"]) == 5,
            "analysis requires the full three-seed/five-fold run")
    require(audit.get("expected_units") == 15 and audit.get("validated_arm_units") == 210
            and audit["structure_checks"].get("units_checked") == 15, "audit is not for all 210 outputs")
    require(set(config.get("output_arms", [])) == set(ARMS), "unexpected E5 arms")
    paths.update(units=run / "units.csv", predictions=run / "predictions.csv.gz",
                 summary=run / "summary.csv", recomputed=audit_dir / "recomputed_units.csv",
                 audited_objectives=audit_dir / "objective_checks.csv",
                 audited_panels=audit_dir / "panel_checks.csv")
    for path in paths.values():
        require(path.resolve().parent == path.parent, "input symlink outside its directory refused")
    hashes = {name: sha256(path) for name, path in paths.items()}
    units = pd.read_csv(paths["units"])
    validate_units(units)
    # Bind the consumed tables to the passed auditor's recomputed metrics and
    # objective rows. Unsaved fitting weights/data cannot be independently recomputed.
    current = units.set_index(UNIT + ["arm"]).sort_index()
    recomputed = pd.read_csv(paths["recomputed"]).set_index(UNIT + ["arm"]).sort_index()
    require(current.index.equals(recomputed.index), "audited metric rows differ from consumed units")
    np.testing.assert_allclose(current[["score_mae", "score_mae_cohort"]],
                               recomputed[["score_mae", "score_mae_cohort"]], rtol=0, atol=1e-7)
    checked = pd.read_csv(paths["audited_objectives"]).set_index(UNIT + ["arm"]).sort_index()
    neural = current[current.base_model.isin(TRAJECTORIES)]
    require(neural.index.equals(checked.index), "audited neural objective rows differ")
    fields = list(OBJECTIVE_FIELDS) + ["last_" + f for f in OBJECTIVE_FIELDS]
    np.testing.assert_allclose(neural[fields], checked[fields], rtol=1e-12, atol=1e-12, equal_nan=True)
    panels = pd.read_csv(paths["audited_panels"])
    for row in panels.itertuples():
        prefix = "enet" if str(row.panel) == "2000" else "enet_S"
        native = current.loc[(row.seed, row.fold, f"{prefix}__sel_pooled_mse")]
        np.testing.assert_allclose(
            [native.objective_alpha_ref, native.fit_total_enet_obj, native.objective_ref_rel_gap],
            [row.objective_alpha_ref, row.native_reference_fit_total_enet_obj, row.objective_ref_rel_gap],
            rtol=1e-12, atol=1e-12,
        )
    return units, config, audit, paths, hashes


def validate_units(units):
    """Check full paired coverage and the fields used by analysis, without favorable-order rules."""
    require(len(units) == 210 and not units.duplicated(UNIT + ["arm"]).any(), "expected 210 unique outputs")
    require(set(units.arm) == set(ARMS), "incorrect arm coverage")
    for arm, group in units.groupby("arm"):
        require(set(map(tuple, group[UNIT].to_numpy())) == EXPECTED_UNITS, f"incomplete units: {arm}")
    require(np.isfinite(units[["score_mae", "score_mae_cohort"]].to_numpy()).all(), "non-finite scoring metrics")
    require(set(units.objective_scale) == {SCALE}, "mixed objective scales")
    is_mlp = units.base_model == "mlp_S"
    is_neural = units.base_model.isin(TRAJECTORIES)
    require(units.loc[is_mlp, list(OBJECTIVE_FIELDS[1:])].isna().all().all(), "MLP penalties must remain N/A")
    require(units.loc[is_mlp, ["last_" + f for f in OBJECTIVE_FIELDS[1:]]].isna().all().all(),
            "MLP final penalties must remain N/A")
    for prefix, rows in (("", units[~is_mlp]), ("last_", units[is_neural & ~is_mlp])):
        fields = [prefix + f for f in OBJECTIVE_FIELDS]
        require(np.isfinite(rows[fields].to_numpy()).all(), "non-finite linear objective")
        np.testing.assert_allclose(rows[fields[-1]], rows[fields[:-1]].sum(axis=1), rtol=1e-12, atol=1e-12)
    require((units.loc[is_neural, "last_epoch"] == units.loc[is_neural, "epochs_run"] - 1).all(),
            "final-iterate epoch mismatch")
    for _, group in units[is_neural].groupby(UNIT + ["base_model"]):
        for field in ["last_epoch", *["last_" + f for f in OBJECTIVE_FIELDS]]:
            require(group[field].nunique(dropna=False) == 1, "final iterate differs between selectors")


def grouped_summary(frame, group_columns, metrics):
    """Mean-of-unit and three fold-seed summaries; never independent-unit intervals."""
    output = []
    for keys, group in frame.groupby(group_columns, sort=False, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_columns, keys))
        row["n_units"] = len(group)
        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            by_seed = group.groupby("seed")[metric].mean()
            for seed in (0, 1, 2):
                row[f"{metric}_seed{seed}"] = float(by_seed.loc[seed])
            row[f"{metric}_fold_seed_mean_sd"] = float(by_seed.std())
        output.append(row)
    return pd.DataFrame(output)


def performance_tables(units):
    """Build matched-panel selector contrasts plus the two fixed historical anchors."""
    summary = grouped_summary(units, ["arm", "base_model", "panel", "selector"],
                              ["score_mae_cohort", "score_mae"])
    indexed = units.set_index(UNIT + ["arm"])
    comparisons = []
    for trajectory in TRAJECTORIES:
        panel = "enet" if trajectory.endswith("2000") else "enet_S"
        for selector in SELECTORS:
            arm = f"{trajectory}__{selector}"
            native_selector = "sel_cohort_mae" if selector == "sel_cohort" else "sel_pooled_mae"
            comparisons.extend([
                (arm, f"{panel}__{native_selector}", "same_panel_native_matched_selector"),
                (arm, "enet__sel_pooled_mse", "original_full_EN_MSE_reference"),
            ])
            if arm != "mlp_S__sel_pooled":
                comparisons.append((arm, "mlp_S__sel_pooled", "fixed_existing_pooled_MLP_reference"))
    for selector in ("sel_pooled_mse", "sel_pooled_mae", "sel_cohort_mae"):
        comparisons.append((f"enet_S__{selector}", f"enet__{selector}", "native_S_refit_vs_full_panel"))
    rows = []
    for arm, reference, contrast in comparisons:
        for seed, fold in sorted(EXPECTED_UNITS):
            a, b = indexed.loc[(seed, fold, arm)], indexed.loc[(seed, fold, reference)]
            rows.append({
                "seed": seed, "fold": fold, "arm": arm, "reference": reference, "contrast": contrast,
                "selector": a.selector, "panel": a.panel,
                "arm_cohort_mae": a.score_mae_cohort, "reference_cohort_mae": b.score_mae_cohort,
                "delta_cohort_mae": a.score_mae_cohort - b.score_mae_cohort,
                "delta_pooled_mae": a.score_mae - b.score_mae,
            })
    paired_units = pd.DataFrame(rows)
    paired_summary = grouped_summary(paired_units, ["arm", "reference", "contrast", "selector", "panel"],
                                     ["delta_cohort_mae", "delta_pooled_mae"])
    return summary, paired_units, paired_summary


def objective_tables(units):
    """Compare selected and final linear iterates with same-panel MSE-selected native EN."""
    indexed = units.set_index(UNIT + ["arm"])
    rows, checkpoints = [], []
    for trajectory in TRAJECTORIES:
        panel = "2000" if trajectory.endswith("2000") else "S"
        prefix = "enet" if panel == "2000" else "enet_S"
        for seed, fold in sorted(EXPECTED_UNITS):
            native = indexed.loc[(seed, fold, f"{prefix}__sel_pooled_mse")]
            for selector in SELECTORS:
                r = indexed.loc[(seed, fold, f"{trajectory}__{selector}")]
                require(r.objective_alpha_ref == native.alpha == native.objective_alpha_ref,
                        "objective comparison uses different reference alphas")
                if trajectory == "lin_adam_pen_2000":
                    require(r.training_penalty_alpha == native.alpha, "penalized Adam alpha differs from native")
                checkpoints.append({
                    "seed": seed, "fold": fold, "trajectory": trajectory, "selector": selector, "panel": panel,
                    "best_epoch": int(r.best_epoch), "last_epoch": int(r.last_epoch), "epochs_run": int(r.epochs_run),
                    "selected_initial": r.best_epoch == -1, "selected_final": r.best_epoch == r.last_epoch,
                    "selected_before_final_epochs": r.last_epoch - r.best_epoch,
                    "selector_epoch_changed": r.best_epoch_pooled != r.best_epoch_cohort,
                    "selected_fit_data_loss": r.fit_data_loss, "final_fit_data_loss": r.last_fit_data_loss,
                    "selected_fit_total_enet_obj": r.fit_total_enet_obj,
                    "final_fit_total_enet_obj": r.last_fit_total_enet_obj,
                    "selected_minus_final_data_loss": r.fit_data_loss - r.last_fit_data_loss,
                    "selected_minus_final_enet_objective": r.fit_total_enet_obj - r.last_fit_total_enet_obj,
                    "objective_applicable": trajectory != "mlp_S",
                })
            if trajectory == "mlp_S":
                continue
            # The final iterate is shared by selectors: report it once per unit.
            for label, selector, field_prefix in (
                ("selected_cohort", "sel_cohort", ""), ("selected_pooled", "sel_pooled", ""),
                ("final_shared", "sel_pooled", "last_"),
            ):
                r = indexed.loc[(seed, fold, f"{trajectory}__{selector}")]
                values = {field: float(r[field_prefix + field]) for field in OBJECTIVE_FIELDS}
                rows.append({
                    "seed": seed, "fold": fold, "trajectory": trajectory, "iterate": label, "panel": panel,
                    "epoch": int(r.last_epoch if field_prefix else r.best_epoch),
                    "objective_alpha_ref": native.alpha, "native_reference": f"{prefix}__sel_pooled_mse",
                    "same_explicit_training_objective": trajectory == "lin_adam_pen_2000",
                    "native_converged": str(native.chosen_converged).lower() == "true",
                    "native_rel_gap": native.chosen_rel_gap, "native_iters": native.chosen_iters,
                    "native_fit_total_enet_obj": native.fit_total_enet_obj, **values,
                    "objective_minus_native": values["fit_total_enet_obj"] - native.fit_total_enet_obj,
                    "data_loss_minus_native": values["fit_data_loss"] - native.fit_data_loss,
                    "l1_minus_native": values["fit_l1_pen"] - native.fit_l1_pen,
                    "l2_minus_native": values["fit_l2_pen"] - native.fit_l2_pen,
                })
    iterations, checkpoints = pd.DataFrame(rows), pd.DataFrame(checkpoints)
    summary = grouped_summary(iterations, ["trajectory", "iterate", "panel", "same_explicit_training_objective"],
                              ["objective_minus_native", "data_loss_minus_native", "l1_minus_native", "l2_minus_native"])
    checkpoint_summary = grouped_summary(
        checkpoints, ["trajectory", "selector", "panel"],
        ["selected_before_final_epochs", "selected_fit_data_loss", "final_fit_data_loss",
         "selected_minus_final_data_loss", "selected_minus_final_enet_objective"],
    )
    native_fields = UNIT + ["arm", "panel", "selector", "alpha", "best_alpha_index", "objective_alpha_ref",
                            "objective_alpha_ref_index", "chosen_converged", "chosen_rel_gap", "chosen_iters",
                            "path_not_converged", "path_max_rel_gap", "objective_ref_converged",
                            "objective_ref_rel_gap", "objective_ref_iters", *OBJECTIVE_FIELDS]
    native = units[units.arm.isin(NATIVE)][native_fields].copy()
    return iterations, summary, checkpoints, checkpoint_summary, native


def make_figure(paired_summary, iterations):
    """Plot descriptive paired means and fold-seed means, without confidence intervals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = ("#3274a1", "#e1812c", "#3a923a")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [1.25, 1]})
    performance = paired_summary[paired_summary.contrast == "same_panel_native_matched_selector"]
    labels = []
    names = {"lin_adam_2000": "Linear, 2,000 CpGs", "lin_adam_pen_2000": "Penalized linear, 2,000",
             "lin_adam_S": "Linear, support S", "mlp_S": "MLP, support S"}
    for i, r in enumerate(performance.itertuples()):
        trajectory = r.arm.split("__")[0]
        selector = "cohort" if r.selector == "sel_cohort" else "pooled"
        labels.append(f"{names[trajectory]}; {selector} selector")
        axes[0].scatter(r.delta_cohort_mae_mean, i, marker="D", color="black", s=35, zorder=4)
        for seed, offset in zip((0, 1, 2), (-.13, 0, .13)):
            axes[0].scatter(getattr(r, f"delta_cohort_mae_seed{seed}"), i + offset, color=colors[seed], s=25)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].invert_yaxis()
    axes[0].set_title("Scoring error against native EN on the same panel")
    axes[0].set_xlabel("Paired cohort-MAE difference (years)\nCandidate − EN with matched validation selector")
    penalized = iterations[iterations.trajectory == "lin_adam_pen_2000"]
    for i, iterate in enumerate(("selected_cohort", "selected_pooled", "final_shared")):
        g = penalized[penalized.iterate == iterate]
        axes[1].scatter(g.objective_minus_native, i + np.linspace(-.12, .12, len(g)),
                        color="#b6b6b6", s=14, alpha=.7)
        axes[1].scatter(g.objective_minus_native.mean(), i, color="black", marker="D", s=40, zorder=4)
        for seed, offset in zip((0, 1, 2), (-.13, 0, .13)):
            axes[1].scatter(g[g.seed == seed].objective_minus_native.mean(), i + offset,
                            color=colors[seed], s=30, zorder=3)
    axes[1].set_yticks(range(3), ["Cohort-selected", "Pooled-selected", "Final iterate (shared)"])
    axes[1].invert_yaxis()
    axes[1].set_title("Penalized linear fit at the exact same reference α")
    axes[1].set_xlabel("Normalized transformed-age objective difference\nAdam iterate − native full-EN MSE reference")
    for ax in axes:
        ax.axvline(0, color="#666666", lw=.9, linestyle="--")
        ax.grid(axis="x", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    handles = [Line2D([], [], marker="D", color="black", linestyle="", label="Mean of 15 units")]
    handles += [Line2D([], [], marker="o", color=color, linestyle="", label=f"Fold-seed {seed} mean")
                for seed, color in enumerate(colors)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .95), ncol=4, frameon=False)
    fig.suptitle("E5: scoring performance and fitting objective are separate diagnostics", y=.99)
    fig.text(.5, .025, "Lower is better on each axis. Exploratory inner data; units and fold seeds overlap. "
             "No independent-unit intervals. Gray points: individual objective differences.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .9))
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"e5_diagnostics.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_note(summary, pairs, iterations, checkpoints, native, run, audit_dir):
    """Report numbers with scope and limits, without inferring optimization from scoring error."""
    lines = [
        "# E5 linear fitting diagnostic", "",
        f"Completed run: {run.name}. All 15 inner units / 210 outputs passed {audit_dir.name}/audit.json. "
        "This analysis reads completed result tables only and fits no model.", "",
        "The scoring target is the mean over the 15 unit-level cohort-MAEs: each unit first gives equal "
        "weight to its scoring cohorts. Pooled MAE is reported separately. The three seeds define folds; "
        "units reuse cohorts and samples, and the two selectors reuse one training trajectory. "
        "Fold-seed means are descriptive summaries. No confidence intervals, p-values or outer-test claims are made.", "",
        "## Scoring performance", "",
        "Both selectors are retained. Primary contrasts match the validation selector and the CpG panel: "
        "full-panel linear models use full-panel native EN, while linear-S and MLP-S use the native S refit. "
        "The original full EN transformed-MSE selector and the fixed existing pooled-selected MLP-S "
        "are additional references; they are not replaced by whichever arm scores best here.", "",
        "| Arm | Mean cohort MAE | Seed 0 | Seed 1 | Seed 2 | Mean pooled MAE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary.itertuples():
        lines.append(f"| {r.arm} | {r.score_mae_cohort_mean:.4f} | {r.score_mae_cohort_seed0:.4f} | "
                     f"{r.score_mae_cohort_seed1:.4f} | {r.score_mae_cohort_seed2:.4f} | {r.score_mae_mean:.4f} |")
    lines += ["", "Matched-panel comparisons below are candidate minus native EN; negative favors the candidate.", "",
              "| Candidate | Matched native reference | Mean cohort-MAE difference | Seed 0 | Seed 1 | Seed 2 |",
              "|---|---|---:|---:|---:|---:|"]
    for r in pairs[pairs.contrast == "same_panel_native_matched_selector"].itertuples():
        lines.append(f"| {r.arm} | {r.reference} | {r.delta_cohort_mae_mean:+.4f} | "
                     f"{r.delta_cohort_mae_seed0:+.4f} | {r.delta_cohort_mae_seed1:+.4f} | {r.delta_cohort_mae_seed2:+.4f} |")
    lines += ["", "## Same-objective solver diagnostic", "",
              "Only lin_adam_pen_2000 and the native full-panel MSE-selected EN were fitted to the same "
              "explicit objective at the same alpha. That objective is half the normalized transformed-age MSE "
              "plus α/(2·y_sd) times L1 and α/4 times squared L2, with an unpenalized intercept. "
              "These objective units are not years. Both selected checkpoints and the final visited iterate "
              "are evaluated against the same unit's native solution.", "",
              "| Penalized Adam iterate | Mean objective minus native | Seed 0 | Seed 1 | Seed 2 | Higher / lower / within 1e-12 |",
              "|---|---:|---:|---:|---:|---:|"]
    solver = iterations[iterations.trajectory == "lin_adam_pen_2000"]
    for iterate, group in solver.groupby("iterate", sort=False):
        by_seed = group.groupby("seed").objective_minus_native.mean()
        d = group.objective_minus_native
        lines.append(f"| {iterate} | {d.mean():+.6g} | {by_seed[0]:+.6g} | {by_seed[1]:+.6g} | {by_seed[2]:+.6g} | "
                     f"{int((d > 1e-12).sum())} / {int((d < -1e-12).sum())} / {int((d.abs() <= 1e-12).sum())} |")
    lines += ["", "The final iterate is reported once per unit because both selectors share it. It is the last "
              "visited training iterate, not necessarily the iterate with the best fitting objective. "
              "An early-stopped checkpoint can have a higher fitting objective and better scoring error. "
              "Poorer held-cohort MAE alone is not evidence of optimization failure, and a lower objective "
              "alone is not evidence of better generalization.", ""]
    for selector in SELECTORS:
        g = checkpoints[(checkpoints.trajectory == "lin_adam_pen_2000") & (checkpoints.selector == selector)]
        d = g.selected_minus_final_enet_objective
        lines.append(f"- {selector}: selected objective minus final objective averages {d.mean():+.6g}; "
                     f"{int((d > 1e-12).sum())}/15 selected checkpoints are higher, "
                     f"{int((d < -1e-12).sum())}/15 lower; {int(g.selected_final.sum())}/15 select the final epoch.")
    lines += ["", "## Native solver status and interpretation limits", ""]
    for panel, group in native[native.selector == "sel_pooled_mse"].groupby("panel", sort=False):
        converged = bool_column(group.chosen_converged)
        lines.append(f"- Panel {panel}: {int(converged.sum())}/15 MSE-reference fits recorded converged; "
                     f"maximum recorded relative gap {group.chosen_rel_gap.max():.6g}; "
                     f"reference-alpha range {group.objective_alpha_ref.min():.6g}–{group.objective_alpha_ref.max():.6g}.")
    lines += ["", "Native FISTA remains an approximate reference with its recorded convergence status and gap; "
              "these flags are not upgraded to an exact optimum certificate. Adam has no corresponding "
              "convergence certificate in this experiment. No favorable ordering of native, selected, or final "
              "objectives was required for the audit or analysis.", "",
              "The default AdamW fitting procedures use a different loss/regularization/stopping procedure. "
              "Their objectives evaluated at the panel reference alpha are descriptive diagnostics, not "
              "matched-objective optimizer comparisons. MLP-S has no equivalent single coefficient vector; "
              "its EN L1/L2/total fields remain N/A. Only its fitting data loss is reported.", "",
              "Fitting objective values come from the recorded float64 diagnostics. Neither saved weights nor "
              "fitting data are loaded here, so the audit checks decomposition and checkpoint consistency rather "
              "than independently reconstructing those objectives. Native and neural training used float32; "
              "the exact algebraic objective correspondence does not remove float32 rounding differences.", "",
              "## Outputs", "",
              "- performance_summary.csv, paired_performance_units.csv, paired_performance_summary.csv: "
              "all arms, paired comparisons, and separate fold-seed means.",
              "- objective_iterations.csv, objective_summary.csv: each selected linear checkpoint and "
              "one shared final iterate, with same-panel MSE-native references and decomposed differences.",
              "- checkpoint_units.csv, checkpoint_summary.csv: epoch choices and selected-minus-final differences.",
              "- native_solver_status.csv: every native selector's chosen alpha, reference alpha and convergence diagnostics.",
              "- e5_diagnostics.png / .svg: paired scoring and same-objective fitting summaries without intervals.",
              "- provenance.json: frozen source pins, audit checks and exact completed-input hashes.", ""]
    return "\n".join(lines)


def synthetic_units():
    """Build a full-shaped toy table containing both objective orderings and nonconvergence."""
    rows = []
    for seed, fold in sorted(EXPECTED_UNITS):
        for arm_index, arm in enumerate(ARMS):
            trajectory, selector = arm.split("__")
            neural = trajectory in TRAJECTORIES
            panel = "2000" if trajectory in ("enet", "lin_adam_2000", "lin_adam_pen_2000") else "S"
            alpha_ref = .03 if panel == "2000" else .02
            parts = [.2 + .01 * arm_index, .03, .02]
            final_parts = [parts[0] + (.02 if fold % 2 else -.02), .03, .02]
            mlp = trajectory == "mlp_S"
            r = {
                "seed": seed, "fold": fold, "arm": arm, "base_model": trajectory, "panel": panel,
                "selector": selector, "score_mae": 3 + .1 * arm_index + .02 * seed,
                "score_mae_cohort": 3.5 + .1 * arm_index + .03 * seed,
                "objective_scale": SCALE, "objective_alpha_ref": alpha_ref, "alpha": alpha_ref,
                "objective_alpha_ref_index": 5, "best_alpha_index": 5,
                "training_penalty_alpha": alpha_ref if trajectory == "lin_adam_pen_2000" else np.nan,
                "best_epoch": 2 if neural else np.nan, "last_epoch": 4 if neural else np.nan,
                "epochs_run": 5 if neural else np.nan,
                "best_epoch_pooled": 2 if neural else np.nan, "best_epoch_cohort": 2 if neural else np.nan,
                "chosen_converged": not (seed == 1 and fold == 1), "chosen_rel_gap": 3e-5,
                "chosen_iters": 50, "path_not_converged": 1, "path_max_rel_gap": 2e-4,
                "objective_ref_converged": not (seed == 1 and fold == 1),
                "objective_ref_rel_gap": 3e-5, "objective_ref_iters": 50,
            }
            for prefix, vals in (("", parts), ("last_", final_parts)):
                for field, value in zip(OBJECTIVE_FIELDS, [*vals, sum(vals)]):
                    r[prefix + field] = np.nan if (mlp and field != "fit_data_loss") or (prefix and not neural) else value
            rows.append(r)
    units = pd.DataFrame(rows)
    # Both selector rows represent one final iterate, so copy the first final row.
    for _, group in units[units.base_model.isin(TRAJECTORIES)].groupby(UNIT + ["base_model"]):
        for field in ["last_" + f for f in OBJECTIVE_FIELDS]:
            units.loc[group.index, field] = group.iloc[0][field]
    return units


def self_check():
    """Validate analysis arithmetic and pending-run refusal using generated tables only."""
    from unittest.mock import patch
    units = synthetic_units()
    validate_units(units)
    summary, paired, pairs = performance_tables(units)
    iterations, objective_summary, checkpoints, checkpoint_summary, native = objective_tables(units)
    require(len(summary) == 14 and len(iterations) == 135 and len(checkpoints) == 120, "toy row counts differ")
    require(len(iterations[iterations.iterate == "final_shared"]) == 45, "final iterates duplicated across selectors")
    require(checkpoints[checkpoints.trajectory == "mlp_S"].selected_minus_final_enet_objective.isna().all(),
            "nonlinear objective became numeric")
    require((checkpoints.selected_minus_final_enet_objective > 0).any()
            and (checkpoints.selected_minus_final_enet_objective < 0).any(), "both objective orderings not exercised")
    for r in pairs.itertuples():
        require(abs(r.delta_cohort_mae_mean - np.mean([
            r.delta_cohort_mae_seed0, r.delta_cohort_mae_seed1, r.delta_cohort_mae_seed2
        ])) < 1e-12, "fold-seed and unit means disagree")
    # No real run path is read: intercept metadata reads and prove pandas is never called.
    fake_run = ROOT / "results/linear_opt_check_codex_ac_unread_guard_fixture"
    fake_audit = ROOT / "reports/e5_unread_guard_fixture"
    def fake_text(path, *args, **kwargs):
        """Supply only a pending config and a placeholder audit to the guard."""
        return json.dumps({"status": "running"} if path.name == "config.json" else {"valid": True})
    with patch.object(Path, "read_text", fake_text), patch.object(pd, "read_csv", side_effect=AssertionError("score read")):
        try:
            load_completed(fake_run, fake_audit)
        except ValueError as error:
            require("complete before score" in str(error), "wrong pending-run rejection")
        else:
            raise AssertionError("pending config was accepted")
    print(json.dumps({"self_check": "passed", "synthetic_rows": len(units), "objective_rows": len(iterations),
                      "final_once_per_unit": True, "both_objective_orderings_accepted": True,
                      "pending_run_refused_before_metrics": True, "project_results_read": False}))


def main():
    """Write analysis only after explicit completed-run and audit inputs pass all guards."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--self-check-only", action="store_true")
    args = parser.parse_args()
    if args.self_check_only:
        self_check()
        return
    if args.run is None or args.audit_dir is None:
        parser.error("--run and --audit-dir are required")
    products = (
        "performance_summary.csv", "paired_performance_units.csv", "paired_performance_summary.csv",
        "objective_iterations.csv", "objective_summary.csv", "checkpoint_units.csv", "checkpoint_summary.csv",
        "native_solver_status.csv", "e5_diagnostics.png", "e5_diagnostics.svg", "README.md", "provenance.json",
    )
    require(not any((OUT / name).exists() for name in products), "analysis outputs exist; do not overwrite")
    units, config, audit, paths, hashes = load_completed(args.run, args.audit_dir)
    performance, paired_units, paired_summary = performance_tables(units)
    iterations, objective_summary, checkpoints, checkpoint_summary, native = objective_tables(units)
    tables = {
        "performance_summary": performance, "paired_performance_units": paired_units,
        "paired_performance_summary": paired_summary, "objective_iterations": iterations,
        "objective_summary": objective_summary, "checkpoint_units": checkpoints,
        "checkpoint_summary": checkpoint_summary, "native_solver_status": native,
    }
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False, mode="x")
    make_figure(paired_summary, iterations)
    with (OUT / "README.md").open("x") as handle:
        handle.write(make_note(performance, paired_summary, iterations, checkpoints, native, args.run, args.audit_dir))
    require({name: sha256(path) for name, path in paths.items()} == hashes, "completed inputs changed during analysis")
    provenance = {
        "run": str(args.run.resolve()), "audit_dir": str(args.audit_dir.resolve()),
        "input_sha256": hashes, "analysis_sha256": sha256(__file__), "frozen_E5_sha256": E5_SHA,
        "frozen_E2_sha256": E2_SHA, "config": config, "audit_valid": audit["valid"],
        "arm_units": len(units), "units": 15, "fold_seeds": [0, 1, 2],
        "read_pending_performance": False, "new_model_fits": 0, "objective_ordering_required": False,
        "objective_reconstruction": "Recorded diagnostics only; fitting data and weights not loaded.",
        "scope": "Overlapping exploratory inner units; no independent-unit intervals or outer-test claims.",
    }
    with (OUT / "provenance.json").open("x") as handle:
        json.dump(provenance, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"analysis": "complete", "arm_units": len(units), "output": str(OUT)}))


if __name__ == "__main__":
    main()
