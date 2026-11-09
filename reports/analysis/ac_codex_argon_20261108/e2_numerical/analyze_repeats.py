"""Describe identical-seed GCN numerical repeats from the completed E2 run only.

No model execution, resampling, confidence intervals, or partial-run reads.
Differences are repeat 1 minus repeat 0; positive MAE differences mean worse repeat 1.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
RUN = ROOT / "results/selection_metric_ac_argon_codex_e2_20261108"
SOURCE = ROOT / "src/selection_metric_ac.py"
UNIT = ["seed", "fold"]
KEY = UNIT + ["SampleID"]
GRAPHS = {"real": "gcn_S", "rewired": "gcn_rewired_S"}
SELECTORS = ("sel_cohort", "sel_pooled")


def sha256(path: Path) -> str:
    """Hash an explicitly named source file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_note(summary: pd.DataFrame, seeds: pd.DataFrame, units: pd.DataFrame,
              graph_gaps: pd.DataFrame) -> str:
    """Render a concise report that distinguishes execution variation from causal attribution."""
    lines = [
        "# E2 identical-seed numerical repeats", "",
        "Only the completed `selection_metric_ac_argon_codex_e2_20261108` run is analyzed. Each graph has two separately fitted executions using the same model seed, fitting inputs, graph object, initialization recipe and training settings. Repeat IDs do not change the seed or graph. The records confirm matching seeds and split/support/graph metadata; the recorded source hash matches the reviewed implementation that reuses `graphs_S[gkind]` across repeats.", "",
        "All differences below are **repeat 1 minus repeat 0**. Positive MAE differences mean worse repeat 1. MAEs are first computed within each unit and then averaged over its 15 units. Cohort-MAE gives equal weight to scoring cohorts inside each unit. The three seed means are fold-seed summaries, not three new model seeds. Units share cohorts and samples; repeats and selector outputs are not independent replications. No confidence intervals, tests or significance claims are made.", "",
        "## Error differences (years)", "",
        "Mean |unit Δ| measures the typical magnitude of execution changes before opposite signs cancel in the overall mean.", "",
        "| Graph | Selector | Cohort MAE rep 0 | Rep 1 | Δ cohort MAE | Mean absolute unit Δ | Δ pooled MAE | Largest absolute unit cohort Δ |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary.itertuples():
        lines.append(f"| {r.graph} | {r.selector} | {r.rep0_mean_cohort_mae:.4f} | {r.rep1_mean_cohort_mae:.4f} | {r.mean_delta_cohort_mae:+.4f} | {r.mean_abs_unit_delta_cohort_mae:.4f} | {r.mean_delta_pooled_mae:+.4f} | {r.max_abs_unit_delta_cohort_mae:.4f} |")
    lines += ["", "## Checkpoints and individual predictions", "",
              "Prediction MAD is the mean across units of that unit's mean absolute prediction difference. The last two columns describe all 14,799 matched sample appearances per pair; repeated SampleIDs in different fitted units remain separate appearances.", "",
              "| Graph | Selector | Different selected epoch /15 | Different stopping length /15 | Prediction MAD | Appearance 95th percentile abs Δpred | Maximum abs Δpred |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in summary.itertuples():
        lines.append(f"| {r.graph} | {r.selector} | {r.units_selected_epoch_changed} | {r.units_epochs_run_changed} | {r.mean_unit_prediction_abs_difference:.4f} | {r.appearance_prediction_abs_difference_q95:.4f} | {r.max_prediction_abs_difference:.4f} |")
    lines += ["", "## Fold-seed means", "",
              "Each entry is the average of five paired unit differences, in years.", "",
              "| Graph | Selector | Cohort Δ seed 0 | Seed 1 | Seed 2 | Pooled Δ seed 0 | Seed 1 | Seed 2 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary.itertuples():
        ss = seeds[(seeds.graph == r.graph) & (seeds.selector == r.selector)].set_index("seed")
        vals = [float(ss.loc[s, metric]) for metric in ("delta_cohort_mae", "delta_pooled_mae") for s in (0, 1, 2)]
        lines.append(f"| {r.graph} | {r.selector} | " + " | ".join(f"{v:+.4f}" for v in vals) + " |")
    lines += ["", "## Consequence for the real-versus-rewired contrast", "",
              "These are separately reported contrasts within each numerical repeat, not extra independent evidence. Negative values favor the real graph.", "",
              "| Selector | Repeat | Mean real − rewired cohort MAE | Seed 0 | Seed 1 | Seed 2 |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in graph_gaps.itertuples():
        lines.append(f"| {r.selector} | {r.numerical_repeat} | {r.mean_real_minus_rewired_cohort_mae:+.4f} | {r.seed0_real_minus_rewired_cohort_mae:+.4f} | {r.seed1_real_minus_rewired_cohort_mae:+.4f} | {r.seed2_real_minus_rewired_cohort_mae:+.4f} |")
    worst = units.iloc[int(np.argmax(np.abs(units.delta_cohort_mae.to_numpy())))]
    lines += ["", "## Interpretation and scope", "",
              f"The largest unit-level cohort-MAE change is {worst.delta_cohort_mae:+.4f} years ({worst.graph}, {worst.selector}, seed {int(worst.seed)}, fold {int(worst.fold)}): {int(worst.n_samples)} scoring samples in {worst.scoring_cohort_ids}. Its selected epochs change from {int(worst.best_epoch_rep0)} to {int(worst.best_epoch_rep1)}, training lengths from {int(worst.epochs_run_rep0)} to {int(worst.epochs_run_rep1)}, and cohort MAE from {worst.rep0_cohort_mae:.4f} to {worst.rep1_cohort_mae:.4f}. This unit contributes {worst.delta_cohort_mae / 15:+.4f} years to that pair's overall gap; it remains included in the primary average. Small overall signed differences can conceal larger changes that cancel across units.", "",
              "No repeat-unit pair has identical predictions. Even when selected epoch numbers match, predictions differ in four real/cohort, three real/pooled, two rewired/cohort and three rewired/pooled units. Those cases establish that checkpoint-number changes alone do not account for all prediction differences; they do not identify the underlying numerical operation.", "",
              "The outputs establish execution sensitivity under an identical seeded recipe. They do not establish its unique numerical cause. Selected epochs and training lengths can change, so reported differences combine any optimization divergence with checkpoint selection and stopping differences. Saved predictions and unit metadata cannot separate these contributions or attribute all spread to scatter operations. Even matching selected epoch numbers do not imply matching fitted weights. No new fits or per-epoch logs were used.", "",
              "Configuration: NVIDIA A100-SXM4-40GB; PyTorch 2.14.1+cu130; float32 designs; matmul TF32 disabled; float32 matmul precision `highest`. Source SHA: `acb5263090eb0cac9fddf38533075c5c8542fe8e67a50f58de0235a5aaf4c8cd`. Complete input hashes and original config are in `provenance.json`.", "",
              "## Files", "",
              "- `repeat_summary.csv`: four graph/selector summaries, including signed and absolute MAE changes, checkpoint counts and prediction differences.",
              "- `repeat_units.csv`: all 60 paired unit comparisons, both epochs/stopping lengths and per-unit prediction-disagreement quantiles.",
              "- `repeat_seed_means.csv`: 12 graph/selector/fold-seed summaries.",
              "- `prediction_differences.csv.gz`: 59,196 paired scoring appearances, with both predictions and their signed/absolute differences.",
              "- `graph_contrasts.csv`: real-versus-rewired comparisons reported separately for both repeats and selectors.",
              "- `provenance.json`: hashes, configuration and validation checks.",
              "- `analyze_repeats.py`: reproduces this analysis from the completed E2 outputs only.", ""]
    return "\n".join(lines)


def main() -> None:
    """Validate matched data and metadata, then write repeat diagnostics."""
    paths = {name: RUN / name for name in ("units.csv", "predictions.csv.gz", "config.json")}
    original_hashes = {name: sha256(path) for name, path in paths.items()}
    config = json.loads(paths["config.json"].read_text())
    assert sha256(SOURCE) == config["script_sha256"]
    u = pd.read_csv(paths["units.csv"])
    p = pd.read_csv(paths["predictions.csv.gz"])
    assert len(u) == 285 and not u.duplicated(UNIT + ["arm"]).any()
    assert not p.duplicated(KEY + ["arm"]).any()
    assert set(p.arm.unique()) == set(config["arms"]) == set(u.arm.unique())
    assert np.isfinite(p[["pred", "age"]].to_numpy()).all()
    unit_rows, sample_rows, summaries = [], [], []
    for graph, prefix in GRAPHS.items():
        for selector in SELECTORS:
            a0, a1 = [f"{prefix}_rep{r}__{selector}" for r in (0, 1)]
            m0 = u[u.arm == a0].set_index(UNIT).sort_index()
            m1 = u[u.arm == a1].set_index(UNIT).sort_index()
            assert len(m0) == len(m1) == 15 and m0.index.equals(m1.index)
            for field in ("mseed", "n_fit", "n_val", "n_score", "n_val_cohorts", "n_score_cohorts", "n_S", "S_edges"):
                assert m0[field].equals(m1[field]), (graph, selector, field)
            assert (m0.numerical_repeat == 0).all() and (m1.numerical_repeat == 1).all()
            d0 = p[p.arm == a0].drop(columns="arm").sort_values(KEY).reset_index(drop=True)
            d1 = p[p.arm == a1].drop(columns="arm").sort_values(KEY).reset_index(drop=True)
            assert d0[KEY + ["cohort", "age"]].equals(d1[KEY + ["cohort", "age"]])
            assert len(d0) == 14799
            d = d0.rename(columns={"pred": "pred_rep0"}).copy()
            d["pred_rep1"] = d1.pred
            d["prediction_difference"] = d.pred_rep1 - d.pred_rep0
            d["prediction_abs_difference"] = d.prediction_difference.abs()
            d["abs_error_rep0"] = np.abs(d.pred_rep0 - d.age)
            d["abs_error_rep1"] = np.abs(d.pred_rep1 - d.age)
            d["abs_error_difference"] = d.abs_error_rep1 - d.abs_error_rep0
            d = d.assign(graph=graph, selector=selector)
            sample_rows.append(d)
            these_units = []
            for key, g in d.groupby(UNIT):
                r0, r1 = m0.loc[key], m1.loc[key]
                pooled0, pooled1 = float(g.abs_error_rep0.mean()), float(g.abs_error_rep1.mean())
                cohort0 = float(g.groupby("cohort").abs_error_rep0.mean().mean())
                cohort1 = float(g.groupby("cohort").abs_error_rep1.mean().mean())
                np.testing.assert_allclose([pooled0, pooled1, cohort0, cohort1],
                                           [r0.score_mae, r1.score_mae, r0.score_mae_cohort, r1.score_mae_cohort], rtol=0, atol=1e-10)
                mad = float(g.prediction_abs_difference.mean())
                cohort_mad = float(g.groupby("cohort").prediction_abs_difference.mean().mean())
                # Absolute-error differences satisfy the reverse triangle inequality.
                assert abs(pooled1 - pooled0) <= mad + 1e-10
                assert abs(cohort1 - cohort0) <= cohort_mad + 1e-10
                record = {
                    "graph": graph, "selector": selector, "seed": int(key[0]), "fold": int(key[1]),
                    "mseed": int(r0.mseed), "n_samples": len(g), "n_cohorts": int(g.cohort.nunique()),
                    "scoring_cohort_ids": ";".join(sorted(g.cohort.unique())),
                    "n_S": int(r0.n_S), "S_edges": int(r0.S_edges),
                    "rep0_pooled_mae": pooled0, "rep1_pooled_mae": pooled1,
                    "rep0_cohort_mae": cohort0, "rep1_cohort_mae": cohort1,
                    "delta_pooled_mae": pooled1 - pooled0, "delta_cohort_mae": cohort1 - cohort0,
                    "best_epoch_rep0": int(r0.best_epoch), "best_epoch_rep1": int(r1.best_epoch),
                    "selected_epoch_changed": bool(r0.best_epoch != r1.best_epoch),
                    "epochs_run_rep0": int(r0.epochs_run), "epochs_run_rep1": int(r1.epochs_run),
                    "epochs_run_changed": bool(r0.epochs_run != r1.epochs_run),
                    "val_pooled_mae_rep0": float(r0.val_mae_pooled), "val_pooled_mae_rep1": float(r1.val_mae_pooled),
                    "val_cohort_mae_rep0": float(r0.val_mae_cohort), "val_cohort_mae_rep1": float(r1.val_mae_cohort),
                    "prediction_mean_difference": float(g.prediction_difference.mean()),
                    "prediction_abs_difference_mean": mad,
                    "prediction_abs_difference_cohort_mean": cohort_mad,
                    "prediction_abs_difference_median": float(g.prediction_abs_difference.median()),
                    "prediction_abs_difference_q95": float(g.prediction_abs_difference.quantile(.95)),
                    "prediction_abs_difference_max": float(g.prediction_abs_difference.max()),
                    "prediction_rmse_difference": float(np.sqrt(np.mean(g.prediction_difference ** 2))),
                    "predictions_exactly_equal": bool(np.array_equal(g.pred_rep0, g.pred_rep1)),
                }
                these_units.append(record)
            uu = pd.DataFrame(these_units)
            unit_rows.extend(these_units)
            summaries.append({
                "graph": graph, "selector": selector, "n_units": 15, "n_sample_appearances": len(d),
                "rep0_mean_pooled_mae": float(uu.rep0_pooled_mae.mean()), "rep1_mean_pooled_mae": float(uu.rep1_pooled_mae.mean()),
                "rep0_mean_cohort_mae": float(uu.rep0_cohort_mae.mean()), "rep1_mean_cohort_mae": float(uu.rep1_cohort_mae.mean()),
                "mean_delta_pooled_mae": float(uu.delta_pooled_mae.mean()), "mean_delta_cohort_mae": float(uu.delta_cohort_mae.mean()),
                "mean_abs_unit_delta_pooled_mae": float(uu.delta_pooled_mae.abs().mean()),
                "mean_abs_unit_delta_cohort_mae": float(uu.delta_cohort_mae.abs().mean()),
                "max_abs_unit_delta_pooled_mae": float(uu.delta_pooled_mae.abs().max()),
                "max_abs_unit_delta_cohort_mae": float(uu.delta_cohort_mae.abs().max()),
                "min_unit_delta_cohort_mae": float(uu.delta_cohort_mae.min()), "max_unit_delta_cohort_mae": float(uu.delta_cohort_mae.max()),
                "units_rep1_better_cohort_mae": int((uu.delta_cohort_mae < 0).sum()),
                "units_rep1_worse_cohort_mae": int((uu.delta_cohort_mae > 0).sum()),
                "units_selected_epoch_changed": int(uu.selected_epoch_changed.sum()),
                "units_epochs_run_changed": int(uu.epochs_run_changed.sum()),
                "units_predictions_exactly_equal": int(uu.predictions_exactly_equal.sum()),
                "units_same_epoch_but_different_predictions": int((~uu.selected_epoch_changed & ~uu.predictions_exactly_equal).sum()),
                "mean_unit_prediction_abs_difference": float(uu.prediction_abs_difference_mean.mean()),
                "appearance_prediction_abs_difference_mean": float(d.prediction_abs_difference.mean()),
                "appearance_prediction_abs_difference_median": float(d.prediction_abs_difference.median()),
                "appearance_prediction_abs_difference_q95": float(d.prediction_abs_difference.quantile(.95)),
                "max_prediction_abs_difference": float(d.prediction_abs_difference.max()),
            })

    units = pd.DataFrame(unit_rows)
    summary = pd.DataFrame(summaries)
    samples = pd.concat(sample_rows, ignore_index=True)
    seeds = units.groupby(["graph", "selector", "seed"], sort=False).agg(
        n_units=("fold", "size"), delta_cohort_mae=("delta_cohort_mae", "mean"),
        delta_pooled_mae=("delta_pooled_mae", "mean"),
        prediction_abs_difference_mean=("prediction_abs_difference_mean", "mean"),
        units_selected_epoch_changed=("selected_epoch_changed", "sum"),
        units_epochs_run_changed=("epochs_run_changed", "sum"),
    ).reset_index()
    assert (seeds.n_units == 5).all()
    for r in summary.itertuples():
        ss = seeds[(seeds.graph == r.graph) & (seeds.selector == r.selector)]
        np.testing.assert_allclose(ss.delta_cohort_mae.mean(), r.mean_delta_cohort_mae, rtol=0, atol=1e-12)

    graph_rows = []
    for selector in SELECTORS:
        for rep in (0, 1):
            real = u[u.arm == f"gcn_S_rep{rep}__{selector}"].set_index(UNIT)
            rew = u[u.arm == f"gcn_rewired_S_rep{rep}__{selector}"].set_index(UNIT)
            diff = real.score_mae_cohort - rew.score_mae_cohort
            seed_diff = diff.groupby("seed").mean()
            graph_rows.append({"selector": selector, "numerical_repeat": rep,
                               "mean_real_minus_rewired_cohort_mae": float(diff.mean()),
                               **{f"seed{s}_real_minus_rewired_cohort_mae": float(seed_diff[s]) for s in (0, 1, 2)}})
    graph_gaps = pd.DataFrame(graph_rows)
    for name, frame in {"repeat_summary.csv": summary, "repeat_units.csv": units,
                        "repeat_seed_means.csv": seeds, "graph_contrasts.csv": graph_gaps}.items():
        frame.to_csv(OUT / name, index=False, float_format="%.12g")
    samples.to_csv(OUT / "prediction_differences.csv.gz", index=False, float_format="%.12g", compression="gzip")
    assert {name: sha256(path) for name, path in paths.items()} == original_hashes
    provenance = {
        "analysis_sha256": sha256(Path(__file__)), "run": str(RUN.relative_to(ROOT)),
        "source_files": {name: {"path": str(paths[name].relative_to(ROOT)), "sha256": digest} for name, digest in original_hashes.items()},
        "source_code_sha256": sha256(SOURCE), "source_config": config,
        "checks": ["All repeat comparisons have 15 matching units and 14,799 matched sample appearances.",
                   "Model seeds and split/support/edge-count metadata match across repeats.",
                   "Paired SampleID, cohort and age values match exactly.",
                   "Reported MAEs reconstruct from predictions within 1e-10.",
                   "Mean of three equally sized seed summaries equals the mean of 15 units.",
                   "MAE differences obey the corresponding prediction-difference bounds.",
                   "Inputs unchanged during analysis; recorded source hash matches reviewed code."],
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (OUT / "README.md").write_text(make_note(summary, seeds, units, graph_gaps))
    print(summary.to_string(index=False))
    print(graph_gaps.to_string(index=False))
    print(f"Wrote four summaries, 60 unit pairs, 12 seed summaries and {len(samples)} paired appearances to {OUT}")


if __name__ == "__main__":
    main()
