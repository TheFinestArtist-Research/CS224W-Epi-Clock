"""Decompose paired inner-scoring MAE gaps using only three allowlisted completed runs.

No training, external data, model imports, resampling, or inferential tests are used.
Each run is kept separate, including arms with the same names in different runs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
RUNS = (
    "gnn_support_ac_rep2",
    "gnn_mlphead_ac",
    "bipartite_gates_ac_argon_codex_e1_20261108",
)
SHORT = dict(zip(RUNS, ("Support GCN repeat 2", "MLP-head experiment", "E1 scalar gates")))
UNIT = ["seed", "fold"]
KEY = UNIT + ["SampleID"]
TOL = 1e-12


def sha256(path: Path) -> str:
    """Hash one explicitly allowlisted source file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signs(values: pd.Series) -> dict:
    """Count descriptive signs; positive means the candidate has higher MAE."""
    a = np.asarray(values, dtype=float)
    return {
        "worse": int((a > TOL).sum()),
        "better": int((a < -TOL).sum()),
        "tied": int((np.abs(a) <= TOL).sum()),
    }


def comparisons(run: str, arms: list[str]) -> list[tuple[str, str, str]]:
    """List only within-run comparisons, keeping warm and cold references explicit."""
    pairs = [(a, "mlp_S", "versus_cold_MLP") for a in arms if a != "mlp_S"]
    if run == RUNS[0]:
        pairs += [("gcn_S", c, "graph_control") for c in ("gcn_rewired_S", "gcn_empty_S")]
    elif run == RUNS[1]:
        pairs += [("mlphead_S", c, "graph_or_head_control") for c in
                  ("mlphead_rewired_S", "mlphead_empty_S", "gcn_S")]
    else:
        pairs += [(a, "mlp_S_warm", "versus_continued_MLP") for a in
                  ("gate_out_S_warm", "gate_out_rewired_S_warm", "gate_in_S_warm")]
        pairs += [("gate_out_S", "gate_out_rewired_S", "graph_control"),
                  ("gate_out_S_warm", "gate_out_rewired_S_warm", "graph_control")]
    return pairs


def age_profiles(base: pd.DataFrame, run: str) -> pd.DataFrame:
    """Summarize ages of distinct scored SampleIDs, never adding external metadata."""
    assert base.groupby("SampleID")["age"].nunique().max() == 1
    assert base.groupby("SampleID")["cohort"].nunique().max() == 1
    unique = base.drop_duplicates("SampleID")
    rows = []
    for cohort, g in unique.groupby("cohort"):
        appearances = base[base.cohort == cohort]
        ages = g.age
        rows.append({
            "run": run, "cohort": cohort, "unique_scoring_samples": len(g),
            "sample_scoring_appearances": len(appearances),
            "unit_appearances": len(appearances[UNIT].drop_duplicates()),
            "scored_seeds": int(appearances.seed.nunique()),
            "age_min": float(ages.min()), "age_q25": float(ages.quantile(.25)),
            "age_median": float(ages.median()), "age_q75": float(ages.quantile(.75)),
            "age_max": float(ages.max()), "age_mean": float(ages.mean()),
        })
    return pd.DataFrame(rows)


def analyze_run(run: str) -> tuple[list, list, list, list, list, pd.DataFrame, dict]:
    """Validate predictions and decompose the exact mean-of-unit cohort-MAE target."""
    folder = ROOT / "results" / run
    paths = {name: folder / name for name in ("predictions.csv.gz", "units.csv", "config.json")}
    pred = pd.read_csv(paths["predictions.csv.gz"])
    reported = pd.read_csv(paths["units.csv"])
    config = json.loads(paths["config.json"].read_text())
    assert not pred.duplicated(KEY + ["arm"]).any()
    assert not reported.duplicated(UNIT + ["arm"]).any()
    assert np.isfinite(pred[["age", "pred"]].to_numpy()).all()
    pred["error"] = pred.pred - pred.age
    pred["abs_error"] = pred.error.abs()
    base = pred[pred.arm == "mlp_S"].sort_values(KEY).reset_index(drop=True)
    arms = list(pred.arm.unique())
    assert set(arms) == set(config["arms"])
    for arm in arms:
        g = pred[pred.arm == arm].sort_values(KEY).reset_index(drop=True)
        assert g[KEY + ["cohort", "age"]].equals(base[KEY + ["cohort", "age"]])

    cohorts = pred.groupby(UNIT + ["arm", "cohort"], sort=False).agg(
        n_samples=("SampleID", "size"), mae=("abs_error", "mean"),
        bias=("error", "mean"), age_mean=("age", "mean"),
        age_min=("age", "min"), age_max=("age", "max"),
    ).reset_index()
    check_cohort = cohorts.groupby(UNIT + ["arm"]).mae.mean().rename("recomputed_cohort_MAE")
    check_pooled = pred.groupby(UNIT + ["arm"]).abs_error.mean().rename("recomputed_pooled_MAE")
    joined = reported.set_index(UNIT + ["arm"]).join(check_cohort).join(check_pooled)
    np.testing.assert_allclose(joined.score_mae_cohort, joined.recomputed_cohort_MAE, rtol=0, atol=1e-10)
    np.testing.assert_allclose(joined.score_mae, joined.recomputed_pooled_MAE, rtol=0, atol=1e-10)
    age = age_profiles(base, run)
    age_index = age.set_index("cohort")
    counts = base.groupby(UNIT).cohort.nunique().rename("cohorts_in_unit")
    n_units = len(counts)
    assert n_units == 15 and sorted(base.seed.unique()) == [0, 1, 2]
    assert (base[UNIT].drop_duplicates().groupby("seed").size() == 5).all()
    summaries, drivers, seed_rows, unit_rows, appearances = [], [], [], [], []

    for arm, ref, kind in comparisons(run, arms):
        pair = f"{arm} minus {ref}"
        left = cohorts[cohorts.arm == arm].drop(columns="arm")
        right = cohorts[cohorts.arm == ref][UNIT + ["cohort", "mae", "bias"]]
        both = left.merge(right, on=UNIT + ["cohort"], validate="one_to_one", suffixes=("_arm", "_reference"))
        both = both.join(counts, on=UNIT)
        both["difference_years"] = both.mae_arm - both.mae_reference
        both["target_weight"] = 1.0 / (n_units * both.cohorts_in_unit)
        both["contribution_years"] = both.difference_years * both.target_weight
        both = both.assign(run=run, arm=arm, reference=ref, comparison=pair, comparison_kind=kind)
        assert abs(both.target_weight.sum() - 1.0) < TOL
        appearances.append(both)
        ud = both.groupby(UNIT).agg(difference_years=("difference_years", "mean"),
                                   arm_mae=("mae_arm", "mean"), reference_mae=("mae_reference", "mean"),
                                   scoring_cohorts=("cohort", "size")).reset_index()
        ud = ud.assign(run=run, arm=arm, reference=ref, comparison=pair)
        unit_rows.append(ud)
        expected = joined.xs(arm, level="arm").score_mae_cohort - joined.xs(ref, level="arm").score_mae_cohort
        np.testing.assert_allclose(ud.set_index(UNIT).difference_years.sort_index(), expected.sort_index(), rtol=0, atol=1e-10)
        overall = float(ud.difference_years.mean())
        seed_means = ud.groupby("seed").difference_years.mean()
        assert abs(overall - both.contribution_years.sum()) < TOL
        assert abs(overall - seed_means.mean()) < TOL
        these_drivers = []
        for cohort, g in both.groupby("cohort"):
            w = g.target_weight.sum()
            contribution = float(g.contribution_years.sum())
            seed_stats = []
            for seed, sg in g.groupby("seed"):
                weighted_diff = float(sg.contribution_years.sum() / sg.target_weight.sum())
                sr = {
                    "run": run, "arm": arm, "reference": ref, "comparison": pair,
                    "cohort": cohort, "seed": int(seed), "unit_appearances": len(sg),
                    "weighted_difference_years": weighted_diff,
                    "contribution_to_seed_mean_years": float((sg.difference_years / sg.cohorts_in_unit).sum() / 5),
                    **{f"appearances_{k}": v for k, v in signs(sg.difference_years).items()},
                }
                seed_rows.append(sr)
                seed_stats.append(sr)
            seed_values = pd.Series({s["seed"]: s["weighted_difference_years"] for s in seed_stats})
            row = {
                "run": run, "arm": arm, "reference": ref, "comparison": pair, "comparison_kind": kind,
                "cohort": cohort, "unit_appearances": len(g), "scored_seeds": int(g.seed.nunique()),
                "sample_scoring_appearances": int(g.n_samples.sum()),
                "target_weight": float(w), "contribution_years": contribution,
                "weighted_difference_years": contribution / w,
                "appearance_mean_difference_years": float(g.difference_years.mean()),
                "weighted_arm_mae": float((g.mae_arm * g.target_weight).sum() / w),
                "weighted_reference_mae": float((g.mae_reference * g.target_weight).sum() / w),
                "weighted_arm_bias": float((g.bias_arm * g.target_weight).sum() / w),
                "weighted_reference_bias": float((g.bias_reference * g.target_weight).sum() / w),
                **{f"appearances_{k}": v for k, v in signs(g.difference_years).items()},
                **{f"seeds_{k}": v for k, v in signs(seed_values).items()},
                **{f"seed{s}_weighted_difference_years": float(seed_values.get(s, np.nan)) for s in (0, 1, 2)},
                **age_index.loc[cohort, ["unique_scoring_samples", "age_min", "age_median", "age_max", "age_mean"]].to_dict(),
            }
            these_drivers.append(row)
        d = pd.DataFrame(these_drivers)
        positive = d.loc[d.contribution_years > TOL, "contribution_years"].sort_values(ascending=False)
        negative = d.loc[d.contribution_years < -TOL, "contribution_years"]
        gross_positive = float(positive.sum())
        gross_negative = float(negative.sum())
        assert abs(gross_positive + gross_negative - overall) < TOL
        summaries.append({
            "run": run, "arm": arm, "reference": ref, "comparison": pair, "comparison_kind": kind,
            "n_units": n_units, "n_cohorts": len(d), "cohort_unit_appearances": len(both),
            "arm_cohort_mae": float(ud.arm_mae.mean()), "reference_cohort_mae": float(ud.reference_mae.mean()),
            "difference_years": overall, "fold_seed_mean_sd": float(seed_means.std(ddof=1)),
            **{f"seed{s}_difference_years": float(seed_means[s]) for s in (0, 1, 2)},
            **{f"units_{k}": v for k, v in signs(ud.difference_years).items()},
            **{f"cohorts_{k}": v for k, v in signs(d.weighted_difference_years).items()},
            "gross_positive_contribution": gross_positive, "gross_negative_contribution": gross_negative,
            "top1_fraction_of_gross_positive": float(positive.head(1).sum() / gross_positive) if gross_positive else np.nan,
            "top3_fraction_of_gross_positive": float(positive.head(3).sum() / gross_positive) if gross_positive else np.nan,
        })
        drivers.extend(these_drivers)

    metadata = {
        "run": run, "source_config": config,
        "sources": {name: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)} for name, path in paths.items()},
        "prediction_rows": len(pred), "sample_appearances_per_arm": len(base),
        "unique_scoring_samples": int(base.SampleID.nunique()), "scoring_cohorts": int(base.cohort.nunique()),
        "scoring_cohort_appearances": int(counts.sum()), "n_units": n_units,
        "min_cohorts_per_unit": int(counts.min()), "max_cohorts_per_unit": int(counts.max()),
        "validation": "Exact paired rows/ages within run; all reported unit MAEs reproduced within 1e-10; weights and contributions reconstruct original target within 1e-12.",
    }
    return summaries, drivers, seed_rows, unit_rows, appearances, age, metadata


def make_note(summary: pd.DataFrame, drivers: pd.DataFrame, metadata: list[dict]) -> str:
    """Write a short interpretation with exact weighting and non-causal scope limits."""
    lines = [
        "# Paired scoring-cohort diagnostics", "",
        "Exploratory inner scoring only: three fold seeds × five units per run. All comparisons below pair predictions inside one completed run. No training, outside metadata, outer-test predictions, confidence intervals, or significance tests were used.", "",
        "The deficits are uneven across cohorts. The support-GCN repeat is worse than its MLP on 21 of 38 conditional cohort means and better on 17; the MLP-head graph arm is worse on 24 and better on 14; E1's cold outside gate is worse on 21 and better on 17. These counts do not replace the weighted primary statistic.", "",
        "GSE147740 carries 18.33% of the target's weight: four scoring appearances, including two units where it is the only scoring cohort. For the original-readout `gcn_S` versus `mlp_S`, its contribution is +0.0588 years in the support-repeat run (overall gap +0.2318) and +0.1916 in the separate `gcn_S` rerun inside the MLP-head experiment (overall gap +0.3400). The adapted `mlphead_S` arm is a distinct model: its GSE147740 contribution is +0.0842 years and its overall gap versus `mlp_S` is +0.1970. These comparisons identify sensitive parts of each result without treating GCN fits from different runs as paired or omitting that cohort. GSE147740's individual appearances have mixed signs even when its seed-aggregated signs agree.", "",
        "In E1, the largest contributor to the cold outside gate's +0.0686-year deficit is GSE112696: six scored samples aged 22–27, one appearance, +0.0274 years of contribution. Other prominent contributors span different ages, so the tables do not support a single age-range explanation. The warm within-S gate's −0.0197-year gap against the original cold MLP reverses direction between fold seeds; its separate −0.0399-year gap against continued MLP training is negative in all three seeds, with eight of fifteen units tied. These are descriptive observations, not evidence of a reliable graph gain.", "",
        "## Target and repeated appearances", "",
        "For unit u with C_u scoring cohorts, d_uc is candidate MAE minus reference MAE within cohort c. The reported gap is D = (1/15) Σ_u [(1/C_u) Σ_c d_uc]. The contribution of cohort c is K_c = Σ_{u containing c} d_uc/(15 C_u), and Σ_c K_c = D. A cohort's conditional weighted gap is K_c / Σ_{u containing c} 1/(15 C_u). Positive gaps mean worse predictions from the candidate.", "",
        "Each run has 38 scoring cohorts, 7,002 distinct scored SampleIDs and 14,799 sample appearances per arm. Cohorts repeat across fitted units; a scoring unit has between one and nine cohorts. Appearance counts and seed signs are descriptive, not independent replications. Age summaries use distinct scored SampleIDs within each cohort, read only from predictions. No cohort is removed or downweighted beyond the original target.", "",
        "## Within-run gaps (years)", "",
        "The SD is across the three fold-seed means, not an uncertainty interval.", "",
        "| Run | Candidate − reference | Overall | Seed 0 | Seed 1 | Seed 2 | Seed SD |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    selected = summary[(summary.comparison_kind.isin(["versus_cold_MLP", "versus_continued_MLP"])) &
                       (~summary.arm.str.contains("rewired|empty"))]
    for r in selected.itertuples():
        lines.append(f"| {SHORT[r.run]} | {r.comparison} | {r.difference_years:+.4f} | {r.seed0_difference_years:+.4f} | {r.seed1_difference_years:+.4f} | {r.seed2_difference_years:+.4f} | {r.fold_seed_mean_sd:.4f} |")
    lines += ["", "## Cohorts contributing most", "",
              "For each comparison: three largest positive contributions and two largest negative contributions. Δ is the cohort's conditional weighted MAE difference; K is its contribution to the overall mean-of-unit gap. Seed signs list the conditional gap in seeds 0/1/2; · means the cohort was not scored in that seed. Ages are median [minimum, maximum]. These are error locations, not evidence about biological or technical causes.", ""]
    focus = [(RUNS[0], "gcn_S", "mlp_S"), (RUNS[1], "gcn_S", "mlp_S"),
             (RUNS[1], "mlphead_S", "mlp_S"), (RUNS[2], "gate_out_S", "mlp_S"),
             (RUNS[2], "gate_in_S_warm", "mlp_S_warm")]
    for run, arm, ref in focus:
        d = drivers[(drivers.run == run) & (drivers.arm == arm) & (drivers.reference == ref)]
        s = summary[(summary.run == run) & (summary.arm == arm) & (summary.reference == ref)].iloc[0]
        chosen = pd.concat([d.nlargest(3, "contribution_years"), d.nsmallest(2, "contribution_years")]).drop_duplicates("cohort")
        lines += [f"### {SHORT[run]}: {arm} − {ref}", "",
                  f"Overall {s.difference_years:+.4f} years; gross positive contributions {s.gross_positive_contribution:+.4f}, gross negative contributions {s.gross_negative_contribution:+.4f}. The three largest positive contributors account for {s.top3_fraction_of_gross_positive:.1%} of the positive total (not of the net gap).", "",
                  "| Cohort | Unique n | Ages | Appearances (worse/better/tied) | Seed signs | Δ years | K years |",
                  "|---|---:|---|---:|---|---:|---:|"]
        for r in chosen.itertuples():
            vals = [getattr(r, f"seed{i}_weighted_difference_years") for i in (0, 1, 2)]
            ss = "/".join("·" if pd.isna(v) else "+" if v > TOL else "−" if v < -TOL else "0" for v in vals)
            lines.append(f"| {r.cohort} | {int(r.unique_scoring_samples)} | {r.age_median:g} [{r.age_min:g}, {r.age_max:g}] | {r.unit_appearances} ({r.appearances_worse}/{r.appearances_better}/{r.appearances_tied}) | {ss} | {r.weighted_difference_years:+.3f} | {r.contribution_years:+.4f} |")
        lines.append("")
    lines += ["## Provenance and interpretation limits", "",
              "The first two runs record CUDA, PyTorch 2.14.1+cu130 and commit 803b7d9c3501137afb2c48880cc3dff24cbf6b6b; their GPU model and script hash are absent from config. E1 records NVIDIA A100-SXM4-40GB, the same PyTorch version, TF32 matmul disabled, and script hash b1f23e06d2d02440349bb1b9fce0576f4e902b1258268f04a55515eee06657ac. Although E1's config commit field is unknown, its [frozen source manifest](../e1_provenance/source_manifest.json) records base commit `803b7d9c3501137afb2c48880cc3dff24cbf6b6b` and the verified frozen source/input hashes. Provenance is therefore available separately from config. These records do not establish identical execution environments or GCN optimization trajectories. Therefore no predictions, runs or same-named GCN arms were pooled or contrasted across runs.", "",
              "Warm gate comparisons use both the original cold MLP and the continued-training MLP in the CSVs; these answer different questions. Rewired and empty graph controls are included within their own runs. Cohort age patterns are descriptive composition only: the predictions contain no tissue, assay, disease or batch metadata with which to attribute causes. Repeated inner analyses remain exploratory and do not become confirmatory by accumulating appearances.", "",
              "## Files", "",
              "- `pair_summary.csv`: original mean-of-unit gaps, three seed means, descriptive sign counts and gross-contribution concentration.",
              "- `cohort_drivers.csv`: every cohort for every within-run pair, with exact target weights, contributions, repeated-appearance signs, seed signs and ages.",
              "- `cohort_seed_differences.csv`: each observed cohort/seed contrast and its contribution to that seed's mean.",
              "- `cohort_unit_differences.csv`: each paired cohort appearance, including MAE, signed error, weight and contribution.",
              "- `unit_differences.csv`: paired unit-level gaps, preserving the reported metric.",
              "- `scoring_cohort_ages.csv`: deduplicated age profiles from the predictions only.",
              "- `provenance.json`: source hashes, original configurations and validation checks.",
              "- `analyze_cohorts.py`: reproducible analysis; reads only the three named runs and writes only this directory.", ""]
    return "\n".join(lines)


def main() -> None:
    """Write descriptive tables and a note, checking all decompositions first."""
    all_s, all_d, all_seed, all_u, all_cu, all_age, meta = [], [], [], [], [], [], []
    for run in RUNS:
        s, d, seed, u, cu, age, m = analyze_run(run)
        all_s.extend(s)
        all_d.extend(d)
        all_seed.extend(seed)
        all_u.extend(u)
        all_cu.extend(cu)
        all_age.append(age)
        meta.append(m)
    summary = pd.DataFrame(all_s)
    drivers = pd.DataFrame(all_d).sort_values(["run", "comparison", "contribution_years"], ascending=[True, True, False])
    tables = {"pair_summary.csv": summary, "cohort_drivers.csv": drivers,
              "cohort_seed_differences.csv": pd.DataFrame(all_seed),
              "unit_differences.csv": pd.concat(all_u, ignore_index=True),
              "cohort_unit_differences.csv": pd.concat(all_cu, ignore_index=True),
              "scoring_cohort_ages.csv": pd.concat(all_age, ignore_index=True)}
    for filename, table in tables.items():
        table.to_csv(OUT / filename, index=False, float_format="%.12g")
    (OUT / "provenance.json").write_text(json.dumps({"analysis_sha256": sha256(Path(__file__)), "runs": meta}, indent=2) + "\n")
    (OUT / "README.md").write_text(make_note(summary, drivers, meta))
    print(summary[["run", "comparison", "difference_years", "seed0_difference_years", "seed1_difference_years", "seed2_difference_years"]].to_string(index=False))
    print(f"Validated {len(summary)} within-run comparisons; wrote {len(tables)} tables, provenance and README to {OUT}")


if __name__ == "__main__":
    main()
