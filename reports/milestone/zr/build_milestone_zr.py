"""Build the zr milestone draft from fixed, permitted aggregate sources only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCES = {}
RECORDS = []


def source(path):
    """Read one explicitly selected source, refusing closed and nonaggregate paths."""
    if path.startswith("results/third_party/") and not any(
        path.startswith(f"results/third_party/{m}/analysis/")
        for m in ("graphage_lso", "relage_lso", "graphage_seq_lso")
    ):
        raise ValueError("Only the three permitted analysis folders are readable")
    if any(x in path for x in ("train_log_", "history_", "runs_with_test_metrics", "Agent/")) or path.endswith(".log"):
        raise ValueError("Closed source")
    data = (ROOT / path).read_bytes()
    SOURCES[path] = hashlib.sha256(data).hexdigest()
    return data.decode("utf-8-sig")


def rows(path):
    """Parse a fixed aggregate CSV and retain source record numbers."""
    return [(i, r) for i, r in enumerate(csv.DictReader(source(path).splitlines()), 1)]


def cite(path, i, row):
    """Attach an exact source-record citation and retain its raw cells for review."""
    RECORDS.append({"source": path, "record": i, "cells": row})
    return f"[{path.split('/')[-1]} record {i}](../../../{path})"


def fmt(value):
    """Format a finite source number to three decimal places."""
    import math
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite reported number")
    return f"{number:.3f}"


def reading(rs):
    """Apply the fixed section-4 family rule without treating nonsignificance as equivalence."""
    if len(rs) != 3:
        raise ValueError("Expected three primary controls")
    if all(float(r["p_holm"]) < .05 and float(r["mean_diff"]) > 0 for r in rs):
        return "graph helps"
    if all(float(r["p_holm"]) < .05 and float(r["mean_diff"]) < 0 for r in rs):
        return "graph hurts"
    if all(r["equivalent"] == "True" for r in rs):
        return "no useful graph effect (within this run)"
    return "inconclusive"


def build(commit):
    """Render the report and its complete source/cell provenance in memory."""
    source("reports/plan/protocol_p1.md")
    source("docs/PROJECT.md")
    lines = [
        "# Do Graphs Help Epigenetic Clocks? Milestone results draft",
        "", "Authors: Anna Chukaeva, Taehwan (Leonardo) Kim, Zhiyun Ren.",
        "", f"Prepared by zr from repository snapshot `{commit}`. Draft for team review; Leonardo review pending. This is a results-section draft, not a submitted or approved report.",
        "", "## Research question and current answer",
        "", "We test whether graph neural networks predict age from DNA methylation more accurately than strong nongraph baselines when entire studies are held out, and whether their performance depends on the biological or co-methylation edges. Completed experiments include our GCN, PNA, GAT, GIN, GraphSAGE and typed RGCN controls (P1, P2, P7), plus published GraphAge, RelAge-GNN and graphage-seq implementations on their own data under leave-study-out evaluation (P3-P5), next to matched baselines (P6).",
        "", "The default GCN experiment supports no useful graph effect within its prespecified equivalence margin and setting. The other architecture families are inconclusive under the same family-level rule. RelAge-GNN and graphage-seq perform better with their real graphs than without edges under their tested released settings, but this does not establish that their real edges beat randomized edges, or that they beat ElasticNet. GraphAge real versus rewired gives no clear difference. These conclusions apply to the evaluated settings; they are not a general statement about graph learning or aging biology.",
        "", "## Evaluation and reading rules",
        "", "ComputAgeBench uses 7,418 training samples from 46 studies grouped into 44 cohorts after donor-overlap checks. Five outer folds hold out whole cohorts. Per fold, CpG selection (2,000 features), imputation, standardization and co-methylation graphs use inner-training rows only. Whole-cohort validation selects the epoch or baseline hyperparameter. P1 uses 10 split/model seeds; P2 and P7 architectures use 3. The real, degree-preserving rewired, Erdos-Renyi and empty graphs share model seeds within each architecture. RGCN applies controls separately to its co-methylation, same-gene and STRING relations; relation-label shuffling is secondary.",
        "", "P3-P6 use the fixed seed-0 five-fold study split of Kaggle all-organs4 (3,707 samples, 37 studies). Each published-model arm has one run per fold, with whole-study inner validation. This reused dataset is third-party-imputed, includes disease cases, and overlaps ComputAgeBench by 618 samples; it is not a healthy-only or independent external test. Dataset counts and limitations: [project guide](../../../docs/PROJECT.md), sections 4 and 7; split and model rules: [protocol](../../plan/protocol_p1.md), sections 1-6 and dated amendments in section 8.",
        "", "**Keep scales separate.** Pooled MAE weights samples equally; cohort-mean MAE weights held-out cohorts equally. Table A reports pooled MAE, averaged over seeds with SD. Tables B-C use cohort-mean differences for inference. For our GNNs, d = MAE(control) - MAE(real), so positive favors the real graph. The primary test uses two-way clustering by cohort and (seed, fold), with Holm correction across the three controls in each family. A family helps/hurts only when all three corrected tests support that direction. Otherwise all three 90% CIs must lie within +/-0.3 years to support no useful graph effect; all remaining cases are inconclusive. Three-seed families have limited power. Baseline comparisons are descriptive, without a multiplicity claim.",
        "", "For P3-P5, d = MAE(reference) - MAE(model). The study-mean 95% CI uses outer-fold-clustered uncertainty, with five clusters and four degrees of freedom. A directional reading also requires a pooled-MAE difference strictly greater than 0.35 years in the same direction. Otherwise report no clear difference, never equivalence. These comparisons are descriptive and not multiplicity-corrected. See protocol section 8, 2026-10-15 13:14 amendment. All tables round to three decimals; decisions use unrounded source values.",
        "", "## A. Our models: descriptive pooled MAE",
        "", "ComputAgeBench; all five LSO folds; years, mean +/- SD across the named seeds. Each architecture is compared with the ElasticNet from its own run. P1's baseline is repeated for context, not an independent run for every row.",
        "", "| Step / model | Seeds | Real graph | Rewired | ER | No edges | Same-run ElasticNet | Source records |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    specs = [("P1", "gcn", "gnn_pilot_p1", 10), ("P2", "pna", "gnn_pilot_p2", 3), ("P7", "gat", "gnn_pilot_p7", 3), ("P7", "gin", "gnn_pilot_p7", 3), ("P7", "sage", "gnn_pilot_p7", 3), ("P7", "rgcn", "gnn_pilot_lk_p7_rgcn", 3)]
    for step, model, run, seeds in specs:
        path = f"results/{run}/metrics_summary.csv"
        rs = {r["model"]: (i, r) for i, r in rows(path) if r["protocol"] == "lso"}
        names = [model] + [model + ("_typed_" if model == "rgcn" else "_") + arm for arm in ("rewired", "er", "empty")] + ["enet"]
        values, refs = [], []
        for name in names:
            i, r = rs[name]
            values.append(fmt(r["mae_mean"]) + " +/- " + fmt(r["mae_std"]))
            refs.append(cite(path, i, r))
        config = json.loads(source(f"results/{run}/config.json"))
        if len(config["seeds"]) != seeds:
            raise ValueError("Seed scope mismatch")
        lines.append(f"| {step} / {model.upper()} | {seeds} | " + " | ".join(values) + " | " + "; ".join(refs) + " |")
    lines += ["", "These pooled values do not substitute for the cohort-level family tests below. The real-graph models have higher pooled MAE than their same-run ElasticNet baselines in these runs; uncertainty and formal comparisons must be read on their specified scale.", "", "## B. Primary graph-control tests", "", "ComputAgeBench LSO, all 44 cohorts, seeds as Table A. Differences and intervals are cohort-mean years. Each row includes the cluster-robust 95% CI and the 90% equivalence CI; p is Holm-adjusted within architecture. The family reading is repeated for all its controls.", "", "| Model | Control | d | 95% CI | 90% CI | Holm p | Within margin? | Family reading | Source |", "|---|---|---:|---|---|---:|---|---|---|"]
    sensitivities = []
    for step, model, run, seeds in specs:
        tag = "lk_p7_rgcn" if model == "rgcn" else ("p1" if step == "P1" else "p2" if step == "P2" else "p7")
        path = f"results/paired_controls_cohort_{tag}.csv"
        allrows = rows(path)
        chosen = [(i, r) for i, r in allrows if r["subset"] == "all" and r["kind"] == "control" and r["model"] == model]
        family = reading([r for _, r in chosen])
        for i, r in chosen:
            lines.append(f"| {model.upper()} | {r['reference']} | {fmt(r['mean_diff'])} | [{fmt(r['ci95_low'])}, {fmt(r['ci95_high'])}] | [{fmt(r['ci90_low'])}, {fmt(r['ci90_high'])}] | {fmt(r['p_holm'])} | {r['equivalent']} | {family} | {cite(path, i, r)} |")
        sens = [(i, r) for i, r in allrows if r["subset"] == "without GSE147740" and r["kind"] == "control" and r["model"] == model]
        sensitivities.append(f"- {model.upper()}: {reading([r for _, r in sens])}; " + "; ".join(cite(path, i, r) for i, r in sens) + ".")
    lines += ["", "P1 supports equivalence only for this default GCN, selected features, graph construction, dataset and LSO design. No other architecture family meets the full equivalence rule. RGCN's relation-shuffled arm is secondary and does not establish that relation labels carry no information.", "", "### Sensitivity: omit GSE147740", "", "The following secondary readings use 43 cohorts, with the same seed counts as the primary analysis. They do not replace or change any all-cohort conclusion:", ""] + sensitivities
    lines += ["", "## C. GCN graph-construction sweep", "", "ComputAgeBench LSO, 10 seeds and five folds per cell. P1 (threshold 0.45, partner cap 10) is the existing reference, not a rerun. Each cell compares real GCN against its own controls. The cap applies before symmetrization, so it is not a strict maximum final degree. No multiplicity correction is made across sweep cells. The sweep design was recorded before its runs but remained pending Leonardo review in the protocol snapshot.", "", "| Threshold / cap | Cohorts | Control | d (cohort-mean years) | 90% CI | Holm p | Cell reading | Source |", "|---|---|---|---:|---|---:|---|---|"]
    path = "results/sweep_lk_p7_sweep.csv"
    for i, r in rows(path):
        if r["reference"] == "enet":
            continue
        lines.append(f"| {r['threshold']} / {r['cap']} | {r['subset']} | {r['reference']} | {fmt(r['mean_diff'])} | [{fmt(r['ci90_low'])}, {fmt(r['ci90_high'])}] | {fmt(r['p_holm'])} | {r['reading_subset']} | {cite(path, i, r)} |")
    lines += ["", "The sparse (0.45, 3) and dense (0.45, 30) cells are inconclusive. The strong-correlation (0.8, 10) cell meets equivalence in the primary analysis at the edge of the margin: its no-edge 90% lower bound is -0.299531 years, near -0.3. That cell is inconclusive without GSE147740. The dense cell has one significant rewired comparison, but the family does not meet the rule that all controls agree. The sweep therefore cannot establish that P1's equivalence conclusion holds across the tested graph constructions. See protocol section 8, 2026-10-24 00:33, 06:46 and 12:08.", "", "## D. Published models under LSO and matched baselines", "", "Kaggle all-organs4, 3,707 samples and 37 studies; fixed seed-0 five-fold LSO; one run per published-model arm/fold. Values below are pooled MAE in years, with no across-seed SD. They must not be compared numerically with Table A as if the datasets and splits were the same.", "", "| Step / model | Pooled MAE | Finished folds | Source |", "|---|---:|---:|---|"]
    for step, folder in [("P3", "graphage_lso"), ("P4", "relage_lso"), ("P5", "graphage_seq_lso")]:
        path = f"results/third_party/{folder}/analysis/metrics.csv"
        for i, r in rows(path):
            if not r["model"].startswith(("GraphAge", "RelAge", "graphage-seq")):
                continue
            lines.append(f"| {step} / {r['model']} | {fmt(r['mae'])} | {r['n_folds']} | {cite(path, i, r)} |")
    path = "results/graphage_lso_baselines/metrics.csv"
    for i, r in rows(path):
        lines.append(f"| P6 / {r['model']} (fit seed {r['seed']}) | {fmt(r['mae'])} | {r['n_folds']} | {cite(path, i, r)} |")
    lines += ["", "P6's ordinary ElasticNet and LightGBM use the matched inner-training/validation rows. The separately labeled outer-training refit ElasticNet uses inner cross-validation and refits on outer-training rows; it is not the same fitting regime. MLP fit seeds 0-2 share one outer split; seed -1 denotes the prediction ensemble, not another fit or outer split.", "", "### Fixed-rule paired comparisons", "", "Same Kaggle scope as above. Positive d favors the named model. Pooled d and study-mean d are separate scales. CI is for the study-mean d, clustered by outer fold. Every available comparison fixed in the protocol is included, without ranking or choosing the best control.", "", "| Model | Reference | Folds / samples | Pooled d (years) | Study-mean d (years) | Study-mean 95% CI | Fixed-rule reading | Source |", "|---|---|---|---:|---:|---|---|---|"]
    for folder in ("graphage_lso", "relage_lso", "graphage_seq_lso"):
        path = f"results/third_party/{folder}/analysis/paired.csv"
        for i, r in rows(path):
            ref = cite(path, i, r)
            if not r["mean_diff"]:
                lines.append(f"| {r['model']} | {r['reference']} | {r['n_folds']} / {r['n_samples']} | unavailable | unavailable | unavailable | {r['reading']} | {ref} |")
                continue
            d, pooled = float(r["mean_diff"]), float(r["pooled_diff"])
            expected = "model better" if float(r["ci95_low"]) > 0 and pooled > .35 else "model worse" if float(r["ci95_high"]) < 0 and pooled < -.35 else "no clear difference"
            if expected != r["reading"]:
                raise ValueError("Published comparison reading differs from protocol")
            lines.append(f"| {r['model']} | {r['reference']} | {r['n_folds']} / {r['n_samples']} | {fmt(pooled)} | {fmt(d)} | [{fmt(r['ci95_low'])}, {fmt(r['ci95_high'])}] | {expected} | {ref} |")
    lines += ["", "GraphAge's no-edge arm has no finished run under the fixed stall rules, so the absent comparison is not evidence that edges help. RelAge-GNN and graphage-seq real-versus-empty comparisons support their real arms under the tested model/training settings. Randomized-edge controls for those two models are not established by these comparisons. Real-versus-ElasticNet reads no clear difference for GraphAge and RelAge-GNN; graphage-seq reads model worse. The graphage-seq pooled deficit versus ElasticNet is only just above the fixed 0.35-year gate; use the unrounded source. None of these one-run comparisons supports equivalence. P4's training-start/stall/selection amendments and the capped-run limitations remain part of the protocol; these are implementations under documented settings, not claims to reproduce an identical original environment.", "", "## Figures for the report", "", "All figures below already exist; this draft links them without regenerating or changing results."]
    figs = [("fig_pipeline_zr.png", "Pipeline: inner-training feature selection and graph construction, whole-cohort validation, and held-out LSO evaluation."), ("fig_graph_controls_cohort_p1.png", "P1 primary cohort-level graph-control comparisons, 10 seeds; distinguish equivalence CIs from significance CIs."), ("fig_graph_controls_cohort_p2.png", "P2 PNA controls, 3 seeds; inconclusive family reading."), ("fig_graph_controls_cohort_p7.png", "P7 GAT, GIN and GraphSAGE controls, 3 seeds per architecture; families read separately."), ("fig_graph_controls_cohort_lk_p7_rgcn.png", "Typed RGCN controls, 3 seeds; relation-shuffled secondary control is separate from the primary family."), ("fig_sweep_lk_p7_sweep.png", "GCN construction sweep with P1 reference; exploratory across cells and pending design review."), ("fig_subsets_zr_age_group.png", "Age-group pooled MAE per seed averaged over seeds for the five architectures in the subgroup source tables; descriptive, no uncertainty or significance claim."), ("fig_subsets_zr_platform.png", "Platform subgroup errors, same scope and metric as the age plot."), ("fig_subsets_zr_celltype.png", "Cell-type subgroup errors, same scope and metric; no RGCN panel in these inputs.")]
    for name, caption in figs:
        path = f"figures/{name}"
        if not (ROOT / path).is_file():
            raise ValueError(f"Missing figure {name}")
        SOURCES[path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        lines += ["", f"![{caption}](../../../{path})", "", caption]
    lines += ["", "Subgroup captions, input scope and reproducibility details: [zr captions](../../../figures/captions_subsets_zr.md). These subgroup means do not supply per-seed uncertainty or participant counts, so they cannot establish a subgroup-specific effect.", "", "## Limitations, remaining work and review", "", "The evaluated GNNs use default settings rather than a matched tuning budget, so the results do not settle the best attainable performance of each model class. Matched tuning and edge-type ablations remain outstanding. P8 model-head experiments, P9 benchmark AA1/AA2 and explanations, and optional P10 robustness runs are not completed evidence in this draft. Existing within-study reproductions are distinct from these LSO results and were not read for this task.", "", "Before submission, Leonardo should review the result wording, the pending sweep design, the limited P3-P5 fold-cluster uncertainty and cap-related limitations, and the balance of main-text versus appendix tables. The team must confirm the course submission format and assemble the rest of the report. This draft is not a substitute for that review. No new experiment, model selection, protocol change or shared-Drive write was performed.", "", "## Reproduction and provenance", "", "Run `py -3.11 -B reports/milestone/zr/build_milestone_zr.py --check` from the repository root to recompute the draft and validate the saved snapshot. Initial generation refuses to overwrite existing report/audit files. `sources_zr.json` contains SHA-256 source hashes and exact 1-based CSV data-record citations (header excluded). The builder reads fixed aggregate paths only, never predictions, per-epoch logs, watcher logs, weights or authors' code. No ripgrep runtime dependency is needed for this draft builder.", ""]
    report = "\n".join(lines)
    audit = {"source_commit": commit, "sources_sha256": SOURCES, "csv_records": RECORDS, "report_sha256": hashlib.sha256(report.encode()).hexdigest()}
    return report, json.dumps(audit, indent=2, ensure_ascii=True) + "\n"


def main():
    """Generate once or validate the existing draft without writing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report_path, audit_path = OUT / "results_draft_zr.md", OUT / "sources_zr.json"
    if args.check:
        commit = json.loads(audit_path.read_text(encoding="utf-8"))["source_commit"]
    else:
        if report_path.exists() or audit_path.exists():
            raise FileExistsError("Refusing existing milestone outputs")
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    report, audit = build(commit)
    if args.check:
        assert report_path.read_text(encoding="utf-8") == report, "Report differs"
        assert audit_path.read_text(encoding="utf-8") == audit, "Sources or citations differ"
        print(f"Verified {len(SOURCES)} source hashes and {len(RECORDS)} cited CSV records; draft matches.")
    else:
        report_path.write_text(report, encoding="utf-8", newline="\n")
        audit_path.write_text(audit, encoding="utf-8", newline="\n")
        print(f"Created milestone draft: {len(SOURCES)} sources; {len(RECORDS)} CSV records.")


if __name__ == "__main__":
    main()
