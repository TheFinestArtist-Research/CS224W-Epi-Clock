"""Build the zr results catalog from a strict allowlist of aggregate inputs.

Uses only the Python standard library; never imports training/third-party code.
Run: python -B src/build_results_index_zr.py
Check after generation: python -B src/build_results_index_zr.py --check
The --check mode validates the existing snapshot without writing any files.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
INDEX = "results/INDEX_zr.md"
CATALOG = "results/index_audit_zr/catalog_zr.json"
REPORT = "results/index_audit_zr/verification_zr.json"
CLOSED = ("train_log_*.csv", "history_*.json", "*.log")
LSO = ("graphage_lso", "relage_lso", "graphage_seq_lso")
ANCHORS = {"enet", "mlp", "gcn", "genet", "lgbm", "pna", "gat", "gin", "sage", "rgcn", "gcn_prior", "genet_prior", "senet"}
SUPPORT = {
    "explain_zr_enrichment": ("P9 precursor / exploratory explanation extension", "src/explain_enrichment_zr.py",
        "Cached final-fit GCN real/rewired/empty attributions; seeds 0-2; per-seed and aggregate top-N sweep and ranking stability. Not LSO performance; historical attribution checkpoint identity unverified.", "enrichment_zr.csv"),
    "cell_composition": ("exploratory inputs", "src/cell_composition.py",
        "Blood-cell reference coverage and composition checks; not a new clock run.", "coverage.csv"),
    "clock_consistency": ("exploratory analysis", "src/clock_consistency.py",
        "Out-of-fold clock agreement for duplicate/replicate pairs; pair metrics differ from full-cohort MAE.", "summary.csv"),
    "cpg": ("P0 frozen input", "src/build_common_cpgs.py",
        "Common-CpG presence/missingness; no predictive MAE.", "presence_curve.csv"),
    "explain": ("P9 precursor / exploratory", "src/explain.py",
        "Existing seed-averaged gene ranking, top-N enrichment; not completion of the pending P9 control/sweep task.", "gene_enrichment.csv"),
    "input_ideas": ("exploratory analysis", "src/compare_inputs.py",
        "Input-idea comparisons across named saved runs; no settings selected by this index.", "comparisons.csv"),
    "meta": ("P0 frozen input", "src/meta_summary.py",
        "ComputAgeBench training/benchmark inventory; counts are not predictive errors.", "overview.csv"),
    "probe_reliability": ("exploratory inputs", "src/probe_reliability.py",
        "Per-probe reliability resource coverage; includes team-internal CC BY-NC-derived inputs.", "coverage.csv"),
    "qc": ("P0 frozen input", "src/find_duplicates.py",
        "Duplicate-person links and cohort grouping shared across models; no predictive MAE.", "duplicate_links.csv"),
    "solver_check": ("exploratory solver validation", "src/validate_enet_gpu.py",
        "Historical GPU ElasticNet validation/profile text artifacts; no aggregate CSV, no numbers transcribed.", None),
    "splits": ("P0 frozen input", "src/baseline_elasticnet.py + src/extend_folds.py",
        "Fixed sample-level outer fold assignments; not one independent observation per seed.", "outer_folds.csv"),
    "subsets_zr": ("P1/P2/P7 descriptive figures", "src/plot_subsets_zr.py + src/verify_subsets_zr.py",
        "Audit of subgroup pooled MAE per seed, averaged across seeds; repeated baselines are panel-specific.", "plotted_values_zr.csv"),
    "subsets_zr_p9": ("P9 subset tables (descriptive, exploratory)", "src/subset_tables_zr.py",
        "P1/P2/P7 and P7 RGCN LSO pilots; real graph vs each control and vs in-run ElasticNet per age group, platform and cell type; cohort-mean MAE differences with two-way cluster 95% CIs (none below 5 cohorts); uncorrected, no reading rule.", "subset_pairs_zr.csv"),
    "explain_zr_p9": ("P9 explanations (descriptive, exploratory)", "src/explain_p9_zr.py",
        "gnn_final_zr_p9 bundles (zr RTX 4070), seeds 0-2, 256 validation rows per seed: graph reliance, GNNExplainer-style edge mask with top-10% vs random-10% fidelity (not RGCN), integrated-gradient CpG overlap with the real-graph model and |ElasticNet coef|; no reading rule.", "reliance_zr.csv"),
    "enrichment_zr_p9": ("P9 GenAge/CellAge enrichment (descriptive, exploratory)", "src/enrichment_p9_zr.py",
        "Integrated-gradient (GNN) and |coef| (ElasticNet) gene rankings of explain_zr_p9, per seed, top 25-500 genes; one-sided hypergeometric, BH over all rows; real vs control hit differences; no reading rule.", "enrichment_zr.csv"),
    "index_audit_zr": ("catalog support", "src/build_results_index_zr.py",
        "Source hashes, exact numeric citations and catalog validation for this index; no experiment.", None),
}

# These branch additions need directory coverage, not a new scientific summary. Exact
# paths keep unknown experiments subject to the explicit-classification check below.
AC_NAVIGATION = {
    "results/bipartite_gates_ac_argon_codex_e1_20261108": "src/bipartite_gates_ac.py",
    "results/complementary_graph_context_ac_codex_e10_20261108": "src/complementary_graph_context_ac.py",
    "results/composition_interaction_ac_codex_e11_20261108": "src/composition_interaction_ac.py",
    "results/cpg_redundancy_ac": "src/cpg_redundancy_ac.py",
    "results/cpg_robustness_ac": "src/cpg_robustness_ac.py",
    "results/edge_denoise_ac": "src/edge_denoise_ac.py",
    "results/edge_info_ac": "src/edge_info_ac.py",
    "results/enet_support_ac": "src/enet_support_ac.py",
    "results/gcn_subset_controls_ac_argon_codex_e3_20261108": "src/gcn_subset_controls_ac.py",
    "results/gnn_pilot_ac_p1": "src/train_gnn.py",
    "results/gnn_pilot_ac_p1_s012": "src/train_gnn.py",
    "results/gnn_support_ac": "src/gnn_support_ac.py",
    "results/graph_interaction_context_ac_codex_e8_20261108": "src/graph_interaction_context_ac.py",
    "results/input_denoise_context_ac_codex_e13_20261108": "src/input_denoise_context_ac.py",
    "results/linear_opt_check_codex_ac_argon_codex_e5_20261108": "src/linear_opt_check_codex_ac.py",
    "results/masked_probe_budget_context_ac_codex_e16_full_20261108": "src/masked_probe_budget_context_ac.py",
    "results/neighbor_resid_ac": "src/neighbor_resid_ac.py",
    "results/outside_pc_context_ac_argon_codex_e4_20261108": "src/outside_pc_context_ac.py",
    "results/residual_graph_ac": "src/residual_graph_ac.py",
    "results/sample_retrieval_context_ac_codex_e14_20261108": "src/sample_retrieval_context_ac.py",
    "results/selection_metric_ac_argon_codex_e2_20261108": "src/selection_metric_ac.py",
    "results/string_graph_context_ac_codex_e12_20261108": "src/string_graph_context_ac.py",
    "results/within_between_ac": "src/within_between_ac.py",
    "results/within_graph_context_ac_codex_e9_20261108": "src/within_graph_context_ac.py",
}

# lk branch additions merged on 2026-12-10, also navigation only. A folder matches its key or
# any subfolder of it (the push smoke runs and the win-check analysis tables are nested).
LK_NAVIGATION = {
    "results/dev_lk_push": "src/push_queue.py + src/train_gnn.py (S0 smoke runs, time and memory only)",
    "results/p8_kaggle_lk": "src/p8_kaggle_lk.py + src/analyze_p8_kaggle_lk.py (P8 substitute)",
    "results/win_checks_lk_enet": "src/win_checks_enet_lk.py",
    "results/win_checks_lk_fit": "src/win_checks_fit_lk.py + src/win_checks_read_lk.py",
    "results/win_checks_lk_refnorm": "src/win_checks_refnorm_lk.py",
    "results/win_checks_lk_saved": "src/win_checks_saved_lk.py",
}
# zr runs indexed by navigation only (their reports hold the numbers).
# zr navigation folders: folder -> (generator, evaluation scope).
ZR_NAVIGATION = {
    "results/ri_kaggle_lso_zr": (
        "scripts/ri_kaggle_lso_zr.py + scripts/analyze_ri_kaggle_lso_zr.py "
        "(RI Kaggle comparison, exploratory; reports/diagnostics/ri_kaggle_lso_zr_20261210.md)",
        "Kaggle LSO rows of P3-P6; rules in plan_ri_vs_published_gnn_zr_20261210.md section 12. "),
    "results/ri_kaggle_loso_zr": (
        "scripts/ri_kaggle_loso_zr.py (Kaggle leave-one-study-out secondary; "
        "reports/diagnostics/ri_cab_lso_zr_20261210.md)",
        "Kaggle leave-one-study-out, 37 study folds; rules in plan_ri_confirm_cab_zr_20261210.md section 7. "),
    "results/ri_cab_lso_zr": (
        "scripts/ri_cab_lso_zr.py + scripts/analyze_ri_cab_lso_zr.py "
        "(ComputAgeBench confirmation; reports/diagnostics/ri_cab_lso_zr_20261210.md)",
        "ComputAgeBench LSO, outer folds lso_s0-lso_s9; rules in plan_ri_confirm_cab_zr_20261210.md. "),
    "results/elasticnet_zr_s2_9": (
        "src/baseline_elasticnet.py --protocols lso --seeds 2 3 4 5 6 7 8 9 --out-tag _zr_s2_9 "
        "--x-device cpu (comparator of the ComputAgeBench confirmation)",
        "Main ElasticNet on ComputAgeBench LSO, seeds 2-9 (seed 2 is a rerun check); "
        "plan_ri_confirm_cab_zr_20261210.md. "),
}


def lk_navigation(folder: str) -> str | None:
    """Return the generator of an lk navigation folder (or a subfolder of one), else None."""
    for key, script in LK_NAVIGATION.items():
        if folder == key or folder.startswith(key + "/"):
            return script
    return None


def git(*args: str) -> str:
    """Run a read-only Git command in the fixed repository root."""
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def allowed(relative: str) -> bool:
    """Permit aggregates only; reject traversal, closed logs and restricted third-party files."""
    path = PurePosixPath(relative.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != "results":
        return False
    if any(fnmatch.fnmatch(path.name, pattern) for pattern in CLOSED):
        return False
    if any(p in {"runs_with_test_metrics", "Agent"} for p in path.parts):
        return False
    if len(path.parts) > 1 and path.parts[1] == "third_party":
        if fnmatch.fnmatch(path.name, "summary_*.json") or fnmatch.fnmatch(path.name, "stalled_*.json"):
            return True
        return len(path.parts) == 5 and path.parts[2] in LSO and path.parts[3] == "analysis" and path.suffix == ".csv"
    return True


def inventory() -> tuple[list[str], list[str]]:
    """Inventory from repo root with exclusions, never enumerating closed filenames."""
    exclusions = ["-g", "!**/train_log_*.csv", "-g", "!**/history_*.json",
                  "-g", "!**/q_*.log", "-g", "!**/*.log"]
    groups = [
        ["-g", "results/**", "-g", "!results/third_party/**"],
        ["-g", "results/third_party/**/summary_*.json",
         "-g", "results/third_party/**/stalled_*.json",
         *[v for model in LSO for v in ("-g", f"results/third_party/{model}/analysis/*.csv")]],
    ]
    files = set()
    for group in groups:
        output = subprocess.check_output(["rg", "--files", *group, *exclusions], cwd=ROOT, text=True)
        files.update(p.replace("\\", "/") for p in output.splitlines())
    if not all(allowed(p) for p in files):
        raise ValueError("Inventory includes a disallowed path")
    # Tree-only queries obtain folder names, not filenames or contents of closed files.
    folders = {f"results/{p}" for p in git("ls-tree", "-d", "--name-only", "HEAD:results").splitlines()}
    folders.update(f"results/third_party/{p}" for p in
                   git("ls-tree", "-d", "--name-only", "HEAD:results/third_party").splitlines())
    for path in files:
        parent = PurePosixPath(path).parent
        while str(parent) not in {".", "results"}:
            folders.add(str(parent))
            parent = parent.parent
    # Tree-only as well: the P10 analysis folders next to each LSO run's analysis/ (names only).
    for model in LSO:
        folders.update(f"results/third_party/{model}/{p}" for p in
                       git("ls-tree", "-d", "--name-only", f"HEAD:results/third_party/{model}").splitlines())
    folders.add("results/index_audit_zr")
    return sorted(files), sorted(folders)


class Sources:
    """Load whitelisted sources and retain their hashes and record-level numeric citations."""

    def __init__(self):
        """Start an empty source cache and claim ledger."""
        self.data = {}
        self.hashes = {}
        self.claims = []

    def read(self, path: str):
        """Read a CSV or JSON aggregate only after checking its complete path."""
        if not allowed(path):
            raise ValueError(f"Disallowed source: {path}")
        if path not in self.data:
            full = ROOT / path
            raw = full.read_bytes()
            self.hashes[path] = hashlib.sha256(raw).hexdigest()
            if full.suffix == ".csv":
                with full.open(encoding="utf-8-sig", newline="") as stream:
                    self.data[path] = list(csv.DictReader(stream))
            elif full.suffix == ".json":
                self.data[path] = json.loads(raw.decode("utf-8-sig"))
            else:
                raise ValueError(f"Not an aggregate CSV/JSON: {path}")
        return self.data[path]

    def number(self, path: str, row: int, field: str, places=3) -> str:
        """Format a finite CSV number and keep its exact raw cell for independent checking."""
        raw = self.read(path)[row][field]
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite headline: {path}, record {row}, {field}")
        shown = f"{value:.{places}f}"
        self.claims.append({"kind": "cell", "source": path, "record": row,
                            "field": field, "raw": raw, "display": shown})
        return shown

    def count(self, path: str) -> str:
        """Count CSV data records without interpreting them as participants or independent units."""
        value = len(self.read(path))
        self.claims.append({"kind": "count", "source": path, "value": value, "display": str(value)})
        return str(value)


def link(path: str, text: str | None = None) -> str:
    """Create a repository-relative link from the index in results/."""
    return f"[{text or PurePosixPath(path).name}]({path.removeprefix('results/')})"


def phase(folder: str) -> str:
    """Classify fixed experiment folders explicitly rather than treating every pilot as confirmatory."""
    if folder in {"gnn_pilot_p1", "gnn_pilot_p1_linear"}:
        return "P1"
    if folder == "gnn_pilot_p2":
        return "P2"
    if folder == "gnn_pilot_p7" or folder.startswith("gnn_pilot_lk_p7_"):
        return "P7"
    return "smoke only" if folder == "gnn_pilot_zr_smoke" else "pilot / exploratory"


def csv_headline(sources: Sources, path: str, anchors=True, field="mae_mean") -> str:
    """Report preselected named models, never select the smallest test error or a tuned winner."""
    rows = sources.read(path)
    chosen = [(i, r) for i, r in enumerate(rows)
              if (not anchors or r.get("model", "").split("@")[0] in ANCHORS) and r.get("protocol", "lso") == "lso" and not r.get("model", "").endswith("_best_fixed")]
    if not chosen:
        return f"{sources.count(path)} aggregate records; see {link(path)} (no fixed anchor-model headline)."
    pieces = []
    for i, row in chosen:
        value = sources.number(path, i, field)
        std_field = field.replace("_mean", "_std")
        std = row.get(std_field, "")
        if std and math.isfinite(float(std)):
            value += " +/- " + sources.number(path, i, std_field)
        pieces.append(f"{row.get('model', 'ElasticNet')} {value}")
    return "; ".join(pieces) + f" years (LSO pooled MAE; mean +/- SD when supplied). {link(path)}"


def row_count(sources: Sources, path: str) -> str:
    """Use an explicitly labeled record count for supporting tables with no universal error scale."""
    return f"{sources.count(path)} table records, not an MAE. {link(path)}"


def entry(folder: str, files: list[str], sources: Sources) -> dict:
    """Build one directory entry with explicit scope, generator and source-backed headline."""
    name = folder.split("/")[-1]
    result = {"folder": folder, "step": "", "generator": "", "scope": "", "headline": "", "evidence": []}
    def set_fields(step, generator, scope, headline):
        """Fill the human-readable fields while retaining one directory key."""
        result.update(step=step, generator=generator, scope=scope, headline=headline)
        return result

    if folder in AC_NAVIGATION:
        return set_fields("ac result navigation", AC_NAVIGATION[folder],
            "Evaluation scope is recorded in the original configuration and reports. "
            "This catalog adds navigation only and does not reclassify the experiment.",
            "Metadata-only entry; no new MAE or numeric claim transcribed.")

    zr_key = next((k for k in ZR_NAVIGATION if folder == k or folder.startswith(k + "/")), None)
    if zr_key is not None:
        generator, scope = ZR_NAVIGATION[zr_key]
        return set_fields("zr result navigation (exploratory)", generator,
            scope + "This catalog adds navigation only.",
            "Metadata-only entry; no new MAE or numeric claim transcribed.")

    if lk_navigation(folder) is not None:
        return set_fields("lk result navigation", lk_navigation(folder),
            "Evaluation scope is recorded in the original configuration, protocol entry and log. "
            "This catalog adds navigation only and does not reclassify the experiment.",
            "Metadata-only entry; no new MAE or numeric claim transcribed.")

    if folder == "results/third_party":
        return set_fields("P3/P4/P5 + reproduction metadata", "Leonardo's third_party/ runners",
            "Parent only; child folders listed separately. No authors' code was executed.",
            "Restricted catalog: only permitted summaries, stalled records and LSO analysis tables were inventoried.")
    if folder.startswith("results/third_party/"):
        parts = folder.split("/")
        model = parts[2]
        if model == "file_orders":
            return set_fields("reproduction metadata", "third_party/recover_file_orders.py",
                "Historical input-file ordering; restricted files not opened.", "No permitted aggregate CSV headline.")
        if model in {"graphage", "graphage_seq"}:
            return set_fields("within-study reproduction; not LSO", f"third_party/run_{model}.py",
                "Authors' within-study split. Never use these outputs to make LSO decisions.",
                "Summary/stalled JSON names only were inventoried; no within-study metric transcribed.")
        if model not in LSO:
            raise ValueError(f"Unclassified third-party directory: {folder}")
        step = {"graphage_lso": "P3", "relage_lso": "P4", "graphage_seq_lso": "P5"}[model]
        runner = {"graphage_lso": "run_graphage.py", "relage_lso": "run_relage.py",
                  "graphage_seq_lso": "run_graphage_seq_lso.py"}[model]
        if len(parts) == 3:
            return set_fields(step, f"third_party/{runner}",
                "Kaggle all-organs4 LSO; one run per arm/fold, fixed five-fold split; inner-study validation only.",
                f"See {link(folder + '/analysis/metrics.csv', 'permitted pooled metrics')} and the separate analysis entry; stalled arms are not equivalence.")
        if parts[3:] in (["analysis_cap200"], ["analysis_p10"]):
            return set_fields(step + " P10 sensitivity analysis (navigation only)", "src/analyze_third_party_lso.py",
                "P10 versions of the LSO analysis tables (protocol_p1.md section 8, 2026-10-31 08:53 entry); "
                "a sensitivity analysis next to the original analysis/ folder. Not opened by this catalog.",
                "Metadata-only entry; no new MAE or numeric claim transcribed.")
        if parts[3:] != ["analysis"]:
            raise ValueError(f"Unclassified analysis directory: {folder}")
        metrics = folder + "/metrics.csv"
        data = sources.read(metrics)
        prefixes = {"graphage_lso": "GraphAge (", "relage_lso": "RelAge-GNN (",
                    "graphage_seq_lso": "graphage-seq ("}
        pieces = [r["model"] + " " + sources.number(metrics, i, "mae")
                  for i, r in enumerate(data) if r["model"].startswith(prefixes[model])]
        return set_fields(step + " analysis", "src/analyze_third_party_lso.py",
            "Kaggle LSO; pooled MAE of concatenated held-out predictions, one run per arm/fold; not a seed mean. "
            "See paired.csv for fixed-rule study-mean comparisons and fold coverage.",
            "; ".join(pieces) + " years (pooled MAE). " + link(metrics))

    if name.startswith("gnn_"):
        config_path = folder + "/config.json"
        cfg = sources.read(config_path)
        seed_text = ",".join(map(str, cfg["seeds"]))
        model_text = ", ".join(cfg["models"])
        if name.startswith("gnn_final"):
            scope = f"ComputAgeBench final training/validation fits; seeds [{seed_text}]; models: {model_text}. "
            scope += "Saved models/benchmark predictions, not outer-CV test results; CLI folds/protocols are not a final-fit evaluation."
            return set_fields("pilot / final-fit precursor", "src/train_gnn.py --final", scope,
                              row_count(sources, folder + "/fits.csv"))
        scope = (f"ComputAgeBench; protocols {','.join(cfg['protocols'])}; seeds [{seed_text}]; "
                 f"outer folds [{','.join(map(str, cfg['folds']))}]; k={cfg['k']}; "
                 f"corr threshold={cfg['threshold']}, partner cap={cfg['max_degree']}; "
                 f"sample_norm={cfg.get('sample_norm', 'none')}; models: {model_text}.")
        if any("rgcn" in model for model in cfg["models"]):
            scope += " RGCN uses typed co-methylation, same-gene and STRING relations."
        if any("prior" in model for model in cfg["models"]):
            scope += " Prior arms use same-gene/STRING graphs; correlation thresholds describe co-methylation arms."
        if name == "gnn_pilot_zr_smoke":
            return set_fields("smoke only", "src/train_gnn.py", scope,
                "Execution check only; three-epoch results are not research evidence. No smoke MAE copied (user instruction).")
        source = folder + "/metrics_summary.csv"
        if "tune_" in name:
            return set_fields("pilot / exploratory tuning", "src/train_gnn.py + src/select_configs.py",
                scope + " Headline includes nested per-fold validation tuning and the untuned baseline only; the global mean-validation best_fixed reference is not shown.",
                csv_headline(sources, folder + "/tuned_metrics_summary.csv", anchors=False))
        return set_fields(phase(name), "src/train_gnn.py", scope, csv_headline(sources, source))

    if name == "elasticnet":
        cfg = sources.read(folder + "/config.json")
        return set_fields("pilot baseline / P0 precursor", "src/baseline_elasticnet.py",
            f"ComputAgeBench original ElasticNet baseline; seeds {cfg['seeds']}; random and LSO. "
            "Distinct from same-run train_gnn ElasticNet and the Kaggle P6/refit versions.",
            csv_headline(sources, folder + "/metrics_summary.csv", anchors=False))
    if name == "graphage_lso_baselines":
        path = folder + "/metrics.csv"
        rows = sources.read(path)
        pieces = [f"{r['model']} [fit seed {r['seed']}] {sources.number(path, i, 'mae')}"
                  for i, r in enumerate(rows)]
        return set_fields("P6", "src/baselines_graphage_lso.py",
            "Kaggle all-organs4; fixed seed-0 outer split, five held-out study folds. "
            "MLP fit seeds 0-2; seed -1 denotes their prediction ensemble. P6 ElasticNet and outer-train refit are named separately.",
            "; ".join(pieces) + " years (pooled MAE, not SD across outer-split seeds). " + link(path))
    if name == "graphage_split":
        path = folder + "/metrics_cv_summary.csv"
        seed_rows = sources.read(folder + "/metrics_cv.csv")
        seed_scope = "; ".join(model + " split seeds [" + ",".join(sorted({r["seed"] for r in seed_rows
            if r["model"] == model and r["protocol"] == "lso"})) + "]"
            for model in sorted({r["model"] for r in seed_rows if r["protocol"] == "lso"}))
        return set_fields("pilot / earlier Kaggle baseline", "src/baselines_graphage_split.py",
            "Kaggle within-study and LSO baselines; headline is LSO only. " + seed_scope +
            ". SD is reported only when supplied. See metrics_cv.csv; do not conflate split-seed averages with one-split P3-P6 results.",
            csv_headline(sources, path, anchors=False))
    if name.startswith("benchmark"):
        note = {"benchmark": "Saved final clocks and published reference clocks.",
                "benchmark_qnorm": "Quantile-normalization secondary analysis.",
                "benchmark_qnorm_parts": "Selection-only/validation-only normalization secondary analysis.",
                "benchmark_zr_p9": "P9 final fits of the P7 GNNs and controls (gnn_final_zr_p9, zr RTX 4070; do not mix with other GPUs' fits)."}[name]
        path = folder + "/scores_summary.csv"
        rows = sources.read(path)
        pieces = []
        for i, row in enumerate(rows):
            if row["model"].split(" [")[0] not in {"enet", "mlp", "gcn", "lgbm"}:
                continue
            value = sources.number(path, i, "hc_mae_mean")
            if row.get("hc_mae_std"):
                value += " +/- " + sources.number(path, i, "hc_mae_std")
            pieces.append(row["model"] + " " + value)
        return set_fields("P9 precursor / exploratory benchmark", "src/benchmark_eval.py",
            "ComputAgeBench AA1/AA2 and healthy-control evaluation; " + note +
            " Headline: healthy-control pooled MAE, mean +/- SD over available fit seeds (not LSO). "
            "AA scores are separate from MAE; full P9 is still pending.",
            "; ".join(pieces) + " years. " + link(path))
    if name.startswith("laplacian_check_zr"):
        cfg = sources.read(folder + "/config.json")
        return set_fields("exploratory diagnostic (validation rows only)", "src/laplacian_check_zr.py",
            f"ComputAgeBench LSO; seeds {cfg['seeds']}; outer folds {cfg['folds']}; k={cfg['k']}; "
            f"corr threshold={cfg['threshold']}, partner cap={cfg['max_degree']}. Batch share and ElasticNet "
            "validation MAE of neighbour-difference features; validation rows inside the training studies "
            "only, no outer test fold read. Draft go/no-go rule awaiting approval (log/2026-11-11_zr_laplacian_check.md).",
            row_count(sources, folder + "/val_mae.csv"))
    if name.startswith("graph_ideas_zr"):
        return set_fields("exploratory diagnostic (validation rows only)", "src/graph_ideas_zr/exp1.py ... exp8.py",
            "ComputAgeBench LSO; seeds 0-2; outer folds 0-4; validation rows inside the training studies only, "
            "no outer test fold read. Graph and non-graph variants against ElasticNet on 2,000 CpGs; exp3 and exp6 "
            "stopped early (2 and 1 units). No protocol rule fixed before the runs (log/2026-11-19_zr_graph_limits.md).",
            row_count(sources, folder + "/exp8.csv"))
    if name.startswith("seqgraph_check_zr"):
        cfg = sources.read(folder + "/config.json")
        return set_fields("exploratory diagnostic (validation rows only)", "src/seqgraph_check_zr.py",
            f"ComputAgeBench LSO; seeds {cfg['seeds']}; outer folds {cfg['folds']}; k={cfg['k']}; "
            f"genomic window={cfg['window']} bp, sequence kNN={cfg['knn']}. Sequence prior for |r(age)| and "
            "ElasticNet validation MAE with genomic-region, sequence-kNN and co-methylation neighbour means; "
            "validation rows inside the training studies only, no outer test fold read. No protocol rule "
            "(log/2026-11-19_zr_seqgraph.md).",
            row_count(sources, folder + "/val_mae.csv"))
    if name.startswith("mqtl_check_zr"):
        cfg = sources.read(folder + "/config.json")
        return set_fields("exploratory diagnostic (validation rows only)", "src/mqtl_check_zr.py",
            f"ComputAgeBench LSO; seeds {cfg['seeds']}; outer folds {cfg['folds']}; k={cfg['k']}; "
            + ("Villicana 2023 cis-meQTL r2 >= " if cfg.get("effect_col") == "max_r2_cis" else "GoDMC cis-mQTL |beta| >= ")
            + f"{cfg['min_beta']}. ElasticNet validation MAE with and without "
            "strong-mQTL CpGs (random-drop control); validation rows inside the training studies only, "
            "no outer test fold read. No protocol rule (log/2026-11-19_zr_seqgraph.md).",
            row_count(sources, folder + "/val_mae.csv"))
    if name.startswith("alphagenome_prior_zr"):
        cfg = sources.read(folder + "/config.json")
        return set_fields("exploratory diagnostic (validation rows only)", "src/alphagenome_prior_zr.py",
            f"ComputAgeBench LSO; seeds {cfg['seeds']}; outer folds {cfg['folds']}; k={cfg['k']}; "
            f"AlphaGenome run '{cfg['ag_tag']}'. Priors for |r(age)|, top-k membership and the sign of r "
            "from hand sequence, AlphaGenome and observed-level features, and ElasticNet validation MAE with "
            "prior-scaled columns; validation rows inside the training studies only, no outer test fold read. "
            "Rule logged before the run; no protocol rule (log/2026-11-19_zr_seqgraph.md).",
            row_count(sources, folder + "/val_mae.csv"))
    if name.startswith("e2g_graph_zr"):
        cfg = sources.read(folder + "/config.json")
        return set_fields("exploratory diagnostic (validation rows only)", "src/e2g_graph_zr.py",
            f"ComputAgeBench LSO; seeds {cfg['seeds']}; outer folds {cfg['folds']}; k={cfg['k']}; "
            "AlphaGenome 2 predicted enhancer-gene graph (26 blood conditions; all 640 as sensitivity). "
            "ElasticNet validation MAE with neighbour-mean features, relabelled-graph and random-average "
            "controls, genomic-region reference; validation rows inside the training studies only, no outer "
            "test fold read. Derived from AlphaGenome Output (non-commercial terms). Rule logged before the "
            "run; no protocol rule (log/2026-11-19_zr_seqgraph.md).",
            row_count(sources, folder + "/val_mae.csv"))
    if name.startswith("learning_curve_zr"):
        cfg = sources.read(folder + "/config.json")
        return set_fields("exploratory diagnostic (validation rows only)", "src/learning_curve_zr.py",
            f"ComputAgeBench LSO; seeds {cfg['seeds']}; outer folds {cfg['folds']}; k={cfg['k']}; "
            f"training fractions {cfg['fractions']}. ElasticNet validation MAE learning curves (random rows, "
            "whole cohorts, within-study holdout) with power-law fits; validation rows inside the training "
            "studies only, no outer test fold read. Rule logged before the run; no protocol rule "
            "(log/2026-11-19_zr_seqgraph.md).",
            row_count(sources, folder + "/val_mae.csv"))
    if name.startswith("methyl_dynamics_sim_zr"):
        cfg = sources.read(folder + "/config.json")
        return set_fields("synthetic simulation (no project data)", "src/methyl_dynamics_sim_zr.py",
            f"Cell-level methylation drift simulation; seeds {cfg['seeds']}; collaboration {cfg['collab']}; "
            f"array SD {cfg['array_sd']}. Leave-cohort-out ElasticNet MAE in simulated years with true-region, "
            "co-methylation and rewired neighbour means (log/2026-11-19_zr_seqgraph.md).",
            row_count(sources, folder + "/sim_heldout_mae.csv"))
    if name in SUPPORT:
        step, script, scope, csv_name = SUPPORT[name]
        headline = row_count(sources, folder + "/" + csv_name) if csv_name and name != "meta" else "No predictive headline; support artifacts only."
        if name == "meta":
            path = folder + "/overview.csv"
            data = sources.read(path)
            i = next(i for i, r in enumerate(data) if r["Attribute"] == "Samples")
            train = data[i]["train"]
            benchmark = data[i]["benchmark"]
            # Counts with thousands separators are retained verbatim as CSV-backed text claims.
            for field in ("train", "benchmark"):
                sources.claims.append({"kind": "text", "source": path, "record": i,
                                       "field": field, "raw": data[i][field], "display": data[i][field]})
            headline = f"Training samples {train}; benchmark samples {benchmark}. " + link(path)
        return set_fields(step, script, scope, headline)
    raise ValueError(f"Unclassified folder; do not guess: {folder}")


def render(entries: list[dict], loose: list[dict], commit: str) -> str:
    """Render one table row per folder, with explicit metric/interpretation caveats."""
    lines = [
        "# Results index (zr)", "",
        f"Snapshot source commit: `{commit}`. Built by `src/build_results_index_zr.py`; local working-tree sources are hashed in the audit.",
        "",
        "## How to use this index", "",
        "- Exactly one directory-table row per result directory, including the third-party parent, its model/file-order children and permitted analysis subdirectories. Root-level CSVs are listed separately.",
        "- Rows are navigation summaries, not rankings. Pilot/exploratory runs are not promoted to P1-P7 confirmatory experiments. Final-fit folders are not cross-validation evaluations.",
        "- Unless a row says otherwise, headline MAE is sample-pooled within each seed, then mean +/- SD over the configured seeds, in years; LSO only. No SD is invented for a single seed.",
        "- Fixed anchor models (ElasticNet, MLP, real-graph architectures, Graph-EN, LightGBM when present) are shown; the cited summary also contains graph controls and variants. No test-best model is selected.",
        "- P1/P2/P7 primary graph readings use cohort-mean paired differences and clustered uncertainty in protocol sections 4, 6 and 8, NOT differences between these pooled-MAE headlines.",
        "- P3-P5 use one run per arm/fold. Their study-mean CI and pooled-MAE threshold jointly determine the fixed reading; see each permitted paired.csv. Missing/stalled runs are not evidence of equivalence.",
        "- Keep the P6 ElasticNet, outer-train refit ElasticNet, earlier Kaggle baseline, original ComputAgeBench ElasticNet and same-run train_gnn ElasticNet distinct.",
        "- Quantile-normalization and tuning results remain secondary/exploratory. Within-study third-party reproductions are not used to decide anything about LSO.",
        "- The zr smoke is indexed without copying its MAE. Supporting-table record counts are explicitly not MAE or participant counts.",
        "- Closed train/history files and all queue/watcher logs were excluded before inventory. No Drive access, prediction/checkpoint loading, or third-party execution was needed.",
        "",
        "## Directories", "",
        "| Directory | Step / role | Generating script | Scope | Headline and source |",
        "|---|---|---|---|---|",
    ]
    for item in entries:
        values = [f"[{item['folder'].removeprefix('results/')}/]({item['folder'].removeprefix('results/')}/)",
                  item["step"], item["generator"], item["scope"], item["headline"]]
        lines.append("| " + " | ".join(v.replace("|", "\\|").replace("\n", " ") for v in values) + " |")
    lines += ["", "## Root-level analysis CSVs", "",
              "Counts below are data records, including distinct models/subsets; not independent cohorts or tests.",
              "", "| File | Role / generating script | Contents |", "|---|---|---|"]
    for item in loose:
        lines.append(f"| {link(item['source'])} | {item['role']} | {item['headline']} |")
    lines += ["", "## Rebuild and verify", "",
              "`python -B src/build_results_index_zr.py --check` validates coverage, links, source hashes and every numeric citation without writing.",
              "A new build refuses to overwrite any index/audit output. The audit records the source snapshot commit; existing unrelated working-tree changes are not staged.",
              "", "Audit: [catalog](index_audit_zr/catalog_zr.json), [verification](index_audit_zr/verification_zr.json).",
              "Protocol: [protocol_p1.md](../reports/plan/protocol_p1.md); status: [PROJECT.md](../docs/PROJECT.md).", ""]
    return "\n".join(lines)


def validate(catalog: dict, document: str, planned=False) -> dict:
    """Independently reread raw CSV cells, verify links/hashes, and enforce complete directory coverage."""
    _, folders = inventory()
    entries = catalog["entries"]
    actual = [e["folder"] for e in entries]
    if len(actual) != len(set(actual)) or set(actual) != set(folders):
        raise ValueError("Directory coverage is incomplete or duplicated")
    for path, expected in catalog["sources"].items():
        if not allowed(path):
            raise ValueError("Disallowed audit source")
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source changed: {path}")
    cache = {}
    for claim in catalog["claims"]:
        path = claim["source"]
        if not allowed(path):
            raise ValueError("Disallowed numeric source")
        if path not in cache:
            with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
                cache[path] = list(csv.DictReader(stream))
        rows = cache[path]
        if claim["kind"] == "count":
            if len(rows) != claim["value"]:
                raise ValueError("Record-count mismatch")
        else:
            if rows[claim["record"]][claim["field"]] != claim["raw"]:
                raise ValueError("CSV citation mismatch")
            if claim["kind"] == "cell" and f"{float(claim['raw']):.3f}" != claim["display"]:
                raise ValueError("Formatted number mismatch")
        if claim["display"] not in document:
            raise ValueError("Numeric claim missing from document")
    for target in re.findall(r"\]\(([^)]+)\)", document):
        if not (ROOT / "results" / target).exists() and not (planned and target in {"index_audit_zr/", "index_audit_zr/catalog_zr.json", "index_audit_zr/verification_zr.json"}):
            raise ValueError(f"Broken link: {target}")
    if render(entries, catalog["loose_tables"], catalog["source_commit"]) != document:
        raise ValueError("Index differs from audited rendering")
    return {"directories": len(entries), "root_csvs": len(catalog["loose_tables"]),
            "csv_citations_checked": len(catalog["claims"]), "sources_hashed": len(catalog["sources"]),
            "complete_unique_directory_coverage": True, "all_links_exist": True,
            "csv_claims_match": True, "closed_sources_read": False}


def main() -> None:
    """Build once or read-only-check an existing catalog, with no package dependencies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        catalog = json.loads((ROOT / CATALOG).read_text(encoding="utf-8"))
        print(json.dumps(validate(catalog, (ROOT / INDEX).read_text(encoding="utf-8")), indent=2))
        return
    outputs = [ROOT / p for p in (INDEX, CATALOG, REPORT)]
    if any(p.exists() for p in outputs):
        raise FileExistsError("Index/audit exists; use --check; never overwrite a prior snapshot")
    files, folders = inventory()
    sources = Sources()
    entries = [entry(folder, files, sources) for folder in folders]
    loose = []
    for path in files:
        if len(PurePosixPath(path).parts) != 2 or not path.endswith(".csv"):
            continue
        is_cohort = PurePosixPath(path).name.startswith("paired_controls_cohort")
        role = ("Cohort-scale paired analysis; src/analyze_controls.py --cohort" if is_cohort else
                "Per-fold paired descriptive analysis; src/analyze_controls.py")
        if path.endswith("sweep_lk_p7_sweep.csv"):
            role = "P7 graph-construction sweep / sensitivity summary; src/summarize_sweep.py"
        loose.append({"source": path, "role": role, "headline": row_count(sources, path)})
    commit = git("rev-parse", "HEAD")
    catalog = {"source_commit": commit, "entries": entries, "loose_tables": loose,
               "sources": dict(sorted(sources.hashes.items())), "claims": sources.claims}
    document = render(entries, loose, commit)
    report = validate(catalog, document, planned=True)
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / INDEX).write_text(document, encoding="utf-8", newline="\n")
    (ROOT / CATALOG).write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (ROOT / REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    validate(catalog, document)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
