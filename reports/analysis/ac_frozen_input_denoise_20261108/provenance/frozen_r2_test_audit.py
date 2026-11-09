"""Generated-only E13 audit tests; no project inputs, model imports or fitting."""
import ast
import copy
import csv
from contextlib import ExitStack, redirect_stdout
import importlib.util
import inspect
import io
import json
from pathlib import Path
import statistics
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

_spec = importlib.util.spec_from_file_location("e13_audit_under_test", Path(__file__).with_name("audit.py"))
a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a)

def provenance_fixture(root):
    """Create harmless pinned completion/source records without any prediction files."""
    source = root / "src"
    source.mkdir()
    sources = {}
    for name in ("graph_interaction_context_ac.py", "outside_pc_context_ac.py", "selection_metric_ac.py"):
        (source / name).write_bytes((a.e8.REPO / "src" / name).read_bytes())
        sources[name] = a.sha(source / name)
    for name in ("input_denoise_context_ac.py", "frozen_input_denoise_ac.py"):
        (source / name).write_text("# Generated fixture source; never executed.\n")
        sources[name] = a.sha(source / name)
    launcher = root / "launcher.py"
    launcher.write_text("# Generated launcher; never executed.\n")
    run = root / "input_denoise_context_ac_generated"
    run.mkdir()
    command = ["python", str(source / "input_denoise_context_ac.py"), "--out-tag", "_ac_generated"]
    config = {"status": "complete", "script_sha256": sources["input_denoise_context_ac.py"], "source_sha256": sources,
              "helper_sha256": sources["frozen_input_denoise_ac.py"], "command": a.shlex.join(command), "out_tag": "_ac_generated",
              "created_at": "2026-11-09T00:30:01+00:00", "completed_at": "2026-11-09T00:30:02+00:00",
              "seeds": [0], "folds": [0], "arms": list(a.ARMS), "output_arms": list(a.ARMS), "completed_arm_units": 11,
              "ridge_path_rows": 10, "alpha_path_rows": 40, "prediction_rows": 9075, "plan_sha256": a.PLAN_SHA,
              "e8_runner_sha256": a.E8_RUNNER_SHA, "e8_completed_audit_sha256": a.E8_AUDIT_SHA,
              "k": 2000, "blas_threads": 4, "column_scale_floor": a.FLOOR, "ridge_grid": list(a.e8.LAMBDAS),
              "alpha_grid": list(a.ALPHAS), "pca_rank": 16, "pca_minimum_relative_singular_value": 1e-10,
              "new_age_residual_fits": 0, "representation_dtype": "float64", "inference_input_dtype": "float32",
              "primary_arm": a.PRIMARY, "primary_selector": "sel_pooled", "neural_trajectories_per_unit": 1,
              "rewire_seed_bases": [70000, 80000], "swaps_per_edge": 10, "minimum_accepted_swaps": 1,
              "require_mutually_distinct_graphs": True, "ridge_path_rows_per_unit": 10, "alpha_path_rows_per_unit": 40,
              "context_records_per_unit": 6, "discovery_rows": 1, "environment": {"generated": True},
              "dependencies_sha256": a.e8.mapping_hash({k: v for k, v in sources.items() if k != "input_denoise_context_ac.py"})}
    (run / "config.json").write_text(json.dumps(config))
    status = root / "status.json"
    status.write_text(json.dumps({"state": "completed", "returncode": 0, "timed_out": False, "command": command,
                                 "started_at": "2026-11-09T00:30:00+00:00", "finished_at": "2026-11-09T00:30:03+00:00",
                                 "deadline": "2026-11-09T01:00:00+00:00", "elapsed_seconds": 3.0}))
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"files": {"src/" + k: v for k, v in sources.items()}, "launcher_sha256": a.sha(launcher)}))
    return SimpleNamespace(run=run, scope="smoke", launcher_status=status, launcher_status_sha256=a.sha(status),
                           source_manifest=manifest, source_manifest_sha256=a.sha(manifest), source_root=source,
                           launcher_source=launcher, expected_script_sha256=sources["input_denoise_context_ac.py"])


def alpha_fixture(kind="real", selected=2, tied=None):
    """Build an independently specified finite validation path and exact cached off."""
    transformed = np.asarray([0., 1.])
    off = a.inverse_age(transformed)
    ages = off - 3
    path_values = np.broadcast_to(off, (8, 2)).copy()
    for i in range(1, 8):
        path_values[i] += .1 * i
    if selected:
        path_values[selected] = off - 2
    if tied is not None:
        path_values[tied] = path_values[selected]
    actual = int(np.argmin(np.abs(path_values - ages).mean(axis=1)))
    ties = int(np.sum(np.abs(path_values - ages).mean(axis=1) == np.abs(path_values[actual] - ages).mean()))
    hashes = {"baseline_input_sha256": {r: "a" * 64 for r in ("fit", "validation", "scoring")},
              "baseline_input_float32_sha256": {r: "b" * 64 for r in ("fit", "validation", "scoring")}}
    arrays = {"validation_age": ages, "validation_base_age": off, "base_transformed_fit": transformed,
              kind + "__validation_prediction_path": path_values,
              kind + "__selected_fit_predictions": path_values[actual].copy(),
              kind + "__selected_scoring_predictions": path_values[actual].copy(),
              kind + "__selected_alpha_index": np.asarray([actual], dtype=np.int64)}
    path = []
    for i, alpha in enumerate(a.ALPHAS):
        exact = bool(np.array_equal(path_values[i], off))
        item = {"alpha_index": i, "alpha": alpha, "context_kind": kind, "arm": a.ARM_BY_KIND[kind],
                "selected": i == actual, "minimum_tie_count": ties,
                "val_mae_pooled": float(np.abs(path_values[i] - ages).mean()), "val_mae_cohort": float(np.abs(path_values[i] - ages).mean()),
                "fit_prediction_sha256": a.e8.array_hash(path_values[i]), "val_prediction_sha256": a.e8.array_hash(path_values[i]),
                "fit_prediction_change_mae_years": float(np.abs(path_values[i] - off).mean()),
                "val_prediction_change_mae_years": float(np.abs(path_values[i] - off).mean()),
                "fit_prediction_exact_baseline": exact, "val_prediction_exact_baseline": exact}
        for role in ("fit", "val"):
            item.update({role + "_input_perturbation_rms": 0. if not i else .1,
                         role + "_input_perturbation_max_abs": 0. if not i else .2,
                         role + "_input_exact_identity": i == 0, role + "_input_float32_exact_identity": i == 0,
                         role + "_input_sha256": ("a" if not i else "c") * 64,
                         role + "_input_float32_sha256": ("b" if not i else "d") * 64})
        path.append(item)
    chosen = path[actual]
    context = {"context_kind": kind, "selected_alpha_index": actual, "selected_alpha": a.ALPHAS[actual], "minimum_tie_count": ties,
               "selected_alpha_zero": actual == 0, "representation_dtype": "float64", "inference_input_dtype": "float32",
               "validation_prediction_path_sha256": a.e8.array_hash(path_values),
               "selected_fit_predictions_sha256": a.e8.array_hash(path_values[actual]),
               "selected_scoring_predictions_sha256": a.e8.array_hash(path_values[actual]),
               "fit_prediction_exact_baseline": actual == 0, "val_prediction_exact_baseline": actual == 0,
               "score_prediction_exact_baseline": actual == 0, "nonzero_alpha_exact_scoring_baseline": False,
               **{k: v for k, v in chosen.items() if k.startswith(("fit_input_", "val_input_"))},
               **{"score_" + k[len("fit_"):]: v for k, v in chosen.items() if k.startswith("fit_input_")}}
    row = {**context, "val_mae": chosen["val_mae_pooled"], "val_mae_pooled": chosen["val_mae_pooled"], "val_mae_cohort": chosen["val_mae_cohort"],
           "score_prediction_change_mae_years": chosen["val_prediction_change_mae_years"],
           "score_prediction_change_max_abs_years": float(np.max(np.abs(path_values[actual] - off))),
           "val_prediction_change_mae_years": chosen["val_prediction_change_mae_years"],
           "fit_prediction_change_mae_years": chosen["fit_prediction_change_mae_years"]}
    member = {"fit_rows": [0, 1], "validation_rows": [2, 3], "scoring_rows": [4, 5], "validation_cohorts": ["v", "v"], "scoring_sample_ids": ["x", "y"]}
    score = dict(zip(("x", "y"), path_values[actual])); baseline = dict(zip(("x", "y"), off))
    return arrays, context, path, row, {"val_mae_pooled": 3.}, score, baseline, member, hashes


def transform_fixture():
    """Construct exact analytic moments for rank16 anchors, constants and signed proxies."""
    nfit, width, panel = 64, 20, 40
    support = np.arange(width, dtype=np.int64)
    mu = np.linspace(-1, 1, width)
    sigma = np.r_[np.linspace(2, 1, 16), np.zeros(4)]
    pmu = np.r_[mu, np.linspace(2, 3, width)]
    psd = np.r_[sigma, np.r_[np.ones(16), np.zeros(4)]]
    arrays = {"input_support_positions": support, "input_alpha_grid": np.asarray(a.ALPHAS),
              "input_anchor_center": mu, "input_anchor_sd": sigma, "input_anchor_constant": (sigma == 0).astype(np.uint8),
              "input_panel_center": pmu, "input_panel_sd": psd, "input_panel_constant": (psd == 0).astype(np.uint8),
              "input_panel_centered_l2": np.sqrt(nfit) * psd}
    for shift, kind in enumerate(a.KINDS):
        d = {}
        if kind in ("real", "rew0", "rew1"):
            sources = np.arange(20, 39, dtype=np.int64)
            targets = (np.arange(19, dtype=np.int64) + shift) % 19
            edges = np.column_stack((sources, targets))
            arrays["edges_" + kind] = edges.copy()
            defined = (psd[sources] > 0) & (psd[targets] > 0)
            corr = np.zeros(19)
            for index, (source, target) in enumerate(edges):
                if defined[index]:
                    factor = -1 if source == 20 else 1
                    corr[index] = factor * (.8 if target == source - 20 else .6 if target == (source - 20 + 1) % 16 else 0)
            sums = np.bincount(targets, weights=np.abs(corr), minlength=width)
            weights = np.sign(corr)
            nominal = np.bincount(targets, minlength=width)
            effective = np.bincount(targets[weights != 0], minlength=width)
            isolated, zero = nominal == 0, (nominal > 0) & (sums == 0)
            copied = isolated | zero | (sigma < a.FLOOR)
            raw_mu, raw_sd, backup_corr = mu.copy(), sigma.copy(), (sigma > 0).astype(float)
            for index, target in enumerate(targets):
                if weights[index] != 0:
                    raw_mu[target], raw_sd[target] = weights[index] * pmu[sources[index]], psd[sources[index]]
                    backup_corr[target] = abs(corr[index])
            d.update(edges=edges, edge_target_local=targets, edge_correlations=corr, edge_defined=defined.astype(np.uint8),
                     edge_weights=weights, nominal_degree=nominal, effective_nonzero_weight_degree=effective,
                     correlation_abs_sum=sums, fallback_isolated=isolated.astype(np.uint8), fallback_zero_correlation=zero.astype(np.uint8))
        elif kind == "pca16":
            copied, raw_mu, raw_sd, backup_corr = sigma < a.FLOOR, mu.copy(), sigma.copy(), (sigma > 0).astype(float)
            d.update(pca_center=mu.copy(), pca_loadings=np.eye(width, 16), pca_singular_values=np.sqrt(nfit) * sigma,
                     pca_sign_pivots=np.arange(16, dtype=np.int64), pca_applied_signs=np.ones(16),
                     fallback_isolated=np.zeros(width, dtype=np.uint8), fallback_zero_correlation=np.zeros(width, dtype=np.uint8))
        if kind != "shrink":
            d.update(backup_center=raw_mu, backup_sd=raw_sd, backup_constant=(raw_sd == 0).astype(np.uint8), backup_copy=copied.astype(np.uint8),
                     fallback_anchor_small_sd=(sigma < a.FLOOR).astype(np.uint8), fallback_backup_small_sd=(raw_sd < a.FLOOR).astype(np.uint8),
                     normalized_backup_center=mu.copy(), normalized_backup_sd=sigma.copy(), normalized_backup_constant=(sigma == 0).astype(np.uint8),
                     fit_anchor_backup_correlation=backup_corr, fit_anchor_backup_correlation_defined=(sigma > 0).astype(np.uint8),
                     fit_anchor_backup_covariance=backup_corr * sigma ** 2)
        bmean = np.broadcast_to(mu, (8, width)).copy()
        bsd = np.empty((8, width)); bcopy = np.zeros((8, width), dtype=np.uint8); bcopy[0] = 1
        for i, alpha in enumerate(a.ALPHAS):
            if kind == "shrink":
                bsd[i] = (1 - alpha) * sigma
            else:
                bsd[i] = sigma * np.sqrt((1-alpha)**2 + alpha**2 + 2*alpha*(1-alpha)*backup_corr)
                if i:
                    bcopy[i] = copied | (sigma < a.FLOOR) | (bsd[i] < a.FLOOR)
        d.update(blend_center=bmean, blend_sd=bsd, blend_copy=bcopy, blend_constant=(bsd == 0).astype(np.uint8),
                 blend_small_sd=(bsd < a.FLOOR).astype(np.uint8), transformed_fit_center=bmean.copy(),
                 transformed_fit_sd=bsd.copy() if kind == "shrink" else np.broadcast_to(sigma, (8, width)).copy())
        arrays.update({kind + "__" + key: value for key, value in d.items()})
    return arrays, support, nfit


def graph_fixture():
    """Create independent simple graphs, a full graph and an exact prior identity row."""
    support = np.arange(8, dtype=np.int64)
    names = np.asarray([f"cg{i:05d}" for i in range(2000)])
    sources = np.arange(8, 24, dtype=np.int64)
    target = np.repeat(support, 2)
    graphs = {"real": np.column_stack((sources, target)),
              "rew0": np.column_stack((sources, (target + 1) % 8)),
              "rew1": np.column_stack((sources, (target + 2) % 8))}
    arrays = {"screen_cpgs": names, "support_positions": support,
              "selected_outside_sources": sources.copy(), "string_outside_sources": sources.copy(),
              "edges_raw_e8": graphs["real"][:3].copy()}
    records = []
    for i, (kind, edges) in enumerate(graphs.items()):
        src, dst = np.bincount(edges[:, 0], minlength=2000), np.bincount(edges[:, 1], minlength=2000)
        arrays.update({"edges_" + kind: edges, "source_degree_" + kind: src, "target_degree_" + kind: dst})
        records.append({"seed": 0, "fold": 0, "graph_kind": kind, "edge_count": 16, "distinct_pairs": 16,
                        "duplicate_fraction": 0, "isolated_anchors": 0, "source_usage_preserved": True,
                        "target_degree_preserved": True, "edges_sha256": a.e8.array_hash(edges),
                        "source_degree_sha256": a.e8.array_hash(src), "target_degree_sha256": a.e8.array_hash(dst),
                        "real_edge_overlap_frac": 1 if i == 0 else 0, "rew0_rew1_overlap_frac": 0,
                        "rewire_seed": -1 if i == 0 else 60000 + i * 10000,
                        "swaps_tried": 0 if i == 0 else 160, "swaps_accepted": 0 if i == 0 else 80})
    l, r = np.triu_indices(len(support), k=1)
    chosen = np.sort(np.random.default_rng(99000).choice(len(l), size=16, replace=False)).astype(np.int64)
    arrays.update({"within_s_pairs": np.column_stack((support[l[chosen]], support[r[chosen]])),
                   "within_s_selected_pair_indices": chosen})
    real = graphs["real"]
    inventory = {"seed": "0", "fold": "0", "n_panel": 2000, "n_S": 8, "n_O": 1992,
                 "screen_cpgs_sha256": a.e8.array_hash(names), "support_sha256": a.e8.array_hash(support),
                 "outside_to_S_edges": 16, "unique_outside_sources": 16, "active_anchors": 8, "isolated_anchors": 0,
                 "max_source_degree": 1, "max_target_degree": 2, "additive_A_width": 25, "one_product_per_edge_width": 16,
                 "joint_A_plus_products_width": 41, "edges_sha256": a.e8.array_hash(real),
                 "source_degree_sha256": a.e8.array_hash(arrays["source_degree_real"]),
                 "target_degree_sha256": a.e8.array_hash(arrays["target_degree_real"]),
                 "rewire_pair_overlap_fraction": 0, "overlap_raw_E8_edges": 3, "raw_E8_edge_count": 3,
                 "fraction_STRING_edges_in_raw_E8": 3 / 16}
    for kind, row in zip(("rew0", "rew1"), records[1:]):
        inventory.update({kind + "_edges_sha256": row["edges_sha256"], kind + "_seed": row["rewire_seed"],
                          kind + "_attempted_swaps": 160, kind + "_accepted_swaps": 80, kind + "_real_overlap_fraction": 0})
    return arrays, records, support, inventory

def metric_fixture():
    """Generate all165 outputs with intentionally unequal cohort and sample weights."""
    predictions, units, summaries, paired = [], [], [], []
    for seed in range(3):
        for fold in range(5):
            for index, arm in enumerate(a.ARMS):
                shift = index / 100 + seed / 10 + fold / 1000
                for i, error in enumerate((1 + shift, 1 + shift, 4 + shift)):
                    predictions.append({"seed": seed, "fold": fold, "arm": arm, "SampleID": str(i), "cohort": "small" if i == 2 else "large", "age": 20 + i, "pred": 20 + i + error})
                units.append({"seed": seed, "fold": fold, "arm": arm, "score_mae": 2 + shift, "score_mae_cohort": 2.5 + shift, "n_score": 3, "n_score_cohorts": 2})
    for arm in a.ARMS:
        rows = [r for r in units if r["arm"] == arm]
        summary = {"arm": arm, "n_units": 15}
        for metric in ("score_mae", "score_mae_cohort"):
            values = [r[metric] for r in rows]
            summary.update({metric + "_mean": statistics.fmean(values), metric + "_std": statistics.stdev(values)})
        summaries.append(summary)
    lookup = {(r["arm"], r["seed"], r["fold"]): r for r in units}
    axes = [(s, f) for s in range(3) for f in range(5)]
    for reference in a.ARMS:
        if reference == a.PRIMARY:
            continue
        for metric in ("score_mae", "score_mae_cohort"):
            deltas = [lookup[a.PRIMARY, *unit][metric] - lookup[reference, *unit][metric] for unit in axes]
            means = [statistics.fmean(d for unit, d in zip(axes, deltas) if unit[0] == seed) for seed in range(3)]
            paired.append({"arm": a.PRIMARY, "reference": reference, "scale": metric, "n_units": 15, "mean_diff": statistics.fmean(deltas),
                           "median_diff": statistics.median(deltas), "sd_diff": statistics.stdev(deltas), "units_arm_better": sum(d < 0 for d in deltas),
                           "units_exact_tie": sum(d == 0 for d in deltas), "sd_across_seed_means": statistics.stdev(means),
                           **{f"seed_{i}_mean_diff": mean for i, mean in enumerate(means)}})
    return {"arms": list(a.ARMS), "seeds": [0, 1, 2], "folds": list(range(5))}, (predictions, units, summaries), paired


class E13AuditTests(unittest.TestCase):
    """Exercise independent algebra, selection, provenance and fixed-screen failures."""

    def test_transform_identity_and_signed_weights(self):
        """Accept analytic proxies, rank16 reconstruction, constants and isolated anchors."""
        rows, keys = a.transform_checks(*transform_fixture())
        self.assertEqual(len(rows), 5)
        self.assertEqual(len(keys), 129)
        self.assertGreater(rows[0]["defined_edges"], 0)
        self.assertGreater(rows[0]["fallback_isolated_count"], 0)

    def test_transform_corruptions(self):
        """Reject changed signs, weights, eligibility, degrees, PCA, scales and fallbacks."""
        for key in ("real__edge_weights", "real__edge_defined", "real__edge_correlations", "real__nominal_degree",
                    "real__effective_nonzero_weight_degree", "real__correlation_abs_sum", "real__fallback_isolated",
                    "real__backup_copy", "real__backup_sd", "real__normalized_backup_sd", "real__blend_sd",
                    "real__blend_copy", "real__fit_anchor_backup_covariance", "pca16__pca_loadings",
                    "pca16__pca_singular_values", "pca16__pca_sign_pivots", "shrink__transformed_fit_sd",
                    "shrink__blend_copy", "input_support_positions", "input_alpha_grid", "input_panel_centered_l2"):
            with self.subTest(key=key):
                arrays, support, nfit = transform_fixture()
                arrays[key] = arrays[key].copy()
                arrays[key].flat[0] += 1
                with self.assertRaises((a.AuditError, KeyError)):
                    a.transform_checks(arrays, support, nfit)

    def test_alpha_modes_and_exact_ties(self):
        """Select every grid index and retain the first minimum including off ties."""
        for kind in a.KINDS:
            for index in range(8):
                with self.subTest(kind=kind, index=index):
                    result = a.alpha_checks(*alpha_fixture(kind, index))
                    self.assertEqual(result["selected_alpha_index"], index)
        result = a.alpha_checks(*alpha_fixture(selected=2, tied=5))
        self.assertEqual((result["selected_alpha_index"], result["minimum_tie_count"]), (2, 2))
        result = a.alpha_checks(*alpha_fixture(selected=0, tied=6))
        self.assertTrue(result["selected_off"])
        self.assertEqual(result["minimum_tie_count"], 2)

    def test_alpha_corruptions(self):
        """Reject stale off, altered predictions, wrong winners, metrics, ties and engagement."""
        for defect in ("off", "index", "metric", "ties", "selected", "score", "fit", "flag", "input", "grid"):
            with self.subTest(defect=defect):
                args = list(alpha_fixture())
                if defect == "off": args[0]["real__validation_prediction_path"][0, 0] += .1
                elif defect == "index": args[0]["real__selected_alpha_index"][0] += 1
                elif defect == "metric": args[2][2]["val_mae_pooled"] += .1
                elif defect == "ties": args[3]["minimum_tie_count"] += 1
                elif defect == "selected": args[2][2]["selected"] = False
                elif defect == "score": args[5]["x"] += .1
                elif defect == "fit": args[0]["real__selected_fit_predictions"][0] += .1
                elif defect == "flag": args[3]["score_prediction_exact_baseline"] = True
                elif defect == "input": args[2][0]["fit_input_sha256"] = "f" * 64
                elif defect == "grid": args[2][1]["alpha"] = .03
                with self.assertRaises(a.AuditError):
                    a.alpha_checks(*args)

    def test_graph_invariants(self):
        """Retain the frozen production-width degree/simple/seed checks."""
        arrays, records, support, _ = graph_fixture()
        self.assertEqual(len(a.e8.graph_checks(arrays, records, support, "0", "0")), 3)
        for key in ("edges_real", "edges_rew0", "source_degree_rew1"):
            aa = copy.deepcopy(arrays)
            aa[key].flat[0] += 1
            with self.assertRaises(a.AuditError):
                a.e8.graph_checks(aa, records, support, "0", "0")

    def test_metrics_weighting_and_fixed_screen(self):
        """Recompute all165 outputs and require all five strict three-seed comparisons."""
        cfg, tables, paired = metric_fixture()
        result, recomputed, _ = a.e8.audit_metrics(cfg, tables)
        self.assertTrue(result["valid"])
        effects, differences = a.paired_checks(recomputed, paired)
        self.assertEqual(len(differences), 15 * 10 * 2)
        self.assertEqual(len(a.decision_screen(effects, "full")), 5)
        self.assertEqual(a.decision_screen(effects, "smoke"), [])
        for item in effects:
            item["mean_difference"] = -.1
        self.assertTrue(all(x["candidate_passes_fixed_development_screen"] for x in a.decision_screen(effects, "full")))
        next(x for x in effects if x["reference"] == a.ARM_BY_KIND["shrink"] and x["metric"] == "score_mae_cohort" and x["seed"] == "1")["mean_difference"] = 0
        self.assertFalse(any(x["candidate_passes_fixed_development_screen"] for x in a.decision_screen(effects, "full")))
        wrong = copy.deepcopy(paired); wrong[0]["mean_diff"] += .1
        with self.assertRaises(a.AuditError): a.paired_checks(recomputed, wrong)

    def test_provenance_before_predictions(self):
        """Validate generated completion then reject corruption before score access."""
        for defect in (None, "incomplete", "failed", "timeout", "elapsed", "axes", "coverage", "plan", "source", "command"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as temporary:
                opts = provenance_fixture(Path(temporary))
                config_path = opts.run / "config.json"
                config = json.loads(config_path.read_text())
                status = json.loads(opts.launcher_status.read_text())
                if defect == "incomplete": config["status"] = "running"
                elif defect == "failed": status["returncode"] = 1
                elif defect == "timeout": status["timed_out"] = True
                elif defect == "elapsed": status["elapsed_seconds"] = 1801
                elif defect == "axes": config["folds"] = [1]
                elif defect == "coverage": config["alpha_path_rows"] = 39
                elif defect == "plan": config["plan_sha256"] = "f" * 64
                elif defect == "source": (opts.source_root / "frozen_input_denoise_ac.py").write_text("changed")
                elif defect == "command": config["command"] += " --unexpected"
                config_path.write_text(json.dumps(config))
                opts.launcher_status.write_text(json.dumps(status)); opts.launcher_status_sha256 = a.sha(opts.launcher_status)
                if defect is None:
                    self.assertEqual(a.provenance(opts)[1], {("0", "0")})
                else:
                    with self.assertRaises(a.AuditError): a.provenance(opts)

    def test_execute_report_serialization_and_completion_marker(self):
        """Write actual heterogeneous reports, and leave no success marker on CSV failure."""
        for fail in (False, True):
            with self.subTest(serialization_failure=fail), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                run, output = root / "generated_run", root / "new_audit"
                config, tables, paired = metric_fixture()
                config.update(prediction_rows=len(tables[0]), ridge_path_rows=0, alpha_path_rows=0)
                evidence = {"config_sha256": "a" * 64, "source_sha256": {}, "launcher_status_sha256": "a" * 64,
                            "source_manifest_sha256": "a" * 64, "launcher_sha256": "a" * 64}
                previous = {"provenance": {"source_sha256": {}}, "input_sha256": {}}
                options = SimpleNamespace(run=run, output_dir=output, scope="full", e8_run=root / "e8_generated",
                                          e4_run=root / "e4_generated", source_root=root / "generated_sources",
                                          launcher_status=root / "status.json", source_manifest=root / "manifest.json",
                                          launcher_source=root / "launcher.py", e8_audit=root / "e8_audit.json")
                transformed = [{"context_kind": "real", "edge_count": 10, "defined_edges": 9},
                               {"context_kind": "pca16", "pca_components": 16,
                                "pca_sixteenth_minus_seventeenth_relative_gap": .02,
                                "pca_sixteenth_minus_seventeenth_singular_gap": .1,
                                "pca_sixteenth_to_first_singular_ratio": .5,
                                "pca_orthogonality_max_abs": 1e-15},
                               {"context_kind": "shrink", "n_inputs": 20}]

                class InvalidCSVValue:
                    """Fail during the real CSV writer's field conversion."""
                    def __str__(self):
                        """Simulate a serialization error after earlier reports were written."""
                        raise ValueError("injected serialization failure")

                if fail:
                    transformed[1]["pca_components"] = InvalidCSVValue()
                saved = {"artifacts": {}, "graph_diagnostics": [{"graph_kind": "real", "edge_count": 10}],
                         "transform_diagnostics": transformed, "engagement": [{"context_kind": "real", "selected_alpha": .1}],
                         "limits": {"synthetic_output_boundary_test": True}}
                by_name = dict(zip(("predictions.csv.gz", "units.csv", "summary.csv"), tables))
                by_name.update({"paired.csv": paired, "ridge_path.csv": [], "alpha_path.csv": []})

                def generated_hash(path):
                    """Supply explicit synthetic bindings; this test targets serialization only."""
                    if Path(path) == a.HERE / "PLAN.md":
                        return a.PLAN_SHA
                    if Path(path) == options.e8_audit:
                        return a.E8_AUDIT_SHA
                    return "a" * 64

                def generated_rows(path):
                    """Return generated in-memory tables without opening any result files."""
                    return by_name[Path(path).name]

                original_writer, written = a.write_csv, []

                def checked_writer(path, rows):
                    """Require every report write to precede the success marker."""
                    self.assertFalse((output / "audit.json").exists())
                    original_writer(path, rows)
                    written.append(Path(path).name)

                # Completion/alignment checks have their own tests. Patch only
                # their inputs/results here, and exercise execute's real writers.
                with ExitStack() as stack:
                    for target, name, kwargs in (
                        (a, "sha", {"side_effect": generated_hash}),
                        (a, "provenance", {"return_value": (config, {(str(s), str(f)) for s in range(3) for f in range(5)}, evidence)}),
                        (a.e8, "reference_evidence", {"return_value": {"input_sha256": {}}}),
                        (a, "e8_evidence", {"return_value": previous}),
                        (a, "csv_rows", {"side_effect": generated_rows}),
                        (a, "jsonl_rows", {"return_value": []}),
                        (a, "artifact_checks", {"return_value": saved}),
                        (a.e8, "extended_parity", {"return_value": {"valid": True}}),
                        (a, "historical_parity", {"return_value": {"valid": True}}),
                        (a, "continuity_checks", {"return_value": {"valid": True}}),
                        (a, "write_csv", {"side_effect": checked_writer}),
                    ):
                        stack.enter_context(patch.object(target, name, **kwargs))
                    stack.enter_context(redirect_stdout(io.StringIO()))
                    if fail:
                        with self.assertRaisesRegex(ValueError, "injected serialization failure"):
                            a.execute(options)
                    else:
                        result = a.execute(options)
                        self.assertTrue(result["valid"])
                self.assertTrue(written)
                if fail:
                    self.assertFalse((output / "audit.json").exists())
                else:
                    self.assertTrue(json.loads((output / "audit.json").read_text())["valid"])
                    with (output / "transform_diagnostics.csv").open(newline="") as handle:
                        reader = csv.DictReader(handle)
                        rows = list(reader)
                        self.assertEqual(reader.fieldnames, list(dict.fromkeys(key for item in transformed for key in item)))
                    self.assertEqual([row["context_kind"] for row in rows], ["real", "pca16", "shrink"])
                    self.assertEqual(rows[0]["edge_count"], "10")
                    self.assertEqual(rows[0]["pca_components"], "")
                    self.assertEqual(rows[1]["edge_count"], "")
                    self.assertEqual(rows[1]["pca_components"], "16")
                    self.assertEqual(rows[2]["n_inputs"], "20")

    @unittest.skipUnless(Path("/tmp/e13_runner_generated_frozen").is_dir(), "Optional separately generated runner capture is unavailable")
    def test_saved_runner_pipeline(self):
        """Audit captured generated CSV/NPZ artifacts, with explicit toy-width substitutions only."""
        run = Path("/tmp/e13_runner_generated_frozen")
        config = a.read_json(run / "config.json")[0]
        self.assertIn("--self-check-only", config["command"])
        self.assertEqual(config["prediction_rows"], 440)
        tables = tuple(a.csv_rows(run / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
        members, graphs, contexts, discovery = (a.jsonl_rows(run / name) for name in ("memberships.jsonl", "graphs.jsonl", "contexts.jsonl", "discovery.jsonl"))
        paths, alphas = a.csv_rows(run / "ridge_path.csv"), a.csv_rows(run / "alpha_path.csv")
        metric, recomputed, _ = a.e8.audit_metrics(config, tables)
        self.assertTrue(metric["valid"])
        a.paired_checks(recomputed, a.csv_rows(run / "paired.csv"))
        with np.load(run / "artifacts/unit_s0_f0.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        panel = len(arrays["screen_cpgs"])
        self.assertEqual(panel, 80)

        class ToyWidth(ast.NodeTransformer):
            """Change only the fixed production panel width for the generated fixture."""
            def visit_Constant(self, node):
                """Replace literal2000; all other artifact and numerical checks remain active."""
                return ast.copy_location(ast.Constant(panel), node) if node.value == 2000 else node

        def toy_function(function):
            """Compile a test-only copy, leaving all frozen and current source files unchanged."""
            tree = ast.fix_missing_locations(ToyWidth().visit(ast.parse(inspect.getsource(function))))
            namespace = dict(function.__globals__)
            exec(compile(tree, "<explicit generated panel substitution>", "exec"), namespace)
            return namespace[function.__name__]

        with patch.object(a.e8, "membership_checks", toy_function(a.e8.membership_checks)), \
                patch.object(a.e8, "graph_checks", toy_function(a.e8.graph_checks)):
            saved = toy_function(a.artifact_checks)(run, run, members, graphs, contexts, paths, alphas, discovery, tables[1], tables[0], {("0", "0")})
        self.assertEqual(len(saved["engagement"]), 5)
        self.assertEqual(len(saved["graph_diagnostics"]), 3)
        a.historical_parity(tables, tables)
        a.continuity_checks(run, run, members, members, discovery, paths, paths, {("0", "0")})
        changed = copy.deepcopy(tables)
        next(row for row in changed[0] if row["arm"] == a.SQUARE)["pred"] = "-123"
        with self.assertRaises(a.AuditError): a.historical_parity(changed, tables)
        baseline = next(row for row in tables[1] if row["arm"] == a.BASELINE)
        changed_arrays = copy.deepcopy(arrays)
        changed_arrays["backbone__tensor_000"].flat[0] += 1
        with self.assertRaises(a.AuditError): a.backbone_checks(changed_arrays, discovery[0], members[0], baseline)
        reports, keys = a.transform_checks(arrays, arrays["support_positions"], len(members[0]["fit_rows"]))
        changed_diagnostics = copy.deepcopy(discovery[0]["helper_diagnostics"])
        changed_diagnostics["kinds"]["real"]["eligible_backup_columns"] += 1
        with self.assertRaises(a.AuditError):
            a.helper_diagnostics_checks(arrays, changed_diagnostics, reports, keys, members[0], alphas)


if __name__ == "__main__":
    unittest.main()
