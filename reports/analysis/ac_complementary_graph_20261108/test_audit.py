"""Generated E10 artifact and adversarial tests; no model imports or data fits."""
import copy
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import audit as a


def discovery_fixture(names, support, ties=False):
    """Construct rank/gain certificates and exact candidate pools without fitting."""
    support, p, n = np.asarray(support, np.int64), len(names), 64
    canonical = np.argsort(names, kind="stable").astype(np.int64)
    cs, outside = canonical[np.isin(canonical, support)], canonical[~np.isin(canonical, support)]
    singular = np.zeros(min(n, len(support) + 2)); singular[:2] = [1.5, 1.0]
    arrays = {"screen_cpgs": names, "discovery_anchor_positions": support.copy(),
              "discovery_canonical_anchor_positions": cs, "discovery_canonical_outside_positions": outside,
              "discovery_d0_column_center": np.zeros(len(support) + 1), "discovery_d0_column_l2": np.ones(len(support) + 1),
              "discovery_d0_singular_values": singular, "discovery_d0_singular_retained": (singular > 0).astype(np.uint8)}
    record = {"n_fit": n, "n_screen": p, "n_S": len(support), "n_O": len(outside), "conditioning_columns": len(support) + 2,
              "conditioning_rank": 2, "conditioning_zero_columns": 0, "rank_relative_tolerance": 1e-10,
              "conditioning_orthogonality_max_abs": 0.0, "product_batch_size": 256, "screen_cpgs_sha256": a.e8.ordered_hash(names)}
    for key in ("conditioning_basis_sha256", "conditioning_design_sha256", "fitting_design_sha256", "fitting_backbone_sha256", "fitting_residual_sha256"):
        record[key] = "a" * 64
    records, chosen = [], {}
    for family, seed in (("outside", 91000), ("within_s", 92000)):
        rng = np.random.default_rng(seed)
        targets, sources, positions, wins = [], [], [], []
        budget = min(32, len(outside) if family == "outside" else len(support) - 1)
        for anchor in support:
            pool = outside if family == "outside" else cs[cs != anchor]
            draw = rng.choice(pool, budget, replace=False)
            start = len(targets)
            targets.extend([int(anchor)] * budget); sources.extend(map(int, draw)); positions.extend(range(budget))
            if budget:
                best = min(range(budget), key=lambda i: str(names[draw[i]])) if ties else 0
                wins.append(start + best)
        total = len(targets)
        dot = np.zeros(total) if ties else np.full(total, 0.25)
        if not ties:
            dot[wins] = 0.5
        selected = np.zeros(total, np.uint8); selected[wins] = 1
        values = {"gain": dot ** 2 / (2 * n), "product_norm": np.full(total, 2.0), "residual_product_norm": np.ones(total),
                  "residual_dot": dot, "source_norm": np.ones(total), "source_incremental_norm": np.full(total, 0.5),
                  "valid": np.ones(total, np.uint8), "source_direction_used": np.full(total, family == "outside", np.uint8), "selected": selected}
        prefix = "discovery_" + family + "__"
        arrays.update({prefix + key: value for key, value in values.items()})
        arrays.update({prefix + "target_positions": np.asarray(targets, np.int64), prefix + "source_positions": np.asarray(sources, np.int64),
                       prefix + "candidate_position": np.asarray(positions, np.int64), prefix + "target_ids": names[targets], prefix + "source_ids": names[sources]})
        chosen[family] = np.asarray([(sources[i], targets[i]) for i in wins], np.int64).reshape(-1, 2)
        record.update({family + "_candidate_seed": seed, family + "_candidates_per_anchor": budget, family + "_candidate_rows": total,
                       family + "_valid_candidates": total, family + "_selected_directed_pairs": len(wins), family + "_no_valid_anchors": len(support) - len(wins)})
        for i in range(total):
            row = {"family": family, "candidate_position": positions[i], "target_position": targets[i], "source_position": sources[i],
                   "target_id": str(names[targets[i]]), "source_id": str(names[sources[i]])}
            row.update({key: bool(v[i]) if v.dtype == np.uint8 else float(v[i]) for key, v in values.items()})
            records.append(row)
    real = np.asarray(sorted(map(tuple, chosen["outside"].tolist())), np.int64).reshape(-1, 2)
    within = np.asarray(sorted({tuple(sorted(pair)) for pair in chosen["within_s"].tolist()}), np.int64).reshape(-1, 2)
    used = np.asarray(sorted(set(real[:, 0].tolist()), key=lambda i: str(names[i])), np.int64)
    src, dst = np.bincount(real[:, 0], minlength=p).astype(np.int64), np.bincount(real[:, 1], minlength=p).astype(np.int64)
    saved = np.asarray([json.dumps(r, sort_keys=True) for r in records])
    arrays.update(discovery_outside_edges=real, discovery_within_directed_pairs=chosen["within_s"], discovery_within_pairs=within,
                  discovery_outside_sources=used, selected_outside_sources=used.copy(), discovery_selected_source_degree=src,
                  discovery_selected_target_degree=dst, candidate_records_json=saved, edges_real=real.copy())
    record.update(n_selected_outside_sources=len(used), n_U=len(used), selected_outside_sources=used.tolist(), within_unique_pairs=len(within),
                  within_duplicate_unordered_pairs_removed=len(chosen["within_s"]) - len(within), maximum_selected_source_usage=int(src.max()),
                  outside_edges_sha256=a.e8.array_hash(real), within_pairs_sha256=a.e8.array_hash(within),
                  candidate_record_count=len(records), candidate_records_sha256=a.e8.array_hash(saved))
    return arrays, record


def nested_fixture(mode="off"):
    """Create explicit coefficient/validation paths and selected metadata without fitting."""
    widths = {"additive": 5, "out_selected": 3}
    age, off = np.array([10.0, 20.0]), np.array([12.0, 22.0])
    ca, va = np.zeros((10, 5)), np.repeat(off[None, :], 10, axis=0)
    if mode != "off":
        ca[4, 0] = 0.25; va[4] = age + 1
    coefficients = np.zeros((19, 8)); coefficients[:10, :5] = ca; coefficients[10:, :5] = ca[1:]
    predicted = np.concatenate((va, va[1:]), axis=0)
    if mode == "joint":
        coefficients[10, -1] = 0.5; predicted[10] = age + 0.5
    losses = np.abs(predicted - age).mean(axis=1)
    chosen, path = int(np.argmin(losses)), []
    for i in range(19):
        source = i if i < 10 else i - 9
        family = "off" if i == 0 else "additive" if i < 10 else "joint"
        penalty, norm = a.e8.LAMBDAS[source], float(np.linalg.norm(coefficients[i]))
        cost = 0.0 if penalty is None else penalty * float(np.square(coefficients[i]).sum()) / 2
        path.append({"candidate_index": i, "candidate": "off" if not i else family + f"_ridge_{penalty:g}",
                     "candidate_family": family, "source_candidate_index": source, "stationarity_space": "none" if not i else family,
                     "ridge_lambda": penalty, "fit_data_loss": 0.5, "fit_penalty": cost, "fit_objective": 0.5 + cost,
                     "stationarity_max_abs": None if not i else 0.0, "stationarity_relative_l2": None if not i else 0.0,
                     "val_mae_pooled": float(losses[i]), "coefficient_l2": norm, "fit_correction_rms": norm, "val_correction_rms": norm,
                     "gram_min_eigenvalue": 0.0, "gram_max_eigenvalue": 2.0, "residual_fit_mean": 0.5, "selected": i == chosen,
                     "n_additive_features": 5, "n_extension_features": 3})
    arrays = {"validation_age": age, "validation_base_age": off, "additive__coefficient_path": ca,
              "additive__validation_prediction_path": va, "out_selected__coefficient_path": coefficients,
              "out_selected__selected_coefficients": coefficients[chosen].copy(), "out_selected__validation_prediction_path": predicted}
    context = {"context_kind": "out_selected", "selected_candidate_index": chosen,
               "coefficient_path_sha256": a.e8.array_hash(coefficients), "selected_coefficients_sha256": a.e8.array_hash(coefficients[chosen]),
               "validation_prediction_path_sha256": a.e8.array_hash(predicted)}
    change = float(np.abs(predicted[chosen] - off).mean())
    row = {**path[chosen], "ridge_candidate_index": chosen, "correction_enabled": chosen != 0, "val_mae": float(losses[chosen]),
           "val_mae_cohort": float(losses[chosen]), "score_correction_rms": path[chosen]["fit_correction_rms"],
           "val_prediction_change_mae_years": change, "score_prediction_change_mae_years": change,
           "score_prediction_change_max_abs_years": change, "selected_fitted_parameters": 0 if not chosen else 5 if chosen < 10 else 8}
    baseline, baseline_pred = {"val_mae_pooled": 2.0}, {"first": 12.0, "second": 22.0}
    pred = {key: value + change for key, value in baseline_pred.items()}
    member = {"validation_rows": [0, 1], "validation_cohorts": ["cohort", "cohort"]}
    return arrays, context, path, row, baseline, pred, baseline_pred, widths, member


def metric_fixture():
    """Generate all180 outputs with intentionally unequal cohort and sample weights."""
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


def provenance_fixture(root):
    """Create explicit harmless source/completion documents without prediction files."""
    source = root / "src"; source.mkdir()
    sources = {}
    for name in ("graph_interaction_context_ac.py", "outside_pc_context_ac.py", "selection_metric_ac.py"):
        (source / name).write_bytes((a.e8.REPO / "src" / name).read_bytes())
        sources[name] = a.sha(source / name)
    for name in ("complementary_graph_context_ac.py", "complementary_products_ac.py"):
        (source / name).write_text("# Generated provenance fixture; never executed.\n")
        sources[name] = a.sha(source / name)
    launcher = root / "gpu_job.py"; launcher.write_text("# Generated launcher fixture; never executed.\n")
    run = root / "complementary_graph_context_ac_generated"; run.mkdir()
    command = ["python", str(source / "complementary_graph_context_ac.py"), "--out-tag", "_ac_generated"]
    config = {"status": "complete", "script_sha256": sources["complementary_graph_context_ac.py"], "source_sha256": sources,
              "helper_sha256": sources["complementary_products_ac.py"], "command": a.shlex.join(command), "out_tag": "_ac_generated",
              "created_at": "2026-11-08T23:00:01+00:00", "completed_at": "2026-11-08T23:00:02+00:00",
              "seeds": [0], "folds": [0], "arms": list(a.ARMS), "output_arms": list(a.ARMS), "completed_arm_units": 12,
              "ridge_path_rows": 115, "prediction_rows": 9900, "plan_sha256": a.PLAN_SHA, "e8_runner_sha256": a.E8_RUNNER_SHA,
              "k": 2000, "blas_threads": 4, "column_scale_floor": 1e-6, "ridge_grid": list(a.e8.LAMBDAS),
              "primary_arm": a.PRIMARY, "primary_selector": "sel_pooled", "neural_trajectories_per_unit": 1,
              "candidate_pool_size": 32, "discovery_rank_tolerance": 1e-10, "product_batch_size": 256,
              "discovery_seed_bases": [91000, 92000], "rewire_seed_bases": [70000, 80000], "swaps_per_edge": 10,
              "minimum_accepted_swaps": 1, "require_mutually_distinct_graphs": True, "ridge_path_rows_per_unit": 115,
              "context_records_per_unit": 7, "discovery_rows": 1, "environment": {"generated": True},
              "dependencies_sha256": a.e8.mapping_hash({k: v for k, v in sources.items() if k != "complementary_graph_context_ac.py"})}
    (run / "config.json").write_text(json.dumps(config))
    status = root / "status.json"
    status.write_text(json.dumps({"state": "completed", "returncode": 0, "timed_out": False, "command": command,
                                 "started_at": "2026-11-08T23:00:00+00:00", "finished_at": "2026-11-08T23:00:03+00:00",
                                 "deadline": "2026-11-09T00:00:00+00:00", "elapsed_seconds": 3.0}))
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"files": {"src/" + k: v for k, v in sources.items()}, "launcher_sha256": a.sha(launcher)}))
    return SimpleNamespace(run=run, scope="smoke", launcher_status=status, launcher_status_sha256=a.sha(status),
                           source_manifest=manifest, source_manifest_sha256=a.sha(manifest), source_root=source,
                           launcher_source=launcher, expected_script_sha256=sources["complementary_graph_context_ac.py"])


class E10AuditTests(unittest.TestCase):
    """Reject incorrect discovery, nested selection, metric weighting and completion claims."""

    def test_discovery_success_order_budget_and_ties(self):
        """Replay noncanonical S order, fewer-than32 O, exact ties and empty within pools."""
        for size, support, ties in ((2000, [3, 1, 9, 0], False), (18, [4, 1, 3, 0], True), (8, [3], False)):
            with self.subTest(size=size, support=support, ties=ties):
                names = np.asarray([f"cg{size-i:05d}" for i in range(size)])
                arrays, record = discovery_fixture(names, support, ties=ties)
                result = a.discovery_checks(arrays, record, np.asarray(support), "0", "0")
                self.assertEqual(result["outside_edges"], len(support))

    def test_discovery_mutations(self):
        """Reject changed pools, identities, scores, rank decisions, winners and U/pair maps."""
        names, support = np.asarray([f"cg{i:05d}" for i in range(80)]), np.asarray([5, 1, 3, 0], np.int64)
        original = discovery_fixture(names, support)
        for defect in ("pool", "id", "gain", "negative", "winner", "valid", "source_direction", "within_direction", "source_usage", "unique_U", "pair_duplicate", "rank", "json"):
            with self.subTest(defect=defect):
                arrays, record = copy.deepcopy(original)
                if defect == "pool": arrays["discovery_outside__source_positions"][[0, 1]] = arrays["discovery_outside__source_positions"][[1, 0]]
                elif defect == "id": arrays["discovery_outside__source_ids"][0] = "bad"
                elif defect == "gain": arrays["discovery_outside__gain"][0] += 0.1
                elif defect == "negative": arrays["discovery_outside__gain"][0] = -0.1
                elif defect == "winner": arrays["discovery_outside__selected"][:2] = [0, 1]
                elif defect == "valid": arrays["discovery_outside__valid"][0] = 0
                elif defect == "source_direction": arrays["discovery_outside__source_direction_used"][0] = 0
                elif defect == "within_direction": arrays["discovery_within_s__source_direction_used"][0] = 1
                elif defect == "source_usage": arrays["discovery_selected_source_degree"][0] += 1
                elif defect == "unique_U": arrays["discovery_outside_sources"] = np.repeat(arrays["discovery_outside_sources"][:1], len(arrays["discovery_outside_sources"]))
                elif defect == "pair_duplicate": arrays["discovery_within_pairs"] = np.concatenate((arrays["discovery_within_pairs"], arrays["discovery_within_pairs"][:1]))
                elif defect == "rank": arrays["discovery_d0_singular_retained"][0] = 0
                elif defect == "json":
                    records = [json.loads(v) for v in arrays["candidate_records_json"]]; records[0]["gain"] += 1
                    arrays["candidate_records_json"] = np.asarray([json.dumps(r) for r in records]); record["candidate_records_sha256"] = a.e8.array_hash(arrays["candidate_records_json"])
                with self.assertRaises(a.AuditError): a.discovery_checks(arrays, record, support, "0", "0")

    def test_nested_off_additive_and_joint(self):
        """Accept all three fitted subspaces and their exact selection/cache behavior."""
        for mode, selected in (("off", 0), ("additive", 4), ("joint", 10)):
            with self.subTest(mode=mode):
                result = a.nested_path_checks(*nested_fixture(mode))
                self.assertEqual(result["selected_index"], selected)

    def test_nested_path_corruptions(self):
        """Reject padded-common drift, incorrect selection, penalty, cache and stationarity tags."""
        for defect in ("padding", "cached_prediction", "chosen", "lambda", "mode", "space", "penalty", "objective", "validation_age", "nan", "source_index", "width"):
            with self.subTest(defect=defect):
                fixture = list(copy.deepcopy(nested_fixture("additive")))
                arrays, context, path, row = fixture[:4]
                if defect == "padding": arrays["out_selected__coefficient_path"][4, -1] = 0.1
                elif defect == "cached_prediction": arrays["out_selected__validation_prediction_path"][4, 0] += 0.1
                elif defect == "chosen": path[4]["selected"] = False
                elif defect == "lambda": path[4]["ridge_lambda"] = 3
                elif defect == "mode": path[4]["candidate_family"] = "joint"
                elif defect == "space": path[4]["stationarity_space"] = "joint"
                elif defect == "penalty": path[4]["fit_penalty"] += 1
                elif defect == "objective": path[4]["fit_objective"] += 1
                elif defect == "validation_age": arrays["validation_age"][0] += 0.1
                elif defect == "nan": path[4]["stationarity_relative_l2"] = float("nan")
                elif defect == "source_index": row["source_candidate_index"] = 3
                elif defect == "width": row["selected_fitted_parameters"] = 8
                with self.assertRaises(a.AuditError): a.nested_path_checks(*fixture)

    def test_off_scoring_identity(self):
        """A selected-off head cannot silently change a scoring prediction."""
        fixture = list(nested_fixture())
        fixture[5]["first"] += 1e-6
        with self.assertRaises(a.AuditError): a.nested_path_checks(*fixture)

    def test_complete_metrics_and_weighting(self):
        """Recompute all180 outputs and equal-cohort contributions with unequal cohort sizes."""
        config, tables, reported = metric_fixture()
        metrics, recomputed, _ = a.e8.audit_metrics(config, tables)
        self.assertTrue(metrics["valid"]); self.assertEqual(len(recomputed), 180)
        effects, differences = a.paired_checks(recomputed, reported)
        self.assertEqual(len(differences), 330)
        contributions = a.cohort_contributions(tables[0])
        for effect in effects:
            if effect["scope"] == "all" and effect["metric"] == "score_mae_cohort":
                total = sum(r["overall_mean_unit_contribution"] for r in contributions if r["reference"] == effect["reference"])
                self.assertAlmostEqual(total, effect["mean_difference"], places=12)
        broken = copy.deepcopy(tables); broken[0].pop()
        with self.assertRaises(a.AuditError): a.e8.audit_metrics(config, broken)
        changed = copy.deepcopy(reported); changed[0]["mean_diff"] += 1
        with self.assertRaises(a.AuditError): a.paired_checks(recomputed, changed)

    def test_fixed_six_comparator_screen(self):
        """All six controls and all seeds are mandatory; legacy square is not a seventh."""
        effects = [{"candidate": a.PRIMARY, "reference": reference, "metric": metric, "seed": seed, "mean_difference": -0.1}
                   for reference in a.ARMS if reference != a.PRIMARY for metric in ("score_mae", "score_mae_cohort") for seed in ("all", "0", "1", "2")]
        for row in effects:
            if row["reference"] == a.SQUARE: row["mean_difference"] = 1.0
        result = a.decision_screen(effects, "full")
        self.assertEqual({r["reference"] for r in result}, set(a.COMPARATORS))
        self.assertEqual(len(result), 6)
        self.assertTrue(all(r["candidate_passes_fixed_development_screen"] for r in result))
        self.assertEqual(a.decision_screen(effects, "smoke"), [])
        for reference in a.COMPARATORS:
            changed = copy.deepcopy(effects)
            next(r for r in changed if r["reference"] == reference and r["metric"] == "score_mae_cohort" and r["seed"] == "1")["mean_difference"] = 0.0
            self.assertFalse(any(r["candidate_passes_fixed_development_screen"] for r in a.decision_screen(changed, "full")))
        changed = copy.deepcopy(effects)
        next(r for r in changed if r["reference"] == a.BASELINE and r["metric"] == "score_mae" and r["seed"] == "all")["mean_difference"] = 0.01
        self.assertFalse(any(r["candidate_passes_fixed_development_screen"] for r in a.decision_screen(changed, "full")))

    def test_provenance_completion_and_drift(self):
        """Completion/source/recipe gates work before any prediction reader is called."""
        for defect in (None, "incomplete", "wrong_count", "wrong_pool", "source_drift", "wrong_command"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory(prefix="e10_audit_test_") as tmp:
                opts = provenance_fixture(Path(tmp))
                config = json.loads((opts.run / "config.json").read_text())
                if defect == "incomplete": config["status"] = "running"
                elif defect == "wrong_count": config["ridge_path_rows"] = 114
                elif defect == "wrong_pool": config["candidate_pool_size"] = 64
                elif defect == "source_drift": (opts.source_root / "complementary_products_ac.py").write_text("# changed\n")
                elif defect == "wrong_command": config["command"] += " --new-option"
                (opts.run / "config.json").write_text(json.dumps(config))
                with patch.object(a, "csv_rows", side_effect=AssertionError("prediction read before completion")):
                    if defect is None:
                        result = a.provenance(opts); self.assertEqual(result[1], {("0", "0")})
                    else:
                        with self.assertRaises(a.AuditError): a.provenance(opts)

    def test_closed_paths_refused(self):
        """The inherited closed-file guards apply before hash/open operations."""
        for name in ("/tmp/Data/runs_with_test_metrics/anything.csv", "/tmp/results/third_party/x/train_log_test.csv", "/tmp/q_hidden.log"):
            with self.subTest(name=name), self.assertRaises(a.AuditError): a.safe_path(name)


if __name__ == "__main__":
    unittest.main()
