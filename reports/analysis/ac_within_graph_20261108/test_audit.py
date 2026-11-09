"""Generated-only E9 audit checks, using the frozen E8 synthetic fixtures."""
import copy
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import audit as a

_original = sys.modules["audit"]
try:
    sys.modules["audit"] = a.e8
    _spec = importlib.util.spec_from_file_location("e9_frozen_e8_fixtures", a.E8_AUDITOR.with_name("test_audit.py"))
    fixtures = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(fixtures)
finally:
    sys.modules["audit"] = _original


def current_tables(tables):
    """Rename generated current-arm labels while retaining the historical numeric values."""
    output = []
    for table in tables:
        rows = []
        for original in table:
            row = dict(original)
            row["arm"] = a.E8_TO_CURRENT[row["arm"]]
            if "base_model" in row and row["arm"] != a.SQUARE:
                row["base_model"] = row["base_model"].replace("mlp_S_ridge_", "mlp_S_wc_ridge_")
            rows.append(row)
        output.append(rows)
    return tuple(output)


def centering_fixture(arrays, member):
    """Construct centering and complete-graph metadata from generated identities only."""
    labels = np.asarray(member["fit_cohorts"], dtype=str)
    unique, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    means = np.zeros((len(unique), 2000), dtype=np.float64)
    arrays.update(centering_cohort_labels=unique, centering_cohort_counts=counts.astype(np.int64),
                  centering_cohort_index=inverse.astype(np.int64), centering_cohort_means=means,
                  centering_post_means=means.copy(), centering_column_max_abs_cohort_mean=np.zeros(2000),
                  centering_cohort_max_abs_column_mean=np.zeros(len(unique)))
    record = {"seed": 0, "fold": 0, "centering_population": "all fitting rows; existing study_groups cohort labels",
              "n_centered_rows": len(labels), "n_centered_cohorts": len(unique), "cohort_labels": unique.tolist(),
              "cohort_counts": counts.tolist(), "singleton_cohorts": int((counts == 1).sum()), "singleton_rows": int((counts[inverse] == 1).sum()),
              "centering_max_abs_cohort_mean": 0.0, "centering_check_tolerance": 1e-10, "centering_max_abs_global_column_mean": 0.0,
              "centering_means_sha256": a.e8.array_hash(means), "centering_labels_sha256": a.e8.ordered_hash(labels),
              "centering_cohort_index_sha256": a.e8.array_hash(inverse.astype(np.int64)), "threshold": 0.45,
              "max_degree_before_symmetrization": 10, "graph_device": "cpu", "graph_dtype": "float64", "graph_torch_threads": 4,
              "aggregation_values": "original standardized values on fitting, validation and scoring rows"}
    for key in ("fitting_float64_sha256", "centered_fit_sha256", "prepared_fit_sha256", "prepared_validation_sha256",
                "prepared_scoring_sha256", "target_fit_sha256", "target_validation_sha256"):
        record[key] = "f" * 64
    for name in ("edges", "source_degree", "target_degree"):
        arrays[name + "_raw_e8"] = arrays[name + "_real"].copy()
        record["raw_e8_" + name + "_sha256"] = a.e8.array_hash(arrays[name + "_raw_e8"])
    edges = arrays["edges_real"]
    full = np.concatenate((edges, edges[:, ::-1]), axis=0)
    degree = np.bincount(full[:, 0], minlength=2000).astype(np.int64)
    for prefix, suffix in (("raw_full", "raw_e8"), ("centered_full", "wc")):
        arrays["full_edges_" + suffix] = full.copy()
        arrays["full_degree_" + suffix] = degree.copy()
        record.update({prefix + "_directed_edges": len(full), prefix + "_undirected_edges": len(full) // 2,
                       prefix + "_isolated_nodes": int((degree == 0).sum()), prefix + "_edges_sha256": a.e8.array_hash(full),
                       prefix + "_degree_sha256": a.e8.array_hash(degree)})
    arrays["full_edge_weights_wc"] = np.ones(len(full))
    record.update(raw_e8_outside_edge_count=len(edges), centered_outside_edge_count=len(edges), shared_outside_edge_count=len(edges),
                  shared_fraction_of_raw_outside=1.0, shared_fraction_of_centered_outside=1.0,
                  raw_e8_outside_isolated_anchors=0, centered_outside_isolated_anchors=0)
    for key in ("fit_rows_sha256", "validation_rows_sha256", "scoring_rows_sha256", "screen_sha256", "cpg_sha256_S",
                "cpg_sha256_O", "target_mean", "target_sd", "backbone_sha256", "base_best_epoch"):
        record[key] = member[key]
    return record


class E9AuditTests(unittest.TestCase):
    """Check changed-arm labeling, historical continuity and the frozen decision screen."""

    def test_label_mapping_and_inherited_metrics(self):
        """Normalize precisely seven changed arms while preserving all195 metric records."""
        config, previous = fixtures.metric_fixture()
        current = current_tables(previous)
        self.assertEqual(a.normalize_tables(current), previous)
        config["arms"] = list(a.ARMS)
        report, rows, _ = a.e8.audit_metrics(config, current)
        self.assertEqual(report["validated_arm_units"], 195)
        self.assertEqual(len(rows), 195)
        broken = copy.deepcopy(current)
        broken[0][0]["arm"] = "unexpected"
        with self.assertRaises(a.AuditError):
            a.normalize_tables(broken)

    def test_historical_square_and_initial_parity(self):
        """Reject changed unchanged-control predictions, metadata and initial MLP state."""
        with tempfile.TemporaryDirectory(prefix="e9_parity_") as temporary:
            _, _, _, _, units, predictions = fixtures.saved_unit_fixture(Path(temporary))
            for row in units:
                if row["arm"] in ("mlp_S__sel_pooled", "mlp_S__sel_cohort"):
                    row["initial_state_sha256"] = "a" * 64
            previous = (predictions, units, [])
            current = current_tables(previous)
            result = a.historical_parity(current, previous)
            self.assertTrue(result["valid"])
            self.assertEqual(result["square_prediction_rows"], 3)
            for defect in ("square_prediction", "square_lambda", "initial_state", "reference_support"):
                with self.subTest(defect=defect):
                    broken = copy.deepcopy(current)
                    if defect == "square_prediction":
                        next(row for row in broken[0] if row["arm"] == a.SQUARE)["pred"] += 0.1
                    elif defect == "square_lambda":
                        next(row for row in broken[1] if row["arm"] == a.SQUARE)["ridge_lambda"] = 10
                    elif defect == "initial_state":
                        next(row for row in broken[1] if row["arm"] == "mlp_S__sel_pooled")["initial_state_sha256"] = "b" * 64
                    else:
                        broken[1][0]["cpg_sha256_S"] = "b" * 16
                    with self.assertRaises(a.AuditError):
                        a.historical_parity(broken, previous)

    def test_historical_contrasts_and_fixed_screen(self):
        """Use matched historical units and require all five comparisons on all seeds."""
        _, previous = fixtures.metric_fixture()
        current = current_tables(previous)
        effects, differences = a.historical_effects(current[1], previous[1])
        self.assertEqual(len(effects), 16)
        self.assertEqual(len(differences), 60)
        self.assertTrue(all(row["difference"] == 0 for row in differences))
        generated = []
        for candidate in a.CANDIDATES:
            prefix = candidate.removesuffix("__sel_pooled")
            references = ["mlp_S__sel_pooled", prefix + "_rew0__sel_pooled", prefix + "_rew1__sel_pooled",
                          a.SQUARE, "E8:" + a.CURRENT_TO_E8[candidate]]
            for reference in references:
                for seed in ("all", "0", "1", "2"):
                    generated.append({"candidate": candidate, "reference": reference, "metric": "score_mae_cohort",
                                      "seed": seed, "mean_difference": -0.1})
            generated.append({"candidate": candidate, "reference": "mlp_S__sel_pooled", "metric": "score_mae",
                              "seed": "all", "mean_difference": 0.0})
        self.assertEqual(a.decision_screen(generated, "smoke"), [])
        self.assertTrue(all(row["candidate_passes_fixed_development_screen"] for row in a.decision_screen(generated, "full")))
        for defect in ("historical_tie", "one_seed_higher", "sample_higher"):
            with self.subTest(defect=defect):
                broken = copy.deepcopy(generated)
                if defect == "historical_tie":
                    target = next(row for row in broken if row["candidate"] == a.CANDIDATES[0]
                                  and row["reference"].startswith("E8:") and row["seed"] == "all")
                elif defect == "one_seed_higher":
                    target = next(row for row in broken if row["candidate"] == a.CANDIDATES[0] and row["seed"] == "1")
                else:
                    target = next(row for row in broken if row["candidate"] == a.CANDIDATES[0] and row["metric"] == "score_mae")
                target["mean_difference"] = 0.0 if defect == "historical_tie" else 0.001
                rows = a.decision_screen(broken, "full")
                self.assertTrue(all(not row["candidate_passes_fixed_development_screen"] for row in rows[:5]))
                self.assertTrue(all(row["candidate_passes_fixed_development_screen"] for row in rows[5:]))

    def test_centering_and_graph_corruptions(self):
        """Reject altered cohort labels, singleton residuals, graph extraction and overlaps."""
        with tempfile.TemporaryDirectory(prefix="e9_centering_") as temporary:
            data = fixtures.saved_unit_fixture(Path(temporary))
            member = data[0][0]
            member["fit_cohorts"] = ["fit_single", "fit_group", "fit_group", "fit_group"]
            with np.load(Path(temporary) / member["artifact_path"], allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            record = centering_fixture(arrays, member)
            a.centering_checks(arrays, record, member)
            a.centered_graph_checks(arrays, record, arrays["support_positions"])
            for defect in ("cohort", "singleton", "maximum", "threshold", "extraction", "degree", "overlap"):
                with self.subTest(defect=defect):
                    aa, rr = copy.deepcopy((arrays, record))
                    if defect == "cohort":
                        aa["centering_cohort_index"][0] = 0
                    elif defect == "singleton":
                        aa["centering_post_means"][1, 0] = 1
                    elif defect == "maximum":
                        rr["centering_max_abs_cohort_mean"] = 1
                    elif defect == "threshold":
                        rr["threshold"] = 0.5
                    elif defect == "extraction":
                        aa["edges_real"][0, 1] = 15
                    elif defect == "degree":
                        aa["full_degree_wc"][0] += 1
                    else:
                        rr["shared_outside_edge_count"] -= 1
                    with self.assertRaises(a.AuditError):
                        a.centering_checks(aa, rr, member)
                        a.centered_graph_checks(aa, rr, aa["support_positions"])

    def test_continuity_saved_array_roundtrip(self):
        """Require matching historical membership, raw graphs and square arrays."""
        with tempfile.TemporaryDirectory(prefix="e9_continuity_") as temporary:
            root = Path(temporary)
            old, new = root / "old", root / "new"
            old.mkdir()
            (new / "artifacts").mkdir(parents=True)
            data = fixtures.saved_unit_fixture(old)
            old_member = data[0][0]
            new_member = copy.deepcopy(old_member)
            with np.load(old / old_member["artifact_path"], allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            record = centering_fixture(arrays, new_member)
            destination = new / new_member["artifact_path"]
            np.savez_compressed(destination, **arrays)
            binding = {"artifact_path": new_member["artifact_path"], "artifact_sha256": a.sha(destination), "artifact_bytes": destination.stat().st_size}
            new_member.update(binding)
            record.update(binding)
            result = a.continuity_checks(new, old, [new_member], [old_member], [record], {("0", "0")})
            self.assertTrue(result["valid"])
            for defect in ("target", "backbone", "membership", "raw_edge", "square"):
                with self.subTest(defect=defect):
                    mm, rr, aa = copy.deepcopy((new_member, record, arrays))
                    if defect == "target":
                        mm["target_sd"] += 1
                    elif defect == "backbone":
                        mm["backbone_sha256"] = "c" * 64
                    elif defect == "membership":
                        mm["scoring_sample_ids"].reverse()
                    elif defect == "raw_edge":
                        aa["edges_raw_e8"][0, 1] = 15
                    else:
                        aa["square__column_scale"][0] += 1
                    np.savez_compressed(destination, **aa)
                    with self.assertRaises(a.AuditError):
                        a.continuity_checks(new, old, [mm], [old_member], [rr], {("0", "0")})

    def test_incomplete_gate_precedes_scores(self):
        """Incomplete E9 config cannot open historical or current predictions."""
        with tempfile.TemporaryDirectory(prefix="e9_gate_") as temporary:
            root = Path(temporary)
            (root / "config.json").write_text('{"status":"running"}')
            opts = SimpleNamespace(run=root, output_dir=root.parent / (root.name + "_audit"))
            with patch.object(a, "csv_rows", side_effect=AssertionError("prediction read")):
                with self.assertRaisesRegex(a.AuditError, "incomplete"):
                    a.execute(opts)

    def test_historical_cohort_weighting(self):
        """Give a small cohort equal cohort weight, without pooling all sample rows."""
        _, previous = fixtures.metric_fixture()
        current = current_tables(previous)
        changed = next(row for row in current[0] if row["arm"] == a.CANDIDATES[0]
                       and row["seed"] == row["fold"] == 0 and row["SampleID"] == "2")
        changed["pred"] += 0.3
        rows = a.historical_contributions(current[0], previous[0])
        self.assertAlmostEqual(sum(r["overall_mean_unit_contribution"] for r in rows if r["candidate"] == a.CANDIDATES[0]), 0.3 / 2 / 15)

    def test_generated_complete_pipeline(self):
        """Exercise saved-array/CSV/report paths with explicitly injected toy provenance."""
        with tempfile.TemporaryDirectory(prefix="e9_complete_") as temporary:
            root = Path(temporary)
            old, new = root / "old", root / "new"
            old.mkdir()
            (new / "artifacts").mkdir(parents=True)
            members, graphs, contexts, paths, units, predictions = fixtures.saved_unit_fixture(old)
            for row in units:
                if row["arm"] in ("mlp_S__sel_pooled", "mlp_S__sel_cohort"):
                    row["initial_state_sha256"] = "a" * 64
            summaries = [{"arm": row["arm"], "n_units": 1, "score_mae_mean": row["score_mae"],
                          "score_mae_cohort_mean": row["score_mae_cohort"], "score_mae_std": None,
                          "score_mae_cohort_std": None} for row in units]
            current_pred, current_units, current_summary = current_tables((predictions, units, summaries))
            current_members, current_graphs, current_contexts = copy.deepcopy((members, graphs, contexts))
            with np.load(old / members[0]["artifact_path"], allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            center = centering_fixture(arrays, current_members[0])
            destination = new / current_members[0]["artifact_path"]
            np.savez_compressed(destination, **arrays)
            binding = {"artifact_path": current_members[0]["artifact_path"], "artifact_sha256": a.sha(destination), "artifact_bytes": destination.stat().st_size}
            for row in [*current_members, *current_graphs, *current_contexts, *current_units, center]:
                row.update(binding)
            current_paths = a.restore_records(paths)
            current_pairs = a.restore_records(fixtures.paired_fixture(units))
            for folder, tables in ((old, (("predictions.csv.gz", predictions), ("units.csv", units), ("summary.csv", summaries), ("ridge_path.csv", paths))),
                                   (new, (("predictions.csv.gz", current_pred), ("units.csv", current_units), ("summary.csv", current_summary),
                                          ("ridge_path.csv", current_paths), ("paired.csv", current_pairs)))):
                for name, table in tables:
                    fixtures.save_table(folder / name, table)
            (old / "memberships.jsonl").write_text(json.dumps(members[0]) + "\n")
            for name, rows in (("memberships.jsonl", current_members), ("graphs.jsonl", current_graphs),
                               ("contexts.jsonl", current_contexts), ("centering.jsonl", [center])):
                (new / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
            config = {"arms": list(a.ARMS), "seeds": [0], "folds": [0], "prediction_rows": len(predictions), "ridge_path_rows": 80}
            (old / "config.json").write_text("{}")
            (new / "config.json").write_text(json.dumps(config))
            e4_hashes = {name: a.sha(old / name) for name in ("config.json", "predictions.csv.gz", "units.csv", "summary.csv")}
            old_hashes = {**e4_hashes, **{name: a.sha(old / name) for name in ("memberships.jsonl", "ridge_path.csv", members[0]["artifact_path"])}}
            status, manifest, old_audit = root / "status.json", root / "manifest.json", root / "old_audit.json"
            for path in (status, manifest, old_audit):
                path.write_text("{}")
            evidence = {"config_sha256": a.sha(new / "config.json"), "source_sha256": {},
                        "launcher_status_sha256": a.sha(status), "source_manifest_sha256": a.sha(manifest)}
            opts = SimpleNamespace(run=new, output_dir=root / "audit", scope="smoke", e4_run=old, e8_run=old,
                                   launcher_status=status, source_manifest=manifest, source_root=root, e8_audit=old_audit)
            with patch.object(a, "provenance", return_value=(config, {("0", "0")}, evidence)), \
                    patch.object(a.e8, "reference_evidence", return_value={"input_sha256": e4_hashes}), \
                    patch.object(a, "e8_evidence", return_value={"input_sha256": old_hashes}), \
                    patch.object(a, "E8_AUDIT_SHA", a.sha(old_audit)), contextlib.redirect_stdout(io.StringIO()):
                result = a.execute(opts)
            self.assertTrue(result["valid"])
            self.assertEqual(result["E8_references"]["square_prediction_rows"], 3)
            self.assertEqual(len(a.csv_rows(opts.output_dir / "paired_effects.csv")), 104)
            self.assertFalse((opts.output_dir / "decision_screen.csv").exists())


if __name__ == "__main__":
    unittest.main()
