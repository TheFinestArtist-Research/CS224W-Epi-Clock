"""Focused standard-library checks for the zr aggregate-only results catalog."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import build_results_index_zr as catalog


class ResultsIndexZrTests(unittest.TestCase):
    """Check safety boundaries, complete coverage and source-backed numeric citations."""

    def test_zr_closed_and_untrusted_sources_are_denied(self):
        """No closed file or non-permitted third-party artifact can be loaded."""
        paths = ["results/third_party/graphage_lso/train_log_f0.csv",
                 "results/third_party/relage_lso/history_f0.json",
                 "results/q_watcher.log", "results/third_party/file_orders/windows_listdir.txt",
                 "results/third_party/graphage/analysis/metrics.csv",
                 "../Data/runs_with_test_metrics/history.json",
                 "results/../secret.csv", "/results/table.csv"]
        for path in paths:
            with self.subTest(path=path):
                self.assertFalse(catalog.allowed(path))
                with patch.object(Path, "read_bytes", side_effect=AssertionError("must not open")):
                    with self.assertRaises(ValueError):
                        catalog.Sources().read(path)

    def test_zr_only_permitted_third_party_aggregates_pass(self):
        """Allowed summary/stalled JSONs and the three LSO analysis CSVs remain available."""
        for path in ["results/third_party/graphage_lso/summary_f0_real.json",
                     "results/third_party/relage_lso/stalled_f0_none.json",
                     "results/third_party/graphage_lso/analysis/metrics.csv",
                     "results/third_party/graphage_seq_lso/analysis/paired.csv"]:
            self.assertTrue(catalog.allowed(path), path)

    def test_zr_numbers_are_raw_csv_citations(self):
        """Formatting preserves the raw source value and a zero-based record key."""
        with tempfile.TemporaryDirectory(prefix="zr_index_test_") as folder:
            root = Path(folder)
            (root / "results").mkdir()
            (root / "results/example.csv").write_text("model,mae\nenet,1.23456789\n", encoding="utf-8")
            with patch.object(catalog, "ROOT", root):
                sources = catalog.Sources()
                self.assertEqual(sources.number("results/example.csv", 0, "mae"), "1.235")
                self.assertEqual(sources.claims[0]["raw"], "1.23456789")

    def test_zr_nonfinite_headline_is_rejected(self):
        """Do not silently print an undefined point estimate."""
        with tempfile.TemporaryDirectory(prefix="zr_index_nan_") as folder:
            root = Path(folder)
            (root / "results").mkdir()
            (root / "results/example.csv").write_text("model,mae\nenet,nan\n", encoding="utf-8")
            with patch.object(catalog, "ROOT", root):
                with self.assertRaises(ValueError):
                    catalog.Sources().number("results/example.csv", 0, "mae")

    def test_zr_snapshot_validates(self):
        """Reread all raw CSV cells and hashes and validate every link."""
        data = json.loads((catalog.ROOT / catalog.CATALOG).read_text(encoding="utf-8"))
        text = (catalog.ROOT / catalog.INDEX).read_text(encoding="utf-8")
        report = catalog.validate(data, text)
        self.assertTrue(report["csv_claims_match"])
        self.assertTrue(report["complete_unique_directory_coverage"])

    def test_zr_all_tracked_directories_are_covered_once(self):
        """Cross-check with Git's directory-only tree, independent of ripgrep inventory."""
        tracked = set(catalog.git("ls-tree", "-r", "-d", "--name-only", "HEAD", "--", "results").splitlines())
        tracked.discard("results")
        data = json.loads((catalog.ROOT / catalog.CATALOG).read_text(encoding="utf-8"))
        indexed = [row["folder"] for row in data["entries"]]
        self.assertEqual(len(indexed), len(set(indexed)))
        self.assertTrue(tracked <= set(indexed))
        self.assertEqual(set(indexed) - tracked, {"results/index_audit_zr"} - tracked)

    def test_zr_no_smoke_mae_copied(self):
        """The user's smoke-output restriction applies to both index and numeric ledger."""
        data = json.loads((catalog.ROOT / catalog.CATALOG).read_text(encoding="utf-8"))
        row = next(e for e in data["entries"] if e["folder"] == "results/gnn_pilot_zr_smoke")
        self.assertIn("No smoke MAE copied", row["headline"])
        self.assertFalse(any("gnn_pilot_zr_smoke" in c["source"] for c in data["claims"]))

    def test_zr_unknown_folder_is_not_guessed(self):
        """A new unclassified experiment must receive an explicit mapping."""
        with self.assertRaises(ValueError):
            catalog.entry("results/unknown_experiment_zr", [], catalog.Sources())

    def test_zr_tampered_numeric_citation_fails(self):
        """Reject a catalog whose raw numeric claim differs from the source CSV."""
        data = json.loads((catalog.ROOT / catalog.CATALOG).read_text(encoding="utf-8"))
        altered = copy.deepcopy(data)
        claim = next(c for c in altered["claims"] if c["kind"] == "cell")
        claim["raw"] = "98765.4321"
        with self.assertRaises(ValueError):
            catalog.validate(altered, (catalog.ROOT / catalog.INDEX).read_text(encoding="utf-8"))

    def test_zr_existing_snapshot_never_overwritten(self):
        """A second normal build stops before reading or writing any sources."""
        with patch.object(sys, "argv", ["build_results_index_zr.py"]):
            with patch.object(catalog, "inventory", side_effect=AssertionError("must not run")):
                with self.assertRaises(FileExistsError):
                    catalog.main()


if __name__ == "__main__":
    unittest.main()
