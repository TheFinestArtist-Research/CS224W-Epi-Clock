"""Generated-only source, grouped-objective and diagnostic serialization checks."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
import masked_probe_active_ac as helper
import masked_probe_polished_ac as old

_spec = importlib.util.spec_from_file_location("e16_active_diagnostic_under_test", HERE / "diagnose_two_targets.py")
diag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diag)


def expect_error(function, text):
    """Require a named structural rejection without hiding unexpected success."""
    try:
        function()
    except (ValueError, FloatingPointError) as error:
        assert text in str(error), (text, str(error))
        return
    raise AssertionError("expected rejection")


def fixture(folder):
    """Build fitting-only synthetic data with a fallback inside a shared target group."""
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(7001601)
    raw = rng.uniform(.2, .8, (40, 24)).astype(np.float32)
    raw[:, 2] = .25
    raw[0, 1] = np.nan
    global_columns = rng.permutation(np.arange(24, dtype=np.int64) * 13 + 100)
    _, ref, _ = old.fit_reference(raw, global_columns, np.arange(40, dtype=np.int64))
    z, observed = old.base.normalize(raw, ref["ref__mean"], ref["ref__scale"])
    targets = np.asarray([0, 2, 1], dtype=np.int64)
    available = np.arange(3, 24, dtype=np.int64)
    panel = {"target_cpgs": [diag.TARGET_NAMES[0], "generated_constant", diag.TARGET_NAMES[1]]}
    problems = [diag.grouped_problem(old.base, ref, z, observed, panel, available, targets, name) for name in diag.TARGET_NAMES]
    first_id, last_id = problems[0][5], problems[1][5]
    warning = {**first_id, "target_y_sha256": first_id["y_centered_sha256"],
               "target_observed_mask_sha256": first_id["target_observed_sha256"]}
    exhaustion = {"status": "first_exhaustion_captured", "diagnostic_only": True, "no_query_caches_or_outcomes_read": True,
                  "identity": {**last_id, "n_target_observed": last_id["n_observed_target"]},
                  "X_centered_sha256": last_id["X_centered_sha256"], "y_centered_sha256": last_id["y_centered_sha256"],
                  "gram_sha256": last_id["gram_sha256"]}
    raw_path, ref_path = folder / "raw_fit.npz", folder / "reference.npz"
    np.savez(raw_path, raw_beta_F=raw)
    np.savez(ref_path, **ref)
    provenance = {"raw_fit_sha256": diag.sha(raw_path), "reference_sha256": diag.sha(ref_path), "generated_only": True}
    first = {"diagnostic_only": True, "no_query_caches_or_outcomes_read": True,
             "status": "stopped_at_first_recorded_warning", "fitting_cache_sha256": provenance["raw_fit_sha256"],
             "reference_sha256": provenance["reference_sha256"]}
    summary_path, warning_path, exhaust_path = [folder / name for name in ("first_summary.json", "warning.json", "exhaustion.json")]
    for path, value in ((summary_path, first), (warning_path, warning), (exhaust_path, exhaustion)):
        diag.save_json(path, value)
    failed = folder / "incomplete_generated_parent"; failed.mkdir()
    for name in ("config.json", "failure.json", "masks.jsonl"):
        (failed / name).write_text("{}\n")
    argv = ["--active-helper-sha256", diag.sha(REPO / "src/masked_probe_active_ac.py"),
            "--failed-run", str(failed), "--raw-fit", str(raw_path), "--reference", str(ref_path),
            "--first-capture-summary", str(summary_path), "--first-capture-warning", str(warning_path),
            "--exhaustion-summary", str(exhaust_path), "--out", str(folder / "diagnostic")]
    args = diag.build_parser().parse_args(argv)
    prepare, production, audit, sources, dependencies = diag.load_sources(args)
    key = str(Path(diag.__file__).resolve().relative_to(diag.REPO))
    args.expected_script_sha256, args.expected_dependencies_sha256 = sources[key], dependencies
    prepared_return = (old, audit, raw, ref, z, observed, panel, available, targets, provenance)
    patched_shas = {"FIRST_SUMMARY_SHA": diag.sha(summary_path), "FIRST_WARNING_SHA": diag.sha(warning_path),
                    "EXHAUSTION_SHA": diag.sha(exhaust_path)}
    return args, prepare, production, audit, prepared_return, problems, patched_shas


def run_checks(folder):
    """Exercise the real serializer with synthetic fitting arrays and no project values."""
    started = time.monotonic()
    args, prepare, production, audit, prepared_return, problems, patched_shas = fixture(folder)
    checks = []
    assert problems[0][5]["group_target_count"] == 2 and problems[1][5]["group_target_count"] == 1
    assert np.array_equal(problems[0][6]["group_member_target_indices"], [0, 1])
    assert not np.array_equal(problems[0][4], np.sort(problems[0][4]))
    reference = prepared_return[3]
    assert np.array_equal(problems[0][4], reference["ref__global_columns"][prepared_return[7]])
    for problem in problems:
        row_mask = prepared_return[5][:, problem[5]["target_position"]]
        members = problem[6]["group_member_target_indices"]
        ygroup = np.ascontiguousarray(prepared_return[4][row_mask][:, prepared_return[8][members]])
        _, centered = old.base.center_columns(ygroup)
        grouped_cross = problem[0].T @ centered
        local = int(np.flatnonzero(members == problem[5]["target_index"])[0])
        assert np.array_equal(problem[3], grouped_cross[:, local])
    checks.append("exact_grouped_cross_includes_fallback_and_preserves_permuted_global_ids")
    fake_prepare = SimpleNamespace(prepare=mock.Mock(return_value=prepared_return))
    with mock.patch.multiple(diag, **patched_shas):
        prepared = diag.prepare_inputs(args, fake_prepare)
        for problem in problems:
            diag.verify_capture_identity(problem[5], prepared[-2], prepared[-1])
        original_first = args.first_capture_summary.read_bytes()
        args.first_capture_summary.write_bytes(original_first + b" ")
        fake_prepare.prepare.reset_mock()
        expect_error(lambda: diag.prepare_inputs(args, fake_prepare), "metadata pin differs")
        fake_prepare.prepare.assert_not_called()
        args.first_capture_summary.write_bytes(original_first)
    checks.append("capture_metadata_bound_before_preparation")
    output = io.StringIO()
    with mock.patch.object(sys, "argv", [str(diag.ENTRYPOINT), "--describe", "--active-helper-sha256",
                                        args.active_helper_sha256]), contextlib.redirect_stdout(output):
        runpy.run_path(str(diag.ENTRYPOINT), run_name="__main__")
    description = json.loads(output.getvalue())
    assert description["fitting_values_read"] is False
    assert all(name.startswith(("src/", "reports/analysis/")) for name in description["source_sha256"])
    assert "src/diagnose_masked_probe_active_ac.py" in description["source_sha256"]
    assert not any(".venv" in name for name in description["source_sha256"])
    checks.append("actual_src_entry_wrapper_and_bounded_first_party_source_closure")
    bad = SimpleNamespace(**vars(args)); bad.expected_script_sha256 = "0" * 64
    with mock.patch.object(diag, "prepare_inputs", side_effect=AssertionError("early fitting read")) as blocked:
        expect_error(lambda: diag.run(bad), "frozen diagnostic/dependency pins")
        blocked.assert_not_called()
    assert not args.out.exists()
    checks.append("source_gate_precedes_fitting_input_read")
    calls = []
    original_fit = production.fit_en_alpha

    def spy(x, y, gram, alpha, initial, source_ids, cross):
        """Capture only generated path inputs and returned accepted coefficients."""
        if len(calls) % 4 == 0:
            assert np.array_equal(initial, np.zeros_like(initial))
        else:
            assert np.array_equal(initial, calls[-1]["coefficient"])
        result = original_fit(x, y, gram, alpha, initial, source_ids, cross)
        calls.append({"initial": initial.copy(), "coefficient": result[0].copy(), "source_ids": source_ids.copy(), "cross": cross.copy()})
        return result

    loaded = (prepare, production, audit, *diag.load_sources(args)[3:])
    with mock.patch.multiple(diag, **patched_shas), mock.patch.object(diag, "load_sources", return_value=loaded), \
         mock.patch.object(prepare, "prepare", return_value=prepared_return), mock.patch.object(production, "fit_en_alpha", side_effect=spy):
        result = diag.run(args)
    assert len(calls) == 8 and result["path_count"] == 8 and result["target_count"] == 2
    assert result["captured_coefficients_loaded"] is False and result["no_query_caches_or_outcomes_read"] is True
    for target_index, record in enumerate(result["targets"]):
        for candidate in range(4):
            assert np.array_equal(calls[4 * target_index + candidate]["source_ids"], problems[target_index][4])
            assert np.array_equal(calls[4 * target_index + candidate]["cross"], problems[target_index][3])
        artifact = args.out / (record["target_cpg"] + "_path.npz")
        assert diag.sha(artifact) == result["artifacts"][artifact.name]["sha256"]
        with np.load(artifact, allow_pickle=False) as saved:
            assert not any(saved[key].dtype.kind == "O" for key in saved.files)
            assert np.array_equal(saved["initial_coefficient"], np.zeros(len(saved["initial_coefficient"])))
        assert (args.out / "diagnostic_summary.json").stat().st_mtime_ns >= artifact.stat().st_mtime_ns
    checks.append("actual_two_target_eight_path_zero_start_warm_start_and_numeric_serialization")
    expect_error(lambda: diag.run(args), "fresh diagnostic directory")
    checks.append("completed_diagnostic_outputs_immutable")
    failed_args = SimpleNamespace(**vars(args)); failed_args.out = folder / "diagnostic_failure"
    with mock.patch.multiple(diag, **patched_shas), mock.patch.object(diag, "load_sources", return_value=loaded), \
         mock.patch.object(prepare, "prepare", return_value=prepared_return), \
         mock.patch.object(production, "fit_en_alpha", side_effect=FloatingPointError("generated solver stop")):
        expect_error(lambda: diag.run(failed_args), "generated solver stop")
    assert not (failed_args.out / "diagnostic_summary.json").exists()
    assert json.loads((failed_args.out / "failure.json").read_text())["status"] == "incomplete"
    checks.append("failed_path_never_writes_success_summary")
    return {"valid": True, "generated_only": True, "check_count": len(checks), "checks": checks,
            "elapsed_seconds": time.monotonic() - started, "fixture": str(folder),
            "diagnostic_sha256": diag.sha(diag.__file__), "test_sha256": diag.sha(__file__),
            "source_sha256": result["source_sha256"], "summary_sha256": diag.sha(args.out / "diagnostic_summary.json")}


def main():
    """Run one bounded generated suite; the caller records whole-process duration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4), contextlib.redirect_stdout(io.StringIO()):
        result = run_checks(args.fixture_dir)
    diag.save_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
