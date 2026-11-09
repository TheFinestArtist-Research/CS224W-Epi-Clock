"""Generated-only numerical-revision serialization and provenance checks."""
from __future__ import annotations
import argparse
import ast
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from unittest import mock
import numpy as np
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
import masked_probe_active_context_ac as runner
import masked_probe_active_ac as helper


def expect_error(function, text=None):
    """Require a failing guard without suppressing unexpected success."""
    try:
        function()
    except (ValueError, FloatingPointError, FileExistsError) as error:
        if text is not None:
            assert text in str(error), (text, str(error))
        return
    raise AssertionError("expected structural failure")


def make_fixture(folder):
    """Create synthetic raw data, indexes and a hash-bound generated parent."""
    folder.mkdir(parents=True, exist_ok=False)
    data = folder / "processed"; data.mkdir()
    n_fit, n_val, n_score, width = 40, 12, 10, 24
    rng = np.random.Generator(np.random.PCG64(601603))
    latent = rng.normal(size=(n_fit + n_val + n_score, 4))
    raw = (.5 + .18 * np.tanh(.8 * latent[:, np.arange(width) % 4] + .55 * rng.normal(size=(len(latent), width)))).astype(np.float32)
    raw[rng.random(raw.shape) < .025] = np.nan
    raw[:n_fit, 0] = np.float32(.25); raw[-1, :] = np.nan
    first_mask = np.random.Generator(np.random.PCG64(251000)).permutation(width)[:3]
    raw[n_fit:n_fit + n_val // 2, first_mask[0]] = np.nan
    np.save(data / runner.FILE_NAMES[0], raw, allow_pickle=False)
    (data / runner.FILE_NAMES[2]).write_text("\n".join(f"cg_generated_{i}" for i in range(width)) + "\n")
    (data / runner.FILE_NAMES[1]).write_text("SampleID\tUnusedAge\n" + "".join(f"generated_{i}\t999\n" for i in range(len(raw))))
    file_info = {}
    for name in runner.FILE_NAMES:
        path = data / name; stat = path.stat()
        item = {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "device": stat.st_dev, "inode": stat.st_ino}
        if name == runner.FILE_NAMES[0]:
            import hashlib
            item["first_128_bytes_sha256"] = hashlib.sha256(path.read_bytes()[:128]).hexdigest()
        else:
            item["sha256"] = runner.sha256(path)
        file_info[name] = item
    metadata = folder / "input_metadata.json"
    runner.write_json(metadata, {"scope": "generated metadata only", "files": file_info})
    parent = folder / "sample_retrieval_context_ac_generated_parent"; parent.mkdir()
    (parent / "artifacts").mkdir()
    members = []
    for seed, fold in runner.axes("full"):
        columns = np.roll(np.arange(width), seed * 5 + fold)
        member = {"seed": seed, "fold": fold, "screen_global_columns": columns.tolist(),
                  "screen_cpgs": [f"cg_generated_{i}" for i in columns], "support_positions": list(range(width - 1, -1, -1))}
        for role, rows in (("fit", range(n_fit)), ("validation", range(n_fit, n_fit + n_val)),
                           ("scoring", range(n_fit + n_val, len(raw)))):
            rows = list(rows)
            member[role + "_rows"] = rows
            member[role + "_sample_ids"] = [f"generated_{i}" for i in rows]
            member[role + "_cohorts"] = [role + str(i >= len(rows) // 2) for i in range(len(rows))]
        artifact = f"artifacts/unit_s{seed}_f{fold}.npz"
        np.savez(parent / artifact, generated=np.asarray([seed, fold], dtype=np.int64))
        member.update(artifact_path=artifact, artifact_sha256=runner.sha256(parent / artifact))
        members.append(member)
    runner.write_jsonl(parent / "memberships.jsonl", members)
    sources = {"sample_retrieval_context_ac.py": runner.E14_RUNNER_SHA, "sample_retrieval_ac.py": runner.E14_HELPER_SHA}
    dependencies_sha = runner.mapping_hash({k: v for k, v in sources.items() if k != "sample_retrieval_context_ac.py"})
    config = {"status": "complete", "seeds": [0, 1, 2], "folds": list(range(5)), "completed_arm_units": 195,
              "prediction_rows": 192387, "alpha_path_rows": 945, "ridge_path_rows": 150, "script_sha256": runner.E14_RUNNER_SHA,
              "plan_sha256": runner.E14_PLAN_SHA, "source_sha256": sources, "dependencies_sha256": dependencies_sha,
              "command": "python synthetic_e14.py", "created_at": "2026-11-09T00:00:01+00:00", "completed_at": "2026-11-09T00:00:02+00:00"}
    runner.write_json(parent / "config.json", config)
    for name in runner.expected_parent_files():
        if not (parent / name).exists():
            (parent / name).write_text("generated_unused_parent_evidence\n")
    status = folder / "parent_launcher.json"
    runner.write_json(status, {"state": "completed", "returncode": 0, "timed_out": False,
                              "command": ["python", "synthetic_e14.py"], "started_at": "2026-11-09T00:00:00+00:00",
                              "finished_at": "2026-11-09T00:00:03+00:00"})
    audit = folder / "parent_audit.json"
    runner.write_json(audit, {"valid": True, "scope": "full", "fixed_screen_evaluated": True, "arm_units": 195,
                             "prediction_rows": 192387, "alpha_path_rows": 945, "ridge_path_rows": 150,
                             "auditor_sha256": runner.E14_AUDITOR_SHA, "run": str(parent),
                             "input_sha256": {name: runner.sha256(parent / name) for name in sorted(runner.expected_parent_files())},
                             "provenance": {"completed_before_prediction_read": True, "plan_sha256": runner.E14_PLAN_SHA,
                                            "source_sha256": sources, "launcher_status_sha256": runner.sha256(status)}})
    return {"folder": folder, "data": data, "metadata": metadata, "parent": parent, "audit": audit, "status": status,
            "overrides": {"N_SCREEN": width, "N_MASK": 3, "EXPECTED_TARGETS": {"full": 135, "smoke": 9},
                          "EXPECTED_SCORING_VALUES": {"full": 6300, "smoke": 420}, "E14_AUDIT_SHA": runner.sha256(audit),
                          "INPUT_METADATA_SHA": runner.sha256(metadata), "E14_DEPENDENCIES_SHA": dependencies_sha}}


def arguments(fixture, output, scope="full"):
    """Build the production CLI with explicit synthetic provenance pins."""
    desc = runner.describe()
    return ["--scope", scope, "--out", str(output), "--e14-run", str(fixture["parent"]), "--e14-audit", str(fixture["audit"]),
            "--e14-audit-sha256", runner.E14_AUDIT_SHA, "--e14-launcher-status", str(fixture["status"]),
            "--input-metadata", str(fixture["metadata"]), "--input-metadata-sha256", runner.INPUT_METADATA_SHA,
            "--processed-dir", str(fixture["data"]), "--expected-script-sha256", desc["source_sha256"]["masked_probe_active_context_ac.py"],
            "--expected-dependencies-sha256", desc["dependencies_sha256"]]


def quiet_main(args):
    """Capture routine CLI JSON while preserving returned artifact identities."""
    with contextlib.redirect_stdout(io.StringIO()):
        return runner.main(args)


def run_checks(fixture_dir=None):
    """Exercise actual main serialization and leakage/provenance boundaries."""
    started = time.perf_counter()
    path = Path(fixture_dir) if fixture_dir else Path(tempfile.mkdtemp(prefix="e16_active_runner_parent_")) / "fixture"
    fixture = make_fixture(path)
    checks = []
    original_tree = ast.parse((REPO / "src/masked_probe_context_ac.py").read_text())
    revised_tree = ast.parse((REPO / "src/masked_probe_active_context_ac.py").read_text())
    original_functions = {node.name: node for node in original_tree.body if isinstance(node, ast.FunctionDef)}
    revised_functions = {node.name: node for node in revised_tree.body if isinstance(node, ast.FunctionDef)}
    for name in ("load_parent", "validate_inputs", "make_masks", "extract_inputs", "verify_selected_inputs",
                 "score_panel", "choose_candidate", "fit_and_select", "scoring_predictions", "write_metrics"):
        assert ast.dump(original_functions[name]) == ast.dump(revised_functions[name]), name
    checks.append("original_preparation_selection_prediction_and_metric_pipeline_unchanged")
    truth = np.asarray([[0., np.nan], [0., .8], [1., .2]])
    pred = np.asarray([[1., .5], [1., .3], [0., .2]])
    result = runner.score_panel(truth, pred, ["a", "a", "b"], np.ones(2), np.zeros(2), {}, True)
    assert abs(result[0]["primary_mse"] - .5625) < 1e-15 and abs(result[0]["sample_weighted_mse"] - .65) < 1e-15
    assert len(result[1]) == 4 and len(result[3]) == 2
    expect_error(lambda: runner.score_panel(np.full((3, 2), np.nan), pred, ["a", "a", "b"], np.ones(2), np.zeros(2), {}), "unscorable")
    checks.append("fixed_target_cohort_weighting_and_unscorable_guard")
    selected = runner.choose_candidate([{"candidate_index": i, "primary_mse": 1.} for i in (4, 3, 0, 2, 1)])
    assert selected["candidate_index"] == 0 and selected["exact_tie_count"] == 5
    selected = runner.choose_candidate([{"candidate_index": i, "primary_mse": 2. if i == 0 else 1.} for i in (4, 3, 0, 2, 1)])
    assert selected["candidate_index"] == 1
    checks.append("means_first_and_numerical_exact_ties")
    description = runner.describe()
    assert set(description["source_sha256"]) == {"config.py", "masked_probe_ac.py", "masked_probe_polished_ac.py", "masked_probe_active_ac.py", "masked_probe_active_context_ac.py"}
    assert description["original_plan_sha256"] == runner.ORIGINAL_PLAN_SHA and description["original_e16_complete"] is False
    with mock.patch.object(runner, "ORIGINAL_HELPER_SHA", "0" * 64):
        expect_error(runner.describe, "original E16 helper changed")
    with mock.patch.object(runner, "PRIOR_POLISHED_HELPER_SHA", "0" * 64):
        expect_error(runner.describe, "prior polished E16 helper changed")
    checks.append("original_helper_and_revised_transitive_sources_bound")
    with mock.patch.multiple(runner, **fixture["overrides"]), threadpool_limits(limits=4):
        output = path / "masked_probe_active_context_ac_generated_full"
        args = arguments(fixture, output)
        with mock.patch.object(runner, "extract_inputs", side_effect=AssertionError("preflight extracted values")):
            preflight = quiet_main(args + ["--preflight-only"])
        assert preflight["beta_values_extracted"] is False and not output.exists()
        checks.append("source_metadata_preflight_does_not_extract_beta")
        bad_args = list(args); bad_args[bad_args.index("--expected-script-sha256") + 1] = "0" * 64
        expect_error(lambda: quiet_main(bad_args), "pins")
        assert not output.exists()
        checks.append("frozen_source_gate_precedes_output")
        copied = path / "corrupt_parent"; shutil.copytree(fixture["parent"], copied)
        (copied / "summary.csv").write_text("corruption\n")
        expect_error(lambda: runner.load_parent(copied, fixture["audit"], runner.E14_AUDIT_SHA, fixture["status"]), "parent file changed")
        linked = path / "linked_parent"; linked.symlink_to(fixture["parent"], target_is_directory=True)
        expect_error(lambda: runner.load_parent(linked, fixture["audit"], runner.E14_AUDIT_SHA, fixture["status"]), "symlink")
        checks.append("all_parent_files_and_lexical_symlinks_fail_closed")
        result = quiet_main(args)
        assert result["status"] == "complete" and result["counts"]["units"] == 15 and result["counts"]["scoring_prediction_values"] == 6300
        marker = json.loads((output / "completion.json").read_text())
        manifest = json.loads((output / "manifest.json").read_text())
        assert runner.sha256(output / "manifest.json") == marker["manifest_sha256"]
        for relative, record in manifest["files"].items():
            assert runner.sha256(output / relative) == record["sha256"]
        assert (output / "completion.json").stat().st_mtime_ns >= max((output / name).stat().st_mtime_ns for name in manifest["files"])
        assert len(list(csv.DictReader((output / "selection_path.csv").open()))) == 525
        assert len(list(csv.DictReader((output / "selections.csv").open()))) == 105
        checks.append("actual_full_main_15_units_serialization_and_marker_last")
        for seed, fold in runner.axes("full"):
            for panel_id in range(3):
                state = runner.load_npz(output / f"artifacts/s{seed}_f{fold}/panel_{panel_id}.npz")
                for suffix in ("solver_route", "accepted_cd_index", "accepted_active_index", "active_step_count", "stage_count", "total_iterations", "last_sklearn_gap"):
                    assert "panel__enet__" + suffix in state, suffix
                assert any(key.startswith("panel__enet__stage__cd_") for key in state)
                assert not any(value.dtype.kind == "O" for value in state.values())
        checks.append("ragged_solver_stages_and_final_acceptance_serialize_without_pickle")
        events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
        barrier_index = next(i for i, value in enumerate(events) if value["stage"] == "global_selection_barrier")
        assert len([v for v in events[:barrier_index] if v["stage"] == "unit_validation_choices_complete"]) == 15
        assert all(i > barrier_index for i, value in enumerate(events) if value["stage"] == "scoring_prediction")
        assert not any(value["stage"] == "scoring_prediction" for value in events[:barrier_index])
        checks.append("global_all_choices_before_any_scoring_prediction")
        folder = output / "artifacts/s0_f0"
        ref = runner.load_npz(folder / "reference.npz")
        raw = runner.load_npz(folder / "raw_scoring.npz")
        masks = [json.loads(line) for line in (output / "masks.jsonl").read_text().splitlines()]
        for panel_id in (1, 2):
            mask = next(v for v in masks if v["seed"] == v["fold"] == 0 and v["panel"] == panel_id)
            panel = runner.load_npz(folder / f"panel_{panel_id}.npz")
            changed = raw["raw_beta_F"].copy(); changed[:, mask["masked_positions"]] = .987
            query = raw["raw_beta_F"][:, mask["available_positions"]]
            changed_query = changed[:, mask["available_positions"]]
            assert np.array_equal(query, changed_query, equal_nan=True)
            for method in runner.METHODS:
                saved = runner.load_npz(folder / f"scoring_{panel_id}_{method}.npz")
                index = int(saved["candidate_index"][0])
                predicted, _, _ = helper.predict(ref, panel, method, index, changed_query, raw["rows"])
                assert np.array_equal(predicted, saved["prediction_unclipped"])
                mean, _, _ = helper.predict(ref, panel, method, 0, query, raw["rows"])
                assert np.array_equal(mean, np.broadcast_to(ref["ref__mean"][mask["target_positions"]], mean.shape))
        checks.append("query_truth_and_all_comasked_values_excluded_exact_means")
        expect_error(lambda: runner.validate_inputs(fixture["metadata"], "0" * 64, fixture["data"]), "pin differs")
        copied_data = path / "changed_selected_input"; shutil.copytree(fixture["data"], copied_data)
        changed_metadata_value = json.loads(fixture["metadata"].read_text())
        for name, item in changed_metadata_value["files"].items():
            source = copied_data / name; stat = source.stat()
            item.update(path=str(source), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, device=stat.st_dev, inode=stat.st_ino)
        changed_metadata = path / "changed_input_metadata.json"
        runner.write_json(changed_metadata, changed_metadata_value)
        with mock.patch.object(runner, "INPUT_METADATA_SHA", runner.sha256(changed_metadata)):
            info, _, _ = runner.validate_inputs(changed_metadata, runner.INPUT_METADATA_SHA, copied_data)
            beta_path = copied_data / runner.FILE_NAMES[0]
            before = beta_path.stat()
            mutable = np.load(beta_path, mmap_mode="r+", allow_pickle=False)
            mutable[0, 0] = np.float32(.3); mutable.flush(); del mutable
            os.utime(beta_path, ns=(before.st_atime_ns, before.st_mtime_ns))
            _, inherited_members = runner.load_parent(fixture["parent"], fixture["audit"], runner.E14_AUDIT_SHA, fixture["status"])
            original_records = json.loads((output / "inputs.json").read_text())["selected_blocks"]
            expect_error(lambda: runner.verify_selected_inputs(output, inherited_members, "full", info, original_records), "selected original values changed")
        checks.append("input_metadata_pin_and_selected_values_independently_bound")
        expect_error(lambda: quiet_main(args), "already exists")
        checks.append("completed_output_is_immutable")
        failure_out = path / "masked_probe_active_context_ac_generated_failure"
        with mock.patch.object(helper, "fit_reference", side_effect=ValueError("generated forced structural stop")):
            expect_error(lambda: quiet_main(arguments(fixture, failure_out, "smoke")), "forced structural")
        assert not (failure_out / "completion.json").exists() and (failure_out / "failure.json").exists()
        failure = json.loads((failure_out / "failure.json").read_text())
        assert failure["performance_values_included"] is False and failure["error_type"] == "ValueError"
        checks.append("failure_has_structural_status_and_no_completion_marker")
    return {"valid": True, "generated_only": True, "check_count": len(checks), "checks": checks,
            "elapsed_seconds": time.perf_counter() - started, "fixture": str(path), "run": str(output),
            "runner_sha256": runner.sha256(REPO / "src/masked_probe_active_context_ac.py"),
            "helper_sha256": runner.sha256(REPO / "src/masked_probe_active_ac.py"),
            "original_helper_sha256": runner.sha256(REPO / "src/masked_probe_ac.py"), "test_sha256": runner.sha256(__file__),
            "test_only_overrides": fixture["overrides"], "completion_sha256": runner.sha256(output / "completion.json")}


def main():
    """Write a generated certificate and optionally retain its explicit fixture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_checks(args.fixture_dir)
    if args.output:
        runner.write_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
