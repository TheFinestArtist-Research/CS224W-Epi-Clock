"""Focused generated resource guards and exact scientific-function continuity.

No model is fitted. Existing audited smoke evidence covers the unchanged
scientific functions; the mocked completion checks only resource orchestration.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from unittest import mock

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
import masked_probe_budget_context_ac as runner

PARENT_SHA = "32dedb23d2189860c759bbb1e2fb6bf5e50bbe676c2243b5e744a4aaf6d8dbb0"
FIXTURE_SHA = "a4259392e6d4322b085a1d22ccf34f29514895203dbb6c1ed3a46e20fdb647e8"
BUDGET_SHA = "b0b730a6d510e27cbecc779475e832a62b5f64dddd16793b8066b35d6b4d490d"
PRIOR_BUDGET_SHA = "09be63b068fbfe5e134840158b14257caf1409b77a234f507a50c1f4b0c7d449"
CHANGED_FUNCTIONS = {"source_hashes", "describe", "execute"}
RESOURCE_FIELDS = {"resource_amendment_sha256", "continuity_parent_runner_sha256", "execution_cap_seconds",
                   "prior_execution_cap_seconds", "absolute_deadline_utc", "prior_resource_amendment_sha256",
                   "intermediate_execution_cap_seconds"}


def expect_error(function, text):
    """Require an explicit resource/provenance rejection."""
    try:
        function()
    except (ValueError, FileExistsError) as error:
        assert text in str(error), (text, str(error))
        return
    raise AssertionError("expected rejection")


def ast_hash(node):
    """Hash syntax without source-location changes caused by inserted metadata."""
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def continuity():
    """Prove all scientific functions byte-identical and isolate orchestration edits."""
    parent = REPO / "src/masked_probe_active_context_ac.py"
    revised = REPO / "src/masked_probe_budget_context_ac.py"
    assert runner.sha256(parent) == PARENT_SHA == runner.CONTINUITY_PARENT_RUNNER_SHA
    old_text, new_text = parent.read_text(), revised.read_text()
    old_tree, new_tree = ast.parse(old_text), ast.parse(new_text)
    old_functions = {n.name: n for n in old_tree.body if isinstance(n, ast.FunctionDef)}
    new_functions = {n.name: n for n in new_tree.body if isinstance(n, ast.FunctionDef)}
    assert old_functions.keys() == new_functions.keys()
    records = {}
    for name, old in old_functions.items():
        if name in CHANGED_FUNCTIONS:
            continue
        new = new_functions[name]
        assert ast_hash(old) == ast_hash(new), name
        assert ast.get_source_segment(old_text, old) == ast.get_source_segment(new_text, new), name
        records[name] = {"ast_sha256": ast_hash(old), "source_bytes_identical": True}
    # Remove only the four new resource-hash assertions and added completion
    # metadata; the entire remaining orchestration must equal the old runner.
    revised_execute = copy.deepcopy(new_functions["execute"])
    removed_guards = []
    for node in ast.walk(revised_execute):
        for field in ("body", "orelse", "finalbody"):
            statements = getattr(node, field, None)
            if isinstance(statements, list):
                keep = []
                for statement in statements:
                    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call) and \
                       isinstance(statement.value.func, ast.Name) and statement.value.func.id == "require" and \
                       any(isinstance(item, ast.Name) and item.id in {"RESOURCE_AMENDMENT", "PRIOR_RESOURCE_AMENDMENT"} for item in ast.walk(statement)):
                        removed_guards.append(ast.dump(statement))
                    else:
                        keep.append(statement)
                setattr(node, field, keep)
        if isinstance(node, ast.Dict) and any(isinstance(key, ast.Constant) and key.value == "manifest_sha256" for key in node.keys):
            keep = [(key, value) for key, value in zip(node.keys, node.values)
                    if not (isinstance(key, ast.Constant) and key.value in RESOURCE_FIELDS)]
            node.keys, node.values = [key for key, _ in keep], [value for _, value in keep]
    assert len(removed_guards) == 4
    assert ast_hash(revised_execute) == ast_hash(old_functions["execute"])
    original_globals = {n.targets[0].id: ast.dump(n.value) for n in old_tree.body
                        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    revised_globals = {n.targets[0].id: ast.dump(n.value) for n in new_tree.body
                       if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    assert all(revised_globals[key] == value for key, value in original_globals.items())
    assert set(revised_globals) - set(original_globals) == {"RESOURCE_AMENDMENT", "RESOURCE_AMENDMENT_SHA",
        "CONTINUITY_PARENT_RUNNER_SHA", "ACTIVE_HELPER_SHA", "PRIOR_RESOURCE_AMENDMENT", "PRIOR_RESOURCE_AMENDMENT_SHA"}
    return records


def fixture_factory():
    """Reuse only the pinned generated metadata factory, never its model-fit tests."""
    path = REPO / "reports/analysis/ac_masked_probe_recovery_active_20261108/test_runner.py"
    assert runner.sha256(path) == FIXTURE_SHA
    spec = importlib.util.spec_from_file_location("e16_budget_generated_fixture_factory", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arguments(fixture, output):
    """Build an explicit generated smoke preflight using current source pins."""
    description = runner.describe()
    return runner.build_parser().parse_args(["--scope", "smoke", "--out", str(output),
        "--e14-run", str(fixture["parent"]), "--e14-audit", str(fixture["audit"]),
        "--e14-audit-sha256", runner.E14_AUDIT_SHA, "--e14-launcher-status", str(fixture["status"]),
        "--input-metadata", str(fixture["metadata"]), "--input-metadata-sha256", runner.INPUT_METADATA_SHA,
        "--processed-dir", str(fixture["data"]), "--expected-script-sha256", runner.sha256(runner.__file__),
        "--expected-dependencies-sha256", description["dependencies_sha256"]])


def fake_selection(out, members, masks, scope, helper):
    """Create a minimal mock barrier without fitting or evaluating any model."""
    runner.write_csv(out / "selection_path.csv", [{"generated_orchestration_only": True}])
    runner.write_csv(out / "selections.csv", [{"generated_orchestration_only": True}])
    barrier = {"selections_sha256": runner.sha256(out / "selections.csv"),
               "selection_path_sha256": runner.sha256(out / "selection_path.csv")}
    runner.write_json(out / "selection_barrier.json", barrier)
    return [{} for _ in range(7)], [{}], barrier


def run_checks(folder):
    """Check only the new resource guards; do not rerun scientific computations."""
    started = time.monotonic()
    records = continuity()
    checks = ["all_scientific_functions_exact_source_and_AST_identity",
              "execute_diff_limited_to_four_budget_guards_and_completion_metadata",
              "all_original_top_level_scientific_constants_unchanged"]
    factory = fixture_factory()
    with mock.patch.object(factory, "runner", runner):
        fixture = factory.make_fixture(folder)
    budget = folder / "BUDGET.md"
    budget.write_bytes(runner.RESOURCE_AMENDMENT.read_bytes())
    assert runner.sha256(budget) == BUDGET_SHA == runner.RESOURCE_AMENDMENT_SHA
    prior_budget = folder / "prior_BUDGET.md"
    prior_budget.write_bytes(runner.PRIOR_RESOURCE_AMENDMENT.read_bytes())
    assert runner.sha256(prior_budget) == PRIOR_BUDGET_SHA == runner.PRIOR_RESOURCE_AMENDMENT_SHA
    with mock.patch.multiple(runner, **fixture["overrides"]), mock.patch.object(runner, "RESOURCE_AMENDMENT", budget), \
         mock.patch.object(runner, "PRIOR_RESOURCE_AMENDMENT", prior_budget):
        description = runner.describe()
        assert description["execution_cap_seconds"] == 17000 and description["prior_execution_cap_seconds"] == 5400
        assert description["execution_budget_includes_original_and_revisions"] is True
        assert description["resource_amendment_sha256"] == BUDGET_SHA
        assert description["prior_resource_amendment_sha256"] == PRIOR_BUDGET_SHA
        assert description["intermediate_execution_cap_seconds"] == 12000
        assert description["absolute_deadline_utc"] == "2026-11-09T08:58:46+00:00"
        assert description["source_sha256"]["masked_probe_active_ac.py"] == runner.ACTIVE_HELPER_SHA
        with mock.patch.object(runner, "ACTIVE_HELPER_SHA", "0" * 64):
            expect_error(runner.describe, "accepted active E16 helper changed")
        checks.append("cumulative_extension_deadline_and_exact_active_helper_bound")
        out = folder / "metadata_preflight"
        args = arguments(fixture, out); args.preflight_only = True
        with mock.patch.object(runner, "extract_inputs", side_effect=AssertionError("preflight extracted data")):
            preflight = runner.execute(args)
        assert preflight["preflight_only"] is True and preflight["beta_values_extracted"] is False and not out.exists()
        checks.append("new_resource_metadata_reaches_preflight_without_extraction")
        original_budget = budget.read_bytes(); budget.write_bytes(original_budget + b" ")
        with mock.patch.object(runner, "load_parent", side_effect=AssertionError("read parent before budget gate")) as parent:
            expect_error(lambda: runner.execute(args), "frozen resource amendment differs")
            parent.assert_not_called()
        budget.write_bytes(original_budget)
        original_prior = prior_budget.read_bytes(); prior_budget.write_bytes(original_prior + b" ")
        with mock.patch.object(runner, "load_parent", side_effect=AssertionError("read parent before prior-budget gate")) as parent:
            expect_error(lambda: runner.execute(args), "frozen prior resource amendment differs")
            parent.assert_not_called()
        prior_budget.write_bytes(original_prior)
        checks.append("both_budget_pin_guards_precede_parent_or_beta_access")
        args = arguments(fixture, folder / "mock_completion")
        with mock.patch.object(runner, "fit_and_select", side_effect=fake_selection), \
             mock.patch.object(runner, "scoring_predictions", return_value=0), \
             mock.patch.object(runner, "write_metrics", return_value={"table_rows": {}}):
            result = runner.execute(args)
        marker = json.loads((args.out / "completion.json").read_text())
        config = json.loads((args.out / "config.json").read_text())
        for key in RESOURCE_FIELDS:
            assert marker[key] == config[key] == description[key]
        assert marker["plan_sha256"] == runner.PLAN_SHA
        assert result["status"] == "complete"
        checks.append("mocked_orchestration_binds_budget_in_config_and_final_marker")

        def alter_budget(*values):
            """Simulate a changed resource file after synthetic preparation."""
            answer = fake_selection(*values)
            budget.write_bytes(original_budget + b" ")
            return answer

        args = arguments(fixture, folder / "mock_budget_drift")
        with mock.patch.object(runner, "fit_and_select", side_effect=alter_budget), \
             mock.patch.object(runner, "scoring_predictions", return_value=0), \
             mock.patch.object(runner, "write_metrics", return_value={"table_rows": {}}):
            expect_error(lambda: runner.execute(args), "resource amendment changed during execution")
        assert not (args.out / "completion.json").exists() and (args.out / "failure.json").exists()
        checks.append("changed_resource_metadata_prevents_success_marker")
    return {"valid": True, "generated_only": True, "model_fits_executed": 0,
        "mock_completion_is_not_scientific_evidence": True, "check_count": len(checks), "checks": checks,
        "unchanged_functions": records, "parent_runner_sha256": PARENT_SHA,
        "runner_sha256": runner.sha256(runner.__file__), "test_sha256": runner.sha256(__file__),
        "source_sha256": description["source_sha256"], "dependencies_sha256": description["dependencies_sha256"],
        "resource_amendment_sha256": BUDGET_SHA, "elapsed_seconds": time.monotonic() - started, "fixture": str(folder)}


def main():
    """Run only after root authorizes the bounded generated test process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_checks(args.fixture_dir)
    runner.write_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
