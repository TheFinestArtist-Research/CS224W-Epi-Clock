"""Adds the markers thirdparty, needs_data and gpu (registered in ../pytest.ini) to the tests.

They let each machine run the tests it can. Run from the repo root::

    python -m pytest -m "not thirdparty and not needs_data and not gpu"   # CI: no data, no GPU
    python -m pytest -m "not thirdparty"                                  # a teammate with the data folder
    python -m pytest                                                      # Leonardo: everything

* thirdparty: needs or executes the authors' code under ``Data/external/code`` (the cloned
  GraphAge, RelAge-GNN and graphage-seq code and the ``*_local`` working copies the hashed
  runners in ``third_party/`` read). Leonardo's machine only. Every thirdparty test is also
  needs_data, since that code sits in the data folder.
* needs_data: reads files under the data folder (``config.DATA_DIR``: raw/, processed/,
  external/), or result files that are not in git. Result files tracked in git do not count.
  A needs_data test fails (it does not skip) when ``config.DATA_DIR`` has no ``processed/``
  folder, so a wrong or unset ``CS224W_DATA`` cannot pass as a green run.
* gpu: needs CUDA. No test needs it now: the tests that can use the GPU fall back to the CPU.

A test that reads a per-epoch log with test metrics (``results/third_party/**/history_*.json``)
is listed under thirdparty: those files are closed to teammates while the test-blindness rule holds.

Most of these tests already skip themselves when their files are missing; the markers make the
choice visible and keep CI from depending on a skip. When you add a test that needs the data,
the authors' code or a GPU, add its name below: the test file, then the test function name
without parameters. A listed name that no longer exists stops the run, so the lists stay current.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # for ``config`` below

# The tests whose helpers or ``needs_copy`` skip conditions read the authors' code.
THIRDPARTY = {
    "test_graphage_lso.py": [
        "test_degree_histogram_stand_in_equals_the_authors_function",
        "test_degree_stand_in_draws_from_the_torch_rng_like_the_authors_function",
        "test_authors_model_runs_on_the_empty_graph_with_the_real_histogram",
        "test_real_code_matches_the_lso_hooks",
    ],
    "test_graphage_seq_lso.py": [   # run the real (sha256-pinned) graphage-seq working copy
        "test_split_copy_on_the_real_copy",
        "test_real_copy_has_the_hooked_call_sites",
        "test_degree_stand_in_equals_the_authors_function_and_its_rng_draw",
        "test_dropping_the_loader_draw_changes_the_initial_weights",
        "test_pna_buffers_empty_graph_and_zero_degrees",
        "test_init_reference_and_protocol_runs_in_every_arm",
        "test_without_the_loader_draw_the_run_stops_before_epoch_1",
        "test_authors_loop_with_scripted_metrics",
        "test_stall_rule_stops_with_exit_3_and_the_queue_checks_read_the_lines",
        "test_a_tiny_positive_r2_is_not_a_stall_anywhere",
        "test_resume_equals_an_uninterrupted_run_and_replays_epoch_10",
        "test_ctrl_c_writes_no_outputs_and_resume_continues",
        "test_resume_after_a_stop_between_the_best_and_last_saves",
        "test_init_reference_guards",
        "test_run_guards",
    ],
    "test_relage_fit_rule.py": [
        "test_r2_formula_matches_printed_r2_of_fold0_real",   # reads a closed history_*.json file
    ],
    "test_relage_lso.py": [   # exec cells of the RelAge-GNN notebook, or read the working copy
        "test_blocked_graphs_equal_the_authors_cell_59",
        "test_authors_graph_rules_on_toy_data",
        "test_threshold_argument_is_ignored_and_g2_uses_the_literal",
        "test_degree_stand_in_equals_the_authors_function",
        "test_authors_model_trains_on_real_and_empty_graphs",
        "test_real_copy_matches_the_hooks",
    ],
    "test_third_party_graph.py": [
        "test_blocked_graph_matches_original",
        "test_training_code_matches_the_runner_hooks",
    ],
}

# Tests that read the data folder (besides the thirdparty tests above).
NEEDS_DATA = {
    "test_core.py": ["test_load_meta_unique_ids_and_celltypes"],              # raw/ meta tables
    "test_cell_composition.py": [
        "test_recovers_mixtures_real_reference_on_common_cpgs",              # external/ computage wheel
        "test_recovers_mixtures_real_reference_noise_004",
        "test_load_cell_composition",                                        # processed/ parquet files
        "test_load_composition_quality",
    ],
    "test_kaggle_altumage.py": ["test_real_altumage_files_load"],            # external/altumage
    "test_probe_reliability.py": ["test_processed_table_matches_published_numbers"],   # processed/
}

# Tests that need CUDA (none now).
GPU = {}

MARKERS = {"thirdparty": THIRDPARTY, "needs_data": NEEDS_DATA, "gpu": GPU}


def _check_names(module, file_name: str) -> None:
    """Stop the run if a list above names a test that is not in this test file."""
    for marker, tests in MARKERS.items():
        missing = [name for name in tests.get(file_name, []) if not hasattr(module, name)]
        if missing:
            raise pytest.UsageError(f"tests/conftest.py lists {missing} under {marker!r} for {file_name}, "
                                    "but that file has no such test; update the list")


@pytest.hookimpl(tryfirst=True)   # add the markers before -m deselects tests by marker
def pytest_collection_modifyitems(config, items):
    checked = set()
    for item in items:
        file_name = item.path.name
        if file_name not in checked and getattr(item, "module", None) is not None:
            _check_names(item.module, file_name)
            checked.add(file_name)
        name = getattr(item, "originalname", item.name)   # without the [parameters]
        added = [marker for marker, tests in MARKERS.items() if name in tests.get(file_name, [])]
        if "thirdparty" in added and "needs_data" not in added:
            added.append("needs_data")                    # the authors' code is in the data folder
        for marker in added:
            item.add_marker(marker)


def pytest_terminal_summary(terminalreporter):
    """Print the golden test's signed-error drift (``golden_c0.DRIFT_REPORT``) after the run.

    The summary is shown even with ``-q``, which hides the output of passing tests, so every CI
    log shows how far that machine's values moved. Nothing is printed if the golden test did not
    run or ran on the fixture's own machine (bitwise check).
    """
    golden = sys.modules.get("golden_c0")
    lines = getattr(golden, "DRIFT_REPORT", None)
    if lines:
        terminalreporter.section("golden_c0 signed-error drift (reported, not asserted)")
        for line in lines:
            terminalreporter.write_line(line)


@pytest.hookimpl(tryfirst=True)   # before pytest evaluates the tests' skipif marks
def pytest_runtest_setup(item):
    """Fail a needs_data test when the data folder is missing, instead of letting it skip."""
    if item.get_closest_marker("needs_data") is None:
        return
    import config

    if not (config.DATA_DIR / "processed").is_dir():
        pytest.fail(f"{config.DATA_DIR} has no processed/ folder. Set CS224W_DATA to the absolute path of the "
                    "shared Data folder (README section 2), or deselect these tests with "
                    '-m "not thirdparty and not needs_data and not gpu".', pytrace=False)
