"""Synthetic safety/command tests; no training data, network, GPU or paid resources."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import colab_full_training_ac as runner


@pytest.fixture
def plan_inputs(tmp_path, monkeypatch):
    """Make the source-verification boundary inert for isolated plan tests."""
    package = tmp_path / "package"
    package.mkdir()
    work = tmp_path / "own_training"
    monkeypatch.setattr(runner, "verify_source", lambda *args: {})
    return package, work


def test_default_plan_is_read_only_and_unabridged(plan_inputs):
    """One selected unit retains all configurations and repetitions, with no writes."""
    package, work = plan_inputs
    plan = runner.make_plan(package, work, "t3", [0], [0], "python")
    assert not work.exists()
    assert plan["executable"]
    assert "1/15" in plan["coverage"] and "subset reproduction" in plan["coverage"]
    assert plan["source_commit"] == runner.SOURCE_COMMITS["source_primary"]
    assert plan["commands"][0]["argv"] == [
        "bash", "src/final_push_units_ac.sh", "t3", runner.PREFIX, "0", "0",
        "--device", "cuda", "--k", "2000", "--n-reps", "3"]
    assert plan["preparation_commands"][0][-1] == runner.HF_REVISION
    assert "four tuning configurations" in plan["settings"]


def test_all_units_are_explicit_for_rotations(plan_inputs):
    """The full rotation grid has fifteen independent complete units."""
    package, work = plan_inputs
    plan = runner.make_plan(package, work, "t3-rotations", [0, 1, 2], list(range(5)), "python")
    assert len(plan["commands"]) == 15
    assert "complete grid for this track" in plan["coverage"]
    assert "not the entire article" in plan["scope_note"]
    assert all("--only-rotations" in unit["argv"] for unit in plan["commands"])
    assert all("--n-reps" not in unit["argv"] for unit in plan["commands"])


@pytest.mark.parametrize("track", ["t1", "t2", "t4"])
def test_unavailable_tracks_cannot_execute(plan_inputs, track, monkeypatch):
    """Missing pinned annotations fail before CUDA, provisioning or filesystem writes."""
    package, work = plan_inputs
    plan = runner.make_plan(package, work, track, [0], [0])
    assert not plan["executable"] and plan["missing_prerequisites"]
    monkeypatch.setattr(runner, "cuda_preflight", lambda: pytest.fail("must not touch CUDA"))
    with pytest.raises(runner.TrainingError, match="unavailable"):
        runner.execute_plan(plan, package, work)
    assert not work.exists()


@pytest.mark.parametrize("seeds,folds", [([3], [0]), ([0, 0], [0]), ([], [0]), ([0], [5]), ([0], [])])
def test_invalid_grid_is_rejected(plan_inputs, seeds, folds):
    """No unregistered fold/seed can silently change the protocol."""
    package, work = plan_inputs
    with pytest.raises(runner.TrainingError):
        runner.make_plan(package, work, "t3", seeds, folds)


def test_shared_or_existing_data_cannot_be_claimed(tmp_path):
    """The launcher cannot claim shared Data or another owner's nonempty directory."""
    package = tmp_path / "package"
    package.mkdir()
    with pytest.raises(runner.TrainingError, match="shared Data"):
        runner.validate_work_dir(package, tmp_path / "Projects" / "Data" / "team" / "me")
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "userfile.txt").write_text("keep")
    with pytest.raises(runner.TrainingError, match="not owned"):
        runner.validate_work_dir(package, occupied)
    assert (occupied / "userfile.txt").read_text() == "keep"


def test_resume_requires_owner_marker_and_no_symlinks(tmp_path):
    """A valid owned workspace resumes; a linked data directory is refused."""
    package, work = tmp_path / "package", tmp_path / "owned"
    package.mkdir()
    work.mkdir()
    runner.atomic_json(work / "COLAB_TRAINING_OWNER.json", runner.OWNER)
    runner.validate_work_dir(package, work)
    (work / "data").symlink_to(package, target_is_directory=True)
    with pytest.raises(runner.TrainingError, match="Symlink"):
        runner.validate_work_dir(package, work)


def test_incomplete_attempts_are_preserved_and_done_is_preferred(tmp_path):
    """Retries use fresh folders, and duplicate completions require inspection."""
    source = tmp_path / "source"
    first = source / "results" / f"support_tune_blend{runner.PREFIX}_s0f0"
    first.mkdir(parents=True)
    sentinel = first / "partial.csv"
    sentinel.write_text("unfinished")
    folder, tag = runner.find_attempt(source, 0, 0)
    assert folder is None and tag.endswith("_r1")
    second = first.with_name(first.name + "_r1")
    second.mkdir()
    (second / "DONE.json").write_text("{}")
    assert runner.find_attempt(source, 0, 0)[0] == second
    assert sentinel.read_text() == "unfinished"
    (first / "DONE.json").write_text("{}")
    with pytest.raises(runner.TrainingError, match="Multiple completed"):
        runner.find_attempt(source, 0, 0)


def test_receipts_prevent_replacing_completed_outputs(tmp_path):
    """A modified completed output inventory cannot replace its receipt."""
    output = tmp_path / "result.csv"
    output.write_text("value\n1\n")
    receipt = tmp_path / "receipt.json"
    first = runner.file_inventory(tmp_path, [output.name])
    runner.atomic_json(receipt, first)
    runner.atomic_json(receipt, first)
    output.write_text("value\n2\n")
    with pytest.raises(runner.TrainingError, match="refusing overwrite"):
        runner.atomic_json(receipt, runner.file_inventory(tmp_path, [output.name]))
    assert runner.read_json(receipt) == first


def test_receipt_recovers_after_interrupted_publish(tmp_path, monkeypatch):
    """Stale old/new temporary files survive, but neither prevents resuming."""
    receipt = tmp_path / "DATA_READY.json"
    legacy_temp = tmp_path / "DATA_READY.json.tmp"
    legacy_temp.write_text("interrupted legacy receipt")
    publish = runner.os.replace

    def interrupted_publish(source, destination):
        """Simulate interruption after the new receipt is flushed to disk."""
        raise OSError("simulated interrupted atomic publish")

    monkeypatch.setattr(runner.os, "replace", interrupted_publish)
    with pytest.raises(OSError, match="interrupted atomic publish"):
        runner.atomic_json(receipt, {"ready": True})
    stale_files = {path: path.read_bytes() for path in tmp_path.glob("*.tmp")}
    assert len(stale_files) == 2 and not receipt.exists()
    monkeypatch.setattr(runner.os, "replace", publish)
    runner.atomic_json(receipt, {"ready": True})
    assert runner.read_json(receipt) == {"ready": True}
    assert all(path.read_bytes() == content for path, content in stale_files.items())


def test_data_resume_checks_hashes_without_download(tmp_path, monkeypatch):
    """Prepared data can resume offline but corruption stops before training."""
    work, source = tmp_path / "owned", tmp_path / "source"
    data = work / "data"
    data.mkdir(parents=True)
    (data / "synthetic.txt").write_text("unchanged")
    monkeypatch.setattr(runner, "PROCESSED", ("synthetic.txt",))
    runner.atomic_json(work / "DATA_READY.json", {"revision": runner.HF_REVISION,
                       "files": runner.file_inventory(data, runner.PROCESSED)})
    monkeypatch.setattr(runner, "run_command", lambda *args: pytest.fail("must not run commands"))
    runner.prepare_data(source, work, {})
    (data / "synthetic.txt").write_text("changed")
    with pytest.raises(runner.TrainingError, match="Prepared data differs"):
        runner.prepare_data(source, work, {})


def test_source_verification_binds_manifest_and_executable_bytes(tmp_path, monkeypatch):
    """A synthetic immutable snapshot passes; tampering and extra source fail."""
    package = tmp_path / "package"
    source = package / "source_primary"
    (source / "src").mkdir(parents=True)
    code = source / "src" / "support_tune_blend_ac.py"
    code.write_text("# synthetic first-party source\n")
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "--allow-empty", "-qm", "synthetic"], check=True)
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setitem(runner.SOURCE_COMMITS, "source_primary", commit)
    manifest = package / "SUPPORT_MANIFEST.json"
    manifest.write_text(json.dumps({"files": {"source_primary/src/support_tune_blend_ac.py": {
        "bytes": code.stat().st_size, "sha256": runner.sha256(code)}}}))
    monkeypatch.setattr(runner, "SUPPORT_SHA256", runner.sha256(manifest))
    runner.verify_source(package, "source_primary")
    extra = source / "src" / "config.py"
    extra.write_text("# unpinned import\n")
    with pytest.raises(runner.TrainingError, match="Unexpected or missing"):
        runner.verify_source(package, "source_primary")
    extra.unlink()
    code.write_text("# altered source\n")
    with pytest.raises(runner.TrainingError, match="Frozen source changed"):
        runner.verify_source(package, "source_primary")


def test_no_cuda_fails_before_claiming_workspace(plan_inputs, monkeypatch):
    """Actual research execution never falls back to CPU or starts downloads."""
    package, work = plan_inputs
    plan = runner.make_plan(package, work, "t3", [0], [0])
    def no_cuda():
        """Stand in for a failed GPU prerequisite."""
        raise runner.TrainingError("CUDA unavailable")
    monkeypatch.setattr(runner, "cuda_preflight", no_cuda)
    with pytest.raises(runner.TrainingError, match="CUDA unavailable"):
        runner.execute_plan(plan, package, work)
    assert not work.exists()
