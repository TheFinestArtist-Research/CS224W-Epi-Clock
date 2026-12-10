"""Offline transaction/integrity tests; no data builds, downloads, CUDA or paid jobs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import colab_full_training_ac as runner


def write_json(path, content):
    """Write a fixture document; it is never accepted without the tested validation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, sort_keys=True))


@pytest.fixture
def preparation(tmp_path, monkeypatch):
    """Replace only expensive subprocesses/source reads with a complete tiny staged build."""
    package, work = tmp_path / "package", tmp_path / "owned"
    source = work / "source_primary"
    package.mkdir()
    (source / "src").mkdir(parents=True)
    write_json(work / "COLAB_TRAINING_OWNER.json", runner.OWNER)
    state = {"downloads": 0, "builds": 0, "alignments": 0, "stages": [], "mutate": None,
             "source_changed": False}
    selected = {"src/synthetic.py": {"bytes": 1, "sha256": "x"}}

    def verify_source(*_args):
        """Represent the immutable package boundary, with an explicit drift switch."""
        return {"drifted": {}} if state["source_changed"] else selected

    def run_download(argv, _source, _env):
        """Create only a tiny pinned-manifest fixture; forbid any training invocation."""
        assert "src/download_computage.py" in argv
        assert argv[-1] == runner.HF_REVISION
        state["downloads"] += 1
        write_json(work / "data/raw/computage_bench/manifest.json",
                   {"revision": runner.HF_REVISION, "files": {}})

    def alignment(_source, stage, raw_data, _env):
        """Record the scientific alignment boundary without pretending fixture bytes are arrays."""
        assert stage in state["stages"]
        assert raw_data == work / "data"
        state["alignments"] += 1

    def build(argv, _source, _env):
        """Produce the adapter contract using tiny files for transaction tests."""
        assert argv[argv.index("--batch-size") + 1] == "16"
        assert argv[argv.index("--source-root") + 1] == str(source)
        assert argv[argv.index("--raw-data-root") + 1] == str(work / "data")
        stage = Path(argv[argv.index("--output-root") + 1])
        assert not stage.exists()
        state["stages"].append(stage)
        state["builds"] += 1
        stage.mkdir()
        for name in (*runner.PROCESSED, *runner.PREP_REPORTS):
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(("synthetic: " + name).encode())
        (stage / "raw/computage_bench/manifest.json").write_bytes(
            (work / "data/raw/computage_bench/manifest.json").read_bytes())
        write_json(stage / "LOW_MEMORY_PREP_CANDIDATE_OWNER.json",
                   {"purpose": "candidate_memory_bounded_prep", "source": str(source),
                    "raw": str(work / "data"), "adapter_sha256": runner.PREP_ADAPTER_SHA256})
        write_json(stage / "presence_receipt.json", {"phase": "presence", "n_samples": 3, "n_cpgs": 2})
        write_json(stage / "matrix_receipt.json",
                   {"phase": "matrix", "shape": [3, 2], "fold_order_verified": True})
        write_json(stage / runner.PREP_COMPLETE,
                   {"status": "candidate_preparation_completed_not_yet_validated",
                    "adapter_sha256": runner.PREP_ADAPTER_SHA256, "batch_size": 16,
                    "source_and_raw_unchanged": True, "processed": runner.file_inventory(stage, runner.PROCESSED)})
        if state["mutate"]:
            state["mutate"](stage)

    monkeypatch.setattr(runner, "verify_source", verify_source)
    monkeypatch.setattr(runner, "run_command", run_download)
    monkeypatch.setattr(runner, "run_preparation_adapter", build)
    monkeypatch.setattr(runner, "verify_prepared_alignment", alignment)
    state.update(package=package, work=work, source=source)
    return state


def prepare(state):
    """Exercise the real preparation transaction against the isolated fixture boundaries."""
    runner.prepare_data(state["source"], state["work"], {}, state["package"], "source_primary")


def test_success_commits_ready_last_and_keeps_staging(preparation, monkeypatch):
    """Readiness is published only after files, provenance, source and alignment checks."""
    state, calls = preparation, []
    original = runner.atomic_json

    def record(path, value):
        """Assert transaction ordering at the actual atomic publication boundary."""
        calls.append(path)
        if path.name == "DATA_READY.json":
            assert state["alignments"] == 1
            assert runner.file_inventory(state["work"] / "data", runner.PROCESSED) == value["files"]
            assert (state["work"] / value["preparation"]["path"]).is_file()
        original(path, value)

    monkeypatch.setattr(runner, "atomic_json", record)
    prepare(state)
    assert calls[-1] == state["work"] / "DATA_READY.json"
    ready = runner.read_json(calls[-1])
    assert ready["schema_version"] == 2
    assert runner.verify_data_ready(state["work"])
    assert state["stages"][0].is_dir()
    assert not (state["stages"][0] / "processed").exists()
    promotion = runner.read_json(state["stages"][0] / "PROCESSED_PROMOTED.json")
    assert promotion["method"] == "atomic-directory-rename"
    assert promotion["processed_files_promoted_to"] == "data/processed"


@pytest.mark.parametrize("problem", ["missing_complete", "bad_hash", "wrong_status", "wrong_batch", "symlink", "wrong_manifest", "extra_file"])
def test_incomplete_or_tampered_stage_never_installs(preparation, problem):
    """Every completion-contract failure stops before promoting a processed file."""
    state = preparation

    def mutate(stage):
        """Create one independent interruption/tampering case after fixture completion."""
        complete_path = stage / runner.PREP_COMPLETE
        complete = runner.read_json(complete_path)
        target = stage / "processed/train_common_cpgs.txt"
        if problem == "missing_complete":
            complete_path.unlink()
        elif problem == "bad_hash":
            target.write_text("changed after completion")
        elif problem == "wrong_status":
            complete["status"] = "partial"
            write_json(complete_path, complete)
        elif problem == "wrong_batch":
            complete["batch_size"] = 256
            write_json(complete_path, complete)
        elif problem == "symlink":
            target.unlink()
            target.symlink_to(state["work"] / "COLAB_TRAINING_OWNER.json")
        elif problem == "wrong_manifest":
            write_json(stage / "raw/computage_bench/manifest.json", {"revision": "wrong", "files": {}})
            complete["processed"] = runner.file_inventory(stage, runner.PROCESSED)
            write_json(complete_path, complete)
        else:
            (stage / "processed/unexpected.txt").write_text("not part of frozen artifact inventory")

    state["mutate"] = mutate
    with pytest.raises(runner.TrainingError):
        prepare(state)
    assert not (state["work"] / "DATA_READY.json").exists()
    assert not (state["work"] / "data/processed").exists()
    assert state["stages"][0].exists()


def test_adapter_mismatch_fails_before_download(preparation, monkeypatch):
    """An unpinned executable cannot start raw input setup or preparation."""
    monkeypatch.setattr(runner, "PREP_ADAPTER_SHA256", "0" * 64)
    with pytest.raises(runner.TrainingError, match="adapter differs"):
        prepare(preparation)
    assert preparation["downloads"] == preparation["builds"] == 0
    assert not (preparation["work"] / "DATA_READY.json").exists()


def test_source_drift_stops_before_install(preparation):
    """Successful output hashes do not excuse a changed source inventory."""
    def mutate(_stage):
        """Represent source drift while the adapter subprocess was running."""
        preparation["source_changed"] = True
    preparation["mutate"] = mutate
    with pytest.raises(runner.TrainingError, match="source inventory changed"):
        prepare(preparation)
    assert not (preparation["work"] / "data/processed").exists()
    assert not (preparation["work"] / "DATA_READY.json").exists()


def test_fold_order_failure_stops_before_install(preparation, monkeypatch):
    """The independent frozen-fold check is mandatory before publication."""
    def wrong_order(*_args):
        """Model the alignment child rejecting changed sample order."""
        raise runner.TrainingError("Frozen folds/matrix order mismatch")
    monkeypatch.setattr(runner, "verify_prepared_alignment", wrong_order)
    with pytest.raises(runner.TrainingError, match="order mismatch"):
        prepare(preparation)
    assert not (preparation["work"] / "data/processed").exists()
    assert not (preparation["work"] / "DATA_READY.json").exists()


@pytest.mark.parametrize("after_rename", [False, True])
def test_interrupted_install_preserves_old_and_partial_files(preparation, monkeypatch, after_rename):
    """Before or after atomic promotion, interruptions preserve evidence and never claim ready."""
    state = preparation
    previous = state["work"] / "data/processed"
    previous.mkdir(parents=True)
    (previous / "unfinished.npy").write_bytes(b"prior incomplete build")
    rename = runner.os.rename

    def interrupted(src, dst):
        """Interrupt immediately before or after the complete directory rename."""
        if Path(dst) == state["work"] / "data/processed":
            if after_rename:
                rename(src, dst)
            raise OSError("interrupted promotion")
        return rename(src, dst)

    monkeypatch.setattr(runner.os, "rename", interrupted)
    with pytest.raises(OSError, match="interrupted promotion"):
        prepare(state)
    assert not (state["work"] / "DATA_READY.json").exists()
    archives = list((state["work"] / "preparation_attempts").glob("previous_processed_*"))
    assert len(archives) == 1
    assert (archives[0] / "unfinished.npy").read_bytes() == b"prior incomplete build"
    assert (state["work"] / "data/processed").exists() is after_rename
    assert (state["stages"][0] / "processed").exists() is not after_rename
    if after_rename:
        assert len(list((state["work"] / "data/processed").iterdir())) == 6
    monkeypatch.setattr(runner.os, "rename", rename)
    prepare(state)
    assert len(state["stages"]) == 2
    assert all(stage.is_dir() for stage in state["stages"])
    assert len(list((state["work"] / "preparation_attempts").glob("previous_processed_*"))) == (2 if after_rename else 1)
    assert runner.verify_data_ready(state["work"])


def test_cross_filesystem_promotion_is_refused(preparation, monkeypatch):
    """Atomic directory promotion must not silently fall back to a multi-file copy."""
    original = Path.stat

    def stat(path, *args, **kwargs):
        """Change only the staged directory's reported device in this synthetic test."""
        result = original(path, *args, **kwargs)
        if path.name == "processed" and path.parent in preparation["stages"]:
            fields = list(result)
            fields[2] = result.st_dev + 1
            return os.stat_result(fields)
        return result

    monkeypatch.setattr(Path, "stat", stat)
    with pytest.raises(runner.TrainingError, match="same filesystem"):
        prepare(preparation)
    assert not (preparation["work"] / "DATA_READY.json").exists()
    assert not (preparation["work"] / "data/processed").exists()
    assert (preparation["stages"][0] / "processed").is_dir()


def test_interrupted_commit_leaves_no_ready_marker(preparation, monkeypatch):
    """Installed files alone never claim completion if final receipt publication fails."""
    atomic = runner.atomic_json

    def interrupted(path, value):
        """Fail only at the commit point after immutable provenance exists."""
        if path.name == "DATA_READY.json":
            raise OSError("interrupted final commit")
        atomic(path, value)

    monkeypatch.setattr(runner, "atomic_json", interrupted)
    with pytest.raises(OSError, match="interrupted final commit"):
        prepare(preparation)
    assert not (preparation["work"] / "DATA_READY.json").exists()
    assert len(list((preparation["work"] / "preparation_receipts").glob("*.json"))) == 1
    assert runner.file_inventory(preparation["work"] / "data", runner.PROCESSED)


def test_legacy_ready_resumes_unchanged_and_offline(preparation, monkeypatch):
    """The exact existing readiness schema retains offline resume compatibility."""
    state = preparation
    data = state["work"] / "data"
    for name in runner.PROCESSED:
        path = data / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    ready = state["work"] / "DATA_READY.json"
    write_json(ready, {"revision": runner.HF_REVISION, "files": runner.file_inventory(data, runner.PROCESSED)})
    before = ready.read_bytes()
    runner.prepare_data(state["source"], state["work"], {})
    assert ready.read_bytes() == before
    assert state["downloads"] == state["builds"] == 0


def test_new_ready_resumes_without_new_build(preparation):
    """New receipts revalidate all scientific file hashes before skipping work."""
    prepare(preparation)
    ready = preparation["work"] / "DATA_READY.json"
    before = ready.read_bytes()
    prepare(preparation)
    assert ready.read_bytes() == before
    assert preparation["downloads"] == preparation["builds"] == 1


@pytest.mark.parametrize("corrupt", ["data", "provenance", "staged_manifest", "phase_receipt", "promotion"])
def test_corrupted_ready_fails_without_repair(preparation, corrupt):
    """Neither changed data nor changed provenance can silently trigger rebuilding."""
    prepare(preparation)
    work = preparation["work"]
    if corrupt == "data":
        target = work / "data/processed/train_common_cpgs.txt"
    elif corrupt == "provenance":
        target = work / runner.read_json(work / "DATA_READY.json")["preparation"]["path"]
    elif corrupt == "staged_manifest":
        target = preparation["stages"][0] / "raw/computage_bench/manifest.json"
    elif corrupt == "phase_receipt":
        target = preparation["stages"][0] / "matrix_receipt.json"
    else:
        target = preparation["stages"][0] / "PROCESSED_PROMOTED.json"
    target.write_bytes(b"corrupt")
    with pytest.raises(runner.TrainingError):
        prepare(preparation)
    assert preparation["downloads"] == preparation["builds"] == 1
    assert target.read_bytes() == b"corrupt"


def test_failed_child_cannot_commit(preparation, monkeypatch):
    """A nonzero adapter exit is a failed attempt even when data downloads succeeded."""
    def failed(argv, *_args):
        """Represent the adapter being killed before it publishes completion."""
        raise subprocess.CalledProcessError(-9, argv)
    monkeypatch.setattr(runner, "run_preparation_adapter", failed)
    with pytest.raises(subprocess.CalledProcessError):
        prepare(preparation)
    assert not (preparation["work"] / "DATA_READY.json").exists()
    assert not (preparation["work"] / "data/processed").exists()


def test_adapter_bytes_match_runtime_pin():
    """The helper executes only the separately distributed adapter bytes it pins."""
    proposed = HERE.parent / "src" / runner.PREP_ADAPTER_NAME
    assert runner.verify_adapter() == proposed
    assert runner.sha256(proposed) == runner.PREP_ADAPTER_SHA256


@pytest.mark.parametrize("wrong_fold_order", [False, True])
def test_real_alignment_reads_raw_metadata_outside_staging(tmp_path, wrong_fold_order):
    """Exercise actual first-party readers on a self-contained two-person fixture."""
    import numpy as np
    import pandas as pd

    required = ("config.py", "data.py", "build_common_cpgs.py", "meta_summary.py", "plot_style.py")
    candidates = [p / suffix for p in (HERE, *HERE.parents)
                  for suffix in ("src", "CS224W-Epi-Clock/src")]
    actual_source = next(p for p in candidates if all((p / name).is_file() for name in required))
    source, raw, stage = tmp_path / "frozen_source", tmp_path / "raw_inputs", tmp_path / "staging"
    (source / "src").mkdir(parents=True)
    for name in required:
        shutil.copyfile(actual_source / name, source / "src" / name)
    raw_folder = raw / "raw/computage_bench"
    raw_folder.mkdir(parents=True)
    raw_meta = pd.DataFrame({"DatasetID": ["SYN_A"] * 3, "Gender": ["F", "M", "F"],
                             "CellType": ["Whole blood"] * 3, "PlatformID": ["GPL13534"] * 3,
                             "Age": [21., 891., 60.]},
                            index=pd.Index(["GSM_SYN_B", "GSM2126406", "GSM_SYN_A"], name="SampleID"))
    raw_meta.to_csv(raw_folder / "computage_train_meta.tsv", sep="\t")
    processed = stage / "processed"
    processed.mkdir(parents=True)
    samples = raw_meta.drop(index="GSM2126406")
    samples.to_csv(processed / "train_common_samples.tsv", sep="\t")
    (processed / "train_common_cpgs.txt").write_text("cg00000001\ncg00000002\n")
    np.save(processed / "train_common_betas.npy", np.array([[.2, np.nan], [.7, .8]], dtype=np.float32))
    (source / "results/splits").mkdir(parents=True)
    fold_index = samples.index[::-1] if wrong_fold_order else samples.index
    pd.DataFrame({"fold": [0, 1]}, index=fold_index).to_csv(source / "results/splits/outer_folds.csv")
    assert not (stage / "raw/computage_bench/computage_train_meta.tsv").exists()
    env = runner.command_environment(tmp_path)
    if wrong_fold_order:
        with pytest.raises(subprocess.CalledProcessError):
            runner.verify_prepared_alignment(source, stage, raw, env)
    else:
        runner.verify_prepared_alignment(source, stage, raw, env)


@pytest.mark.parametrize("interrupt", [False, True])
def test_adapter_failure_cleans_process_group_and_restores_handlers(tmp_path, monkeypatch, interrupt):
    """Controller failure or SIGTERM cannot leave ignored cleanup of its child group."""
    events = []
    prior = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}

    class Process:
        """Model only process lifetime; never start an actual child for this test."""
        pid = 12345678
        waits = 0

        def wait(self, timeout=None):
            """Emit a signal during the first wait or represent a failed controller."""
            self.waits += 1
            if interrupt and self.waits == 1:
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            return -9

    def popen(argv, **kwargs):
        """Assert an independent process group owns every preparation descendant."""
        assert kwargs["start_new_session"] is True
        return Process()

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(runner.os, "killpg", lambda pid, sig: events.append((pid, sig)))
    error = runner.TrainingError if interrupt else subprocess.CalledProcessError
    with pytest.raises(error):
        runner.run_preparation_adapter(["synthetic"], tmp_path, {})
    assert events == [(Process.pid, signal.SIGTERM), (Process.pid, signal.SIGKILL)]
    assert {s: signal.getsignal(s) for s in prior} == prior
