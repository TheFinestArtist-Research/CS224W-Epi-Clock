"""Plan and run frozen first-party research units on a Colab CUDA GPU.

The default is read-only planning. ``--execute`` downloads the complete public
training split and runs selected, unabridged units. Source and outputs are kept in
an exclusively owned working directory; the verified support package is read-only.
No archived result, third-party model, external benchmark or shared Data is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from typing import Any
import uuid

SUPPORT_SHA256 = "4511850e5c959f0e46ed53bd61d6913d9f8d5fb0bac00a475ecb9f9cfb81f853"
HF_REVISION = "3cf52681537b303a5b7e21df03a3ae0a94ed497e"
SOURCE_COMMITS = {
    "source_primary": "6758b83300e6d1497be5f8f714946d21373210ad",
    "source_rotations": "80d67afe351f7fad2ef4d537fdd7a20a5ef6c221",
    "source_track4": "363fc6fae82aa314535f9b05781040e1be97c1f7",
}
SOURCES = {"t1": "source_primary", "t2": "source_primary", "t3": "source_primary",
           "t3-rotations": "source_rotations", "t4": "source_track4"}
UNAVAILABLE = {
    "t1": ["external/graphage_kaggle/cpgsite-info/GPL8490_HumanMethylation27_270596_v.1.2.csv",
           "external/altumage/multi_platform_cpgs.pkl",
           "external/computage/computage-0.1.7-py3-none-any.whl (clock CSVs only)",
           "processed/cpg_gene_map.parquet (or both HM450/EPIC Infinium annotations)"],
    "t2": ["external/infinium/HM450.hg38.manifest.gencode.v36.tsv.gz",
           "external/genage/human_genes.zip", "external/cellage/cellAge.zip",
           "processed/cpg_gene_map.parquet", "processed/string_gene_edges.parquet"],
    "t4": ["all Track 1 probe/annotation inputs", "GenAge and CellAge gene sets",
           "processed/bench_common_betas.npy", "processed/bench_common_samples.tsv",
           "computage/data_library/BenchBSB_table.csv inside the pinned ComputAge wheel",
           "separate saved-model fit/reload verification before benchmark scoring"],
}
OWNER = {"schema_version": 1, "purpose": "cs224w-frozen-colab-training",
         "support_manifest_sha256": SUPPORT_SHA256, "huggingface_revision": HF_REVISION}
PROCESSED = (
    "processed/train_common_betas.npy", "processed/train_common_cpgs.txt",
    "processed/train_common_samples.tsv", "processed/train_common_nan_by_study.parquet",
    "processed/train_cpg_presence.parquet", "processed/train_common_cpg_nan_overall.npy",
    "raw/computage_bench/manifest.json",
)
PREFIX = "_ac_colab_frozen"
DEPENDENCIES = ("numpy", "pandas", "pyarrow", "scipy", "sklearn", "torch", "torch_geometric",
                "networkx", "matplotlib", "seaborn", "lightgbm", "psutil")


class TrainingError(RuntimeError):
    """A prerequisite or provenance check failed before continuing the run."""


def sha256(path: Path) -> str:
    """Hash a file without loading large arrays into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    """Read a JSON document with a useful missing-file error."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise TrainingError(f"Cannot read valid JSON: {path}: {error}") from error


def atomic_json(path: Path, value: Any) -> None:
    """Publish a synced JSON receipt; preserve old receipts and interrupted temps."""
    if path.exists():
        if read_json(path) != value:
            raise TrainingError(f"Existing receipt differs; refusing overwrite: {path}")
        return
    # A killed process can leave its temporary file behind. A unique sibling
    # lets the next invocation publish without removing that earlier evidence.
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def regular_file(path: Path) -> None:
    """Reject symlink files and parents before reading trusted inputs."""
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
        raise TrainingError(f"Symlink is not permitted: {path}")
    if not path.is_file():
        raise TrainingError(f"Required file is absent: {path}")


def verify_source(package: Path, source_name: str, copy_root: Path | None = None) -> dict:
    """Verify the hard-pinned support manifest and every selected source byte."""
    manifest_path = package / "SUPPORT_MANIFEST.json"
    regular_file(manifest_path)
    if sha256(manifest_path) != SUPPORT_SHA256:
        raise TrainingError("Support manifest differs from the audited release pin")
    manifest = read_json(manifest_path)
    files = manifest["files"]
    selected = {name.removeprefix(source_name + "/"): item for name, item in files.items()
                if name.startswith(source_name + "/")}
    if not selected or "src/support_tune_blend_ac.py" not in selected:
        raise TrainingError(f"Frozen source is absent: {source_name}")
    base = copy_root if copy_root is not None else package / source_name
    for name, expected in selected.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise TrainingError("Unsafe source path in manifest")
        path = base / relative
        regular_file(path)
        if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise TrainingError(f"Frozen source changed: {path}")
    # Reject unexpected executable source files, which could shadow imports.
    expected_source = {name for name in selected if name.startswith("src/")}
    observed_source = {str(path.relative_to(base)) for path in (base / "src").rglob("*")
                       if path.is_file()}
    if observed_source != expected_source:
        raise TrainingError("Unexpected or missing files in frozen src/")
    git_env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    commit = subprocess.check_output(["git", "-C", str(base), "rev-parse", "HEAD"],
                                     text=True, env=git_env).strip()
    if commit != SOURCE_COMMITS[source_name]:
        raise TrainingError(f"Unexpected frozen source commit: {commit}")
    return selected


def validate_work_dir(package: Path, work: Path) -> None:
    """Allow only a new or previously claimed scratch directory, never shared Data."""
    if not work.is_absolute():
        raise TrainingError("--work-dir must be absolute")
    if ".." in work.parts:
        raise TrainingError("Working directory must not contain parent traversal")
    if work.is_symlink() or any(parent.is_symlink() for parent in work.parents):
        raise TrainingError("Working-directory symlinks are not permitted")
    package = package.resolve()
    if work == package or package in work.parents or work in package.parents:
        raise TrainingError("Working directory must be separate from the verified package")
    lowered = [part.lower() for part in work.parts]
    if "data" in lowered or work in (Path.home(), Path("/"), Path("/content"), Path("/tmp")):
        raise TrainingError("Choose a dedicated scratch folder; shared Data and broad roots are forbidden")
    marker = work / "COLAB_TRAINING_OWNER.json"
    if work.exists():
        if not work.is_dir():
            raise TrainingError("Working path is not a directory")
        if marker.exists():
            regular_file(marker)
            if read_json(marker) != OWNER:
                raise TrainingError("Working-directory ownership/provenance marker differs")
        elif any(work.iterdir()):
            raise TrainingError("Existing nonempty directory is not owned by this launcher")
        # Resume never follows an output or data symlink into a shared directory.
        for path in work.rglob("*"):
            if path.is_symlink():
                raise TrainingError(f"Symlink inside working directory: {path}")


def validate_selection(track: str, seeds: list[int], folds: list[int]) -> None:
    """Restrict choices to the frozen seed/fold protocol."""
    if track not in SOURCES:
        raise TrainingError(f"Unknown track: {track}")
    if not seeds or len(seeds) != len(set(seeds)) or not set(seeds) <= {0, 1, 2}:
        raise TrainingError("Seeds must be a unique nonempty subset of 0, 1, 2")
    if not folds or len(folds) != len(set(folds)) or not set(folds) <= set(range(5)):
        raise TrainingError("Folds must be a unique nonempty subset of 0, 1, 2, 3, 4")


def unit_command(track: str, seed: int, fold: int, tag: str, python: str) -> list[str]:
    """Return the unchanged runner invocation with its complete scientific settings."""
    if track == "t3":
        return ["bash", "src/final_push_units_ac.sh", "t3", PREFIX, str(seed), str(fold),
                "--device", "cuda", "--k", "2000", "--n-reps", "3"]
    if track == "t3-rotations":
        return [python, "src/support_tune_blend_ac.py", "--only-rotations", "--seeds", str(seed),
                "--folds", str(fold), "--device", "cuda", "--k", "2000", "--out-tag", tag]
    raise TrainingError(f"{track} lacks pinned external prerequisites and is not executable")


def make_plan(package: Path, work: Path, track: str, seeds: list[int], folds: list[int],
              python: str = sys.executable) -> dict:
    """Describe scope and exact commands without creating files or downloading data."""
    validate_selection(track, seeds, folds)
    validate_work_dir(package, work)
    source_name = SOURCES[track]
    verify_source(package, source_name)
    source = work / source_name
    supported = track not in UNAVAILABLE
    count = len(seeds) * len(folds)
    commands = []
    if supported:
        commands = [{"seed": seed, "fold": fold,
                     "argv": unit_command(track, seed, fold, f"{PREFIX}_s{seed}f{fold}", python)}
                    for seed in seeds for fold in folds]
    return {
        "mode": "frozen_research_training", "track": track, "executable": supported,
        "source_commit": SOURCE_COMMITS[source_name], "source_directory": str(source),
        "data_directory": str(work / "data"), "work_directory": str(work),
        "coverage": f"{count}/15 seed/fold units of {track}; " +
                    ("complete grid for this track" if count == 15 else "subset reproduction"),
        "scope_note": "Even all 15 units reproduce only this chosen track, not the entire article or historical experiments.",
        "settings": ("k=2000; all four tuning configurations; three model repetitions; all primary arms; original stopping rules"
                     if track == "t3" else
                     "five frozen validation rotations; cfg0 and model rep0; all rotation arms; original stopping rules"
                     if track == "t3-rotations" else "Unavailable until external prerequisites have approved historical pins"),
        "accelerator": "CUDA GPU required (for example T4); TPU unsupported; no CPU fallback",
        "data": {"repository": "computage/computage_bench", "revision": HF_REVISION,
                 "download_bytes_observed": 18652735961, "train_parquet_files": 46,
                 "description": "Complete public train split plus metadata, approximately 18.7 GB download; processed matrix and outputs require additional disk.",
                 "disk_advice": "Start with at least 45 GB free. Full tuning can take hours per unit and exceed one Colab session; T4 timings and memory have not been measured."},
        "missing_prerequisites": UNAVAILABLE.get(track, []),
        "unavailable_reason": ("The approved source package has no pinned copies of these external inputs. Existing files or newly calculated hashes do not establish historical provenance."
                               if not supported else None),
        "preparation_commands": [[python, "-I", "src/download_computage.py", "--meta", "--split", "train", "--revision", HF_REVISION],
                                 [python, "src/build_common_cpgs.py", "--force"]] if supported else [],
        "commands": commands,
        "resume": "Verified DONE units are skipped. Incomplete units are preserved and retried in new attempt folders. Neural epochs inside an interrupted unit do not resume.",
        "start": "Plan only. Set START_FULL_TRAINING=True in Colab or add --execute to download and run.",
    }


def command_environment(work: Path) -> dict[str, str]:
    """Isolate data paths, bytecode, thread counts and wrapper logs from shared state."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(CS224W_DATA=str(work / "data"), PYTHON=sys.executable,
               PYTHONDONTWRITEBYTECODE="1", GIT_OPTIONAL_LOCKS="0", MPLBACKEND="Agg",
               MPLCONFIGDIR=str(work / "matplotlib"), FINAL_PUSH_LOG_DIR=str(work / "logs"),
               FINAL_PUSH_MAX_ATTEMPTS="3", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2")
    return env


def run_command(argv: list[str], source: Path, env: dict[str, str]) -> None:
    """Run a known first-party command with inherited progress and strict failure handling."""
    print("Running:", shlex.join(argv), flush=True)
    subprocess.run(argv, cwd=source, env=env, check=True)


def cuda_preflight() -> None:
    """Fail before downloads if a dependency or CUDA GPU is unavailable."""
    code = ("import importlib, json; "
            f"[importlib.import_module(name) for name in {DEPENDENCIES!r}]; "
            "import torch; assert torch.cuda.is_available(), 'CUDA GPU unavailable: select a GPU runtime'; "
            "x=torch.ones(1,device='cuda'); torch.cuda.synchronize(); "
            "print(json.dumps({'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,"
            "'cuda':torch.version.cuda,'memory_bytes':torch.cuda.get_device_properties(0).total_memory}))")
    subprocess.run([sys.executable, "-c", code], check=True)


def ensure_source(package: Path, work: Path, source_name: str) -> Path:
    """Copy a verified snapshot once; resume only byte-identical source copies."""
    source = work / source_name
    if not source.exists():
        # An interrupted copy has no valid snapshot and fails verification rather than being overwritten.
        selected = verify_source(package, source_name)
        source.mkdir()
        for name in selected:
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(package / source_name / name, target)
    verify_source(package, source_name, source)
    for name in ("figures", "results/cpg"):
        (source / name).mkdir(parents=True, exist_ok=True)
    return source


def file_inventory(base: Path, names: tuple[str, ...] | list[str]) -> dict[str, dict]:
    """Record names, lengths and streamed hashes for an owned output inventory."""
    inventory = {}
    for name in names:
        path = base / name
        regular_file(path)
        inventory[name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    return inventory


def prepare_data(source: Path, work: Path, env: dict[str, str]) -> None:
    """Download pinned public files and build the unchanged full training matrix once."""
    data = work / "data"
    receipt = work / "DATA_READY.json"
    if receipt.exists():
        expected = read_json(receipt)
        if expected != {"revision": HF_REVISION, "files": file_inventory(data, PROCESSED)}:
            raise TrainingError("Prepared data differs from its completion receipt")
        print("Verified prepared data; skipping download and preprocessing.", flush=True)
        return
    (data / "processed").mkdir(parents=True, exist_ok=True)
    run_command([sys.executable, "-I", "src/download_computage.py", "--meta", "--split", "train",
                 "--revision", HF_REVISION], source, env)
    # --force repairs an interrupted build in our exclusively owned directory only.
    run_command([sys.executable, "src/build_common_cpgs.py", "--force"], source, env)
    alignment_check = ("import pandas as pd; from build_common_cpgs import load_common_matrix; "
                       "from config import RESULTS_DIR; X,cpgs,samples=load_common_matrix(mmap=True); "
                       "folds=pd.read_csv(RESULTS_DIR/'splits/outer_folds.csv',index_col=0); "
                       "assert folds.index.equals(samples.index), 'Frozen folds/matrix order mismatch'; "
                       "print('Verified full matrix and frozen sample order:', X.shape)")
    run_command([sys.executable, "-c", alignment_check], source / "src", env)
    atomic_json(receipt, {"revision": HF_REVISION, "files": file_inventory(data, PROCESSED)})


def find_attempt(source: Path, seed: int, fold: int) -> tuple[Path | None, str]:
    """Find a completed unit or a fresh attempt without overwriting failed attempts."""
    stem = f"{PREFIX}_s{seed}f{fold}"
    fresh = None
    completed = []
    for attempt in range(3):
        tag = stem + (f"_r{attempt}" if attempt else "")
        folder = source / "results" / f"support_tune_blend{tag}"
        if (folder / "DONE.json").is_file():
            completed.append((folder, tag))
        elif not folder.exists() and fresh is None:
            fresh = tag
    if len(completed) > 1:
        raise TrainingError("Multiple completed attempts for one unit; inspect before selecting")
    if completed:
        return completed[0]
    if fresh is None:
        raise TrainingError(f"Three attempts already exist for s{seed}f{fold}; preserved for inspection")
    return None, fresh


def validate_done(folder: Path, track: str, seed: int, fold: int, source: Path,
                  work: Path, env: dict[str, str]) -> None:
    """Revalidate frozen outputs and pin their bytes before considering a unit complete."""
    cfg = read_json(folder / "config.json")
    if cfg.get("seeds") != [seed] or cfg.get("folds") != [fold] or cfg.get("k") != 2000:
        raise TrainingError("Completed unit does not match frozen selection/settings")
    if cfg.get("commit") != SOURCE_COMMITS[SOURCES[track]] or cfg.get("device") != "cuda":
        raise TrainingError("Completed unit has a different source commit or accelerator")
    if track == "t3":
        if cfg.get("n_reps") != 3 or cfg.get("run_rotations") or cfg.get("include_secondary_archs"):
            raise TrainingError("Completed tuning unit differs from the frozen primary protocol")
        code = "from pathlib import Path; from final_push_merge_ac import validate_unit; validate_unit(Path(__import__('sys').argv[1]))"
    else:
        done = read_json(folder / "DONE.json")
        for name, digest in done.get("file_sha256", {}).items():
            if Path(name).name != name or sha256(folder / name) != digest:
                raise TrainingError("Rotation DONE hashes do not match output files")
        code = ("from pathlib import Path; from rotation_outputs_ac import validate_rotation_outputs; "
                f"validate_rotation_outputs(Path(__import__('sys').argv[1]), {seed}, {fold})")
    # Execute from src so Python imports only the verified frozen implementation.
    run_command([sys.executable, "-c", code, str(folder)], source / "src", env)
    files = sorted(path.name for path in folder.iterdir() if path.is_file())
    receipt = work / "receipts" / f"{track}_s{seed}f{fold}.json"
    receipt.parent.mkdir(exist_ok=True)
    atomic_json(receipt, {"track": track, "seed": seed, "fold": fold,
                          "source_commit": SOURCE_COMMITS[SOURCES[track]],
                          "folder": str(folder.relative_to(work)), "files": file_inventory(folder, files)})


def execute_plan(plan: dict, package: Path, work: Path) -> dict:
    """Provision and execute selected full units, validating every completion marker."""
    if not plan["executable"]:
        raise TrainingError(f"{plan['track']} is unavailable: " + "; ".join(plan["missing_prerequisites"]))
    validate_work_dir(package, work)
    cuda_preflight()
    work.mkdir(parents=True, exist_ok=True)
    atomic_json(work / "COLAB_TRAINING_OWNER.json", OWNER)
    # One writer per owned workspace. OS releases the lock after interruption.
    import fcntl
    with (work / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise TrainingError("Another training process owns this working directory") from error
        source_name = SOURCES[plan["track"]]
        source = ensure_source(package, work, source_name)
        env = command_environment(work)
        prepare_data(source, work, env)
        completed = []
        for unit in plan["commands"]:
            seed, fold = unit["seed"], unit["fold"]
            folder, tag = find_attempt(source, seed, fold)
            if folder is None:
                run_command(unit_command(plan["track"], seed, fold, tag, sys.executable), source, env)
                folder, _ = find_attempt(source, seed, fold)
                if folder is None:
                    raise TrainingError("Runner exited without a completed atomic DONE unit")
            validate_done(folder, plan["track"], seed, fold, source, work, env)
            verify_source(package, source_name, source)
            completed.append({"seed": seed, "fold": fold, "folder": str(folder)})
            print(f"Verified complete: {plan['track']} s{seed}f{fold}", flush=True)
        return {"coverage": plan["coverage"], "completed": completed,
                "note": "New training results; no claim of numerical identity across GPU/library versions."}


def main(argv: list[str] | None = None) -> int:
    """Print a read-only plan, or execute only after the explicit start flag."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--track", choices=tuple(SOURCES), default="t3")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--folds", nargs="+", type=int, default=[0])
    parser.add_argument("--execute", action="store_true")
    options = parser.parse_args(argv)
    try:
        package = options.package_root.expanduser().absolute()
        work = options.work_dir.expanduser().absolute()
        plan = make_plan(package, work, options.track, options.seeds, options.folds)
        print(json.dumps(plan, indent=2, allow_nan=False), flush=True)
        if options.execute:
            report = execute_plan(plan, package, work)
            print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    except (TrainingError, subprocess.CalledProcessError) as error:
        print(f"Full training stopped: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
