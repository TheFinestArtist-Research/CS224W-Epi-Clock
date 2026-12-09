"""Byte-exact parity against the frozen builder using only synthetic local data.

These tests need no shared data, network, GPU, saved model, or external fixture.
They exercise the original 256-column replicate layout, small-block singleton
ends, genuine 257th-column tails, and mixed float32/float64 promotion.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE_MODULES = ("config.py", "data.py", "build_common_cpgs.py", "meta_summary.py", "plot_style.py")
PROCESSED = (
    "processed/train_common_betas.npy", "processed/train_common_cpgs.txt",
    "processed/train_common_samples.tsv", "processed/train_common_nan_by_study.parquet",
    "processed/train_cpg_presence.parquet", "processed/train_common_cpg_nan_overall.npy",
    "raw/computage_bench/manifest.json",
)
QC_FILES = ("missing_by_study.csv", "missing_by_sample.csv", "presence_curve.csv",
            "cpg_nan_distribution.csv", "summary.json", "missing_report.md")


def digest(path: Path) -> str:
    """Fingerprint a small source or synthetic artifact without modifying it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    """Write a strict local fixture manifest, never a download or shared result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def make_fixture(root: Path, source: Path) -> dict:
    """Build small studies that exercise probe, platform and batch semantics."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw_root = root / 'synthetic_inputs'
    raw = raw_root / 'raw/computage_bench'
    parquet_root = raw / 'data/train'
    parquet_root.mkdir(parents=True)
    metadata_rows = []
    expected_order = []
    study_specs = [('GSE_SYN_A', 17, 'GPL13534'),
                   ('GSE_SYN_B', 33, 'GPL29753'),
                   ('GSE_SYN_C', 257, 'mixed'),
                   ('GSE_SYN_D', 257, 'GPL29753')]
    for study, retained, platform in study_specs:
        # Deliberately reverse the numeric suffix; sorting names would be wrong.
        samples = [f'GSM_SYN_{study}_{retained-i:04d}' for i in range(retained)]
        if study == 'GSE_SYN_A':
            samples.insert(8, 'GSM2126406')  # The real config's predeclared exclusion.
        expected_order.extend(s for s in samples if s != 'GSM2126406')
        probes = ['cg00000001', 'ch000001', 'cg00000002_TC11', 'cg00000002',
                  'cg00000003', 'rs000001', 'cg00000003', 'cg00000005',
                  'cg00000006', 'cg00000008', 'cg00000009', 'ctl_000001']
        if study != 'GSE_SYN_C':
            probes.append('cg00000007')  # Absent only from the mixed-platform study.
        if study in {'GSE_SYN_B', 'GSE_SYN_D'}:
            # These replicate sets span parquet row groups, with no plain row.
            probes.extend(f'cg00000004_TC{i:02d}' for i in range(1, 4))
            probes.extend(f'cg00000010_TC{i:02d}' for i in range(1, 34))
        else:
            probes.extend(['cg00000004', 'cg00000010'])
        values = np.empty((len(probes), len(samples)), dtype=np.float32)
        for row, probe in enumerate(probes):
            values[row] = np.float32(0.1 + (row % 8) / 10)
            if probe == 'cg00000001':
                values[row, -1] = np.nan
            elif probe == 'cg00000002_TC11':
                values[row] = np.float32(0.999)
            elif probe == 'cg00000002':
                values[row] = np.float32(0.25)
            elif probe == 'cg00000003':
                # cpg_row_map keeps the last duplicate plain row.
                values[row] = np.float32(0.125 if row == 4 else 0.875)
            elif probe == 'cg00000005' and study == 'GSE_SYN_C':
                values[row, 1::2] = np.nan  # Entire EPIC platform is unmeasured.
            elif probe == 'cg00000006' and study == 'GSE_SYN_A':
                values[row] = np.nan
            elif probe == 'cg00000008':
                values[row, :4] = [np.inf, -np.inf, 1.25, -0.25]
            elif probe == 'cg00000009':
                values[row, ::2] = np.float32(-0.0)
                values[row, 1::2] = np.float32(0.0)
            elif probe.startswith('cg00000004_TC'):
                number = int(probe[-2:])
                values[row] = (np.float32([0.1, 0.2, 0.7][number - 1])
                               + np.arange(len(samples), dtype=np.float32) * np.float32(0.00001 * number))
                values[row, 5] = np.nan  # All replicates missing for one sample.
            elif probe.startswith('cg00000010_TC'):
                number = int(probe[-2:])
                # Adversarial finite values expose altered reduction order.
                choices = [1e8, 1.0, -1e8, 0.1, 0.2, 0.3, 0.4]
                values[row] = (np.float32(choices[(number - 1) % len(choices)])
                               + np.arange(len(samples), dtype=np.float32) * np.float32(0.001 * number))
                values[row, 7] = np.nan

        table = pa.table({'index': pa.array(probes),
                          **{sample: pa.array(values[:, j], type=(pa.float64() if study == 'GSE_SYN_D' and j == 1
                                                               else pa.float32()))
                             for j, sample in enumerate(samples)}})
        pq.write_table(table, parquet_root / f'computage_train_data_{study}.parquet',
                       row_group_size=5)
        for j, sample in enumerate(samples):
            platform_id = ('GPL13534' if j % 2 == 0 else 'GPL21145') if platform == 'mixed' else platform
            metadata_rows.append({'SampleID': sample, 'DatasetID': study,
                                  'PlatformID': platform_id, 'Age': 20.0 + j,
                                  'Gender': None if j % 7 == 0 else ('F' if j % 2 else 'M'),
                                  'CellType': None if j % 9 == 0 else 'CD4 +T cells'})
    # Metadata order intentionally disagrees with parquet/file order.
    meta = pd.DataFrame(metadata_rows[::-1]).set_index('SampleID')
    meta.to_csv(raw / 'computage_train_meta.tsv', sep='\t')
    manifest = {'schema_version': 1, 'purpose': 'synthetic_fixture_only_not_public_data',
                'files': {str(p.relative_to(raw)): {'sha256': digest(p), 'bytes': p.stat().st_size}
                          for p in sorted(raw.rglob('*')) if p.is_file()}}
    write_json(raw / 'manifest.json', manifest)
    copied_source = root / 'synthetic_source'
    (copied_source / 'src').mkdir(parents=True)
    for name in SOURCE_MODULES:
        shutil.copyfile(source / 'src' / name, copied_source / 'src' / name)
    folds = pd.DataFrame({'lso_s0': [i % 5 for i in range(len(expected_order))]},
                         index=pd.Index(expected_order, name='SampleID'))
    folds_path = copied_source / 'results/splits/outer_folds.csv'
    folds_path.parent.mkdir(parents=True)
    folds.to_csv(folds_path)
    return {'raw_root': str(raw_root), 'source_root': str(copied_source),
            'expected_samples': expected_order, 'retained_study_sizes': [17, 33, 257, 257],
            'expected_common_cpgs': ['cg00000001', 'cg00000002', 'cg00000003',
                                    'cg00000004', 'cg00000008', 'cg00000009', 'cg00000010']}



def original_compute(source: Path, raw_root: Path, output_root: Path) -> None:
    """Run the unchanged original builder with every output redirected to scratch."""
    os.environ["CS224W_DATA"] = str(raw_root)
    sys.path.insert(0, str(source / "src"))
    import config
    config.PROCESSED_DIR = output_root / "processed"
    config.RESULTS_DIR = output_root / "results"
    config.FIGURES_DIR = output_root / "figures"
    for path in (config.PROCESSED_DIR, config.RESULTS_DIR, config.FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)
    import build_common_cpgs as builder
    builder.compute()
    builder.write_report()
    target = output_root / "raw/computage_bench/manifest.json"
    target.parent.mkdir(parents=True)
    shutil.copyfile(raw_root / "raw/computage_bench/manifest.json", target)


def run_child(command: list[str], root: Path) -> None:
    """Execute only a synthetic preparation subprocess and expose any failure."""
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONOPTIMIZE": "0",
                   "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(root / "matplotlib"),
                   "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
    environment.pop("PYTHONPATH", None)
    environment.pop("PYTHONHOME", None)
    process = subprocess.run(command, cwd=root, env=environment, capture_output=True,
                             text=True, timeout=180)
    assert process.returncode == 0, process.stdout + "\n" + process.stderr


@pytest.fixture(scope="module")
def prepared_fixture(tmp_path_factory):
    """Prepare one original reference for both bounded batch-size comparisons."""
    root = tmp_path_factory.mktemp("bounded_prep_parity").resolve()
    fixture = make_fixture(root, ROOT)
    source = Path(fixture["source_root"])
    original = root / "original_output"
    original_source_hashes = {name: digest(ROOT / "src" / name) for name in SOURCE_MODULES}
    copied_source_hashes = {name: digest(source / "src" / name) for name in SOURCE_MODULES}
    assert original_source_hashes == copied_source_hashes
    run_child([sys.executable, "-B", str(Path(__file__).resolve()), "--original",
               str(source), fixture["raw_root"], str(original)], root)
    yield root, fixture, original
    assert {name: digest(ROOT / "src" / name) for name in SOURCE_MODULES} == original_source_hashes
    assert {name: digest(source / "src" / name) for name in SOURCE_MODULES} == copied_source_hashes
    assert not list((source / "src").rglob("*.pyc"))


@pytest.mark.parametrize("batch_size", [16, 1])
def test_bounded_preparation_matches_every_original_artifact(prepared_fixture, batch_size):
    """Preserve matrix bits, sample/CpG order, platform presence, exclusions and QC."""
    root, fixture, original = prepared_fixture
    output = root / f"bounded_b{batch_size}"
    adapter = ROOT / "src/colab_low_memory_prep_ac.py"
    run_child([sys.executable, "-B", str(adapter), "--source-root", fixture["source_root"],
               "--raw-data-root", fixture["raw_root"], "--output-root", str(output),
               "--batch-size", str(batch_size), "--skip-render"], root)
    for name in PROCESSED:
        left, right = original / name, output / name
        assert right.is_file(), name
        assert left.read_bytes() == right.read_bytes(), name
        if right.suffix == ".parquet":
            pd.testing.assert_frame_equal(pd.read_parquet(left), pd.read_parquet(right),
                                          check_exact=True, check_dtype=True, check_like=False)
        elif right.suffix == ".npy":
            a, b = np.load(left, allow_pickle=False), np.load(right, allow_pickle=False)
            assert a.dtype == b.dtype == np.dtype("float32"), name
            assert a.shape == b.shape, name
            assert a.tobytes(order="C") == b.tobytes(order="C"), name
    samples = pd.read_csv(output / "processed/train_common_samples.tsv", sep="\t", index_col=0)
    assert samples.index.tolist() == fixture["expected_samples"]
    assert "GSM2126406" not in samples.index
    cpgs = (output / "processed/train_common_cpgs.txt").read_text().splitlines()
    assert cpgs == fixture["expected_common_cpgs"]
    matrix = np.load(output / "processed/train_common_betas.npy", allow_pickle=False)
    # Plain rows override suffixed copies; the last duplicate plain row wins.
    np.testing.assert_array_equal(matrix[:, cpgs.index("cg00000002")], np.float32(0.25))
    np.testing.assert_array_equal(matrix[:, cpgs.index("cg00000003")], np.float32(0.875))
    for name in QC_FILES:
        left, right = original / "results/cpg" / name, output / "results/cpg" / name
        if name == "summary.json":
            a, b = json.loads(left.read_text()), json.loads(right.read_text())
            a.pop("runtime_s")
            b.pop("runtime_s")
            assert a == b
        else:
            assert left.read_bytes() == right.read_bytes(), name
    complete = json.loads((output / "PREPARATION_CANDIDATE_COMPLETE.json").read_text())
    assert complete["adapter_sha256"] == digest(adapter)
    assert complete["source_and_raw_unchanged"] is True
    assert complete["batch_size"] == batch_size
    assert set(complete["processed"]) == set(PROCESSED)
    for name, expected in complete["processed"].items():
        assert expected == {"sha256": digest(output / name), "bytes": (output / name).stat().st_size}


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "--original":
        raise SystemExit("This test module's child mode only runs its synthetic original reference")
    original_compute(*map(Path, sys.argv[2:]))
