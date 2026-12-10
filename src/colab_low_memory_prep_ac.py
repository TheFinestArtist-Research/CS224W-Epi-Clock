"""Prepare complete frozen common-CpG inputs with bounded host memory.

Only the allocation and reading schedule differ from the frozen common-CpG
builder. Frozen sources and raw files remain unchanged. Two subprocess phases
prevent the probe-presence objects from coexisting with matrix assembly.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import uuid
import warnings

sys.dont_write_bytecode = True
FROZEN_PINS = {
    'build_common_cpgs.py': 'fcf3872605eb948f7f3dc562d105e319d5a102b80dd3b130cfb119550165b2e4',
    'data.py': '0ac372ba2c8d8cd5c3846407954430e2e1c5f42d705e12f941c4d7f515d996e0',
}
PROCESSED = (
    'processed/train_common_betas.npy', 'processed/train_common_cpgs.txt',
    'processed/train_common_samples.tsv', 'processed/train_common_nan_by_study.parquet',
    'processed/train_cpg_presence.parquet', 'processed/train_common_cpg_nan_overall.npy',
    'raw/computage_bench/manifest.json',
)
OWNER_NAME = 'LOW_MEMORY_PREP_CANDIDATE_OWNER.json'


def sha256(path):
    """Hash a file in bounded chunks."""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    """Publish a new JSON artifact atomically without replacing an existing one."""
    path = Path(path)
    if path.exists():
        raise RuntimeError(f'Refusing to overwrite existing artifact: {path}')
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def absolute_no_links(value):
    """Normalize a path while rejecting symlinks and parent traversal."""
    path = Path(value).expanduser()
    if '..' in path.parts:
        raise ValueError('Parent traversal is not allowed')
    path = path.absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError(f'Symlink path is not allowed: {path}')
    return path


def source_inventory(source):
    """Verify entry-point pins and record every frozen source file."""
    src = source / 'src'
    for name, digest in FROZEN_PINS.items():
        if sha256(src / name) != digest:
            raise RuntimeError(f'Unexpected frozen source: {name}')
    result = {}
    for path in sorted(src.rglob('*')):
        if path.is_symlink():
            raise RuntimeError(f'Source symlink is not allowed: {path}')
        if path.is_file():
            if path.suffix == '.pyc':
                raise RuntimeError('Frozen source must not contain cached bytecode')
            result[str(path.relative_to(source))] = sha256(path)
    return result


def raw_inventory(raw):
    """Record raw input identity without claiming a new upstream hash audit."""
    base = raw / 'raw/computage_bench'
    paths = [base / 'manifest.json', base / 'computage_train_meta.tsv']
    paths += sorted((base / 'data/train').glob('computage_train_data_*.parquet'))
    if len(paths) < 3:
        raise RuntimeError('No training parquet inputs found')
    result = {}
    for path in paths:
        absolute_no_links(path)
        stat = path.stat()
        result[str(path.relative_to(raw))] = {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    result['raw/computage_bench/manifest.json']['sha256'] = sha256(base / 'manifest.json')
    result['raw/computage_bench/computage_train_meta.tsv']['sha256'] = sha256(base / 'computage_train_meta.tsv')
    return result


def load_frozen(source, raw, output):
    """Import verified first-party modules with all outputs redirected to scratch."""
    source_inventory(source)
    os.environ['CS224W_DATA'] = str(output)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['MPLCONFIGDIR'] = str(output / 'matplotlib')
    sys.path.insert(0, str(source / 'src'))
    import config
    config.DATA_DIR = output
    config.RAW_DIR = raw / 'raw/computage_bench'
    config.TRAIN_META = config.RAW_DIR / 'computage_train_meta.tsv'
    config.TRAIN_PARQUET_DIR = config.RAW_DIR / 'data/train'
    config.PROCESSED_DIR = output / 'processed'
    config.RESULTS_DIR = output / 'results'
    config.FIGURES_DIR = output / 'figures'
    import data
    import build_common_cpgs as builder
    return config, data, builder


def phase_receipt(output, name, started, extra=None):
    """Record elapsed time and this Linux child process's peak resident memory."""
    receipt = {'phase': name, 'elapsed_seconds': time.monotonic() - started,
               'max_rss_kib_linux': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               'completed_at_utc': datetime.now(timezone.utc).isoformat()}
    receipt.update(extra or {})
    write_json(output / f'{name}_receipt.json', receipt)
    print(json.dumps(receipt), flush=True)


def presence_phase(source, raw, output, batch_size):
    """Calculate original probe-presence semantics, then exit to release its sets."""
    started = time.monotonic()
    cfg, data, _ = load_frozen(source, raw, output)
    import numpy as np
    import pandas as pd
    meta, files = data.load_meta('train'), data.study_files('train')
    if set(files) != set(meta.DatasetID):
        raise RuntimeError('Training study files differ from the metadata studies')
    study_platform = meta.groupby('DatasetID').Platform.agg(
        lambda s: '+'.join(sorted(s.unique(), key=cfg.PLATFORM_ORDER.index)))
    # Common probe names recur across studies. Intern their retained strings
    # and count row existence immediately instead of keeping a second full
    # dictionary of per-study sets. Presence semantics are unchanged.
    counts_file = Counter()
    presence, from_replicates, probes = {}, {}, {}
    for ds, path in files.items():
        ids = data.read_probe_ids(path)
        rows = data.cpg_row_map(ids)
        names, row_lists = [sys.intern(c) for c in rows], list(rows.values())
        first = np.fromiter((r[0] for r in row_lists), dtype=np.int64, count=len(row_lists))
        multi = [j for j, r in enumerate(row_lists) if len(r) > 1]
        groups = {p: list(g.index) for p, g in meta[meta.DatasetID == ds].groupby('Platform')}
        observed = data.row_observed_counts(path, groups, batch_size=batch_size)
        measured = np.ones(len(names), dtype=bool)
        unmeasured = {}
        for p, cnt in observed.items():
            got = cnt[first] > 0
            for j in multi:
                got[j] = cnt[row_lists[j]].sum() > 0
            unmeasured[p] = int((~got).sum())
            measured &= got
        counts_file.update(names)
        presence[ds] = {c for c, m in zip(names, measured) if m}
        from_replicates[ds] = {sys.intern(c) for c, r in rows.items() if data.SUFFIX.search(ids[r[0]])}
        probes[ds] = {
            'n_rows_total': len(ids), 'n_cg_rows': sum(p.startswith('cg') for p in ids),
            'n_ch_rows': sum(p.startswith('ch') for p in ids),
            'n_rs_rows': sum(p.startswith('rs') for p in ids),
            'n_other_rows': sum(not p.startswith(('cg', 'ch', 'rs')) for p in ids),
            'n_cg_suffixed_rows': sum(p.startswith('cg') and bool(data.SUFFIX.search(p)) for p in ids),
            'n_cpg_in_file': len(rows), 'n_cpg_present': len(presence[ds]),
            'n_cpg_in_file_unmeasured': len(rows) - len(presence[ds]),
            'unmeasured_by_platform': ';'.join(f'{p}:{n}' for p, n in unmeasured.items()),
            'n_cpg_from_replicates': len(from_replicates[ds]),
        }
        print(f'Presence: {ds}, {len(presence[ds])} measured CpGs', flush=True)
    n_studies = len(files)
    counts = Counter()
    for names in presence.values():
        counts.update(names)
    common = sorted(c for c, k in counts.items() if k == n_studies)
    if not common:
        raise RuntimeError('Strict common CpG set is empty')
    pure = {p: [ds for ds, sp in study_platform.items() if sp == p] for p in cfg.PLATFORM_ORDER}
    pure = {p: ds for p, ds in pure.items() if ds}
    platform_union = {p: set().union(*(presence[d] for d in ds)) for p, ds in pure.items()}
    platform_inter = {p: set.intersection(*(presence[d] for d in ds)) for p, ds in pure.items()}
    array_common = set.intersection(*platform_union.values())
    pres = pd.DataFrame({'n_studies': pd.Series(counts)})
    for p, ds in pure.items():
        cnt_p = Counter()
        for d in ds:
            cnt_p.update(presence[d])
        pres[f'n_{p}_studies'] = pres.index.map(lambda c: cnt_p.get(c, 0))
    pres.index.name = 'cpg'
    pres.sort_index().to_parquet(output / 'processed/train_cpg_presence.parquet')
    near = [c for c, k in counts.items() if k == n_studies - 1]
    values = np.array(list(counts.values()))
    sample_order, studies = [], []
    for ds, path in files.items():
        columns = data.sample_columns(path)
        keep = [c for c in columns if c in meta.index]
        sample_order.extend(keep)
        studies.append({'dataset': ds, 'raw_path': str(path.relative_to(raw)),
                        'samples': keep, 'n_excluded_samples': len(columns) - len(keep),
                        'platform': study_platform[ds], 'probes': probes[ds],
                        'n_cpg_blocking_common': sum(c not in presence[ds] for c in near)})
    if len(sample_order) != len(meta) or set(sample_order) != set(meta.index):
        raise RuntimeError('Sample membership/order construction is inconsistent')
    (output / 'processed/train_common_cpgs.txt').write_text('\n'.join(common) + '\n')
    summary = {
        'n_samples': len(meta), 'n_studies': n_studies, 'excluded_samples': cfg.EXCLUDED_SAMPLES,
        'n_cpg_union': len(counts), 'n_cpg_common_all_studies': len(common),
        'n_cpg_rows_in_every_file': sum(k == n_studies for k in counts_file.values()),
        'n_cpg_in_file_but_unmeasured': {ds: v['n_cpg_in_file_unmeasured'] for ds, v in probes.items()
                                       if v['n_cpg_in_file_unmeasured']},
        'n_cpg_present_in_at_least': {str(k): int((values >= k).sum()) for k in (46,45,44,43,42,40,35,30,23)},
        'platform_studies_single_platform': {p: len(ds) for p, ds in pure.items()},
        'platform_union_cpgs': {p: len(s) for p, s in platform_union.items()},
        'platform_intersection_cpgs': {p: len(s) for p, s in platform_inter.items()},
        'array_level_common_cpgs': len(array_common),
        'n_common_from_epicv2_replicates': {ds: len(set(common) & s) for ds, s in from_replicates.items() if s},
    }
    curve = pd.DataFrame({'min_studies': np.arange(1, n_studies + 1)})
    curve['n_cpgs'] = [(values >= k).sum() for k in curve.min_studies]
    curve.to_csv(output / 'results/cpg/presence_curve.csv', index=False)
    write_json(output / 'presence_state.json', {'summary': summary, 'studies': studies,
                                               'sample_order': sample_order, 'common': common})
    phase_receipt(output, 'presence', started, {'n_samples': len(meta), 'n_cpgs': len(common)})


def release_matrix_pages(matrix):
    """Flush completed pages and optionally release their Linux resident mappings."""
    matrix.flush()
    import mmap
    if hasattr(matrix._mmap, 'madvise') and hasattr(mmap, 'MADV_DONTNEED'):
        matrix._mmap.madvise(mmap.MADV_DONTNEED)


class BoundedStudyReader:
    """Read small column blocks while retaining the original replicate layout.

    NumPy can change float32 reduction order when an axis becomes contiguous.
    Replicate means therefore retain the frozen reader's original 256-column
    shape and column positions, including its genuine final singleton block.
    Padding unused columns does not mix values between samples.
    """

    def __init__(self, data, path, common, samples):
        """Cache the frozen row mapping and schema once for this study."""
        import numpy as np
        self.data, self.path, self.samples = data, path, samples
        ids = data.read_probe_ids(path)
        row_map = data.cpg_row_map(ids)
        if any(c not in row_map for c in common):
            raise RuntimeError('A phase-1 common CpG is absent from phase-2 input')
        self.single = np.array([row_map[c][0] if len(row_map[c]) == 1 else -1 for c in common])
        self.multi = {j: row_map[c] for j, c in enumerate(common) if len(row_map[c]) > 1}
        self.cg_rows = np.array([i for i, pid in enumerate(ids) if pid.startswith('cg')])
        schema = data.pq.ParquetFile(path).schema_arrow
        # Preserve promotion over the full original block, even with mixed
        # floating sample-column dtypes; approved raw inputs use float32.
        self.dtypes = [np.dtype(schema.field(s).type.to_pandas_dtype()) for s in samples]
        if any(dtype.kind != 'f' for dtype in self.dtypes):
            raise RuntimeError('Unexpected non-floating sample-column type')

    def blocks(self, maximum):
        """Yield bounded blocks without crossing an original 256-column boundary."""
        first = 0
        while first < len(self.samples):
            stop = min(first + maximum, (first // 256 + 1) * 256, len(self.samples))
            yield first, stop
            first = stop

    def read(self, first, stop):
        """Apply original probe selection and QC to at most 16 raw columns."""
        import numpy as np
        if not 0 < stop - first <= 16 or first // 256 != (stop - 1) // 256:
            raise ValueError('Invalid bounded sample block')
        batch = self.samples[first:stop]
        original_first = (first // 256) * 256
        original_stop = min(original_first + 256, len(self.samples))
        original_width = original_stop - original_first
        original_dtype = np.result_type(*self.dtypes[original_first:original_stop])
        table = self.data.pq.read_table(self.path, columns=batch)
        block = np.column_stack([table.column(s).to_numpy(zero_copy_only=False) for s in batch])
        block = block.astype(original_dtype, copy=False)
        del table
        cg_block = block[self.cg_rows]
        missing = np.isnan(cg_block)
        finite = cg_block[np.isfinite(cg_block)]
        qc = {'n_cg_rows': len(self.cg_rows),
              'sample_nan_all_cg': missing.sum(axis=0), 'cg_row_nan': missing.sum(axis=1),
              'n_out_of_range': int(((finite < 0) | (finite > 1)).sum()),
              'n_inf': int(np.isinf(cg_block).sum())}
        del cg_block, missing, finite
        out = block[np.where(self.single >= 0, self.single, 0)]
        position = first - original_first
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            for j, rows in self.multi.items():
                padded = np.zeros((len(rows), original_width), dtype=original_dtype)
                padded[:, position:position + len(batch)] = block[rows]
                out[j] = np.nanmean(padded, axis=0)[position:position + len(batch)]
        return out.T.astype(np.float32, copy=False), batch, qc


def matrix_phase(source, raw, output, batch_size, skip_render):
    """Write every sample in order and reconstruct original QC with integer sums."""
    started = time.monotonic()
    _, data, builder = load_frozen(source, raw, output)
    import numpy as np
    import pandas as pd
    state = json.loads((output / 'presence_state.json').read_text())
    common, studies = state['common'], state['studies']
    summary = state['summary']
    meta = data.load_meta('train')
    shape = (len(meta), len(common))
    temporary = output / 'processed' / ('matrix_' + uuid.uuid4().hex + '.partial.npy')
    matrix = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32, shape=shape)
    all_cpg_nan = np.zeros(len(common), dtype=np.int64)
    sample_rows, study_rows, nan_by_study = [], [], {}
    offset = 0
    for index, study in enumerate(studies, 1):
        ds, keep = study['dataset'], study['samples']
        path = raw / study['raw_path']
        reader = BoundedStudyReader(data, path, common, keep)
        cpg_nan_count = np.zeros(len(common), dtype=np.int64)
        sample_common_nan, sample_all_nan = [], []
        qc_total = {'cg_row_nan': None, 'n_out_of_range': 0, 'n_inf': 0, 'n_cg_rows': None}
        for first, stop in reader.blocks(batch_size):
            batch = keep[first:stop]
            values, sample_ids, qc = reader.read(first, stop)
            if sample_ids != batch:
                raise RuntimeError('Frozen reader changed sample order')
            if qc_total['n_cg_rows'] not in (None, qc['n_cg_rows']):
                raise RuntimeError('Inconsistent per-block probe count')
            qc_total['n_cg_rows'] = qc['n_cg_rows']
            qc_total['cg_row_nan'] = (qc['cg_row_nan'].copy() if qc_total['cg_row_nan'] is None
                                      else qc_total['cg_row_nan'] + qc['cg_row_nan'])
            qc_total['n_out_of_range'] += qc['n_out_of_range']
            qc_total['n_inf'] += qc['n_inf']
            matrix[offset:offset + len(batch)] = values
            missing = np.isnan(values)
            counts = missing.sum(axis=0, dtype=np.int64)
            cpg_nan_count += counts
            all_cpg_nan += counts
            sample_common_nan.extend(missing.sum(axis=1, dtype=np.int64).tolist())
            sample_all_nan.extend(qc['sample_nan_all_cg'].tolist())
            offset += len(batch)
            del values, missing, qc
            release_matrix_pages(matrix)
        cpg_nan = cpg_nan_count / len(keep)
        nan_by_study[ds] = cpg_nan.astype(np.float32)
        s_nan_common = np.array(sample_common_nan, dtype=np.int64) / len(common)
        s_nan_all = np.array(sample_all_nan, dtype=np.int64) / qc_total['n_cg_rows']
        for sid, a, b in zip(keep, s_nan_common, s_nan_all):
            sample_rows.append({'SampleID': sid, 'DatasetID': ds, 'Platform': meta.at[sid, 'Platform'],
                                'nan_frac_common': a, 'nan_frac_all_cg': b})
        study_rows.append({
            'DatasetID': ds, 'platform': study['platform'], 'n_samples': len(keep),
            'n_excluded_samples': study['n_excluded_samples'], **study['probes'],
            'n_cg_rows_all_nan': int((qc_total['cg_row_nan'] == len(keep)).sum()),
            'nan_frac_all_cg': float(qc_total['cg_row_nan'].sum() / (qc_total['n_cg_rows'] * len(keep))),
            'nan_frac_common': float(cpg_nan_count.sum() / (len(keep) * len(common))),
            'n_common_any_nan': int((cpg_nan > 0).sum()),
            'n_common_nan_gt_10pct': int((cpg_nan > 0.10).sum()),
            'n_common_all_nan': int((cpg_nan == 1).sum()),
            'max_sample_nan_frac_common': float(s_nan_common.max()),
            'n_samples_nan_gt_5pct_common': int((s_nan_common > 0.05).sum()),
            'n_out_of_range_values': qc_total['n_out_of_range'], 'n_inf_values': qc_total['n_inf'],
            'n_cpg_blocking_common': study['n_cpg_blocking_common'],
        })
        print(f'Matrix: [{index}/{len(studies)}] {ds}, {len(keep)} samples, rows complete {offset}', flush=True)
        del reader
    if offset != len(meta):
        raise RuntimeError('Final matrix row count differs from metadata')
    release_matrix_pages(matrix)
    del matrix
    os.replace(temporary, output / 'processed/train_common_betas.npy')
    sample_df = pd.DataFrame(sample_rows).set_index('SampleID')
    if sample_df.index.tolist() != state['sample_order']:
        raise RuntimeError('Written sample order differs from phase 1')
    folds = pd.read_csv(source / 'results/splits/outer_folds.csv', index_col=0)
    if not folds.index.equals(sample_df.index):
        raise RuntimeError('Frozen folds/matrix order mismatch')
    meta.loc[sample_df.index].to_csv(output / 'processed/train_common_samples.tsv', sep='\t')
    pd.DataFrame(nan_by_study, index=pd.Index(common, name='cpg')).to_parquet(output / 'processed/train_common_nan_by_study.parquet')
    study_df = pd.DataFrame(study_rows).set_index('DatasetID').sort_values('n_cpg_present')
    study_df.to_csv(output / 'results/cpg/missing_by_study.csv')
    sample_df.to_csv(output / 'results/cpg/missing_by_sample.csv')
    overall = all_cpg_nan / len(meta)
    max_study = pd.DataFrame(nan_by_study, index=common).max(axis=1).to_numpy()
    edges = [(0,0), (0,0.001), (0.001,0.01), (0.01,0.05), (0.05,0.10), (0.10,0.20), (0.20,0.50), (0.50,1.0)]
    dist = []
    for lo, hi in edges:
        sel_o = (overall == 0) if hi == 0 else (overall > lo) & (overall <= hi)
        sel_m = (max_study == 0) if hi == 0 else (max_study > lo) & (max_study <= hi)
        dist.append({'nan_frac_bin': '0' if hi == 0 else f'({lo:g}, {hi:g}]',
                     'n_cpgs_by_overall_nan': int(sel_o.sum()), 'n_cpgs_by_worst_study_nan': int(sel_m.sum())})
    pd.DataFrame(dist).to_csv(output / 'results/cpg/cpg_nan_distribution.csv', index=False)
    np.save(output / 'processed/train_common_cpg_nan_overall.npy', overall.astype(np.float32))
    summary.update({
        'matrix_shape': list(shape), 'matrix_gb_float32': round(shape[0] * shape[1] * 4 / 1e9, 2),
        'nan_frac_overall': float(all_cpg_nan.sum() / (shape[0] * shape[1])),
        'n_common_cpgs_no_nan': int((overall == 0).sum()),
        'n_common_cpgs_nan_gt_1pct': int((overall > 0.01).sum()),
        'n_common_cpgs_nan_gt_5pct': int((overall > 0.05).sum()),
        'n_common_cpgs_nan_gt_10pct': int((overall > 0.10).sum()),
        'n_common_cpgs_all_nan_in_some_study': int((max_study == 1).sum()),
        'n_samples_nan_gt_1pct': int((sample_df.nan_frac_common > 0.01).sum()),
        'n_samples_nan_gt_5pct': int((sample_df.nan_frac_common > 0.05).sum()),
        'max_sample_nan_frac': float(sample_df.nan_frac_common.max()),
        'n_out_of_range_values': int(study_df.n_out_of_range_values.sum()),
        'n_inf_values': int(study_df.n_inf_values.sum()),
        'runtime_s': round(time.monotonic() - started + json.loads((output / 'presence_receipt.json').read_text())['elapsed_seconds'], 1),
    })
    write_json(output / 'results/cpg/summary.json', summary)
    if not skip_render:
        builder.make_figure()
    builder.write_report()
    phase_receipt(output, 'matrix', started, {'shape': list(shape), 'fold_order_verified': True})


def controller(args, source, raw, output):
    """Own a new isolated output root and publish success only after both phases."""
    for other in [source, raw]:
        if output == other or other in output.parents or output in other.parents:
            raise ValueError('Output root must be separate from source and raw input roots')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output root must be new or empty; interrupted attempts are preserved')
    src_before, raw_before = source_inventory(source), raw_inventory(raw)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / OWNER_NAME, {'purpose': 'candidate_memory_bounded_prep', 'source': str(source),
                                    'raw': str(raw), 'adapter_sha256': sha256(__file__)})
    for name in ['processed', 'results/cpg', 'figures', 'raw/computage_bench']:
        (output / name).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(raw / 'raw/computage_bench/manifest.json', output / 'raw/computage_bench/manifest.json')
    base = [sys.executable, '-B', str(Path(__file__).absolute()), '--source-root', str(source),
            '--raw-data-root', str(raw), '--output-root', str(output), '--batch-size', str(args.batch_size)]
    if args.skip_render:
        base += ['--skip-render']
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONOPTIMIZE': '0', 'PYTHONUNBUFFERED': '1'}
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    started = time.monotonic()
    try:
        for phase in ['presence', 'matrix']:
            print(f'Data preparation phase: {phase}', flush=True)
            subprocess.run(base + ['--phase', phase], check=True, env=env)
        if source_inventory(source) != src_before or raw_inventory(raw) != raw_before:
            raise RuntimeError('Source or raw input identity changed during preparation')
        produced = {name: {'sha256': sha256(output / name), 'bytes': (output / name).stat().st_size} for name in PROCESSED}
        write_json(output / 'PREPARATION_CANDIDATE_COMPLETE.json', {
            'status': 'candidate_preparation_completed_not_yet_validated',
            'source_files': src_before, 'raw_inputs': raw_before, 'adapter_sha256': sha256(__file__),
            'batch_size': args.batch_size, 'processed': produced,
            'elapsed_seconds': time.monotonic() - started, 'source_and_raw_unchanged': True,
            'warning': 'Completion is not proof of parity with original preparation or Colab resource feasibility.',
        })
    except Exception as error:
        write_json(output / 'PREPARATION_CANDIDATE_FAILED.json', {
            'status': 'failed', 'error_type': type(error).__name__, 'error': str(error),
            'elapsed_seconds': time.monotonic() - started, 'source_unchanged': source_inventory(source) == src_before,
        })
        raise


def main():
    """Run the candidate in a new scratch root; internal phases require ownership."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', required=True)
    parser.add_argument('--raw-data-root', required=True)
    parser.add_argument('--output-root', required=True)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--skip-render', action='store_true', help='Skip plot rendering for synthetic parity fixtures only')
    parser.add_argument('--phase', choices=['presence', 'matrix'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 16:
        parser.error('batch-size must be between 1 and 16')
    source, raw, output = map(absolute_no_links, [args.source_root, args.raw_data_root, args.output_root])
    if args.phase:
        owner = json.loads((output / OWNER_NAME).read_text())
        if owner != {'purpose': 'candidate_memory_bounded_prep', 'source': str(source),
                     'raw': str(raw), 'adapter_sha256': sha256(__file__)}:
            raise RuntimeError('Candidate ownership marker mismatch')
        if args.phase == 'presence':
            presence_phase(source, raw, output, args.batch_size)
        else:
            matrix_phase(source, raw, output, args.batch_size, args.skip_render)
    else:
        controller(args, source, raw, output)


if __name__ == '__main__':
    main()
