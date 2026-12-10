"""Replay the complete saved-results companion from verified private packages.

Usage: python replay_saved_results_ac.py --package-root /path/cs224w_private_reproduction
       --output-dir /path/new_replay_output

First verify the external SHA256 values and extract the source and result archives
into the same fresh directory. This helper verifies every pinned package member,
executes the archived 17-cell notebook in a new Jupyter kernel, and compares all
34 regenerated result CSV files byte for byte. The remaining correlation-audit
CSV keeps exact source values, row identities and decisions while allowing only
1e-12 absolute roundoff in its two independently recomputed diagnostic columns.
Its original four-decimal scientific comparison tolerance remains unchanged.
This helper does not train models, download data,
install packages, access credentials, or modify the input package. Output must be
new and separate from the package. Dependencies: the scientific replay stack plus
nbformat, nbclient, jupyter_client, and ipykernel in the invoking Python environment.

The scientific replay and manifest-derivation logic comes from the independently
reviewed complete-relocation controller, SHA256
58972238c19106de5f383affa9ede52b38af61aa93d07ad4a2ecc816466d29d9.
Only package verification, path configuration, and kernel setup are made portable.
"""
from __future__ import annotations

import argparse
import ast
import copy
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import time
import traceback

# This historical prefix appears only in immutable provenance paths being relocated.
WORKSPACE = Path('/home/anna_intercellular_ai/DBDS')
PYTHON = Path(sys.executable).absolute()
NOTEBOOK_SHA = '494a4991c140ccc8558f06f4c4a57faa723f51e85bc917f062d66e47ced4495c'
README_SHA = 'cbd804b399486fcc52b36f2be7c9c0668bfd6a3011fff163a0e51a82a581e6e1'
SOURCE_INVENTORY_SHA = 'd74331f74566c5dd66f516318259647fb3e142f80c14295ea5d5e72cd00ccf4a'
RESULT_INVENTORY_SHA = '6db78df774a3aaa261de18c872f8445a5ad040d1d6b0c0ed881f41d9850f51ad'
SOURCE_MANIFEST_SHA = '4511850e5c959f0e46ed53bd61d6913d9f8d5fb0bac00a475ecb9f9cfb81f853'
RESULT_MANIFEST_SHA = '99f60c12e013e588c7913764366601bb09e0030680dfbcdc83975d3ad5d6ce90'
SOURCE_ARCHIVE_SHA = 'bb213e3ed986d0ad26c6112f96492282813d52aa78aabdd6ef41f17af1359b66'
RESULT_ARCHIVE_SHA = 'ec5623d454743455296dfa7d1b9107b511d4effa36548872aaa83890daf2d538'
KERNEL = 'cs224w-saved-result-replay'
ROTATION_MANIFEST = 'agent_exchange/reviews/rotation_complete_report_20261208/full15/approved_rotation_manifest.json'
ROTATION_MANIFEST_SHA = 'd8b9db7aa084807c91d7dd5615ec7bf575cf3139e1d67bb5293b755634241033'
LIMIT = 16 * 1024 * 1024
SCOPES = {'historical_p1', 'historical_breadth', 't1', 't2', 't3', 't4', 'rotations'}
COMMITS = {
    'primary': '6758b83300e6d1497be5f8f714946d21373210ad',
    'rotations': '80d67afe351f7fad2ef4d537fdd7a20a5ef6c221',
    'track4': '363fc6fae82aa314535f9b05781040e1be97c1f7',
}
FLAGS = {
    'RUN_P1_REPLAY', 'RUN_HISTORICAL_BREADTH_REPLAY', 'RUN_PRIMARY_REPLAY',
    'RUN_PAIRED_TABLES', 'RUN_TRACK3_CORRELATIONS', 'RUN_RESULT_PLOTS',
    'RUN_ROTATION_REPLAY', 'RUN_TRACK4_AGE_AUDIT', 'RUN_TRACK4_SCORE_AUDIT',
    'RUN_TRACK4_REPORT',
}
T4 = 'agent_exchange/run_artifacts/codex_track4_20261208_363fc6f'
T4_PINS = {
    'report_inputs.json': 'f87ebe811cbbc37ffbc57f1c4429959c70cd4948a3bfd2c460e6d197559af2a9',
    'age_audit.json': '1f0a4f06b3800458d2a5c39d123e732b6df00c36687ff31b8d7f3666acceed4c',
    'aa_audit.json': 'c44d73c43a7f3a298503c2c91d002b602d176a056322a5beafe99db0c4fba509',
    'audit_inputs/bench_common_samples.tsv': '5130db5f2424354b0575a2fcc4ce92f12ff2658e53077c41dddcf1ba55b9912d',
    'audit_inputs/BenchBSB_table.csv': '2684a81b2bb5e98cb21149031377ba5056a01a5e354fce344c742286818e6c06',
    'collected/worker4_t4_score_s012/receipt.json': 'a4e4b28c936aa11dc2846d5b473e8853d3a8f9ea9a7c2b6f76ff4b25a0ddd74e',
}
T4_CSV = (
    'hc_study_seed_mae.csv', 'hc_per_seed.csv', 'hc_summary.csv',
    'hc_paired_summary.csv', 'hc_paired_studies.csv', 'native_per_seed.csv',
    'native_summary.csv', 'aa_composite_per_seed.csv', 'aa_composite_summary.csv',
)
ROTATION_CSV = ('unit_metrics.csv', 'summary.csv', 'paired_summary.csv', 'paired_unit_differences.csv')
PAIRED_CSV = ('paired_units.csv', 'paired_per_seed.csv', 'paired_summary.csv')
CORRELATION_CSV = 'track3_correlations/comparisons.csv'
CORRELATION_COLUMNS = (
    'fold_seed', 'outer_fold', 'component', 'mode', 'metric', 'n_val',
    'reported', 'recomputed', 'absolute_difference', 'defined',
    'recomputed_status', 'passed',
)
CORRELATION_DIAGNOSTICS = ('recomputed', 'absolute_difference')
# The scientific tolerance belongs to the unchanged, pinned correlation auditor.
# This separate portability bound applies only to its 17-digit diagnostic CSV.
# CPU-specific BLAS kernels differ by a few float64 ULPs on identical inputs.
CORRELATION_SCIENTIFIC_ATOL = 0.00005 + 1e-12
CORRELATION_PORTABILITY_ATOL = 1e-12
CORRELATION_HELPER_SHA = '07da56f4d9ae595708a416447593b0183a482f0620373ad436dd16d3b0d88155'
CORRELATION_SOURCE_SHA = 'f1992275e8a36d7d0a73b829cc473c34d133e8706ae262bea4f31c8982c35918'


# Independent CSV pins from the reviewed complete-replay approval.
CSV_PINS = {'paired_t1/paired_per_seed.csv': '52e38c07504176e0edc07e1b06102fd6786b2ed7e4d81f43da252422a10920ae',
 'paired_t1/paired_summary.csv': 'ae014990fc57468c63ab8649dd59c84a0d1b1fed4ea06c7d39c216ca9a2104a3',
 'paired_t1/paired_units.csv': '94075b0e33601ba222551c99eb7167d7e6954f0c062b7dee3a705d4486720871',
 'paired_t2/paired_per_seed.csv': '971f1b611ba4bf4a0b30554513f44d480d5bb0efdfa47847e9a578580f441acf',
 'paired_t2/paired_summary.csv': '46674e1c8f9baa607ea75b752184c6aa68796fb81a841362624f55ed178215b8',
 'paired_t2/paired_units.csv': '487695f3e962496d30ed302062af5b96d788bc75ac9279fdb04960d74e97d01c',
 'paired_t3/blend_metadata_summary.csv': '1ac159cd5ec0ae3d413cb57b1b4d84b77c316d74a94572dfa8af122ca2acc5ec',
 'paired_t3/blend_metadata_units.csv': '436e9a525848c43c2a9a1cccc402ced7959a1cd6f1f137b45d7b5dd9469376f9',
 'paired_t3/paired_per_seed.csv': 'b45acd98f6b60a65acef5e558579390644b395c9b6801ef92e92ebb446e14159',
 'paired_t3/paired_summary.csv': '6398c3712645dd1069f9ec2ef1efc08273808fd4be120c60cf4d03d3f6cfd146',
 'paired_t3/paired_units.csv': 'f390a4911562a6ffc886579d4be51f198aed70777a31e972577937f0bd13a838',
 'rotations_report/paired_summary.csv': 'b519b5334228cc2518112dcd83238577901ab1d34995d0122b7412ad0fe654b2',
 'rotations_report/paired_unit_differences.csv': '46b06a7b376a45db095bbeeda287c3d44d9a47d8a052fc70aa801dfa20f7c7f7',
 'rotations_report/summary.csv': '59bc7d5fdacbd2a4db7593269d7e71599e49193365d448ff8d102a81ff7f4515',
 'rotations_report/unit_metrics.csv': '2bc05e21ef69304ec72379b121d1a2255023945624781c4cd423d3010555a238',
 'summary_t1/units_per_seed.csv': 'a7cae5322b528b3b1bd600fa8c0b64cd371fb213cd0a568fb2961c3c962e8760',
 'summary_t1/units_summary.csv': '74257e6d47893c059b79c55acdbee95aa28b87cf8f2643d317c6c17e47861455',
 'summary_t2/units_per_seed.csv': 'c3f4d565195f2d7382615c63e1692b1cf2777ba7e9205af0ddc1d2a45e3860eb',
 'summary_t2/units_summary.csv': '2b385e55b781d96959479d0eb1feda2c30fb8e43616a49b1ed8e728d5398f8b6',
 'summary_t3/all_candidates_per_seed.csv': '61a92ff1c41c8aa61c805979a3933622080817b5cd4322c45e2ec98af68fb47c',
 'summary_t3/all_candidates_summary.csv': '5aec02881be01606821d22ec136643e1bc70d4966df14cdcad55bf30b4d2af6a',
 'summary_t3/blends_per_seed.csv': '10eb1c963e23a0ea9ec1ca7e88c88b09abc13710737fd8cabc7ab4f9859ef0b8',
 'summary_t3/blends_summary.csv': 'b7d9155511e7ccab41ec7378920a250096c49cc2edbeb96ac48989b4988b7770',
 'summary_t3/selected_standalone_per_seed.csv': '103c85e0fd4ee33332ff98a10f993df879c73a045fa86fe5a30bc62e0917b9ed',
 'summary_t3/selected_standalone_summary.csv': '7588b60275d0cbe54fb7801db75dcefcce5b158edc64633861625c6d954b50d5',
 'track3_correlations/comparisons.csv': 'e60feb6b9ce9006a82988ea763ab041885f88587dd2faf59cafec4ee53ef275e',
 'track4_report/aa_composite_per_seed.csv': '51f10a4e91b5c84d7e7d2d293d8bc5d88c5ebdcafb20a93fc028b58bc0e8bb2b',
 'track4_report/aa_composite_summary.csv': 'f47d9fba13150a4c04960403607ae752ea8bac474835f104a11291419c9dbf7a',
 'track4_report/hc_paired_studies.csv': 'e3b2db9ff6c595ea039a4d1e6c560239b4b9c69047ae895b94b4fb4ae654ee1a',
 'track4_report/hc_paired_summary.csv': 'd1019ec0a2059f575e0b38c419088c45323a78d069b461a5d4ac8683d167ea6b',
 'track4_report/hc_per_seed.csv': '7e763b49d2562caecd74bc51f187f924555de0fa6eeff3f906e0166551724ec3',
 'track4_report/hc_study_seed_mae.csv': 'd29f6f4c82f2149b31efd41c715272c3e28daaf9fc969f69d64bcc6384f03c03',
 'track4_report/hc_summary.csv': 'ffcbf722718b1c5ca83969b0ef6d526e7b74ac8b791ed3e411143a2bbabd3ffa',
 'track4_report/native_per_seed.csv': '8dc33fc6f68932805f0393f0fac9fa830544a026540563b952991d1f1cd571e1',
 'track4_report/native_summary.csv': 'e9ddb5acd08fa81f51e93bf30a217db38f4b722799d5b61d97f64446b7e4a762'}

def require(condition, message):
    """Fail explicitly rather than relying on Python's assertion configuration."""
    if not condition:
        raise ValueError(message)


def now():
    """Record actual UTC time for evidence generated by this process."""
    return datetime.now(timezone.utc).isoformat()


def sha(raw):
    """Hash bounded bytes without interpreting their contents."""
    return hashlib.sha256(raw).hexdigest()


def hash_string(value):
    """Require one canonical external digest."""
    require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value), 'Invalid SHA256')
    return value


def plain(path, *, existing=False):
    """Reject relative, traversing, redirected and closed paths before accessing them."""
    path = Path(path)
    require(path.is_absolute() and '..' not in path.parts, 'Absolute canonical path required')
    require(not {'Data', 'Agent', 'runs_with_test_metrics', '.ssh', '.aws'}.intersection(path.parts),
            'Forbidden path')
    require(not path.name.startswith(('train_log_', 'history_', 'q_', '.env')), 'Closed filename')
    require(not any(p.is_symlink() for p in (*path.parents, path)), 'Symlink path refused')
    if existing:
        require(path.exists(), 'Required named path is absent')
    return path


def relative(name):
    """Validate a package member without scanning any directory."""
    require(isinstance(name, str), 'Relative path must be a string')
    path = PurePosixPath(name)
    require(name not in ('', '.') and not path.is_absolute() and str(path) == name
            and '..' not in path.parts and '\\' not in name
            and not any(ord(c) < 32 for c in name), 'Invalid package member')
    require(not {'Data', 'data', 'Agent', 'runs_with_test_metrics', '.ssh', '.aws',
                 '.venv', '__pycache__'}.intersection(path.parts), 'Forbidden package member')
    require(not path.name.startswith(('train_log_', 'history_', 'q_', '.env'))
            and path.suffix not in ('.pt', '.pth', '.npy', '.parquet', '.log', '.pyc', '.pickle', '.pkl'),
            'Forbidden payload type')
    if 'third_party' in path.parts:
        require(len(path.parts) == 6 and path.parts[:3] == ('project', 'results', 'third_party')
                and path.parts[3] in ('graphage_lso', 'relage_lso', 'graphage_seq_lso')
                and path.parts[4] == 'analysis'
                and path.name in ('metrics.csv', 'metrics_by_study.csv', 'paired.csv', 'runs.csv'),
                'Unapproved third-party path')
    return name


def read(path):
    """Read one explicitly named bounded regular file, without following links."""
    path = plain(path, existing=True)
    info = path.stat()
    require(stat.S_ISREG(info.st_mode) and info.st_size <= LIMIT, 'Nonregular or oversized file')
    raw = path.read_bytes()
    require(len(raw) <= LIMIT, 'File grew beyond its limit')
    return raw


def strict_json(raw):
    """Reject duplicate keys and nonfinite JSON numbers."""
    def pairs(items):
        """Keep exactly one value for each evidence key."""
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate JSON key')
            result[key] = value
        return result

    def reject(value):
        """Reject nonstandard NaN and infinity tokens."""
        raise ValueError('Nonfinite JSON token: ' + value)

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)


def pinned(path, expected):
    """Check external approval before parsing or executing the named file."""
    raw = read(path)
    require(sha(raw) == hash_string(expected), 'Approved bytes changed: ' + str(path))
    return raw


def fresh_json(path, value):
    """Write new evidence exclusively, preserving all previous attempts."""
    with plain(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def canonical(value):
    """Compare JSON structures exactly, including booleans and numeric spelling types."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def validate_correlation_audit(audit):
    """Require the original scientific audit, source pins and tolerances unchanged."""
    expected = {
        'status': 'passed', 'unit_count': 15, 'comparison_count': 360,
        'failed_comparisons': 0, 'defined_comparisons': 360,
        'undefined_comparisons': 0, 'atol': CORRELATION_SCIENTIFIC_ATOL,
        'rtol': 0, 'reported_decimal_places': 4,
        'helper_sha256': CORRELATION_HELPER_SHA, 'commit': COMMITS['primary'],
        'scientific_source_sha256': CORRELATION_SOURCE_SHA,
    }
    require(isinstance(audit, dict), 'Correlation audit must be an object')
    require(all(type(audit.get(key)) is type(value) and audit[key] == value
                for key, value in expected.items()),
            'Full correlation replay scientific audit differs')


def compare_correlation_csv(actual, reference):
    """Check only the pinned correlation audit's two portable numerical diagnostics.

    Every source value and decision remains exact. The scientific auditor still
    compares all 360 correlations with its original fixed four-decimal tolerance.
    The much smaller portability bound checks the float64 diagnostic output
    against the archived output; it changes neither calculation nor acceptance
    rule of that auditor. Both byte hashes are retained, including on drift.
    """
    exact_columns = [name for name in CORRELATION_COLUMNS
                     if name not in CORRELATION_DIAGNOSTICS]

    def rows(raw):
        """Parse a strict rectangular audit table and independently check its rows."""
        require(isinstance(raw, bytes), 'Correlation CSV must be bytes')
        reader = csv.reader(io.StringIO(raw.decode('utf-8'), newline=''), strict=True)
        try:
            parsed = list(reader)
        except csv.Error as error:
            raise ValueError('Malformed correlation CSV') from error
        require(parsed and tuple(parsed[0]) == CORRELATION_COLUMNS,
                'Correlation CSV schema differs')
        require(len(parsed) == 361 and all(len(row) == len(CORRELATION_COLUMNS)
                                          for row in parsed[1:]),
                'Correlation CSV row count or width differs')
        result = [dict(zip(CORRELATION_COLUMNS, row)) for row in parsed[1:]]
        identities = set()
        for row in result:
            identity = tuple(row[name] for name in
                             ('fold_seed', 'outer_fold', 'component', 'mode', 'metric'))
            require(identity not in identities, 'Duplicate correlation CSV row identity')
            identities.add(identity)
            require(row['defined'] == row['passed'] == 'True'
                    and row['recomputed_status'] == 'defined',
                    'Correlation CSV contains an undefined or failed comparison')
            require(row['n_val'].isdigit() and int(row['n_val']) > 2,
                    'Defined correlation requires more than two validation samples')
            values = {name: float(row[name]) for name in ('reported', *CORRELATION_DIAGNOSTICS)}
            require(all(math.isfinite(value) for value in values.values()),
                    'Nonfinite correlation diagnostic or source value')
            reported, recomputed, difference = (values[name] for name in
                                                ('reported', *CORRELATION_DIAGNOSTICS))
            require(-1 <= reported <= 1 and reported == round(reported, 4)
                    and -1 <= recomputed <= 1,
                    'Correlation range or source precision differs')
            expected_difference = abs(reported - recomputed)
            require(abs(difference - expected_difference) <= 2 * math.ulp(expected_difference),
                    'Correlation absolute_difference is inconsistent')
            require(0 <= difference <= CORRELATION_SCIENTIFIC_ATOL
                    and expected_difference <= CORRELATION_SCIENTIFIC_ATOL,
                    'Original correlation scientific tolerance failed')
        return result

    original, regenerated = rows(reference), rows(actual)
    maxima = {name: 0.0 for name in CORRELATION_DIAGNOSTICS}
    changed_rows = 0
    for before, after in zip(original, regenerated):
        require(all(before[name] == after[name] for name in exact_columns),
                'Correlation source fields, row order or decisions differ')
        changed_rows += before != after
        for name in CORRELATION_DIAGNOSTICS:
            difference = abs(float(before[name]) - float(after[name]))
            require(difference <= CORRELATION_PORTABILITY_ATOL,
                    'Correlation diagnostic exceeds portability tolerance: ' + name)
            maxima[name] = max(maxima[name], difference)
    return {
        'sha256': sha(actual), 'reference_sha256': sha(reference),
        'byte_identical': actual == reference,
        'comparison_method': 'correlation_audit_roundoff', 'rows': 360,
        'exact_columns': exact_columns,
        'numeric_diagnostic_columns': list(CORRELATION_DIAGNOSTICS),
        'portability_atol': CORRELATION_PORTABILITY_ATOL, 'portability_rtol': 0,
        'max_absolute_difference': max(maxima.values()),
        'per_column_max_absolute_difference': maxima, 'changed_rows': changed_rows,
        'scientific_atol': CORRELATION_SCIENTIFIC_ATOL,
    }


def reference_layout():
    """Name every expected CSV output; the externally approved config supplies its pin."""
    refs = {}
    for track in ('t1', 't2', 't3'):
        base = f'project/reports/final/track{track[1]}_verified_ac_20261208'
        families = ('units',) if track != 't3' else ('selected_standalone', 'blends', 'all_candidates')
        for family in families:
            for suffix in ('_per_seed.csv', '_summary.csv'):
                name = family + suffix
                refs[f'summary_{track}/{name}'] = f'{base}/summary/{name}'
        for name in PAIRED_CSV + (('blend_metadata_units.csv', 'blend_metadata_summary.csv') if track == 't3' else ()):
            refs[f'paired_{track}/{name}'] = f'{base}/paired/{name}'
    refs['track3_correlations/comparisons.csv'] = 'project/reports/final/track3_verified_ac_20261208/correlations/comparisons.csv'
    refs.update({f'rotations_report/{name}': f'project/reports/final/rotations_verified_ac_20261208/{name}'
                 for name in ROTATION_CSV})
    refs.update({f'track4_report/{name}': f'project/reports/final/track4_verified_ac_20261208/{name}'
                 for name in T4_CSV})
    return refs


def inventory(config_record):
    """Load an externally pinned inventory before considering any staged payload."""
    require(set(config_record) == {'path', 'sha256'}, 'Inventory approval schema differs')
    return strict_json(pinned(config_record['path'], config_record['sha256']))


def verify_members(stage, source, results):
    """Verify every explicit member in the two nonoverlapping inventories."""
    entries = {}
    for document in (source, results):
        require(document['schema_version'] == 1 and isinstance(document['files'], list), 'Inventory schema differs')
        names = [relative(item['path']) for item in document['files']]
        require(names == sorted(names) and len(set(names)) == len(names), 'Unique sorted inventory required')
        for item in document['files']:
            name = item['path']
            require(name not in entries, 'Source/result destination collision')
            require(type(item['bytes']) is int and 0 <= item['bytes'] <= LIMIT
                    and type(item['mode']) is int and item['mode'] in (0o644, 0o755), 'Invalid member metadata')
            raw = pinned(stage / name, item['sha256'])
            require(len(raw) == item['bytes'], 'Member length differs')
            require(stat.S_IMODE((stage / name).stat().st_mode) == item['mode'], 'Member mode differs')
            entries[name] = item
    names = set(entries) | {'SUPPORT_MANIFEST.json', 'RESULT_MANIFEST.json'}
    require(not any(str(parent) in names for name in names for parent in PurePosixPath(name).parents
                    if str(parent) != '.'), 'File member cannot be a parent')
    return entries


def member_json(stage, entries, name, expected=None):
    """Read only a member already bound by the externally approved inventories."""
    relative(name)
    require(name in entries, 'Required approved member is absent: ' + name)
    digest = entries[name]['sha256']
    if expected is not None:
        require(digest == expected, 'Member differs from its independent approval pin')
    return strict_json(pinned(stage / name, digest))


def relocated(original, stage):
    """Map only the original project/artifact roots to their packaged counterparts."""
    path = PurePosixPath(original)
    require(path.is_absolute() and '..' not in path.parts, 'Original path is not canonical')
    local = path.relative_to(PurePosixPath(WORKSPACE))
    if local.parts[0] == 'CS224W-Epi-Clock':
        destination = PurePosixPath('project', *local.parts[1:])
    else:
        require(local.parts[0] == 'agent_exchange', 'Original path lies outside approved trees')
        destination = local
    return stage / relative(destination.as_posix())


def compare_relocated_audit(original, fresh, stage, entries):
    """Allow only input-map path relocation; every scientific and check value must match."""
    require(original.get('status') == fresh.get('status') == 'pass'
            and original.get('inputs_unchanged') is True and fresh.get('inputs_unchanged') is True,
            'Both audits must pass without changed inputs')
    expected = copy.deepcopy(original)
    require(isinstance(original.get('input_sha256'), dict) and original['input_sha256'], 'Missing original input map')
    mapped = {}
    for path, digest in original['input_sha256'].items():
        target = relocated(path, stage)
        name = target.relative_to(stage).as_posix()
        require(name in entries and entries[name]['sha256'] == digest, 'Audit input lacks prior package approval')
        require(str(target) not in mapped, 'Audit path mapping collision')
        mapped[str(target)] = digest
    expected['input_sha256'] = mapped
    require(canonical(expected) == canonical(fresh), 'Fresh audit differs beyond approved input-path relocation')
    return len(mapped)


def bind_assignments(source, settings):
    """Change only requested top-level assignment values and preserve every other byte."""
    tree = ast.parse(source)
    found = {}
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    edits = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in settings:
                require(name not in found, 'Duplicate configured assignment')
                value = settings[name]
                replacement = 'Path(' + repr(str(value)) + ')' if isinstance(value, Path) else repr(value)
                start = offsets[node.value.lineno - 1] + node.value.col_offset
                stop = offsets[node.value.end_lineno - 1] + node.value.end_col_offset
                edits.append((start, stop, replacement))
                found[name] = {'before': source[start:stop], 'after': replacement}
    require(set(found) == set(settings), 'A documented configuration assignment was not found')
    result = source
    for start, stop, replacement in sorted(edits, reverse=True):
        result = result[:start] + replacement + result[stop:]
    after = ast.parse(result)
    # Compare complete ASTs after restoring only the allowed RHS nodes.
    before_by_name = {n.targets[0].id: n.value for n in tree.body
                      if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
    for node in after.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in settings:
                node.value = before_by_name[node.targets[0].id]
    require(ast.dump(tree, include_attributes=False) == ast.dump(after, include_attributes=False),
            'An executable statement changed outside configuration')
    compile(result, '<configured-notebook-cell>', 'exec')
    return result, found


def preflight(package_root):
    """Verify the two pinned manifests, every member and all scientific completeness gates."""
    stage = plain(package_root, existing=True)
    require(stage.is_dir(), 'Package root must be a directory')
    source_manifest = strict_json(pinned(stage / 'SUPPORT_MANIFEST.json', SOURCE_MANIFEST_SHA))
    result_manifest = strict_json(pinned(stage / 'RESULT_MANIFEST.json', RESULT_MANIFEST_SHA))
    require(source_manifest['schema_version'] == result_manifest['schema_version'] == 1,
            'Package manifest schema differs')
    require(source_manifest['status'] == 'PRIVATE_REPRODUCTION_SOURCE_SUPPORT'
            and result_manifest['status'] == 'PRIVATE_COMPLETE_APPROVED_RESULT_EXPORTS',
            'Package approval status differs')
    require(source_manifest['inventory_sha256'] == SOURCE_INVENTORY_SHA
            and result_manifest['inventory_sha256'] == RESULT_INVENTORY_SHA,
            'Package inventory identity differs')
    require(source_manifest['source_commits'] == COMMITS, 'Frozen source commits differ')
    require(result_manifest['original_receipts_preserved'] is True, 'Original result receipts required')
    require(len(source_manifest['files']) == 838 and len(result_manifest['files']) == 977,
            'Complete source and result packages required')

    def manifest_inventory(document):
        """Normalize the verified manifest's exact file metadata for unchanged member checks."""
        return {'schema_version': 1, 'files': [dict(path=name, **metadata)
                for name, metadata in sorted(document['files'].items())]}

    source, results = manifest_inventory(source_manifest), manifest_inventory(result_manifest)
    entries = verify_members(stage, source, results)
    pinned(stage / 'project/notebooks/ac_final_reproduction_20261208.ipynb', NOTEBOOK_SHA)
    pinned(stage / 'project/notebooks/README_ac_final_reproduction_20261208.md', README_SHA)
    for track in ('t1', 't2', 't3'):
        name = f'project/reports/final/track{track[1]}_verified_ac_20261208/summary/completeness.json'
        gate = member_json(stage, entries, name)
        require(gate == {'track': track, 'status': 'complete', 'expected_units': 15,
                         'present_units': 15, 'missing_units': [], 'scientific_summaries_written': True},
                'Primary report lacks the complete 15-unit gate')
    require(set(CSV_PINS) == set(reference_layout()) and len(CSV_PINS) == 35,
            'All 35 independent CSV comparisons required')
    references = {}
    for output, name in reference_layout().items():
        require(name in entries and entries[name]['sha256'] == CSV_PINS[output],
                'CSV reference differs from independent approval')
        references[output] = {'path': name, 'sha256': CSV_PINS[output]}
    original_t4 = {name: member_json(stage, entries, T4 + '/' + name, digest)
                   for name, digest in T4_PINS.items() if name.endswith('.json')}
    for name, digest in T4_PINS.items():
        require(entries[T4 + '/' + name]['sha256'] == digest, 'Track 4 independent pin differs')
    rotation_record = {'path': ROTATION_MANIFEST, 'sha256': ROTATION_MANIFEST_SHA}
    rotation = member_json(stage, entries, ROTATION_MANIFEST, ROTATION_MANIFEST_SHA)
    require(set(rotation) == {'schema_version', 'commit', 'units'} and rotation['schema_version'] == 1
            and rotation['commit'] == COMMITS['rotations'] and len(rotation['units']) == 15,
            'Rotation manifest lacks the complete fixed block')
    keys, directories = set(), set()
    for unit in rotation['units']:
        require(set(unit) == {'fold_seed', 'outer_fold', 'directory', 'done_sha256'}, 'Rotation unit schema differs')
        seed, fold = unit['fold_seed'], unit['outer_fold']
        require(type(seed) is int and type(fold) is int and seed in range(3) and fold in range(5), 'Invalid rotation unit')
        key = (seed, fold)
        directory = relocated(unit['directory'], stage)
        require(key not in keys and directory not in directories, 'Duplicate rotation unit')
        done = (directory / 'DONE.json').relative_to(stage).as_posix()
        require(done in entries and entries[done]['sha256'] == hash_string(unit['done_sha256']),
                'Rotation DONE lacks prior inventory approval')
        keys.add(key)
        directories.add(directory)
    require(keys == {(s, f) for s in range(3) for f in range(5)}, 'Missing rotation unit')
    for source_name, commit in COMMITS.items():
        directory = stage / ('source_' + source_name)
        observed = subprocess.run(['git', '-C', str(directory), 'rev-parse', 'HEAD'],
                                  check=True, capture_output=True, text=True,
                                  env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'}).stdout.strip()
        require(observed == commit, 'Packaged Git identity differs')
    approval = {
        'schema_version': 1, 'status': 'PINNED_COMPLETE_PACKAGE_REPLAY',
        'runner_sha256': sha(read(Path(__file__).absolute())), 'stage_root': str(stage),
        'source_manifest': {'path': str(stage / 'SUPPORT_MANIFEST.json'), 'sha256': SOURCE_MANIFEST_SHA},
        'result_manifest': {'path': str(stage / 'RESULT_MANIFEST.json'), 'sha256': RESULT_MANIFEST_SHA},
        'rotation_manifest': rotation_record, 'csv_references': references,
        'approval_note': 'Derived only from hard-pinned package manifests and independent source, rotation, Track4 and CSV pins. All scientific equality checks retained from the reviewed controller.',
    }
    return approval, stage, source, results, entries, original_t4, rotation


def derive_track4_manifest(originals, stage, entries, output, evidence):
    """Bind fresh audits only after exact science equality under approved relocation."""
    parent = originals['report_inputs.json']
    require(set(parent) == {'schema_version', 'collection_directory', 'collection_receipt_sha256',
                           'plan_sha256', 'fit_manifest_sha256', 'metadata', 'age_audit',
                           'aa_audit', 'task_member'}, 'Original Track 4 manifest schema differs')
    derived = copy.deepcopy(parent)
    derived['collection_directory'] = str(relocated(parent['collection_directory'], stage))
    for label in ('metadata', 'task_member'):
        require(set(parent[label]) == {'path', 'sha256'}, 'Unexpected Track 4 manifest entry')
        derived[label]['path'] = str(relocated(parent[label]['path'], stage))
        name = Path(derived[label]['path']).relative_to(stage).as_posix()
        require(entries[name]['sha256'] == parent[label]['sha256'], 'Manifest input lacks inventory approval')
    comparisons = {}
    for label, original_name, fresh_name in (
        ('age_audit', 'age_audit.json', 'track4_age_audit.json'),
        ('aa_audit', 'aa_audit.json', 'track4_scores_audit.json'),
    ):
        require(parent[label]['sha256'] == T4_PINS[original_name], 'Original audit pin differs')
        path = output / fresh_name
        fresh_raw = read(path)
        count = compare_relocated_audit(originals[original_name], strict_json(fresh_raw), stage, entries)
        derived[label] = {'path': str(path), 'sha256': sha(fresh_raw)}
        comparisons[label] = {'original_sha256': T4_PINS[original_name], 'fresh_sha256': sha(fresh_raw),
                              'mapped_input_paths': count, 'all_other_content_exact': True}
    path = evidence / 'derived_track4_report_inputs.json'
    fresh_json(path, derived)
    fresh_json(evidence / 'track4_manifest_derivation.json', {
        'status': 'passed_exact_root_reviewed_derivation',
        'parent_manifest_sha256': T4_PINS['report_inputs.json'], 'manifest_sha256': sha(read(path)),
        'changed_fields': ['collection_directory', 'metadata.path', 'task_member.path',
                           'age_audit.path', 'age_audit.sha256', 'aa_audit.path', 'aa_audit.sha256'],
        'audit_comparisons': comparisons,
        'approval_basis': 'Externally approved runner and complete input configuration; exact approved audit content except input_sha256 path mapping. No scientific value, test, tolerance, count, source identity or interpretation may change.',
    })
    return path, sha(read(path))


def prepare_environment(evidence, stage):
    """Create an output-local kernel using the invoking Python; install no packages."""
    require(not sys.flags.optimize, 'Python assertions must be enabled')
    require(PYTHON.is_file(), 'Invoking Python executable unavailable')
    for key, name in {'JUPYTER_CONFIG_DIR': 'jupyter_config', 'JUPYTER_RUNTIME_DIR': 'jupyter_runtime',
                      'IPYTHONDIR': 'ipython', 'MPLCONFIGDIR': 'matplotlib',
                      'XDG_CACHE_HOME': 'cache', 'TMPDIR': 'temporary'}.items():
        path = evidence / name
        path.mkdir(exist_ok=False)
        os.environ[key] = str(path)
    data = evidence / 'jupyter_data'
    kernel = data / 'kernels' / KERNEL
    kernel.mkdir(parents=True, exist_ok=False)
    kernel_environment = {'PYTHONDONTWRITEBYTECODE': '1'}
    if 'PYTHONPATH' in os.environ:
        kernel_environment['PYTHONPATH'] = os.environ['PYTHONPATH']
    fresh_json(kernel / 'kernel.json', {
        'argv': [str(PYTHON), '-B', '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
        'display_name': 'CS224W saved-result replay', 'language': 'python', 'env': kernel_environment,
    })
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', PYTHONOPTIMIZE='0', CUDA_VISIBLE_DEVICES='',
                      OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2',
                      GIT_OPTIONAL_LOCKS='0', JUPYTER_DATA_DIR=str(data), JUPYTER_PATH=str(data),
                      CS224W_REPRO_PROJECT=str(stage / 'project'),
                      CS224W_REPRO_PRIMARY_SOURCE=str(stage / 'source_primary'),
                      CS224W_REPRO_TRACK4_SOURCE=str(stage / 'source_track4'),
                      CS224W_REPRO_ARTIFACTS=str(stage / 'agent_exchange'))


def execute(package_root, evidence):
    """Run every delivered cell once, derive gated manifests, and compare all CSVs."""
    approval, stage, source_inventory, result_inventory, entries, originals, rotation = preflight(package_root)
    approval_sha = sha(canonical(approval).encode())
    evidence = plain(evidence)
    require(not evidence.exists(), 'Fresh evidence directory required')
    require(evidence != stage and stage not in evidence.parents and evidence not in stage.parents,
            'Evidence and immutable staged inputs must be separate')
    evidence.mkdir(parents=False, exist_ok=False)
    output = evidence / 'outputs'
    prepare_environment(evidence, stage)
    import nbformat
    import nbclient
    from nbclient import NotebookClient
    from jupyter_client.kernelspec import KernelSpecManager
    spec = KernelSpecManager().get_kernel_spec(KERNEL)
    require(spec.argv == [str(PYTHON), '-B', '-m', 'ipykernel_launcher', '-f', '{connection_file}']
            and spec.env.get('PYTHONDONTWRITEBYTECODE') == '1', 'Dedicated kernelspec differs')
    notebook = nbformat.read(stage / 'project/notebooks/ac_final_reproduction_20261208.ipynb', as_version=4)
    nbformat.validate(notebook)
    require(sum(c.cell_type == 'code' for c in notebook.cells) == 17, 'Delivered cell count differs')
    require(len({c.id for c in notebook.cells}) == len(notebook.cells), 'Duplicate notebook cell ID')
    original_sources = {c.id: c.source for c in notebook.cells}
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    cells = {cell.id: cell for cell in notebook.cells}
    overrides = {}

    def bind(cell_id, settings):
        """Record exact allowed value replacements in the execution copy only."""
        cell = cells[cell_id]
        cell.source, edits = bind_assignments(original_sources[cell_id], settings)
        overrides[cell_id] = edits

    bind('configuration', {**{flag: True for flag in FLAGS}, 'RUN_ROOT': output})
    # Each original rotation directory is mapped bijectively; every DONE hash,
    # seed/fold identity and source commit remains exactly externally approved.
    relocated_rotation = copy.deepcopy(rotation)
    for unit in relocated_rotation['units']:
        unit['directory'] = str(relocated(unit['directory'], stage))
    rotation_path = evidence / 'derived_rotation_manifest.json'
    fresh_json(rotation_path, relocated_rotation)
    fresh_json(evidence / 'rotation_manifest_derivation.json', {
        'status': 'passed_path_only_derivation', 'original_manifest': approval['rotation_manifest'],
        'derived_manifest_sha256': sha(read(rotation_path)), 'units': 15,
        'changed_fields': ['units[*].directory'], 'done_hashes_and_unit_identities_unchanged': True,
    })
    bind('ac-rotation-replay', {'ROTATION_INPUT_MANIFEST': rotation_path,
                              'ROTATION_INPUT_MANIFEST_SHA': sha(read(rotation_path))})
    collection = stage / T4 / 'collected/worker4_t4_score_s012'
    bind('track4-audit', {
        'TRACK4_FINAL_DIR': collection / 'results/gnn_final_ac_track4_score_codex_20261208',
        'TRACK4_BENCHMARK_DIR': collection / 'results/benchmark_ac_track4_score_codex_20261208',
        'TRACK4_METADATA': stage / T4 / 'audit_inputs/bench_common_samples.tsv',
        'TRACK4_METADATA_SHA': T4_PINS['audit_inputs/bench_common_samples.tsv'],
    })
    bind('ac-aa-audit', {'TRACK4_TASKS': stage / T4 / 'audit_inputs/BenchBSB_table.csv',
                       'TRACK4_TASKS_SHA': T4_PINS['audit_inputs/BenchBSB_table.csv'],
                       'TRACK4_FIT_MANIFEST_SHA': originals['report_inputs.json']['fit_manifest_sha256']})
    verification = f'''# Execution-copy verification only; never added to the shared notebook.
expected_enabled = {sorted(FLAGS)!r}
observed = {{name: value for name, value in list(globals().items())
            if name.startswith('RUN_') and isinstance(value, bool)}}
assert sorted(name for name, value in observed.items() if value) == expected_enabled
assert observed['RUN_PUBLIC_DEMO'] is False and len(observed) == 11
assert tuple(PRIMARY_TRACKS) == ('t1', 't2', 't3')
assert RUN_ROOT == Path({str(output)!r}) and RUN_ROOT.is_dir()
assert PROJECT_ROOT == Path({str(stage / 'project')!r})
assert PRIVATE_BUNDLE == Path({str(stage / 'agent_exchange')!r})
assert PRIMARY_SOURCE == Path({str(stage / 'source_primary')!r})
assert TRACK4_SOURCE == Path({str(stage / 'source_track4')!r})
assert not DEMO_REPO.exists() and not DEMO_DATA.exists()
assert sys.executable == {str(PYTHON)!r}
print('CS224W_COMPLETE_REPLAY_VERIFICATION ' + json.dumps({{
    'kernel_pid': os.getpid(), 'flags': observed, 'run_root': str(RUN_ROOT),
    'python': sys.executable,
    'public_demo_executed': False, 'source_commit': PRIMARY_COMMIT}}, sort_keys=True))
'''
    notebook.cells.append(nbformat.v4.new_code_cell(verification, id='complete-replay-verification-only'))
    fresh_json(evidence / 'approved_configuration.json', approval)
    nbformat.write(notebook, evidence / 'configured_before_kernel.ipynb')
    completed, comparisons = [], {}
    started, begin = now(), time.monotonic()
    try:
        client = NotebookClient(notebook, timeout=300, kernel_name=KERNEL, allow_errors=False,
                                force_raise_errors=True, ipython_hist_file=':memory:',
                                resources={'metadata': {'path': str(evidence)}})
        with client.setup_kernel(env=dict(os.environ)):
            for index, cell in enumerate(notebook.cells):
                if cell.id == 'ac-track4-report':
                    path, digest = derive_track4_manifest(originals, stage, entries, output, evidence)
                    bind(cell.id, {'TRACK4_REPORT_INPUTS': path, 'TRACK4_REPORT_INPUTS_SHA': digest})
                start = time.monotonic()
                client.execute_cell(cell, index)
                if cell.cell_type == 'code':
                    completed.append({'id': cell.id, 'index': index,
                                      'source_sha256': sha(cell.source.encode()),
                                      'seconds': time.monotonic() - start,
                                      'execution_count': cell.execution_count})
                    fresh_json(evidence / f'cell_{len(completed):02d}_receipt.json', completed[-1])
                    print(json.dumps({'cell': cell.id, 'completed': len(completed), 'status': 'passed'}), flush=True)
        require(len(completed) == 18 and [c['execution_count'] for c in completed] == list(range(1, 19)),
                'Every original cell plus verification must execute once in order')
        require(not any(o.output_type == 'error' for c in notebook.cells if c.cell_type == 'code'
                        for o in c.outputs), 'Notebook contains an error output')
        for original_id, original_source in original_sources.items():
            if original_id not in overrides:
                require(cells[original_id].source == original_source, 'Unconfigured source cell changed')
        correlation = strict_json(read(output / 'track3_correlations/audit.json'))
        validate_correlation_audit(correlation)
        for generated, reference in approval['csv_references'].items():
            actual = read(output / generated)
            original = pinned(stage / reference['path'], reference['sha256'])
            if generated == CORRELATION_CSV:
                comparisons[generated] = {'reference': reference['path'],
                                          **compare_correlation_csv(actual, original)}
                continue
            require(sha(actual) == reference['sha256'], 'Regenerated CSV differs: ' + generated)
            require(actual == original, 'CSV bytes differ')
            comparisons[generated] = {'reference': reference['path'], 'sha256': sha(actual), 'byte_identical': True}
        historical = strict_json(read(output / 'historical_breadth_replay/execution_receipt.json'))
        require(historical['status'] == 'passed' and historical['input_count'] == 76
                and historical['input_hashes_unchanged'] is True
                and historical['comparison']['max_abs_difference'] <= 1e-10, 'Historical breadth replay did not pass')
        verification_lines = [line for o in notebook.cells[-1].outputs for line in o.get('text', '').splitlines()
                              if line.startswith('CS224W_COMPLETE_REPLAY_VERIFICATION ')]
        require(len(verification_lines) == 1, 'Missing fresh-kernel verification record')
        verification_value = strict_json(verification_lines[0].split(' ', 1)[1])
        kernel_pid = verification_value['kernel_pid']
        require(type(kernel_pid) is int and kernel_pid != os.getpid()
                and not Path('/proc', str(kernel_pid)).exists(), 'Owned kernel did not exit')
        verify_members(stage, source_inventory, result_inventory)
        pinned(stage / 'project/notebooks/ac_final_reproduction_20261208.ipynb', NOTEBOOK_SHA)
        require(sha(canonical(approval).encode()) == approval_sha, 'Replay configuration changed')
        for record in (approval['source_manifest'], approval['result_manifest']):
            pinned(record['path'], record['sha256'])
        nbformat.validate(notebook)
        nbformat.write(notebook, evidence / 'executed_notebook.ipynb')
        configured = copy.deepcopy(notebook)
        for cell in configured.cells:
            if cell.cell_type == 'code':
                cell.outputs, cell.execution_count = [], None
        nbformat.write(configured, evidence / 'final_configured_input.ipynb')
        output_hashes = {}
        # This traversal is confined to fresh files made by this exact run. It
        # never discovers or scans source collections or historical result trees.
        for path in sorted(output.rglob('*')):
            require(not path.is_symlink(), 'Unexpected output symlink')
            if path.is_file():
                output_hashes[path.relative_to(output).as_posix()] = sha(read(path))
        fresh_json(evidence / 'configuration_overrides.json', overrides)
        fresh_json(evidence / 'csv_comparisons.json', comparisons)
        receipt = {
            'status': 'passed_complete_relocated_fresh_jupyter_saved_result_replay',
            'started_at_utc': started, 'finished_at_utc': now(), 'duration_seconds': time.monotonic() - begin,
            'runner_sha256': sha(read(Path(__file__).absolute())), 'approval_sha256': approval_sha,
            'source_manifest_sha256': SOURCE_MANIFEST_SHA,
            'result_manifest_sha256': RESULT_MANIFEST_SHA,
            'source_inventory_sha256': SOURCE_INVENTORY_SHA,
            'result_inventory_sha256': RESULT_INVENTORY_SHA,
            'stage_root': str(stage), 'run_root': str(output), 'notebook_sha256': NOTEBOOK_SHA,
            'source_cells': {name: sha(text.encode()) for name, text in original_sources.items()},
            'cells': completed, 'delivered_code_cells_executed': 17, 'verification_only_cells': 1,
            'configuration_overrides_sha256': sha(read(evidence / 'configuration_overrides.json')),
            'final_execution_input_sha256': sha(read(evidence / 'final_configured_input.ipynb')),
            'executed_notebook_sha256': sha(read(evidence / 'executed_notebook.ipynb')),
            'all_staged_members_unchanged': True, 'archived_notebook_unchanged': True,
            'csv_comparisons': len(comparisons), 'all_csvs_verified': True,
            'all_csvs_byte_identical': all(item['byte_identical'] for item in comparisons.values()),
            'csv_byte_identical_count': sum(item['byte_identical'] for item in comparisons.values()),
            'csv_diagnostic_comparison_count': 1,
            'correlation_csv_comparison': comparisons[CORRELATION_CSV],
            'csv_comparison_receipt_sha256': sha(read(evidence / 'csv_comparisons.json')),
            'correlation_comparisons': 360, 'historical_comparison': historical['comparison'],
            'rotation_manifest_derivation_sha256': sha(read(evidence / 'rotation_manifest_derivation.json')),
            'track4_manifest_derivation_sha256': sha(read(evidence / 'track4_manifest_derivation.json')),
            'kernel_verification': verification_value, 'owned_kernel_exited': True,
            'output_sha256': output_hashes, 'public_demo_executed': False,
            'new_packages_installed': False, 'execution_host': 'colab' if 'COLAB_RELEASE_TAG' in os.environ else 'local',
            'scope': 'Complete approved saved-result arithmetic/report/plot branches in a new Jupyter kernel, using relocated inputs. No fitting, inference, GPU work, raw methylation download, shared notebook mutation, packaging approval, upload or publication.',
        }
        fresh_json(evidence / 'execution_receipt.json', receipt)
        print(json.dumps({'status': receipt['status'], 'csv_comparisons': len(comparisons),
                          'receipt_sha256': sha(read(evidence / 'execution_receipt.json'))}), flush=True)
    except BaseException as error:
        nbformat.write(notebook, evidence / 'failed_execution_notebook.ipynb')
        fresh_json(evidence / 'failure_receipt.json', {
            'status': 'failed', 'started_at_utc': started, 'finished_at_utc': now(),
            'cells_completed': completed, 'error_type': type(error).__name__, 'error': str(error),
            'configuration_overrides': overrides, 'stage_root': str(stage), 'run_root': str(output),
            'approval_sha256': approval_sha, 'runner_sha256': sha(read(Path(__file__).absolute())),
        })
        traceback.print_exc()
        raise


def main():
    """Accept extracted package paths and write a new complete replay record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-root', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    execute(args.package_root.absolute(), args.output_dir.absolute())


if __name__ == '__main__':
    main()
