"""Synthetic tests of the portable replay boundary; no project data is opened."""

from __future__ import annotations

import json
import csv
import io
import math
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import replay_saved_results_ac as replay


def inventory_entry(path: Path, name: str) -> dict:
    """Describe one synthetic immutable package member."""
    return {'path': name, 'sha256': replay.sha(path.read_bytes()),
            'bytes': path.stat().st_size, 'mode': 0o644}


@pytest.mark.parametrize('path', [
    '../escape.csv', '/absolute.csv', 'project/Data/example.csv',
    'project/results/third_party/graphage_lso/train_log_f0.csv',
    'project/results/third_party/graphage_lso/analysis/predictions.csv',
    'project/results/history_0.json', 'project/model.pt',
])
def test_closed_or_unapproved_payload_names_are_rejected(path):
    """Blocked payload names fail before any filesystem read."""
    with pytest.raises(ValueError):
        replay.relative(path)


def test_member_integrity_detects_tampering_and_collisions(tmp_path):
    """A valid payload passes; changed bytes and overlapping packages fail."""
    path = tmp_path / 'table.csv'
    path.write_text('label,value\na,1\n')
    path.chmod(0o644)
    source = {'schema_version': 1, 'files': [inventory_entry(path, 'table.csv')]}
    empty = {'schema_version': 1, 'files': []}
    assert set(replay.verify_members(tmp_path, source, empty)) == {'table.csv'}
    with pytest.raises(ValueError, match='collision'):
        replay.verify_members(tmp_path, source, source)
    path.write_text('label,value\na,2\n')
    with pytest.raises(ValueError, match='bytes changed'):
        replay.verify_members(tmp_path, source, empty)


def test_payload_symlink_is_rejected(tmp_path):
    """A manifest cannot redirect a payload read to another file."""
    target = tmp_path / 'original.csv'
    target.write_text('value\n1\n')
    target.chmod(0o644)
    alias = tmp_path / 'table.csv'
    alias.symlink_to(target)
    source = {'schema_version': 1, 'files': [inventory_entry(target, 'table.csv')]}
    with pytest.raises(ValueError, match='Symlink'):
        replay.verify_members(tmp_path, source, {'schema_version': 1, 'files': []})


def test_configuration_binding_preserves_algorithm_statements(tmp_path):
    """Only named top-level configuration values can change."""
    original = 'RUN_A = False\nRUN_ROOT = Path("old")\nanswer = 2 + 3\n'
    changed, edits = replay.bind_assignments(original, {'RUN_A': True, 'RUN_ROOT': tmp_path})
    assert 'answer = 2 + 3' in changed
    assert set(edits) == {'RUN_A', 'RUN_ROOT'}
    with pytest.raises(ValueError, match='not found'):
        replay.bind_assignments(original, {'UNKNOWN': True})


def test_audit_relocation_rejects_scientific_changes(tmp_path):
    """Only approved absolute input paths may differ between old and fresh audits."""
    member = 'project/results/permitted.csv'
    digest = 'a' * 64
    original = {'status': 'pass', 'inputs_unchanged': True,
                'input_sha256': {str(replay.WORKSPACE / 'CS224W-Epi-Clock/results/permitted.csv'): digest},
                'scientific_value': 4.25}
    fresh = {'status': 'pass', 'inputs_unchanged': True,
             'input_sha256': {str(tmp_path / member): digest}, 'scientific_value': 4.25}
    entries = {member: {'sha256': digest}}
    assert replay.compare_relocated_audit(original, fresh, tmp_path, entries) == 1
    fresh['scientific_value'] = 4.26
    with pytest.raises(ValueError, match='beyond approved'):
        replay.compare_relocated_audit(original, fresh, tmp_path, entries)


def test_kernel_spec_uses_current_python_without_shared_install(tmp_path, monkeypatch):
    """Kernel configuration and caches stay below the new output directory."""
    monkeypatch.setattr(os, 'environ', dict(os.environ))
    output, package = tmp_path / 'output', tmp_path / 'package'
    output.mkdir()
    package.mkdir()
    replay.prepare_environment(output, package)
    spec = json.loads((output / 'jupyter_data/kernels' / replay.KERNEL / 'kernel.json').read_text())
    assert spec['argv'] == [sys.executable, '-B', '-m', 'ipykernel_launcher', '-f', '{connection_file}']
    assert Path(os.environ['JUPYTER_DATA_DIR']).is_relative_to(output)
    assert os.environ['CS224W_REPRO_PROJECT'] == str(package / 'project')
    assert os.environ['PYTHONDONTWRITEBYTECODE'] == '1'


def test_complete_reference_layout_retains_all_independent_pins():
    """Every output family has its pre-existing independent comparison pin."""
    layout = replay.reference_layout()
    assert len(layout) == 35
    assert set(layout) == set(replay.CSV_PINS)
    assert len([name for name in layout if name.startswith('track4_report/')]) == 9
    assert len([name for name in layout if name.startswith('rotations_report/')]) == 4


CORRELATION_COLUMNS = (
    'fold_seed', 'outer_fold', 'component', 'mode', 'metric', 'n_val',
    'reported', 'recomputed', 'absolute_difference', 'defined', 'recomputed_status', 'passed',
)
CORRELATION_COMPONENTS = ('ridge', 'mlp_S', 'gcn_S', 'gcn_rewired_S', 'gcn_er_S', 'gcn_empty_S')
CORRELATION_NUMERIC_COLUMNS = ('recomputed', 'absolute_difference')


def correlation_rows():
    """Make all 360 paired audit identities without reading project artifacts."""
    rows = []
    for seed in range(3):
        for fold in range(5):
            for index, component in enumerate(CORRELATION_COMPONENTS):
                for metric_index, metric in enumerate(('pearson', 'spearman')):
                    reported = round(0.2 + seed * 0.1 + fold * 0.02 + index * 0.01 + metric_index * 0.001, 4)
                    recomputed = reported + 0.0000123456789
                    for mode in ('val_selected', 'fixed_50_50'):
                        rows.append({
                            'fold_seed': str(seed), 'outer_fold': str(fold), 'component': component,
                            'mode': mode, 'metric': metric, 'n_val': str(100 + seed * 5 + fold),
                            'reported': format(reported, '.17g'), 'recomputed': format(recomputed, '.17g'),
                            'absolute_difference': format(abs(reported - recomputed), '.17g'),
                            'defined': 'True', 'recomputed_status': 'defined', 'passed': 'True',
                        })
    return rows


def correlation_csv(rows, columns=CORRELATION_COLUMNS):
    """Serialize a synthetic audit at the frozen helper's 17-digit precision."""
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n', extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def set_correlation(row, value):
    """Keep the redundant residual diagnostic consistent with a numeric change."""
    row['recomputed'] = format(value, '.17g')
    row['absolute_difference'] = format(abs(float(row['reported']) - value), '.17g')


def correlation_audit():
    """Return the required frozen source pins and original scientific checks."""
    return {
        'status': 'passed', 'unit_count': 15, 'comparison_count': 360,
        'failed_comparisons': 0, 'defined_comparisons': 360, 'undefined_comparisons': 0,
        'atol': 0.00005 + 1e-12, 'rtol': 0, 'reported_decimal_places': 4,
        'helper_sha256': '07da56f4d9ae595708a416447593b0183a482f0620373ad436dd16d3b0d88155',
        'commit': '6758b83300e6d1497be5f8f714946d21373210ad',
        'scientific_source_sha256': 'f1992275e8a36d7d0a73b829cc473c34d133e8706ae262bea4f31c8982c35918',
    }


def test_correlation_comparator_records_identical_bytes_truthfully():
    """Exact replay still reports exact bytes and preserves both independent hashes."""
    raw = correlation_csv(correlation_rows())
    result = replay.compare_correlation_csv(raw, raw)
    assert result['sha256'] == result['reference_sha256'] == replay.sha(raw)
    assert result['byte_identical'] is True
    assert result['comparison_method'] == 'correlation_audit_roundoff'
    assert result['rows'] == 360 and result['changed_rows'] == 0
    assert result['exact_columns'] == [c for c in CORRELATION_COLUMNS if c not in CORRELATION_NUMERIC_COLUMNS]
    assert result['numeric_diagnostic_columns'] == list(CORRELATION_NUMERIC_COLUMNS)
    assert result['portability_atol'] == 1e-12 and result['portability_rtol'] == 0
    assert result['scientific_atol'] == 0.00005 + 1e-12
    assert result['max_absolute_difference'] == 0
    assert result['per_column_max_absolute_difference'] == {c: 0 for c in CORRELATION_NUMERIC_COLUMNS}


def test_correlation_comparator_accepts_roundoff_without_replacing_bytes():
    """A few last-bit changes pass only as a recorded numerical comparison."""
    rows = correlation_rows()
    reference = correlation_csv(rows)
    for row in rows[:2]:
        set_correlation(row, math.nextafter(float(row['recomputed']), math.inf))
    actual = correlation_csv(rows)
    result = replay.compare_correlation_csv(actual, reference)
    assert actual != reference
    assert result['sha256'] == replay.sha(actual)
    assert result['reference_sha256'] == replay.sha(reference)
    assert result['byte_identical'] is False
    assert result['changed_rows'] == 2
    assert 0 < result['max_absolute_difference'] < 1e-12
    assert all(0 < value < 1e-12 for value in result['per_column_max_absolute_difference'].values())
    assert actual == correlation_csv(rows)


@pytest.mark.parametrize('column', [c for c in CORRELATION_COLUMNS if c not in CORRELATION_NUMERIC_COLUMNS])
def test_correlation_comparator_does_not_tolerate_source_field_changes(column):
    """The exception covers only two diagnostic columns, never source data or decisions."""
    rows = correlation_rows()
    reference = correlation_csv(rows)
    rows[0][column] += 'changed'
    with pytest.raises(ValueError):
        replay.compare_correlation_csv(correlation_csv(rows), reference)


def test_correlation_comparator_keeps_source_serialization_exact():
    """Even equivalent numeric text in a source field is outside the exception."""
    rows = correlation_rows()
    reference = correlation_csv(rows)
    assert rows[0]['reported'] != '0.2' and float(rows[0]['reported']) == 0.2
    rows[0]['reported'] = '0.2'
    with pytest.raises(ValueError):
        replay.compare_correlation_csv(correlation_csv(rows), reference)


@pytest.mark.parametrize('mutation', ['reordered', 'duplicate', 'missing', 'extra', 'reordered_columns', 'duplicate_column'])
def test_correlation_comparator_rejects_changed_shape_or_pairing(mutation):
    """Row order, unique identities, exact coverage and the 12-column schema stay fixed."""
    rows = correlation_rows()
    reference = correlation_csv(rows)
    columns = CORRELATION_COLUMNS
    if mutation == 'reordered':
        rows[0], rows[2] = rows[2], rows[0]
    elif mutation == 'duplicate':
        rows[1] = dict(rows[0])
        reference = correlation_csv(rows)
    elif mutation == 'missing':
        rows.pop()
    elif mutation == 'extra':
        rows.append(dict(rows[0]))
    elif mutation == 'reordered_columns':
        columns = tuple(reversed(columns))
    else:
        columns = (*columns[:-1], 'defined')
    with pytest.raises(ValueError):
        replay.compare_correlation_csv(correlation_csv(rows, columns), reference)


@pytest.mark.parametrize('column', CORRELATION_NUMERIC_COLUMNS)
@pytest.mark.parametrize('value', ['nan', 'inf', '-inf', ''])
def test_correlation_comparator_rejects_missing_or_nonfinite_diagnostics(column, value):
    """Undefined diagnostics cannot become portable successes for these defined rows."""
    rows = correlation_rows()
    reference = correlation_csv(rows)
    rows[0][column] = value
    with pytest.raises(ValueError):
        replay.compare_correlation_csv(correlation_csv(rows), reference)


def test_correlation_comparator_enforces_absolute_portability_bound():
    """A discrepancy below the scientific tolerance can still exceed portability limits."""
    rows = correlation_rows()
    reference = correlation_csv(rows)
    set_correlation(rows[0], float(rows[0]['recomputed']) + 1.1e-12)
    assert float(rows[0]['absolute_difference']) < 0.00005 + 1e-12
    with pytest.raises(ValueError):
        replay.compare_correlation_csv(correlation_csv(rows), reference)


def test_correlation_comparator_rejects_inconsistent_redundant_difference():
    """The 1e-12 portability bound cannot hide a false absolute-difference column."""
    rows = correlation_rows()
    reference = correlation_csv(rows)
    rows[0]['absolute_difference'] = format(float(rows[0]['absolute_difference']) + 1e-13, '.17g')
    with pytest.raises(ValueError):
        replay.compare_correlation_csv(correlation_csv(rows), reference)


@pytest.mark.parametrize('mutation', ['scientific_tolerance', 'correlation_range', 'negative_difference', 'reported_precision', 'zero_count', 'false_pass'])
def test_correlation_comparator_rejects_invalid_shared_reference(mutation):
    """Identical input bytes are insufficient when a frozen scientific invariant fails."""
    rows = correlation_rows()
    if mutation == 'scientific_tolerance':
        set_correlation(rows[0], float(rows[0]['reported']) + 0.000051)
    elif mutation == 'correlation_range':
        set_correlation(rows[0], 1.01)
    elif mutation == 'negative_difference':
        rows[0]['absolute_difference'] = '-1e-15'
    elif mutation == 'reported_precision':
        rows[0]['reported'] = '0.20001'
        set_correlation(rows[0], float(rows[0]['recomputed']))
    elif mutation == 'zero_count':
        rows[0]['n_val'] = '0'
    else:
        rows[0]['passed'] = 'False'
    raw = correlation_csv(rows)
    with pytest.raises(ValueError):
        replay.compare_correlation_csv(raw, raw)


def test_correlation_audit_guard_accepts_original_checks():
    """The scientific tolerance and frozen audit source remain exactly approved."""
    assert replay.validate_correlation_audit(correlation_audit()) is None


@pytest.mark.parametrize('field', list(correlation_audit()))
def test_correlation_audit_guard_requires_every_source_and_scientific_field(field):
    """Every required audit count, rule and source pin must be present and unchanged."""
    audit = correlation_audit()
    original = audit.pop(field)
    with pytest.raises(ValueError):
        replay.validate_correlation_audit(audit)
    audit[field] = original + 1 if isinstance(original, (int, float)) else original + 'changed'
    with pytest.raises(ValueError):
        replay.validate_correlation_audit(audit)


@pytest.mark.parametrize('field', ['failed_comparisons', 'undefined_comparisons', 'rtol'])
def test_correlation_audit_guard_rejects_boolean_numeric_aliases(field):
    """False cannot impersonate a required zero in the audit receipt."""
    audit = correlation_audit()
    audit[field] = False
    with pytest.raises(ValueError):
        replay.validate_correlation_audit(audit)


@pytest.mark.parametrize('field', ['unit_count', 'comparison_count', 'failed_comparisons',
                                 'defined_comparisons', 'undefined_comparisons', 'rtol',
                                 'reported_decimal_places'])
def test_correlation_audit_guard_rejects_float_integer_aliases(field):
    """An equal-valued float cannot replace a source count or integer rule."""
    audit = correlation_audit()
    audit[field] = float(audit[field])
    with pytest.raises(ValueError):
        replay.validate_correlation_audit(audit)
