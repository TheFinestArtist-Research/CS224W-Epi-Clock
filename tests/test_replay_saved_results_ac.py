"""Synthetic tests of the portable replay boundary; no project data is opened."""

from __future__ import annotations

import json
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
