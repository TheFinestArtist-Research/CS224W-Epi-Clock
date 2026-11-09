"""Generated traceback serialization and metadata-only runtime guard check."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
from unittest import mock

import numpy as np
from threadpoolctl import threadpool_limits


def module(path, name):
    """Load one reviewed first-party module without invoking its entry point."""
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def main():
    """Use generated X/y only; read the failed configuration for runtime metadata."""
    started = time.monotonic()
    project = Path('/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock')
    snapshot = Path('/home/anna_intercellular_ai/DBDS/agent_runs/codex_argon_e16_polished_20261108')
    source = project / 'reports/analysis/ac_masked_probe_recovery_polished_20261108/diagnose_exhaustion.py'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest == '06cfce3ccda6e2661e5d3fe06cf2ed3831a0b46ea43044a1220f9ff8593302be'
    diagnostic = module(source, 'generated_exhaustion_diagnostic')
    helper = diagnostic.load_module(snapshot / 'src/masked_probe_polished_ac.py', 'generated_exhaustion_helper', diagnostic.HELPER_SHA)
    auditor = diagnostic.load_module(snapshot / 'reports/analysis/ac_masked_probe_recovery_20261108/audit.py', 'generated_exhaustion_audit', diagnostic.AUDITOR_SHA)
    config = project / 'results/masked_probe_polished_context_ac_codex_e16_smoke_20261108/config.json'
    assert hashlib.sha256(config.read_bytes()).hexdigest() == '481413ea5a472884da1af2ebe30c60f5a035377b1c3cc3f8410070741973b382'
    runtime = diagnostic.verify_runtime(json.loads(config.read_text())['environment'])
    X = np.asarray([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    y = X @ np.asarray([1., .7])
    initial = np.zeros(2)

    class Scripted:
        """Return a fixed incomplete support; real Cholesky trials remain rejected."""
        def __init__(self, **kwargs):
            """Retain the production block convention."""
            assert kwargs['max_iter'] == 1000

        def fit(self, matrix, target):
            """Supply generated states, without any optimization or project data."""
            self.coef_ = np.asarray([.8, 0.])
            self.n_iter_, self.dual_gap_ = 1000, .1
            return self

    with mock.patch.object(helper, 'ElasticNet', Scripted):
        try:
            helper.fit_en_alpha(X, y, X.T @ X, .2, initial.copy())
        except FloatingPointError as error:
            arrays, summary = diagnostic.capture_exception(error, helper, auditor, X, y, initial, .2,
                {'target_cpg': 'generated', 'alpha': .2}, {'available_positions': np.arange(2)})
        else:
            raise AssertionError('Generated exhaustion did not occur')
    assert summary['status'] == 'first_exhaustion_captured'
    assert summary['completed_cd_calls'] == summary['completed_polish_trials'] == 50
    assert summary['cumulative_iterations'] == 50000 and summary['accepted_polish_count'] == 0
    assert summary['traceback_serialized'] is False
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'capture.npz'
        np.savez_compressed(path, **arrays)
        with np.load(path, allow_pickle=False) as restored:
            for key, value in arrays.items():
                np.testing.assert_array_equal(value, restored[key])
        diagnostic.save_json(Path(directory) / 'summary.json', summary)
    print(json.dumps({'valid': True, 'generated_only': True, 'real_matrix_or_query_read': False,
                      'diagnostic_sha256': digest, 'runtime_verified': runtime,
                      'captured_cd_calls': 50, 'captured_rejected_polishes': 50,
                      'elapsed_seconds': time.monotonic() - started}, allow_nan=False))


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
