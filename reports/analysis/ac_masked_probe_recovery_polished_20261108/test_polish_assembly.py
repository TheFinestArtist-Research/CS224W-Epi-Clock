"""Targeted generated global CD/polish linkage check; no project data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest import mock

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import masked_probe_polished_ac as helper


def stage_fixture(X, y, alpha, initial, bad):
    """Generate real rejected/accepted signed solves from prescribed CD outputs."""
    exact = (np.asarray([1., .7]) - alpha / 2.) / (1. + alpha / 2.)
    outputs = [np.asarray(bad), exact + .01]
    inputs = []

    class ScriptedCD:
        """Supply two finite CD outputs to exercise only trace assembly."""

        def __init__(self, **kwargs):
            """Check that the production block convention remains fixed."""
            assert kwargs["max_iter"] == 1000 and kwargs["warm_start"]

        def fit(self, matrix, target):
            """Retain the exact input before yielding the next generated state."""
            inputs.append(self.coef_.copy())
            self.coef_ = outputs[len(inputs) - 1].copy()
            self.n_iter_, self.dual_gap_ = 1000, .1
            return self

    with mock.patch.object(helper, "ElasticNet", ScriptedCD):
        coefficient, certificate, evidence = helper.fit_en_alpha(X, y, X.T @ X, alpha, initial)
    assert len(inputs) == 2 and evidence["polish_accepted"].tolist() == [0, 1]
    np.testing.assert_array_equal(inputs[0], initial)
    np.testing.assert_array_equal(inputs[1], outputs[0])
    np.testing.assert_allclose(coefficient, exact, atol=1e-15)
    return coefficient, certificate, evidence


def run_check(out):
    """Concatenate multiple actual traces and verify every global link exactly."""
    started = time.monotonic()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    X = np.asarray([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    y = X @ np.asarray([1., .7])
    nt, p = 2, 2
    arrays = {"panel__enet__solver_route": np.full((5, nt), "analytic", dtype="U8"),
              "panel__enet__accepted_cd_index": np.full((5, nt), -1, dtype=np.int64),
              "panel__enet__accepted_polish_index": np.full((5, nt), -1, dtype=np.int64),
              "panel__enet__stage_count": np.zeros((5, nt), dtype=np.int64),
              "panel__enet__total_iterations": np.zeros((5, nt), dtype=np.int64),
              "panel__enet__last_sklearn_gap": np.zeros((5, nt)),
              "panel__enet__coefficient": np.zeros((5, nt, p)),
              "panel__enet__certificate": np.zeros((5, nt, 8)),
              "panel__enet__alpha": np.zeros((5, nt))}
    cd_chunks, pol_chunks = [], []
    cd_offset = pol_offset = 0
    expected_inputs, expected_coefficients, local_traces = {}, {}, []
    previous = np.zeros(p)
    cases = [(0, 1, .2, np.asarray([.8, 0.])), (0, 2, .1, np.asarray([-.1, .6])),
             (1, 1, .2, np.asarray([.8, 0.]))]
    for j, ci, alpha, bad in cases:
        initial = previous.copy() if j == 0 else np.zeros(p)
        coefficient, certificate, evidence = stage_fixture(X, y, alpha, initial, bad)
        expected_inputs[j, ci], expected_coefficients[j, ci] = initial, coefficient
        local_traces.append(evidence)
        arrays["panel__enet__coefficient"][ci, j] = coefficient
        arrays["panel__enet__certificate"][ci, j] = certificate
        arrays["panel__enet__alpha"][ci, j] = alpha
        cd_offset, pol_offset = helper._append_trace(arrays, j, ci, evidence, cd_chunks, pol_chunks, cd_offset, pol_offset)
        previous = coefficient.copy()
    assert cd_offset == pol_offset == 6
    # Bypass only unrelated graph/ridge completion; exercise production trace
    # concatenation and metadata construction without fitting another model.
    with mock.patch.object(helper.base, "_finish_graphs", side_effect=lambda ref, a, *args: (a, {})):
        assembled, diagnostics = helper._complete_panel(None, arrays, np.arange(p), np.arange(nt),
            0, 0, 0, started, 1, cd_chunks, pol_chunks, cd_offset, pol_offset)
    prefix = "panel__enet__stage__"
    np.testing.assert_array_equal(assembled[prefix + "cd_polish_index"], np.arange(6))
    np.testing.assert_array_equal(assembled[prefix + "polish_parent_cd_index"], np.arange(6))
    np.testing.assert_array_equal(assembled[prefix + "polish_accepted"], np.asarray([0, 1, 0, 1, 0, 1]))
    np.testing.assert_array_equal(assembled[prefix + "cd_target_index"], [0, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(assembled[prefix + "cd_candidate_index"], [1, 1, 2, 2, 1, 1])
    for case_index, (j, ci, alpha, bad) in enumerate(cases):
        stage = 2 * case_index
        accepted = stage + 1
        assert assembled["panel__enet__accepted_cd_index"][ci, j] == accepted
        assert assembled["panel__enet__accepted_polish_index"][ci, j] == accepted
        assert assembled["panel__enet__solver_route"][ci, j] == "polish"
        assert assembled["panel__enet__stage_count"][ci, j] == 2
        assert assembled["panel__enet__total_iterations"][ci, j] == 2000
        assert assembled[prefix + "cd_input_coefficient_sha256"][stage] == helper.array_hash(expected_inputs[j, ci])
        assert assembled[prefix + "cd_input_coefficient_sha256"][accepted] == helper.array_hash(bad)
        np.testing.assert_array_equal(assembled[prefix + "polish_coefficient"][accepted], expected_coefficients[j, ci])
        np.testing.assert_array_equal(assembled[prefix + "cd_coefficient"][stage], bad)
        for k in range(2):
            global_stage = stage + k
            cd_cert = helper.direct_certificate(X, y, assembled[prefix + "cd_coefficient"][global_stage], alpha, 1000 * (k + 1))
            pol_cert = helper.direct_certificate(X, y, assembled[prefix + "polish_coefficient"][global_stage], alpha, 1000 * (k + 1))
            np.testing.assert_array_equal(cd_cert, assembled[prefix + "cd_certificate"][global_stage])
            np.testing.assert_array_equal(pol_cert, assembled[prefix + "polish_certificate"][global_stage])
    fixture = {**assembled, "fixture__X_centered": X, "fixture__y_centered": y,
               "fixture__cases": np.asarray([(j, ci) for j, ci, _, _ in cases], dtype=np.int64)}
    with (out / "assembly_fixture.npz").open("xb") as handle:
        np.savez_compressed(handle, **fixture)
    with np.load(out / "assembly_fixture.npz", allow_pickle=False) as restored:
        for key, value in fixture.items():
            np.testing.assert_array_equal(restored[key], value)
    report = {"valid": True, "generated_only": True, "production_source_changed": False,
              "elapsed_seconds": time.monotonic() - started, "candidate_chunks": 3,
              "cd_stages": 6, "polish_stages": 6, "rejected_polishes": 3, "accepted_polishes": 3,
              "fixture": str(out / "assembly_fixture.npz"),
              "fixture_sha256": hashlib.sha256((out / "assembly_fixture.npz").read_bytes()).hexdigest(),
              "helper_sha256": hashlib.sha256((ROOT / "src/masked_probe_polished_ac.py").read_bytes()).hexdigest(),
              "test_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "diagnostics": diagnostics}
    (out / "certificate.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report


def main():
    """Run under the externally imposed30-second generated-check bound."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        report = run_check(args.out)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
