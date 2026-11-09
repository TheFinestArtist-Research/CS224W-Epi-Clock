"""Generated checks of the frozen feasible-orthant optimizer and trace links."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import types
from unittest import mock
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import masked_probe_active_ac as helper


def require_error(call, error=Exception, fragment=None):
    """Require a deliberate generated fault to stop with the intended reason."""
    try:
        call()
    except error as exc:
        if fragment:
            assert fragment in str(exc), str(exc)
        return
    raise AssertionError("expected generated failure did not occur")


def scripted_estimator(output, iterations=1000, warning=None):
    """Supply one controlled CD state without substituting the active solver."""
    calls = []

    class Scripted:
        """Record exact production settings and warm starts for a single call."""

        def __init__(self, **kwargs):
            """Assert every configured CD setting in the production constructor."""
            assert kwargs["max_iter"] == 1000 and kwargs["tol"] == 1e-8
            assert kwargs["selection"] == "cyclic" and kwargs["warm_start"]
            assert kwargs["l1_ratio"] == .5 and not kwargs["fit_intercept"]

        def fit(self, X, y):
            """Return the declared vector and leave all refinement to production."""
            calls.append(self.coef_.copy())
            self.coef_ = np.zeros(X.shape[1]) if output is None else np.asarray(output, dtype=np.float64).copy()
            self.n_iter_, self.dual_gap_ = iterations, 99.
            if warning:
                warnings.warn("generated CD warning", warning)
            return self

    return Scripted, calls


def independent_certificate(X, y, beta, alpha):
    """Evaluate an alternative equivalent direct dual expression independently."""
    n = len(y)
    r = y - X @ beta
    ell = eta = alpha / 2.
    dual_norm = np.max(np.abs(X.T @ r - n * eta * beta))
    c = n * ell / dual_norm if dual_norm > n * ell else 1.
    r2, b2 = r @ r, beta @ beta
    gap = (.5 * r2 * (1 + c * c) + n * ell * np.sum(np.abs(beta))
           - c * r @ y + .5 * n * eta * (1 + c * c) * b2) / n
    return np.asarray([r2 / (2 * n) + ell * np.sum(np.abs(beta)) + .5 * eta * b2, gap])


def solve_from_script(X, y, alpha, start, ids):
    """Run the actual active algorithm after a single generated CD vector."""
    spy, calls = scripted_estimator(start, warning=ConvergenceWarning)
    with mock.patch.object(helper, "ElasticNet", spy):
        result = helper.fit_en_alpha(X, y, X.T @ X, alpha, np.zeros(X.shape[1]), ids, X.T @ y)
    assert len(calls) == 1
    return result


def check_trace(X, y, alpha, result):
    """Independently validate stored certificates, signed solves and movements."""
    beta, final, e = result
    assert helper.certificate_passes(final, y)
    np.testing.assert_allclose(final[[2, 5]], independent_certificate(X, y, beta, alpha), atol=2e-13)
    G, q = X.T @ X / len(y), X.T @ y / len(y)
    H = G + alpha / 2 * np.eye(X.shape[1])
    count = len(e["active_iteration"])
    for i in range(count):
        b, a = e["active_coefficient_before"][i], e["active_coefficient_after"][i]
        for key, value in (("before", b), ("after", a)):
            np.testing.assert_allclose(e["active_" + key + "_certificate"][i, [2, 5]],
                                       independent_certificate(X, y, value, alpha), atol=2e-13)
        offsets = e["active_working_before_offsets"]
        w = e["active_working_before_indices"][offsets[i]:offsets[i + 1]]
        s = e["active_working_before_signs"][offsets[i]:offsets[i + 1]]
        if e["active_solve_defined"][i]:
            u = e["active_proposed"][i, w]
            np.testing.assert_allclose(H[np.ix_(w, w)] @ u, q[w] - alpha / 2 * s, atol=2e-14)
        if not np.array_equal(b, a):
            assert e["active_quadratic_decrement"][i] < 0.
            assert e["active_objective_delta"][i] <= e["active_objective_allowance"][i]
            assert e["active_after_certificate_reused"][i] == 0
        else:
            assert e["active_after_certificate_reused"][i] == 1
        assert e["active_before_certificate_reused"][i] == 1
        assert e["active_before_certificate"][i, 6] == e["cd_iterations"][0]
    if count:
        assert e["accepted_active_index"][0] == count - 1 and e["active_accepted"][-1]
        np.testing.assert_array_equal(beta, e["active_coefficient_after"][-1])


def run_checks(fixture_directory):
    """Run generated math, failure, serialization and inherited boundary checks."""
    started, checks = time.monotonic(), []
    X = np.asarray([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    ids = np.asarray([20, 10], dtype=np.int64)
    y, alpha = X @ np.asarray([1., .7]), .2
    exact = (np.asarray([1., .7]) - .1) / 1.1
    result = helper.fit_en_alpha(X, y, X.T @ X, alpha, np.zeros(2), ids, X.T @ y)
    np.testing.assert_allclose(result[0], exact, atol=1e-14)
    assert result[2]["acceptance_route"].tolist() == ["cd"]
    check_trace(X, y, alpha, result)
    rng = np.random.default_rng(412)
    for b in rng.normal(size=(20, 2)):
        cert = helper.direct_certificate(X, y, b, alpha, 17)
        np.testing.assert_allclose(cert[[2, 5]], independent_certificate(X, y, b, alpha), atol=3e-14)
    checks.append("real CD acceptance and independent signed full-objective/gap expression")
    result = solve_from_script(X, y, alpha, exact + .1, ids)
    assert result[2]["acceptance_route"].tolist() == ["active"]
    assert result[2]["active_action"].tolist() == ["conditional_accept"]
    assert result[2]["cd_reported_dual_gap"][0] == 99. and result[2]["cd_warning_count"][0] == 1
    check_trace(X, y, alpha, result)
    checks.append("one signed solve after one CD call certifies; reported warning/gap cannot substitute")
    tied_y = X @ np.asarray([1., 1.])
    boundary_result = solve_from_script(X, tied_y, alpha, [-.1, -.1], ids)
    e = boundary_result[2]
    assert e["active_action"][0] == "boundary"
    np.testing.assert_array_equal(e["active_hit_indices"][:2], [1, 0])
    np.testing.assert_array_equal(e["active_coefficient_after"][0], [0., 0.])
    assert e["active_action"][1] == "activate_empty" and e["active_entering_index"][1] == 1
    check_trace(X, tied_y, alpha, boundary_result)
    checks.append("exact tied boundary removal and maximal inactive ties use permuted global IDs")
    # The one-coordinate signed solution is exactly .5, so no movement is needed
    # before admitting the omitted second coordinate at zero.
    stationary_X = np.asarray([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
    stationary_y = stationary_X @ np.asarray([2., 2.])
    stationary = solve_from_script(stationary_X, stationary_y, 1., [.5, 0.], ids)
    assert stationary[2]["active_action"][0] == "conditional_activate"
    assert stationary[2]["active_step_length"][0] == 0.
    assert stationary[2]["active_after_certificate_reused"][0] == 1
    assert stationary[2]["active_entrant_before"][1] == 1
    check_trace(stationary_X, stationary_y, 1., stationary)
    # With H=2I, the current runtime's Cholesky produces a one-ulp movement at
    # the same stationary coordinate. The frozen strict descent guard rejects
    # that movement; no epsilon or certificate-based override is introduced.
    require_error(lambda: solve_from_script(X, X @ np.asarray([2., 2.]), 2., [.5, 0.], ids),
                  FloatingPointError, "quadratic decrement")
    checks.append("exact stationary admission/reuse passes; one-ulp H=2I stationary movement fails strict guard")
    spy, _ = scripted_estimator(np.zeros(2))
    with mock.patch.object(helper, "ElasticNet", spy), mock.patch.object(helper, "_solve_signed", return_value=np.zeros(1)):
        require_error(lambda: helper.fit_en_alpha(X, y, X.T @ X, alpha, np.zeros(2), ids, X.T @ y),
                      FloatingPointError, "new entrant")
    with mock.patch.object(helper, "ElasticNet", spy), mock.patch.object(helper, "MAX_ACTIVE_STEPS", 1):
        require_error(lambda: helper.fit_en_alpha(X, y, X.T @ X, alpha, np.zeros(2), ids, X.T @ y),
                      FloatingPointError, "after256")
    with mock.patch.object(helper, "ElasticNet", spy), mock.patch.object(helper, "state_hash", return_value="0" * 64):
        require_error(lambda: helper.fit_en_alpha(X, y, X.T @ X, alpha, np.zeros(2), ids, X.T @ y),
                      FloatingPointError, "state repeated")
    checks.append("wrong zero-entrant direction, repeated-state guard and finite refinement cap are fatal")
    spy, _ = scripted_estimator(exact + .1)
    with mock.patch.object(helper, "ElasticNet", spy), mock.patch.object(helper, "_solve_signed", return_value=exact + 1.):
        require_error(lambda: helper.fit_en_alpha(X, y, X.T @ X, alpha, np.zeros(2), ids, X.T @ y),
                      FloatingPointError, "quadratic decrement")
    original_certificate = helper.direct_certificate
    certificate_calls = []

    def increased_objective(x, target, beta, penalty, iterations):
        """Change only a changed-state objective to test its independent guard."""
        cert = original_certificate(x, target, beta, penalty, iterations)
        if certificate_calls:
            cert[2] = certificate_calls[0][2] + 2e-12 * max(1., abs(certificate_calls[0][2]))
        certificate_calls.append(cert.copy())
        return cert

    with mock.patch.object(helper, "ElasticNet", spy), mock.patch.object(helper, "direct_certificate", increased_objective):
        require_error(lambda: helper.fit_en_alpha(X, y, X.T @ X, alpha, np.zeros(2), ids, X.T @ y),
                      FloatingPointError, "objective increased")
    checks.append("negative quadratic descent and direct objective nonincrease are independent mandatory guards")
    for bad_ids in (np.asarray([1, 1], dtype=np.int64), np.asarray([1., 2.])):
        require_error(lambda: helper.fit_en_alpha(X, y, X.T @ X, alpha, np.zeros(2), bad_ids, X.T @ y), ValueError)
    for output, warning, error in ((exact, UserWarning, UserWarning), ([np.nan, 0.], None, FloatingPointError)):
        spy, _ = scripted_estimator(output, warning=warning)
        with mock.patch.object(helper, "ElasticNet", spy):
            require_error(lambda: helper.fit_en_alpha(X, y, X.T @ X, alpha, np.zeros(2), ids, X.T @ y), error)
    spy, _ = scripted_estimator(exact + .1)
    with mock.patch.object(helper, "ElasticNet", spy), mock.patch.object(helper, "cho_factor", side_effect=np.linalg.LinAlgError("generated factor failure")):
        require_error(lambda: helper.fit_en_alpha(X, y, X.T @ X, alpha, np.zeros(2), ids, X.T @ y), np.linalg.LinAlgError)

    def warned_solve(*args):
        """Make a non-CD warning fatal at the outer production boundary."""
        warnings.warn("generated signed-solve warning", UserWarning)

    with mock.patch.object(helper, "ElasticNet", spy), mock.patch.object(helper, "_solve_signed", warned_solve):
        require_error(lambda: helper.fit_en_alpha(X, y, X.T @ X, alpha, np.zeros(2), ids, X.T @ y), UserWarning)
    checks.append("invalid IDs, nonfinite coefficients, factorization errors and non-CD warnings fail closed")
    initial = np.zeros(2)
    for fraction in helper.EN_FRACTIONS:
        beta, cert, evidence = helper.fit_en_alpha(X, y, X.T @ X, float(fraction * 2.), initial, ids, X.T @ y)
        assert evidence["cd_input_coefficient_sha256"][0] == helper.array_hash(initial)
        assert helper.certificate_passes(cert, y)
        initial = beta.copy()
    checks.append("complete fixed four-alpha path begins at zero and reuses accepted coefficients")
    _panel_and_inherited_checks(checks, fixture_directory)
    if fixture_directory:
        np.savez_compressed(fixture_directory / "boundary_fixture.npz", X=X, y=tied_y,
                            alpha=np.asarray([alpha]), ids=ids, **boundary_result[2])
    return {"valid": True, "generated_only": True, "checks": checks, "check_count": len(checks),
            "elapsed_seconds": time.monotonic() - started, "plan_sha256": helper.PLAN_SHA,
            "helper_sha256": hashlib.sha256(Path(helper.__file__).read_bytes()).hexdigest(),
            "test_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def _panel_and_inherited_checks(checks, fixture_directory):
    """Check nonempty global ragged links and all original scientific boundaries."""
    rng = np.random.default_rng(91)
    raw = rng.uniform(.15, .85, (48, 22)).astype(np.float32)
    raw[:, 21] = .5
    raw[::9, 20] = np.nan
    available, targets = np.arange(19, dtype=np.int64), np.arange(19, 22, dtype=np.int64)
    global_ids = rng.permutation(np.arange(22, dtype=np.int64))
    reference, ar, _ = helper.fit_reference(raw, global_ids, np.arange(48, dtype=np.int64))
    spy, _ = scripted_estimator(None)
    with mock.patch.object(helper, "ElasticNet", spy):
        _, ap, diagnostics = reference.fit_panel(available, targets, 0, 0, 0)
    original, original_ar, _ = helper.base.fit_reference(raw, global_ids, np.arange(48, dtype=np.int64))
    _, original_ap, _ = original.fit_panel(available, targets, 0, 0, 0)
    for key in ar:
        np.testing.assert_array_equal(ar[key], original_ar[key])
    for key in original_ap:
        if not key.startswith("panel__enet__"):
            np.testing.assert_array_equal(ap[key], original_ap[key])
    prefix = "panel__enet__stage__"
    assert len(ap[prefix + "active_iteration"]) > 2
    for j in range(len(targets)):
        previous = np.zeros(len(available))
        for ci in range(1, 5):
            cd = np.flatnonzero((ap[prefix + "cd_target_index"] == j) & (ap[prefix + "cd_candidate_index"] == ci))
            active = np.flatnonzero((ap[prefix + "active_target_index"] == j) & (ap[prefix + "active_candidate_index"] == ci))
            if ap["panel__target_fallback"][j]:
                assert not len(cd) and not len(active)
                continue
            assert len(cd) == 1 and len(active) > 0
            assert ap[prefix + "cd_input_coefficient_sha256"][cd[0]] == helper.array_hash(previous)
            assert ap["panel__enet__accepted_cd_index"][ci, j] == cd[0]
            assert ap["panel__enet__accepted_active_index"][ci, j] == active[-1]
            assert np.all(ap[prefix + "active_parent_cd_index"][active] == cd[0])
            for group in helper.RAGGED_SCHEMA:
                offsets = ap[prefix + "active_" + group + "_offsets"]
                assert len(offsets) == len(ap[prefix + "active_iteration"]) + 1
                assert offsets[-1] == len(ap[prefix + "active_" + group + "_indices"])
                assert np.all(np.diff(offsets) >= 0)
            previous = ap["panel__enet__coefficient"][ci, j].copy()
            np.testing.assert_array_equal(previous, ap[prefix + "active_coefficient_after"][active[-1]])
    assert diagnostics["plan_sha256"] == helper.PLAN_SHA
    if fixture_directory:
        fixture_directory.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(fixture_directory / "reference.npz", **ar)
        np.savez_compressed(fixture_directory / "panel.npz", **ap)
        np.savez_compressed(fixture_directory / "raw_fit.npz", beta=raw)
    checks.append("multi-target nonempty active ragged offsets/acceptance links; unchanged non-EN states exactly match")
    path = ROOT / "reports/analysis/ac_masked_probe_recovery_20261108/test_helper.py"
    spec = importlib.util.spec_from_file_location("active_inherited_generated_checks", path)
    inherited = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inherited)
    adapter = types.SimpleNamespace(**{**vars(helper.base), **vars(helper)})
    with mock.patch.object(inherited, "helper", adapter):
        result = inherited.run_checks()
    assert result["success"] and result["check_count"] == 10
    checks.append("all10 inherited observed-target/masking/PCA/rewire/portable-query checks pass")


def main():
    """Execute generated checks only, under an external60-second process limit."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture-directory", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        report = run_checks(args.fixture_directory)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
