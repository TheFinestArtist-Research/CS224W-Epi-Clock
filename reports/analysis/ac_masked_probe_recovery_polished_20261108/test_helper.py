"""Generated verification of exact-objective CD blocks and fixed-support trials."""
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
import masked_probe_polished_ac as helper


def require_error(call, error=Exception):
    """Require a deliberately invalid or exhausted generated case to fail."""
    try:
        call()
    except error:
        return
    raise AssertionError("expected failure did not occur")


def scripted_estimator(outputs, iterations=1000, warning=None, gap=99.):
    """Supply controlled CD states to test decisions independently of convergence."""
    calls = []

    class Scripted:
        """Record production settings and exact warm-start vectors."""

        def __init__(self, **kwargs):
            """Require the frozen production settings in every generated spy."""
            assert kwargs["max_iter"] == 1000 and kwargs["tol"] == 1e-8
            assert kwargs["selection"] == "cyclic" and kwargs["warm_start"] and not kwargs["fit_intercept"]

        def fit(self, X, y):
            """Return one prescribed vector without any optimization."""
            calls.append(self.coef_.copy())
            self.coef_ = np.asarray(outputs[min(len(calls) - 1, len(outputs) - 1)], dtype=np.float64).copy()
            self.n_iter_, self.dual_gap_ = iterations, gap
            if warning:
                warnings.warn("generated solver warning", warning)
            return self

    return Scripted, calls


def independently_certify(X, y, beta, alpha):
    """Use the alternative residual dual-gap expression, independent of helper."""
    n = len(y)
    residual = y - X @ beta
    l1, l2 = alpha / 2., alpha / 2.
    norm = np.max(np.abs(X.T @ residual - n * l2 * beta))
    factor = n * l1 / norm if norm > n * l1 else 1.
    r2, b2 = residual @ residual, beta @ beta
    gap = (.5 * r2 * (1 + factor ** 2) + n * l1 * np.sum(np.abs(beta))
           - factor * residual @ y + .5 * n * l2 * (1 + factor ** 2) * b2) / n
    primal = r2 / (2 * n) + l1 * np.sum(np.abs(beta)) + .5 * l2 * b2
    return primal, gap


def run_checks():
    """Exercise real numerical math and fault-injected control-flow boundaries."""
    started = time.monotonic()
    checks = []
    X = np.asarray([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    y = X @ np.asarray([1., .7])
    gram, alpha = X.T @ X, .2
    exact = (np.asarray([1., .7]) - alpha / 2.) / (1. + alpha / 2.)
    rng = np.random.default_rng(731)
    for beta in [np.zeros(2), exact, *rng.normal(size=(20, 2))]:
        cert = helper.direct_certificate(X, y, beta, alpha, 123)
        primal, gap = independently_certify(X, y, beta, alpha)
        np.testing.assert_allclose(cert[[2, 5]], [primal, gap], atol=3e-14, rtol=3e-14)
        assert cert[6] == 123
    result, cert, evidence = helper.fit_en_alpha(X, y, gram, alpha, np.zeros(2))
    np.testing.assert_allclose(result, exact, atol=1e-12)
    assert helper.certificate_passes(cert, y) and evidence["acceptance_route"][0] == "cd"
    assert not len(evidence["polish_coefficient"])
    checks.append("independent full objective/dual expression and real sklearn CD acceptance")
    spy, calls = scripted_estimator([exact + .01], warning=ConvergenceWarning)
    with mock.patch.object(helper, "ElasticNet", spy):
        result, cert, evidence = helper.fit_en_alpha(X, y, gram, alpha, np.zeros(2))
    np.testing.assert_allclose(result, exact, atol=1e-15)
    assert evidence["acceptance_route"][0] == "polish" and evidence["cd_warning_count"].tolist() == [1]
    assert evidence["polish_sign_preserved"].tolist() == [1] and evidence["polish_accepted"].tolist() == [1]
    assert evidence["cd_reported_dual_gap"][0] == 99. and cert[5] != 99.
    assert evidence["polish_certificate"][0, 6] == 1000
    checks.append("one real signed Cholesky trial certifies the same objective; warning/report gap cannot override it")
    for initial_bad, reason in ((np.asarray([.8, 0.]), "inactive violation"), (np.asarray([-.1, .5]), "sign reversal")):
        spy, calls = scripted_estimator([initial_bad, exact + .01])
        with mock.patch.object(helper, "ElasticNet", spy):
            result, cert, evidence = helper.fit_en_alpha(X, y, gram, alpha, np.zeros(2))
        np.testing.assert_array_equal(calls[1], initial_bad)
        assert len(calls) == 2 and evidence["polish_accepted"].tolist() == [0, 1]
        assert evidence["cd_input_coefficient_sha256"][1] == helper.array_hash(initial_bad)
        assert not np.array_equal(calls[1], evidence["polish_coefficient"][0])
        if reason == "sign reversal":
            assert evidence["polish_sign_preserved"][0] == 0
        else:
            assert evidence["polish_certificate_pass"][0] == 0
    checks.append("inactive and sign-rejected polish never changes the next CD warm start")
    spy, calls = scripted_estimator([np.zeros(2), exact + .01], iterations=1)
    with mock.patch.object(helper, "ElasticNet", spy):
        result, cert, evidence = helper.fit_en_alpha(X, y, gram, alpha, np.zeros(2))
    assert evidence["cd_empty_support_skipped"].tolist() == [1, 0]
    assert evidence["cd_polish_index"].tolist() == [-1, 0]
    assert cert[6] == 2
    spy, calls = scripted_estimator([np.zeros(2)], iterations=1, warning=ConvergenceWarning)
    with mock.patch.object(helper, "ElasticNet", spy):
        result, _, evidence = helper.fit_en_alpha(X, np.zeros(4), gram, alpha, np.zeros(2))
    assert len(calls) == 1 and evidence["acceptance_route"][0] == "cd"
    np.testing.assert_array_equal(result, np.zeros(2))
    checks.append("uncertified empty support skips solve; certified zero accepts even with a reported warning")
    spy, calls = scripted_estimator([exact + .01, exact])
    actual_certificate = helper.direct_certificate
    certificate_calls = []

    def objective_fault(x, target, coefficient, penalty, iterations):
        """Inject only a trial objective increase to exercise its independent guard."""
        value = actual_certificate(x, target, coefficient, penalty, iterations)
        certificate_calls.append(value.copy())
        if len(certificate_calls) == 2:
            value[2] = certificate_calls[0][2] + 2e-12 * max(1., abs(certificate_calls[0][2]))
        return value

    with mock.patch.object(helper, "ElasticNet", spy), mock.patch.object(helper, "direct_certificate", objective_fault):
        _, _, evidence = helper.fit_en_alpha(X, y, gram, alpha, np.zeros(2))
    assert evidence["polish_objective_pass"].tolist() == [0] and evidence["acceptance_route"][0] == "cd"
    np.testing.assert_array_equal(calls[1], exact + .01)
    checks.append("objective nonincrease guard independently rejects a finite trial and preserves continuation")
    for iterations in (1, 1000):
        spy, calls = scripted_estimator([np.zeros(2)], iterations=iterations)
        with mock.patch.object(helper, "ElasticNet", spy):
            require_error(lambda: helper.fit_en_alpha(X, y, gram, alpha, np.zeros(2)), FloatingPointError)
        assert len(calls) == 50 and len(calls) * iterations <= 50000
    checks.append("50-call ceiling includes early returns and respects the50000-sweep cap")
    spy, _ = scripted_estimator([exact + .01], warning=UserWarning)
    with mock.patch.object(helper, "ElasticNet", spy):
        require_error(lambda: helper.fit_en_alpha(X, y, gram, alpha, np.zeros(2)), UserWarning)
    spy, _ = scripted_estimator([np.asarray([np.nan, 0.])])
    with mock.patch.object(helper, "ElasticNet", spy):
        require_error(lambda: helper.fit_en_alpha(X, y, gram, alpha, np.zeros(2)), FloatingPointError)
    spy, calls = scripted_estimator([exact + .01])
    with mock.patch.object(helper, "ElasticNet", spy), mock.patch.object(helper, "cho_factor", side_effect=np.linalg.LinAlgError("generated failure")):
        require_error(lambda: helper.fit_en_alpha(X, y, gram, alpha, np.zeros(2)), np.linalg.LinAlgError)
    assert len(calls) == 1
    spy, calls = scripted_estimator([exact + .01])

    def warned_trial(*args):
        """Verify warning promotion covers polishing outside the CD catch."""
        warnings.warn("generated polish warning", UserWarning)
        raise AssertionError("non-CD warning was ignored")

    with mock.patch.object(helper, "ElasticNet", spy), mock.patch.object(helper, "polish_fixed_support", warned_trial):
        require_error(lambda: helper.fit_en_alpha(X, y, gram, alpha, np.zeros(2)), UserWarning)
    assert len(calls) == 1
    checks.append("nonconvergence-only warning policy, nonfinite and factorization errors are fatal")
    initial = np.zeros(2)
    for fraction in helper.EN_FRACTIONS:
        result, cert, evidence = helper.fit_en_alpha(X, y, gram, float(fraction * 2.), initial)
        assert evidence["cd_input_coefficient_sha256"][0] == helper.array_hash(initial)
        initial = result.copy()
    checks.append("full fixed fraction path warm starts from each previous accepted coefficient")
    _panel_and_inherited_checks(checks)
    return {"valid": True, "generated_only": True, "checks": checks, "check_count": len(checks),
            "elapsed_seconds": time.monotonic() - started, "plan_sha256": helper.PLAN_SHA,
            "helper_sha256": hashlib.sha256((ROOT / "src/masked_probe_polished_ac.py").read_bytes()).hexdigest(),
            "original_helper_sha256": hashlib.sha256((ROOT / "src/masked_probe_ac.py").read_bytes()).hexdigest(),
            "test_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def _panel_and_inherited_checks(checks):
    """Check trace links and reuse all original generated data-boundary tests."""
    rng = np.random.default_rng(91)
    raw = rng.uniform(.15, .85, (64, 32)).astype(np.float32)
    raw[:, 31] = .5
    raw[::9, 29] = np.nan
    positions, targets = np.arange(28, dtype=np.int64), np.arange(28, 32, dtype=np.int64)
    ref, ar, _ = helper.fit_reference(raw, np.arange(32, dtype=np.int64), np.arange(64, dtype=np.int64))
    _, ap, diagnostics = ref.fit_panel(positions, targets, 0, 0, 0)
    original_ref, original_ar, _ = helper.base.fit_reference(raw, np.arange(32, dtype=np.int64), np.arange(64, dtype=np.int64))
    _, original_ap, _ = original_ref.fit_panel(positions, targets, 0, 0, 0)
    for key in ar:
        np.testing.assert_array_equal(ar[key], original_ar[key])
    for key in original_ap:
        if not key.startswith("panel__enet__"):
            np.testing.assert_array_equal(ap[key], original_ap[key])
    prefix = "panel__enet__stage__"
    for j in range(len(targets)):
        previous = np.zeros(len(positions))
        for ci in range(1, 5):
            stage = np.flatnonzero((ap[prefix + "cd_target_index"] == j) & (ap[prefix + "cd_candidate_index"] == ci))
            if ap["panel__target_fallback"][j]:
                assert not len(stage)
                continue
            assert ap[prefix + "cd_input_coefficient_sha256"][stage[0]] == helper.array_hash(previous)
            assert ap["panel__enet__accepted_cd_index"][ci, j] == stage[-1]
            assert ap["panel__enet__stage_count"][ci, j] == len(stage)
            previous = ap["panel__enet__coefficient"][ci, j].copy()
    assert diagnostics["plan_sha256"] == helper.PLAN_SHA and diagnostics["original_helper_sha256"] == helper.BASE_SHA
    checks.append("panel ragged links/warm starts and bit-exact original non-EN preparation/graph/ridge states")
    path = ROOT / "reports/analysis/ac_masked_probe_recovery_20261108/test_helper.py"
    spec = importlib.util.spec_from_file_location("e16_polished_inherited_generated_checks", path)
    inherited = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inherited)
    adapter = types.SimpleNamespace(**{**vars(helper.base), **vars(helper)})
    with mock.patch.object(inherited, "helper", adapter):
        result = inherited.run_checks()
    assert result["success"] and result["check_count"] == 10
    checks.append("all10 inherited observed-target/masking/PCA/rewire/portable-replay generated groups pass")


def main():
    """Run only generated checks; an external60-second bound is required."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        report = run_checks()
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
