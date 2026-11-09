"""Generated-only checks of E16 math, missingness boundaries and portable replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import masked_probe_ac as helper


def require_error(callback):
    """Require invalid generated input to fail explicitly."""
    try:
        callback()
    except (ValueError, FloatingPointError):
        return
    raise AssertionError("invalid input accepted")


def run_checks():
    """Exercise fixed math and data boundaries without any project input access."""
    started = time.monotonic()
    checked = []
    rng = np.random.Generator(np.random.PCG64(16016))
    raw = rng.uniform(.15, .85, (80, 40)).astype(np.float32)
    raw[:, 0] = np.float32(.35)
    raw[:, 1] = np.float32(.5) + (np.arange(80) % 2).astype(np.float32) * np.float32(4e-7)
    raw[:, 34] = .2 + .55 * raw[:, 2] + .15 * raw[:, 3]
    raw[:, 35] = .1 + .6 * raw[:, 4] + .2 * raw[:, 5]
    raw[::7, 34] = np.nan
    raw[::11, 2] = np.nan
    raw[::9, 4] = np.nan
    raw[1:, 37] = np.nan
    raw[:, 38] = raw[:, 1]
    raw[:, 39] = np.float32(.7)
    available = np.arange(34, dtype=np.int64)
    targets = np.arange(34, 40, dtype=np.int64)
    fit_rows = np.arange(80, dtype=np.int64)
    columns = (1000 + 7 * np.arange(40)).astype(np.int64)
    reference, ref, _ = helper.fit_reference(raw, columns, fit_rows)
    panel, state, _ = reference.fit_panel(available, targets, 1, 2, 0)
    for j in range(40):
        observed = raw[np.isfinite(raw[:, j]), j].astype(np.float64)
        expected_mean = observed[0] if np.all(observed == observed[0]) else observed.mean()
        expected_sd = 0. if np.all(observed == observed[0]) else np.sqrt(np.mean((observed - expected_mean) ** 2))
        np.testing.assert_equal(ref["ref__mean"][j], expected_mean)
        np.testing.assert_equal(ref["ref__sd"][j], expected_sd)
    assert np.array_equal(ref["ref__small"][[0, 1, 37, 38, 39]], np.ones(5, dtype=np.uint8))
    assert np.all(reference.z[~np.isfinite(raw)] == 0.)
    checked.append("observed fitting moments, exact constants, tiny SD and predictor mean fill")
    np.testing.assert_array_equal(state["panel__target_observed"], np.isfinite(raw[:, targets]))
    for j, target in enumerate(targets[:3]):
        use = np.isfinite(raw[:, target])
        x = reference.z[use][:, available]
        y = reference.z[use, target]
        xc, yc = x - x.mean(axis=0), y - y.mean()
        np.testing.assert_allclose(state["panel__source_center"][j], x.mean(axis=0), atol=1e-16)
        for ci, lam in enumerate(helper.RIDGE_GRID, 1):
            # Independent augmented least squares; no helper Gram or Cholesky.
            augmented = np.vstack((xc / np.sqrt(len(x)), np.sqrt(lam) * np.eye(len(available))))
            labels = np.r_[yc / np.sqrt(len(x)), np.zeros(len(available))]
            expected = np.linalg.lstsq(augmented, labels, rcond=None)[0]
            coef = state["panel__dense__coefficient"][ci, j]
            np.testing.assert_allclose(coef, expected, atol=2e-12, rtol=2e-11)
            np.testing.assert_allclose(state["panel__dense__intercept"][ci, j], y.mean() - x.mean(axis=0) @ expected, atol=1e-14)
        norm_x = np.sqrt(np.sum(xc * xc, axis=0))
        norm_y = np.sqrt(np.sum(yc * yc))
        defined = (norm_x > 0.) & (norm_y > 0.)
        expected_corr = np.zeros(len(available))
        expected_corr[defined] = xc[:, defined].T @ yc / (norm_x[defined] * norm_y)
        np.testing.assert_allclose(state["panel__correlation"][j], expected_corr, atol=4e-16)
    assert state["panel__target_observed_count"][3] == 1
    assert not state["panel__correlation_eligible"][:, :2].any()
    checked.append("target-specific observed rows, direct Pearson math and independent ridge least squares")
    for j, target in enumerate(targets[:3]):
        use = np.isfinite(raw[:, target])
        x = reference.z[use][:, available]
        y = reference.z[use, target]
        xc, yc = x - x.mean(axis=0), y - y.mean()
        maximum = np.max(np.abs(xc.T @ yc)) / (len(xc) * .5)
        np.testing.assert_allclose(state["panel__enet__alpha_max"][j], maximum, rtol=2e-15)
        for ci, fraction in enumerate(helper.EN_FRACTIONS, 1):
            alpha = maximum * fraction
            cold = ElasticNet(alpha=alpha, l1_ratio=.5, fit_intercept=False, tol=1e-10,
                              max_iter=50000, selection="cyclic").fit(np.asfortranarray(xc), yc)
            coef = state["panel__enet__coefficient"][ci, j]
            np.testing.assert_allclose(coef, cold.coef_, atol=2e-8, rtol=2e-6)
            residual = xc @ coef - yc
            objective = .5 * np.mean(residual ** 2) + alpha * (.5 * np.sum(np.abs(coef)) + .25 * np.sum(coef ** 2))
            np.testing.assert_allclose(state["panel__enet__certificate"][ci, j, 2], objective, atol=1e-15)
            assert state["panel__enet__certificate"][ci, j, 7] == np.count_nonzero(coef)
    checked.append("ElasticNet alpha_max, independent cold-start fit, objective and realized support")
    for method in ("real", "rew0", "rew1"):
        edges = state[f"panel__{method}__edges"]
        assert np.isin(edges[:, 0], available).all() and np.isin(edges[:, 1], targets).all()
        assert len(set(map(tuple, edges.tolist()))) == len(edges)
        np.testing.assert_array_equal(state[f"panel__{method}__target_degree"], state["panel__real__target_degree"])
        np.testing.assert_array_equal(state[f"panel__{method}__source_degree"], state["panel__real__source_degree"])
        if method != "real":
            counts = state[f"panel__{method}__rewire_counts"]
            assert counts[1] == 10 * len(edges)
            replayed, _ = helper.rewire(state["panel__real__edges"], 40, int(counts[0]))
            np.testing.assert_array_equal(edges, replayed)
    single = np.asarray([[1, 30], [2, 30], [3, 30]], dtype=np.int64)
    unchanged, diag = helper.rewire(single, 40, 23)
    np.testing.assert_array_equal(unchanged, single)
    assert diag["accepted"] == 0 and diag["attempts"] == 30
    empty, diag = helper.rewire(np.empty((0, 2), dtype=np.int64), 40, 23)
    assert empty.shape == (0, 2) and diag["attempts"] == 0
    checked.append("simple rewires preserve source usage and target degree, fixed attempts and unchanged graphs")
    query_full = rng.uniform(.1, .9, (8, 40)).astype(np.float32)
    query_full[0, available] = np.nan
    query_full[1, available[1:]] = np.nan
    query_full[2, [3, 7, 11]] = np.nan
    query = query_full[:, available]
    query_rows = np.arange(100, 108, dtype=np.int64)
    permutation = np.asarray([7, 2, 6, 0, 4, 3, 5, 1])
    altered = query_full.copy()
    altered[:, targets] = rng.uniform(0., 1., (8, len(targets)))
    predictions = {}
    for method in helper.METHODS:
        for ci in range(len(helper.candidate_values(method))):
            prediction, query_arrays, _ = panel.predict(method, ci, query, query_rows)
            predictions[(method, ci)] = prediction
            expected_mean = np.broadcast_to(ref["ref__mean"][targets], prediction.shape)
            if ci == 0:
                np.testing.assert_array_equal(prediction, expected_mean)
            np.testing.assert_array_equal(prediction[:, 3:], expected_mean[:, 3:])
            reordered, _, _ = panel.predict(method, ci, np.asfortranarray(query[permutation]), query_rows[permutation])
            np.testing.assert_array_equal(reordered, prediction[permutation])
            batched = np.concatenate([panel.predict(method, ci, query[k:k+3], query_rows[k:k+3])[0]
                                      for k in range(0, len(query), 3)])
            np.testing.assert_array_equal(batched, prediction)
            invisible, _, _ = panel.predict(method, ci, altered[:, available], query_rows)
            np.testing.assert_array_equal(invisible, prediction)
            if method in ("real", "rew0", "rew1"):
                assert np.all(query_arrays["query__graph_observed_source_count"][0] == 0)
    checked.append("every candidate: exact means/fallbacks, co-masked query exclusion and batch/permutation/layout independence")
    for ci, tau in enumerate(helper.PCA_TAUS, 1):
        prediction, qa, _ = panel.predict("pca", ci, query, query_rows)
        np.testing.assert_array_equal(prediction[0], ref["ref__mean"][targets])
        for i in range(1, len(query)):
            observed = np.isfinite(query[i])
            z = (query[i, observed].astype(np.float64) - ref["ref__mean"][available[observed]]) / ref["ref__scale"][available[observed]]
            b = ref["ref__pca_loadings"][available[observed]]
            vector = z - ref["ref__pca_center"][available[observed]]
            if tau == 0.:
                latent = np.linalg.lstsq(b, vector, rcond=np.finfo(np.float64).eps * max(b.shape))[0]
            else:
                latent = np.linalg.solve(b.T @ b + tau * np.eye(16), b.T @ vector)
            np.testing.assert_allclose(qa["query__pca_latent"][i], latent, atol=1e-11, rtol=1e-11)
            expected = ref["ref__mean"][targets] + ref["ref__scale"][targets] * (ref["ref__pca_center"][targets] + ref["ref__pca_loadings"][targets] @ latent)
            np.testing.assert_allclose(prediction[i, :3], expected[:3], atol=1e-12)
        assert qa["query__pca_retained_rank"][1] == 1
    checked.append("conditional PCA observed-only least squares/ridge, rank-deficient cutoff and empty exact means")
    with tempfile.TemporaryDirectory(prefix="e16_helper_") as directory:
        directory = Path(directory)
        np.savez_compressed(directory / "reference.npz", **ref)
        np.savez_compressed(directory / "panel.npz", **state)
        with np.load(directory / "reference.npz", allow_pickle=False) as saved:
            restored_ref = {key: saved[key] for key in saved.files}
        with np.load(directory / "panel.npz", allow_pickle=False) as saved:
            restored_panel = {key: saved[key] for key in saved.files}
        for (method, ci), expected in predictions.items():
            actual, _, _ = helper.predict(restored_ref, restored_panel, method, ci, query, query_rows)
            np.testing.assert_array_equal(actual, expected)
    checked.append("lossless numeric/Unicode NPZ replay without fitting matrices or Reference object")
    _boundary_checks(checked, rng, raw, columns, fit_rows, reference, available, targets, query, query_rows)
    return {"success": True, "generated_only": True, "plan_sha256": helper.PLAN_SHA,
            "checks": checked, "check_count": len(checked), "elapsed_seconds": time.monotonic() - started,
            "source_sha256": hashlib.sha256((ROOT / "src/masked_probe_ac.py").read_bytes()).hexdigest(),
            "test_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def _boundary_checks(checked, rng, raw, columns, fit_rows, reference, available, targets, query, query_rows):
    """Test deterministic ties, analytic degenerate cases and invalid inputs."""
    tied = rng.uniform(.2, .8, (48, 40)).astype(np.float32)
    base = rng.uniform(.2, .8, 48).astype(np.float32)
    tied[:, :20] = base[:, None]
    tied[:, 38] = base
    tied[:, 39] = .5
    ref_tie, ar, _ = helper.fit_reference(tied, np.arange(40, 0, -1, dtype=np.int64), np.arange(48, dtype=np.int64))
    _, at, _ = ref_tie.fit_panel(np.arange(38, dtype=np.int64), np.asarray([38, 39], dtype=np.int64), 0, 0, 0)
    np.testing.assert_array_equal(at["panel__real__source_positions"][0], np.arange(4, 20))
    assert not at["panel__real__target_degree"][39]
    checked.append("exact correlation ties at16 boundary use global column index, constants stay isolated")
    constant = np.full((20, 20), .4, dtype=np.float32)
    cr, ca, _ = helper.fit_reference(constant, np.arange(20, dtype=np.int64), np.arange(20, dtype=np.int64))
    cp, cs, _ = cr.fit_panel(np.arange(18, dtype=np.int64), np.asarray([18, 19], dtype=np.int64), 0, 0, 0)
    assert np.all(ca["ref__pca_singular_values"] == 0.)
    for method in helper.METHODS:
        for ci in range(len(helper.candidate_values(method))):
            result, _, _ = cp.predict(method, ci, constant[:3, :18], np.arange(30, 33, dtype=np.int64))
            np.testing.assert_array_equal(result, np.full((3, 2), float(np.float32(.4))))
    # Exact orthogonal nonconstant y has alpha_max0 and no correlation edges.
    orthogonal = np.full((32, 20), .5, dtype=np.float32)
    orthogonal[:, :18] += np.tile(np.asarray([-.25, .25, -.25, .25], dtype=np.float32), 8)[:, None]
    orthogonal[:, 18] += np.tile(np.asarray([-.25, -.25, .25, .25], dtype=np.float32), 8)
    ort, _, _ = helper.fit_reference(orthogonal, np.arange(20, dtype=np.int64), np.arange(32, dtype=np.int64))
    op, oa, _ = ort.fit_panel(np.arange(18, dtype=np.int64), np.asarray([18, 19], dtype=np.int64), 0, 0, 0)
    assert oa["panel__enet__alpha_max"][0] == 0.
    assert np.all(oa["panel__enet__route"][1:, 0] == "alpha_max_zero")
    assert np.all(oa["panel__real__route"][1:, 0] == "isolated")
    checked.append("zero PCA spectrum, exact-zero correlations and alpha_max0 mean routes")
    for bad in (np.inf, -.1, 1.1):
        invalid = raw.copy(); invalid[0, 0] = bad
        require_error(lambda: helper.fit_reference(invalid, columns, fit_rows))
    invalid = raw.copy(); invalid[:, 6] = np.nan
    require_error(lambda: helper.fit_reference(invalid, columns, fit_rows))
    require_error(lambda: reference.fit_panel(available, np.asarray([0], dtype=np.int64), 0, 0, 0))
    panel, _, _ = reference.fit_panel(available, targets, 0, 0, 1)
    require_error(lambda: panel.predict("real", 1, query, fit_rows[:len(query)]))
    require_error(lambda: panel.predict("real", 1, query.astype(np.float64), query_rows))
    require_error(lambda: panel.predict("real", 1, np.c_[query, query[:, 0]], query_rows))
    checked.append("invalid observed betas, empty fitting columns, overlapping masks/rows and wrong query vocabulary fail")


def main():
    """Write an optional self-contained generated-only check certificate."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        result = run_checks()
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
