"""Generated-only covariance certificate and immutable-substitution regression checks."""
import ast
import importlib.util
import inspect
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

_spec = importlib.util.spec_from_file_location('covariance_audit_test', Path(__file__).with_name('audit.py'))
a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a)


def matrix_fixture():
    """Construct a centered finite matrix with separated, exactly declared singular values."""
    rng = np.random.default_rng(448)
    left = rng.normal(size=(48, 20))
    left -= left.mean(axis=0)
    U, _ = np.linalg.qr(left)
    V, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    singular = np.linspace(10., 1., 20)
    X = U @ np.diag(singular) @ V.T
    return X, V[:, :16], singular


def raw_fixture(zero=False):
    """Independently build fitting-only numeric arrays without importing a model helper."""
    rng = np.random.default_rng(216)
    raw = np.full((48, 20), .5, np.float32) if zero else rng.uniform(.1, .9, size=(48, 20)).astype(np.float32)
    if not zero:
        raw[0, 3] = np.nan
    moments = a.observed_moments(raw)
    cols, rows = np.arange(20, dtype=np.int64), np.arange(48, dtype=np.int64)
    arrays = {'ref__global_columns': cols, 'ref__fit_rows': rows}
    for name, key in (('mean', 'mean'), ('sd', 'sd'), ('scale', 'scale'), ('constant', 'constant'), ('small', 'low'), ('observed_count', 'count')):
        value = moments[key]
        arrays['ref__'+name] = value.astype(np.uint8) if name in ('constant', 'small') else value.copy()
    Z = a.standardize(raw, moments['mean'], moments['scale'])
    constant = np.all(Z == Z[0], axis=0)
    center = np.asarray([Z[0, j] if constant[j] else np.mean(np.ascontiguousarray(Z[:, j]), dtype=np.float64) for j in range(20)])
    X = np.ascontiguousarray(Z-center); X[:, constant] = 0.
    _, singular, right = np.linalg.svd(X, full_matrices=False)
    V = np.ascontiguousarray(right[:16].T)
    pivots = np.argmax(np.abs(V), axis=0)
    V *= np.where(V[pivots, np.arange(16)] < 0., -1., 1.)
    arrays.update(ref__pca_center=center, ref__pca_loadings=V, ref__pca_singular_values=singular, ref__pca_sign_pivots=pivots)
    return raw, arrays, cols, rows


class CovarianceChecks(unittest.TestCase):
    """Exercise the one changed certificate and preserved scientific guards."""

    def test_valid_scale_and_row_replication(self):
        """The normalized covariance certificate follows spectral scale and repeated rows."""
        X, V, s = matrix_fixture()
        for scale in (1e-6, 1., 1e6):
            for copies in (1, 3):
                matrix = np.tile(scale*X, (copies, 1))
                values = scale*np.sqrt(copies)*s
                result = a.covariance_certificate(matrix, V, values, matrix @ V)
                self.assertLess(result['pca_normalized_covariance_max_abs'], 1e-12)

    def test_tied_rotation(self):
        """An orthogonal rotation inside an exactly tied pair preserves the certificate."""
        X, V, s = matrix_fixture()
        U, _, right = np.linalg.svd(X, full_matrices=False)
        s[1] = s[0]
        X = U @ np.diag(s) @ right
        basis = right[:16].T.copy()
        rotation = np.array([[.6, -.8], [.8, .6]])
        basis[:, :2] = basis[:, :2] @ rotation
        a.covariance_certificate(X, basis, s, X @ basis)

    def test_zero_requires_exact_matrix_and_spectrum(self):
        """Zero normalization is valid only for an exactly zero centered fitting matrix."""
        X, V, s = np.zeros((32, 20)), np.eye(20)[:, :16], np.zeros(20)
        a.covariance_certificate(X, V, s, X @ V)
        X[0, 19] = 1e-20
        with self.assertRaisesRegex(a.AuditError, 'exact-zero'):
            a.covariance_certificate(X, V, s, X @ V)
        X[:] = 0.; s[-1] = 1e-20
        with self.assertRaisesRegex(a.AuditError, 'exact-zero'):
            a.covariance_certificate(X, V, s, X @ V)

    def test_preserved_reference_checks_and_zero(self):
        """Original exact moments, signs, spectrum, orthogonality and eigen checks still run."""
        for zero in (False, True):
            fixture = raw_fixture(zero)
            _, old = a.original.reference_checks(*fixture)
            _, new = a.reference_checks(*fixture)
            for key, value in old.items():
                self.assertEqual(value, new[key])
            self.assertEqual(new['pca_zero_spectrum_exact_input'], zero)

    def test_wrong_subspace_separated_rotation_spectrum_and_basis(self):
        """Wrong directions, separated rotations, reordered spectra and nonorthogonality fail."""
        raw, arrays, cols, rows = raw_fixture()
        for kind in ('subspace', 'rotation', 'spectrum', 'basis', 'moment'):
            bad = {key: value.copy() for key, value in arrays.items()}
            if kind == 'subspace':
                Z = a.standardize(raw, bad['ref__mean'], bad['ref__scale']) - bad['ref__pca_center']
                _, _, right = np.linalg.svd(Z, full_matrices=False)
                bad['ref__pca_loadings'][:, 0] = right[17]
            elif kind == 'rotation':
                bad['ref__pca_loadings'][:, :2] = bad['ref__pca_loadings'][:, :2] @ np.array([[.6, -.8], [.8, .6]])
            elif kind == 'spectrum':
                bad['ref__pca_singular_values'][[0, 1]] = bad['ref__pca_singular_values'][[1, 0]]
            elif kind == 'basis':
                bad['ref__pca_loadings'][:, 0] *= 1.01
            else:
                bad['ref__mean'][0] += .01
            V = bad['ref__pca_loadings']
            pivots = np.argmax(np.abs(V), axis=0)
            V *= np.where(V[pivots, np.arange(16)] < 0., -1., 1.)
            bad['ref__pca_sign_pivots'] = pivots
            with self.subTest(kind=kind), self.assertRaises(a.AuditError):
                a.reference_checks(raw, bad, cols, rows)

    def test_offdiagonal_and_diagonal_corruption_rejected(self):
        """Normalized off-diagonal checks and the unchanged raw diagonal check both reject errors."""
        X = np.eye(20); V = np.eye(20)[:, :16]; s = np.ones(20)
        projected = X @ V
        projected[:, 1] = .1*projected[:, 0] + np.sqrt(.99)*projected[:, 1]
        with self.assertRaisesRegex(a.AuditError, 'normalized'):
            a.covariance_certificate(X, V, s, projected)
        projected = X @ V; projected[:, 0] *= 1.001
        with self.assertRaisesRegex(a.AuditError, 'diagonal'):
            a.covariance_certificate(X, V, s, projected)

    def test_copy_globals_only_and_no_module_mutation(self):
        """Unit/execute code is inherited literally with isolated, explicitly replaced globals."""
        proof = a.substitution_checks()
        self.assertTrue(proof['frozen_modules_unmodified'])
        self.assertIs(a.EXECUTE.__code__, a.budget.execute.__code__)
        changed = {k for k in a.EXECUTE.__globals__ if a.EXECUTE.__globals__[k] is not a.budget.execute.__globals__[k]}
        self.assertEqual(changed, {'HERE', 'basic_completion', 'audit_unit', 'import_closure', 'write_report'})
        self.assertIs(a.SCIENTIFIC_UNIT.__globals__['reference_checks'], a.reference_checks)

    def test_original_reference_guard_asts_preserved(self):
        """All pre-covariance checks and the original eigen equation remain exact ASTs."""
        old = ast.parse(inspect.getsource(a.original.reference_checks)).body[0].body
        new = ast.parse(inspect.getsource(a.reference_checks)).body[0].body
        old_covariance = next(i for i, node in enumerate(old) if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and any(isinstance(arg, ast.Constant) and arg.value == 'PCA fitting covariance differs' for arg in node.value.args))
        new_covariance = next(i for i, node in enumerate(new) if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'covariance' for target in node.targets))
        self.assertEqual([ast.dump(n) for n in old[1:old_covariance]], [ast.dump(n) for n in new[1:new_covariance]])
        self.assertEqual(ast.dump(old[-3]), ast.dump(new[-3]))
        self.assertEqual(ast.dump(old[-2]), ast.dump(new[-2]))

    def test_draft_refuses_before_model_gate(self):
        """An inactive amendment cannot reach model metadata or outcome parsing."""
        with tempfile.TemporaryDirectory() as tmp, patch.object(a, 'HERE', Path(tmp)), patch.object(a.budget, 'basic_completion') as gate:
            with self.assertRaisesRegex(a.AuditError, 'inactive'):
                a.basic_completion(SimpleNamespace(scope='full'))
            gate.assert_not_called()

    def test_success_marker_delegated_last(self):
        """Report binding failures stop before the inherited success-last serializer."""
        with patch.object(a, 'sha', return_value='changed'), patch.object(a.budget, 'write_report') as writer:
            with self.assertRaisesRegex(a.AuditError, 'changed'):
                a.write_report('/tmp/unused', {'provenance': {'covariance_audit_amendment': {'document_sha256': 'expected'}}}, {})
            writer.assert_not_called()


if __name__ == '__main__':
    unittest.main()
