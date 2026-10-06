"""Check the GPU ElasticNet solver against scikit-learn on real methylation data.

Takes a random subset of samples and the CpGs (from a block of 30,000) most
correlated with age, then fits ``sklearn.linear_model.ElasticNetCV`` and
``enet_gpu.ElasticNetCVGPU`` with the same alpha grid, CV folds, and tolerance.
Prints timing, the chosen alpha, the CV error curve, and how much the
coefficients and predictions differ.

Note: the CpG screening here uses all selected samples, which is fine for a
solver comparison but would be leakage in a model evaluation.

Run from ``Agent/`` (takes about 15 minutes, mostly scikit-learn)::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/validate_enet_gpu.py 3000 3000
"""

import sys
import time

import numpy as np
from sklearn.linear_model import ElasticNetCV

from build_common_cpgs import load_common_matrix
from data import horvath_transform
from enet_gpu import ElasticNetCVGPU


def main() -> None:
    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    n_cpgs = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    X_all, _, samples = load_common_matrix(mmap=True)
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(X_all.shape[0], n_samples, replace=False))
    block = np.arange(30000)  # contiguous column block: small reads from the memory map
    A = np.asarray(X_all[np.ix_(rows, block)], dtype=np.float64)
    y = horvath_transform(samples["Age"].to_numpy()[rows])
    A = np.where(np.isnan(A), np.nanmean(A, axis=0), A)
    A = (A - A.mean(0)) / np.where(A.std(0) > 0, A.std(0), 1)
    r = (A * (y - y.mean())[:, None]).mean(0) / y.std()
    A = np.ascontiguousarray(A[:, np.argsort(-np.abs(r))[:n_cpgs]])
    folds = rng.permutation(n_samples) % 5
    cv = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(5)]
    print(f"problem {A.shape}, y sd {y.std():.3f}")

    t0 = time.time()
    sk = ElasticNetCV(l1_ratio=0.5, alphas=40, eps=1e-3, cv=cv, tol=1e-4, max_iter=5000, n_jobs=5).fit(A, y)
    t_sk = time.time() - t0
    t0 = time.time()
    gp = ElasticNetCVGPU(l1_ratio=0.5, n_alphas=40, eps=1e-3, cv=cv, tol=1e-4, max_iter=5000).fit(A, y)
    t_gp = time.time() - t0

    i_sk = int(np.argmin(np.abs(sk.alphas_ - sk.alpha_)))
    i_gp = int(np.argmin(np.abs(gp.alphas_ - gp.alpha_)))
    print(f"time: sklearn {t_sk:.1f}s, gpu {t_gp:.1f}s")
    print(f"alpha grid max relative difference: {np.max(np.abs(sk.alphas_ - gp.alphas_) / sk.alphas_):.2e}")
    print(f"chosen alpha: sklearn {sk.alpha_:.5g} (grid index {i_sk}), gpu {gp.alpha_:.5g} (grid index {i_gp})")
    rel = np.abs(sk.mse_path_.mean(1) - gp.mse_path_.mean(1)) / sk.mse_path_.mean(1)
    print(f"CV MSE curve, max relative difference: {rel.max():.2e}")
    print(f"non-zero CpGs: sklearn {np.sum(sk.coef_ != 0)}, gpu {np.sum(gp.coef_ != 0)}; "
          f"gpu fits not converged: {gp.n_not_converged_}")
    print(f"coefficient correlation {np.corrcoef(sk.coef_, gp.coef_)[0, 1]:.4f}, "
          f"max |difference| {np.max(np.abs(sk.coef_ - gp.coef_)):.2e}")
    d = np.abs(sk.predict(A) - gp.predict(A))
    print(f"prediction |difference| (transformed age): mean {d.mean():.2e}, max {d.max():.2e}")


if __name__ == "__main__":
    main()
