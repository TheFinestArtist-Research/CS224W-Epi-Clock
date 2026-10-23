"""ElasticNet with cross-validated penalty, solved on the GPU with PyTorch.

Same objective, alpha grid, and stopping rule as ``sklearn.linear_model.ElasticNetCV``:

    min_{w, b}  1/(2n) ||y - X w - b||^2 + alpha * l1_ratio * ||w||_1
                + 0.5 * alpha * (1 - l1_ratio) * ||w||^2

* Solver: FISTA (accelerated proximal gradient) with adaptive restart
  (O'Donoghue and Candes, 2015). The smooth part is the squared loss plus the
  ridge term; the proximal step is soft-thresholding.
* Stopping rule: scikit-learn's duality gap for coordinate descent,
  ``gap < tol * ||y||^2`` (on centered data). In float32 a few fits stall just
  above tol (a precision floor, not a bug): once within 5x of tol, they stop
  when the gap has not improved for ``patience`` checks, and are counted as not
  converged; ``folds.csv`` records their largest gap.
* Path: alphas from alpha_max = max|X^T y| / (n * l1_ratio) down to
  eps * alpha_max on a log grid (scikit-learn's ``_alpha_grid``), warm-started.
* Intercept: X and y are centered with the training rows of each fit, as in
  scikit-learn with ``fit_intercept=True``.

Why: scikit-learn's coordinate descent takes minutes per fit on 6,000 x 10,000
dense data. The objective is strongly convex (l1_ratio < 1), so any solver that
reaches a small duality gap is close to the same solution. Checked against
scikit-learn in tests/test_core.py and src/validate_enet_gpu.py; on real folds
the final-model predictions are within 0.1 years of a tightly converged
float64 fit (code review, see LOG.md). The same solver can later take a graph
Laplacian penalty for the GLMgraph-style baseline.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from config import default_device


def _soft_threshold(x: torch.Tensor, thr: float) -> torch.Tensor:
    return torch.sign(x) * torch.clamp(x.abs() - thr, min=0.0)


def _lipschitz(X: torch.Tensor, n_iter: int = 100) -> float:
    """Largest eigenvalue of X^T X / n by power iteration (X is centered)."""
    n, p = X.shape
    g = torch.Generator(device=X.device).manual_seed(0)
    v = torch.randn(p, device=X.device, dtype=X.dtype, generator=g)
    v /= v.norm()
    lam = 0.0
    for _ in range(n_iter):
        u = X.T @ (X @ v) / n
        lam_new = float(u.norm())
        v = u / (lam_new + 1e-30)
        if abs(lam_new - lam) <= 1e-6 * lam_new:
            break
        lam = lam_new
    return lam_new * 1.01  # small safety margin


def _dual_gap(X, y, w, l1, l2, R=None):
    """scikit-learn's duality gap for the ElasticNet problem scaled by n."""
    n = X.shape[0]
    alpha_l1, beta = l1 * n, l2 * n
    if R is None:
        R = y - X @ w
    XtA = X.T @ R - beta * w
    dual_norm = float(XtA.abs().max())
    R_norm2 = float(R @ R)
    w_norm2 = float(w @ w)
    if dual_norm > alpha_l1:
        const = alpha_l1 / dual_norm
        gap = 0.5 * (R_norm2 + R_norm2 * const ** 2)
    else:
        const = 1.0
        gap = R_norm2
    gap += alpha_l1 * float(w.abs().sum()) - const * float(R @ y) + 0.5 * beta * (1 + const ** 2) * w_norm2
    return gap


def alpha_grid(X: torch.Tensor, y: torch.Tensor, l1_ratio: float, eps: float, n_alphas: int) -> np.ndarray:
    """scikit-learn's alpha grid for centered X and y (largest alpha first)."""
    n = X.shape[0]
    alpha_max = float((X.T @ y).abs().max()) / (n * l1_ratio)
    return np.geomspace(alpha_max, alpha_max * eps, num=n_alphas)


def enet_path(X: torch.Tensor, y: torch.Tensor, alphas, l1_ratio: float, tol: float = 1e-4,
              max_iter: int = 20000, check_every: int = 10, w0: torch.Tensor | None = None):
    """Warm-started ElasticNet path on centered X (n x p) and y (n,).

    Returns:
        coefs: tensor (n_alphas, p); n_iter: list of ints; gaps: list of floats
        (relative to ||y||^2); converged: list of bools.
    """
    n, p = X.shape
    L = _lipschitz(X)
    tol_abs = tol * float(y @ y)
    w = torch.zeros(p, device=X.device, dtype=X.dtype) if w0 is None else w0.clone()
    coefs, iters, gaps, conv = [], [], [], []
    one = torch.ones((), device=X.device, dtype=X.dtype)
    for alpha in alphas:
        l1, l2 = alpha * l1_ratio, alpha * (1.0 - l1_ratio)
        step = 1.0 / (L + l2)
        z, w_prev, t = w.clone(), w.clone(), one.clone()
        gap, it = math.inf, 0
        for it in range(1, max_iter + 1):
            R = y - X @ z
            grad = -(X.T @ R) / n + l2 * z
            w_new = _soft_threshold(z - step * grad, step * l1)
            # Adaptive restart: drop the momentum when it points uphill. Done with
            # tensor ops so the loop never waits for the GPU (no .item() sync).
            restart = torch.dot(z - w_new, w_new - w_prev) > 0
            t_next = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t * t))
            momentum = torch.where(restart, torch.zeros_like(t), (t - 1.0) / t_next)
            z = w_new + momentum * (w_new - w_prev)
            t = torch.where(restart, one, t_next)
            w_prev = w_new
            if it % check_every == 0:
                gap = _dual_gap(X, y, w_new, l1, l2)
                if gap < tol_abs:
                    break
        w = w_prev
        coefs.append(w.clone())
        iters.append(it)
        gaps.append(gap / float(y @ y))
        conv.append(gap < tol_abs)
    return torch.stack(coefs), iters, gaps, conv


def enet_path_multi(A: torch.Tensor, y: torch.Tensor, masks: torch.Tensor, alphas, l1_ratio: float,
                    tol: float = 1e-4, max_iter: int = 20000, check_every: int = 10,
                    W0: torch.Tensor | None = None, feature_masks: torch.Tensor | None = None,
                    patience: int = 30, stall_factor: float = 5.0):
    """Solve K ElasticNet paths at once, one per row subset of the same matrix.

    Fold k uses rows where ``masks[:, k] == 1``, centered with that fold's own
    means (as scikit-learn does for each CV fold). Each iteration reads ``A``
    once for all K folds (a matrix-matrix product), which is much faster than K
    separate paths. A fold stops updating as soon as its own duality gap is
    below ``tol * ||y_k||^2``, so every fold gets exactly the stopping rule of
    :func:`enet_path`.

    Args:
        A: (n, p) uncentered design. y: (n,) uncentered target.
        masks: (n, K) 0/1 tensor marking the training rows of each fold.
        W0: optional (p, K) warm start for the first alpha.
        feature_masks: optional (p, K) 0/1 tensor; fold k may only use features
            with mask 1 (others stay exactly 0). This lets each CV fold use the
            features screened on its own training rows (nested screening).
        patience, stall_factor: a fold whose gap is already below
            ``stall_factor * tol`` stops when the gap has not reached a new
            minimum for ``patience`` checks (the float32 floor, about 1-1.5 x tol);
            it counts as not converged. Farther from tol, FISTA's gap can plateau
            for a long time and still drop, so no early stop there.

    Returns:
        coefs (K, n_alphas, p), intercepts (K, n_alphas), iters (n_alphas, K),
        gaps (n_alphas, K) relative to ||y_k||^2, converged (n_alphas, K).
    """
    n, p = A.shape
    K = masks.shape[1]
    dt, dev = A.dtype, A.device
    nk = masks.sum(0)                                   # (K,)
    xbar = (A.T @ masks) / nk                           # (p, K) fold means of A
    ybar = (y @ masks) / nk                             # (K,)
    Yc = (y[:, None] - ybar[None, :]) * masks           # (n, K) centered y, 0 outside fold

    def Xmul(V):  # X_k v_k for every fold: (n, K), zero outside fold rows
        return (A @ V - (xbar * V).sum(0)) * masks

    def XTmul(R):  # X_k^T r_k for every fold: (p, K); R is zero outside fold rows
        return A.T @ R - xbar * R.sum(0)

    # Lipschitz constant of each fold's loss: largest eigenvalue of X_k^T X_k / n_k.
    g = torch.Generator(device=dev).manual_seed(0)
    V = torch.randn(p, K, device=dev, dtype=dt, generator=g)
    V /= V.norm(dim=0)
    lam = torch.zeros(K, device=dev, dtype=dt)
    for _ in range(200):
        U = XTmul(Xmul(V)) / nk
        lam_new = U.norm(dim=0)
        V = U / (lam_new + 1e-30)
        done = bool(((lam_new - lam).abs() <= 1e-6 * lam_new).all())
        lam = lam_new
        if done:
            break
    L = lam * 1.01

    y_norm2 = (Yc ** 2).sum(0)                          # (K,)
    tol_abs = tol * y_norm2
    W = torch.zeros(p, K, device=dev, dtype=dt) if W0 is None else W0.clone()
    Fm = None if feature_masks is None else feature_masks.to(device=dev, dtype=dt)
    if Fm is not None:
        W = W * Fm
    coefs, icepts, iters_all, gaps_all, conv_all = [], [], [], [], []
    for alpha in alphas:
        l1, l2 = alpha * l1_ratio, alpha * (1.0 - l1_ratio)
        step = 1.0 / (L + l2)                           # (K,)
        Z, W_prev = W.clone(), W.clone()
        t = torch.ones(K, device=dev, dtype=dt)
        active = torch.ones(K, dtype=torch.bool, device=dev)
        gap = torch.full((K,), math.inf, device=dev, dtype=dt)
        best_gap = torch.full((K,), math.inf, device=dev, dtype=dt)
        since_best = torch.zeros(K, dtype=torch.int64, device=dev)
        iters = torch.zeros(K, dtype=torch.int64, device=dev)
        for it in range(1, max_iter + 1):
            R = Yc - Xmul(Z)
            G = -XTmul(R) / nk + l2 * Z
            W_new = _soft_threshold(Z - step * G, step * l1)  # per-fold step and threshold
            if Fm is not None:
                W_new = W_new * Fm  # features outside a fold's screened set stay at 0
            restart = ((Z - W_new) * (W_new - W_prev)).sum(0) > 0
            t_next = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t * t))
            mom = torch.where(restart, torch.zeros_like(t), (t - 1.0) / t_next)
            Z_new = W_new + mom * (W_new - W_prev)
            # Converged folds keep their solution; active folds move on.
            W_new = torch.where(active, W_new, W_prev)
            Z = torch.where(active, Z_new, Z)
            t = torch.where(active, torch.where(restart, torch.ones_like(t), t_next), t)
            iters = iters + active.to(torch.int64)
            W_prev = W_new
            if it % check_every == 0:
                # scikit-learn duality gap, per fold (objective scaled by n_k)
                Rw = Yc - Xmul(W_new)
                XtA = XTmul(Rw) - (l2 * nk) * W_new
                dual_norm = (XtA.abs() if Fm is None else XtA.abs() * Fm).max(dim=0).values
                R_norm2 = (Rw ** 2).sum(0)
                a_l1 = l1 * nk
                const = torch.where(dual_norm > a_l1, a_l1 / dual_norm, torch.ones_like(dual_norm))
                gap_k = torch.where(dual_norm > a_l1, 0.5 * (R_norm2 + R_norm2 * const ** 2), R_norm2)
                gap_k = gap_k + a_l1 * W_new.abs().sum(0) - const * (Rw * Yc).sum(0) \
                    + 0.5 * (l2 * nk) * (1 + const ** 2) * (W_new ** 2).sum(0)
                gap = torch.where(active, gap_k, gap)
                improved = gap < best_gap * (1 - 1e-3)
                best_gap = torch.where(improved, gap, best_gap)
                since_best = torch.where(improved, torch.zeros_like(since_best), since_best + 1)
                stalled = (since_best >= patience) & (gap < stall_factor * tol_abs)
                active = active & (gap >= tol_abs) & ~stalled
                if not bool(active.any()):
                    break
        W = W_prev
        coefs.append(W.T.clone())
        icepts.append(ybar - (xbar * W).sum(0))
        iters_all.append(iters.cpu().numpy())
        gaps_all.append((gap / y_norm2).cpu().numpy())
        conv_all.append((gap < tol_abs).cpu().numpy())
    return (torch.stack(coefs, dim=1), torch.stack(icepts, dim=1), np.array(iters_all),
            np.array(gaps_all), np.array(conv_all))


class ElasticNetCVGPU:
    """Drop-in subset of ``ElasticNetCV``: fit(X, y) with explicit CV splits, predict(X).

    Args:
        l1_ratio, n_alphas, eps, tol, max_iter: as in scikit-learn.
        cv: list of (train_idx, test_idx) arrays (row indices of X).
        device: 'cuda' or 'cpu' (None: cuda if PyTorch sees an NVIDIA GPU, else cpu).
        dtype: torch.float32 (default) or float64.
    """

    def __init__(self, l1_ratio=0.5, n_alphas=40, eps=1e-3, cv=None, tol=1e-4, max_iter=20000,
                 device=None, dtype=torch.float32, batched=True):
        self.l1_ratio, self.n_alphas, self.eps, self.cv = l1_ratio, n_alphas, eps, cv
        device = default_device() if device is None else device
        self.tol, self.max_iter, self.device, self.dtype = tol, max_iter, device, dtype
        self.batched = batched  # True: all CV folds in one pass (enet_path_multi)

    def fit(self, X: np.ndarray, y: np.ndarray, feature_masks: np.ndarray | None = None):
        """Fit with inner CV, then refit on all rows at the chosen alpha.

        Args:
            X, y: training design (n, p) and target (n,).
            feature_masks: optional (p, n_folds + 1) boolean array. Column k < n_folds
                lists the features inner fold k may use; the last column lists the
                features of the final model. Requires ``batched=True``.
        """
        if isinstance(X, torch.Tensor):  # already on a device (e.g. built on the GPU)
            Xt = X.to(device=self.device, dtype=self.dtype).contiguous()
        else:
            Xt = torch.as_tensor(np.ascontiguousarray(X), dtype=self.dtype, device=self.device)
        yt = torch.as_tensor(y, dtype=self.dtype, device=self.device)
        n = Xt.shape[0]
        Fm = None
        if feature_masks is not None:
            if not self.batched:
                raise NotImplementedError("feature_masks need batched=True")
            Fm = torch.as_tensor(np.asarray(feature_masks, dtype=np.float32), dtype=self.dtype, device=self.device)
        # Alpha grid from all rows (and the final model's features), as scikit-learn
        # does for the data it is given: X_c^T y_c = X^T (y - mean y).
        score = (Xt.T @ (yt - yt.mean())).abs()
        if Fm is not None:
            score = score * Fm[:, -1]
        alpha_max = float(score.max()) / (n * self.l1_ratio)
        self.alphas_ = np.geomspace(alpha_max, alpha_max * self.eps, num=self.n_alphas)

        mse = np.zeros((len(self.cv), self.n_alphas))
        n_cv = len(self.cv)
        if self.batched:
            # Columns 0..K-1: inner CV folds. Column K: all rows (the final model).
            # One batched path gives both the CV curve and the final fit.
            masks = torch.zeros(n, n_cv + 1, dtype=self.dtype, device=self.device)
            for k, (tr, _) in enumerate(self.cv):
                masks[torch.as_tensor(tr, device=self.device), k] = 1.0
            masks[:, n_cv] = 1.0
            coefs, icepts, iters, gaps, conv = enet_path_multi(Xt, yt, masks, self.alphas_, self.l1_ratio,
                                                               self.tol, self.max_iter, feature_masks=Fm)
            # Count the CV fits plus the final model at the chosen alpha; the final
            # column's fits at other alphas are only warm starts and are not used.
            cv_bad = ~conv[:, :n_cv]
            gaps_cv = gaps[:, :n_cv]
            self.max_rel_gap_not_converged_ = float(gaps_cv[cv_bad].max()) if cv_bad.any() else 0.0
            for k, (_, te) in enumerate(self.cv):
                te_t = torch.as_tensor(te, device=self.device)
                pred = Xt[te_t] @ coefs[k].T + icepts[k]  # (n_test, n_alphas)
                mse[k] = ((pred - yt[te_t, None]) ** 2).mean(dim=0).cpu().numpy()
            self.mse_path_ = mse.T
            best = int(np.argmin(mse.mean(axis=0)))
            self.alpha_ = float(self.alphas_[best])
            self.coef_ = coefs[n_cv, best].cpu().numpy().astype(np.float64)
            self.intercept_ = float(icepts[n_cv, best])
            self.final_gap_ = float(gaps[best, n_cv])
            self.final_iter_ = int(iters[best, n_cv])
            self.n_not_converged_ = int(cv_bad.sum()) + int(not conv[best, n_cv])
            self.path_iters_ = iters
            del masks, coefs, Xt
            if self.device == "cuda":
                torch.cuda.empty_cache()
            return self
        else:
            self.n_not_converged_ = 0
            for k, (tr, te) in enumerate(self.cv):
                tr_t = torch.as_tensor(tr, device=self.device)
                te_t = torch.as_tensor(te, device=self.device)
                Xk, yk = Xt[tr_t], yt[tr_t]
                xm, ym = Xk.mean(dim=0), yk.mean()
                coefs, _, _, conv = enet_path(Xk - xm, yk - ym, self.alphas_, self.l1_ratio, self.tol,
                                              self.max_iter)
                self.n_not_converged_ += int(sum(not c for c in conv))
                del Xk
                pred = (Xt[te_t] - xm) @ coefs.T + ym  # (n_test, n_alphas)
                mse[k] = ((pred - yt[te_t, None]) ** 2).mean(dim=0).cpu().numpy()
        self.mse_path_ = mse.T  # (n_alphas, n_folds), like scikit-learn
        best = int(np.argmin(mse.mean(axis=0)))
        self.alpha_ = float(self.alphas_[best])

        # Final fit on all rows: warm-started path down to the chosen alpha.
        full = torch.ones(n, 1, dtype=self.dtype, device=self.device)
        coefs, icepts, iters, gaps, conv = enet_path_multi(Xt, yt, full, self.alphas_[: best + 1], self.l1_ratio,
                                                           self.tol, self.max_iter)
        self.n_not_converged_ += int((~conv).sum())
        self.coef_ = coefs[0, -1].cpu().numpy().astype(np.float64)
        self.intercept_ = float(icepts[0, -1])
        self.final_gap_ = float(gaps[-1, 0])
        self.final_iter_ = int(iters[-1, 0])
        del Xt, coefs
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return self

    def predict(self, X) -> np.ndarray:
        """Predictions for a numpy array or a torch tensor (computed in float64)."""
        if isinstance(X, torch.Tensor):
            coef = torch.as_tensor(self.coef_, dtype=torch.float64, device=X.device)
            return (X.to(torch.float64) @ coef + self.intercept_).cpu().numpy()
        return np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_
