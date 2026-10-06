"""Graph-penalized ElasticNet: a linear clock with a network penalty (Li and Li, 2008).

Objective (``A`` is centered with the training rows, so ``b`` is free)::

    min_{w, b}  1/(2n) ||y - b - A w||^2
                + alpha * l1_ratio * ||w||_1
                + 0.5 * alpha * (1 - l1_ratio) * w^T Q w,
    Q = I - gamma * S,    S = D^{-1/2} (A_signed) D^{-1/2}.

``A_signed`` has entry sign(r_ij) for every graph edge (i, j), where r_ij is the
Pearson correlation of the two CpGs on the training rows, and D is the degree
matrix. With gamma = 1, ``w^T Q w`` equals
``sum_edges (w_i / sqrt(d_i) - sign(r_ij) w_j / sqrt(d_j))^2`` plus ``w_i^2`` for
isolated CpGs: linked CpGs are pushed to have similar (or, for negatively
correlated pairs, opposite) weights. The signed form keeps Q positive
semidefinite and its largest eigenvalue at most 1 + gamma.

Why this model: it uses the graph with no extra capacity. With no edges, Q = I
and the model is exactly our ElasticNet (same alpha grid and l1_ratio), so any
difference between the real graph and a rewired graph comes from the edges
alone. This is the "graph prior without a GNN" baseline in our plan.

Solver: FISTA with adaptive restart, warm-started along the alpha path, as in
``enet_gpu.enet_path``. Because Q is not diagonal, scikit-learn's duality gap does
not apply; we stop when the proximal-gradient step (a KKT residual) is below
``tol * max|A^T y| / n``.
"""

from __future__ import annotations

import numpy as np
import torch

from enet_gpu import _lipschitz, _soft_threshold


def signed_norm_adjacency(edge_index: torch.Tensor, num_nodes: int, A_train: torch.Tensor) -> torch.Tensor:
    """Dense S = D^{-1/2} sign(r) D^{-1/2} on the edges of ``edge_index``.

    Args:
        edge_index: [2, E] undirected graph (both directions listed).
        num_nodes: number of features.
        A_train: [n, num_nodes] training design (signs of r come from these rows only).
    """
    dev = A_train.device
    S = torch.zeros(num_nodes, num_nodes, dtype=A_train.dtype, device=dev)
    if edge_index.numel() == 0:
        return S
    src, dst = edge_index[0].to(dev), edge_index[1].to(dev)
    Ac = A_train - A_train.mean(dim=0)
    r = (Ac[:, src] * Ac[:, dst]).sum(dim=0)            # covariance sign = correlation sign
    sign = torch.where(r >= 0, 1.0, -1.0).to(A_train.dtype)
    S[src, dst] = sign
    deg = S.abs().sum(dim=1)
    dinv = torch.where(deg > 0, deg.rsqrt(), torch.zeros_like(deg))
    return dinv[:, None] * S * dinv[None, :]


def graph_enet_path(A: torch.Tensor, y: torch.Tensor, alphas, l1_ratio: float = 0.5,
                    S: torch.Tensor | None = None, gamma: float = 1.0, tol: float = 1e-5,
                    max_iter: int = 5000, check_every: int = 10):
    """Warm-started path of the graph-penalized ElasticNet.

    Args:
        A: [n, p] uncentered training design. y: [n] target.
        alphas: penalty grid, largest first.
        S: [p, p] from :func:`signed_norm_adjacency`, or None (plain ElasticNet).
        gamma: graph strength in Q = I - gamma * S (0 = plain ElasticNet).

    Returns:
        coefs [n_alphas, p], intercepts [n_alphas], iters (list), converged (list).
    """
    xbar, ybar = A.mean(dim=0), y.mean()
    X, yc = A - xbar, y - ybar
    n, p = X.shape
    lip = _lipschitz(X)
    q_max = 1.0 + (abs(gamma) if S is not None else 0.0)   # bound on the largest eigenvalue of Q
    scale = float((X.T @ yc).abs().max()) / n
    one = torch.ones((), device=A.device, dtype=A.dtype)

    def quad(w):
        return w if S is None else w - gamma * (S @ w)

    def grad(w):
        return -(X.T @ (yc - X @ w)) / n + l2 * quad(w)

    w = torch.zeros(p, device=A.device, dtype=A.dtype)
    coefs, icepts, iters, conv = [], [], [], []
    for alpha in alphas:
        l1, l2 = alpha * l1_ratio, alpha * (1.0 - l1_ratio)
        step = 1.0 / (lip + l2 * q_max)
        z, w_prev, t = w.clone(), w.clone(), one.clone()
        done, it = False, 0
        for it in range(1, max_iter + 1):
            w_new = _soft_threshold(z - step * grad(z), step * l1)
            restart = torch.dot(z - w_new, w_new - w_prev) > 0
            t_next = 0.5 * (1.0 + torch.sqrt(1.0 + 4.0 * t * t))
            momentum = torch.where(restart, torch.zeros_like(t), (t - 1.0) / t_next)
            z = w_new + momentum * (w_new - w_prev)
            t = torch.where(restart, one, t_next)
            w_prev = w_new
            if it % check_every == 0:
                kkt = (w_new - _soft_threshold(w_new - step * grad(w_new), step * l1)).abs().max() / step
                if float(kkt) < tol * scale:
                    done = True
                    break
        w = w_prev
        coefs.append(w.clone())
        icepts.append(ybar - xbar @ w)
        iters.append(it)
        conv.append(done)
    return torch.stack(coefs), torch.stack(icepts), iters, conv


def fit_graph_enet(A_tr, y_tr, A_va, y_va, S, alphas, l1_ratio=0.5, gamma=1.0):
    """Path on training rows; keep the alpha with the lowest validation MSE.

    Returns (predict function, info dict).
    """
    dev, dt = A_tr.device, A_tr.dtype
    yt = torch.as_tensor(y_tr, dtype=dt, device=dev)
    coefs, icepts, iters, conv = graph_enet_path(A_tr, yt, alphas, l1_ratio, S=S, gamma=gamma)
    yv = torch.as_tensor(y_va, dtype=dt, device=dev)
    mse = ((A_va @ coefs.T + icepts - yv[:, None]) ** 2).mean(dim=0)
    best = int(torch.argmin(mse))
    w, b = coefs[best], icepts[best]
    info = {"best_alpha_index": best, "n_nonzero": int((w != 0).sum()),
            "not_converged": int(np.sum(~np.array(conv))), "max_iters": int(max(iters))}
    predict = lambda A: (A @ w + b).cpu().numpy()  # noqa: E731
    predict.coef_, predict.intercept_ = w.cpu(), float(b)    # kept for explanations
    return predict, info
