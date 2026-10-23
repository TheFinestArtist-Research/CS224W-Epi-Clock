"""Per-sample quantile functions and quantile normalization to a training target.

Why: some studies have a shifted or compressed beta distribution over the whole
array (e.g. GSE147740: only 11% of betas > 0.8, against 23-45% in other
studies). Models that read raw betas then see a study-wide offset. Quantile
normalization maps each sample's values through its own distribution onto one
target distribution, so every sample has the same overall beta distribution.

Leakage: each sample's quantile function uses only that sample's own betas (all
common CpGs, no ages). The target is the mean quantile function of the
training rows of each fold, so it is fit on training studies only.

Missing values: a sample's quantile function uses its observed CpGs only. If a
sample's missing CpGs are not random, its map shifts a little (GSE51057: 0.3-6.9%
missing, mostly low-beta CpGs; about -0.1 years on ElasticNet predictions).
Samples that miss many CpGs (27K arrays in the benchmark: 92%) cannot be mapped
this way; ``train_gnn.py --final`` refuses them (:func:`observed_fraction`).

Stored: ``../Data/processed/sample_quantiles_{train,bench}.npy``, float32
[n_samples, G] with G = 1001 evenly spaced probabilities 0..1, rows in the
order of the common matrices.

Run from ``Agent/`` (about 1-2 min on the GPU)::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/sample_quantiles.py
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from config import PROCESSED_DIR, default_device

GRID = 1001
PATHS = {"train": PROCESSED_DIR / "sample_quantiles_train.npy",
         "bench": PROCESSED_DIR / "sample_quantiles_bench.npy"}


def row_quantiles(block: torch.Tensor, grid: int = GRID) -> torch.Tensor:
    """[R, p] values (NaN = missing) -> [R, grid] quantiles at probabilities linspace(0, 1, grid).

    Linear interpolation between order statistics, as ``numpy.quantile``'s default.
    """
    x = block.float()
    n_obs = (~torch.isnan(x)).sum(dim=1)                            # [R]
    if (n_obs < 2).any():
        raise ValueError("a sample has fewer than 2 observed values")
    s = torch.sort(torch.where(torch.isnan(x), torch.full_like(x, float("inf")), x), dim=1).values
    q = torch.linspace(0, 1, grid, device=x.device, dtype=torch.float64)
    pos = q[None, :] * (n_obs[:, None].double() - 1)                # [R, grid]
    lo = pos.floor().long()
    hi = torch.minimum(lo + 1, n_obs[:, None] - 1)
    frac = (pos - lo).float()
    return s.gather(1, lo) * (1 - frac) + s.gather(1, hi) * frac


def compute(X, device=None, rows_per_block: int = 64) -> np.ndarray:
    """Quantile function of every row of X (numpy or memmap, float32).

    ``device``: None = cuda if PyTorch sees an NVIDIA GPU, else cpu.
    """
    device = default_device() if device is None else device
    out = np.empty((X.shape[0], GRID), dtype=np.float32)
    for i in range(0, X.shape[0], rows_per_block):
        block = torch.from_numpy(np.ascontiguousarray(X[i:i + rows_per_block])).to(device)
        out[i:i + len(block)] = row_quantiles(block).cpu().numpy()
    return out


def observed_fraction(X, rows_per_block: int = 256) -> np.ndarray:
    """Fraction of non-NaN columns in every row of X (numpy or memmap)."""
    from memmap_pages import release_pages

    out = np.empty(X.shape[0])
    for i in range(0, X.shape[0], rows_per_block):
        out[i:i + rows_per_block] = 1.0 - np.isnan(np.asarray(X[i:i + rows_per_block])).mean(axis=1)
        release_pages(X)
    return out


def load_sample_quantiles(split: str) -> np.ndarray:
    """[n_samples, GRID] float32, rows in the order of the common matrix of ``split``."""
    path = PATHS["bench" if split.startswith("bench") else "train"]
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run src/sample_quantiles.py")
    return np.load(path)


def quantile_map(V: torch.Tensor, Q: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Map each value through its sample's own quantile function onto ``target``.

    Args:
        V: [R, C] raw values of R samples (NaN kept as NaN).
        Q: [R, G] each sample's quantile function (non-decreasing in G).
        target: [G] target quantile function.
    Values below a sample's minimum or above its maximum map to the target's ends.
    """
    G = Q.shape[1]
    Q = Q.to(V.dtype).contiguous()
    t = target.to(V.dtype)
    v = torch.where(torch.isnan(V), torch.zeros_like(V), V).contiguous()
    idx = torch.searchsorted(Q, v, right=True).clamp(1, G - 1)     # Q[idx-1] <= v < Q[idx]
    lo, hi = Q.gather(1, idx - 1), Q.gather(1, idx)
    frac = ((v - lo) / (hi - lo).clamp_min(1e-12)).clamp(0, 1)
    pos = (idx - 1).to(V.dtype) + frac                               # position on the grid, 0..G-1
    j = pos.floor().long().clamp(0, G - 2)
    f = pos - j.to(V.dtype)
    out = t[j] * (1 - f) + t[j + 1] * f
    return torch.where(torch.isnan(V), V, out)


class QuantileNormalizer:
    """Transform for ``nested_feature_stats`` / ``prepare_design``: (block, rows) -> normalized block.

    Args:
        Q: [n_samples, G] quantile functions (rows indexed like the matrix).
        fit_rows: training rows; the target is the mean of their quantile functions.
    """

    def __init__(self, Q: np.ndarray, fit_rows: np.ndarray, target: np.ndarray | None = None):
        self.Q = torch.as_tensor(Q)
        self.target = (torch.as_tensor(Q[fit_rows], dtype=torch.float64).mean(dim=0) if target is None
                       else torch.as_tensor(target, dtype=torch.float64))

    def with_rows(self, Q: np.ndarray) -> "QuantileNormalizer":
        """Same target, other samples (e.g. benchmark rows)."""
        return QuantileNormalizer(Q, None, target=self.target.numpy())

    def __call__(self, block: torch.Tensor, rows: np.ndarray) -> torch.Tensor:
        Qr = self.Q[torch.as_tensor(rows)].to(block.device)
        return quantile_map(block, Qr, self.target.to(block.device))


def main() -> None:
    from build_bench_matrix import load_bench_matrix
    from build_common_cpgs import load_common_matrix

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default=default_device(),
                    help="'cuda' or 'cpu' (default: cuda if PyTorch sees an NVIDIA GPU, else cpu)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for split, load in [("train", load_common_matrix), ("bench", load_bench_matrix)]:
        if PATHS[split].exists() and not args.force:
            print("exists:", PATHS[split])
            continue
        t0 = time.time()
        X = load(mmap=True)[0] if split == "train" else load()[0]
        Q = compute(X, args.device)
        np.save(PATHS[split], Q)
        med = Q[:, GRID // 2]
        print(f"{split}: {Q.shape} in {time.time() - t0:.0f}s; median beta per sample "
              f"{np.percentile(med, 5):.3f}-{np.percentile(med, 95):.3f} (5-95%)", flush=True)


if __name__ == "__main__":
    main()
