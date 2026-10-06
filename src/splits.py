"""Cross-validation fold assignments for the two evaluation protocols.

* ``random``: samples are shuffled and split into K folds, ignoring study. Test
  samples come from studies that also appear in training (what most published
  GNN clocks report). Samples of the same donor stay in one fold: three
  training studies profile several cell types per donor (see
  ``data.donor_ids``), and splitting them would put the same person, with the
  same age label, in both train and test.
* ``lso`` (leave-study-out): whole studies are assigned to folds, so every test
  sample comes from a study the model never saw (GroupKFold by DatasetID).

Both functions return one fold ID per sample, so the same assignment can be
saved, reused by every model, and checked later.

Why not ``sklearn.model_selection.GroupKFold(shuffle=True)``: it splits the
shuffled studies into folds with equal *numbers of studies*. Our studies range
from 6 to 1,024 samples, so folds would differ a lot in size. Without shuffle
it balances sizes but gives the same folds for every seed. ``group_folds``
below does both: seeded random order, balanced fold sizes.
"""

from __future__ import annotations

import numpy as np


def random_folds(n_samples: int, n_folds: int = 5, seed: int = 0) -> np.ndarray:
    """Shuffle samples and deal them into ``n_folds`` folds of (almost) equal size."""
    rng = np.random.default_rng(seed)
    folds = np.empty(n_samples, dtype=np.int64)
    folds[rng.permutation(n_samples)] = np.arange(n_samples) % n_folds
    return folds


def group_folds(groups: np.ndarray, n_folds: int = 5, seed: int = 0, max_ratio: float = 1.25,
                max_tries: int = 10_000) -> np.ndarray:
    """Assign whole groups (studies) to folds with balanced sample counts.

    Groups are visited in a seeded random order; each goes to the fold with the
    fewest samples so far. A draw is accepted when the largest fold has at most
    ``max_ratio`` times the mean fold size; otherwise the next random order is
    tried. The result is deterministic for a given seed.

    Args:
        groups: one group label per sample (e.g. DatasetID).
        n_folds: number of folds.
        seed: random seed.
        max_ratio: balance tolerance (largest fold / mean fold size).
        max_tries: give up after this many draws.

    Returns:
        Fold ID per sample; every group is in exactly one fold.
    """
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    if len(uniq) < n_folds:
        raise ValueError(f"need at least {n_folds} groups, got {len(uniq)}")
    sizes = np.bincount(inv)
    target = sizes.sum() / n_folds
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        load = np.zeros(n_folds)
        assign = np.empty(len(uniq), dtype=np.int64)
        for g in rng.permutation(len(uniq)):
            f = int(np.argmin(load))
            assign[g] = f
            load[f] += sizes[g]
        if load.max() <= max_ratio * target and load.min() > 0:
            return assign[inv]
    raise RuntimeError(f"no fold assignment within max_ratio={max_ratio} after {max_tries} tries")


def make_folds(protocol: str, studies: np.ndarray, donors: np.ndarray, n_folds: int = 5,
               seed: int = 0) -> np.ndarray:
    """Fold IDs for ``protocol`` in {'random', 'lso'}.

    Args:
        studies: DatasetID per sample (groups for leave-study-out).
        donors: donor label per sample (groups for the random protocol; most
            donors have one sample, so this is close to a plain shuffle).
    """
    if protocol == "random":
        return group_folds(donors, n_folds, seed)
    if protocol == "lso":
        return group_folds(studies, n_folds, seed)
    raise ValueError(f"unknown protocol {protocol!r}")
