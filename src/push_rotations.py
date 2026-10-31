"""Inner rotation rows of the GNN push (reports/plan/plan_gnn_push.md section 3, protocol_p1.md
section 8, entry F1a: "3 rotations over the existing cohort groups").

For each outer fold, the pilot deals the outer-training samples into 6 groups of whole cohorts
(``hold``, the call at train_gnn.py:639) and uses group 0 as inner validation. The push uses 3
rotations over the same groups: in rotation r, group r is the inner validation set (va) and the
other 5 groups are the inner training set (tr). Rotation 0 is the pilot's split. Groups 3-5 are
never validation.

The shared samples (ComputAgeBench training samples that are also in the Kaggle data; the list
comes from push_shared.py) are left out of tr and va in every rotation. The groups are formed
before they are dropped, so the drop moves no sample to another group.

"Cohort" means the merged cohort label of ``data.study_groups``: studies that share people form
one cohort (44 cohorts from 46 DatasetIDs on ComputAgeBench, the ``cohort`` column of
results/splits/outer_folds.csv). It is the LSO unit, and the groups and the cross-fit
(train_gnn.py:515) keep it whole. When the drop removes a whole study of a merged cohort (all of
GSE77445 in GSE116378+GSE77445), the cohort stays with its other study's samples.

Nothing here reads methylation values or ages. The rows depend only on the fold column, the
cohort and donor labels, the seeds and the shared IDs.

Use (one outer fold of fold seed s)::

    tr_all, te = outer_split(folds[f"lso_s{s}"].to_numpy(), fold)
    hold = hold_groups("lso", cohorts, donors, tr_all, s, fold)
    drop = drop_mask(samples.index, shared_ids)
    for r in ROTATIONS:
        tr, va = rotation_rows(tr_all, hold, r, drop, cohorts=cohorts)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from splits import make_folds

N_HOLD_GROUPS = 6          # inner groups per outer fold (train_gnn.py:639)
ROTATIONS = (0, 1, 2)      # the groups used as inner validation; groups 3-5 are always in tr
MIN_TRAIN_COHORTS = 5      # the cross-fit makes 5 cohort groups (train_gnn.py:515, splits.py:56-57)


def outer_split(fold_col, fold: int) -> tuple[np.ndarray, np.ndarray]:
    """Outer-training and outer-test rows of one outer fold, as in train_gnn.run_fold (line 638).

    Args:
        fold_col: outer fold ID per sample, in the row order of X (a column of
            results/splits/outer_folds.csv, such as ``lso_s0``).
        fold: the outer test fold.

    Returns:
        (tr_all, te): sorted row indices of the other folds and of this fold.
    """
    f = np.asarray(fold_col)
    tr_all, te = np.flatnonzero(f != fold), np.flatnonzero(f == fold)
    if len(te) == 0:
        raise ValueError(f"outer fold {fold} has no rows")
    return tr_all, te


def hold_groups(protocol: str, cohorts, donors, tr_all, seed: int, fold: int) -> np.ndarray:
    """Inner group (0 to 5) of each outer-training row: the same call as train_gnn.py:639.

    The groups are formed on all of ``tr_all``, shared samples included, so that dropping the
    shared samples later moves no sample to another group.

    Args:
        protocol: "lso" (whole cohorts per group; the push) or "random" (whole donors).
        cohorts: merged cohort label per sample (``data.study_groups``), for all rows of X.
        donors: donor label per sample (``data.donor_ids``), for all rows of X.
        tr_all: outer-training rows (``outer_split``).
        seed: the fold seed (s in lso_s{s}).
        fold: the outer test fold.

    Returns:
        The group of each row of ``tr_all``, in the same order.
    """
    tr_all = np.asarray(tr_all)
    cohorts, donors = np.asarray(cohorts)[tr_all], np.asarray(donors)[tr_all]
    return make_folds(protocol, cohorts, donors, N_HOLD_GROUPS, seed=2000 + 1000 * seed + fold)


def rotation_rows(tr_all, hold, r: int, drop, cohorts=None) -> tuple[np.ndarray, np.ndarray]:
    """Inner training and validation rows of rotation r, without the shared samples.

    va is group r and tr the other 5 groups of ``hold``; then every row with ``drop[row]`` is
    removed from both. Without a drop, rotation 0 gives the pilot's tr and va
    (train_gnn.py:639-640).

    Args:
        tr_all: outer-training rows (``outer_split``).
        hold: group of each row of ``tr_all`` (``hold_groups``).
        r: the rotation, one of ROTATIONS.
        drop: boolean mask over all rows of X (``drop_mask``); True marks a shared sample. Pass an
            all-False mask for no drop.
        cohorts: merged cohort label per sample, for all rows of X. When given, tr must keep at
            least MIN_TRAIN_COHORTS cohorts, so the cross-fit can make its 5 cohort groups.
            Sealed runs (train_gnn.py push mode, matched_enet.py) pass it.

    Returns:
        (tr, va): sorted row indices into X. They are disjoint, hold no shared sample, and
        together hold every outer-training row that is not shared.

    Raises:
        ValueError: for a rotation outside ROTATIONS, a ``drop`` that is not a boolean mask over
            the rows, an empty va, or (with ``cohorts``) fewer than MIN_TRAIN_COHORTS cohorts in
            tr.
    """
    tr_all, hold, drop = np.asarray(tr_all), np.asarray(hold), np.asarray(drop)
    if r not in ROTATIONS:
        raise ValueError(f"rotation {r} is not one of {ROTATIONS}: groups 3-5 are never validation")
    if drop.dtype != bool or drop.ndim != 1:
        raise ValueError("drop must be a 1-D boolean mask over the rows of X (see drop_mask)")
    if len(hold) != len(tr_all):
        raise ValueError(f"hold has {len(hold)} entries for {len(tr_all)} outer-training rows")
    if len(tr_all) and tr_all.max() >= len(drop):
        raise ValueError(f"drop covers {len(drop)} rows, but tr_all reaches row {tr_all.max()}")
    tr, va = tr_all[hold != r], tr_all[hold == r]
    tr, va = tr[~drop[tr]], va[~drop[va]]
    if len(va) == 0:
        raise ValueError(f"rotation {r}: no validation rows are left after the drop")
    if cohorts is not None:
        cohorts = np.asarray(cohorts)
        if len(cohorts) != len(drop):
            raise ValueError(f"cohorts has {len(cohorts)} entries, drop has {len(drop)}")
        n_cohorts = len(set(cohorts[tr].tolist()))
        if n_cohorts < MIN_TRAIN_COHORTS:
            raise ValueError(f"rotation {r}: tr has {n_cohorts} cohorts after the drop; "
                             f"the cross-fit needs at least {MIN_TRAIN_COHORTS}")
    return tr, va


def drop_mask(sample_ids, shared) -> np.ndarray:
    """True for each sample whose ID is in the shared list.

    Args:
        sample_ids: sample ID per row of X (``samples.index``, the order of outer_folds.csv).
        shared: the shared sample IDs (``push_shared.load_shared_ids``).

    Returns:
        A boolean array with one entry per row of X.

    Raises:
        ValueError: if ``shared`` is empty or holds an ID that is not a sample. Either means the
            list does not match the matrix, and shared rows could stay in tr or va.
    """
    shared = set(shared)
    if not shared:
        raise ValueError("the shared list is empty")
    ids = pd.Index(sample_ids)
    unknown = shared - set(ids)
    if unknown:
        raise ValueError(f"{len(unknown)} shared IDs are not samples of the matrix, "
                         f"e.g. {sorted(map(str, unknown))[:3]}")
    return np.asarray(ids.isin(list(shared)), dtype=bool)
