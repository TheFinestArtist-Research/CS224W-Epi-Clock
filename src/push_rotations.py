"""Inner rotation rows of the GNN push (reports/plan/plan_gnn_push.md section 3, protocol_p1.md
section 8, entry F1a: "3 rotations over the existing cohort groups").

For each outer fold, the pilot deals the outer-training samples into 6 groups of whole cohorts
(``hold``, the call at train_gnn.py:639) and uses group 0 as inner validation. The push uses 3
rotations over the same groups: in rotation r, group r is the inner validation set (va) and the
other 5 groups are the inner training set (tr). Rotation 0 is the pilot's split. Groups 3-5 are
never validation.

The shared samples (ComputAgeBench training samples that are also in the Kaggle data and, with
push_shared.py --expand-donors, the other samples of their donors; the list comes from
push_shared.py) are left out of tr and va in every rotation. The groups are formed before they
are dropped, so the drop moves no sample to another group.

"Cohort" means the merged cohort label of ``data.study_groups``: studies that share people form
one cohort (44 cohorts from 46 DatasetIDs on ComputAgeBench, the ``cohort`` column of
results/splits/outer_folds.csv). It is the LSO unit, and the groups and the cross-fit
(train_gnn.py:515) keep it whole. When the drop removes a whole study of a merged cohort (all of
GSE77445 in GSE116378+GSE77445), the cohort stays with its other study's samples.

Nothing here reads methylation values or ages. The rows depend only on the fold column, the
cohort and donor labels, the seeds and the shared IDs.

The in-run ElasticNet's cross-fit (5 parts of whole cohorts of tr, ``train_gnn.prepare_fold``)
takes its parts from ``crossfit_parts`` in push runs (S0 component C4). It is the pilot's call
(``make_folds``, largest part at most 1.25 x the mean part) in every unit where that bound can
hold. With the 413-sample list (Q2), one unit cannot: at lso_s1 fold 4 rotation 2, GSE147740
alone has 1,024 of 4,075 tr rows, over 1.25 x 815 = 1,018.75. There the bound is widened just
enough for that cohort to be a part on its own (``CROSSFIT_INFEASIBLE``; PENDING Leonardo's OK).

Use (one outer fold of fold seed s)::

    tr_all, te = outer_split(folds[f"lso_s{s}"].to_numpy(), fold)
    hold = hold_groups("lso", cohorts, donors, tr_all, s, fold)
    drop = drop_mask(samples.index, shared_ids)
    for r in ROTATIONS:
        tr, va = rotation_rows(tr_all, hold, r, drop, cohorts=cohorts)
        crossfit = crossfit_parts("lso", cohorts[tr], donors[tr], s, fold)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from splits import group_folds, make_folds

N_HOLD_GROUPS = 6          # inner groups per outer fold (train_gnn.py:639)
ROTATIONS = (0, 1, 2)      # the groups used as inner validation; groups 3-5 are always in tr
MIN_TRAIN_COHORTS = 5      # the cross-fit makes 5 cohort groups (train_gnn.py:515, splits.py:56-57)

CROSSFIT_PARTS = 5         # parts of the in-run ElasticNet's cross-fit (train_gnn.prepare_fold)
CROSSFIT_MAX_RATIO = 1.25  # largest part / mean part: the default of splits.group_folds
CROSSFIT_TOL = 1e-9        # relative slack of a widened bound (float rounding only)
# What the push does when one cohort alone is larger than CROSSFIT_MAX_RATIO x the mean part, so
# that no cross-fit within the bound exists: "widen" the bound just enough for that cohort to be
# a part on its own (recommended; PENDING Leonardo's OK), or "error" (the unit cannot run).
CROSSFIT_INFEASIBLE = "widen"
# Q1 (PENDING, recommended yes): S5 refits (--outer-after-f2) leave the shared samples out of tr
# and va too, so each S5 fit is the inner rotation-0 fit. The one switch for train_gnn and
# matched_enet (``s5_drop``); both record it in their S5 config.json, and push_score stops if
# the S5 runs differ in it.
S5_DROP_SHARED = True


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


def rotation_rows(tr_all, hold, r: int, drop, cohorts) -> tuple[np.ndarray, np.ndarray]:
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
        cohorts: merged cohort label per sample, for all rows of X. tr must keep at least
            MIN_TRAIN_COHORTS cohorts, so the cross-fit can make its 5 cohort groups. It is a
            required argument, so no caller can skip this check.

    Returns:
        (tr, va): sorted row indices into X. They are disjoint, hold no shared sample, and
        together hold every outer-training row that is not shared.

    Raises:
        ValueError: for a rotation outside ROTATIONS, a ``drop`` that is not a boolean mask over
            the rows, an empty va, or fewer than MIN_TRAIN_COHORTS cohorts in tr.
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
    cohorts = np.asarray(cohorts)
    if len(cohorts) != len(drop):
        raise ValueError(f"cohorts has {len(cohorts)} entries, drop has {len(drop)}")
    n_cohorts = len(set(cohorts[tr].tolist()))
    if n_cohorts < MIN_TRAIN_COHORTS:
        raise ValueError(f"rotation {r}: tr has {n_cohorts} cohorts after the drop; "
                         f"the cross-fit needs at least {MIN_TRAIN_COHORTS}")
    return tr, va


def s5_drop(drop) -> np.ndarray:
    """The drop mask of an S5 run: ``drop`` itself, or no drop when ``S5_DROP_SHARED`` is False
    (read at call time, so one constant switches every S5 script)."""
    drop = np.asarray(drop, dtype=bool)
    return drop if S5_DROP_SHARED else np.zeros_like(drop)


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


def crossfit_max_ratio(groups, n_parts: int = CROSSFIT_PARTS, infeasible: str | None = None) -> float:
    """The balance bound (largest part / mean part) of the push's cross-fit over ``groups``.

    It is CROSSFIT_MAX_RATIO (the pilot's bound) whenever the largest group fits under it. When
    one group alone is larger than the bound allows, no assignment within it exists. Then, with
    ``infeasible`` "widen" (default: CROSSFIT_INFEASIBLE), the bound becomes that group's size
    over the mean part size (plus CROSSFIT_TOL), so the group can be a part on its own and no
    part can be larger; with "error" it raises.

    Args:
        groups: one group label per row of tr (the merged cohort for LSO).
        n_parts: number of cross-fit parts.
        infeasible: "widen" or "error"; None means CROSSFIT_INFEASIBLE.

    Returns:
        The max_ratio to pass to ``splits.group_folds``.

    Raises:
        ValueError: with "error" when the largest group is over the bound, or for another mode.
    """
    mode = CROSSFIT_INFEASIBLE if infeasible is None else infeasible
    if mode not in ("widen", "error"):
        raise ValueError(f"cross-fit mode {mode!r}: choose 'widen' or 'error'")
    labels, sizes = np.unique(np.asarray(groups), return_counts=True)
    mean = sizes.sum() / n_parts
    need = sizes.max() / mean
    if need <= CROSSFIT_MAX_RATIO:
        return CROSSFIT_MAX_RATIO
    if mode == "error":
        raise ValueError(f"no cross-fit within max_ratio {CROSSFIT_MAX_RATIO}: {labels[sizes.argmax()]} alone has "
                         f"{sizes.max()} of {sizes.sum()} rows (bound {CROSSFIT_MAX_RATIO * mean:.2f})")
    return float(need * (1.0 + CROSSFIT_TOL))


def crossfit_parts(protocol: str, cohorts_tr, donors_tr, seed: int, fold: int,
                   infeasible: str | None = None) -> np.ndarray:
    """Cross-fit part (0 to 4) of each tr row for the in-run ElasticNet of a push run.

    Where the pilot's bound can hold, this is exactly the pilot's call
    (``make_folds(protocol, cohorts_tr, donors_tr, 5, seed=3000 + 1000 * seed + fold)``,
    train_gnn.prepare_fold), so the parts are the same as in a pilot run on these rows. Where one
    group alone is over the bound, the bound is widened (``crossfit_max_ratio``); the seed and the
    search are the same.

    Args:
        protocol: "lso" (parts of whole cohorts) or "random" (whole donors), as in make_folds.
        cohorts_tr, donors_tr: cohort and donor labels of the tr rows.
        seed: the fold seed; fold: the outer fold.
        infeasible: as in ``crossfit_max_ratio``.

    Returns:
        One part ID per tr row.
    """
    if protocol not in ("lso", "random"):
        raise ValueError(f"unknown protocol {protocol!r}")
    groups = np.asarray(cohorts_tr if protocol == "lso" else donors_tr)
    ratio = crossfit_max_ratio(groups, CROSSFIT_PARTS, infeasible)
    seed_cf = 3000 + 1000 * seed + fold
    if ratio == CROSSFIT_MAX_RATIO:
        return make_folds(protocol, cohorts_tr, donors_tr, CROSSFIT_PARTS, seed=seed_cf)
    return group_folds(groups, CROSSFIT_PARTS, seed=seed_cf, max_ratio=ratio)
