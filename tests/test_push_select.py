"""Tests for the inner selection of the GNN push before F2 (src/push_select.py; S0 component C10
and C10b, with amendments 4, 8, 11, 15 and 16 and interface point 2).

* Scores: the unit and across-fold scores equal hand values and push_io's ``inner_scores``; the
  xsel score is weighted by cohort counts.
* Gate: it passes at 0.30 and fails at 0.31, pooled and per fold unit; gate.csv holds both.
* Winners follow the tie rule (cohort-mean, then pooled MAE, then config_id) on the real arm.
* Complete configs only (amendment 8): a missing fit keeps a config out of the pooled gate and the
  shortlist, and out of the candidates and the per-unit gate of its own fold unit only.
* The frozen R* waits until every shortlisted GNN config has its 3-rep ensemble (or a failed
  fit).
* Per-unit gate (amendment 4): other fold units' predictions change neither the winner nor w of
  a fold unit, except through the go/no-go; with the pooled gate they can. Where the push goes
  but no GNN family passes at a fold unit, the fold unit has no GNN winner by default
  (``NESTED_GATE_EMPTY`` "no_winner", amendment 4 as written); "all_families" (every GNN family
  a candidate there, flagged gate_fallback) is one constant away.
* Budget (amendment 2): every nested clock type needs its planned number of configs; a stray
  config stops the selection.
* Every CSV names the MAE scale and the ElasticNet version (F1a wording).
* A failed fit and a later successful retry of the same fit (the eval batch is not part of
  config_id) count as one ok fit: the config is complete and the config counts stay equal.
* w is the grid argmin with the tie rule, and the clock and ElasticNet rows must be the same.
* sec_ configs are never selected and never merged with the G1 row whose config_id they share.
* Primary families: the parsed arch, graph kind and graph rules are checked (amendment 15).
* xsel is reported only, unless SELECTION_SCORE says otherwise (amendment 11).
* C10b: the inner graph effect of sec_ configs equals hand values, and the pick rule (the
  family's own graph and every one of its controls); a config off the family's graph (degree cap
  30) is reported, never picked.
* End to end, on runs written with push_io's InnerWriter and collected into a registry: the
  outputs, the guards on the inputs (folders, file names, columns, a stale registry, scores
  that differ from the registry, reps under another family), the --replace guard and the F2
  freeze (``--freeze``, push_io's format, only for a selection push_score can score, and only with
  the S5 --fold-models files that ``--write-fold-models s5`` writes for it); C11's reader takes
  C10's winners.csv and blend_w.csv.

All synthetic, on the CPU, in a temporary results folder (``push_io.RESULTS_DIR`` is moved), with
``git_state`` replaced. Run from the repo root::

    python -m pytest tests/test_push_select.py -q
"""

import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import push_io  # noqa: E402
import push_registry  # noqa: E402
import push_rotations  # noqa: E402
import push_select as ps  # noqa: E402

# The --fold-models tests read the files with train_gnn's reader; importing it warns once.
pytestmark = pytest.mark.filterwarnings("ignore:`torch.jit.script` is deprecated")

FAKE_GIT = {"commit": "a" * 40, "clean": True, "diff_sha256": "0" * 64}
UNITS = ps.FOLD_UNITS
ENET_MODEL = "menet@k=1000,l1_ratio=0.5,max_iter=2000,n_alphas=40"


# ---------------------------------------------------------------------------------------------
# Toy data. Each va rotation has a cohort "a" (2 rows) and a cohort "b" (3 rows). A fit with
# level L has error +(L + d) on the "a" rows and -(L - d) on the "b" rows (d = 0.1 unless set),
# so its cohort-mean MAE is L and its pooled MAE is L - d / 5. ``sign`` -1 flips the errors.


def toy_rows(s, f, r) -> pd.DataFrame:
    """The va rows of fit unit (s, f, r): cohorts c{r}a (2 rows) and c{r}b (3 rows)."""
    ids, cohorts, ages = [], [], []
    for x, n in (("a", 2), ("b", 3)):
        for i in range(n):
            ids.append(f"S{s}F{f}R{r}{x}{i}")
            cohorts.append(f"c{r}{x}")
            ages.append(20.0 + 10.0 * len(ages) + s + f)
    return pd.DataFrame({"SampleID": ids, "cohort": cohorts, "DatasetID": [f"GSE_{c}" for c in cohorts],
                         "Platform": "450K", "age": ages})


def toy_err(rows, level, d=0.1, sign=1.0) -> np.ndarray:
    """Signed errors of a fit with ``level`` (see the comment above)."""
    a = rows.cohort.str.endswith("a").to_numpy()
    return sign * np.where(a, level + d, -(level - d))


def toy_te(s, f) -> list[str]:
    """SampleIDs of the toy outer test fold (s, f)."""
    return [f"TE{s}{f}_{i}" for i in range(3)]


class Cfg:
    """One toy config arm: family, config_id, arm, model and a level function.

    ``level(s, f, r, rep)`` returns L, or (L, d) or (L, d, sign). ``reps`` and ``skip`` (fit
    units (s, f, r, rep) that failed) say which fits exist.
    """

    def __init__(self, family, cid, arm, model, arch, level, residual=False, k=1000, threshold=0.45,
                 max_degree=10, reps=(0,), skip=(), xsel=None):
        """Store the config; see the class docstring."""
        self.family, self.cid, self.arm, self.model, self.arch = family, cid, arm, model, arch
        self.level, self.residual, self.k = level, residual, k
        self.threshold, self.max_degree, self.reps, self.skip, self.xsel = threshold, max_degree, reps, set(skip), xsel

    def err(self, rows, s, f, r, rep):
        """The signed errors of one fit."""
        v = self.level(s, f, r, rep)
        v = v if isinstance(v, tuple) else (v,)
        return toy_err(rows, *v)


def const(L, d=0.1, sign=1.0, at=None):
    """A level function: L everywhere, or ``at[(s, f)]`` at some fold units."""
    at = at or {}
    return lambda s, f, r, rep: (at.get((s, f), L), d, sign)


def pure_world(cfgs, units=UNITS):
    """(pred, fits): a load_inner-like table and registry-like fit rows of the toy configs."""
    parts, fits = [], []
    for c in cfgs:
        for s, f in units:
            for r in push_rotations.ROTATIONS:
                rows = toy_rows(s, f, r)
                for rep in c.reps:
                    base = {"run_tag": "_xx_t", "family": c.family, "config_id": c.cid, "arm": c.arm,
                            "model": c.model, "arch": c.arch, "residual": c.residual, "k": c.k,
                            "threshold": c.threshold, "max_degree": c.max_degree, "fold_seed": s, "fold": f,
                            "rotation": r, "rep": rep}
                    if (s, f, r, rep) in c.skip:
                        fits.append({**base, "status": "exit_5"})
                        continue
                    pred = rows.age.to_numpy() + c.err(rows, s, f, r, rep)
                    parts.append(rows.assign(pred=pred, **{k: v for k, v in base.items()
                                                            if k not in ("threshold", "max_degree")}))
                    err = np.abs(pred - rows.age.to_numpy())
                    xsel = c.xsel(s, f, r) if c.xsel else np.nan
                    fits.append({**base, "status": "ok", "val_mae_pooled": err.mean(),
                                 "val_mae_cohort": push_io.cohort_mean_mae(err, rows.cohort),
                                 "val_mae_cohort_xsel": xsel})
    return pd.concat(parts, ignore_index=True), pd.DataFrame(fits)


def select(cfgs, units=UNITS, **kw) -> dict:
    """``push_select.selection`` on a pure toy world (the loader filters the in-memory table)."""
    P, fits = pure_world(cfgs, units)
    return ps.selection(fits, ps.cohort_errors(P), lambda keys: P[ps.in_keys(P, ps.CONFIG + ["arm"], keys)],
                        fold_units=units, **{"budget": False, **kw})


def enet(cid="e000000001", L=4.0, **kw):
    """A matched ElasticNet config (family enet, arch menet, no graph)."""
    return Cfg("enet", cid, "none", ENET_MODEL, "menet", const(L, **kw), threshold=np.nan, max_degree=np.nan)


def gnn(family, cid, L, arm="comethyl", arch="gcn", **kw):
    """A GNN config arm of G1 or G3 (or a sec_ family)."""
    suffix = "" if arm == "comethyl" else "_" + arm
    level = L if callable(L) else const(L)
    return Cfg(family, cid, arm, f"{arch}{suffix}@k=1000", arch, level, **kw)


def mlp(cid, L, **kw):
    """An MLP config (family mlp)."""
    return Cfg("mlp", cid, "none", "mlp@k=1000", "mlp", L if callable(L) else const(L), **kw)


def row(frame, **match) -> pd.Series:
    """The one row of ``frame`` that matches every column value given."""
    m = np.ones(len(frame), bool)
    for k, v in match.items():
        m &= (frame[k] == v).fillna(False).to_numpy(dtype=bool)
    assert m.sum() == 1, (match, int(m.sum()))
    return frame[m].iloc[0]


# ---------------------------------------------------------------------------------------------
# Scores


def test_constants():
    """The PENDING defaults and the fixed design of the push."""
    assert ps.NESTED_GATE == "per_unit" and ps.SELECTION_SCORE == "standard"        # recommended defaults
    assert ps.NESTED_GATE_EMPTY == "no_winner" and ps.NESTED_GATE_EMPTIES == ("all_families", "no_winner")
    assert ps.BUDGET is None and ps.push_grid.CONFIGS_PER_CLOCK == 24
    assert ps.ROTATIONS == push_rotations.ROTATIONS == (0, 1, 2)
    assert len(ps.FOLD_UNITS) == 10 and ps.FOLD_SEEDS == (0, 1)
    assert ps.W_GRID[0] == 0.0 and ps.W_GRID[-1] == 1.0 and len(ps.W_GRID) == 21 and 0.5 in ps.W_GRID
    assert ps.GATE_MARGIN == 0.30 and ps.SHORTLIST_SIZE == 3


def test_scores_equal_hand_values():
    """One fold unit with three rotations of unequal errors; then the across-fold mean."""
    errs = {0: (1.0, 2.0), 1: (3.0, 0.5), 2: (0.0, 4.0)}            # (cohort a, cohort b) |error|
    c = Cfg("mlp", "m000000001", "none", "mlp", "mlp", lambda s, f, r, rep: (0.0, 0.0),
            xsel=lambda s, f, r: {0: 1.4, 1: 2.0, 2: 3.0}[r])
    P, fits = pure_world([c], units=[(0, 0), (1, 3)])
    a = P.cohort.str.endswith("a")
    P["pred"] = P.age + np.where(a, P.rotation.map(lambda r: errs[r][0]), -P.rotation.map(lambda r: errs[r][1]))
    P.loc[P.fold_seed == 1, "pred"] += np.where(a[P.fold_seed == 1], 1.0, -1.0)   # unit (1, 3): each error + 1
    E = ps.cohort_errors(P)
    U = ps.unit_scores(E, fits)
    u0, u1 = row(U, fold_seed=0, fold=0), row(U, fold_seed=1, fold=3)
    assert u0.val_mae_cohort == pytest.approx((1 + 2 + 3 + 0.5 + 0 + 4) / 6, abs=1e-12)
    assert u0.val_mae_pooled == pytest.approx((2 * 1 + 3 * 2 + 2 * 3 + 3 * 0.5 + 0 + 3 * 4) / 15, abs=1e-12)
    assert (u0.n_rotations, u0.n_val, u0.n_cohorts, u0.complete) == (3, 15, 6, True)
    assert u0.val_mae_cohort_xsel == pytest.approx((2 * 1.4 + 2 * 2.0 + 2 * 3.0) / 6)  # 2 cohorts each
    assert u1.val_mae_cohort == pytest.approx(1.75 + 1, abs=1e-12)
    F = ps.fit_scores(E)
    f0 = row(F, fold_seed=0, fold=0, rotation=0)
    assert f0.val_mae_cohort == pytest.approx(1.5) and f0.val_mae_pooled == pytest.approx((2 + 6) / 5)
    # The same as push_io's reader on the same table.
    ref = push_io.inner_scores(P).set_index(["fold_seed", "fold"])
    for u in (u0, u1):
        assert u.val_mae_cohort == pytest.approx(ref.loc[(u.fold_seed, u.fold), "val_mae_cohort"], abs=1e-12)
        assert u.val_mae_pooled == pytest.approx(ref.loc[(u.fold_seed, u.fold), "val_mae_pooled"], abs=1e-12)
    C = ps.config_scores(U, fold_units=[(0, 0), (1, 3)])
    assert C.val_mae_cohort[0] == pytest.approx((1.75 + 2.75) / 2) and C.complete[0]
    assert C.val_mae_cohort_xsel[0] == pytest.approx(u0.val_mae_cohort_xsel)      # same xsel at both units
    # A missing rotation: the unit is incomplete, and so is the config.
    U2 = ps.unit_scores(E[~((E.fold_seed == 1) & (E.rotation == 2))], fits)
    assert not row(U2, fold_seed=1, fold=3).complete
    C2 = ps.config_scores(U2, fold_units=[(0, 0), (1, 3)])
    assert not C2.complete[0] and np.isnan(C2.val_mae_cohort[0]) and C2.n_units_complete[0] == 1
    # A rotation without xsel makes the unit's xsel NaN.
    fx = fits.assign(val_mae_cohort_xsel=np.where(fits.rotation == 2, np.nan, fits.val_mae_cohort_xsel))
    assert np.isnan(row(ps.unit_scores(E, fx), fold_seed=0, fold=0).val_mae_cohort_xsel)


def test_xsel_unit_score_weights_rotations_by_their_cohorts():
    """Rotation 0 has 3 cohorts (MAE 1, 2, 3), rotation 1 one (4), rotation 2 one (0)."""
    key = {"family": "mlp", "config_id": "m000000001", "arm": "none", "rep": 0, "fold_seed": 0, "fold": 0}
    E = pd.DataFrame([{**key, "rotation": r, "cohort": c, "err_sum": m * n, "n": n}
                      for r, c, m, n in [(0, "x", 1.0, 2), (0, "y", 2.0, 1), (0, "z", 3.0, 4), (1, "w", 4.0, 1),
                                         (2, "v", 0.0, 3)]])
    xsel = pd.DataFrame([{**key, "rotation": r, "val_mae_cohort_xsel": v} for r, v in [(0, 2.5), (1, 5.0), (2, 1.0)]])
    u = ps.unit_scores(E, xsel).iloc[0]
    assert u.val_mae_cohort == pytest.approx((1 + 2 + 3 + 4 + 0) / 5)
    assert u.val_mae_pooled == pytest.approx((2 + 2 + 12 + 4 + 0) / 11)
    assert u.val_mae_cohort_xsel == pytest.approx((3 * 2.5 + 5.0 + 1.0) / 5)
    assert (u.n_cohorts, u.n_val, u.complete) == (5, 11, True)


def test_a_cohort_in_two_rotations_stops():
    """Each cohort of a fold unit must be in one rotation only."""
    P, _ = pure_world([mlp("m000000001", 4.0)], units=[(0, 0)])
    P.loc[P.rotation == 1, "cohort"] = P.loc[P.rotation == 1, "cohort"].str.replace("c1", "c0")
    with pytest.raises(ValueError, match="more than one rotation"):
        ps.unit_scores(ps.cohort_errors(P))


# ---------------------------------------------------------------------------------------------
# Gate, winners, shortlist


@pytest.mark.parametrize("gap,passes", [(0.30, True), (0.31, False)])
def test_gate_passes_at_030_and_fails_at_031(gap, passes):
    """A GNN family 0.30 years behind the matched ElasticNet passes; 0.31 fails."""
    out = select([enet(L=4.0), gnn("G1", "a000000001", 4.0 + gap), mlp("m000000001", 4.0 + gap)])
    G = out["gate.csv"]
    g = row(G, gate="pooled", family="G1")
    assert g.gap == pytest.approx(gap) and g.margin == 0.30 and bool(g.passes) is passes
    assert g.decides == "go_no_go+shortlist"
    per = G[(G.gate == "per_unit") & (G.family == "G1")]
    assert len(per) == 10 and per.passes.tolist() == [passes] * 10 and set(per.decides) == {"nested_candidates"}
    assert row(G, gate="pooled", family="mlp").decides == "reported"
    assert out["frozen_rstar.json"]["push_go"] is passes
    W = out["winners.csv"]
    assert (W[W.clock == "gnn"].status == ("ok" if passes else "no_candidate")).all()
    assert (W[W.clock == "mlp"].status == "ok").all()                    # the MLP clock is never gated
    S = out["shortlist.csv"]
    assert set(S.family) == ({"G1", "mlp"} if passes else {"mlp"})


def test_per_unit_gate_fails_at_one_fold_unit_only():
    """Pooled gap 0.30 (passes); at (1, 4) the unit gap is 0.31: no GNN family passes there. With
    the fallback option ("all_families") every GNN family is a candidate at (1, 4), flagged
    gate_fallback; by default ("no_winner") the fold unit has no GNN winner."""
    at = {(1, 4): 4.31}
    L = 4.0 + (3.0 - 0.31) / 9                                         # the mean over 10 units is 4.30
    out = select([enet(L=4.0), gnn("G1", "a000000001", const(L, at=at))], nested_gate_empty="all_families")
    G = out["gate.csv"]
    assert bool(row(G, gate="pooled", family="G1").passes)
    per = G[(G.gate == "per_unit") & (G.family == "G1")].set_index(["fold_seed", "fold"])
    assert not per.loc[(1, 4), "passes"] and per.drop(index=(1, 4)).passes.all()
    assert per.loc[(1, 4), "gate_fallback"] and not per.drop(index=(1, 4)).gate_fallback.any()
    assert not G[G.gate == "pooled"].gate_fallback.any()
    W = out["winners.csv"].set_index(["fold_seed", "fold", "clock"])
    assert W.loc[(1, 4, "gnn"), "status"] == "ok" and W.loc[(1, 4, "gnn"), "config_id"] == "a000000001"
    assert W.loc[(1, 4, "gnn"), "gate_fallback"] and W.gate_fallback.sum() == 1
    assert W.loc[(0, 0, "gnn"), "config_id"] == "a000000001"
    assert out["frozen_rstar.json"]["gate_fallback_units"] == [[1, 4]]
    assert "gate fallback (all_families): no GNN family passed the per-unit gate at s1 f4" in "\n".join(
        ps.summary_lines(out))
    # The default ("no_winner", amendment 4 as written): no GNN candidate at (1, 4), no flag.
    nw = select([enet(L=4.0), gnn("G1", "a000000001", const(L, at=at))])
    assert nw["frozen_rstar.json"]["nested_gate_empty"] == "no_winner"
    W1 = nw["winners.csv"].set_index(["fold_seed", "fold", "clock"])
    assert W1.loc[(1, 4, "gnn"), "status"] == "no_candidate" and W1.loc[(1, 4, "gnn"), "n_candidates"] == 0
    assert not W1.gate_fallback.any() and not nw["gate.csv"].gate_fallback.any()
    assert nw["frozen_rstar.json"]["gate_fallback_units"] == []
    # With the pooled gate (the other option of amendment 4) the fold unit has its winner.
    W2 = select([enet(L=4.0), gnn("G1", "a000000001", const(L, at=at))], nested_gate="pooled")["winners.csv"]
    assert (W2[W2.clock == "gnn"].status == "ok").all() and not W2.gate_fallback.any()


def test_the_gate_fallback_takes_every_gnn_family_ungated():
    """G1 passes the pooled gate (the push goes) but fails at (0, 1); G3 fails the pooled gate
    and at (0, 1) too, but is the best GNN there: under the fallback every GNN family is a
    candidate, so G3's config wins (0, 1). Elsewhere G3 is no candidate. The MLP is never gated."""
    A = gnn("G1", "a000000001", const(4.2, at={(0, 1): 4.5}))
    C = gnn("G3", "c000000001", const(4.6, at={(0, 1): 4.35}), residual=True)
    C.model = "enet+gcn@k=1000"
    out = select([enet(L=4.0), A, C, mlp("m000000001", 5.0)], nested_gate_empty="all_families")
    G = out["gate.csv"]
    assert bool(row(G, gate="pooled", family="G1").passes) and not row(G, gate="pooled", family="G3").passes
    g01 = G[(G.gate == "per_unit") & (G.fold_seed == 0) & (G.fold == 1)].set_index("family")
    assert not g01.loc[["G1", "G3"], "passes"].any() and g01.loc[["G1", "G3"], "gate_fallback"].all()
    assert not g01.loc["mlp", "gate_fallback"]
    W = out["winners.csv"].set_index(["fold_seed", "fold", "clock"])
    assert W.loc[(0, 1, "gnn"), "config_id"] == "c000000001" and W.loc[(0, 1, "gnn"), "n_candidates"] == 2
    assert all(W.loc[(s, f, "gnn"), "config_id"] == "a000000001" for s, f in UNITS if (s, f) != (0, 1))
    assert (W.xs("mlp", level="clock").config_id == "m000000001").all()          # 5.0: far outside the gate
    assert out["frozen_rstar.json"]["gate_fallback_units"] == [[0, 1]]


def test_a_failed_fit_and_its_later_retry_count_as_one_ok_fit():
    """Interface point 3: run _xx_t stopped one fit of M2 with an eval OOM (exit_6); run
    _xx_t_eb256 refit it with half the eval batch (same config_id). The selection uses the ok
    fit: M2 is complete, it wins as in a world without the failure, and the counts stay equal."""
    world = [enet(L=4.0), gnn("G1", "a000000001", 4.2), mlp("m000000001", 4.5), mlp("m000000002", 4.4)]
    P, fits = pure_world(world)
    clean = ps.selection(fits, ps.cohort_errors(P), lambda keys: P[ps.in_keys(P, ps.CONFIG + ["arm"], keys)],
                         budget=False)
    key = (fits.config_id == "m000000002") & (fits.fold_seed == 0) & (fits.fold == 2) & (fits.rotation == 1)
    failed = fits[key].assign(status="exit_6", val_mae_cohort=np.nan, val_mae_pooled=np.nan)
    fits2 = pd.concat([fits[~key], failed, fits[key].assign(run_tag="_xx_t_eb256")], ignore_index=True)
    P2 = P.assign(run_tag=np.where((P.config_id == "m000000002") & (P.fold_seed == 0) & (P.fold == 2)
                                   & (P.rotation == 1), "_xx_t_eb256", P.run_tag))
    out = ps.selection(fits2, ps.cohort_errors(P2), lambda keys: P2[ps.in_keys(P2, ps.CONFIG + ["arm"], keys)],
                       budget=False)
    for name in ("winners.csv", "gate.csv", "shortlist.csv", "blend_w.csv", "scores_unit.csv"):
        pd.testing.assert_frame_equal(out[name].reset_index(drop=True), clean[name].reset_index(drop=True))
    assert out["frozen_rstar.json"]["complete_configs"] == clean["frozen_rstar.json"]["complete_configs"] == {
        "gnn": 1, "mlp": 2, "enet": 1}
    c2 = row(out["scores_config.csv"], config_id="m000000002", reps="0")
    assert c2.complete and (c2.n_fits_ok, c2.n_fits_failed) == (30, 0)


def test_per_unit_gate_uses_only_configs_complete_at_the_fold_unit():
    """Amendment 8 in the per-unit gate. ElasticNet E2 and G1 B have a very low score at one fold
    unit, but a missing fit there: neither counts at that fold unit. At (0, 0) G1 A (4.2) passes
    against E1 (4.0); at (1, 1) A (4.5) fails, whatever B's partial score."""
    E2 = Cfg("enet", "e000000002", "none", ENET_MODEL, "menet", const(5.0, at={(0, 0): 3.0}), threshold=np.nan,
             max_degree=np.nan, skip={(0, 0, 2, 0)})
    A = gnn("G1", "a000000001", const(4.2, at={(1, 1): 4.5}))
    B = gnn("G1", "b000000001", const(5.0, at={(1, 1): 3.9}), skip={(1, 1, 0, 0)})
    out = select([enet(L=4.0), E2, A, B], nested_gate_empty="all_families")
    G = out["gate.csv"]
    g00 = row(G, gate="per_unit", family="G1", fold_seed=0, fold=0)
    assert g00.passes and g00.enet_config_id == "e000000001" and g00.enet_score == pytest.approx(4.0)
    g11 = row(G, gate="per_unit", family="G1", fold_seed=1, fold=1)
    assert not g11.passes and g11.best_config_id == "a000000001" and g11.n_configs == 1
    W = out["winners.csv"].set_index(["fold_seed", "fold", "clock"])
    assert W.loc[(0, 0, "enet"), "config_id"] == "e000000001"
    # No family passes at (1, 1): with the fallback option, A is the one GNN candidate there.
    w11 = W.loc[(1, 1, "gnn")]
    assert w11.gate_fallback and w11.config_id == "a000000001" and w11.n_candidates == 1


def test_winners_follow_the_tie_break_rule():
    """At (0, 0) A and B tie on the cohort-mean MAE (4.0) and B has the lower pooled MAE (3.9 vs
    3.95); elsewhere they tie on both, so the lower config_id wins. The errors and ages are exact
    in binary, so the ties are exact. The control arm is never a candidate."""
    A = gnn("G1", "bbbb000002", const(4.0, d=0.25))
    B = gnn("G1", "cccc000003", lambda s, f, r, rep: (4.0, 0.5 if (s, f) == (0, 0) else 0.25))
    C = gnn("G1", "aaaa000001", 4.3)
    ctrl = gnn("G1", "aaaa000001", 3.0, arm="rewired")                   # a control arm: best, never chosen
    out = select([enet(L=4.0), A, B, C, ctrl])
    W = out["winners.csv"].set_index(["fold_seed", "fold", "clock"])
    assert W.loc[(0, 0, "gnn"), "config_id"] == "cccc000003"
    assert W.loc[(0, 0, "gnn"), "val_mae_cohort"] == 4.0 and W.loc[(0, 0, "gnn"), "val_mae_pooled"] == 3.9
    for s, f in UNITS[1:]:
        assert W.loc[(s, f, "gnn"), "config_id"] == "bbbb000002" and W.loc[(s, f, "gnn"), "n_candidates"] == 3
    assert set(out["winners.csv"].arm) == {"comethyl", "none"}
    assert list(out["winners.csv"].columns[:6]) == ["fold_seed", "fold", "clock", "config_id", "model", "k"]


def test_ranked_orders_by_score_then_pooled_then_config_id():
    """The tie rule, and NaN scores are left out."""
    f = pd.DataFrame({"val_mae_cohort": [4.0, 4.0, 4.0, 3.9, np.nan], "val_mae_pooled": [3.0, 2.9, 2.9, 5.0, 1.0],
                      "config_id": ["a", "c", "b", "z", "y"], "family": "G1"})
    assert ps.ranked(f, "val_mae_cohort").config_id.tolist() == ["z", "b", "c", "a"]


def test_a_config_needs_all_its_fits(capsys):
    """Amendment 8. M2 is the best MLP but failed one fit at (0, 2, 1): it is out of the pooled
    gate and the shortlist and is no candidate at (0, 2), but it wins every other fold unit."""
    M1 = mlp("m000000001", 4.5)
    M2 = mlp("m000000002", 4.4, skip={(0, 2, 1, 0)})
    out = select([enet(L=4.0), gnn("G1", "a000000001", 4.2), M1, M2])
    C = out["scores_config.csv"]
    c2 = row(C, config_id="m000000002", reps="0")
    assert not c2.complete and np.isnan(c2.val_mae_cohort) and c2.n_units_complete == 9
    assert (c2.n_fits_ok, c2.n_fits_failed, c2.n_fits_not_run) == (29, 1, 0)
    assert row(out["gate.csv"], gate="pooled", family="mlp").best_config_id == "m000000001"
    S = out["shortlist.csv"]
    assert S[S.family == "mlp"].config_id.tolist() == ["m000000001"]
    W = out["winners.csv"].set_index(["fold_seed", "fold", "clock"])
    assert W.loc[(0, 2, "mlp"), "config_id"] == "m000000001" and W.loc[(0, 2, "mlp"), "n_candidates"] == 1
    assert all(W.loc[(s, f, "mlp"), "config_id"] == "m000000002" for s, f in UNITS if (s, f) != (0, 2))
    assert row(out["scores_unit.csv"], config_id="m000000002", fold_seed=0, fold=2, reps="0").n_rotations == 2


def test_the_matched_enet_needs_a_complete_config():
    """Without a complete matched ElasticNet config the gate cannot be evaluated."""
    with pytest.raises(SystemExit, match="matched ElasticNet"):
        select([Cfg("enet", "e000000001", "none", ENET_MODEL, "menet", const(4.0), threshold=np.nan,
                    max_degree=np.nan, skip={(1, 1, 0, 0)}), gnn("G1", "a000000001", 4.1)])


def test_shortlist_takes_the_top_three_of_each_passing_gnn_family_and_the_mlp():
    """G1 passes (top 3), G3 fails (none), the MLP always (top 3)."""
    cfgs = [enet(L=4.0)] + [gnn("G1", f"a00000000{i}", 4.0 + 0.05 * i) for i in range(1, 6)]
    cfgs += [gnn("G3", f"b00000000{i}", 4.5 + 0.01 * i, residual=True, arch="gcn") for i in (1, 2)]
    cfgs[-2].model = cfgs[-1].model = "enet+gcn@k=1000"
    cfgs += [mlp(f"m00000000{i}", 4.9 - 0.1 * i) for i in range(1, 5)]
    out = select(cfgs)
    S = out["shortlist.csv"]
    assert S[S.family == "G1"].config_id.tolist() == ["a000000001", "a000000002", "a000000003"]
    assert S[S.family == "mlp"].config_id.tolist() == ["m000000004", "m000000003", "m000000002"]
    assert "G3" not in set(S.family)                                       # failed the pooled gate
    assert S["rank"].tolist() == [1, 2, 3, 1, 2, 3] and set(S.reps_needed) == {"1 2"}


# ---------------------------------------------------------------------------------------------
# Per-unit gate (amendment 4) and the finding-4 channel


def finding4_world(perturb: bool):
    """G1 A is best at (0, 0) and passes the pooled gate unless ``perturb`` makes it worse at every
    other fold unit; G3 C passes everywhere. Reps 0-2 for A and C, so w can be compared."""
    at = {u: 4.6 for u in UNITS if u != (0, 0)} if perturb else {}
    A = gnn("G1", "a000000001", const(4.1, at=at), reps=(0, 1, 2))
    C = gnn("G3", "c000000001", 4.2, residual=True, reps=(0, 1, 2))
    C.model = "enet+gcn@k=1000"
    return [enet(L=4.0, sign=-1.0), A, C, mlp("m000000001", 4.5)]


def test_other_fold_units_change_neither_the_winner_nor_w_under_the_per_unit_gate():
    """Finding 4: the per-unit gate closes the channel; the pooled gate leaves it open."""
    before, after = select(finding4_world(False)), select(finding4_world(True))
    assert before["frozen_rstar.json"]["push_go"] and after["frozen_rstar.json"]["push_go"]   # G3 passes
    assert bool(row(before["gate.csv"], gate="pooled", family="G1").passes)
    assert not row(after["gate.csv"], gate="pooled", family="G1").passes
    for out in (before, after):
        w = row(out["winners.csv"], fold_seed=0, fold=0, clock="gnn")
        assert w.config_id == "a000000001"
    b0 = row(before["blend_w.csv"], fold_seed=0, fold=0, blend="H_star")
    a0 = row(after["blend_w.csv"], fold_seed=0, fold=0, blend="H_star")
    assert b0.status == a0.status == "ok" and b0.w == a0.w and b0.val_mae_cohort == a0.val_mae_cohort
    # With the pooled gate, the other fold units reach (0, 0) through the gate.
    p_before = select(finding4_world(False), nested_gate="pooled")
    p_after = select(finding4_world(True), nested_gate="pooled")
    assert row(p_before["winners.csv"], fold_seed=0, fold=0, clock="gnn").config_id == "a000000001"
    assert row(p_after["winners.csv"], fold_seed=0, fold=0, clock="gnn").config_id == "c000000001"
    assert row(p_after["gate.csv"], gate="pooled", family="G1").decides == "go_no_go+shortlist+nested_candidates"


def test_a_stopped_push_has_no_gnn_candidate_even_where_a_unit_passes():
    """The pooled gate is the go/no-go: G1 fails it, so its pass at fold unit (0, 0) gives no
    winner."""
    A = gnn("G1", "a000000001", const(4.6, at={(0, 0): 4.1}))
    out = select([enet(L=4.0), A, mlp("m000000001", 4.5)])
    assert not out["frozen_rstar.json"]["push_go"] and out["frozen_rstar.json"]["status"] == "push_stopped"
    per = out["gate.csv"]
    assert bool(row(per, gate="per_unit", family="G1", fold_seed=0, fold=0).passes)
    W = out["winners.csv"]
    assert (W[W.clock == "gnn"].status == "no_candidate").all()
    assert (out["blend_w.csv"].query("blend == 'H_star'").status == "no_winner").all()


# ---------------------------------------------------------------------------------------------
# Blends


def blend_frames(c_err, e_err, units=((0, 0),)):
    """Toy clock and ElasticNet predictions: age + c_err and age + e_err on every row."""
    rows = pd.concat([toy_rows(s, f, r).assign(fold_seed=s, fold=f, rotation=r) for s, f in units
                      for r in push_rotations.ROTATIONS], ignore_index=True)
    return rows.assign(pred=rows.age + c_err), rows.assign(pred=rows.age + e_err)


def test_w_is_the_grid_argmin():
    """w is the argmin of the cohort-mean MAE of H(w) over the grid."""
    c, e = blend_frames(2.0, -1.0)                       # error of H(w) = 3w - 1: zero at w = 1/3
    curve = ps.blend_curve(c, e)
    expected = [np.abs(3 * w - 1) for w in ps.W_GRID]
    assert np.allclose(curve.val_mae_cohort, expected) and curve.w.tolist() == list(ps.W_GRID)
    assert ps.choose_w(curve).w == 0.35
    # Two cohorts with different errors: brute force over the grid with the cohort-mean MAE.
    c, e = blend_frames(np.tile([3.0, 3.0, -1.0, -1.0, -1.0], 3), np.tile([-1.0, -1.0, 2.0, 2.0, 2.0], 3))
    best = min(ps.W_GRID, key=lambda w: (abs(w * 3 - (1 - w)) + abs(-w + (1 - w) * 2)) / 2)
    assert ps.choose_w(ps.blend_curve(c, e)).w == best == 0.25
    # The mean over fold units: a second unit with the same rows gives the same w.
    c2, e2 = blend_frames(2.0, -1.0, units=((0, 0), (1, 2)))
    assert ps.choose_w(ps.blend_curve(c2, e2)).w == 0.35


def test_w_ties_go_to_the_w_closer_to_one_half_then_the_smaller_w():
    """The tie rule of w."""
    c, e = blend_frames(1.0, 1.0)                        # the same predictions: every w ties
    assert ps.choose_w(ps.blend_curve(c, e)).w == 0.5
    curve = pd.DataFrame({"w": ps.W_GRID, "val_mae_cohort": [2.0] * 21, "val_mae_pooled": 0.0})
    curve.loc[curve.w.isin([0.45, 0.55]), "val_mae_cohort"] = 1.0
    assert ps.choose_w(curve).w == 0.45
    curve.loc[curve.w == 0.55, "val_mae_cohort"] = 1.0 - 1e-12        # inside the tie tolerance
    assert ps.choose_w(curve).w == 0.45
    curve.loc[curve.w == 0.55, "val_mae_cohort"] = 0.99
    assert ps.choose_w(curve).w == 0.55


def test_blend_refuses_different_row_sets():
    """The clock and the matched ElasticNet must have the same va rows, ages and cohorts."""
    c, e = blend_frames(2.0, -1.0)
    with pytest.raises(ValueError, match="row sets differ"):
        ps.blend_curve(c, e.iloc[1:])
    e2 = e.copy()
    e2.loc[0, "SampleID"] = "OTHER"
    with pytest.raises(ValueError, match="row sets differ"):
        ps.blend_curve(c, e2)
    e3 = e.copy()
    e3.loc[0, "age"] += 1
    with pytest.raises(ValueError, match="different ages or cohorts"):
        ps.blend_curve(c, e3)


def test_blends_and_the_frozen_rstar_use_the_3rep_ensemble():
    """B is worse than A on rep 0 but better as a 3-rep ensemble: A wins the folds, B is R*.
    The MLP has no reps 1-2 yet: H_MLP needs reps."""
    A = gnn("G1", "a000000001", 4.2, reps=(0, 1, 2))
    B = gnn("G1", "b000000001", lambda s, f, r, rep: (4.3 if rep == 0 else 3.9,), reps=(0, 1, 2))
    out = select([enet(L=4.0, sign=-1.0), A, B, mlp("m000000001", 4.5)])
    fr = out["frozen_rstar.json"]
    assert fr["status"] == "ok" and fr["rstar"]["config_id"] == "b000000001"
    assert fr["rstar"]["val_mae_cohort"] == pytest.approx((4.3 + 3.9 + 3.9) / 3)
    assert fr["frozen_enet"]["config_id"] == "e000000001"
    C = out["scores_config.csv"]
    assert row(C, config_id="b000000001", reps=ps.ENSEMBLE).val_mae_cohort == pytest.approx(4.0333333333)
    assert row(C, config_id="a000000001", reps="1").complete
    assert "0+1+2" not in set(C[C.family == "enet"].reps)                # deterministic: rep 0 is its ensemble
    B_ = out["blend_w.csv"]
    h = B_[B_.blend == "H_star"]
    assert (h.status == "ok").all() and set(h.clock_config_id) == {"a000000001"}
    # Hand check of one unit: clock error +(4.2 +- 0.1), ElasticNet error -(4.0 +- 0.1).
    lo = min(ps.W_GRID, key=lambda w: (abs(w * 4.3 - (1 - w) * 4.1) + abs(-w * 4.1 + (1 - w) * 3.9)) / 2)
    assert set(h.w) == {lo} and (B_[B_.blend == "H_MLP"].status == "needs_reps").all()
    # Frozen w: B's ensemble has errors +12.4 / 3 (cohort a) and -11.8 / 3 (cohort b) everywhere.
    fw = min(ps.W_GRID, key=lambda w: (abs(w * 12.4 / 3 - (1 - w) * 4.1) + abs(-w * 11.8 / 3 + (1 - w) * 3.9)) / 2)
    assert fr["w"] == fw and fr["w_val_mae_cohort"] == pytest.approx(
        (abs(fw * 12.4 / 3 - (1 - fw) * 4.1) + abs(-fw * 11.8 / 3 + (1 - fw) * 3.9)) / 2)
    assert [c["ensemble"] for c in fr["rstar_candidates"]] == ["complete", "complete"]


def test_frozen_rstar_waits_for_every_shortlisted_config():
    """A has its reps 1-2 everywhere; B (shortlisted) has them on 9 fold units only. While B's
    last reps are still to run, R* is not chosen from A alone (needs_reps). If one of them failed
    instead, B cannot be complete (amendment 8) and R* is A."""
    A = gnn("G1", "a000000001", 4.2, reps=(0, 1, 2))
    B_pending = gnn("G1", "b000000001", 4.3, reps=(0, 1, 2))
    world = [enet(L=4.0, sign=-1.0), A, B_pending, mlp("m000000001", 4.5)]
    P, fits = pure_world(world)
    gone = (P.config_id == "b000000001") & (P.rep > 0) & (P.fold_seed == 1) & (P.fold == 4)
    P, fits = P[~gone], fits[~((fits.config_id == "b000000001") & (fits.rep > 0) & (fits.fold_seed == 1)
                               & (fits.fold == 4))]
    out = ps.selection(fits, ps.cohort_errors(P), lambda keys: P[ps.in_keys(P, ps.CONFIG + ["arm"], keys)],
                       budget=False)
    fr = out["frozen_rstar.json"]
    assert fr["status"] == "needs_reps" and fr["rstar"] is None and fr["w"] is None
    assert [(c["config_id"], c["ensemble"]) for c in fr["rstar_candidates"]] == [("a000000001", "complete"),
                                                                                 ("b000000001", "pending")]
    assert "shortlisted GNN configs by 3-rep ensemble: complete 1, pending 1" in "\n".join(ps.summary_lines(out))
    B_failed = gnn("G1", "b000000001", 4.3, reps=(0, 1, 2), skip={(1, 4, 0, 2)})
    fr = select([enet(L=4.0, sign=-1.0), A, B_failed, mlp("m000000001", 4.5)])["frozen_rstar.json"]
    assert fr["status"] == "ok" and fr["rstar"]["config_id"] == "a000000001"
    assert [c["ensemble"] for c in fr["rstar_candidates"]] == ["complete", "failed"]


# ---------------------------------------------------------------------------------------------
# Secondary configs (interface point 2, C10b) and the primary-family checks (amendment 15)


def test_sec_configs_are_never_selected_and_never_merged_with_their_g1_row():
    """sec_signed S copies G1 A, so it has A's config_id (interface point 2). Its arms are the best
    of all, including a plain comethyl reference arm with reps 0-2 like A's: nothing of S may
    reach a primary clock, and A's scores, 3-rep ensemble and R* must not change."""
    cid = "a000000001"
    A = gnn("G1", cid, 4.2, reps=(0, 1, 2))
    sec = [gnn("sec_signed", cid, 3.0, arm="signed"), gnn("sec_signed", cid, 3.5, arm="signed_rewired"),
           gnn("sec_signed", cid, 3.1, arm="comethyl", reps=(0, 1, 2))]
    base = select([enet(L=4.0), A, mlp("m000000001", 4.5)])
    out = select([enet(L=4.0), A, mlp("m000000001", 4.5)] + sec)
    C = out["scores_config.csv"]
    g1 = row(C, family="G1", config_id=cid, arm="comethyl", reps="0")
    s1 = row(C, family="sec_signed", config_id=cid, arm="comethyl", reps="0")
    assert g1.val_mae_cohort == pytest.approx(4.2) and s1.val_mae_cohort == pytest.approx(3.1)
    assert s1.clock == "secondary" and g1.clock == "gnn"
    assert row(C, family="G1", config_id=cid, arm="comethyl", reps=ps.ENSEMBLE).val_mae_cohort == pytest.approx(4.2)
    assert row(C, family="sec_signed", config_id=cid, arm="comethyl", reps=ps.ENSEMBLE).val_mae_cohort == \
        pytest.approx(3.1)
    for name in ("winners.csv", "shortlist.csv", "gate.csv", "blend_w.csv"):
        a, b = base[name], out[name]
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
    assert out["frozen_rstar.json"] == base["frozen_rstar.json"]
    assert out["frozen_rstar.json"]["rstar"]["val_mae_cohort"] == pytest.approx(4.2)
    assert not out["winners.csv"].family.fillna("").str.startswith("sec_").any()
    U = out["scores_unit.csv"]
    pd.testing.assert_frame_equal(base["scores_unit.csv"].reset_index(drop=True),
                                  U[U.family != "sec_signed"].reset_index(drop=True))


def test_primary_families_check_the_parsed_model():
    """Amendment 15: the parsed model name, not the family label, decides what is allowed."""
    def table(c):
        """config_table of one toy config (with a matched ElasticNet)."""
        _, fits = pure_world([enet(), c], units=[(0, 0)])
        return ps.config_table(fits)

    assert set(table(gnn("G1", "a000000001", 4.0)).clock) == {"enet", "gnn"}
    for bad, match in [(gnn("G1", "a000000001", 4.0, arm="signed"), "graphs"),
                       (gnn("G1", "a000000001", 4.0, arch="gat"), "archs"),
                       (gnn("G1", "a000000001", 4.0, max_degree=30), "max_degree"),
                       (gnn("G1", "a000000001", 4.0, threshold=0.8), "threshold"),
                       (gnn("G1", "a000000001", 4.0, threshold=np.nan), "threshold"),
                       (gnn("G9", "a000000001", 4.0), "unknown families")]:
        with pytest.raises(SystemExit, match=match):
            table(bad)
    lie = gnn("G1", "a000000001", 4.0)
    lie.model = "gcn_rewired@k=1000"                                       # the name says rewired
    with pytest.raises(push_io.SealedError, match="parses as"):
        table(lie)
    lie = mlp("m000000001", 4.0)
    lie.model = "enet+mlp@k=1000"                                          # residual flag disagrees
    with pytest.raises(push_io.SealedError, match="parses as"):
        table(lie)
    # A sec_ family may use other graphs and degree caps; an in-run reference model of another
    # clock (an enet in a G1 run) is "other", never a candidate; the MLP may have no graph values.
    assert table(gnn("sec_signed", "s000000001", 4.0, arm="signed", max_degree=30)).clock.tolist()[1] == "secondary"
    assert table(Cfg("G1", "x000000001", "none", "enet", "enet", const(4.0))).clock.tolist()[1] == "other"
    assert table(mlp("m000000001", 4.0, threshold=np.nan, max_degree=np.nan)).clock.tolist()[1] == "mlp"


def test_parse_model_name():
    """Model names as train_gnn and push_grid write them."""
    assert ps.parse_model_name("enet+gin_rewired@k=5000") == (True, "gin", "rewired")
    assert ps.parse_model_name("gcn_signed_er@k=1") == (False, "gcn", "signed_er")
    assert ps.parse_model_name("sage") == (False, "sage", "comethyl")
    assert ps.parse_model_name(ENET_MODEL) == (False, "menet", "none")
    assert ps.parse_model_name("enet+mlp@k=1000") == (True, "mlp", "none")
    assert ps.parse_model_name("mlp_rewired") == (False, "mlp", "rewired")


def test_secondary_graph_effect_and_pick():
    """S: signed 4.0, controls 4.3, 4.2 (4.4 at one unit), 4.5 and 4.6 -> effect 0.22. T: ageadj
    4.5, controls 4.9, 4.9 and 4.85 -> effect 0.35 (picked). U would have 0.5 but lacks a control
    fit. V would have 1.0 but never ran its empty control, and its comethyl and rewired arms
    (d 2.0) are not its family's graph: no effect for U and V."""
    s = [gnn("sec_signed", "s000000001", 4.0, arm="signed"),
         gnn("sec_signed", "s000000001", 4.3, arm="signed_rewired"),
         gnn("sec_signed", "s000000001", const(4.2, at={(1, 1): 4.4}), arm="signed_er"),
         gnn("sec_signed", "s000000001", 4.5, arm="signed_empty"),
         gnn("sec_signed", "s000000001", 4.6, arm="signed_shuffled")]
    t = [gnn("sec_ageadj", "t000000001", 4.5, arm="ageadj"),
         gnn("sec_ageadj", "t000000001", 4.9, arm="ageadj_rewired"),
         gnn("sec_ageadj", "t000000001", 4.9, arm="ageadj_er"),
         gnn("sec_ageadj", "t000000001", 4.85, arm="ageadj_empty")]
    u = [gnn("sec_ageadj", "u000000001", 4.0, arm="ageadj"),
         gnn("sec_ageadj", "u000000001", 4.5, arm="ageadj_rewired", skip={(0, 0, 0, 0)}),
         gnn("sec_ageadj", "u000000001", 4.5, arm="ageadj_er"),
         gnn("sec_ageadj", "u000000001", 4.5, arm="ageadj_empty")]
    v = [gnn("sec_ageadj", "v000000001", 4.0, arm="ageadj"),
         gnn("sec_ageadj", "v000000001", 5.0, arm="ageadj_rewired"),
         gnn("sec_ageadj", "v000000001", 5.0, arm="ageadj_er"),
         gnn("sec_ageadj", "v000000001", 3.0, arm="comethyl"),
         gnn("sec_ageadj", "v000000001", 5.0, arm="rewired")]
    out = select([enet(L=4.0), gnn("G1", "a000000001", 4.1)] + s + t + u + v)
    G = out["graph_effect_sec.csv"]
    er = row(G, config_id="s000000001", control_arm="signed_er")
    assert er.n_units == 10 and er.d_mean == pytest.approx(0.2 + 0.2 / 10)
    assert er.d_min == pytest.approx(0.2) and er.d_max == pytest.approx(0.4)
    assert er.real_arm == "signed" and er.real_score == pytest.approx(4.0)
    assert row(G, config_id="s000000001", control_arm="signed_rewired").d_mean == pytest.approx(0.3)
    assert G[G.config_id == "s000000001"].control_arm.tolist() == ["signed_rewired", "signed_er", "signed_empty",
                                                                   "signed_shuffled"]
    assert np.allclose(G[G.config_id == "s000000001"].effect, 0.22)
    assert np.allclose(G[G.config_id == "t000000001"].effect, 0.35)
    assert row(G, config_id="t000000001", control_arm="ageadj_empty").d_mean == pytest.approx(0.35)
    assert G[G.config_id == "u000000001"].effect.isna().all()
    assert row(G, config_id="u000000001", control_arm="ageadj_rewired").n_units == 9
    assert G[G.config_id == "v000000001"].effect.isna().all()
    assert set(G[G.config_id == "v000000001"].control_arm) == {"ageadj_rewired", "ageadj_er", "ageadj_empty"}
    assert row(G, config_id="v000000001", control_arm="ageadj_empty").n_units == 0
    assert set(G.real_arm) == {"signed", "ageadj"}
    assert set(G[G.picked].config_id) == {"t000000001"}
    sec = out["frozen_rstar.json"]["secondary"]
    assert sec["config_id"] == "t000000001" and sec["label"] == "chosen on inner graph effect"
    assert sec["effect"] == pytest.approx(0.35)


def test_every_score_on_the_console_says_inner():
    """The summary lines label each number as inner on its own line (a grep or a tail of the
    console loses the header line); the secondary pick says it was chosen on inner graph effect."""
    import re

    sec = [gnn("sec_signed", "s000000001", L, arm=arm) for arm, L in (
        ("signed", 4.0), ("signed_rewired", 4.3), ("signed_er", 4.2), ("signed_empty", 4.5), ("signed_shuffled", 4.6))]
    lines = ps.summary_lines(select([enet(L=4.0), gnn("G1", "a000000001", 4.1), mlp("m000000001", 4.5)] + sec))
    scored = [x for x in lines if re.search(r"\d\.\d{3}", x)]
    assert len(scored) >= 3 and all("inner" in x for x in scored), scored
    assert any(x.startswith("  pooled gate G1: best inner 4.100 vs matched ElasticNet inner 4.000 + 0.30 -> pass")
               for x in lines)
    assert lines[-1] == ("secondary pick (chosen on inner graph effect): gcn_signed@k=1000 (sec_signed), inner graph "
                         "effect +0.200")


def test_xsel_is_reported_but_does_not_choose():
    """Amendment 11: A is better on the standard score, B on xsel. The standard score chooses;
    SELECTION_SCORE = "xsel" (one constant away) would choose B."""
    A = gnn("G1", "a000000001", 4.1, xsel=lambda s, f, r: 4.6)
    B = gnn("G1", "b000000001", 4.2, xsel=lambda s, f, r: 4.3)
    E = Cfg("enet", "e000000001", "none", ENET_MODEL, "menet", const(4.0), threshold=np.nan, max_degree=np.nan,
            xsel=lambda s, f, r: 4.1)
    out = select([E, A, B])
    C = out["scores_config.csv"]
    assert row(C, config_id="a000000001", reps="0").val_mae_cohort_xsel == pytest.approx(4.6)
    assert set(out["winners.csv"].query("clock == 'gnn'").config_id) == {"a000000001"}
    G = out["gate.csv"]                                                  # the gate and the shortlist too
    assert set(G.score) == {"val_mae_cohort"} and row(G, gate="pooled", family="G1").best_score == pytest.approx(4.1)
    assert out["shortlist.csv"].config_id.tolist() == ["a000000001", "b000000001"]
    x = select([E, A, B], score="xsel")
    assert set(x["winners.csv"].query("clock == 'gnn'").config_id) == {"b000000001"}
    assert row(x["gate.csv"], gate="pooled", family="G1").best_score == pytest.approx(4.3)
    with pytest.raises(ValueError, match="SELECTION_SCORE"):
        select([E, A, B], score="median")


def test_a_degree_cap_30_config_is_reported_but_never_picked():
    """F1a: degree cap 30 is never selectable, only a labeled secondary arm. A sec_signed config
    at cap 30 (a --label-secondary run) has the largest inner graph effect but is not ranked; the
    config on the family's graph (SEC_GRAPHS: |r| >= 0.45, 10 partners) is the pick, and the
    record names its graph."""
    def arms(cid, real, gap, max_degree):
        """A sec_signed config: the real arm at ``real``, its controls gap to gap + 0.3 worse."""
        return [gnn("sec_signed", cid, real + d, arm=arm, max_degree=max_degree) for arm, d in (
            ("signed", 0.0), ("signed_rewired", gap), ("signed_er", gap + 0.1), ("signed_empty", gap + 0.2),
            ("signed_shuffled", gap + 0.3))]

    cap30 = arms("s000000030", 3.0, 1.5, 30)                            # effect 1.5 (the min over controls)
    out = select([enet(L=4.0), gnn("G1", "a000000001", 4.1)] + arms("s000000010", 4.0, 0.3, 10) + cap30)
    G = out["graph_effect_sec.csv"]
    c30, c10 = G[G.config_id == "s000000030"], G[G.config_id == "s000000010"]
    assert np.allclose(c30.effect, 1.5) and np.allclose(c10.effect, 0.3)
    assert not c30.selectable.any() and (c30.max_degree == 30).all() and c30["rank"].isna().all()
    assert c10.selectable.all() and (c10.max_degree == 10).all() and (c10.threshold == 0.45).all()
    assert set(G[G.picked].config_id) == {"s000000010"}
    sec = out["frozen_rstar.json"]["secondary"]
    assert (sec["config_id"], sec["threshold"], sec["max_degree"]) == ("s000000010", 0.45, 10)
    only30 = select([enet(L=4.0), gnn("G1", "a000000001", 4.1)] + cap30)        # alone it is still not picked
    assert not only30["graph_effect_sec.csv"].picked.any() and only30["frozen_rstar.json"]["secondary"] is None


def test_every_nested_clock_type_needs_its_planned_configs():
    """Amendment 2 (F1a's matched budget): the planned configs of each nested clock type, whatever
    their outcome, must equal the budget. A stray G1 config (a rerun with another run-level flag
    has a new config_id) or a missing MLP config stops the selection; a failed fit does not."""
    world = [enet(L=4.0), gnn("G1", "a000000001", 4.2), gnn("G1", "a000000002", 4.3), mlp("m000000001", 4.5),
             mlp("m000000002", 4.4, skip={(0, 2, 1, 0)}), enet("e000000002", L=4.1)]
    two = {"gnn": 2, "mlp": 2, "enet": 2}
    out = select(world, budget=two)
    assert out["frozen_rstar.json"]["planned_configs"] == two
    assert out["frozen_rstar.json"]["complete_configs"] == {"gnn": 2, "mlp": 1, "enet": 2}
    with pytest.raises(SystemExit, match="gnn: 3 in the registry, not 2"):
        select(world + [gnn("G1", "a000000003", 4.0)], budget=two)
    with pytest.raises(SystemExit, match="mlp: 1 in the registry, not 2"):
        select(world[:4] + world[5:], budget=two)
    with pytest.raises(SystemExit, match="gnn: 2 in the registry, not 24"):
        select(world, budget=None)                                        # the default: 24 each
    ctrl = gnn("G1", "a000000001", 4.0, arm="rewired")                     # a control arm adds no config
    assert select(world + [ctrl], budget=two)["frozen_rstar.json"]["planned_configs"] == two


def test_freeze_needs_rstar_w_and_every_winner(tmp_path):
    """F2 fixes R*, w and the per-fold winners (F1a): freeze_problems lists a pending R*, and
    every fold unit without an ok winner of each clock or an ok w of each blend."""
    out = select([enet(L=4.0, sign=-1.0), gnn("G1", "a000000001", 4.2, reps=(0, 1, 2)), mlp("m000000001", 4.5)])
    for name in ("winners.csv", "blend_w.csv"):
        out[name].to_csv(tmp_path / name, index=False)
    problems = ps.freeze_problems(out["frozen_rstar.json"], tmp_path)
    assert out["frozen_rstar.json"]["status"] == "ok" and len(problems) == 1   # H_MLP waits for the MLP's reps
    assert problems[0].startswith("blend_w.csv: no row with status ok for 10 (fold seed, fold, clock)")
    problems = ps.freeze_problems({**out["frozen_rstar.json"], "status": "needs_reps"}, tmp_path)
    assert problems[0] == "frozen_rstar.json has status 'needs_reps', not ok (no frozen R* and w)"


# ---------------------------------------------------------------------------------------------
# End to end: runs written by push_io's InnerWriter, collected into registry.csv


def a_settings(**kw):
    """Resolved settings of toy GNN config A (sec_signed S copies them, so S has A's config_id)."""
    base = {"k": 1000, "threshold": 0.45, "max_degree": 10, "lr": 1e-3, "hidden": 8, "eval_batch": 128}
    return {**base, **kw}


def write_run(tag, family, plan, stage="S2"):
    """One run folder through the C3 writer. ``plan``: dicts with model, arm, arch, residual,
    settings, level(s, f, r, rep) -> (L, d, sign), units [(s, f)], reps and skip (failed fits)."""
    out = push_io.run_dir("runs", tag)
    push_io.start_run(out, {"stage": stage, "family": family, "out_tag": tag, "resume": False},
                      resume=False, shared_sha256="abc")
    w = push_io.InnerWriter(out)
    configs = [{"model": p["model"], "arm": p["arm"], "family": p.get("family", family),
                "resolved": push_io.resolved_settings(p["settings"], arch=p["arch"], residual=p["residual"],
                                                      shared_sha256="abc"),
                "fold_units": p["units"], "rotations": [0, 1, 2], "reps": p["reps"]} for p in plan]
    ids = w.set_configs(configs)
    units = sorted({u for p in plan for u in p["units"]})
    for s, f in units:
        for r in push_rotations.ROTATIONS:
            rows = toy_rows(s, f, r)
            w.write_rows(s, f, r, rows, te_ids=toy_te(s, f))
            for cid, p in zip(ids, plan):
                if (s, f) not in p["units"]:
                    continue
                for rep in p["reps"]:
                    if (s, f, r, rep) in p.get("skip", ()):
                        w.write_fit(s, f, r, rep, cid, p["arm"], status="exit_5", info={"time_s": 1.0})
                        continue
                    pred = rows.age.to_numpy() + toy_err(rows, *p["level"](s, f, r, rep))
                    w.write_fit(s, f, r, rep, cid, p["arm"], pred=pred, info={"time_s": 1.0, "prep_s": 0.5})
    push_io.finish_run(out)
    return dict(zip([p["name"] for p in plan], ids))


def lv(L, at=None, reps=None, sign=1.0):
    """A level function for write_run: ``at`` overrides per fold unit, ``reps`` per rep."""
    at, reps = at or {}, reps or {}
    return lambda s, f, r, rep: (reps.get(rep, at.get((s, f), L)), 0.1, sign)


def build_world():
    """The toy push: S1 (enet, mlp), S2 (G1, G3), S3 (sec_signed) and S4 (reps 1-2).

    Designed outcome: G1 passes the pooled gate (A 4.265 vs ElasticNet E1 4.0), G3 fails (4.6);
    per unit, G1 fails at (1, 4) (A 4.40) so that fold unit has no GNN candidate. GNN winners: A,
    but B at (0, 3). MLP: M2 failed a fit at (0, 2, 1), so M1 wins there and M2 elsewhere; the
    shortlist has A, B and M1. B's reps 1-2 are better: B is the frozen R*. sec_signed S copies
    A (same config_id), is better than everything, and is never selected; its graph effect is
    0.25 (min over its controls).
    """
    all_units = list(UNITS)
    menet = {"k": 1000, "l1_ratio": 0.5, "max_iter": 2000, "n_alphas": 40}
    ids = {}
    ids |= write_run("_xx_s1_enet", "enet", [
        {"name": "E1", "model": ENET_MODEL, "arm": "none", "arch": "menet", "residual": False, "settings": menet,
         "level": lv(4.0, sign=-1.0), "units": all_units, "reps": [0]},
        {"name": "E2", "model": ENET_MODEL.replace("0.5", "0.9"), "arm": "none", "arch": "menet",
         "residual": False, "settings": {**menet, "l1_ratio": 0.9}, "level": lv(4.1, sign=-1.0),
         "units": all_units, "reps": [0]}], stage="S1")
    mlp_set = {"k": 1000, "threshold": 0.45, "max_degree": 10, "lr": 1e-3, "eval_batch": 128}
    ids |= write_run("_xx_s1_mlp", "mlp", [
        {"name": "M1", "model": "mlp@k=1000", "arm": "none", "arch": "mlp", "residual": False, "settings": mlp_set,
         "level": lv(4.5), "units": all_units, "reps": [0]},
        {"name": "M2", "model": "mlp@k=1000,lr=0.003", "arm": "none", "arch": "mlp", "residual": False,
         "settings": {**mlp_set, "lr": 3e-3}, "level": lv(4.45), "units": all_units, "reps": [0],
         "skip": {(0, 2, 1, 0)}}], stage="S1")
    a_level = lv(4.25, at={(1, 4): 4.40})
    b_level = lv(4.35, at={(0, 3): 4.20, (1, 4): 4.45})
    g1 = [{"name": "A", "model": "gcn@k=1000", "arm": "comethyl", "arch": "gcn", "residual": False,
           "settings": a_settings(), "level": a_level, "units": all_units, "reps": [0]}]
    g1 += [{"name": f"A_{arm}", "model": f"gcn_{arm}@k=1000", "arm": arm, "arch": "gcn", "residual": False,
            "settings": a_settings(), "level": lv(4.25 + dl), "units": all_units, "reps": [0]}
           for arm, dl in (("rewired", 0.05), ("er", 0.1), ("empty", 0.02))]
    g1 += [{"name": "B", "model": "gin@k=1000,lr=0.0003", "arm": "comethyl", "arch": "gin", "residual": False,
            "settings": a_settings(lr=3e-4), "level": b_level, "units": all_units, "reps": [0]}]
    ids |= write_run("_xx_s2_g1", "G1", g1)
    ids |= write_run("_xx_s2_g3", "G3", [
        {"name": "C", "model": "enet+gcn@k=1000", "arm": "comethyl", "arch": "gcn", "residual": True,
         "settings": a_settings(), "level": lv(4.6), "units": all_units, "reps": [0]}])
    ids |= write_run("_xx_s3_signed", "sec_signed", [
        {"name": f"S_{arm}", "model": f"gcn_{arm}@k=1000", "arm": arm, "arch": "gcn", "residual": False,
         "settings": a_settings(), "level": lv(L), "units": all_units, "reps": [0]}
        for arm, L in (("signed", 4.0), ("signed_rewired", 4.3), ("signed_er", 4.25), ("signed_empty", 4.4),
                       ("signed_shuffled", 4.5))], stage="S3")
    not02 = [u for u in all_units if u != (0, 2)]
    ids |= {k + "_s4": v for k, v in write_run("_xx_s4_reps", "G1", [
        {"name": "A", "model": "gcn@k=1000", "arm": "comethyl", "arch": "gcn", "residual": False,
         "settings": a_settings(), "level": a_level, "units": all_units, "reps": [1, 2]},
        {"name": "B", "model": "gin@k=1000,lr=0.0003", "arm": "comethyl", "arch": "gin", "residual": False,
         "settings": a_settings(lr=3e-4), "level": lv(4.35, reps={1: 3.95, 2: 3.95}), "units": all_units,
         "reps": [1, 2]},
        {"name": "M1", "family": "mlp", "model": "mlp@k=1000", "arm": "none", "arch": "mlp", "residual": False,
         "settings": mlp_set, "level": lv(4.5), "units": all_units, "reps": [1, 2]},
        {"name": "M2", "family": "mlp", "model": "mlp@k=1000,lr=0.003", "arm": "none", "arch": "mlp",
         "residual": False, "settings": {**mlp_set, "lr": 3e-3}, "level": lv(4.45), "units": not02,
         "reps": [1, 2]}], stage="S4").items()}
    push_registry.write_registry(push_registry.collect())
    return ids


TOY_BUDGET = {"gnn": 3, "mlp": 2, "enet": 2}      # the planned configs of build_world (A, B, C; M1, M2; E1, E2)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The toy push written once per module (fsync is skipped while writing, for speed)."""
    root = tmp_path_factory.mktemp("world")
    mp = pytest.MonkeyPatch()
    mp.setattr(push_io, "RESULTS_DIR", root / "results")
    mp.setattr(push_io, "git_state", lambda repo=None: dict(FAKE_GIT))
    fast = pytest.MonkeyPatch()
    fast.setattr(push_io.os, "fsync", lambda fd: None)
    try:
        ids = build_world()
    finally:
        fast.undo()
    yield root, ids
    mp.undo()


@pytest.fixture
def push(world, tmp_path, monkeypatch):
    """A fresh copy of the toy push for one test; returns (dev_lk_push root, config ids)."""
    root, ids = world
    shutil.copytree(root / "results", tmp_path / "results")
    monkeypatch.setattr(push_io, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(push_io, "git_state", lambda repo=None: dict(FAKE_GIT))
    monkeypatch.setattr(ps, "BUDGET", dict(TOY_BUDGET))
    monkeypatch.setattr(ps, "NESTED_GATE_EMPTY", "all_families")       # the toy push uses the fallback option
    return tmp_path / "results" / "dev_lk_push", ids


def test_end_to_end_selection(push, capsys):
    """The designed outcome of the toy push (see build_world), through the CLI."""
    root, ids = push
    assert ids["A"] == ids["S_signed"] == ids["A_s4"]                     # interface point 2
    ps.main([])
    printed = capsys.readouterr().out
    out = root / "selection"
    assert sorted(p.name for p in out.iterdir()) == sorted(ps.OUTPUTS)
    assert "test" not in printed.replace(str(out), "<out>").lower() and "push: go" in printed
    assert printed.splitlines()[0].startswith("inner selection: standard inner cohort-mean MAE (years)")
    read = {n: pd.read_csv(out / n, dtype={"config_id": str, "best_config_id": str, "enet_config_id": str,
                                            "clock_config_id": str})
            for n in ps.OUTPUTS if n.endswith(".csv")}
    for name, frame in read.items():
        push_io.check_columns(frame.columns)
        assert "\r" not in (out / name).read_text()

    G = read["gate.csv"]
    g1 = row(G, gate="pooled", family="G1")
    assert g1.passes and g1.best_config_id == ids["A"] and g1.best_score == pytest.approx(4.265)
    assert g1.enet_config_id == ids["E1"] and g1.enet_score == pytest.approx(4.0)
    assert not row(G, gate="pooled", family="G3").passes and not row(G, gate="pooled", family="mlp").passes
    per = G[(G.gate == "per_unit") & (G.family == "G1")]
    assert per[~per.passes][["fold_seed", "fold"]].values.tolist() == [[1, 4]]
    assert not G[(G.gate == "per_unit") & (G.family == "G3")].passes.any()

    W = read["winners.csv"].set_index(["fold_seed", "fold", "clock"])
    for s, f in UNITS:
        want = ids["B"] if (s, f) == (0, 3) else ids["A"]                    # (1, 4): by the gate fallback
        assert W.loc[(s, f, "gnn"), "config_id"] == want
        assert W.loc[(s, f, "mlp"), "config_id"] == (ids["M1"] if (s, f) == (0, 2) else ids["M2"])
        assert W.loc[(s, f, "enet"), "config_id"] == ids["E1"]
    assert (W.status == "ok").all() and W.loc[(1, 4, "gnn"), "n_candidates"] == 3     # A, B and G3's C
    assert W.gate_fallback.tolist() == [(s, f, c) == (1, 4, "gnn") for s, f, c in W.index]
    assert set(W.family.dropna()) == {"G1", "mlp", "enet"}

    S = read["shortlist.csv"]
    assert S[["family", "config_id"]].values.tolist() == [["G1", ids["A"]], ["G1", ids["B"]], ["mlp", ids["M1"]]]

    C = read["scores_config.csv"]
    assert row(C, family="G1", config_id=ids["A"], arm="comethyl", reps="0").val_mae_cohort == pytest.approx(4.265)
    assert row(C, family="sec_signed", config_id=ids["A"], arm="signed", reps="0").val_mae_cohort == \
        pytest.approx(4.0)
    assert row(C, family="G1", config_id=ids["B"], arm="comethyl", reps="0+1+2").val_mae_cohort == \
        pytest.approx(4.35 - 0.4 * 2 / 3 + (-0.15 + 0.10) / 3 / 10, abs=1e-6)
    m2 = row(C, config_id=ids["M2"], reps="0")
    assert not m2.complete and m2.n_fits_failed == 1

    B = read["blend_w.csv"]
    assert set(B.status) == {"ok"}

    def best_w(L):
        """The grid argmin for a clock of level L against E1 (sign -1, level 4.0)."""
        return min(ps.W_GRID, key=lambda w: (abs(w * (L + 0.1) - (1 - w) * 4.1)
                                             + abs(-w * (L - 0.1) + (1 - w) * 3.9)) / 2)

    assert row(B, fold_seed=0, fold=0, blend="H_star").w == best_w(4.25)
    assert row(B, fold_seed=0, fold=3, blend="H_star").w == best_w((4.20 + 3.95 + 3.95) / 3)
    assert row(B, fold_seed=0, fold=0, blend="H_MLP").w == best_w(4.45)

    fr = json.loads((out / "frozen_rstar.json").read_text())
    assert fr["status"] == "ok" and fr["push_go"] and fr["nested_gate"] == "per_unit"
    assert fr["nested_gate_empty"] == "all_families" and fr["gate_fallback_units"] == [[1, 4]]
    assert fr["rstar"]["config_id"] == ids["B"] and fr["rstar"]["family"] == "G1" and not fr["rstar"]["anchored"]
    assert fr["frozen_enet"]["config_id"] == ids["E1"] and fr["passing_families_pooled"] == ["G1"]
    assert fr["complete_configs"] == {"gnn": 3, "mlp": 1, "enet": 2}           # M2 has a failed fit
    assert fr["planned_configs"] == TOY_BUDGET
    for name, frame in read.items():                                            # F1a wording, every CSV
        assert (frame.mae_scale == ps.MAE_SCALE).all() and frame.enet_version.notna().all(), name
    assert (G.enet_version == ps.ENET_VERSION + ", config " + G.enet_config_id).all()
    assert set(W.loc[W.index.get_level_values("clock") != "enet", "enet_version"]) == {ps.NO_ENET}
    assert set(W.xs("enet", level="clock").enet_version) == {f"{ps.ENET_VERSION}, config {ids['E1']}"}
    assert (read["blend_w.csv"].enet_version == ps.ENET_VERSION + ", config " + read["blend_w.csv"].enet_config_id).all()
    assert set(read["graph_effect_sec.csv"].enet_version) == {ps.NO_ENET}
    assert "complete configs per clock: gnn 3, mlp 1, enet 2" in printed
    assert fr["secondary"]["family"] == "sec_signed" and fr["secondary"]["effect"] == pytest.approx(0.25)
    assert fr["inputs"]["runs"] == ["_xx_s1_enet", "_xx_s1_mlp", "_xx_s2_g1", "_xx_s2_g3", "_xx_s3_signed",
                                    "_xx_s4_reps"]
    assert fr["outputs"]["winners.csv"] == ps._sha256((out / "winners.csv").read_bytes())
    E = read["graph_effect_sec.csv"]
    assert set(E.control_arm) == {"signed_rewired", "signed_er", "signed_empty", "signed_shuffled"}
    assert E.picked.all() and (E.n_units == 10).all()
    # The secondary family never reaches a primary clock, though it shares A's config_id.
    for name in ("winners.csv", "shortlist.csv"):
        assert not read[name].family.fillna("").str.startswith("sec_").any()

    # C11 reads C10's files as they are: a winner of every clock and a w of every blend at every
    # fold unit, with the clock labels gnn, mlp and enet and the fallback flag.
    import push_score

    winners, blend = push_score.read_selection()
    assert sorted(winners) == sorted((s, f, c) for s, f in UNITS for c in ("gnn", "mlp", "enet"))
    assert sorted(blend) == sorted((s, f, c) for s, f in UNITS for c in push_score.BLEND_CLOCKS)
    assert [k for k, w in winners.items() if w["gate_fallback"]] == [(1, 4, "gnn")]
    assert winners[(0, 3, "gnn")]["config_id"] == ids["B"] and blend[(0, 0, "mlp")] == row(
        B, fold_seed=0, fold=0, blend="H_MLP").w


def test_rerun_is_identical_and_a_changed_selection_needs_replace(push, monkeypatch):
    """A rerun writes the same bytes; a change of the winners needs --replace; F2 freezes all."""
    root, ids = push
    ps.main([])
    out = root / "selection"
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    ps.main([])
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first
    monkeypatch.setattr(ps, "NESTED_GATE_EMPTY", "no_winner")            # (1, 4) loses its GNN winner
    with pytest.raises(SystemExit, match="winners.csv"):
        ps.main([])
    assert (out / "winners.csv").read_bytes() == first["winners.csv"]   # nothing written
    ps.main(["--replace"])
    W = pd.read_csv(out / "winners.csv", dtype={"config_id": str})
    assert row(W, fold_seed=1, fold=4, clock="gnn").status == "no_candidate"
    push_io.freeze_path().write_text("{}\n")
    with pytest.raises(SystemExit, match="frozen at F2"):
        ps.main(["--replace"])


def test_freeze_writes_push_ios_format_once(push, monkeypatch, capsys):
    """--freeze (F2) writes freeze_F2.json with push_io's writer for the selection as written: the
    commit, the sha256 of the registry, the selection files and the S5 --fold-models files, and
    the frozen R* and w. It needs a clean tree and an unchanged selection, and runs once."""
    root, ids = push
    ps.main([])
    out = root / "selection"
    s5 = out / "s5_gnn.csv"
    s5.write_text("fold_seed,fold,model,config_id\n0,0,gcn@k=1000," + ids["A"] + "\n")
    with pytest.raises(SystemExit):
        ps.main(["--fold-models", str(s5)])                               # only with --freeze
    monkeypatch.setattr(push_io, "git_state", lambda repo=None: {**FAKE_GIT, "clean": False})
    with pytest.raises(SystemExit, match="uncommitted changes"):
        ps.main(["--freeze"])
    monkeypatch.setattr(push_io, "git_state", lambda repo=None: dict(FAKE_GIT))
    blend = (out / "blend_w.csv").read_bytes()
    (out / "blend_w.csv").write_bytes(blend + b"\n")
    with pytest.raises(SystemExit, match="blend_w.csv.*changed after this script wrote them"):
        ps.main(["--freeze"])
    (out / "blend_w.csv").write_bytes(blend)
    monkeypatch.setattr(ps, "NESTED_GATE_EMPTY", "no_winner")            # (1, 4) loses its GNN winner and H*
    ps.main(["--replace"])
    with pytest.raises(SystemExit, match=r"cannot be scored yet: winners.csv: no row with status ok for 1 .*"
                                         r"\(1, 4, 'gnn'\).*blend_w.csv: no row with status ok for 1"):
        ps.main(["--freeze", "--fold-models", str(s5)])
    assert not push_io.freeze_path().exists()
    monkeypatch.setattr(ps, "NESTED_GATE_EMPTY", "all_families")
    ps.main(["--replace"])
    with pytest.raises(SystemExit, match=r"missing \['fold_models_s5_g1.csv', 'fold_models_s5_mlp.csv', "
                                         r"'fold_models_s5_rstar.csv'\]; other files \[.*s5_gnn.csv'\]"):
        ps.main(["--freeze", "--fold-models", str(s5)])                   # a hand-made file
    assert not push_io.freeze_path().exists()
    ps.main(["--write-fold-models", "s5"])
    files = sorted(out.glob("fold_models_s5_*.csv"))
    ps.main(["--freeze", "--fold-models", *map(str, files)])
    assert "commit it before S5" in capsys.readouterr().out
    doc = push_io.read_freeze()
    fr = json.loads((out / "frozen_rstar.json").read_text())
    assert doc["commit"] == FAKE_GIT["commit"] and doc["fold_models"] == ["selection/winners.csv"] + [
        f"selection/{p.name}" for p in files]
    assert doc["frozen_rstar"] == fr["rstar"] and doc["frozen_w"] == fr["w"] and doc["runs"] == fr["inputs"]["runs"]
    assert doc["sha256"]["selection/winners.csv"] == fr["outputs"]["winners.csv"]
    assert doc["sha256"]["registry.csv"] == fr["inputs"]["registry_sha256"]
    with pytest.raises(SystemExit, match="F2 happens once"):
        ps.main(["--freeze"])
    with pytest.raises(SystemExit, match="frozen at F2"):
        ps.main([])


# ---------------------------------------------------------------------------------------------
# The --fold-models files of S4 and S5 (--write-fold-models)


def read_fold_models(path: Path) -> pd.DataFrame:
    """A --fold-models file through train_gnn's own reader, checked against the run's parser:
    every model name parses (``model_args``), and its graph kind is the row's arm."""
    import train_gnn

    F = train_gnn.read_fold_models(path)
    assert list(F.columns) == ps.FOLD_MODEL_COLUMNS and F.config_id.map(type).eq(str).all()
    args = train_gnn.build_parser().parse_args([])
    for m, arm in zip(F.model, F.arm):
        train_gnn.model_args(m, args)
        assert (train_gnn.parse_model(m)[2] or "none") == arm, m
    assert "\r" not in path.read_text()
    return F


def models_at(F: pd.DataFrame, s: int, f: int) -> list[str]:
    """The model names of the rows of fold unit (s, f), in file order."""
    return F.model[(F.fold_seed == s) & (F.fold == f)].tolist()


def test_s4_fold_models_hold_the_winners_and_the_shortlist(push, capsys):
    """S4: reps 1-2 of the real arm of each GNN and MLP per-fold winner on its own fold unit and of
    each shortlisted config on every fold unit, one row per (fold unit, config): G1 (A wins but B
    at (0, 3); A and B are shortlisted) and mlp (M2 wins but M1 at (0, 2); M1 is shortlisted). No
    matched ElasticNet rows (deterministic)."""
    root, ids = push
    ps.main([])
    capsys.readouterr()
    ps.main(["--write-fold-models", "s4"])
    printed = capsys.readouterr().out
    sel = root / "selection"
    assert sorted(p.name for p in sel.glob("fold_models_*")) == ["fold_models_s4_g1.csv", "fold_models_s4_mlp.csv"]
    G = read_fold_models(sel / "fold_models_s4_g1.csv")
    M = read_fold_models(sel / "fold_models_s4_mlp.csv")
    a, b = "gcn@k=1000", "gin@k=1000,lr=0.0003"
    m1, m2 = "mlp@k=1000", "mlp@k=1000,lr=0.003"
    assert len(G) == 20 and set(G.family) == {"G1"} and set(G.clock) == {"gnn"} and set(G.arm) == {"comethyl"}
    assert len(M) == 19 and set(M.family) == {"mlp"} and set(M.clock) == {"mlp"} and set(M.arm) == {"none"}
    for s, f in UNITS:
        win_g, win_m = (b, a) if (s, f) == (0, 3) else (a, b), m1 if (s, f) == (0, 2) else m2
        assert models_at(G, s, f) == list(win_g)                            # the winner first
        assert models_at(M, s, f) == ([m1] if (s, f) == (0, 2) else [m2, m1])
        roles = dict(zip(G.model[(G.fold_seed == s) & (G.fold == f)], G.role[(G.fold_seed == s) & (G.fold == f)]))
        assert roles == {win_g[0]: "winner+shortlist", win_g[1]: "shortlist"}
        assert row(M, fold_seed=s, fold=f, model=win_m).role == ("winner+shortlist" if win_m == m1 else "winner")
    assert dict(zip(G.model, G.config_id)) == {a: ids["A"], b: ids["B"]}
    assert dict(zip(M.model, M.config_id)) == {m1: ids["M1"], m2: ids["M2"]}
    assert "--val-only --stage S4 --family G1 --seeds 0 1 --folds 0 1 2 3 4 --rotations 0 1 2 --reps 1 2" in printed
    assert "test" not in printed.replace(str(sel), "<sel>").lower() and "mae" not in printed.lower()


def test_s5_fold_models_hold_every_arm_the_mlp_winners_and_the_frozen_rstar(push, capsys):
    """S5: each GNN winner with its four arms (real first, push_grid.arm_models, the winner's
    config_id on every arm), each MLP winner, and the frozen R* (B) with its four arms on lso_s0-s9;
    then --freeze takes the printed paths."""
    import push_grid

    root, ids = push
    ps.main([])
    capsys.readouterr()
    ps.main(["--write-fold-models", "s5"])
    printed = capsys.readouterr().out
    sel = root / "selection"
    names = ["fold_models_s5_g1.csv", "fold_models_s5_mlp.csv", "fold_models_s5_rstar.csv"]
    assert sorted(p.name for p in sel.glob("fold_models_*")) == names
    G, M, R = (read_fold_models(sel / n) for n in names)
    W = pd.read_csv(sel / "winners.csv", dtype={"config_id": str, "model": str})
    arms = list(push_grid.ARMS["comethyl"])
    assert arms == ["comethyl", "rewired", "er", "empty"] and len(G) == 40 and set(G.role) == {"winner"}
    for s, f in UNITS:
        w = row(W, fold_seed=s, fold=f, clock="gnn")
        here = G[(G.fold_seed == s) & (G.fold == f)]
        arch, _, rest = w.model.partition("@")
        assert here.model.tolist() == [w.model] + [f"{arch}_{a}@{rest}" for a in arms[1:]]
        assert here.arm.tolist() == arms and set(here.config_id) == {w.config_id} and set(here.family) == {"G1"}
        assert models_at(M, s, f) == [row(W, fold_seed=s, fold=f, clock="mlp").model]
    assert M.arm.eq("none").all() and len(M) == 10 and M.config_id.tolist() == [
        row(W, fold_seed=s, fold=f, clock="mlp").config_id for s, f in UNITS]
    cfg = push_grid.Config("G1", "gin", False, "comethyl", {"k": 1000, "lr": 3e-4})
    assert models_at(G, 0, 3) == push_grid.arm_models(cfg)
    assert len(R) == 10 * 5 * 4 and set(R.config_id) == {ids["B"]} and set(R.role) == {"frozen_rstar"}
    assert sorted(set(zip(R.fold_seed, R.fold))) == [(s, f) for s in range(10) for f in range(5)]
    assert models_at(R, 7, 2) == push_grid.arm_models(cfg) and set(R.family) == {"G1"}
    assert "--outer-after-f2 --family G1 --seeds 0 1 2 3 4 5 6 7 8 9 --folds 0 1 2 3 4 --reps 0 1 2" in printed
    assert "matched_enet.py --outer-after-f2 --fold-seeds 0 1 --folds 0 1 2 3 4" in printed
    command = printed.splitlines()[-1].strip().split(" ")
    assert command[:4] == ["python", "src/push_select.py", "--freeze", "--fold-models"]
    ps.main(command[2:])
    doc = push_io.read_freeze()
    assert doc["fold_models"] == ["selection/winners.csv"] + [f"selection/{n}" for n in names]
    assert doc["frozen_rstar"]["config_id"] == ids["B"]


def test_fold_models_refusals(push, monkeypatch):
    """Both stages need the selection as this script wrote it from the current registry.csv and
    stop after F2; S5 stops when --freeze would refuse the selection (here (1, 4) has no GNN
    winner), and writes nothing then. The arms come only from a GNN model in push_grid's form."""
    root, ids = push
    sel = root / "selection"
    with pytest.raises(SystemExit, match="run python src/push_select.py first"):
        ps.main(["--write-fold-models", "s4"])
    ps.main([])
    with pytest.raises(SystemExit):
        ps.main(["--write-fold-models", "s5", "--freeze"])               # two steps
    blend = (sel / "blend_w.csv").read_bytes()
    (sel / "blend_w.csv").write_bytes(blend + b"\n")
    with pytest.raises(SystemExit, match="blend_w.csv.*changed after this script wrote them"):
        ps.main(["--write-fold-models", "s4"])
    (sel / "blend_w.csv").write_bytes(blend)
    reg = push_io.registry_path()
    text = reg.read_bytes()
    reg.write_bytes(text + text.splitlines(keepends=True)[-1])
    with pytest.raises(SystemExit, match="another registry.csv"):
        ps.main(["--write-fold-models", "s5"])
    reg.write_bytes(text)
    monkeypatch.setattr(ps, "NESTED_GATE_EMPTY", "no_winner")            # (1, 4) loses its GNN winner and H*
    ps.main(["--replace"])
    with pytest.raises(SystemExit, match=r"--freeze would refuse this selection: winners.csv: no row with status "
                                         r"ok for 1 .*\(1, 4, 'gnn'\)"):
        ps.main(["--write-fold-models", "s5"])
    assert not list(sel.glob("fold_models_*"))
    W = pd.read_csv(sel / "winners.csv", dtype={"config_id": str, "model": str, "family": str, "clock": str,
                                                 "status": str})
    with pytest.raises(SystemExit, match="no gnn winner at fold seed 1 fold 4"):
        ps.s5_fold_models(W, None)
    ps.main(["--write-fold-models", "s4"])                               # S4 needs no complete selection
    G = read_fold_models(sel / "fold_models_s4_g1.csv")
    assert set(G.role[(G.fold_seed == 1) & (G.fold == 4)]) == {"shortlist"}
    push_io.freeze_path().write_text("{}\n")
    for stage in ("s4", "s5"):
        with pytest.raises(SystemExit, match="frozen at F2"):
            ps.main(["--write-fold-models", stage])
    # Arms only from the real arm of a GNN config written as push_grid writes it.
    assert ps.gnn_arm_models("enet+sage@k=2000,res_lr=0.0003", "G3")[1] == "enet+sage_rewired@k=2000,res_lr=0.0003"
    for model, why in (("gcn@k=1000,lr=0.001", "push_grid writes this config as gcn@k=1000"),
                       ("gcn_rewired@k=1000", "not the real arm"), ("mlp@k=1000", "not the real arm"),
                       ("gcn@k=1000,eval_batch=64", "settings cannot be read")):
        with pytest.raises(SystemExit, match=why):
            ps.gnn_arm_models(model, "G1")
    two = [ps._fold_model_row(0, 0, "mlp", "mlp", cid, "mlp@k=1000", "winner") for cid in ("m1", "m2")]
    with pytest.raises(SystemExit, match="one model, two configs"):
        ps._fold_model_tables(two)


def test_fold_models_are_written_atomically_and_not_overwritten(push, monkeypatch):
    """A rerun writes the same bytes; a file with other content, or an earlier file of the stage
    that would not be written again, stops the writing (nothing written) unless --replace, which
    removes that earlier file. Every file goes through push_io's atomic writer."""
    root, _ = push
    sel = root / "selection"
    ps.main([])
    written = []
    atomic = push_io.atomic_write

    def spy(path, data):
        """Record the path, then write as push_io does."""
        written.append(Path(path).name)
        atomic(path, data)

    monkeypatch.setattr(push_io, "atomic_write", spy)
    ps.main(["--write-fold-models", "s4"])
    assert sorted(written) == ["fold_models_s4_g1.csv", "fold_models_s4_mlp.csv"]
    first = {p.name: p.read_bytes() for p in sel.glob("fold_models_*")}
    ps.main(["--write-fold-models", "s4"])
    assert {p.name: p.read_bytes() for p in sel.glob("fold_models_*")} == first
    g1 = sel / "fold_models_s4_g1.csv"
    g1.write_bytes(first[g1.name].replace(b"shortlist\n", b"winner\n", 1))
    stale = sel / "fold_models_s4_g3.csv"
    stale.write_bytes(first[g1.name])
    written.clear()
    with pytest.raises(SystemExit, match=r"\['fold_models_s4_g1.csv'\] would change and \['fold_models_s4_g3.csv'\] "
                                         r"would be left out"):
        ps.main(["--write-fold-models", "s4"])
    assert not written and stale.exists() and g1.read_bytes() != first[g1.name]
    ps.main(["--write-fold-models", "s4", "--replace"])
    assert {p.name: p.read_bytes() for p in sel.glob("fold_models_*")} == first      # g3 removed, g1 restored
    ps.main(["--write-fold-models", "s5"])                               # the other stage's files stay
    assert sorted(p.name for p in sel.glob("fold_models_s4_*")) == sorted(first)


def test_freeze_takes_only_the_s5_fold_models_of_this_selection(push):
    """F2 happens once and an S5 run takes only a file frozen at F2, so --freeze takes exactly the
    files that --write-fold-models s5 writes for the current selection: none missing (an S5 run of
    a family or of the frozen R* could never follow), none stale (written before the selection
    changed), no other file (an S4 file); winners.csv may be named too. A refusal writes nothing."""
    root, _ = push
    sel = root / "selection"
    ps.main([])
    ps.main(["--write-fold-models", "s4"])
    ps.main(["--write-fold-models", "s5"])
    s5 = [sel / f"fold_models_s5_{k}.csv" for k in ("g1", "mlp", "rstar")]
    s4 = sel / "fold_models_s4_g1.csv"
    assert all(p.exists() for p in s5 + [s4])
    for given, why in (([], r"missing \['fold_models_s5_g1.csv', 'fold_models_s5_mlp.csv', "
                            r"'fold_models_s5_rstar.csv'\]"),
                       (s5[:2], r"missing \['fold_models_s5_rstar.csv'\]$"),
                       (s5 + [s4], r"other files \[.*fold_models_s4_g1.csv'\]$")):
        with pytest.raises(SystemExit, match=why):
            ps.main(["--freeze"] + (["--fold-models", *map(str, given)] if given else []))
    mlp = s5[1].read_bytes()
    s5[1].write_bytes(b"".join(mlp.splitlines(keepends=True)[:-1]))       # as before a change of the winners
    with pytest.raises(SystemExit, match=r"\['fold_models_s5_mlp.csv'\] differ from the files of this selection"):
        ps.main(["--freeze", "--fold-models", *map(str, s5)])
    assert not push_io.freeze_path().exists()
    s5[1].write_bytes(mlp)
    ps.main(["--freeze", "--fold-models", str(sel / "winners.csv"), *map(str, s5)])
    assert push_io.read_freeze()["fold_models"] == ["selection/winners.csv"] + [f"selection/{p.name}" for p in s5]


def test_input_guards(push, tmp_path):
    """Run folders: only under runs/, only sealed files, no test-like column, same va rows."""
    root, _ = push
    g1 = root / "runs" / "xx_s2_g1"
    assert ps.check_run_folder(g1) == g1
    with pytest.raises(SystemExit, match="outside"):
        ps.check_run_folder(tmp_path / "elsewhere" / "xx_t")
    (root / "outer" / "xx_t").mkdir(parents=True)
    with pytest.raises(SystemExit, match="kind outer"):
        ps.check_run_folder(root / "outer" / "xx_t")
    for name in ("predictions.csv.gz", "predictions_partial.csv.gz", "outer_s0_f0.csv.gz"):
        p = g1 / name
        p.write_bytes(gzip.compress(b"SampleID,pred\n"))
        with pytest.raises(push_io.SealedError, match="outer-test predictions"):
            ps.main([])
        p.unlink()
    (g1 / "notes.txt").write_text("x\n")
    with pytest.raises(push_io.SealedError, match="sealed format"):
        ps.check_run_folder(g1)
    (g1 / "notes.txt").unlink()
    (g1 / ".inner_fits.csv.123.tmp").write_text("half")                  # a killed write: ignored
    assert ps.check_run_folder(g1) == g1
    unit = g1 / "inner" / "s0_f0_r0.csv.gz"
    text = gzip.decompress(unit.read_bytes()).decode()
    for col in ("mae_te", "test_mae", "outer_pred"):
        lines = text.splitlines()
        unit.write_bytes(gzip.compress(("\n".join([lines[0] + "," + col] + [x + ",1" for x in lines[1:]]) + "\n")
                                       .encode()))
        with pytest.raises(push_io.SealedError, match="column"):
            ps.check_run_folder(g1)
    unit.write_bytes(gzip.compress(text.encode()))
    ps.check_run_folder(g1)
    # Two runs with different va rows for one unit (an age changed in the MLP run's rows file).
    rows = root / "runs" / "xx_s1_mlp" / "rows" / "s0_f0_r0.csv"
    R = pd.read_csv(rows, dtype=str)
    R.loc[0, "age"] = "99.0"
    rows.write_text(R.to_csv(index=False, lineterminator="\n"))
    with pytest.raises(push_io.SealedError, match="va rows differ between runs"):
        ps.main([])


def test_registry_guards(push):
    """registry.csv: no test-like column, not stale, no unknown kind, and it must exist."""
    root, _ = push
    reg = push_io.registry_path()
    text = reg.read_text()
    lines = text.splitlines()
    reg.write_text("\n".join([lines[0] + ",test_mae"] + [x + "," for x in lines[1:]]) + "\n")
    with pytest.raises(push_io.SealedError, match="test_mae"):
        ps.main([])
    # A stale registry: one fit (an ok row) is missing, or a run has more fits than it lists.
    R = pd.read_csv(io_text(text), dtype=str, keep_default_na=False)
    drop = R.index[(R.run_tag == "_xx_s2_g1") & (R.status == "ok")][0]
    reg.write_text(R.drop(index=drop).to_csv(index=False, lineterminator="\n"))
    with pytest.raises(SystemExit, match="push_registry.py collect"):
        ps.main([])
    R.loc[R.index[R.kind == "runs"][0], "kind"] = "outer"
    reg.write_text(R.to_csv(index=False, lineterminator="\n"))
    with pytest.raises(SystemExit, match="unknown kind"):
        ps.main([])
    # One fit's score in the registry differs from its predictions.
    R2 = pd.read_csv(io_text(text), dtype=str, keep_default_na=False)
    i = R2.index[(R2.run_tag == "_xx_s2_g3") & (R2.status == "ok")][0]
    R2.loc[i, "val_mae_cohort"] = repr(float(R2.loc[i, "val_mae_cohort"]) + 0.01)
    reg.write_text(R2.to_csv(index=False, lineterminator="\n"))
    with pytest.raises(push_io.SealedError, match="score differently"):
        ps.main([])
    reg.unlink()
    with pytest.raises(SystemExit, match="collect"):
        ps.main([])


def test_reps_under_another_family_stop(push):
    """An S4 run that writes reps 1-2 of the G3 config C under the label G1: they would never join
    C's rep 0, so the selection stops."""
    a = a_settings()
    write_run("_xx_s4_wrong", "G1", [
        {"name": "C", "model": "enet+gcn@k=1000", "arm": "comethyl", "arch": "gcn", "residual": True,
         "settings": a, "level": lv(4.6), "units": [(0, 0)], "reps": [1, 2]}], stage="S4")
    push_registry.write_registry(push_registry.collect())
    with pytest.raises(SystemExit, match="no rep 0 under the same family"):
        ps.main([])


def io_text(text: str):
    """A file-like object over some CSV text."""
    import io
    return io.StringIO(text)


def test_two_runs_with_the_same_ok_fit_stop(push):
    """C3's rule: one fit has one source. A copy of the G3 run under another tag repeats its
    fits."""
    root, _ = push
    copy = root / "runs" / "xx_s2_g3copy"
    shutil.copytree(root / "runs" / "xx_s2_g3", copy)
    cfg = json.loads((copy / "config.json").read_text())
    cfg["run_tag"] = "_xx_s2_g3copy"
    (copy / "config.json").write_text(json.dumps(cfg))
    fits = copy / "inner_fits.csv"
    fits.write_text(fits.read_text().replace(",_xx_s2_g3,", ",_xx_s2_g3copy,"))
    push_registry.write_registry(push_registry.collect())
    reg = pd.read_csv(push_io.registry_path(), dtype=str)
    assert {"_xx_s2_g3", "_xx_s2_g3copy"} <= set(reg.run_tag)
    with pytest.raises(push_io.SealedError, match="both hold the fit"):
        ps.main([])
