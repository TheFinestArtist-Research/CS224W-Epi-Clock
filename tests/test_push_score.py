"""Tests for the final scoring of the GNN push (src/push_score.py; S0 component C11).

The scoring runs once, after F2. These tests run it only on synthetic worlds with planted effects
(the protocol_p1.md section-8 entries of 2026-10-31, F1a and 08:02):

* the statistics equal a hand computation (two-way cluster-robust t test, Holm);
* "beats" needs Holm p < 0.05, d > 0 and a lower pooled MAE, and is true and false in the planted
  cases; Holm runs over exactly the 4 (bar, clock) pairs; df = 9 for 2 fold seeds x 5 folds;
* ensembles average predictions (not errors), and each fold uses its own w;
* the graph reading matches planted "helps" and "no effect" cases;
* it refuses to run (before it reads any outer-test prediction) without the freeze file (in
  push_io's format), with a changed frozen file, an S5 run from another commit or tree (a later
  commit that changes only push outputs passes: push_io's S5 commit rule), changed scoring code,
  or an earlier scoring; every outer-test row must be scored;
* the inputs are checked: the selection files (every winner and w with status ok), the S5 fits
  (status ok, outer predictions, all reps), each winner's k and arch, and the 10k-CpG ElasticNet
  files (folds, ages, one version); the fold units whose GNN winner came from the gate fallback
  are named in winners_used.csv, the manifest and the console;
* every output names the MAE scale and the ElasticNet version (and the anchor of an anchored GNN
  or MLP); the manifest lists the S5 run folders that were not scored.

A world: 12 cohorts (one is GSE147740) with folds lso_s0-s9, the C10 files (winners.csv,
blend_w.csv, frozen_rstar.json), a registry and freeze_F2.json (push_io's writer), and S5 runs
written with push_io's InnerWriter (kind
outer), all in a temporary results folder (``push_io.RESULTS_DIR`` is moved; ``git_state`` and
the git checks are replaced, the test seams). Every prediction is age + a planted error per
(fold seed, cohort); the reps of the networks add -3, 0 and +3 years, which cancel in the ensemble.
All CPU, no data. Run from the repo root::

    python -m pytest tests/test_push_score.py -q
"""

import collections
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import analyze_controls as ac  # noqa: E402
import push_io  # noqa: E402
import push_score as ps  # noqa: E402

COMMIT = "c" * 40
FAKE_GIT = {"commit": COMMIT, "clean": True, "diff_sha256": "0" * 64}
N_COHORTS, SIZE = 12, 6
REP_OFFSET = {0: -3.0, 1: 0.0, 2: 3.0}            # cancels in the 3-rep mean (predictions, not errors)
RUNS = ["_xx_s5_gnn", "_xx_s5_mlp", "_xx_s5_enet"]
FROZEN_RUN = "_xx_s5_frozen"
BASE = {"k": 2000, "threshold": 0.45, "max_degree": 10, "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.2,
        "hidden": 32, "layers": 2, "epochs": 150, "patience": 20, "batch": 128, "eval_batch": 128,
        "max_missing": 0.1}
Z = np.random.default_rng(7).uniform(-1, 1, size=(12, 10, N_COHORTS))     # jitter [salt, seed, cohort]


def config(arch, family, **kw):
    """A toy config: its resolved settings and run-level config_id (push_io)."""
    res = push_io.resolved_settings({**BASE, **kw}, arch=arch, residual=False, shared_sha256="abc")
    return {"arch": arch, "family": family, "resolved": res, "config_id": push_io.config_id(res)}


CONFIGS = {"A": config("gcn", "G1"), "B": config("gin", "G3", skip_init=1),
           "M": config("mlp", "mlp", mlp_width=128, skip_init=1),           # an anchored MLP (amendment 2)
           "E": config("menet", "enet", l1_ratio=0.5, max_iter=2000)}
ARM_MODEL = {"comethyl": "", "rewired": "_rewired", "er": "_er", "empty": "_empty"}
FALLBACK = {(1, 2)}            # fold units whose GNN winner came from C10's gate fallback


def gnn_winner(s, f) -> str:
    """Config A (G1) wins the even (s + f), config B (G3, anchored) the odd ones."""
    return "A" if (s + f) % 2 == 0 else "B"


def w_gnn(s, f) -> float:
    """The planted w of H* per fold (different in every fold of a seed)."""
    return round(0.5 + 0.1 * f, 2) if s == 0 else round(0.9 - 0.1 * f, 2)


def w_mlp(s, f) -> float:
    """The planted w of H_MLP per fold."""
    return round(0.3 + 0.05 * f + 0.1 * s, 2)


def toy_samples(big: int = SIZE) -> pd.DataFrame:
    """12 cohorts of 6 samples (the last one, GSE147740, of ``big``); folds lso_s0-s9 by cohort."""
    rows = []
    for c in range(N_COHORTS):
        name = ac.DOMINANT_COHORT if c == N_COHORTS - 1 else f"C{c:02d}"
        for i in range(big if c == N_COHORTS - 1 else SIZE):
            rows.append({"SampleID": f"GSM{c:02d}{i:04d}", "cohort": name, "ci": c,
                         "age": 20.25 + (7 * i + 13 * c) % 61})
    S = pd.DataFrame(rows).set_index("SampleID")
    for s in range(10):
        order = np.random.default_rng(100 + s).permutation(N_COHORTS)
        fold_of = {int(c): j % 5 for j, c in enumerate(order)}
        S[f"lso_s{s}"] = S.ci.map(fold_of)
    return S


def effects_helps():
    """R* far better than both bars and than its control arms (the graph helps; it beats)."""
    return {"enet10k": lambda s, c: 3.0 + 0.4 * Z[0, s, c], "menet": lambda s, c: 3.0 + 0.4 * Z[1, s, c],
            "comethyl": lambda s, c: 1.0 + 0.2 * Z[2, s, c], "rewired": lambda s, c: 3.0 + 0.3 * Z[3, s, c],
            "er": lambda s, c: 3.0 + 0.3 * Z[4, s, c], "empty": lambda s, c: 3.0 + 0.3 * Z[5, s, c],
            "mlp": lambda s, c: 2.5 + 0.3 * Z[6, s, c]}


def effects_no_effect():
    """R* worse than the bars; its control arms equal the real arm up to 0.002 years."""
    return {"enet10k": lambda s, c: 3.0 + 0.4 * Z[0, s, c], "menet": lambda s, c: 3.0 + 0.4 * Z[1, s, c],
            "comethyl": lambda s, c: 3.6 + 0.4 * Z[2, s, c],
            "rewired": lambda s, c: 3.6 + 0.4 * Z[2, s, c] + 0.002 * Z[3, s, c],
            "er": lambda s, c: 3.6 + 0.4 * Z[2, s, c] + 0.002 * Z[4, s, c],
            "empty": lambda s, c: 3.6 + 0.4 * Z[2, s, c] + 0.002 * Z[5, s, c],
            "mlp": lambda s, c: 3.5 + 0.3 * Z[6, s, c]}


def effects_pooled_worse():
    """R* 1 year better on the 11 small cohorts, 1.5 years worse on the large GSE147740: a better
    cohort-mean MAE (significant) but a worse pooled MAE."""
    big = N_COHORTS - 1
    real = lambda s, c: 4.5 if c == big else 2.0 + 0.1 * Z[2, s, c]  # noqa: E731
    return {"enet10k": lambda s, c: 3.0 + 0.1 * Z[0, s, c], "menet": lambda s, c: 3.0 + 0.1 * Z[1, s, c],
            "comethyl": real, "rewired": lambda s, c: real(s, c) + 1.0, "er": lambda s, c: real(s, c) + 1.0,
            "empty": lambda s, c: real(s, c) + 1.0, "mlp": lambda s, c: 2.8 + 0.1 * Z[6, s, c]}


def planted_pred(S, effects, series, s, te, rep=None) -> np.ndarray:
    """age + the planted error of ``series`` (+ the rep offset for the networks) on rows ``te``."""
    e = np.array([effects[series](s, c) for c in S.loc[te, "ci"]])
    return S.loc[te, "age"].to_numpy() + e + (REP_OFFSET[rep] if rep is not None else 0.0)


def write_run(tag, run_family, plan, reps, S, effects):
    """An S5 run (kind outer) written by push_io's writer. ``plan``: [(config key, arm, series,
    [(s, f), ...])]."""
    out = push_io.run_dir("outer", tag)
    cfg = push_io.start_run(out, {"stage": "S5", "family": run_family, "out_tag": tag, "outer_after_f2": True},
                            resume=False, shared_sha256="abc")
    (out / "config.json").write_text(json.dumps({**cfg, "s5_drop_shared": True}))   # as train_gnn records it
    w = push_io.InnerWriter(out)
    entries = []
    for key, arm, series, units in plan:
        C = CONFIGS[key]
        model = C["arch"] + ARM_MODEL.get(arm, "")
        entries.append({"model": model, "arm": arm, "resolved": C["resolved"], "family": C["family"],
                        "fold_units": units, "rotations": [0], "reps": list(reps)})
    w.set_configs(entries)
    for s, f in sorted({u for _, _, _, units in plan for u in units}):
        te = S.index[S[f"lso_s{s}"] == f]
        va = S[S[f"lso_s{s}"] == (f + 1) % 5].iloc[:3]
        rows = pd.DataFrame({"SampleID": va.index, "cohort": va.cohort, "DatasetID": va.cohort, "Platform": "450K",
                             "age": va.age})
        w.write_rows(s, f, 0, rows, te_ids=list(te))
        for key, arm, series, units in plan:
            if (s, f) not in units:
                continue
            for rep in reps:
                det = CONFIGS[key]["arch"] == "menet"
                p = planted_pred(S, effects, series, s, te, None if det else rep)
                w.write_fit(s, f, 0, rep, CONFIGS[key]["config_id"], arm, pred=rows.age.to_numpy() + 1.0,
                            outer_pred=pd.Series(p, index=te))
    push_io.finish_run(out)
    return out


def build_world(root: Path, effects: dict, mp, big: int = SIZE, frozen_seeds=(), gnn_families=None):
    """Write a whole synthetic world under ``root``/results and point push_io at it."""
    S = toy_samples(big)
    results = root / "results"
    mp.setattr(push_io, "RESULTS_DIR", results)
    mp.setattr(push_io, "git_state", lambda repo=None: dict(FAKE_GIT))
    push = results / "dev_lk_push"
    (push / "selection").mkdir(parents=True)
    units = [(s, f) for s in ps.NESTED_SEEDS for f in range(ps.N_FOLDS)]
    W, B = [], []
    for s, f in units:
        for clock, key in (("gnn", gnn_winner(s, f)), ("mlp", "M"), ("enet", "E")):
            W.append({"fold_seed": s, "fold": f, "clock": clock, "config_id": CONFIGS[key]["config_id"],
                      "model": CONFIGS[key]["arch"], "k": 2000,
                      "gate_fallback": clock == "gnn" and (s, f) in FALLBACK, "status": "ok"})
        B += [{"fold_seed": s, "fold": f, "clock": "gnn", "w": w_gnn(s, f), "status": "ok"},
              {"fold_seed": s, "fold": f, "clock": "mlp", "w": w_mlp(s, f), "status": "ok"}]
    pd.DataFrame(W).to_csv(push / "selection" / "winners.csv", index=False, lineterminator="\n")
    pd.DataFrame(B).to_csv(push / "selection" / "blend_w.csv", index=False, lineterminator="\n")
    (push / "registry.csv").write_text("kind,stage,config_id\nruns,S1,x\n", encoding="utf-8")
    (push / "selection" / "frozen_rstar.json").write_text(json.dumps(
        {"status": "ok", "rstar": {"config_id": CONFIGS["A"]["config_id"], "model": "gcn"}, "w": 0.6,
         "frozen_enet": None, "inputs": {"runs": ["_xx_s1_g1"]}}) + "\n", encoding="utf-8")
    push_io.write_freeze(COMMIT)
    fam = gnn_families or {}
    for k in ("A", "B"):
        CONFIGS[k]["family"] = fam.get(k, {"A": "G1", "B": "G3"}[k])
    try:
        gnn_plan = [(k, arm, arm, [u for u in units if gnn_winner(*u) == k])
                    for k in ("A", "B") for arm in ps.GNN_ARMS]
        write_run(RUNS[0], "G1", gnn_plan, (0, 1, 2), S, effects)
        write_run(RUNS[1], "mlp", [("M", "none", "mlp", units)], (0, 1, 2), S, effects)
        write_run(RUNS[2], "enet", [("E", "none", "menet", units)], (0,), S, effects)
        if frozen_seeds:
            fu = [(s, f) for s in frozen_seeds for f in range(ps.N_FOLDS)]
            write_run(FROZEN_RUN, "G1", [("A", arm, arm, fu) for arm in ps.GNN_ARMS], (0, 1, 2), S, effects)
    finally:
        CONFIGS["A"]["family"], CONFIGS["B"]["family"] = "G1", "G3"
    # The 10k-CpG ElasticNet bar: lso seeds 0-2 (plus random-split rows that must be ignored).
    E = []
    for s in range(3):
        for proto in ("lso", "random"):
            for f in range(5):
                te = S.index[S[f"lso_s{s}"] == f]
                pred = planted_pred(S, effects, "enet10k", s, te) if proto == "lso" else np.zeros(len(te))
                E.append(pd.DataFrame({"SampleID": te, "protocol": proto, "seed": s, "fold": f, "pred": pred,
                                       "model_cpgs_imputed": 0, "DatasetID": S.loc[te, "cohort"].to_numpy(),
                                       "age": S.loc[te, "age"].to_numpy()}))
    (results / "elasticnet").mkdir()
    pd.concat(E).to_csv(results / "elasticnet" / "predictions.csv.gz", index=False)
    (results / "elasticnet" / "config.json").write_text(json.dumps({"top_k": 10000, "seeds": [0, 1, 2]}))
    return S


def patch_seams(mp, results: Path):
    """Point push_io at ``results`` and replace the git seams (the gate's git checks pass)."""
    mp.setattr(push_io, "RESULTS_DIR", results)
    mp.setattr(push_io, "git_state", lambda repo=None: dict(FAKE_GIT))
    mp.setattr(ps, "code_changed_since", lambda commit, paths, repo=None: [])
    mp.setattr(ps, "uncommitted", lambda paths, repo=None: [])


def scored_world(factory, name, effects, **kw):
    """Build a world, keep a pristine copy (``base``), score a second copy once (``scored``)."""
    root = factory.mktemp(name)
    with pytest.MonkeyPatch.context() as mp:
        S = build_world(root / "base", effects, mp, **kw)
        shutil.copytree(root / "base" / "results", root / "scored" / "results")
        patch_seams(mp, root / "scored" / "results")
        calls = []
        real_holm = ac.holm
        mp.setattr(ac, "holm", lambda p: calls.append(len(p)) or real_holm(p))
        tables = ps.score(RUNS, FROZEN_RUN if kw.get("frozen_seeds") else None, samples=S)
    return SimpleNamespace(root=root, samples=S, tables=tables, holm_calls=calls, effects=effects,
                           out=root / "scored" / "results" / "dev_lk_push" / "score")


@pytest.fixture(scope="module")
def helps(tmp_path_factory):
    """The planted "helps and beats" world, with a frozen-R* run on lso_s0-s3, scored once."""
    return scored_world(tmp_path_factory, "helps", effects_helps(), frozen_seeds=(0, 1, 2, 3))


@pytest.fixture(scope="module")
def no_effect(tmp_path_factory):
    """The planted "no effect, does not beat" world, scored once."""
    return scored_world(tmp_path_factory, "none", effects_no_effect())


@pytest.fixture(scope="module")
def pooled_worse(tmp_path_factory):
    """The planted world whose cohort-mean gain is significant but whose pooled MAE is worse."""
    return scored_world(tmp_path_factory, "pooled", effects_pooled_worse(), big=120)


# ---------------------------------------------------------------------------------------------
# The statistics, by hand


def test_paired_stats_equal_a_hand_computation():
    # 2 fold seeds x 3 cohorts; units (seed-fold): 0-0 {A}, 0-1 {B, C}, 1-1 {A}, 1-0 {B, C}.
    idx = pd.MultiIndex.from_tuples([(0, "A"), (0, "B"), (0, "C"), (1, "A"), (1, "B"), (1, "C")],
                                    names=["seed", "cohort"])
    d = np.array([1.0, 2.0, 0.0, 3.0, -1.0, 1.0])
    mae = pd.DataFrame({"clock": 5.0, "bar": 5.0 + d}, index=idx)
    fold = pd.Series([0, 1, 1, 1, 0, 0], index=idx)
    n = pd.Series({"A": 10, "B": 20, "C": 30})
    st = ps.paired(mae, fold, n, "clock", "bar")
    # mean 1; residuals r = (0, 1, -1, 2, -2, 0); psi = r / 6.
    # V_unit:   unit sums of r (0, 0, 2, -2):    4/3 * 8/36  = 8/27
    # V_cohort: cohort sums of r (2, -1, -1):    3/2 * 6/36  = 1/4
    # V_cell:   sum of r^2 = 10:                 6/5 * 10/36 = 1/3
    # V = 8/27 + 1/4 - 1/3 = 23/108; df = min(4 units, 3 cohorts) - 1 = 2.
    se = np.sqrt(23 / 108)
    assert st["mean_diff"] == pytest.approx(1.0, abs=1e-12)
    assert st["se_cluster"] == pytest.approx(se, rel=1e-12)
    assert (st["df"], st["n_units"], st["n_cohorts"], st["n_seeds"]) == (2, 4, 3, 2)
    # t with 2 df: P(|T| > t) = 1 - t / sqrt(t^2 + 2); t^2 = 108/23, so p = 1 - sqrt(54/77).
    assert st["p_cluster"] == pytest.approx(1 - np.sqrt(54 / 77), rel=1e-9)
    # 97.5% quantile of t with 2 df: 0.95 / sqrt(2 * 0.975 * 0.025).
    t975 = 0.95 / np.sqrt(2 * 0.975 * 0.025)
    assert (st["ci95_low"], st["ci95_high"]) == pytest.approx((1 - t975 * se, 1 + t975 * se), rel=1e-9)
    # Cohort means of the seed-averaged d: A 2, B 0.5, C 0.5.
    assert st["model_mae_cohort_mean"] == pytest.approx(5.0)
    assert st["ref_mae_cohort_mean"] == pytest.approx(6.0)
    assert st["weighted_mean_diff"] == pytest.approx((10 * 2 + 20 * 0.5 + 30 * 0.5) / 60)
    assert st["wins"] == 3


def test_holm_equals_a_hand_computation():
    # Sorted: 0.005 x 4 = 0.02; 0.01 x 3 = 0.03; 0.03 x 2 = 0.06; 0.04 x 1 -> max(0.06, 0.04) = 0.06.
    assert ac.holm(np.array([0.01, 0.04, 0.03, 0.005])) == pytest.approx([0.03, 0.06, 0.06, 0.02])


@pytest.mark.parametrize("p_holm, d, clock, bar, expected", [
    (0.01, 0.5, 3.0, 3.2, True),
    (0.05, 0.5, 3.0, 3.2, False),         # Holm p must be below 0.05
    (0.01, 0.0, 3.0, 3.2, False),         # d must be > 0
    (0.01, -0.2, 3.0, 3.2, False),
    (0.01, 0.5, 3.2, 3.2, False),         # the pooled MAE must be lower
    (0.01, 0.5, 3.3, 3.2, False),
])
def test_beats_needs_all_three_conditions(p_holm, d, clock, bar, expected):
    assert ps.beats(p_holm, d, clock, bar) is expected


# ---------------------------------------------------------------------------------------------
# Planted worlds


def test_planted_gain_beats_both_bars_with_holm_over_4_pairs_and_df_9(helps):
    P = helps.tables["primary"]
    A = P[P.subset == ps.SUBSET_ALL]
    assert len(A) == 4 and set(zip(A.bar, A.clock)) == {(b, c) for b in ps.BARS for c in ps.PRIMARY_CLOCKS}
    assert (A.df == 9).all() and (A.n_units == 10).all() and (A.n_cohorts == N_COHORTS).all()
    assert A.p_holm.to_numpy() == pytest.approx(ac.holm(A.p_cluster.to_numpy()))
    assert (A.p_holm > A.p_cluster).all()                   # adjusted over the family of 4
    assert A.beats.all() and A.decides.all() and (A.mean_diff > 0).all()
    assert (A.clock_pooled_mae < A.bar_pooled_mae).all()
    # Holm families: the 4 primary pairs per subset, the 3 controls per clock (and the frozen R*).
    assert collections.Counter(helps.holm_calls) == {4: 2, 3: 2 * 2 + 2}
    assert helps.holm_calls[:2] == [4, 4]
    # The p of each row is the t test of section 4: two-sided, df 9.
    r = A.iloc[0]
    assert r.p_cluster == pytest.approx(2 * stats.t.sf(abs(r.mean_diff) / r.se_cluster, 9))


def test_planted_graph_effect_reads_helps(helps):
    G = helps.tables["graph"]
    A = G[G.subset == ps.SUBSET_ALL]
    assert set(A.clock) == set(ps.GRAPH_CLOCKS) and len(A) == 6
    for clock, g in A.groupby("clock"):
        assert sorted(g.control) == sorted(ps.CONTROLS)
        assert g.p_holm.to_numpy() == pytest.approx(ac.holm(g.p_cluster.to_numpy()))
        assert (g.mean_diff > 0).all() and set(g.reading) == {"the graph helps"}


def test_no_effect_world_does_not_beat_and_reads_no_graph_effect(no_effect):
    P = no_effect.tables["primary"]
    A = P[P.subset == ps.SUBSET_ALL]
    assert not A.beats.any() and (A.mean_diff < 0).all()
    assert (A.df == 9).all()
    G = no_effect.tables["graph"]
    for clock in ps.GRAPH_CLOCKS:
        g = G[(G.subset == ps.SUBSET_ALL) & (G.clock == clock)]
        assert g.equivalent.all() and set(g.reading) == {"no useful graph effect"}


def test_a_significant_gain_with_a_worse_pooled_mae_does_not_beat(pooled_worse):
    P = pooled_worse.tables["primary"]
    A = P[P.subset == ps.SUBSET_ALL]
    assert (A.p_holm < 0.05).all() and (A.mean_diff > 0).all()          # significant, d > 0 ...
    assert (A.clock_pooled_mae > A.bar_pooled_mae).all()                # ... but a worse pooled MAE
    assert not A.beats.any()
    # Without GSE147740 (sensitivity, does not decide) the pooled MAE is lower too.
    Sx = P[P.subset == ps.SUBSET_SENS]
    assert len(Sx) == 4 and not Sx.decides.any() and Sx.beats.all()
    assert Sx.p_holm.to_numpy() == pytest.approx(ac.holm(Sx.p_cluster.to_numpy()))
    assert (Sx.n_cohorts == N_COHORTS - 1).all()


def test_pooled_mae_is_the_mean_over_fold_seeds_of_each_seeds_pooled_mae(pooled_worse):
    S, eff = pooled_worse.samples, pooled_worse.effects
    per_seed = [np.mean([abs(eff["comethyl"](s, c)) for c in S.ci]) for s in ps.NESTED_SEEDS]
    r = pooled_worse.tables["primary"].query("subset == 'all' and clock == 'Rstar' and bar == 'enet10k'").iloc[0]
    assert r.clock_pooled_mae == pytest.approx(np.mean(per_seed), abs=1e-4)


def test_ensembles_average_predictions_and_each_fold_uses_its_own_w(helps):
    S, eff = helps.samples, helps.effects
    pred = helps.tables["clock_predictions"].set_index(["fold_seed", "SampleID", "series"]).pred
    ws = set()
    for s in ps.NESTED_SEEDS:
        for f in range(ps.N_FOLDS):
            te = S.index[S[f"lso_s{s}"] == f]
            real = pred.loc[s].loc[[(i, "Rstar") for i in te]].to_numpy()
            menet = pred.loc[s].loc[[(i, "menet") for i in te]].to_numpy()
            hstar = pred.loc[s].loc[[(i, "Hstar") for i in te]].to_numpy()
            # reps -3, 0, +3: their mean is the planted prediction
            assert real == pytest.approx(planted_pred(S, eff, "comethyl", s, te), abs=2e-5)
            assert hstar == pytest.approx(w_gnn(s, f) * real + (1 - w_gnn(s, f)) * menet, abs=1e-9)
            ws.add(w_gnn(s, f))
            for arm in ps.CONTROLS:
                h = pred.loc[s].loc[[(i, f"Hstar_{arm}") for i in te]].to_numpy()
                r = pred.loc[s].loc[[(i, f"Rstar_{arm}") for i in te]].to_numpy()
                assert h == pytest.approx(w_gnn(s, f) * r + (1 - w_gnn(s, f)) * menet, abs=1e-9)
            # H_MLP uses the MLP's own w of the fold (never the GNN's; they differ in every fold).
            mlp = pred.loc[s].loc[[(i, "mlp") for i in te]].to_numpy()
            hmlp = pred.loc[s].loc[[(i, "Hmlp") for i in te]].to_numpy()
            assert mlp == pytest.approx(planted_pred(S, eff, "mlp", s, te), abs=2e-5)
            assert w_mlp(s, f) != w_gnn(s, f)
            assert hmlp == pytest.approx(w_mlp(s, f) * mlp + (1 - w_mlp(s, f)) * menet, abs=1e-9)
    assert len(ws) > 2
    # The cohort MAE of R* is that of the averaged prediction (planted 1.0 +- 0.2), not the mean of
    # the reps' errors (about (2 + 1 + 4) / 3 years).
    C = helps.tables["cohort_mae"]
    for r in C[C.series == "Rstar"].itertuples():
        ci = int(S.ci[S.cohort == r.cohort].iloc[0])
        assert r.mae == pytest.approx(eff["comethyl"](r.seed, ci), abs=2e-5)


def test_winners_and_anchoring_are_reported(helps):
    U = helps.tables["winners_used"]
    g = U[U.clock == "gnn"]
    assert len(U) == 30 and len(g) == 10
    assert g.anchored.to_numpy().tolist() == [gnn_winner(s, f) == "B" for s, f in zip(g.fold_seed, g.fold)]
    desc = helps.tables["primary"].query("clock == 'Rstar'").clock_desc.iloc[0]
    assert "5 of 10 per-fold winners ElasticNet-anchored" in desc and ps.ANCHOR in desc
    # The MLP winner (skip_init = 1) is anchored too; the matched ElasticNet never is.
    assert U[U.clock == "mlp"].anchored.all() and not U[U.clock == "enet"].anchored.any()
    desc = helps.tables["descriptive"].query("clock == 'mlp'").clock_desc.iloc[0]
    assert desc.startswith("MLP: ElasticNet-anchored MLP") and ps.ANCHOR in desc


def test_frozen_rstar_is_descriptive_on_the_seeds_both_have(helps):
    F = helps.tables["frozen_rstar"]
    assert F.descriptive.all() and (F.fold_seeds == "0 1 2").all()       # frozen s0-s3, the bar s0-s2
    v = F[(F.kind == "vs_bar") & (F.subset == ps.SUBSET_ALL)].iloc[0]
    assert (v.n_units, v.df, v.n_seeds) == (15, 11, 3)
    assert v.mean_diff > 0
    g = F[(F.kind == "control") & (F.subset == ps.SUBSET_ALL)]
    assert sorted(g.control) == sorted(ps.CONTROLS) and set(g.reading) == {"the graph helps"}


def test_outputs_name_the_mae_scale_and_the_enet_version(helps):
    out = helps.out
    names = sorted(p.name for p in out.iterdir())
    assert names == sorted(["primary.csv", "descriptive.csv", "graph.csv", "cohort_mae.csv", "pooled_mae.csv",
                            "winners_used.csv", "frozen_rstar.csv", "clock_predictions.csv.gz", "manifest.json"])
    for name in names:
        if name == "manifest.json":
            continue
        T = pd.read_csv(out / name)
        assert {"mae_scale", "enet_version"} <= set(T.columns), name
        assert T.mae_scale.notna().all() and T.enet_version.notna().all(), name
    P = pd.read_csv(out / "primary.csv")
    assert (P.mae_scale == ps.SCALE_COHORT).all() and (P.pooled_scale == ps.SCALE_POOLED).all()
    for r in P.itertuples():
        assert ("10k-CpG ElasticNet" if r.bar == "enet10k" else "matched ElasticNet") in r.enet_version
        if r.clock == "Hstar":
            assert "matched ElasticNet" in r.enet_version              # the blend's ElasticNet
    D = pd.read_csv(out / "descriptive.csv")
    assert set(zip(D.clock, D.reference)) == {(c, b) for b in ps.BARS for c in ps.REPORTED_CLOCKS if c != b} | {
        ("Hstar", "Hmlp")}
    M = json.loads((out / "manifest.json").read_text())
    assert M["frozen_commit"] == COMMIT and set(M["enet_versions"]) == {"enet10k", "menet", "anchor"}
    assert M["gate_fallback_units"] == [list(u) for u in sorted(FALLBACK)]
    U = pd.read_csv(out / "winners_used.csv")
    assert sorted(zip(U.fold_seed[U.gate_fallback], U.fold[U.gate_fallback], U.clock[U.gate_fallback])) == [
        (s, f, "gnn") for s, f in sorted(FALLBACK)]
    assert M["outer_runs_not_scored"] == []
    assert M["enet_versions"]["menet"].endswith(f"refit in S5 run {RUNS[2]})")     # the run of its winners
    assert M["mae_scales"]["tests"] == ps.SCALE_COHORT
    assert any(k.endswith("freeze_F2.json") for k in M["inputs_sha256"])
    G = pd.read_csv(out / "graph.csv")
    assert (G.note == ps.GRAPH_NOTE).all()                       # winners chosen on the real arm (08:02)
    # R* (5 of 10 winners anchored) and the MLP name the anchor's ElasticNet, never "no ElasticNet".
    assert M["anchored_clocks"] == ["Rstar", "Hstar", "mlp", "Hmlp"]
    assert (G.enet_version[G.clock == "Rstar"] == ps.ANCHOR).all() and ps.NO_ENET not in set(G.enet_version)
    assert all(ps.ANCHOR in v for v in P.enet_version[P.clock.isin(["Rstar", "Hstar"])])
    assert all(ps.ANCHOR in v for v in D.enet_version[D.clock.isin(["mlp", "Hmlp"])])
    assert all(ps.ANCHOR not in v for v in D.enet_version[D.clock == "menet"])
    assert set(U.enet_version[U.clock == "gnn"]) == {ps.ANCHOR, ps.NO_ENET} and (U.enet_version[U.clock == "mlp"]
                                                                                == ps.ANCHOR).all()
    F = pd.read_csv(out / "frozen_rstar.csv")                    # the frozen R* (config A, G1) is not anchored
    assert all(ps.ANCHOR not in v for v in F.enet_version) and ps.NO_ENET in set(F.enet_version)


def test_cli_scores_once_and_is_deterministic(helps, tmp_path, monkeypatch, capsys):
    push = copy_world(helps, tmp_path, monkeypatch)
    monkeypatch.setattr(ps, "load_samples", lambda: helps.samples)
    ps.main(["--runs", *RUNS])                                 # the frozen-R* run is not scored here
    printed = capsys.readouterr().out
    unscored = json.loads((push / "score" / "manifest.json").read_text())["outer_runs_not_scored"]
    assert [Path(u).name for u in unscored] == [FROZEN_RUN.lstrip("_")]
    assert "Primary test" in printed and ps.SCALE_COHORT in printed and "10k-CpG ElasticNet" in printed
    assert "GNN winners from the gate fallback (no GNN family passed the per-unit gate; every GNN family was a " \
           "candidate): s1 f2" in printed
    a, b = pd.read_csv(push / "score" / "primary.csv"), pd.read_csv(helps.out / "primary.csv")
    for col in ("mean_diff", "se_cluster", "p_cluster", "p_holm", "clock_pooled_mae", "bar_pooled_mae", "beats"):
        assert a[col].tolist() == b[col].tolist()
    with pytest.raises(SystemExit, match="scored once"):
        ps.main(["--runs", *RUNS])


def test_load_samples_reads_the_folds_and_the_meta_ages(tmp_path, monkeypatch):
    import data

    monkeypatch.setattr(push_io, "RESULTS_DIR", tmp_path / "results")
    (tmp_path / "results" / "splits").mkdir(parents=True)
    pd.DataFrame({"SampleID": ["GSM2", "GSM1", "GSM3"], "DatasetID": ["D1", "D1", "D2"], "cohort": ["C1", "C1", "D2"],
                  "donor": ["GSM2", "GSM1", "GSM3"], "random_s0": [0, 1, 2], "lso_s0": [0, 0, 1], "lso_s1": [1, 1, 0]}
                 ).to_csv(tmp_path / "results" / "splits" / "outer_folds.csv", index=False)
    meta = pd.DataFrame({"Age": [30.0, 40.0, 50.0], "DatasetID": ["D1", "D1", "D2"]}, index=["GSM1", "GSM2", "GSM3"])
    monkeypatch.setattr(data, "load_meta", lambda split="train": meta)
    monkeypatch.setattr(data, "study_groups", lambda m: np.where(m.DatasetID == "D1", "C1", m.DatasetID))
    S = ps.load_samples()
    assert list(S.index) == ["GSM2", "GSM1", "GSM3"] and list(S.columns) == ["age", "cohort", "lso_s0", "lso_s1"]
    assert S.age.tolist() == [40.0, 30.0, 50.0] and S.cohort.tolist() == ["C1", "C1", "D2"]
    monkeypatch.setattr(data, "study_groups", lambda m: m.DatasetID.to_numpy())
    with pytest.raises(SystemExit, match="study_groups"):
        ps.load_samples()


def test_primary_test_needs_all_10_units(helps):
    pred = helps.tables["clock_predictions"]
    one_seed = pred[pred.fold_seed == 0]
    desc = {c: c for c in ("Rstar", "Hstar", "mlp", "Hmlp", "menet", "enet10k")}
    versions = {"enet10k": "10k", "menet": "matched"}
    with pytest.raises(ValueError, match="needs 10"):
        ps.primary_table(one_seed, helps.samples, desc, versions)


# ---------------------------------------------------------------------------------------------
# The F2 gate


def copy_world(world, tmp_path, monkeypatch) -> Path:
    """A fresh copy of the world's unscored files, with the seams patched; returns its push root."""
    shutil.copytree(world.root / "base" / "results", tmp_path / "results")
    patch_seams(monkeypatch, tmp_path / "results")
    return tmp_path / "results" / "dev_lk_push"


def append(path: Path, text: str) -> None:
    """Append ``text`` to a file (a change after F2)."""
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(text)


def edit_config(push, tag, **kw):
    """Change fields of an S5 run's config.json."""
    path = push / "outer" / tag.lstrip("_") / "config.json"
    cfg = json.loads(path.read_text())
    cfg.update(kw)
    path.write_text(json.dumps(cfg))


REFUSALS = {
    "no freeze file": (lambda push, mp: (push / "freeze_F2.json").unlink(), "only after F2"),
    "winners changed": (lambda push, mp: append(push / "selection" / "winners.csv", "\n"),
                        "differs from the file frozen at F2"),
    "blend_w changed": (lambda push, mp: append(push / "selection" / "blend_w.csv", "\n"),
                        "differs from the file frozen at F2"),
    "registry changed": (lambda push, mp: append(push / "registry.csv", "runs,S2,y\n"),
                         "differs from the file frozen at F2"),
    "frozen_rstar changed": (lambda push, mp: append(push / "selection" / "frozen_rstar.json", "\n"),
                             "frozen_rstar.json differs from the file frozen at F2"),
    "freeze without a hash": (lambda push, mp: (push / "freeze_F2.json").write_text(
        json.dumps({"commit": COMMIT, "sha256": {"selection/winners.csv": "0"}})), "is not a valid F2 freeze file"),
    "freeze without a commit": (lambda push, mp: (push / "freeze_F2.json").write_text(
        json.dumps({"sha256": {}})), "'commit' is not a 40-hex commit"),
    "freeze in an earlier draft's format": (lambda push, mp: (push / "freeze_F2.json").write_text(json.dumps(
        {"commit": COMMIT, "winners_sha256": "0" * 64, "registry_sha256": "0" * 64})), "is not a valid F2 freeze"),
    "run from another commit": (lambda push, mp: edit_config(push, RUNS[1], commit="d" * 40),
                                "not the frozen commit"),
    "run from a later commit that changes code": (lambda push, mp: (
        edit_config(push, RUNS[1], commit="d" * 40),
        mp.setattr(push_io, "commit_facts", lambda frozen, commit="HEAD", repo=None: {
            "frozen": COMMIT, "commit": "d" * 40, "ancestor": True,
            "changed": ["results/dev_lk_push/freeze_F2.json", "src/train_gnn.py"]})),
        "files changed since the frozen commit"),
    "run from a changed tree": (lambda push, mp: edit_config(push, RUNS[0], clean=False), "uncommitted changes"),
    "resumed from a changed tree": (lambda push, mp: edit_config(push, RUNS[2], resumes=[{"clean": False}]),
                                    "uncommitted changes"),
    "run not finished": (lambda push, mp: edit_config(push, RUNS[2], finished=False), "did not finish"),
    "runs with another shared drop": (lambda push, mp: edit_config(push, RUNS[2], s5_drop_shared=False),
                                      "differ in s5_drop_shared"),
    "run without its shared drop": (lambda push, mp: edit_config(push, RUNS[1], s5_drop_shared=None),
                                    "do not record s5_drop_shared"),
    "extra file in a run": (lambda push, mp: (push / "outer" / RUNS[0].lstrip("_") / "predictions.csv.gz")
                            .write_bytes(b""), "outside the sealed S5 format"),
    "scoring code changed": (lambda push, mp: mp.setattr(
        ps, "code_changed_since", lambda c, p, repo=None: ["src/push_score.py differs from the frozen commit"]),
        "frozen code"),
    "freeze not committed": (lambda push, mp: mp.setattr(
        ps, "uncommitted", lambda p, repo=None: ["results/dev_lk_push/freeze_F2.json is not committed"]),
        "committed F2 files"),
    "already scored": (lambda push, mp: ((push / "score").mkdir(), (push / "score" / "primary.csv").write_text("x")),
                       "scored once"),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_refuses_before_reading_any_outer_prediction(helps, tmp_path, monkeypatch, case):
    push = copy_world(helps, tmp_path, monkeypatch)
    change, message = REFUSALS[case]
    change(push, monkeypatch)
    read = []
    monkeypatch.setattr(ps, "load_outer", lambda *a, **k: read.append(1))
    monkeypatch.setattr(ps, "load_enet10k", lambda *a, **k: read.append(1))
    with pytest.raises(SystemExit, match=message):
        ps.score(RUNS, samples=helps.samples)
    assert read == []
    assert not (push / "score").exists() or case == "already scored"


def test_a_failure_while_writing_leaves_no_partial_scoring(helps, tmp_path, monkeypatch):
    """The scoring is written all or nothing: git and the input hashes come before the first write,
    and the files go to a staging folder that becomes score/ at the end. A failure on the way
    leaves no score/ (which would block the one scoring for good), and the next call scores."""
    push = copy_world(helps, tmp_path, monkeypatch)

    def no_git(repo=None):
        """git fails (push_io.git_state stops the run)."""
        raise SystemExit("git rev-parse HEAD failed")

    monkeypatch.setattr(push_io, "git_state", no_git)
    with pytest.raises(SystemExit, match="git rev-parse HEAD failed"):
        ps.score(RUNS, samples=helps.samples)
    assert not (push / "score").exists()
    monkeypatch.setattr(push_io, "git_state", lambda repo=None: dict(FAKE_GIT))
    real, calls = push_io.atomic_write, []

    def disk_full(path, data):
        """The third write fails."""
        calls.append(path)
        if len(calls) == 3:
            raise OSError("disk full")
        real(path, data)

    monkeypatch.setattr(push_io, "atomic_write", disk_full)
    with pytest.raises(OSError, match="disk full"):
        ps.score(RUNS, samples=helps.samples)
    assert not (push / "score").exists() and ps.staging_dir().exists()
    monkeypatch.setattr(push_io, "atomic_write", real)
    (push / "score").mkdir()                                     # an empty folder holds no scoring
    tables = ps.score(RUNS, samples=helps.samples)
    assert not ps.staging_dir().exists() and set(tables) >= {"primary", "graph"}
    M = json.loads((push / "score" / "manifest.json").read_text())
    assert set(M["outputs_sha256"]) == {p.name for p in (push / "score").iterdir()} - {"manifest.json"}
    with pytest.raises(SystemExit, match="scored once"):
        ps.score(RUNS, samples=helps.samples)


def test_s5_runs_may_come_from_a_later_commit_that_changes_only_push_outputs(helps, tmp_path, monkeypatch):
    """freeze_F2.json is committed after F2, so the S5 runs are made at a later commit: the gate
    takes it when it changes only push outputs, logs and documents (push_io's S5 commit rule,
    the rule of train_gnn's and matched_enet's S5 gates)."""
    push = copy_world(helps, tmp_path, monkeypatch)
    later = "d" * 40
    for tag in RUNS:
        edit_config(push, tag, commit=later)
    seen = []

    def facts(frozen, commit="HEAD", repo=None):
        """git facts of the later commit: it adds freeze_F2.json and a log only."""
        seen.append((frozen, commit))
        return {"frozen": COMMIT, "commit": later, "ancestor": True,
                "changed": ["results/dev_lk_push/freeze_F2.json", "log/2026-11-20_lk_f2.md"]}

    monkeypatch.setattr(push_io, "commit_facts", facts)
    assert ps.check_gate([ps.as_run_dir(r) for r in RUNS])["commit"] == COMMIT
    assert seen == [(COMMIT, later)] * len(RUNS)


def test_refuses_a_run_that_is_not_an_s5_run(helps, tmp_path, monkeypatch):
    push = copy_world(helps, tmp_path, monkeypatch)
    shutil.copytree(push / "outer" / RUNS[1].lstrip("_"), push / "runs" / RUNS[1].lstrip("_"))
    with pytest.raises(SystemExit, match="S5 runs"):
        ps.score([RUNS[0], push / "runs" / RUNS[1].lstrip("_"), RUNS[2]], samples=helps.samples)


def test_every_outer_test_row_must_be_scored(helps, tmp_path, monkeypatch):
    copy_world(helps, tmp_path, monkeypatch)
    S = helps.samples.copy()
    S.loc["GSM_extra"] = S.iloc[0]                         # one more outer-test row, no prediction
    with pytest.raises(SystemExit, match="does not predict exactly"):
        ps.score(RUNS, samples=S)
    bar = tmp_path / "results" / "elasticnet"              # the bar needs both nested fold seeds
    E = pd.read_csv(bar / "predictions.csv.gz")
    E[E.seed == 0].to_csv(bar / "s0.csv.gz", index=False)
    with pytest.raises(SystemExit, match="lso seeds"):
        ps.score(RUNS, samples=helps.samples, enet10k=[bar / "s0.csv.gz"])
    assert not (tmp_path / "results" / "dev_lk_push" / "score").exists()


def test_the_bar_must_be_the_10k_cpg_elasticnet(helps, tmp_path, monkeypatch):
    push = copy_world(helps, tmp_path, monkeypatch)
    (push.parent / "elasticnet" / "config.json").write_text(json.dumps({"top_k": 2000}))
    with pytest.raises(SystemExit, match="not the 10k-CpG ElasticNet"):
        ps.score(RUNS, samples=helps.samples)


def test_a_secondary_family_config_is_never_scored_as_a_primary_clock(tmp_path, monkeypatch):
    # The GNN winners exist only under a sec_ family (their run-level config_id is shared with the
    # G1 row they copy): they are not found, and nothing is scored.
    S = build_world(tmp_path / "w", effects_helps(), monkeypatch, gnn_families={"A": "sec_signed", "B": "sec_signed"})
    patch_seams(monkeypatch, tmp_path / "w" / "results")
    with pytest.raises(SystemExit, match="in a family of"):
        ps.score(RUNS, samples=S)


def test_anchored_names_every_elasticnet_start():
    def rows(family, residual=False, skip_init=0):
        return pd.DataFrame([{"family": family, "residual": residual,
                              "settings": json.dumps({"skip_init": float(skip_init)})}])

    assert ps.anchored(rows("G3")) and ps.anchored(rows("G1", residual=True)) and ps.anchored(rows("G1", skip_init=1))
    assert ps.anchored(rows("mlp", skip_init=1)) and ps.anchored(rows("mlp", residual=True))
    assert not ps.anchored(rows("G1")) and not ps.anchored(rows("mlp"))


SELECTION_FAULTS = {
    "two winners": ("winners.csv", lambda T: pd.concat([T, T.iloc[:1]]), "two winners"),
    "a missing winner": ("winners.csv", lambda T: T.iloc[1:], "has no"),
    "a missing column": ("winners.csv", lambda T: T.drop(columns="k"), "lacks the columns"),
    "a missing w": ("blend_w.csv", lambda T: T.iloc[1:], "has no"),
    "a w above 1": ("blend_w.csv", lambda T: T.assign(w=T.w + 1.0), "outside"),
    "a unit without a gnn winner": ("winners.csv", lambda T: T.assign(
        status=np.where((T.clock == "gnn") & (T.fold == 3), "no_candidate", T.status)), "without status ok"),
    "a w that waits for reps": ("blend_w.csv", lambda T: T.assign(
        status=np.where(T.fold == 1, "needs_reps", T.status), w=np.where(T.fold == 1, np.nan, T.w)),
        "without status ok"),
    "no fallback flag": ("winners.csv", lambda T: T.drop(columns="gate_fallback"), "lacks the columns"),
    "a blank fallback flag": ("winners.csv", lambda T: T.assign(gate_fallback=np.where(T.fold == 0, np.nan,
                                                                                      T.gate_fallback)),
                              "gate_fallback must be True or False"),
}


@pytest.mark.parametrize("case", list(SELECTION_FAULTS))
def test_the_selection_files_are_checked(helps, tmp_path, monkeypatch, case):
    push = copy_world(helps, tmp_path, monkeypatch)
    name, change, message = SELECTION_FAULTS[case]
    path = push / "selection" / name
    change(pd.read_csv(path, dtype={"config_id": str})).to_csv(path, index=False, lineterminator="\n")
    with pytest.raises(SystemExit, match=message):
        ps.read_selection()


def enet_file(folder: Path, E: pd.DataFrame, **cfg) -> Path:
    """A 10k-CpG ElasticNet predictions file with its config.json (top_k 10,000 plus ``cfg``)."""
    folder.mkdir(parents=True)
    E.to_csv(folder / "predictions.csv.gz", index=False)
    (folder / "config.json").write_text(json.dumps({"top_k": 10000, "seeds": [0, 1, 2], **cfg}))
    return folder / "predictions.csv.gz"


# (change of the predictions, extra config.json keys, also pass the unchanged file, message)
ENET_FAULTS = {
    "folds differ": (lambda E: E.assign(fold=np.where(E.seed == 0, (E.fold + 1) % 5, E.fold)), {}, False,
                     "folds differ"),
    "ages differ": (lambda E: E.assign(age=E.age + 1.0), {}, False, "ages differ"),
    "a sample missing": (lambda E: E.iloc[1:], {}, False, "do not cover"),
    "a quick run": (lambda E: E, {"quick": True}, False, "quick"),
    "another version": (lambda E: E, {"l1_ratio": 0.9}, True, "fit settings"),
    "files disagree": (lambda E: E.assign(pred=E.pred + 1.0), {}, True, "disagree"),
}


@pytest.mark.parametrize("case", list(ENET_FAULTS))
def test_the_10k_cpg_elasticnet_files_are_checked(helps, tmp_path, monkeypatch, case):
    push = copy_world(helps, tmp_path, monkeypatch)
    change, cfg, with_base, message = ENET_FAULTS[case]
    base = push.parent / "elasticnet" / "predictions.csv.gz"
    other = enet_file(tmp_path / "other", change(pd.read_csv(base, dtype={"SampleID": str})), **cfg)
    with pytest.raises(SystemExit, match=message):
        ps.load_enet10k([base, other] if with_base else [other], ps.NESTED_SEEDS, helps.samples)


def test_s5_fits_need_their_outer_predictions_and_all_reps(helps, tmp_path, monkeypatch):
    push = copy_world(helps, tmp_path, monkeypatch)
    run = push / "outer" / RUNS[1].lstrip("_")                 # the MLP: reps 0-2
    path = run / "outer_s0_f0.csv.gz"
    P = pd.read_csv(path, dtype=str, keep_default_na=False)
    P[P.rep != "2"].to_csv(path, index=False, lineterminator="\n")
    with pytest.raises(SystemExit, match="ok row but no outer predictions"):
        ps.score(RUNS, samples=helps.samples)
    # The fit is recorded as failed after all (its last inner_fits.csv row): it is left out, and
    # the 3-rep ensemble of that unit is short.
    fits = run / "inner_fits.csv"
    F = pd.read_csv(fits, dtype=str, keep_default_na=False)
    failed = F[(F.fold_seed == "0") & (F.fold == "0") & (F.rep == "2")].assign(status="exit_5")
    assert len(failed) == 1
    pd.concat([F, failed]).to_csv(fits, index=False, lineterminator="\n")
    with pytest.raises(ValueError, match="lack some of reps"):
        ps.score(RUNS, samples=helps.samples)
    assert not (push / "score").exists()


def test_a_winner_must_match_its_s5_refit(helps, tmp_path, monkeypatch):
    copy_world(helps, tmp_path, monkeypatch)
    winners, blend = ps.read_selection()
    outer = ps.load_outer([ps.as_run_dir(r) for r in RUNS])
    S = helps.samples
    ps.clock_predictions(outer, winners, blend, S)                     # the untouched inputs pass
    other_k = {**winners, (0, 0, "mlp"): {**winners[(0, 0, "mlp")], "k": 5000}}
    with pytest.raises(SystemExit, match="k differs"):
        ps.clock_predictions(outer, other_k, blend, S)
    gnn = (outer.config_id == winners[(0, 0, "gnn")]["config_id"]).to_numpy()
    with pytest.raises(SystemExit, match="has arch"):
        ps.clock_predictions(outer.assign(arch=np.where(gnn, "lgbm", outer.arch)), winners, blend, S)
    assert not (tmp_path / "w" / "results" / "dev_lk_push" / "score").exists()


# ---------------------------------------------------------------------------------------------
# The git checks of the gate, on a temporary repo


def test_git_checks_on_a_temporary_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "results").mkdir()

    def git(*args) -> str:
        r = subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                            "-c", "core.autocrlf=false", *args], capture_output=True, check=True)
        return r.stdout.decode().strip()

    git("init", "-q")
    (repo / "src" / "a.py").write_text("x = 1\n")
    (repo / "results" / "f.json").write_text("{}\n")
    git("add", "src/a.py", "results/f.json")
    git("commit", "-q", "-m", "frozen")
    frozen = git("rev-parse", "HEAD")
    assert ps.code_changed_since(frozen, ["src/a.py"], repo) == []
    assert ps.uncommitted([repo / "results" / "f.json"], repo) == []
    (repo / "src" / "a.py").write_text("x = 2\n")                       # changed after F2, not committed
    assert ps.code_changed_since(frozen, ["src/a.py"], repo) == ["src/a.py differs from the frozen commit"]
    git("commit", "-q", "-am", "later")                                 # committed: still not the frozen code
    assert ps.code_changed_since(frozen, ["src/a.py"], repo) == ["src/a.py differs from the frozen commit"]
    (repo / "src" / "a.py").write_text("x = 1\n")
    git("commit", "-q", "-am", "back")                                  # the frozen code again
    assert ps.code_changed_since(frozen, ["src/a.py"], repo) == []
    assert ps.code_changed_since(frozen, ["src/b.py"], repo) == ["src/b.py is not in the frozen commit"]
    assert "is not in" in ps.code_changed_since("f" * 40, ["src/a.py"], repo)[0]
    git("checkout", "-q", "-b", "side", frozen)
    (repo / "src" / "c.py").write_text("y = 1\n")
    git("add", "src/c.py")
    git("commit", "-q", "-m", "side")
    side = git("rev-parse", "HEAD")
    git("checkout", "-q", "-")
    assert "HEAD does not descend from the frozen commit" in ps.code_changed_since(side, ["src/a.py"], repo)[0]
    (repo / "results" / "g.json").write_text("{}\n")                    # not committed
    (repo / "results" / "f.json").write_text("{\"a\": 1}\n")             # changed
    assert ps.uncommitted([repo / "results" / "f.json", repo / "results" / "g.json"], repo) == [
        "results/g.json is not committed", "results/f.json has uncommitted changes"]
    assert "outside the repo" in ps.uncommitted([tmp_path / "elsewhere.json"], repo)[0]
