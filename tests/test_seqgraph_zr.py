"""Toy-data tests for the zr sequence-context, sequence-graph and simulation scripts (no data folder)."""

from __future__ import annotations

import struct
from types import SimpleNamespace

import numpy as np
import pandas as pd

import alphagenome_probe_zr as agp
import methyl_dynamics_sim_zr as sim
import mqtl_check_zr as mq
import seq_context_zr as sc
import seqgraph_check_zr as sg

CODE = {"T": 0, "C": 1, "A": 2, "G": 3}


def write_2bit(path, seqs: dict[str, str]) -> None:
    """Write a version-0 .2bit file by hand (N runs become N blocks, no mask blocks)."""
    names = list(seqs)
    header = struct.pack("<IIII", 0x1A412743, 0, len(names), 0)
    index_len = sum(1 + len(n) + 4 for n in names)
    offset, records, index = 16 + index_len, [], b""
    for n in names:
        s = seqs[n]
        runs = [(i, 1) for i, ch in enumerate(s) if ch == "N"]
        packed = bytearray()
        codes = [CODE.get(ch, 0) for ch in s] + [0] * (-len(s) % 4)
        for i in range(0, len(codes), 4):
            a, b, c, d = codes[i:i + 4]
            packed.append((a << 6) | (b << 4) | (c << 2) | d)
        rec = struct.pack("<II", len(s), len(runs))
        rec += b"".join(struct.pack("<I", r[0]) for r in runs) + b"".join(struct.pack("<I", r[1]) for r in runs)
        rec += struct.pack("<II", 0, 0) + bytes(packed)
        index += bytes([len(n)]) + n.encode() + struct.pack("<I", offset)
        records.append(rec)
        offset += len(rec)
    path.write_bytes(header + index + b"".join(records))


def test_twobit_reader_round_trip(tmp_path):
    """The reader returns the bases we wrote, with N blocks as code 4."""
    seqs = {"chrA": "ACGTNNCGA", "chrB": "CGCGCGT"}
    write_2bit(tmp_path / "toy.2bit", seqs)
    tb = sc.TwoBit(tmp_path / "toy.2bit")
    for name, s in seqs.items():
        expect = [CODE.get(ch, 4) if ch != "N" else 4 for ch in s]
        assert tb.codes(name).tolist() == expect


def test_window_counts_and_features():
    """CG counts in a window, the CG sanity flag and the o/e ratio on a hand example."""
    seq = np.array([CODE[c] for c in "ACGTTCGACGAA"], np.uint8)   # CGs start at 1, 5, 8
    f = sc.chrom_features(seq, np.array([1, 5, 8]))
    assert f["is_cg"].tolist() == [1, 1, 1]
    assert sc.window_counts(np.array([0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0], bool), np.array([5]), 3)[0] == 2
    assert f["cpg_100"].tolist() == [3, 3, 3]                     # whole toy chromosome in window
    n_c, n_g = 3, 3
    assert np.isclose(f["oe_500"][0], 3 * 12 / (n_c * n_g))


def test_simulation_graph_helpers():
    """Region graph, rewiring keeps every degree, neighbour mean on a two-node graph."""
    rng = np.random.default_rng(0)
    A = sim.region_graph(4, 3)
    assert A.sum() == 4 * 3 * 2 and np.all(np.diag(A) == 0)
    R = sim.rewire(A, rng)
    assert np.array_equal(R.sum(0), A.sum(0)) and np.all(R == R.T) and np.all(np.diag(R) == 0)
    X = np.array([[1.0, 3.0, 5.0]])
    A2 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    assert sim.neighbour_mean(X, A2).tolist() == [[3.0, 1.0, 5.0]]


def test_bulk_simulation_drifts_towards_half():
    """Independent symmetric flips move low sites up and high sites down with age."""
    rng = np.random.default_rng(1)
    rates = {"beta0": np.array([0.1, 0.9]), "up": np.array([0.02, 0.02]), "down": np.array([0.02, 0.02])}
    young = sim.simulate_bulk(np.array([1] * 50), np.ones(50), rates, 1, 0.0, 200, rng).mean(0)
    old = sim.simulate_bulk(np.array([90] * 50), np.ones(50), rates, 1, 0.0, 200, rng).mean(0)
    assert old[0] > young[0] + 0.2 and old[1] < young[1] - 0.2


def test_region_members_and_group_mean():
    """Genomic neighbours within the window, excluding the CpG itself, and their mean."""
    tab = pd.DataFrame({"chrom": ["chr1"] * 4 + ["chr2"], "pos": [100, 600, 5000, 1100, 100]})
    mem = sg.region_members(tab, np.array([0, 4]), 1000)
    assert sorted(mem[0].tolist()) == [1, 3] and mem[1].tolist() == []
    A = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    col_of = {i: i for i in range(5)}
    M = sg.group_mean(A, col_of, mem, A[:, [0, 4]])
    assert M.tolist() == [[3.0, 5.0]]                              # mean of cols 1, 3; col 4 keeps own


def test_tile_covers_every_cpg_once():
    """AlphaGenome tiling: every CpG lands in exactly one interval of the given step."""
    tab = pd.DataFrame({"chrom": ["chr1"] * 5 + ["chr2"] * 2, "pos": [10, 50, 120, 400, 401, 5, 999]})
    chunks = agp.tile(tab, 100)
    got = np.sort(np.concatenate([c[3] for c in chunks]))
    assert got.tolist() == list(range(7))
    for chrom, lo, hi, idx in chunks:
        assert (tab.loc[idx, "chrom"] == chrom).all() and tab.loc[idx, "pos"].between(lo, hi - 1).all()


class FakeAlphaGenome:
    """Stand-in for the API client: value at base i is i / 1e7; fails from call ``fail_from`` on."""

    def __init__(self, fail_from: int | None = None):
        self.calls, self.fail_from = 0, fail_from

    def predict_interval(self, iv, requested_outputs, condition):
        """Return a TrackData-like object for the interval, or raise once the failure point is hit."""
        self.calls += 1
        if self.fail_from is not None and self.calls >= self.fail_from:
            raise ConnectionError("fake outage")
        vals = (iv.start + np.arange(iv.end - iv.start))[:, None] / 1e7 * np.array([1.0, 2.0])
        meta = pd.DataFrame({"name": [f"{condition}_WGBS", f"{condition}_snmC"], "strand": [".", "."]})
        return SimpleNamespace(methylation=SimpleNamespace(values=vals, metadata=meta, resolution=1))


def test_alphagenome_queries_resume_after_an_interruption(tmp_path):
    """A run stopped by repeated failures keeps its parts; the rerun calls only the rest."""
    tab = pd.DataFrame({"cpg": [f"cg{i}" for i in range(6)], "chrom": ["chr1"] * 4 + ["chr2"] * 2,
                        "pos": [100_000, 2_500_000, 2_600_000, 5_000_000, 300_000, 4_000_000]})
    chunks = agp.tile(tab, agp.WINDOW - 2 * agp.EDGE)
    conds = ["A:1", "B:2"]
    make = lambda c, s, e: SimpleNamespace(chrom=c, start=s, end=e)   # noqa: E731
    n_parts = len(chunks) * len(conds)
    ref = tmp_path / "ref"
    assert agp.run_queries(FakeAlphaGenome(), tab, chunks, conds, ref, make, ["M"], 0, 2, 0) == (n_parts, 0)

    out = tmp_path / "run"
    first = FakeAlphaGenome(fail_from=4)                               # calls 1-3 work, then outage
    try:
        agp.run_queries(first, tab, chunks, conds, out, make, ["M"], 0, 2, 0)
        raise AssertionError("the outage should stop the run")
    except RuntimeError:
        pass
    assert len(list((out / "parts").glob("*.csv.gz"))) == 3 and not (out / "methylation_at_cpgs.csv.gz").exists()
    second = FakeAlphaGenome()
    assert agp.run_queries(second, tab, chunks, conds, out, make, ["M"], 0, 2, 0) == (n_parts - 3, 3)
    assert second.calls == n_parts - 3
    a = pd.read_csv(ref / "methylation_at_cpgs.csv.gz")
    b = pd.read_csv(out / "methylation_at_cpgs.csv.gz")
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == len(tab) * len(conds) * 2 and len(pd.read_csv(out / "calls.csv")) == n_parts
    assert not list(out.rglob("*.tmp"))


def test_alphagenome_windows_stay_inside_chromosomes(tmp_path):
    """Windows near either chromosome end are shifted inside and still cover their CpGs."""
    lengths = {"chrA": 3_000_000}
    for lo in [10, 1_000_000, 2_990_000]:
        hi = lo + agp.WINDOW - 2 * agp.EDGE
        s, e = agp.window("chrA", lo, hi, lengths)
        assert 0 <= s and e <= lengths["chrA"] and e - s == agp.WINDOW
        assert s <= lo and min(hi, lengths["chrA"]) <= e
    write_2bit(tmp_path / "toy.2bit", {"chrA": "ACGT" * 5, "chrB": "CG"})
    assert agp.chrom_lengths(tmp_path / "toy.2bit") == {"chrA": 20, "chrB": 2}


def toy_inputs(seed: int = 0):
    """A small matrix with cohorts, ages, a fake sequence table and outer folds."""
    rng = np.random.default_rng(seed)
    n_coh, per, p = 30, 10, 300          # 20 training cohorts: enough for 6 balanced groups
    cohorts = np.repeat(np.arange(n_coh), per)
    age = rng.uniform(20, 80, n_coh * per)
    w = rng.normal(0, 0.01, p)
    X = (0.5 + np.outer(age - 50, w) + rng.normal(0, 0.05, (n_coh * per, p))).astype(np.float32)
    X[rng.random(X.shape) < 0.02] = np.nan
    tab = pd.DataFrame({"chrom": [f"chr{1 + j % 4}" for j in range(p)], "pos": rng.integers(0, 20_000, p),
                        **{c: rng.random(p) for c in sg.SEQ_COLS}})
    tab["chrom_num"] = tab["chrom"].str.replace("chr", "").astype(int)
    return X, tab, age, cohorts.astype(str), np.arange(len(age)).astype(str), cohorts % 3


def test_fold_check_never_reads_the_outer_test_fold():
    """Outer-test rows set to inf (and their ages to NaN) give identical outputs."""
    X, tab, age, cohorts, donors, fold_ids = toy_inputs()
    args = SimpleNamespace(k=30, max_missing=0.1, window=2000, knn=5, threshold=0.3, max_degree=5,
                           n_alphas=5, cv_folds=3, max_iter=500, jobs=1)
    a = sg.fold_check(X, tab, age, cohorts, donors, fold_ids, 0, 0, args)
    X2, age2 = X.copy(), age.copy()
    X2[fold_ids == 0], age2[fold_ids == 0] = np.inf, np.nan
    b = sg.fold_check(X2, tab, age2, cohorts, donors, fold_ids, 0, 0, args)
    assert a[0] == b[0]
    assert pd.DataFrame(a[1]).equals(pd.DataFrame(b[1]))
    pd.testing.assert_frame_equal(pd.DataFrame(a[2]).drop(columns="time_s"), pd.DataFrame(b[2]).drop(columns="time_s"))


def test_mqtl_flags_and_screen():
    """Flags need a significant cis hit with a large enough effect; the screen skips flagged CpGs."""
    godmc = pd.DataFrame({"cpg": ["a", "b", "c"], "n_cis_sig": [2, 1, 0], "max_abs_beta_cis": [0.8, 0.2, np.nan]})
    flags = mq.mqtl_flags(godmc, ["a", "b", "c", "d"], 0.5)
    assert flags.tolist() == [True, False, False, False]
    corr = np.array([0.9, 0.8, 0.1, 0.5])
    miss = np.zeros(4)
    assert mq.ranked_screen(miss, corr, 0.1, ~flags, 2).tolist() == [1, 3]


def test_godmc_summary_thresholds():
    """cis needs p < 1e-8, trans p < 1e-14; clumped counted among significant cis records only."""
    import godmc_api_zr as gd
    recs = [{"cistrans": True, "pval": 1e-10, "beta_a1": -0.6, "clumped": True},
            {"cistrans": True, "pval": 1e-5, "beta_a1": 0.9, "clumped": True},
            {"cistrans": False, "pval": 1e-15, "beta_a1": 0.1, "clumped": False},
            {"cistrans": False, "pval": 1e-10, "beta_a1": 0.1, "clumped": False}]
    s = gd.summarize("cgX", recs)
    assert (s["n_cis_sig"], s["n_cis_clumped"], s["max_abs_beta_cis"], s["n_trans_sig"]) == (1, 1, 0.6, 1)
    assert gd.summarize("cgY", [])["n_cis_sig"] == 0


def test_villicana_summary_r2_and_chunk_merge():
    """r2 = z^2/(z^2+n); FDR filter; cis and trans counted apart; a CpG split across chunks merges."""
    import villicana_mqtl_zr as vm
    rows = pd.DataFrame({"CpG": ["a", "a", "a", "b", "c"], "type": ["cis", "cis", "trans", "cis", "trans"],
                         "beta": [0.3, -2.0, 0.1, 1.0, 0.5], "se": [0.1, 0.1, 0.01, 0.1, 0.01],
                         "p-value": [1e-9, 1e-80, 1e-20, 1e-15, 1e-30], "n_samples": [91, 400, 100, 100, 100],
                         "FDR": [0.01, 0.001, 0.01, 0.2, 0.01]})
    one = vm.combine([vm.summarize_chunk(rows)])
    two = vm.combine([vm.summarize_chunk(rows.iloc[:2]), vm.summarize_chunk(rows.iloc[2:])])
    pd.testing.assert_frame_equal(one.sort_index(), two.sort_index(), check_dtype=False)
    assert one.loc["a", "n_cis_sig"] == 2 and one.loc["a", "n_trans_sig"] == 1
    assert np.isclose(one.loc["a", "max_r2_cis"], 400 / 800) and one.loc["a", "max_abs_beta_cis"] == 2.0
    assert "b" not in one.index                                         # FDR 0.2 is dropped
    assert one.loc["c", "n_cis_sig"] == 0 and one.loc["c", "n_trans_sig"] == 1
    flags = mq.mqtl_flags(one.rename_axis("cpg").reset_index(), ["a", "b", "c"], 0.10, "max_r2_cis")
    assert flags.tolist() == [True, False, False]


def test_mqtl_fold_check_never_reads_the_outer_test_fold():
    """Outer-test rows set to inf (and their ages to NaN) give identical outputs."""
    X, _, age, cohorts, donors, fold_ids = toy_inputs(1)
    flags = np.zeros(X.shape[1], bool)
    flags[::7] = True
    args = SimpleNamespace(k=30, max_missing=0.1, n_alphas=5, cv_folds=3, max_iter=500, jobs=1)
    a = mq.fold_check(X, flags, age, cohorts, donors, fold_ids, 0, 0, args)
    X2, age2 = X.copy(), age.copy()
    X2[fold_ids == 0], age2[fold_ids == 0] = np.inf, np.nan
    b = mq.fold_check(X2, flags, age2, cohorts, donors, fold_ids, 0, 0, args)
    assert a[0] == b[0] and a[1] == b[1]


def test_mqtl_restrict_to_looked_up():
    """Unanalysed CpGs stop the run by default; with the option they are left out of every screen."""
    X, _, age, cohorts, donors, fold_ids = toy_inputs(2)
    flags = np.zeros(X.shape[1], bool)
    flags[::7] = True
    looked = np.ones(X.shape[1], bool)
    looked[::5] = False
    args = SimpleNamespace(k=30, max_missing=1.0, n_alphas=5, cv_folds=3, max_iter=500, jobs=1)
    try:
        mq.fold_check(X, flags, age, cohorts, donors, fold_ids, 0, 0, args, looked)
        raise AssertionError("an unanalysed screened CpG should stop the run")
    except RuntimeError:
        pass
    args.restrict_to_looked_up = True
    seen = []
    orig = mq.ranked_screen
    mq.ranked_screen = lambda *a: seen.append(orig(*a)) or seen[-1]
    try:
        ov, mae = mq.fold_check(X, flags, age, cohorts, donors, fold_ids, 0, 0, args, looked)
    finally:
        mq.ranked_screen = orig
    assert all(looked[c].all() for c in seen[1:]) and ov["n_usual_screen_not_analysed"] > 0
    assert {m["screen"] for m in mae} == {"all", "no_mqtl", "random_drop"}
    assert next(m for m in mae if m["screen"] == "no_mqtl")["n_mqtl"] == 0


def toy_ag_long(cpgs, seed: int = 0) -> pd.DataFrame:
    """A long AlphaGenome table: 3 conditions x 2 tracks per CpG, values at the C and the G."""
    rng = np.random.default_rng(seed)
    rows = []
    for cond in ("UBERON:0000178_CL:0000094", "UBERON:0000178_CL:0000624", "UBERON:0000178_CL:0001054"):
        for assay in ("WGBS", "snmC-seq3"):
            v = rng.random(len(cpgs))
            rows.append(pd.DataFrame({"cpg": cpgs, "condition": cond, "track": f"{cond}_{assay}",
                                      "strand": ".", "at_c": v, "at_g": v + 0.01}))
    return pd.concat(rows, ignore_index=True)


def test_ag_prior_features_match_the_sequence_prior():
    """9 features in matrix order; the 'hand' prior equals seqgraph's fit_prior; missing CpGs stop."""
    import alphagenome_prior_zr as apz
    _, tab, *_ = toy_inputs()
    cpgs = [f"cg{j:05d}" for j in range(len(tab))]
    long = toy_ag_long(cpgs)
    ag = apz.ag_features(long.sample(frac=1, random_state=0), cpgs)
    assert list(ag.index) == cpgs and ag.shape[1] == 9 and not ag.isna().any().any()
    one = long[long["cpg"] == cpgs[3]]
    cond_means = one.assign(v=(one.at_c + one.at_g) / 2).groupby("condition")["v"].mean()
    assert np.isclose(ag.loc[cpgs[3], "ag_mean"], cond_means.mean())
    assert np.isclose(ag.loc[cpgs[3], "ag_celltype_sd"], cond_means.std(ddof=0))
    target, eligible = np.random.default_rng(1).random(len(tab)), np.ones(len(tab), bool)
    a = apz.fit_prior_cols(tab[sg.SEQ_COLS].to_numpy(np.float64), tab["chrom_num"].to_numpy(), target, eligible, 0)
    assert np.allclose(a, sg.fit_prior(tab, target, eligible, 0))
    try:
        apz.ag_features(long[long["cpg"] != cpgs[0]], cpgs)
        raise AssertionError("a CpG without AlphaGenome values should stop the run")
    except RuntimeError:
        pass


def test_ag_prior_never_reads_the_outer_test_fold():
    """Outer-test rows set to inf (ages NaN) give identical prior metrics and MAE."""
    import alphagenome_prior_zr as apz
    X, tab, age, cohorts, donors, fold_ids = toy_inputs()
    cpgs = [f"cg{j:05d}" for j in range(len(tab))]
    ag = apz.ag_features(toy_ag_long(cpgs), cpgs)
    args = SimpleNamespace(k=30, max_missing=0.1, n_alphas=5, cv_folds=3, max_iter=500, jobs=1)
    a = apz.fold_check(X, tab, ag, age, cohorts, donors, fold_ids, 0, 0, args)
    X2, age2 = X.copy(), age.copy()
    X2[fold_ids == 0], age2[fold_ids == 0] = np.inf, np.nan
    b = apz.fold_check(X2, tab, ag, age2, cohorts, donors, fold_ids, 0, 0, args)
    assert pd.DataFrame(a[0]).equals(pd.DataFrame(b[0])) and pd.DataFrame(a[1]).equals(pd.DataFrame(b[1]))
    assert {r["features"] for r in a[0]} == set(apz.SETS)
    assert {m["features"] for m in a[1]} == {"x"} | {f"x_prior_{s}" for s in apz.MAE_SETS}


def toy_e2g_graphs(tab: pd.DataFrame, seed: int = 0) -> dict:
    """Blood and all640 toy graphs: CpGs sit in enhancers of a few genes on their chromosome."""
    import e2g_graph_zr as eg
    rng = np.random.default_rng(seed)
    links = []
    for c in tab["chrom"].unique():
        for g in range(4):
            s = int(rng.integers(0, 18_000))
            for cond in ("UBERON:0000178_CL:1", "UBERON:0000178_CL:2", "UBERON:0002048_CL:3"):
                links.append({"condition": cond, "chromosome": c, "enhancer_start": s, "enhancer_end": s + 1500,
                              "gene_id": f"G{c}_{g}"})
    links = pd.DataFrame(links)
    out = {}
    for name, sub in (("blood", links[links["condition"].str.startswith(eg.BLOOD)]), ("all640", links)):
        M = eg.membership(eg.cpg_gene_table(sub, tab), len(tab))
        out[name] = (M, eg.neighbours(M))
    return out


def test_e2g_table_relabel_and_members():
    """CpGs map to enhancers by [start, end); relabelling keeps the degree sequence and coverage."""
    import e2g_graph_zr as eg
    tab = pd.DataFrame({"chrom": ["chr1"] * 5 + ["chr2"], "pos": [10, 99, 100, 150, 300, 120]})
    links = pd.DataFrame({"condition": ["a", "b", "a", "a"], "chromosome": ["chr1", "chr1", "chr1", "chr2"],
                          "enhancer_start": [100, 100, 140, 0], "enhancer_end": [151, 151, 301, 50],
                          "gene_id": ["g1", "g1", "g2", "g3"]})
    t = eg.cpg_gene_table(links, tab)
    assert list(map(tuple, t[["row", "gene_id", "n_conditions"]].to_numpy())) == \
        [(2, "g1", 2), (3, "g1", 2), (3, "g2", 1), (4, "g2", 1)]
    A = eg.neighbours(eg.membership(t, len(tab)))
    assert eg.members_of(A, np.array([2, 3, 4, 0])) [1].tolist() == [2, 4]
    _, tab2, *_ = toy_inputs()
    M, A = toy_e2g_graphs(tab2)["blood"]
    covered = np.flatnonzero(np.diff(M.indptr) > 0)
    perm = eg.relabel(A, covered, np.random.default_rng(0))
    assert sorted(perm[covered]) == sorted(covered) and (perm[np.setdiff1d(np.arange(len(tab2)), covered)]
                                                         == np.setdiff1d(np.arange(len(tab2)), covered)).all()
    allc = np.arange(len(tab2))
    deg = [len(m) for m in eg.members_of(A, allc)]
    deg_rel = [len(m) for m in eg.members_of(A, allc, perm)]
    assert sorted(deg) == sorted(deg_rel) and deg != deg_rel
    rel = eg.members_of(A, allc, perm)
    assert all(j not in m for j, m in enumerate(rel))


def test_e2g_check_never_reads_the_outer_test_fold():
    """Outer-test rows set to inf (ages NaN) give identical outputs; all arms are scored."""
    import e2g_graph_zr as eg
    X, tab, age, cohorts, donors, fold_ids = toy_inputs()
    graphs = toy_e2g_graphs(tab)
    args = SimpleNamespace(k=30, max_missing=0.1, window=2000, n_alphas=5, cv_folds=3, max_iter=500, jobs=1)
    a = eg.fold_check(X, tab, graphs, age, cohorts, donors, fold_ids, 0, 0, args)
    X2, age2 = X.copy(), age.copy()
    X2[fold_ids == 0], age2[fold_ids == 0] = np.inf, np.nan
    b = eg.fold_check(X2, tab, graphs, age2, cohorts, donors, fold_ids, 0, 0, args)
    assert pd.DataFrame(a[0]).equals(pd.DataFrame(b[0])) and pd.DataFrame(a[1]).equals(pd.DataFrame(b[1]))
    pd.testing.assert_frame_equal(pd.DataFrame(a[2]).drop(columns="time_s"), pd.DataFrame(b[2]).drop(columns="time_s"))
    assert {m["features"] for m in a[2]} == {"x"} | {f"x+{n}" for n in eg.ARMS}
    assert next(c for c in a[1] if c["arm"] == "e2g")["n_with_neighbours"] > 0


def test_e2g_region_arm_matches_seqgraph():
    """The blocked neighbour means equal seqgraph's group_mean for the region arm."""
    import e2g_graph_zr as eg
    from baseline_elasticnet import prepare_design
    X, tab, *_ = toy_inputs()
    rows, cols = np.arange(0, 200), np.arange(0, 300, 7)
    fill = np.nanmean(X[rows].astype(np.float64), axis=0)   # float64, as nested_feature_stats
    mem = sg.region_members(tab, cols, 2000)
    means = eg.blocked_means(X, rows, fill, {"region": mem}, chunk=64)[0]["region"]
    allc = np.unique(np.concatenate(mem + [cols]))
    A = prepare_design(X, rows, allc, fill[allc], device="cpu")[0].double().numpy()
    own = A[:, np.searchsorted(allc, cols)]
    ref = sg.group_mean(A, {c: i for i, c in enumerate(allc)}, mem, own)
    has = np.array([len(m) > 0 for m in mem])
    assert has.any() and np.allclose(means[:, has], ref[:, has], atol=1e-10)
