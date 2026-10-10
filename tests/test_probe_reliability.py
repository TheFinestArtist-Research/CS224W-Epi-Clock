"""Tests for the per-probe reliability (ICC) table and loader (src/probe_reliability.py).

The unit tests build tiny .xlsx / .zip files and a tiny training matrix in
memory or in a temporary folder, so they run without the downloads. The last
test checks the real processed table and is skipped when it has not been
built yet.

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe -m pytest -q tests/test_probe_reliability.py
"""

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import probe_reliability as pr  # noqa: E402

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
RELS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def write_xlsx(path: Path, shared: list[str], rows_xml: str) -> None:
    """Write a minimal one-sheet .xlsx (only the parts our reader needs)."""
    workbook = (f'<workbook xmlns="{MAIN}" xmlns:r="{RELS}"><sheets>'
                f'<sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>')
    rels = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml" Type="worksheet"/></Relationships>')
    sst = f'<sst xmlns="{MAIN}">' + "".join(f"<si><t>{s}</t></si>" for s in shared) + "</sst>"
    sheet = f'<worksheet xmlns="{MAIN}"><sheetData>{rows_xml}</sheetData></worksheet>'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", workbook)
        z.writestr("xl/_rels/workbook.xml.rels", rels)
        z.writestr("xl/sharedStrings.xml", sst)
        z.writestr("xl/worksheets/sheet1.xml", sheet)


def test_read_xlsx_columns_skips_title_and_handles_gaps(tmp_path):
    # shared strings: 0 title, 1-3 header names, 4-5 CpG names
    shared = ["Table title", "cpg", "ICC", "note", "cg00000001", "cg00000002"]
    rows = (
        '<row r="1"><c r="A1" t="s"><v>0</v></c></row>'
        '<row r="3"><c r="B3" t="s"><v>1</v></c><c r="C3" t="s"><v>3</v></c><c r="D3" t="s"><v>2</v></c></row>'
        '<row r="4"><c r="B4" t="s"><v>4</v></c><c r="D4"><v>0.75</v></c></row>'  # note (C) is empty
        '<row r="5"><c r="B5" t="s"><v>5</v></c><c r="C5" t="inlineStr"><is><t>x</t></is></c>'
        '<c r="D5"><v>-1.5E-2</v></c></row>'
        '<row r="6"></row>'  # blank row is skipped
    )
    path = tmp_path / "t.xlsx"
    write_xlsx(path, shared, rows)
    df = pr.read_xlsx_columns(path, ["cpg", "ICC", "note"])
    assert df["cpg"].tolist() == ["cg00000001", "cg00000002"]
    assert df["ICC"].tolist() == ["0.75", "-1.5E-2"]
    assert df["note"].tolist() == [None, "x"]
    with pytest.raises(ValueError):
        pr.read_xlsx_columns(path, ["cpg", "missing header"])


def test_xml_entities_are_refused(tmp_path):
    """defusedxml refuses entity declarations (billion-laughs style payloads) in a downloaded .xlsx."""
    from defusedxml import EntitiesForbidden
    path = tmp_path / "bomb.xlsx"
    write_xlsx(path, ["cpg"], '<row r="1"><c r="A1" t="s"><v>0</v></c></row>')
    bomb = ('<?xml version="1.0"?><!DOCTYPE sst [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
            f'<sst xmlns="{MAIN}"><si><t>&b;</t></si></sst>')
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("xl/sharedStrings2.xml", bomb)
    # rewrite the archive with the payload as the shared-strings part
    members = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            members[name] = z.read(name)
    members["xl/sharedStrings.xml"] = members.pop("xl/sharedStrings2.xml")
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    with pytest.raises(EntitiesForbidden):
        pr.read_xlsx_columns(path, ["cpg"])


def test_zip_members_are_size_checked(tmp_path, monkeypatch):
    outer = tmp_path / "supplementaryFiles"
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("ICC_values.csv", "x" * 5000)
    monkeypatch.setattr(pr, "MAX_MEMBER_BYTES", 1000)
    with pytest.raises(ValueError, match="limit"):
        pr.bose_csv_bytes(outer)


def test_column_index():
    assert [pr._column_index(r) for r in ("A1", "B12", "Z3", "AA7", "AB1")] == [0, 1, 25, 26, 27]


def test_single_measure_icc_spearman_brown_roundtrip():
    icc1 = np.array([-0.1, 0.0, 0.2, 0.5, 0.9, 1.0])
    icc2 = 2 * icc1 / (1 + icc1)  # ICC of the mean of 2 measures
    assert np.allclose(pr.single_measure_icc(icc2, k=2), icc1)
    assert np.allclose(pr.single_measure_icc(icc1, k=1), icc1)  # single-measure sources unchanged


def test_tidy_clips_keeps_cg_only_and_drops_duplicates():
    raw = pd.DataFrame({"cpg": ["cg00000001", "cg00000002", "cg00000002", "ch.1.123R", "rs123", "cg00000003"],
                        "icc_raw": [-0.2, 0.5, 0.9, 0.4, 0.4, np.nan],
                        "mean_beta": [0.5] * 6, "sd_beta": [0.1] * 6})
    out = pr.tidy(raw, "sugden")
    assert out["cpg"].tolist() == ["cg00000001", "cg00000002"]  # first duplicate kept, NaN ICC dropped
    assert out["icc_raw"].tolist() == pytest.approx([-0.2, 0.5])
    assert out["icc"].tolist() == pytest.approx([0.0, 0.5])  # clipped to [0, 1]
    assert out["icc_single"].tolist() == pytest.approx([0.0, 0.5 / 1.5])  # Sugden: k = 2
    # error SD = sd_beta * sqrt(1 - icc_single): ICC 0 -> all variance is error; 1/3 -> sqrt(2/3) of it
    assert out["error_sd"].tolist() == pytest.approx([0.1, 0.1 * np.sqrt(2 / 3)], rel=1e-6)
    assert (out["source"] == "sugden").all()
    assert out["qc_fail"].isna().all()
    bose = pr.tidy(pd.DataFrame({"cpg": ["cg00000001"], "icc_raw": [0.4], "qc_fail": [True]}), "bose")
    assert np.isnan(bose["error_sd"].iloc[0])  # Bose publishes no SD


def test_parse_bose_finds_csv_inside_nested_zip(tmp_path):
    csv = ("ilmnid(CpG site),chromosome number,bp(base pair: position of CpG site),ICC value,"
           "SD of ICC value,QC_drop (1 indicates sites which did not pass our quality control)\r\n"
           "cg00000029,16,53468112,0.647,0.05,0\r\ncg00000321,8,41167802,0.748,0.04,1\r\n")
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("ICC_values.csv", csv)
    outer = tmp_path / "supplementaryFiles"
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("figure.jpg", b"not a table")
        z.writestr("12859_2014_6587_MOESM2_ESM.zip", inner.getvalue())
    df = pr.parse_bose(outer)
    assert df["cpg"].tolist() == ["cg00000029", "cg00000321"]
    assert df["icc_raw"].tolist() == pytest.approx([0.647, 0.748])
    assert df["qc_fail"].tolist() == [False, True]


def test_load_probe_reliability_reindexes_and_filters_source(tmp_path):
    a = pr.tidy(pd.DataFrame({"cpg": ["cg00000001", "cg00000002"], "icc_raw": [-0.1, 0.6]}), "sugden")
    b = pr.tidy(pd.DataFrame({"cpg": ["cg00000002", "cg00000003"], "icc_raw": [0.2, 0.3]}), "zhang")
    table = pd.concat([a, b], ignore_index=True)
    table["source"] = table["source"].astype("category")
    path = tmp_path / "rel.parquet"
    table.to_parquet(path, index=False)

    cpgs = ["cg00000003", "cg00000002", "cg00000001", "cg99999999"]
    s = pr.load_probe_reliability(cpgs, source="sugden", path=path)
    assert list(s.index) == cpgs and s.name == "icc_sugden"
    assert np.isnan(s["cg00000003"]) and np.isnan(s["cg99999999"])  # not in this source -> NaN
    assert s["cg00000002"] == pytest.approx(0.6) and s["cg00000001"] == 0.0  # clipped
    raw = pr.load_probe_reliability(cpgs, source="sugden", value="icc_raw", path=path)
    assert raw["cg00000001"] == pytest.approx(-0.1)
    z = pr.load_probe_reliability(cpgs, source="zhang", path=path)
    assert z["cg00000002"] == pytest.approx(0.2) and np.isnan(z["cg00000001"])
    with pytest.raises(ValueError):
        pr.load_probe_reliability(cpgs, source="nope", path=path)
    with pytest.raises(ValueError):
        pr.load_probe_reliability(cpgs, value="nope", path=path)
    with pytest.raises(ValueError):
        pr.load_probe_reliability(cpgs, source="sugden", drop_qc_fail=True, path=path)  # no QC flag there


def test_load_error_sd_and_drop_qc_fail(tmp_path):
    a = pr.tidy(pd.DataFrame({"cpg": ["cg00000001", "cg00000002"], "icc_raw": [0.0, 0.75],
                              "sd_beta": [0.02, 0.2]}), "zhang")
    b = pr.tidy(pd.DataFrame({"cpg": ["cg00000001", "cg00000002"], "icc_raw": [0.5, 0.9],
                              "qc_fail": [False, True]}), "bose")
    table = pd.concat([a, b], ignore_index=True)
    table["source"] = table["source"].astype("category")
    path = tmp_path / "rel.parquet"
    table.to_parquet(path, index=False)
    cpgs = ["cg00000001", "cg00000002"]
    e = pr.load_probe_reliability(cpgs, source="zhang", value="error_sd", path=path)
    assert e.tolist() == pytest.approx([0.02, 0.1], rel=1e-6) and e.name == "error_sd_zhang"
    assert pr.load_probe_reliability(cpgs, source="bose", value="error_sd", path=path).isna().all()
    kept = pr.load_probe_reliability(cpgs, source="bose", path=path)
    dropped = pr.load_probe_reliability(cpgs, source="bose", path=path, drop_qc_fail=True)
    assert kept.tolist() == pytest.approx([0.5, 0.9])
    assert dropped["cg00000001"] == pytest.approx(0.5) and np.isnan(dropped["cg00000002"])
    # a table written before error_sd existed: the loader computes it from sd_beta and icc_single
    old = tmp_path / "old.parquet"
    table.drop(columns="error_sd").to_parquet(old, index=False)
    e_old = pr.load_probe_reliability(cpgs, source="zhang", value="error_sd", path=old)
    assert e_old.tolist() == pytest.approx(e.tolist())


def test_verify_download_checks_hash_and_bose_table(tmp_path):
    f = tmp_path / "8yvdu"
    f.write_bytes(b"some bytes")
    good = {"8yvdu": {"sha256": pr.sha256_file(f)}}
    assert pr.verify_download("sugden", f, good) == []
    with pytest.warns(UserWarning, match="SHA-256"):
        assert len(pr.verify_download("sugden", f, {"8yvdu": {"sha256": "0" * 64}})) == 1
    with pytest.warns(UserWarning, match="not in manifest"):
        pr.verify_download("sugden", f, {})
    outer = tmp_path / "supplementaryFiles"
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("ICC_values.csv", "ilmnid,ICC value,QC_drop\ncg00000029,0.6,0\n")
    with pytest.warns(UserWarning, match="expected 22,694,963 bytes"):
        pr.verify_download("bose", outer, {})


def test_matched_draws_and_partial_spearman_on_synthetic_data():
    rng = np.random.default_rng(0)
    idx = [f"cg{i:08d}" for i in range(5000)]
    sd = pd.Series(rng.uniform(0, 1, 5000), index=idx)
    icc = pd.Series(np.clip(sd + rng.normal(0, 0.05, 5000), 0, 1), index=idx)
    chosen = list(rng.choice(sd.index[sd > 0.6], size=300, replace=False))  # variable CpGs
    meds, first = pr.matched_draws(icc, sd, chosen, n_rep=20)
    assert len(first) == 300 and len(meds) == 20
    assert abs(np.median(meds) - icc[chosen].median()) < 0.03  # matching on SD explains ICC here
    assert np.median(meds) - icc.median() > 0.2  # while unmatched CpGs differ a lot
    # the top CpGs fill whole SD bins; their bins borrow from the nearest bin with free CpGs
    top = list(sd.sort_values().index[-300:])
    meds_top, _ = pr.matched_draws(icc, sd, top, n_rep=5)
    assert np.all(np.isfinite(meds_top))
    # a and b depend on z only, so their partial correlation given z is about 0
    z = pd.Series(rng.normal(size=5000), index=idx)
    a = z + pd.Series(rng.normal(0, 0.3, 5000), index=idx)
    b = z + pd.Series(rng.normal(0, 0.3, 5000), index=idx)
    assert abs(pr.partial_spearman(a, b, z)) < 0.1
    assert pr.partial_spearman(a, a, z) == pytest.approx(1.0)
    # two covariates: controlling for one leaves a strong link, controlling for both removes it.
    # Uniform covariates keep a2 and b2 close to linear in the covariate ranks (the method removes
    # only a linear effect of the ranks; with normal covariates a nonlinear remainder stays).
    u1 = pd.Series(rng.uniform(size=5000), index=idx)
    u2 = pd.Series(rng.uniform(size=5000), index=idx)
    a2 = u1 + u2 + pd.Series(rng.normal(0, 0.3, 5000), index=idx)
    b2 = u1 + u2 + pd.Series(rng.normal(0, 0.3, 5000), index=idx)
    assert pr.partial_spearman(a2, b2, u1) > 0.4
    assert abs(pr.partial_spearman(a2, b2, [u1, u2])) < 0.05
    assert pr.partial_spearman(a2, b2, pd.concat([u1, u2], axis=1)) == pytest.approx(
        pr.partial_spearman(a2, b2, [u1, u2]))
    assert pr.partial_spearman(a, b, [z]) == pytest.approx(pr.partial_spearman(a, b, z))


def tiny_training_matrix(seed: int = 0):
    """Three studies (25, 30, and 8 samples; the last is below MIN_STUDY_N) and four CpGs with known structure.

    cpg 0: same positive age effect in every study; cpg 1: study offsets only;
    cpg 2: positive age effect in S1, negative in S2; cpg 3: like cpg 0 with missing values.
    """
    rng = np.random.default_rng(seed)
    sizes = {"S1": 25, "S2": 30, "S3": 8}
    study = np.repeat(list(sizes), list(sizes.values()))
    age = np.concatenate([rng.uniform(20, 80, n) for n in sizes.values()])
    offset = pd.Series({"S1": 0.0, "S2": 0.2, "S3": 0.4})[study].to_numpy()
    noise = rng.normal(0, 0.02, size=(len(age), 4))
    X = np.column_stack([
        0.3 + 0.004 * age,
        0.3 + offset,
        0.5 + np.where(study == "S1", 0.004, -0.004) * (age - 50),
        0.3 + 0.004 * age,
    ]) + noise
    X[::5, 3] = np.nan
    samples = pd.DataFrame({"DatasetID": study, "Age": age},
                           index=pd.Index([f"GSM{i}" for i in range(len(age))], name="SampleID"))
    cpgs = [f"cg{j:08d}" for j in range(4)]
    return X.astype(np.float32), cpgs, samples


def expected_cpg_stats(X, samples, min_n):
    """Straightforward pandas version of training_cpg_stats for the tiny matrix."""
    from data import horvath_transform
    y = pd.Series(horvath_transform(samples["Age"].to_numpy()), index=samples.index)
    rows = []
    for j in range(X.shape[1]):
        x = pd.Series(X[:, j].astype(np.float64), index=samples.index)
        r_pool = x.corr(y)
        ss = df = 0.0
        rs, ns = [], []
        for _, g in samples.groupby("DatasetID"):
            xs = x[g.index].dropna()
            ss += ((xs - xs.mean()) ** 2).sum()
            df += len(xs) - 1
            if len(g) >= min_n and len(xs) >= min_n:
                rs.append(xs.corr(y[xs.index]))
                ns.append(len(xs))
        rs, ns = np.array(rs), np.array(ns)
        rows.append({"sd_train": x.std(ddof=1), "sd_within": np.sqrt(ss / df), "abs_r_age": abs(r_pool),
                     "r_within_mean": np.sign(r_pool) * (rs * ns).sum() / ns.sum(),
                     "sign_agree": float(np.mean(np.sign(rs) == np.sign(r_pool)))})
    return pd.DataFrame(rows)


def test_training_cpg_stats_on_tiny_matrix(monkeypatch):
    import build_common_cpgs

    X, cpgs, samples = tiny_training_matrix()
    monkeypatch.setattr(build_common_cpgs, "load_common_matrix", lambda mmap=False: (X, cpgs, samples))
    out = pr.training_cpg_stats(block=3)  # two column blocks
    assert list(out.index) == cpgs
    exp = expected_cpg_stats(X, samples, pr.MIN_STUDY_N)
    for col in exp.columns:
        assert out[col].to_numpy() == pytest.approx(exp[col].to_numpy(), rel=1e-5, abs=1e-8), col
    # the known structure: study offsets inflate the pooled SD only; opposite age effects disagree
    assert out.loc[cpgs[1], "sd_train"] > 3 * out.loc[cpgs[1], "sd_within"]
    assert out.loc[cpgs[0], "sign_agree"] == 1.0 and out.loc[cpgs[2], "sign_agree"] == 0.5
    assert out.loc[cpgs[0], "r_within_mean"] > 0.9


@pytest.mark.skipif(not pr.TABLE.exists(), reason="run src/probe_reliability.py first")
def test_processed_table_matches_published_numbers():
    table = pd.read_parquet(pr.TABLE)
    counts = table.source.value_counts().to_dict()
    assert counts == {"zhang": 640960, "bose": 482421, "sugden": 438593}
    assert table["icc"].between(0, 1).all() and table["icc_single"].between(0, 1).all()
    assert not table.duplicated(["source", "cpg"]).any()
    raw = table.groupby("source", observed=True)["icc_raw"]
    # Sugden et al. 2020: ICCs from -0.28 to 1.00, mean 0.21, median 0.09
    assert raw.min()["sugden"] == pytest.approx(-0.28, abs=0.005)
    assert raw.mean()["sugden"] == pytest.approx(0.21, abs=0.005)
    assert raw.median()["sugden"] == pytest.approx(0.09, abs=0.005)
    assert raw.median()["bose"] == pytest.approx(0.30, abs=0.005)  # Bose et al. 2014: median 0.30
    s = pr.load_probe_reliability()  # default: our training CpGs, Sugden
    assert len(s) == 180335 and s.notna().mean() > 0.99
    if "error_sd" in table:  # added 2026-10-10: present for the sources with an SD, NaN for Bose
        has_sd = table.groupby("source", observed=True)["error_sd"].apply(lambda x: x.notna().mean())
        assert has_sd["sugden"] > 0.99 and has_sd["zhang"] > 0.99 and has_sd["bose"] == 0
        assert (table["error_sd"].dropna() >= 0).all()
