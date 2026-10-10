"""Tests for the per-probe reliability (ICC) table and loader (src/probe_reliability.py).

The unit tests build tiny .xlsx / .zip files in a temporary folder, so they run
without the downloads. The last test checks the real processed table and is
skipped when it has not been built yet.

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
    assert (out["source"] == "sugden").all()
    assert out["qc_fail"].isna().all()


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
