"""Per-CpG meQTL summary from Villicana et al. 2023 (Genome Biology 24:176; Zenodo 8047777, CC BY 4.0).

Input (in ``<CS224W_DATA>/team/zr/villicana2023_meqtl/``): ``meQTL_full.txt.gz`` (significant
meQTL pairs of an EPIC blood meta-analysis, 2,358 samples; columns as in the record's README)
and ``ACE.txt.gz`` (heritability per CpG; used as the list of analysed CpGs).

Output ``villicana_cpg_summary_zr.csv.gz`` in the same folder, one row per CpG, in the format
``mqtl_check_zr.py`` reads: ``cpg``, ``fetched`` (1 = analysed in the study, so a missing
association means "none found"; analysed = in ``ACE.txt.gz`` or with a significant pair), ``n_cis_sig`` (cis pairs with FDR < 0.05), ``max_r2_cis``
(largest variance explained among them), ``max_abs_beta_cis``, ``min_p_cis``, ``n_trans_sig``.

Variance explained uses only z = beta / se and the meta-analysis sample size n:
r2 = z^2 / (z^2 + n), so it does not depend on the units of beta. The strong-meQTL rule used with
it (``--effect-col max_r2_cis --min-beta 0.10`` in ``mqtl_check_zr.py``) was fixed before any
check was run; r2 = 0.10 is about the GoDMC rule |beta| >= 0.5 SD per allele at MAF 0.25.

The file is read in chunks; no sample data is involved.

    python src/villicana_mqtl_zr.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import DATA_DIR

FOLDER = DATA_DIR / "team" / "zr" / "villicana2023_meqtl"
FDR_MAX = 0.05


def summarize_chunk(df: pd.DataFrame) -> pd.DataFrame:
    """Per-CpG partial summary of one chunk of meQTL pairs (cis and trans, FDR < 0.05)."""
    df = df[df["FDR"] < FDR_MAX]
    z = df["beta"].to_numpy(float) / df["se"].to_numpy(float)
    df = df.assign(r2=z ** 2 / (z ** 2 + df["n_samples"].to_numpy(float)), abs_beta=df["beta"].abs(),
                   is_cis=(df["type"] == "cis"))
    cis, trans = df[df["is_cis"]], df[~df["is_cis"]]
    out = cis.groupby("CpG").agg(n_cis_sig=("r2", "size"), max_r2_cis=("r2", "max"),
                                 max_abs_beta_cis=("abs_beta", "max"), min_p_cis=("p-value", "min"))
    out["n_trans_sig"] = trans.groupby("CpG").size()
    tr_only = trans.groupby("CpG").size().index.difference(out.index)
    extra = pd.DataFrame({"n_cis_sig": 0, "n_trans_sig": trans.groupby("CpG").size()[tr_only]}, index=tr_only)
    return pd.concat([out, extra])


def combine(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Merge per-chunk summaries (a CpG can span chunks): sums, maxima and minima."""
    allp = pd.concat(parts)
    allp.index.name = "CpG"
    g = allp.groupby(level=0)
    return pd.DataFrame({"n_cis_sig": g["n_cis_sig"].sum(), "max_r2_cis": g["max_r2_cis"].max(),
                         "max_abs_beta_cis": g["max_abs_beta_cis"].max(), "min_p_cis": g["min_p_cis"].min(),
                         "n_trans_sig": g["n_trans_sig"].sum(min_count=1).fillna(0)})


def main() -> None:
    """Stream the meQTL file, summarize per CpG and write the table with a short README."""
    usecols = ["CpG", "type", "beta", "se", "p-value", "n_samples", "FDR"]
    parts, n_rows = [], 0
    for chunk in pd.read_csv(FOLDER / "meQTL_full.txt.gz", sep="\t", usecols=usecols, chunksize=2_000_000):
        n_rows += len(chunk)
        parts.append(summarize_chunk(chunk))
        print(f"{n_rows:,} pairs read", flush=True)
    summ = combine(parts)
    tested = pd.read_csv(FOLDER / "ACE.txt.gz", sep="\t", usecols=["CpG"])["CpG"].unique()
    out = pd.DataFrame(index=pd.Index(np.union1d(tested, summ.index), name="cpg"))
    # analysed = in the ACE table, or has a significant pair (194 CpGs with pairs are not in ACE)
    out["fetched"] = (out.index.isin(tested) | out.index.isin(summ.index)).astype(int)
    out = out.join(summ)
    out[["n_cis_sig", "n_trans_sig"]] = out[["n_cis_sig", "n_trans_sig"]].fillna(0).astype(int)
    out.reset_index().to_csv(FOLDER / "villicana_cpg_summary_zr.csv.gz", index=False)
    info = {"pairs_read": n_rows, "cpgs_analysed_ace": int(len(tested)), "cpgs_with_any_sig": int(len(summ)),
            "cpgs_with_sig_not_in_ace": int((~out.index.isin(tested)).sum()),
            "cpgs_with_cis_sig": int((out["n_cis_sig"] > 0).sum()),
            "cpgs_r2_ge_0.10": int((out["max_r2_cis"] >= 0.10).sum()), "fdr_max": FDR_MAX,
            "script": "src/villicana_mqtl_zr.py"}
    (FOLDER / "villicana_cpg_summary_zr.json").write_text(json.dumps(info, indent=2), newline="\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
