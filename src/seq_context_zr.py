"""Sequence context of every CpG in the training matrix, from the public hg38 reference.

For each of the 180,335 CpGs in ``processed/train_common_cpgs.txt`` it writes coordinates (from
the Zhou lab Infinium hg38 annotation in ``external/infinium/``) and features computed from the
UCSC ``hg38.2bit`` in ``team/zr/hg38/``:

* ``cpg_<w>``: number of CG dinucleotides in the window of +-w bp around the CpG (w = 100, 500,
  2000), the CpG itself included;
* ``gc_500``: G+C fraction in +-500 bp;
* ``oe_500``: CpG observed/expected ratio in +-500 bp (Gardiner-Garden and Frommer);
* ``is_cg``: 1 if the reference really has "CG" at the annotated position (sanity check);
* ``probes_1k``: number of other matrix CpGs within +-1 kb (array probe density);
* annotation columns: ``chrom``, ``pos`` (0-based start of the CG), ``cgi`` (Island, Shore,
  Shelf or OpenSea), ``dist_tss`` (smallest absolute distance to a TSS, NaN if none).

No sample data are read: only the CpG names. The table is label-free, so it can be used in any
fold without leakage. Output: ``<CS224W_DATA>/team/zr/seq_context/seq_context_zr.csv.gz`` plus
``manifest.json`` (the folder must not exist).

The 2bit reader below follows the UCSC format description
(https://genome.ucsc.edu/FAQ/FAQformat.html#format7); no third-party package is used.

    python src/seq_context_zr.py
"""

from __future__ import annotations

import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_DIR

WINDOWS = (100, 500, 2000)
# 2bit base codes: T=0, C=1, A=2, G=3. We add N=4 for N blocks.
T, C, A, G, N = 0, 1, 2, 3, 4


class TwoBit:
    """Minimal reader of a UCSC .2bit file (version 0, as hg38.2bit): one chromosome at a time."""

    def __init__(self, path: Path):
        """Read the header and the sequence index."""
        self.f = open(path, "rb")
        sig, version, count, _ = struct.unpack("<IIII", self.f.read(16))
        if sig != 0x1A412743 or version != 0:
            raise ValueError(f"not a version-0 little-endian 2bit file: {path}")
        self.offsets = {}
        for _ in range(count):
            n = self.f.read(1)[0]
            name = self.f.read(n).decode()
            self.offsets[name] = struct.unpack("<I", self.f.read(4))[0]

    def codes(self, name: str) -> np.ndarray:
        """Whole chromosome as uint8 codes (T, C, A, G, N); soft-masking is ignored."""
        self.f.seek(self.offsets[name])
        size, n_blocks = struct.unpack("<II", self.f.read(8))
        n_starts = np.frombuffer(self.f.read(4 * n_blocks), "<u4")
        n_sizes = np.frombuffer(self.f.read(4 * n_blocks), "<u4")
        m_blocks = struct.unpack("<I", self.f.read(4))[0]
        self.f.seek(8 * m_blocks + 4, 1)                 # mask starts + sizes, then reserved
        packed = np.frombuffer(self.f.read((size + 3) // 4), np.uint8)
        # Four bases per byte, most significant bits first.
        out = np.stack([(packed >> s) & 3 for s in (6, 4, 2, 0)], axis=1).ravel()[:size].copy()
        for s, n in zip(n_starts, n_sizes):
            out[s:s + n] = N
        return out


def window_counts(flag: np.ndarray, pos: np.ndarray, w: int) -> np.ndarray:
    """Number of True entries of ``flag`` in [pos - w, pos + w] (clipped to the chromosome)."""
    cs = np.concatenate([[0], np.cumsum(flag, dtype=np.int64)])
    lo = np.clip(pos - w, 0, len(flag))
    hi = np.clip(pos + w + 1, 0, len(flag))
    return cs[hi] - cs[lo]


def chrom_features(seq: np.ndarray, pos: np.ndarray) -> dict:
    """All sequence features for the CpGs at 0-based positions ``pos`` on one chromosome."""
    cg = np.zeros(len(seq), bool)
    cg[:-1] = (seq[:-1] == C) & (seq[1:] == G)            # a CG starts at this base
    gc = (seq == G) | (seq == C)
    called = seq != N
    feats = {f"cpg_{w}": window_counts(cg, pos, w) for w in WINDOWS}
    n_gc = window_counts(gc, pos, 500)
    n_ok = np.maximum(window_counts(called, pos, 500), 1)
    n_c = window_counts(seq == C, pos, 500)
    n_g = window_counts(seq == G, pos, 500)
    feats["gc_500"] = n_gc / n_ok
    with np.errstate(divide="ignore", invalid="ignore"):
        feats["oe_500"] = np.where(n_c * n_g > 0, feats["cpg_500"] * n_ok / (n_c * n_g), 0.0)
    feats["is_cg"] = cg[np.clip(pos, 0, len(seq) - 1)].astype(int)
    return feats


def load_annotation(cpgs: list[str]) -> pd.DataFrame:
    """Coordinates and annotation for the given probe IDs (HM450 first, then EPIC for the rest)."""
    parts = []
    for name in ("HM450", "EPIC"):
        ann = pd.read_csv(DATA_DIR / "external" / "infinium" / f"{name}.hg38.manifest.gencode.v36.tsv.gz",
                          sep="\t", usecols=["CpG_chrm", "CpG_beg", "probeID", "distToTSS", "CGIposition"],
                          low_memory=False)
        parts.append(ann.drop_duplicates("probeID").set_index("probeID"))
    ann = parts[0].combine_first(parts[1]).reindex(cpgs)
    out = pd.DataFrame(index=pd.Index(cpgs, name="cpg"))
    out["chrom"] = ann["CpG_chrm"]
    out["pos"] = ann["CpG_beg"]
    # distToTSS lists one distance per transcript ("-1390;10744"): keep the smallest absolute one.
    out["dist_tss"] = ann["distToTSS"].astype(str).map(
        lambda s: min((abs(float(v)) for v in s.split(";") if v not in ("", "NA", "nan")), default=np.nan))
    cgi = ann["CGIposition"].astype(str)
    out["cgi"] = np.select([cgi.str.contains("Island"), cgi.str.contains("Shore"), cgi.str.contains("Shelf")],
                           ["Island", "Shore", "Shelf"], "OpenSea")
    return out


def main() -> None:
    """Build the table and write it with a manifest."""
    t0 = time.time()
    out_dir = DATA_DIR / "team" / "zr" / "seq_context"
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists; remove it by hand only if it is yours")
    cpgs = (DATA_DIR / "processed" / "train_common_cpgs.txt").read_text().split()
    tab = load_annotation(cpgs)
    print(f"{len(cpgs)} CpGs, {tab['pos'].isna().sum()} without coordinates", flush=True)
    tb = TwoBit(DATA_DIR / "team" / "zr" / "hg38" / "hg38.2bit")
    cols = [f"cpg_{w}" for w in WINDOWS] + ["gc_500", "oe_500", "is_cg", "probes_1k"]
    for c in cols:
        tab[c] = np.nan
    for chrom, idx in tab.dropna(subset=["pos"]).groupby("chrom").groups.items():
        if chrom not in tb.offsets:
            continue
        pos = tab.loc[idx, "pos"].to_numpy(np.int64)
        f = chrom_features(tb.codes(chrom), pos)
        srt = np.sort(pos)
        f["probes_1k"] = np.searchsorted(srt, pos + 1000, "right") - np.searchsorted(srt, pos - 1000, "left") - 1
        for c in cols:
            tab.loc[idx, c] = f[c]
        print(f"  {chrom}: {len(idx)} CpGs, CG at position {f['is_cg'].mean():.3f}", flush=True)
    out_dir.mkdir(parents=True)
    path = out_dir / "seq_context_zr.csv.gz"
    tab.to_csv(path, lineterminator="\n")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"seq_context_zr.csv.gz": {
        "size": path.stat().st_size, "sha256": sha, "rows": len(tab),
        "made_by": "src/seq_context_zr.py (branch zr-seqgraph)",
        "inputs": ["team/zr/hg38/hg38.2bit (UCSC, public)",
                   "external/infinium/{HM450,EPIC}.hg38.manifest.gencode.v36.tsv.gz (Zhou lab)",
                   "processed/train_common_cpgs.txt (CpG names only)"],
        "license_note": "derived from public reference and annotation; no sample data",
        "runtime_min": round((time.time() - t0) / 60, 1)}}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), newline="\n")
    print(tab[cols].describe().round(3).to_string())


if __name__ == "__main__":
    main()
