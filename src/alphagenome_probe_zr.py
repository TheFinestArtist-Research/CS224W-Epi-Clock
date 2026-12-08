"""Query AlphaGenome 2 for predicted CpG methylation at our array CpGs (reference genome only).

What is sent to the API: hg38 intervals (chromosome, start, end) and condition names. No sample
data, no project files. What comes back: predicted methylation tracks from the reference
sequence. Outputs are subject to the AlphaGenome Output Terms of Use (non-commercial; do not use
them to train variant-effect models similar to AlphaGenome; give notice when shared). They are
written to ``<CS224W_DATA>/team/zr/alphagenome/<tag>/``, team-internal, never to git.

Two steps:

1. ``--list-conditions``: save the reference conditions that support METHYLATION and the observed
   methylation track metadata (``conditions.csv``, ``observed_tracks.csv``), so we can pick the
   blood / leukocyte conditions by name instead of guessing ontology terms.
2. ``--conditions C1 C2 ...``: tile the CpGs of ``team/zr/seq_context/seq_context_zr.csv.gz``
   (all, or ``--cpg-list``) with 1 Mb intervals, request METHYLATION for each condition, and
   write one row per CpG and track: the predicted value at the C of the CpG (+ strand) and at the
   G (- strand), so we can check which convention the tracks use. ``--max-intervals`` caps the
   number of intervals (start with 2 for a pilot; 0 = all).

Resumable: each (interval, condition) result is saved at once to ``parts/`` (written to a
temporary file, then renamed, so a part is either complete or absent) and logged in
``calls.csv``. A failed call is retried ``--tries`` times with a growing wait; if it still fails
the run stops and keeps every saved part. Rerun the same command to continue: saved parts are
skipped. ``methylation_at_cpgs.csv.gz`` is written only when every part is present.

Needs the ``alphagenome`` package (a private venv, not a shared environment) and your personal
key in the environment variable ``ALPHA_GENOME_API_KEY`` (never in a file in the repo or Drive):

    <venv>/python src/alphagenome_probe_zr.py --tag pilot --list-conditions
    <venv>/python src/alphagenome_probe_zr.py --tag pilot --conditions <name> --max-intervals 2
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time

import numpy as np
import pandas as pd

from config import DATA_DIR

WINDOW = 1_048_576          # SEQUENCE_LENGTH_1MB
EDGE = 50_000               # use only the centre of each window, away from the edges


def tile(tab: pd.DataFrame, step: int) -> list[tuple[str, int, int, np.ndarray]]:
    """Group CpGs into intervals: (chrom, centre-start, centre-end, row indices) per chunk."""
    out = []
    for chrom, sub in tab.groupby("chrom", sort=False):
        pos = sub["pos"].to_numpy(np.int64)
        order = np.argsort(pos)
        rows, pos = sub.index.to_numpy()[order], pos[order]
        start = pos[0]
        while start <= pos[-1]:
            sel = (pos >= start) & (pos < start + step)
            if sel.any():
                out.append((chrom, int(start), int(start + step), rows[sel]))
            nxt = pos[pos >= start + step]
            if not len(nxt):
                break
            start = int(nxt[0])
    return out


def value_at(td, interval_start: int, positions: np.ndarray) -> np.ndarray:
    """Track values at absolute 0-based ``positions`` (rows) for every track (columns)."""
    vals = np.asarray(td.values)
    if vals.ndim != 2:
        raise ValueError(f"unexpected METHYLATION shape {vals.shape}")
    bins = (positions - interval_start) // int(td.resolution)
    if (bins < 0).any() or (bins >= vals.shape[0]).any():
        raise ValueError("CpG outside the returned interval")
    return vals[bins]


def chrom_lengths(path) -> dict[str, int]:
    """Sequence length of every chromosome in a .2bit file (read from its record headers)."""
    from seq_context_zr import TwoBit

    tb = TwoBit(path)
    out = {}
    for name, off in tb.offsets.items():
        tb.f.seek(off)
        out[name] = struct.unpack("<I", tb.f.read(4))[0]
    return out


def window(chrom: str, lo: int, hi: int, lengths: dict[str, int] | None) -> tuple[int, int]:
    """WINDOW-long interval centred on [lo, hi), shifted to lie inside the chromosome.

    The shift only happens at chromosome ends; the CpGs of [lo, hi) stay inside because a chunk
    starts at a CpG and every chromosome is longer than WINDOW.
    """
    start = (lo + hi) // 2 - WINDOW // 2
    if lengths is not None:
        start = min(start, lengths[chrom] - WINDOW)
    start = max(start, 0)
    return start, start + WINDOW


def part_path(parts, chrom: str, start: int, cond: str):
    """File of one (interval, condition) result; ':' in condition names is not allowed on Windows."""
    return parts / f"{chrom}_{start}_{cond.replace(':', '-')}.csv.gz"


def predict_with_retry(model, iv, cond: str, outputs, tries: int, wait: float):
    """One METHYLATION call, retried up to ``tries`` times; RuntimeError if every try fails."""
    last = None
    for i in range(tries):
        try:
            return model.predict_interval(iv, requested_outputs=outputs, condition=cond)
        except Exception as e:          # network errors, quota, server errors: wait and retry
            last = e
            if i + 1 < tries:
                time.sleep(wait * (i + 1))
    raise RuntimeError(f"{iv} {cond}: {tries} failed calls (last error: {last!r})")


def run_queries(model, tab: pd.DataFrame, chunks, conditions, out, make_interval, outputs,
                pause: float = 1.0, tries: int = 5, wait: float = 30.0,
                lengths: dict[str, int] | None = None) -> tuple[int, int]:
    """Query every (interval, condition) not yet saved, then combine all parts.

    ``make_interval(chrom, start, end)`` builds the API interval; ``outputs`` is the list of
    requested output types; ``lengths`` (chromosome lengths) keeps windows inside chromosomes. Returns (new calls, skipped saved parts). Raises RuntimeError after a
    call fails ``tries`` times; the parts saved so far stay on disk.
    """
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    calls = out / "calls.csv"
    n_new = n_skip = 0
    todo = []                                       # every part this run needs, in order
    for chrom, lo, hi, idx in chunks:
        iv = make_interval(chrom, *window(chrom, lo, hi, lengths))
        pos = tab.loc[idx, "pos"].to_numpy(np.int64)
        for cond in conditions:
            path = part_path(parts, chrom, iv.start, cond)
            todo.append(path)
            if path.exists():
                n_skip += 1
                continue
            t0 = time.time()
            td = predict_with_retry(model, iv, cond, outputs, tries, wait).methylation
            v_c, v_g = value_at(td, iv.start, pos), value_at(td, iv.start, pos + 1)
            names = list(td.metadata["name"])
            strands = list(td.metadata["strand"])
            df = pd.DataFrame([{"cpg": tab.at[r, "cpg"], "condition": cond, "track": name, "strand": strands[t],
                                "at_c": v_c[j, t], "at_g": v_g[j, t]}
                               for j, r in enumerate(idx) for t, name in enumerate(names)])
            tmp = path.with_name(path.name + ".tmp")
            df.to_csv(tmp, index=False, compression="gzip")
            os.replace(tmp, path)                   # the part appears only once it is complete
            row = {"chrom": chrom, "start": iv.start, "end": iv.end, "condition": cond, "n_cpgs": len(idx),
                   "resolution": int(td.resolution), "n_tracks": len(names), "s": round(time.time() - t0, 1)}
            pd.DataFrame([row]).to_csv(calls, mode="a", header=not calls.exists(), index=False)
            n_new += 1
            if n_new % 50 == 1:
                print(f"{len(todo)} of {len(chunks) * len(conditions)} parts reached; {row}", flush=True)
            time.sleep(pause)
    final = out / "methylation_at_cpgs.csv.gz"
    tmp = final.with_name(final.name + ".tmp")
    pd.concat([pd.read_csv(p) for p in todo], ignore_index=True).to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, final)
    return n_new, n_skip


def main() -> None:
    """Parse arguments, then list conditions or run the queries."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="output folder name under team/zr/alphagenome/")
    ap.add_argument("--list-conditions", action="store_true")
    ap.add_argument("--conditions", nargs="+", default=[])
    ap.add_argument("--cpg-list", help="text file with one CpG name per line (default: all)")
    ap.add_argument("--max-intervals", type=int, default=2, help="0 = all intervals")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between calls")
    ap.add_argument("--tries", type=int, default=5, help="attempts per call before the run stops")
    ap.add_argument("--wait", type=float, default=30.0, help="seconds before retry i is i * wait")
    args = ap.parse_args()

    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client, dna_output

    key = os.environ.get("ALPHA_GENOME_API_KEY")
    if not key:
        raise SystemExit("set ALPHA_GENOME_API_KEY in your environment first")
    model = dna_client.create(key)
    out = DATA_DIR / "team" / "zr" / "alphagenome" / args.tag
    out.mkdir(parents=True, exist_ok=True)

    if args.list_conditions:
        model.supported_conditions().to_csv(out / "conditions.csv", index=False)
        obs = model.observed_metadata()
        meta = getattr(obs, "get", lambda _t: None)(dna_output.OutputType.METHYLATION)
        if meta is not None:
            pd.DataFrame(meta).to_csv(out / "observed_tracks.csv", index=False)
        print(f"wrote {out}")
        return

    tab = pd.read_csv(DATA_DIR / "team" / "zr" / "seq_context" / "seq_context_zr.csv.gz", index_col=0,
                      usecols=["cpg", "chrom", "pos"])
    if args.cpg_list:
        tab = tab.loc[pd.read_csv(args.cpg_list, header=None)[0]]
    tab = tab.reset_index()
    chunks = tile(tab, WINDOW - 2 * EDGE)
    if args.max_intervals > 0:
        chunks = chunks[: args.max_intervals]
    if (out / "calls.csv").exists() and not (out / "parts").exists():
        raise SystemExit(f"{out} holds a run from before parts/ existed; pick a new --tag")
    print(f"{len(chunks)} intervals x {len(args.conditions)} conditions", flush=True)
    try:
        n_new, n_skip = run_queries(model, tab, chunks, args.conditions, out, genome.Interval,
                                    [dna_output.OutputType.METHYLATION], args.pause, args.tries, args.wait,
                                    chrom_lengths(DATA_DIR / "team" / "zr" / "hg38" / "hg38.2bit"))
    except RuntimeError as e:
        raise SystemExit(f"stopped: {e}\nSaved parts are kept; rerun the same command to resume.")
    print(f"done: {n_new} new calls, {n_skip} saved parts reused", flush=True)
    (out / "README.json").write_text(json.dumps({
        "what": "AlphaGenome 2 predicted METHYLATION at array CpGs (reference hg38)",
        "terms": "Subject to the AlphaGenome Output Terms of Use; non-commercial; team-internal",
        "script": "src/alphagenome_probe_zr.py", "args": vars(args)}, indent=2), newline="\n")


if __name__ == "__main__":
    main()
