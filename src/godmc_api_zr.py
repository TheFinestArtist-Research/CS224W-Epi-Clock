"""Per-CpG cis-mQTL summary from the public GoDMC API (Min et al. 2021, Nature Genetics).

For each CpG name in ``--cpgs`` (one per line) it calls
``http://api.godmc.org.uk/v0.1/assoc_meta/cpg/<cpg>`` and keeps only a summary:
``n_cis_sig`` (cis associations with p < 1e-8), ``n_cis_clumped`` (of those, index SNPs),
``min_p_cis``, ``max_abs_beta_cis`` (SD of rank-normalized methylation per allele) and
``n_trans_sig`` (trans, p < 1e-14; the GoDMC thresholds). ``fetched`` = 1 if the call
succeeded. Only public CpG probe names are sent. Raw responses are not stored.

Resumable: CpGs already in ``--out`` are skipped.

    python -I src/godmc_api_zr.py --cpgs <candidates.txt> --out <local>/godmc_cpg_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
import urllib.request

API = "http://api.godmc.org.uk/v0.1/assoc_meta/cpg/"
FIELDS = ["cpg", "fetched", "n_records", "n_cis_sig", "n_cis_clumped", "min_p_cis", "max_abs_beta_cis", "n_trans_sig"]


def summarize(cpg: str, records: list[dict]) -> dict:
    """Summary row for one CpG from its list of GoDMC association records."""
    cis = [r for r in records if r.get("cistrans") is True and float(r["pval"]) < 1e-8]
    trans = [r for r in records if r.get("cistrans") is False and float(r["pval"]) < 1e-14]
    return {"cpg": cpg, "fetched": 1, "n_records": len(records), "n_cis_sig": len(cis),
            "n_cis_clumped": sum(1 for r in cis if r.get("clumped") is True),
            "min_p_cis": min((float(r["pval"]) for r in cis), default=""),
            "max_abs_beta_cis": max((abs(float(r["beta_a1"])) for r in cis), default=""),
            "n_trans_sig": len(trans)}


def fetch(cpg: str, tries: int = 5) -> list[dict] | None:
    """GET one CpG's records; None after repeated failures. A 404 means no records."""
    for i in range(tries):
        try:
            with urllib.request.urlopen(API + cpg, timeout=60) as resp:
                return json.load(resp).get("assoc_meta", [])
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return []
        except Exception:
            pass
        time.sleep(2 * (i + 1))
    return None


def main() -> None:
    """Fetch every listed CpG not yet in the output file and append its summary row."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpgs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pause", type=float, default=0.2)
    args = ap.parse_args()
    todo = [c for c in open(args.cpgs).read().split() if c]
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as fh:
            done = {r["cpg"] for r in csv.DictReader(fh) if r["fetched"] == "1"}
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        for i, cpg in enumerate(c for c in todo if c not in done):
            recs = fetch(cpg)
            w.writerow(summarize(cpg, recs) if recs is not None else {"cpg": cpg, "fetched": 0})
            fh.flush()
            if i % 500 == 0:
                print(f"{i} fetched ({cpg})", flush=True)
            time.sleep(args.pause)


if __name__ == "__main__":
    main()
