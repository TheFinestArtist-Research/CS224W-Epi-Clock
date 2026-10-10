"""Download external resources for gene graphs and explanation checks into ../Data/external.

Resources (each in its own folder; a ``manifest.json`` records URL, size, SHA-256, date):
  string/   STRING v12 human protein links and protein info (gene names), CC BY 4.0
  infinium/ CpG -> gene annotation (hg38, GENCODE v36) for 450K and EPIC arrays,
            from the Zhou lab InfiniumAnnotation (https://zwdzwd.github.io/InfiniumAnnotation)
  genage/   GenAge human aging genes (https://genomics.senescence.info)
  cellage/  CellAge cellular senescence genes (https://genomics.senescence.info)
  computage/ the computage 0.1.7 wheel (PyPI, CC BY-SA 4.0). Only its published-clock
            coefficient tables are used (``reference_clocks.py`` reads them from the
            zip); the package code is not installed or run.

Only standard library; run from ``Agent/``::

    python src/download_external.py
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "Data" / "external"
FILES = {
    "string": [
        "https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz",
        "https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz",
    ],
    "infinium": [
        "https://github.com/zhou-lab/InfiniumAnnotationV1/raw/main/Anno/HM450/HM450.hg38.manifest.gencode.v36.tsv.gz",
        "https://github.com/zhou-lab/InfiniumAnnotationV1/raw/main/Anno/EPIC/EPIC.hg38.manifest.gencode.v36.tsv.gz",
    ],
    "genage": ["https://genomics.senescence.info/genes/human_genes.zip"],
    "cellage": ["https://genomics.senescence.info/cells/cellAge.zip"],
    "computage": ["https://files.pythonhosted.org/packages/e0/54/5a4786e10128625b56d7706b9fcef59093192563f8b0350ea83a1b25afc6/"
                  "computage-0.1.7-py3-none-any.whl"],
    # Per-probe reliability (ICC) tables, parsed by probe_reliability.py:
    # Sugden et al. 2020 Data S1 (OSF file id 8yvdu, saved as "8yvdu"; CC BY 4.0),
    # Zhang et al. 2024 EPIC table (CC BY-NC 4.0), and Bose et al. 2014 Additional
    # file 2 via the Europe PMC supplementary-files zip (CC BY 2.0; slow, ~10 min).
    # Pinned (checked 2026-10-10; both give the SHA-256 in manifest.json): OSF file version 4
    # (?revision=4, from the OSF API's versions list; uploaded 2020-01-23) and the only GitHub
    # commit that touches the Zhang file (d4d8f1c, 2024-02-03). Europe PMC builds its zip on
    # request and cannot be pinned; probe_reliability.build_table checks the table inside it.
    "probe_reliability": [
        "https://osf.io/download/8yvdu/?revision=4",
        "https://github.com/TransBioInfoLab/DNAm-reliability/raw/d4d8f1ce17ca155a90571282b15831ad0f1cf8cf/"
        "results/ADNI_ICC_annotation.xlsx",
        "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4180315/supplementaryFiles",
    ],
}


def fetch(url: str, dest: Path) -> dict:
    """Download url to dest (via a .part file) and return size and SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as resp, open(part, "wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            h.update(chunk)
    part.replace(dest)
    return {"url": url, "size": dest.stat().st_size, "sha256": h.hexdigest(),
            "downloaded": dt.date.today().isoformat()}


def file_name(url: str) -> str:
    """Local file name for a URL: the last path segment (query strings such as ?revision=4 are ignored)."""
    return urllib.parse.urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1]


def main() -> int:
    for source, urls in FILES.items():
        folder = OUT / source
        manifest_path = folder / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        for url in urls:
            name = file_name(url)
            if name in manifest and (folder / name).exists():
                print(f"skip {source}/{name} (already downloaded)")
                continue
            manifest[name] = fetch(url, folder / name)
            print(f"ok   {source}/{name}: {manifest[name]['size'] / 1e6:.1f} MB")
        manifest_path.write_text(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
