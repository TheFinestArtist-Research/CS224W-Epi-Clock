"""Download the public Kaggle inputs of the GraphAge notebook and record provenance.

The GraphAge notebook (Ahmed et al., PNAS Nexus 2025) runs on Kaggle and reads
several Kaggle datasets under ``/kaggle/input/``. The methylation data
(``all-organs4``) is already in ``Data/external/kaggle_all_organs4``. This script
fetches the other public inputs, each into its own folder under
``Data/external/graphage_kaggle/<name>/``, and writes ``manifest.json`` there
(url, Kaggle dataset/version ids, size, sha256, date, and the zip listing).

Downloads are untrusted data: the zip is listed before extraction, members with
absolute paths or ``..`` are refused, and nothing is executed or unpickled here.
Pickles are scanned separately with ``third_party/scan_graphage_pickles.py``.

Run from the repo root:
    C:/venvs/cs224w/Scripts/python.exe third_party/fetch_graphage_kaggle.py
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
from config import EXTERNAL_DIR  # noqa: E402

OUT_ROOT = EXTERNAL_DIR / "graphage_kaggle"
API = "https://www.kaggle.com/api/v1/datasets/download/{slug}"

# Kaggle slug -> folder name the notebook uses under /kaggle/input/.
DATASETS = {
    "sakibahmedthesis/checkpoint": "checkpoint",      # trained GraphAge weights
    "salehsakibahmed/cpgsite-info": "cpgsite-info",   # Illumina 27K manifest
    "sakibahmed91/graph-age": "graph-age",            # helper files (CpG list, ...)
    "sakibahmed91/graph-age-images": "graph-age-images",  # figures shown in the notebook
}

# Archives of model weights are deleted after extraction: the project rule keeps
# checkpoint files over 100 MB out of the synced folder (each .pth here is 87 MB,
# the zip is 118 MB). The manifest keeps the zip's size and sha256.
REMOVE_ARCHIVE = {"checkpoint"}


def sha256_of(path: Path) -> str:
    """SHA-256 of a file, read in 1 MB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(slug: str, dest: Path) -> str:
    """Download the dataset zip to ``dest``; return the final (redirected) URL."""
    req = urllib.request.Request(API.format(slug=slug), headers={"User-Agent": "cs224w-project"})
    with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
        final_url = r.geturl()
        while chunk := r.read(1 << 20):
            f.write(chunk)
    return final_url


def safe_extract(zip_path: Path, out_dir: Path) -> list[dict]:
    """List the zip, refuse unsafe member names, then extract into ``out_dir``."""
    with zipfile.ZipFile(zip_path) as z:
        members = z.infolist()
        for m in members:
            name = m.filename
            if name.startswith(("/", "\\")) or ".." in Path(name).parts or ":" in name:
                raise ValueError(f"unsafe member name in {zip_path.name}: {name!r}")
        z.extractall(out_dir)
    return [{"name": m.filename, "size": m.file_size} for m in members if not m.is_dir()]


def finish_archive(name: str, out_dir: Path, manifest_path: Path) -> None:
    """Delete the zip of a weights dataset after extraction and note it in the manifest."""
    zip_path = out_dir / f"{name}.zip"
    if name not in REMOVE_ARCHIVE or not zip_path.exists():
        return
    manifest = json.loads(manifest_path.read_text())
    for f in manifest["files"]:
        f.setdefault("sha256", sha256_of(out_dir / f["name"]))
    manifest["archive_removed"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2))
    zip_path.unlink()
    print(f"  removed {zip_path.name} (sha256 kept in manifest)")


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for slug, name in DATASETS.items():
        out_dir = OUT_ROOT / name
        manifest_path = out_dir / "manifest.json"
        if manifest_path.exists():
            print(f"{slug}: already downloaded ({manifest_path})")
            finish_archive(name, out_dir, manifest_path)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        zip_path = out_dir / f"{name}.zip"
        print(f"{slug}: downloading ...")
        final_url = download(slug, zip_path)
        # The signed storage URL holds /kaggle-data-sets/<datasetId>/<versionId>/.
        ids = re.search(r"kaggle-data-sets/(\d+)/(\d+)/", final_url)
        files = safe_extract(zip_path, out_dir)
        manifest = {
            "source": f"https://www.kaggle.com/datasets/{slug}",
            "url": API.format(slug=slug),
            "kaggle_dataset_id": int(ids.group(1)) if ids else None,
            "kaggle_version_id": int(ids.group(2)) if ids else None,
            "archive": zip_path.name,
            "size": zip_path.stat().st_size,
            "sha256": sha256_of(zip_path),
            "date": dt.date.today().isoformat(),
            "notebook_input_folder": f"/kaggle/input/{name}",
            "files": [{**f, "sha256": sha256_of(out_dir / f["name"])} for f in files],
            "note": "Public Kaggle dataset used by the GraphAge notebook; untrusted data.",
        }
        manifest_path.write_text(json.dumps(manifest, indent=2))
        finish_archive(name, out_dir, manifest_path)
        print(f"  {manifest['size']:,} bytes, sha256 {manifest['sha256'][:16]}..., "
              f"dataset {manifest['kaggle_dataset_id']} version {manifest['kaggle_version_id']}")
        for f in files:
            print(f"    {f['size']:>12,}  {f['name']}")


if __name__ == "__main__":
    main()
