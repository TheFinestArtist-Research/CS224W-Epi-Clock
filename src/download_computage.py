"""Download selected files of the ComputAgeBench dataset from Hugging Face.

Why a custom downloader instead of ``huggingface_hub``:
  * ``hf_hub_download(local_dir=...)`` writes a ``.cache/huggingface`` folder
    next to the data. Our data folder is synced by Google Drive, and the project
    rules forbid Hugging Face caches inside it.
  * We only need parts of the 38.6 GB repo (meta files, train and/or benchmark
    parquet files, or a few studies).

The script uses only the Python standard library, so it runs before the
project venv exists. Every file is checked against the size and hash that the
Hugging Face API reports (SHA-256 for LFS files, git blob SHA-1 otherwise).
Interrupted downloads resume from the ``.part`` file. Files come from a fixed
dataset commit (``--revision``, default ``config.HF_REVISION``), and a
``manifest.json`` next to the data records that commit and every file's hash.
Files go to ``config.RAW_DIR`` (under ``CS224W_DATA`` if set, else ``../Data``)
unless ``--out`` is given.

Examples (run from the ``Agent/`` folder)::

    python src/download_computage.py --meta
    python src/download_computage.py --split train --workers 4
    python src/download_computage.py --split benchmark --studies GSE100264
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = "computage/computage_bench"
try:  # pinned commit of the dataset repo and the target folder (see config.py)
    from config import HF_REVISION, RAW_DIR as DEFAULT_OUT
except ImportError:  # running the script on its own (or with python -I): same rule as config.DATA_DIR
    HF_REVISION = "3cf52681537b303a5b7e21df03a3ae0a94ed497e"
    _data_env = os.environ.get("CS224W_DATA", "").strip().strip("\"'").strip()
    if _data_env and not Path(_data_env).expanduser().is_absolute():
        raise RuntimeError(f"CS224W_DATA must be an absolute path to the shared Data folder, not {_data_env!r}")
    _data_dir = Path(_data_env).expanduser() if _data_env else Path(__file__).resolve().parents[2] / "Data"
    DEFAULT_OUT = _data_dir / "raw" / "computage_bench"
META_FILES = ["computage_train_meta.tsv", "computage_bench_meta.tsv", "README.md"]
CHUNK = 8 * 1024 * 1024  # 8 MiB


def api_tree(revision: str) -> str:
    return f"https://huggingface.co/api/datasets/{REPO}/tree/{revision}?recursive=true"


def resolve_url(revision: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{path}"


def list_repo_files(revision: str = HF_REVISION) -> list[dict]:
    """Return the repo tree as a list of ``{path, size, sha256 | sha1}`` dicts."""
    with urllib.request.urlopen(api_tree(revision), timeout=60) as resp:
        tree = json.load(resp)
    files = []
    for entry in tree:
        if entry.get("type") != "file":
            continue
        lfs = entry.get("lfs")
        files.append({
            "path": entry["path"],
            "size": lfs["size"] if lfs else entry["size"],
            # LFS files carry the SHA-256 of the content; plain git files carry
            # the git blob SHA-1, which is sha1(b"blob <size>\0" + content).
            "sha256": lfs["oid"] if lfs else None,
            "sha1": None if lfs else entry["oid"],
        })
    return files


def _new_hasher(info: dict):
    if info["sha256"]:
        return hashlib.sha256()
    h = hashlib.sha1()
    h.update(f"blob {info['size']}\0".encode())
    return h


def _expected_digest(info: dict) -> str:
    return info["sha256"] or info["sha1"]


def file_is_valid(dest: Path, info: dict) -> bool:
    """Check size and content hash of an existing file."""
    if not dest.exists() or dest.stat().st_size != info["size"]:
        return False
    h = _new_hasher(info)
    with open(dest, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest() == _expected_digest(info)


def download_one(info: dict, out_dir: Path, revision: str = HF_REVISION, retries: int = 5) -> tuple[str, str]:
    """Download one file with resume and hash check. Returns (path, status)."""
    dest = out_dir / info["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == info["size"]:
        # Size matches: trust it unless the hash disagrees.
        if file_is_valid(dest, info):
            return info["path"], "skipped (already valid)"
        dest.unlink()

    part = dest.with_name(dest.name + ".part")
    url = resolve_url(revision, info["path"])
    for attempt in range(1, retries + 1):
        try:
            h = _new_hasher(info)
            have = part.stat().st_size if part.exists() else 0
            if have > info["size"]:
                part.unlink()
                have = 0
            if have:  # re-hash the bytes we already have before resuming
                with open(part, "rb") as f:
                    while chunk := f.read(CHUNK):
                        h.update(chunk)
            if have < info["size"]:
                req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    if have and resp.status != 206:  # server ignored Range: start over
                        part.unlink()
                        raise IOError("server did not honour Range request")
                    with open(part, "ab") as f:
                        while chunk := resp.read(CHUNK):
                            f.write(chunk)
                            h.update(chunk)
            if part.stat().st_size != info["size"]:
                raise IOError(f"size mismatch: {part.stat().st_size} != {info['size']}")
            if h.hexdigest() != _expected_digest(info):
                part.unlink()
                raise IOError("hash mismatch, restarting from zero")
            part.replace(dest)
            return info["path"], f"ok ({info['size'] / 1e6:.1f} MB)"
        except (urllib.error.URLError, IOError, TimeoutError, ConnectionError) as exc:
            if attempt == retries:
                return info["path"], f"FAILED after {retries} attempts: {exc}"
            time.sleep(5 * attempt)
    return info["path"], "FAILED"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="target folder (mirrors the repo layout)")
    ap.add_argument("--meta", action="store_true", help="download the two meta TSV files and README")
    ap.add_argument("--split", choices=["train", "benchmark"], action="append", default=[],
                    help="download all parquet files of a split (can be repeated)")
    ap.add_argument("--studies", nargs="*", default=None, help="only these GEO DatasetIDs (e.g. GSE100264)")
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads")
    ap.add_argument("--revision", default=HF_REVISION, help="dataset commit (default: the pinned one)")
    ap.add_argument("--dry-run", action="store_true", help="list what would be downloaded and exit")
    args = ap.parse_args()
    data_root = DEFAULT_OUT.parents[1]   # raw/computage_bench -> the Data folder
    if args.out == DEFAULT_OUT and not os.environ.get("CS224W_DATA", "").strip() and not data_root.exists():
        raise SystemExit(f"CS224W_DATA is not set and {data_root} does not exist. Set CS224W_DATA to the "
                         "shared Data folder (README.md, section 2) instead of starting a new data folder.")

    files = list_repo_files(args.revision)
    wanted = []
    for info in files:
        p = info["path"]
        if args.meta and p in META_FILES:
            wanted.append(info)
        for split in args.split:
            if p.startswith(f"data/{split}/") and p.endswith(".parquet"):
                study = p.rsplit("_", 1)[-1].removesuffix(".parquet")
                if args.studies is None or study in args.studies:
                    wanted.append(info)
    if not wanted:
        print("Nothing selected. Use --meta and/or --split.", file=sys.stderr)
        return 1

    total = sum(i["size"] for i in wanted)
    print(f"{len(wanted)} files, {total / 1e9:.2f} GB -> {args.out}")
    if args.dry_run:
        for i in wanted:
            print(f"  {i['path']}  {i['size'] / 1e6:.1f} MB")
        return 0

    # Largest files first so the long downloads start early.
    wanted.sort(key=lambda i: -i["size"])
    failed = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_one, i, args.out, args.revision) for i in wanted]
        for k, fut in enumerate(as_completed(futures), 1):
            path, status = fut.result()
            failed += status.startswith("FAILED")
            print(f"[{k}/{len(wanted)}] {time.time() - t0:7.0f}s  {path}: {status}", flush=True)
    print(f"done in {time.time() - t0:.0f}s, failed={failed}")
    write_manifest(args.out, args.revision, [i for i in wanted if (args.out / i["path"]).exists()])
    return 1 if failed else 0


def write_manifest(out_dir: Path, revision: str, infos: list[dict]) -> None:
    """Record the dataset commit and the hash of every downloaded file (merged with earlier runs)."""
    path = out_dir / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"repo": REPO, "files": {}}
    if manifest.get("revision", revision) != revision:
        print(f"WARNING: manifest revision {manifest['revision']} differs from {revision}")
    manifest["revision"] = revision
    for i in infos:
        manifest["files"][i["path"]] = {"size": i["size"], "sha256": i["sha256"], "git_sha1": i["sha1"]}
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
