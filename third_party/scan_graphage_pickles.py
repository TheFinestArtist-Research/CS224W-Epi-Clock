"""List the globals that downloaded pickles would import, without unpickling them.

Pickles can run code when loaded, so every downloaded ``.pkl`` (and the
``data.pkl`` inside each torch ``.pth`` zip) is scanned first. The scan walks
the opcode stream with ``pickletools.genops`` and records each GLOBAL /
STACK_GLOBAL / INST target. A file passes only if every global is on an exact
allowlist (``SAFE_PICKLE`` for ``.pkl`` files, plus ``SAFE_TORCH`` inside torch
``.pth`` zips): the pandas/numpy data classes seen in our scan
(``results/third_party/pickle_scan.json``), a few closely related data classes
(numpy 2 module names, older pandas index classes), and from ``builtins`` only
``slice``, ``set``, ``frozenset`` and ``complex``. Anything else fails, and so
does any STACK_GLOBAL whose two arguments are not plain strings pushed right
before it, and any EXT1/EXT2/EXT4 opcode (copyreg extension registry).

Any path that contains ``runs_with_test_metrics`` (the closed Drive folder with per-epoch test
metrics) is skipped: the scan does not walk into it, and no file name from it is printed.

Run from the repo root (paths are folders or files; default: the GraphAge inputs):
    C:/venvs/cs224w/Scripts/python.exe -I third_party/scan_graphage_pickles.py [paths...]
"""

from __future__ import annotations

import json
import os
import pickletools
import sys
import zipfile
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
from config import EXTERNAL_DIR as DATA_EXTERNAL  # noqa: E402

DEFAULT_PATHS = [DATA_EXTERNAL / "graphage_kaggle", DATA_EXTERNAL / "kaggle_all_organs4" / "all_organs"]
CLOSED = "runs_with_test_metrics"   # the Drive folder with per-epoch test metrics: never scanned

STR_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
           "SHORT_BINSTRING", "BINSTRING", "STRING"}

# Exact allowlist (module.name). Anything else fails the scan.
# Seen in results/third_party/pickle_scan.json (2026-10-10):
SEEN_PICKLE = {
    "builtins.slice",
    "numpy.core.multiarray._reconstruct", "numpy.core.numeric._frombuffer",
    "numpy.dtype", "numpy.ndarray",
    "pandas._libs.internals._unpickle_block",
    "pandas.core.frame.DataFrame", "pandas.core.series.Series",
    "pandas.core.indexes.base.Index", "pandas.core.indexes.base._new_Index",
    "pandas.core.indexes.range.RangeIndex",
    "pandas.core.internals.managers.BlockManager",
    "pandas.core.internals.managers.SingleBlockManager",
}
# A few closely related data classes (other numpy/pandas versions write these names).
KNOWN_DATA = {
    "builtins.set", "builtins.frozenset", "builtins.complex",
    # protocol 0-2 spellings of the same (Python 2 module name; bytes rebuilt via _codecs.encode)
    "__builtin__.slice", "__builtin__.set", "__builtin__.frozenset", "__builtin__.complex",
    "_codecs.encode",
    "numpy._core.multiarray._reconstruct", "numpy._core.numeric._frombuffer",
    "numpy.core.multiarray.scalar", "numpy._core.multiarray.scalar",
    "pandas.core.indexes.numeric.Int64Index", "pandas.core.indexes.numeric.Float64Index",
    "pandas.core.indexes.multi.MultiIndex",
    "pandas.core.internals.blocks.new_block",
}
SAFE_PICKLE = frozenset(SEEN_PICKLE | KNOWN_DATA)
# Torch checkpoints (data.pkl inside the .pth zip): seen = OrderedDict, FloatStorage,
# _rebuild_tensor_v2; the rest are the other plain storage/tensor rebuild helpers.
SAFE_TORCH = frozenset({
    "collections.OrderedDict",
    "torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_parameter",
    "torch.FloatStorage", "torch.LongStorage", "torch.DoubleStorage", "torch.IntStorage",
    "torch.HalfStorage", "torch.BoolStorage", "torch.ByteStorage", "torch.BFloat16Storage",
    "torch.storage.UntypedStorage", "torch.float32", "torch.int64",
})


def scan(data: bytes) -> set[str]:
    """Return the set of ``module.name`` globals referenced by a pickle stream.

    STACK_GLOBAL takes its module and name from the stack. We only accept the
    plain pattern that pickle itself writes: two string pushes (or memo gets of
    strings) right before it, optionally each followed by a memo put. Any other
    pattern is recorded as ``?STACK_GLOBAL`` (not allowlisted, so the file fails).
    """
    found, memo = set(), {}
    recent: list = []          # values pushed since the last "other" opcode
    for op, arg, _ in pickletools.genops(data):
        name = op.name
        if name in STR_OPS:
            recent.append(arg)
        elif name in ("BINPUT", "LONG_BINPUT", "PUT"):
            memo[arg] = recent[-1] if recent else None
        elif name == "MEMOIZE":
            memo[len(memo)] = recent[-1] if recent else None
        elif name in ("BINGET", "LONG_BINGET", "GET"):
            recent.append(memo.get(arg))
        elif name == "GLOBAL":
            found.add(arg.replace(" ", "."))
            recent = []
        elif name == "INST":
            found.add(arg.replace(" ", "."))
            recent = []
        elif name == "STACK_GLOBAL":
            if len(recent) >= 2 and isinstance(recent[-2], str) and isinstance(recent[-1], str):
                found.add(f"{recent[-2]}.{recent[-1]}")
            else:
                found.add("?STACK_GLOBAL")
            recent = []
        elif name in ("EXT1", "EXT2", "EXT4"):
            found.add(f"?{name}")
            recent = []
        else:
            recent = []
    return found


def is_safe(g: str, torch_ok: bool) -> bool:
    """True if a global is on the exact allowlist (torch helpers only inside .pth zips)."""
    return g in SAFE_PICKLE or (torch_ok and g in SAFE_TORCH)


def scan_file(path: Path) -> dict:
    """Scan one .pkl file or the pickles inside one torch .pth zip."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            globs = set()
            for info in z.infolist():
                if info.filename.endswith(".pkl"):
                    globs |= scan(z.read(info.filename))
        torch_ok = True
    else:
        globs = scan(path.read_bytes())
        torch_ok = False
    bad = sorted(g for g in globs if not is_safe(g, torch_ok))
    return {"file": str(path), "globals": sorted(globs), "unsafe": bad, "safe": not bad}


def find_pickles(root: Path) -> list[Path]:
    """``root`` itself if it is a file, else the .pkl and .pth files under it, sorted.

    Skips every path that contains ``CLOSED``: the folder is never walked, so none of its
    file names is read or printed.
    """
    if CLOSED in str(root.resolve()):
        print(f"skipped {root}: inside {CLOSED} (closed folder)")
        return []
    if root.is_file():
        return [root]
    files = []
    for folder, subfolders, names in os.walk(root):
        subfolders[:] = [d for d in subfolders if CLOSED not in d]   # do not walk into the closed folder
        files += [Path(folder) / n for n in names if Path(n).suffix in (".pkl", ".pth") and CLOSED not in n]
    return sorted(files)


def main(argv: list[str]) -> int:
    roots = [Path(a) for a in argv] or DEFAULT_PATHS
    files = []
    for r in roots:
        files += find_pickles(r)
    results = [scan_file(f) for f in files]
    for res in results:
        flag = "OK  " if res["safe"] else "FAIL"
        print(f"{flag} {Path(res['file']).name}: {', '.join(res['globals'])}")
        if res["unsafe"]:
            print(f"     unsafe: {res['unsafe']}")
    n_bad = sum(not r["safe"] for r in results)
    print(f"\n{len(results)} files scanned, {n_bad} failed.")
    out = AGENT_DIR / "results" / "third_party" / "pickle_scan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
