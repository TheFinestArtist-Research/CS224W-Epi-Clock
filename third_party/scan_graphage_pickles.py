"""List the globals that downloaded pickles would import, without unpickling them.

Pickles can run code when loaded, so every downloaded ``.pkl`` (and the
``data.pkl`` inside each torch ``.pth`` zip) is scanned first. The scan walks
the opcode stream with ``pickletools.genops`` and records each GLOBAL /
STACK_GLOBAL target. A file passes only if every global is a plain data class
from pandas, numpy, sklearn, builtins (for pickles) or torch tensor rebuild
helpers (for torch checkpoints).

Run from the repo root (paths are folders or files; default: the GraphAge inputs):
    C:/venvs/cs224w/Scripts/python.exe -I third_party/scan_graphage_pickles.py [paths...]
"""

from __future__ import annotations

import json
import pickletools
import sys
import zipfile
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
DATA_EXTERNAL = AGENT_DIR.parent / "Data" / "external"
DEFAULT_PATHS = [DATA_EXTERNAL / "graphage_kaggle"]

STR_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
           "SHORT_BINSTRING", "BINSTRING", "STRING"}

# Allowed global prefixes (module.name). Anything else fails the scan.
SAFE_PREFIXES = (
    "pandas.", "numpy.", "sklearn.",
    "builtins.", "__builtin__.", "copyreg._reconstructor", "_codecs.encode",
    "collections.OrderedDict",
    "datetime.",
)
SAFE_TORCH = {
    "torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_parameter",
    "torch.FloatStorage", "torch.LongStorage", "torch.DoubleStorage", "torch.IntStorage",
    "torch.HalfStorage", "torch.BoolStorage", "torch.ByteStorage", "torch.BFloat16Storage",
    "torch.storage.UntypedStorage", "torch.float32", "torch.int64",
}


def scan(data: bytes) -> set[str]:
    """Return the set of ``module.name`` globals referenced by a pickle stream."""
    found, strings, memo = set(), [], {}
    last = None
    for op, arg, _ in pickletools.genops(data):
        name = op.name
        if name in STR_OPS:
            last = arg
            strings.append(arg)
        elif name in ("BINPUT", "LONG_BINPUT", "PUT"):
            memo[arg] = last
        elif name == "MEMOIZE":
            memo[len(memo)] = last
        elif name in ("BINGET", "LONG_BINGET", "GET"):
            last = memo.get(arg)
            if isinstance(last, str):
                strings.append(last)
        elif name == "GLOBAL":
            found.add(arg.replace(" ", "."))
            last = None
        elif name == "STACK_GLOBAL":
            found.add(f"{strings[-2]}.{strings[-1]}" if len(strings) >= 2 else "?STACK_GLOBAL")
            last = None
        else:
            last = None
    return found


def is_safe(g: str, torch_ok: bool) -> bool:
    """True if a global is on the allowlist."""
    return g.startswith(SAFE_PREFIXES) or (torch_ok and g in SAFE_TORCH)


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


def main(argv: list[str]) -> int:
    roots = [Path(a) for a in argv] or DEFAULT_PATHS
    files = []
    for r in roots:
        files += [r] if r.is_file() else sorted(p for p in r.rglob("*") if p.suffix in (".pkl", ".pth"))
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
