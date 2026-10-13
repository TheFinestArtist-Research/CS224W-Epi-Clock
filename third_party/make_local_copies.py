"""Write local working copies of the GraphAge notebook and the graphage-seq script.

The authors gave permission (by email to Leonardo, 2026-10-10) to run their
code. Their code stays outside our git repo, in ``Data/external/code/``; this
script only reads the pinned clones there and writes patched working copies
next to them:

* ``GraphAge_local/graphage_local.py``: the notebook
  ``graphage-final-version-for-result-and-explanation.ipynb`` as a script in
  "percent" cell format (``# %% [cell N]``), so the cells keep their notebook
  order and number. ``third_party/run_graphage.py`` runs the cells in one
  namespace, like Jupyter.
* ``graphage-seq_local/graphagewithseq_no_cnn_local.py``: Li et al.'s main
  script with local input paths. ``third_party/run_graphage_seq.py`` runs it.
* ``seq-graph-aging_local/graphagewithseq_no_cnn_local.py``: the same script from
  the authors' MIT-licensed repo (anonymous-26-coder/seq-graph-aging, a cleaned-up
  copy of the code; LICENSE added 2026-10-12), with the same local paths.
  ``run_graphage_seq.py --source seq-graph-aging`` runs it.

Only these kinds of edits are made, and each one is listed in
``CHANGES.json`` next to the copy (and summarized in ``third_party/README.md``):
input paths, shell magics (``!pip``, ``!ls``) commented out, cells that need
TensorFlow/Keras (AltumAge comparison) or data that is not public
(the "unhelathy-dataset" Kaggle input) dropped, one unused import of a package
that is not installed (rapidfuzz) dropped, and ``torch.load`` given
``map_location`` and ``weights_only=True``. Data selection, splits, graph
construction, model, training, and evaluation code is not edited.

Run from the repo root:
    C:/venvs/cs224w/Scripts/python.exe third_party/make_local_copies.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
from config import EXTERNAL_DIR  # noqa: E402

CODE_DIR = EXTERNAL_DIR / "code"
GRAPHAGE_REPO = CODE_DIR / "GraphAge"
GRAPHAGE_COMMIT = "0dd3f373ead947e771ad7e66d4a68838c73d57f5"
GRAPHAGE_NB = "graphage-final-version-for-result-and-explanation.ipynb"
SEQ_REPO = CODE_DIR / "graphage-seq"
SEQ_COMMIT = "f65fb8c3943cf5743ceb5cc0ac233fe41047e83f"
SEQ_SCRIPT = "graphagewithseq_no_cnn.py"
SEQ_MIT_REPO = CODE_DIR / "seq-graph-aging"
SEQ_MIT_COMMIT = "f3b3f1c79bd5d4b9a3056cb1d014ddc64d7a907b"

KAGGLE_DIR = EXTERNAL_DIR / "graphage_kaggle"       # checkpoint, cpgsite-info, graph-age, images
ALL_ORGANS4_DIR = EXTERNAL_DIR / "kaggle_all_organs4"  # holds all_organs/*.pkl

# ---------------------------------------------------------------------------
# GraphAge notebook: cells dropped (index -> reason). Indices are notebook cell
# positions (0-based, markdown included), as printed in the copy's markers.
# ---------------------------------------------------------------------------
TF_REASON = "AltumAge comparison needs TensorFlow/Keras (not installed here)"
UNHEALTHY_REASON = ("needs Kaggle input 'unhelathy-dataset' (case-study samples), which is not among "
                    "the authors' public Kaggle datasets")
GRAPHAGE_DROP = {
    16: "imports rapidfuzz (not installed); only used by the sanity print in cell 34",
    34: "sanity print with rapidfuzz.normalized_distance; not used by the pipeline",
    171: UNHEALTHY_REASON, 172: UNHEALTHY_REASON, 174: UNHEALTHY_REASON,
    175: UNHEALTHY_REASON, 177: UNHEALTHY_REASON, 179: UNHEALTHY_REASON,
    200: "asks for keyboard input() to resume a GNNExplainer run; explanation is not run",
    202: UNHEALTHY_REASON, 203: UNHEALTHY_REASON, 204: UNHEALTHY_REASON,
    209: "rebuilds the test loader for the explanation run (needs cell 200)",
    217: TF_REASON, 218: TF_REASON, 219: TF_REASON, 220: TF_REASON, 221: TF_REASON,
    224: TF_REASON, 226: TF_REASON, 228: TF_REASON, 229: TF_REASON, 230: TF_REASON,
    231: TF_REASON, 243: TF_REASON + "; also " + UNHEALTHY_REASON, 246: TF_REASON,
    248: TF_REASON, 249: TF_REASON, 250: TF_REASON, 251: TF_REASON, 253: TF_REASON,
    254: TF_REASON, 257: TF_REASON, 258: TF_REASON, 259: TF_REASON, 260: TF_REASON,
    262: TF_REASON,
}
# Exact text edits inside kept cells: index -> [(old, new, reason)].
GRAPHAGE_EDITS = {
    161: [("model.load_state_dict(torch.load(save_path))",
           "model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))",
           "device: map the checkpoint to the local device; weights_only=True loads tensors only")],
}
# Path prefixes: Kaggle input folders -> local folders (names in the header cell).
GRAPHAGE_PATHS = [
    ("'/kaggle/input/all-organs4/", "ALL_ORGANS4 + '/"),
    ('"/kaggle/input/all-organs4/', 'ALL_ORGANS4 + "/'),
    ("'/kaggle/input/", "KAGGLE_INPUT + '/"),
    ('"/kaggle/input/', 'KAGGLE_INPUT + "/'),
]

# ---------------------------------------------------------------------------
# graphage-seq script: exact text edits (old, new, reason).
# ---------------------------------------------------------------------------
SEQ_EDITS = [
    ('file_path = "/data/projects/punim2698/yao14/graphage_seq/cpgsite-info/GPL8490_HumanMethylation27_270596_v.1.2.csv"',
     'file_path = KAGGLE_INPUT + "/cpgsite-info/GPL8490_HumanMethylation27_270596_v.1.2.csv"',
     "input path (same manifest as the GraphAge Kaggle input; equal to the repo copy up to CRLF)"),
    ("'/data/projects/punim2698/yao14/graphage_seq/graph-age/example_dependencies/multi_platform_cpgs.pkl'",
     "KAGGLE_INPUT + '/graph-age/example_dependencies/multi_platform_cpgs.pkl'",
     "input path"),
    ("folder_paths = ['/data/projects/punim2698/yao14/graphage_seq/all-organs4/all_organs']",
     "folder_paths = [ALL_ORGANS4 + '/all_organs']",
     "input path"),
    ("CHECKPOINT_DIR = '/data/projects/punim2698/yao14/graphage_seq/checkpoint'",
     "CHECKPOINT_DIR = os.environ.get('GRAPHAGE_SEQ_CHECKPOINT_DIR', 'checkpoint')",
     "output path: checkpoints (~260 MB each) go to a local run folder outside the synced Drive"),
]
# The MIT repo's script reads its paths from constants under GRAPHAGE_BASE_DIR; point them at the
# same local folders as above.
SEQ_MIT_EDITS = [
    ("CPG_INFO_PATH   = os.path.join(BASE_DIR, 'cpgsite-info/GPL8490_HumanMethylation27_270596_v.1.2.csv')",
     "CPG_INFO_PATH   = KAGGLE_INPUT + '/cpgsite-info/GPL8490_HumanMethylation27_270596_v.1.2.csv'",
     "input path"),
    ("ALTUMAGE_CPGS   = os.path.join(BASE_DIR, 'graph-age/example_dependencies/multi_platform_cpgs.pkl')",
     "ALTUMAGE_CPGS   = KAGGLE_INPUT + '/graph-age/example_dependencies/multi_platform_cpgs.pkl'",
     "input path"),
    ("DATA_DIR        = os.path.join(BASE_DIR, 'all-organs4/all_organs')",
     "DATA_DIR        = ALL_ORGANS4 + '/all_organs'",
     "input path"),
    ("CHECKPOINT_DIR  = os.path.join(BASE_DIR, 'checkpoint_seq_no_CNN')",
     "CHECKPOINT_DIR  = os.environ.get('GRAPHAGE_SEQ_CHECKPOINT_DIR', 'checkpoint')",
     "output path: checkpoints go to a local run folder outside the synced Drive"),
]


def sha256_of(path: Path) -> str:
    """SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_commit(repo: Path, commit: str) -> None:
    """Stop if the clone is not at the pinned commit."""
    head = subprocess.run(["git", "-c", "core.longpaths=true", "-C", str(repo), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()
    if head != commit:
        raise SystemExit(f"{repo.name} is at {head}, expected {commit}")


PERMISSION = "Used with the authors' permission (email to\n# Leonardo, 2026-10-10)."
MIT_TERMS = "MIT license (LICENSE file in the authors'\n# repo)."


def header(kind: str, terms: str = PERMISSION) -> str:
    """Header added at the top of a working copy (local paths, provenance, terms of use)."""
    return (
        f"# LOCAL WORKING COPY of {kind} -- generated by third_party/make_local_copies.py.\n"
        f"# Not part of the CS224W repo. {terms} Every edit is listed in CHANGES.json next to this file.\n"
        "import os  # [local] needed for the input paths below\n"
        f"KAGGLE_INPUT = os.environ.get('GRAPHAGE_KAGGLE_INPUT', r'{KAGGLE_DIR.as_posix()}')\n"
        f"ALL_ORGANS4 = os.environ.get('GRAPHAGE_ALL_ORGANS4', r'{ALL_ORGANS4_DIR.as_posix()}')\n"
    )


def make_graphage_copy() -> dict:
    """Write GraphAge_local/graphage_local.py and its CHANGES.json."""
    check_commit(GRAPHAGE_REPO, GRAPHAGE_COMMIT)
    nb_path = GRAPHAGE_REPO / GRAPHAGE_NB
    cells = json.loads(nb_path.read_text(encoding="utf-8"))["cells"]
    out_dir = CODE_DIR / "GraphAge_local"
    out_dir.mkdir(exist_ok=True)
    changes = []
    parts = ["# %% [local header]\n" + header(f"GraphAge notebook {GRAPHAGE_NB} @ {GRAPHAGE_COMMIT[:7]}")]
    for i, c in enumerate(cells):
        src = "".join(c["source"])
        if c["cell_type"] != "code":
            body = "\n".join("# " + line for line in src.splitlines())
            parts.append(f"# %% [markdown {i}]\n{body}\n")
            continue
        marker = f"# %% [cell {i}] exec={c.get('execution_count')}"
        if i in GRAPHAGE_DROP:
            changes.append({"cell": i, "change": "dropped", "reason": GRAPHAGE_DROP[i]})
            body = "\n".join("# [local dropped] " + line for line in src.splitlines())
            parts.append(f"{marker} DROPPED: {GRAPHAGE_DROP[i]}\n{body}\n")
            continue
        for old, new, reason in GRAPHAGE_EDITS.get(i, []):
            if old not in src:
                raise SystemExit(f"cell {i}: text to edit not found: {old!r}")
            src = src.replace(old, new)
            changes.append({"cell": i, "change": "edited", "old": old, "new": new, "reason": reason})
        for old, new in GRAPHAGE_PATHS:
            if old in src:
                n = src.count(old)
                src = src.replace(old, new)
                changes.append({"cell": i, "change": "path", "old": old, "new": new, "count": n,
                                "reason": "Kaggle input folder -> local folder"})
        lines = []
        for line in src.splitlines():
            if line.lstrip().startswith("!"):
                lines.append("# [local shell magic removed] " + line)
                changes.append({"cell": i, "change": "shell magic commented out", "old": line.strip(),
                                "reason": "IPython shell command, not Python (installs/listing only)"})
            else:
                lines.append(line)
        parts.append(f"{marker}\n" + "\n".join(lines) + "\n")
    script = out_dir / "graphage_local.py"
    script.write_text("\n".join(parts), encoding="utf-8")
    info = {"source": f"https://github.com/bojack-horseman91/GraphAge/blob/{GRAPHAGE_COMMIT}/{GRAPHAGE_NB}",
            "commit": GRAPHAGE_COMMIT, "source_sha256": sha256_of(nb_path),
            "copy": str(script), "n_cells": len(cells), "changes": changes}
    (out_dir / "CHANGES.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def make_seq_copy(repo: Path = SEQ_REPO, commit: str = SEQ_COMMIT, edits: list = SEQ_EDITS,
                  github: str = "yaoli2022/graphage-seq", terms: str = PERMISSION) -> dict:
    """Write <repo name>_local/graphagewithseq_no_cnn_local.py and its CHANGES.json."""
    check_commit(repo, commit)
    src_path = repo / SEQ_SCRIPT
    text = src_path.read_text(encoding="utf-8")
    changes = []
    for old, new, reason in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{SEQ_SCRIPT}: expected one match for {old!r}, found {text.count(old)}")
        text = text.replace(old, new)
        changes.append({"change": "edited", "old": old, "new": new, "reason": reason})
    out_dir = CODE_DIR / f"{repo.name}_local"
    out_dir.mkdir(exist_ok=True)
    script = out_dir / "graphagewithseq_no_cnn_local.py"
    script.write_text(header(f"{repo.name} {SEQ_SCRIPT} @ {commit[:7]}", terms) + text, encoding="utf-8")
    info = {"source": f"https://github.com/{github}/blob/{commit}/{SEQ_SCRIPT}",
            "commit": commit, "source_sha256": sha256_of(src_path),
            "copy": str(script), "changes": changes}
    (out_dir / "CHANGES.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> None:
    mit = make_seq_copy(SEQ_MIT_REPO, SEQ_MIT_COMMIT, SEQ_MIT_EDITS, "anonymous-26-coder/seq-graph-aging", MIT_TERMS)
    for info in (make_graphage_copy(), make_seq_copy(), mit):
        kinds = {}
        for ch in info["changes"]:
            kinds[ch["change"]] = kinds.get(ch["change"], 0) + 1
        print(f"wrote {info['copy']}\n  from {info['source']}\n  changes: {kinds}")


if __name__ == "__main__":
    main()
