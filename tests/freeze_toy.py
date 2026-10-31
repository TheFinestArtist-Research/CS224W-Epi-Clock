"""A synthetic F2 freeze for tests, in push_io's format (``push_io.write_freeze``).

``write_freeze(root, commit)`` fills in, under the results/dev_lk_push/ folder ``root``, the
files a freeze hashes that the test has not written itself (``write_inputs``: registry.csv and
C10's winners.csv, blend_w.csv and frozen_rstar.json, with small placeholder contents), then
writes freeze_F2.json for ``commit`` with the given S5 --fold-models files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import push_io  # noqa: E402

WINNERS = "fold_seed,fold,clock,config_id,model,k,gate_fallback,status\n"
BLEND = "fold_seed,fold,blend,clock,w,status\n"
REGISTRY = "kind,config_id,status\nruns,0123456789,ok\n"


def write_inputs(root: Path, rstar: dict | None = None, w: float | None = None, runs=("_xx_s1",)) -> None:
    """Write the files of ``push_io.FREEZE_FILES`` that are missing under ``root``."""
    root = Path(root)
    (root / "selection").mkdir(parents=True, exist_ok=True)
    for rel, text in (("registry.csv", REGISTRY), ("selection/winners.csv", WINNERS),
                      ("selection/blend_w.csv", BLEND)):
        if not (root / rel).exists():
            (root / rel).write_text(text, encoding="utf-8")
    record = root / "selection" / "frozen_rstar.json"
    if not record.exists():
        record.write_text(json.dumps({"status": "ok" if rstar else "needs_reps", "rstar": rstar, "w": w,
                                      "frozen_enet": None, "inputs": {"runs": list(runs)}}) + "\n",
                          encoding="utf-8")


def write_freeze(root: Path, commit: str, fold_models=(), **record) -> dict:
    """``write_inputs``, then freeze_F2.json under ``root`` (an earlier one is replaced)."""
    write_inputs(root, **record)
    (Path(root) / "freeze_F2.json").unlink(missing_ok=True)
    return push_io.write_freeze(commit, fold_models, root=root)


def pilot_f2(results: Path, monkeypatch) -> dict:
    """F2 as train_gnn's pilot guard sees it: a valid freeze under ``results``/dev_lk_push, with
    git's check that it is committed replaced (the test seam ``train_gnn.freeze_committed``)."""
    import train_gnn

    monkeypatch.setattr(train_gnn, "freeze_committed", lambda path: True)
    return write_freeze(Path(results) / "dev_lk_push", "a" * 40)
