"""Write stalled_<name>.json for a P3 run (or a P4 run under the old 10-epoch rule) that the queue stopped.

The P3 (run_graphage.py) and P4 (run_relage.py) runners do not check the stall rule themselves.
The queue script reads the authors' per-epoch lines ("Epoch k/1000, Loss ..., R2: x") from the
run's console log, stops the run, and then calls this script. The record lets
src/analyze_third_party_lso.py list the run as "not trained (stall rule)", and the queue skip it:
a stalled run is not resumed (protocol_p1.md section 8).

Usage (from Agent/):
    python third_party/mark_stalled.py --run graphage_lso --fold 0 --arm none --epochs 5 \
        --log <console log of the run>

The script checks the rule again (the first N training R2 values all <= 0) and refuses to
write the record otherwise. It never overwrites an existing record. P4 runs under the fit rule
(protocol section 8, 2026-10-16 15:12) write their own record (``run_relage.py``). It copies the training loss, validation MAE and learning rate of
each finished epoch from the run's train_log CSV (not the test MAE).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results" / "third_party"
R2_LINE = re.compile(r"^Epoch (\d+)/1000, Loss.*R2: (-?[0-9.eE+-]+)")


def train_r2(log_text: str) -> list[float]:
    """Training R2 per epoch from the "Epoch k/1000, Loss ..., R2: x" lines, in epoch order.

    The authors print this line before validation and before our checkpoint. A try killed after
    the line but before the checkpoint reruns that epoch on --resume and prints it again; the
    last line of an epoch is the one the run's history keeps, so it wins.
    """
    by_epoch = {int(m.group(1)): float(m.group(2))
                for line in log_text.splitlines() if (m := R2_LINE.match(line))}
    return [by_epoch[k] for k in sorted(by_epoch)]


def stall_record(r2: list[float], n: int, log_csv: Path | None, fold: int, arm: str, tag: str) -> dict:
    """The stalled_*.json content; raises ValueError if the rule did not fire."""
    if len(r2) < n or any(x > 0 for x in r2[:n]):
        raise ValueError(f"stall rule not met: need {n} training R2 values <= 0, got {r2[:n]}")
    rec = {"fold": fold, "arm": arm, "tag": tag, "smoke": False, "result": "not trained (stall rule)",
           "stop_reason": f"training R2 <= 0 in each of the first {n} epochs (stopped by the queue)",
           "stall_rule": {"epochs": n, "rule": f"training R2 <= 0 in each of the first {n} epochs "
                                               "(protocol_p1.md section 8, 08:01 and 08:51)", "fired": True},
           "train_r2": r2, "epochs_run": len(r2)}
    if log_csv is not None and log_csv.exists():
        h = pd.read_csv(log_csv)
        rec["epochs_run"] = int(len(h))
        rec["history"] = {k: h[k].tolist() for k in ("train_loss", "val_mae", "lr") if k in h}
        rec["log_csv"] = str(log_csv)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, choices=["graphage_lso", "relage_lso"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--epochs", type=int, required=True, help="N of the stall rule (P3 5, P4 10)")
    ap.add_argument("--log", type=Path, required=True, help="console log of the run")
    args = ap.parse_args()
    name = f"f{args.fold}_{args.arm}{args.tag}"
    out_dir = RESULTS / args.run
    if (out_dir / f"summary_{name}.json").exists():
        raise SystemExit(f"summary_{name}.json exists: the run finished, not marking it stalled")
    r2 = train_r2(args.log.read_text(encoding="utf-8", errors="replace"))
    rec = stall_record(r2, args.epochs, out_dir / f"train_log_{name}.csv", args.fold, args.arm, args.tag)
    path = out_dir / f"stalled_{name}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; a stall record is not overwritten")
    path.write_text(json.dumps(rec, indent=2))
    print(f"wrote {path} (training R2 of epochs 1-{len(r2)}: {', '.join(f'{x:.3f}' for x in r2)})")


if __name__ == "__main__":
    main()
