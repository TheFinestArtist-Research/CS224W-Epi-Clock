"""ComputAgeBench confirmation (zr, exploratory): C2 (and C1) under LSO with 10 fold seeds.

Rules: reports/plan/plan_ri_confirm_cab_zr_20261210.md (registered before any fit). The model
code is that of ``scripts/ri_kaggle_lso_zr.py``, reused unchanged. Only the rows and seeds
differ:

- Unit u = 5 * seed + fold for fold seeds 0-9 (``results/splits/outer_folds.csv``, ``lso_s*``)
  and outer folds 0-4: 50 units. A unit plays the part of a Kaggle "fold" in the reused code, so
  the run folder is ``f{u}/rot{r}``.
- Inside a unit, the outer-training cohorts form 5 cohort groups
  (``splits.make_folds("lso", cohorts, donors, 5, seed=4000 + 1000 * seed + fold)``). Rotation r
  validates on group r and fits on the other four. The outer test fold is predicted once per
  rotation after its fits and never enters a choice.
- Model seeds: 100000 (C2) or 200000 (C1) + 10 * (5 * u + r) + replica.

Commands (from the private clone, CS224W_DATA = the ComputAgeBench data folder)::

    python scripts/ri_cab_lso_zr.py --run <folder> --sealed --smoke
    python scripts/ri_cab_lso_zr.py --run <folder>
    python scripts/ri_cab_lso_zr.py --run <folder> --replay
    python scripts/ri_cab_lso_zr.py --run <folder> --export results/ri_cab_lso_zr
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import ri_kaggle_lso_zr as rk  # noqa: E402  (also puts src/ on sys.path)
from splits import make_folds  # noqa: E402

FOLD_SEEDS = tuple(range(10))
UNITS = tuple(range(50))
SEED_BASE = {"C2_year_huber3_PLE_TabM": 100000, "C1_HuberMLP": 200000}


def unit_of(seed: int, fold: int) -> int:
    """Unit index of (fold seed, outer fold)."""
    return 5 * seed + fold


def seed_of(candidate: str, unit: int, rotation: int, replica: int) -> int:
    """Registered model seed (plan section 4)."""
    return SEED_BASE[candidate] + 10 * (5 * unit + rotation) + replica


def rotation_rows(folds: pd.DataFrame, cohorts: np.ndarray, donors: np.ndarray, unit: int,
                  rotation: int) -> dict:
    """Row positions (fit, va, te) of one rotation of one unit; whole cohorts only."""
    seed, fold = divmod(unit, 5)
    f = folds[f"lso_s{seed}"].to_numpy()
    te, tr = np.flatnonzero(f == fold), np.flatnonzero(f != fold)
    g = make_folds("lso", cohorts[tr], donors[tr], 5, seed=4000 + 1000 * seed + fold)
    rows = {"fit": tr[g != rotation], "va": tr[g == rotation], "te": te}
    for a, b in (("fit", "va"), ("fit", "te"), ("va", "te")):
        assert not set(cohorts[rows[a]]) & set(cohorts[rows[b]]), (a, b)
        assert not set(donors[rows[a]]) & set(donors[rows[b]]), (a, b)
    return rows


def load_data():
    """ComputAgeBench matrix (memory map), CpGs, samples, folds, cohorts and donors."""
    from data import donor_ids, study_groups

    folder = Path(os.environ["CS224W_DATA"]) / "processed"
    X = np.load(folder / "train_common_betas.npy", mmap_mode="r")
    cpgs = (folder / "train_common_cpgs.txt").read_text().split()
    samples = pd.read_csv(folder / "train_common_samples.tsv", sep="\t", index_col=0)
    folds = pd.read_csv(rk.runner.ROOT / "results/splits/outer_folds.csv", index_col=0).loc[samples.index]
    cohorts, donors = study_groups(samples), donor_ids(samples)
    np.testing.assert_array_equal(folds["cohort"].to_numpy(), cohorts)
    age = samples["Age"].to_numpy(dtype=np.float64)
    return X, cpgs, samples.index.astype(str).to_numpy(), np.asarray(cohorts).astype(str), \
        np.asarray(donors).astype(str), folds, age


def install() -> None:
    """Point the reused Kaggle code at the 50 units and the registered seeds."""
    rk.FOLDS = UNITS
    rk.ROTATION_GROUPS = (0, 1, 2, 3, 4)   # rotation r validates on cohort group r
    rk.seed_of = seed_of
    rk.SEED_BASE = SEED_BASE
    rk.STUDY = "ComputAgeBench confirmation (zr, exploratory)"


def main() -> None:
    """Run, replay or export (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--sealed", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--units", type=int, nargs="*", default=list(UNITS))
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--export", type=Path)
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.3)
    a = ap.parse_args()
    if a.smoke and not a.sealed:
        raise SystemExit("--smoke needs --sealed")
    install()
    a.run.mkdir(parents=True, exist_ok=True)
    manifest = dict(study=rk.STUDY, units=list(UNITS), fold_seeds=list(FOLD_SEEDS), lrs=list(rk.LRS),
                    replicas=list(rk.REPLICAS), epochs=rk.EPOCHS, candidates=list(rk.CANDIDATES),
                    seed_base=SEED_BASE, sealed=a.sealed, smoke=a.smoke,
                    registration="reports/plan/plan_ri_confirm_cab_zr_20261210.md",
                    source_sha256={p.name: rk.sha_file(p) for p in [Path(__file__), Path(rk.__file__),
                                                                     Path(rk.runner.__file__), Path(rk.ple.__file__)]})
    mp = a.run / "manifest.json"
    if mp.exists() and json.loads(mp.read_text(encoding="utf-8")) != json.loads(json.dumps(manifest)):
        raise SystemExit(f"{mp}: made with other settings or code")
    if not mp.exists():
        rk.write_json(manifest, mp)
    if a.replay:
        rep = rk.replay(a.run)
        rk.write_json(rep, a.run / "replay_audit.json")
        print(json.dumps(rep, indent=2))
        return
    X, cpgs, ids, cohorts, donors, folds, age = load_data()
    if a.export:
        if not json.loads((a.run / "replay_audit.json").read_text())["passed"]:
            raise SystemExit("replay has not passed")
        a.export.mkdir(parents=True, exist_ok=True)
        parts = []
        for u in UNITS:
            p = rk.fold_predictions(a.run, u, ids, cohorts, age)
            seed, fold = divmod(u, 5)
            parts.append(p.rename(columns={"dataset": "cohort"}).assign(seed=seed, fold=fold, unit=u))
        pred = pd.concat(parts, ignore_index=True)
        pred.to_csv(a.export / "predictions.csv.gz", index=False)
        rk.write_json({**manifest, "replay": json.loads((a.run / "replay_audit.json").read_text())},
                      a.export / "config.json")
        print(f"exported {len(pred)} rows")
        return
    torch.cuda.set_per_process_memory_fraction(a.gpu_mem_fraction)
    torch.set_num_threads(4)
    stop = a.run / "STOP"
    for u in ([0] if a.smoke else a.units):
        for r in ([0] if a.smoke else range(5)):
            if stop.exists():
                print("STOP file found; exiting at a checkpoint", flush=True)
                return
            folder = a.run / f"f{u}" / f"rot{r}"
            folder.mkdir(parents=True, exist_ok=True)
            rows = rotation_rows(folds, cohorts, donors, u, r)
            # prepare_rotation passes its "datasets" as cohorts and its "ids" as donors.
            c = rk.prepare_rotation(folder, X, cpgs, cohorts, donors, age, rows, u, r, a.sealed)
            if rk.run_rotation(folder, c, u, r, stop, a.smoke) is None and not a.smoke:
                print("stopped; rerun the same command to resume", flush=True)
                return
    if not a.smoke:
        rk.write_json({"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, a.run / "complete.json")
    print("done", flush=True)


if __name__ == "__main__":
    main()
