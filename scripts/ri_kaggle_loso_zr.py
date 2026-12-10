"""Kaggle leave-one-study-out secondary (plan_ri_confirm_cab_zr_20261210.md section 7).

C2 (raw-year Huber PLE-TabM, the RI Kaggle comparison's recipe, reused unchanged from
``scripts/ri_kaggle_lso_zr.py``) against the in-run ElasticNet of the same runner on the same
2000 CpGs. Each of the 37 Kaggle studies is the test fold once. Inside a fold, the 36 training
studies form 5 study groups (``splits.group_folds``, seed 0, as P6). The 5 rotations validate on
one group each, in the order 2, 0, 1, 3, 4. The ElasticNet comparator is that runner's
ElasticNet, averaged over the same 5 rotations in transformed age.

Model seeds: 300000 + 10 * (5 * fold + rotation) + replica. Fold k = the k-th study in sorted order.

Reading (registered): d per study = MAE(in-run ElasticNet) - MAE(C2); mean over 37 studies; SE
= SD / sqrt(37); t with 36 df. C2 better if the 95% CI is above 0 and the pooled gap is over 0.35
years; worse if the CI is below 0 and the gap under -0.35; else no clear difference. This is the
same data as the RI Kaggle comparison, so it is secondary.

Commands (private clone, CS224W_DATA = the Data folder with the Kaggle files)::

    python scripts/ri_kaggle_loso_zr.py --run <folder>
    python scripts/ri_kaggle_loso_zr.py --run <folder> --replay
    python scripts/ri_kaggle_loso_zr.py --run <folder> --export results/ri_kaggle_loso_zr
    python scripts/ri_kaggle_loso_zr.py --read results/ri_kaggle_loso_zr
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import ri_kaggle_lso_zr as rk  # noqa: E402
from data import horvath_inverse  # noqa: E402
from config import ADULT_AGE  # noqa: E402

C2 = "C2_year_huber3_PLE_TabM"
N_STUDIES = 37
NOISE = 0.35


def seed_of(candidate: str, fold: int, rotation: int, replica: int) -> int:
    """Registered model seed (module docstring)."""
    return 300000 + 10 * (5 * fold + rotation) + replica


def install() -> None:
    """Point the reused code at 37 study folds, C2 only, and the registered seeds."""
    rk.FOLDS = tuple(range(N_STUDIES))
    rk.CANDIDATES = (C2,)
    rk.seed_of = seed_of
    rk.STUDY = "Kaggle leave-one-study-out secondary (zr, exploratory)"


def study_folds(datasets: np.ndarray) -> np.ndarray:
    """Fold of each sample = index of its study in sorted order."""
    names = np.unique(datasets)
    if len(names) != N_STUDIES:
        raise RuntimeError(f"expected {N_STUDIES} studies, got {len(names)}")
    return np.searchsorted(names, datasets)


def export(run: Path, out: Path, ids, datasets, fold_of, age) -> None:
    """Test predictions (years) of C2 and of the rotation-averaged in-run ElasticNet."""
    rows = []
    for f in rk.FOLDS:
        sel = [torch.load(run / f"f{f}" / f"rot{r}" / "selection.pt", weights_only=False) for r in range(5)]
        cache = [torch.load(run / f"f{f}" / f"rot{r}" / "prepared.pt", weights_only=False) for r in range(5)]
        te = cache[0]["rows"]["te"]
        assert all(np.array_equal(c["rows"]["te"], te) for c in cache)
        assert np.array_equal(te, np.flatnonzero(fold_of == f))
        c2 = np.mean([s["candidates"][C2]["members_te"].mean(0) for s in sel], axis=0)
        en = np.mean([np.asarray(c["enet_te"], dtype=np.float64) for c in cache], axis=0)
        for model, ft in (("C2", c2), ("in-run ElasticNet", en)):
            rows.append(pd.DataFrame({"sample": ids[te], "dataset": datasets[te], "age": age[te], "fold": f,
                                      "model": model, "pred": horvath_inverse(ft, ADULT_AGE)}))
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(out / "predictions.csv.gz", index=False)


def read(out: Path) -> dict:
    """The registered reading (module docstring); writes reading.json."""
    p = pd.read_csv(out / "predictions.csv.gz", dtype={"sample": str})
    p["err"] = (p.pred - p.age).abs()
    m = p.pivot_table(index="dataset", columns="model", values="err", aggfunc="mean")
    d = m["in-run ElasticNet"] - m["C2"]
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    pooled = p.groupby("model").err.mean()
    gap = float(pooled["in-run ElasticNet"] - pooled["C2"])
    lo, hi = d.mean() - t * se, d.mean() + t * se
    r = {"n_studies": n, "d_mean": float(d.mean()), "se": float(se), "df": n - 1, "ci95_low": float(lo),
         "ci95_high": float(hi), "p": float(2 * stats.t.sf(abs(d.mean()) / se, n - 1)),
         "pooled_C2": float(pooled["C2"]), "pooled_enet": float(pooled["in-run ElasticNet"]), "pooled_gap": gap,
         "studies_C2_better": int((d > 0).sum()),
         "reading": "C2 better" if lo > 0 and gap > NOISE else "C2 worse" if hi < 0 and gap < -NOISE
         else "no clear difference"}
    (out / "reading.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    return r


def main() -> None:
    """Run, replay, export or read (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--export", type=Path)
    ap.add_argument("--read", type=Path)
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.12)
    a = ap.parse_args()
    if a.read:
        print(json.dumps(read(a.read), indent=2))
        return
    install()
    a.run.mkdir(parents=True, exist_ok=True)
    manifest = dict(study=rk.STUDY, folds=N_STUDIES, candidates=[C2], lrs=list(rk.LRS), replicas=list(rk.REPLICAS),
                    registration="reports/plan/plan_ri_confirm_cab_zr_20261210.md section 7",
                    source_sha256={q.name: rk.sha_file(q) for q in [Path(__file__), Path(rk.__file__)]})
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
    X, cpgs, ids, datasets, _, age = rk.load_data()
    fold_of = study_folds(datasets)
    if a.export:
        if not json.loads((a.run / "replay_audit.json").read_text())["passed"]:
            raise SystemExit("replay has not passed")
        export(a.run, a.export, ids, datasets, fold_of, age)
        print("exported")
        return
    torch.cuda.set_per_process_memory_fraction(a.gpu_mem_fraction)
    torch.set_num_threads(4)
    stop = a.run / "STOP"
    for f in rk.FOLDS:
        for r in range(5):
            if stop.exists():
                return
            folder = a.run / f"f{f}" / f"rot{r}"
            folder.mkdir(parents=True, exist_ok=True)
            rows = rk.rotation_rows(datasets, fold_of, f, r)
            c = rk.prepare_rotation(folder, X, cpgs, datasets, ids, age, rows, f, r, False)
            if rk.run_rotation(folder, c, f, r, stop, False) is None:
                return
    rk.write_json({"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, a.run / "complete.json")
    print("done", flush=True)


if __name__ == "__main__":
    main()
