"""RI Kaggle comparison (zr, exploratory): RI candidates C1 and C2 on the Kaggle LSO rows of P3-P6.

The rules are fixed in reports/plan/plan_ri_vs_published_gnn_zr_20261210.md, section 12, written
before any RI model was fitted on the Kaggle data. In short:

- Rows: exactly P6's rows (``p8_kaggle_lk.load`` and ``check_rows``). Outer fold f: test = P6's
  test rows. The outer-training studies form P6's 5 study groups (``splits.group_folds``, seed
  0). Rotation r uses validation group ``ROTATION_GROUPS[r]`` (2, 0, 1, 3, 4; rotation 0 is P6's
  validation group) and fits on the other 4 groups.
- Preprocessing per rotation, from fitting rows only (``train_gnn.prepare_fold`` with the P1
  defaults, as ``final_push_common_ac.prepare_inner_unit``): top 2000 CpGs, imputation,
  scaling and the in-run ElasticNet, whose nonzero support is the neural input.
- C1 = RI16 HuberMLP (``ri_continuous_zr.fit_candidate``, unchanged). C2 = RI18F year_huber3
  PLE-TabM (``ri18f_year_ple_zr.fit``, unchanged). Both: learning rates {1e-3, 3e-4}, 3
  replicas, up to 500 epochs, patience 40, best epoch on validation cohort-mean MAE.
- In each rotation each candidate keeps the learning rate whose 3-replica mean has the lowest
  validation cohort-mean MAE. The candidate's prediction is the mean over the 5 rotations in
  transformed age, then the Horvath inverse. The blend is 0.5 C1 + 0.5 C2 (fixed weight).

The test rows of a rotation are predicted once, after all its fits are done. This script never
computes a test metric; ``scripts/analyze_ri_kaggle_lso_zr.py`` reads the test MAE once, after
every rotation has finished and the replay (``--replay``) has passed.

Checkpoints: every fit saves its full state (model, optimizer, RNG) after each epoch, and every
rotation publishes its cache and its selection atomically, so a stopped run resumes where it
stopped. A file named STOP in the run folder makes the run exit at the next epoch boundary.

``--sealed`` builds no test design and writes no test prediction (smoke runs). ``--smoke`` fits
only fold 0, rotation 0, one learning rate and one replica per candidate, for time and memory.

Run from the private clone (needs CUDA and the ``tabm`` and ``rtdl_num_embeddings`` packages)::

    python scripts/ri_kaggle_lso_zr.py --run <run folder> --sealed --smoke
    python scripts/ri_kaggle_lso_zr.py --run <run folder>
    python scripts/ri_kaggle_lso_zr.py --run <run folder> --replay
    python scripts/ri_kaggle_lso_zr.py --run <run folder> --export results/ri_kaggle_lso_zr
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import ri_continuous_zr as runner  # noqa: E402  (adds src/ and the dependencies folder to sys.path)
import ri18f_year_ple_zr as ple  # noqa: E402
import ri18b_embeddings_zr as embedding  # noqa: E402
from ri_cpu_zr import metrics  # noqa: E402
from data import horvath_inverse  # noqa: E402
from config import ADULT_AGE  # noqa: E402
from splits import group_folds  # noqa: E402

STUDY = "RI Kaggle comparison (zr, exploratory)"
FOLDS = (0, 1, 2, 3, 4)
ROTATION_GROUPS = (2, 0, 1, 3, 4)     # validation study group of rotations 0-4; 2 = P6's
INNER_FOLDS, INNER_SEED = 5, 0        # P6's study groups (baselines_graphage_lso)
LRS = (0.001, 0.0003)
REPLICAS = (0, 1, 2)
EPOCHS, PATIENCE = 500, 40            # patience 40 is fixed inside fit_candidate
CANDIDATES = ("C1_HuberMLP", "C2_year_huber3_PLE_TabM")
SEED_BASE = {"C1_HuberMLP": 61000, "C2_year_huber3_PLE_TabM": 71000}


def rotation_rows(datasets: np.ndarray, fold_of: np.ndarray, fold: int, rotation: int) -> dict:
    """Row positions (fit, va, te) of one rotation of one outer fold.

    va = study group ``ROTATION_GROUPS[rotation]`` of P6's 5 groups of the outer-training studies;
    fit = the other 4 groups; te = the outer test fold. Rotation 0 has exactly P6's validation rows.
    """
    te = np.flatnonzero(fold_of == fold)
    tr = np.flatnonzero(fold_of != fold)
    g = group_folds(datasets[tr], INNER_FOLDS, seed=INNER_SEED)
    group = ROTATION_GROUPS[rotation]
    rows = {"fit": tr[g != group], "va": tr[g == group], "te": te}
    # Whole studies only, and the three roles never share a row or a study.
    for a, b in (("fit", "va"), ("fit", "te"), ("va", "te")):
        assert not np.intersect1d(rows[a], rows[b]).size, (a, b)
        assert not set(datasets[rows[a]]) & set(datasets[rows[b]]), (a, b)
    assert len(rows["fit"]) + len(rows["va"]) == len(tr)
    return rows


def seed_of(candidate: str, fold: int, rotation: int, replica: int) -> int:
    """Registered model seed (plan section 12, items 5 and 6); the same for both learning rates."""
    return SEED_BASE[candidate] + 100 * fold + 1000 * rotation + replica


def configs(candidate: str, input_sha256: str = "") -> list[dict]:
    """The registered configurations of one candidate (one per learning rate)."""
    if candidate == "C1_HuberMLP":
        return [dict(id=f"C1_HuberMLP_{lr}", family="HuberMLP", kind="mlp", lr=lr, wd=.0001, loss="huber")
                for lr in LRS]
    return [dict(id=f"year_huber3_{lr}", kind="tabm", embedding="ple8", width=128, k=8, lr=lr, wd=.0001,
                 loss="year_huber3", epochs=EPOCHS, patience=PATIENCE, input_sha256=input_sha256)
            for lr in LRS]


def sha_file(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(obj, path: Path) -> None:
    """Atomically write a JSON file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
    tmp.replace(path)


def prepare_rotation(folder: Path, X, cpgs, datasets, ids, age, rows: dict, fold: int, rotation: int,
                     sealed: bool) -> dict:
    """Fit the preprocessing on this rotation's fitting rows and publish its cache once.

    The cache holds the ElasticNet-support design of the fitting, validation and (unless
    ``sealed``) test rows, the standardized-target constants and the fitting-only PLE bins.
    """
    from train_gnn import build_parser, prepare_fold
    from baseline_elasticnet import prepare_design

    cp = folder / "prepared.pt"
    if cp.exists():
        return torch.load(cp, weights_only=False)
    runner.event(folder, status="preparing", fold=fold, rotation=rotation, sealed=sealed)
    args = build_parser().parse_args(["--models", "enet", "mlp", "--k", "2000", "--device", "cuda"])
    targets = {} if sealed else {
        "te": lambda cols, fill, c, s, tf=None: prepare_design(X, rows["te"], cols, fill, c, s,
                                                               device="cuda", transform=tf)[0].float()}
    # Cohorts = Kaggle studies; donors = sample IDs (the Kaggle data has no donor IDs).
    prep = prepare_fold(X, cpgs, rows["fit"], rows["va"], targets, "random", datasets, ids, age,
                        0, fold, args, rotation=rotation)
    support = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0)
    if not len(support):
        raise RuntimeError("Empty ElasticNet support")
    idx = torch.as_tensor(support, device=prep.A_tr.device, dtype=torch.long)
    designs = [("fit", prep.A_tr), ("va", prep.A_va)] + ([] if sealed else [("te", prep.A_t["te"])])
    c = {f"x_{role}": a[:, idx].cpu() for role, a in designs}
    c.update(y_fit=torch.tensor(prep.y_tr, dtype=torch.float32), mean=prep.y_mean, sd=prep.y_sd,
             age_fit=age[rows["fit"]].astype(np.float32), age_va=age[rows["va"]], cohorts_va=datasets[rows["va"]],
             rows={k: v for k, v in rows.items() if not (sealed and k == "te")},
             cols=np.asarray(prep.cols)[support], enet_va=prep.base["va"],
             fold=fold, rotation=rotation, validation_group=ROTATION_GROUPS[rotation], sealed=sealed)
    if not sealed:
        c["enet_te"] = prep.base["te"]
    c["bins"] = embedding.embeddings.compute_bins(c["x_fit"], n_bins=16)
    runner.install_once(c, cp)
    del prep
    torch.cuda.empty_cache()
    runner.event(folder, status="prepared", n_support=int(len(support)), n_fit=len(rows["fit"]),
                 n_va=len(rows["va"]))
    return torch.load(cp, weights_only=False)


def fitting_view(c: dict) -> dict:
    """The fitting and validation parts of a cache only: the trainers never see test rows."""
    view = {k: c[k] for k in ("x_fit", "y_fit", "mean", "sd", "x_va", "age_va", "cohorts_va")}
    view["age_fit"] = torch.tensor(c["age_fit"])
    return view


def predict_members(candidate: str, cfg: dict, c: dict, folder: Path, roles: list[str]) -> dict:
    """Transformed-age predictions of each replica's best-epoch model for the given roles."""
    out = {r: [] for r in roles}
    for rep in REPLICAS:
        best = torch.load(folder / f"{cfg['id']}_r{rep}" / "best.pt", weights_only=True, map_location="cpu")
        if candidate == "C1_HuberMLP":
            model = runner.make_model(c["x_fit"].shape[1], cfg).cuda()
        else:
            model = embedding.make_embedded(c["x_fit"].shape[1], cfg, c["bins"]).cuda()
        model.load_state_dict(best["model"])
        model.eval()
        with torch.no_grad():
            for role in roles:
                p = torch.cat([runner.prediction(model, x.cuda(), cfg["kind"]).mean(1)
                               for x in c["x_" + role].split(256)]).cpu().numpy()
                out[role].append(p * c["sd"] + c["mean"])
        del model
    return {r: np.stack(v) for r, v in out.items()}          # [replica, rows]


def run_rotation(folder: Path, c: dict, fold: int, rotation: int, stop: Path, smoke: bool) -> dict | None:
    """Train every registered fit of one rotation, then choose each candidate's learning rate.

    Returns the selection (and, unless sealed, the test predictions), or None if STOP appeared.
    """
    export = folder / "selection.pt"
    if export.exists():
        return torch.load(export, weights_only=False)
    view = fitting_view(c)
    digest = hashlib.sha256(c["x_fit"].numpy().tobytes() + np.asarray(c["age_fit"]).tobytes()).hexdigest()
    plan = []
    for cand in CANDIDATES:
        for cfg in configs(cand, digest)[: 1 if smoke else None]:
            for rep in REPLICAS[: 1 if smoke else None]:
                plan.append((cand, cfg, rep))
    for cand, cfg, rep in plan:
        if stop.exists():
            return None
        out = folder / f"{cfg['id']}_r{rep}"
        seed = seed_of(cand, fold, rotation, rep)
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        if cand == "C1_HuberMLP":
            runner.fit_candidate(view, cfg, out, seed, EPOCHS, stop)
        else:
            ple.fit(view, cfg, c["bins"], out, seed, stop)
        if stop.exists() or not (out / "done.pt").exists():
            return None
        if not (out / "timing.json").exists():
            write_json(dict(seconds=time.time() - t0, gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                            seed=seed), out / "timing.json")
    if smoke:
        runner.event(folder, status="smoke_done")
        return None
    roles = ["va"] if c["sealed"] else ["va", "te"]
    result = {"fold": fold, "rotation": rotation, "validation_group": c["validation_group"], "candidates": {}}
    for cand in CANDIDATES:
        scored = []
        for cfg in configs(cand, digest):
            m = predict_members(cand, cfg, c, folder, roles)
            val = metrics(m["va"].mean(0), c, "va")["cohort_mae"]
            scored.append((val, cfg["id"], m))
        val, chosen, m = min(scored, key=lambda v: v[0])
        result["candidates"][cand] = {"lr_id": chosen, "val_cohort_mae": float(val),
                                      "val_by_lr": {i: float(v) for v, i, _ in scored},
                                      **{f"members_{r}": m[r] for r in roles}}
    runner.atomic(result, export)
    runner.event(folder, status="rotation_done",
                 chosen={k: v["lr_id"] for k, v in result["candidates"].items()})
    return result


def load_data():
    """The Kaggle rows of P6, checked against P6's splits.csv (stops on any difference)."""
    import p8_kaggle_lk as p8

    X, meta, ids, datasets, fold_of = p8.load()
    p8.check_rows(ids, datasets, fold_of)
    age = meta["age"].to_numpy(dtype=np.float64)
    return X, p8.ka.load_altumage_cpgs(), ids, datasets, fold_of, age


def fold_predictions(run: Path, fold: int, ids, datasets, age) -> pd.DataFrame:
    """Test predictions (years) of one finished fold: ensemble, blend and replica clocks."""
    parts = [torch.load(run / f"f{fold}" / f"rot{r}" / "selection.pt", weights_only=False)
             for r in range(len(ROTATION_GROUPS))]
    caches = [torch.load(run / f"f{fold}" / f"rot{r}" / "prepared.pt", weights_only=False)
              for r in range(len(ROTATION_GROUPS))]
    te = caches[0]["rows"]["te"]
    for c in caches:
        np.testing.assert_array_equal(c["rows"]["te"], te)
    frames, ens = [], {}
    for cand in CANDIDATES:
        members = np.stack([p["candidates"][cand]["members_te"] for p in parts])   # [rot, rep, rows]
        ens[cand] = members.mean(axis=(0, 1))
        clocks = [("ensemble", ens[cand])] + [(f"replica{i}", members[:, i].mean(0)) for i in REPLICAS]
        for kind, f in clocks:
            frames.append((cand, kind, f))
    frames.append(("blend_half", "ensemble", 0.5 * ens[CANDIDATES[0]] + 0.5 * ens[CANDIDATES[1]]))
    out = []
    for model, kind, f in frames:
        out.append(pd.DataFrame({"sample": ids[te], "dataset": datasets[te], "age": age[te], "fold": fold,
                                 "model": model, "clock": kind,
                                 "pred_transformed": f, "pred": horvath_inverse(f, ADULT_AGE)}))
    return pd.concat(out, ignore_index=True)


def replay(run: Path) -> dict:
    """Recompute every selection and every test prediction from the saved best-epoch weights.

    Independent of the stored selections: it reloads each replica's best.pt, predicts again,
    chooses the learning rate again and compares with selection.pt (and checks seeds and configs).
    """
    report = {"rotations": 0, "max_abs_diff": 0.0, "passed": True, "problems": []}
    for fold in FOLDS:
        for r in range(len(ROTATION_GROUPS)):
            folder = run / f"f{fold}" / f"rot{r}"
            c = torch.load(folder / "prepared.pt", weights_only=False)
            saved = torch.load(folder / "selection.pt", weights_only=False)
            digest = hashlib.sha256(c["x_fit"].numpy().tobytes() + np.asarray(c["age_fit"]).tobytes()).hexdigest()
            rebuilt = embedding.embeddings.compute_bins(c["x_fit"], n_bins=16)
            if not all(torch.equal(a, b) for a, b in zip(rebuilt, c["bins"])):
                report["problems"].append(f"f{fold} rot{r}: PLE bins differ from the fitting rows")
            for cand in CANDIDATES:
                scored = []
                for cfg in configs(cand, digest):
                    for rep in REPLICAS:
                        best = torch.load(folder / f"{cfg['id']}_r{rep}" / "best.pt", weights_only=True, map_location="cpu")
                        if best["cfg"] != cfg or best["seed"] != seed_of(cand, fold, r, rep):
                            report["problems"].append(f"f{fold} rot{r} {cfg['id']} r{rep}: config or seed differs")
                    m = predict_members(cand, cfg, c, folder, ["va", "te"])
                    scored.append((metrics(m["va"].mean(0), c, "va")["cohort_mae"], cfg["id"], m))
                _, chosen, m = min(scored, key=lambda v: v[0])
                s = saved["candidates"][cand]
                if chosen != s["lr_id"]:
                    report["problems"].append(f"f{fold} rot{r} {cand}: learning rate choice differs")
                for role in ("va", "te"):
                    d = float(np.max(np.abs(m[role] - s[f"members_{role}"])))
                    report["max_abs_diff"] = max(report["max_abs_diff"], d)
            report["rotations"] += 1
    report["passed"] = not report["problems"] and report["max_abs_diff"] < 1e-4
    return report


def main() -> None:
    """Run, replay or export the RI Kaggle comparison (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path, help="private run folder (outside git and Drive)")
    ap.add_argument("--sealed", action="store_true", help="build no test design (smoke runs)")
    ap.add_argument("--smoke", action="store_true", help="fold 0, rotation 0, one fit per candidate")
    ap.add_argument("--folds", type=int, nargs="*", default=list(FOLDS))
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--export", type=Path, help="write predictions.csv.gz and fits.csv here")
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.45)
    a = ap.parse_args()
    if a.smoke and not a.sealed:
        raise SystemExit("--smoke needs --sealed (a smoke run builds no test design)")
    a.run.mkdir(parents=True, exist_ok=True)
    manifest = dict(study=STUDY, folds=list(FOLDS), rotation_groups=list(ROTATION_GROUPS), lrs=list(LRS),
                    replicas=list(REPLICAS), epochs=EPOCHS, patience=PATIENCE, candidates=list(CANDIDATES),
                    seed_base=SEED_BASE, sealed=a.sealed, smoke=a.smoke,
                    registration="reports/plan/plan_ri_vs_published_gnn_zr_20261210.md section 12",
                    source_sha256={p.name: sha_file(p) for p in [Path(__file__), Path(runner.__file__),
                                                                  Path(ple.__file__), Path(embedding.__file__)]})
    mp = a.run / "manifest.json"
    if mp.exists() and json.loads(mp.read_text(encoding="utf-8")) != json.loads(json.dumps(manifest)):
        raise SystemExit(f"{mp}: the run folder was made with other settings or code")
    if not mp.exists():
        write_json(manifest, mp)
    if a.replay:
        rep = replay(a.run)
        write_json(rep, a.run / "replay_audit.json")
        print(json.dumps(rep, indent=2))
        return
    X, cpgs, ids, datasets, fold_of, age = load_data()
    if a.export:
        if not json.loads((a.run / "replay_audit.json").read_text())["passed"]:
            raise SystemExit("replay has not passed")
        a.export.mkdir(parents=True, exist_ok=True)
        pred = pd.concat([fold_predictions(a.run, f, ids, datasets, age) for f in FOLDS], ignore_index=True)
        pred.to_csv(a.export / "predictions.csv.gz", index=False)
        rows = []
        for f in FOLDS:
            for r in range(len(ROTATION_GROUPS)):
                folder = a.run / f"f{f}" / f"rot{r}"
                s = torch.load(folder / "selection.pt", weights_only=False)
                c = torch.load(folder / "prepared.pt", weights_only=False)
                for cand, v in s["candidates"].items():
                    rows.append(dict(fold=f, rotation=r, validation_group=s["validation_group"], candidate=cand,
                                     lr_id=v["lr_id"], val_cohort_mae=v["val_cohort_mae"], n_fit=len(c["rows"]["fit"]),
                                     n_va=len(c["rows"]["va"]), n_support=int(c["x_fit"].shape[1])))
        pd.DataFrame(rows).to_csv(a.export / "fits.csv", index=False)
        write_json({**manifest, "replay": json.loads((a.run / "replay_audit.json").read_text())},
                   a.export / "config.json")
        print(f"exported {len(pred)} rows to {a.export}")
        return
    torch.cuda.set_per_process_memory_fraction(a.gpu_mem_fraction)
    torch.set_num_threads(4)
    stop = a.run / "STOP"
    for fold in ([0] if a.smoke else a.folds):
        for r in ([0] if a.smoke else range(len(ROTATION_GROUPS))):
            if stop.exists():
                print("STOP file found; exiting at a checkpoint", flush=True)
                return
            folder = a.run / f"f{fold}" / f"rot{r}"
            folder.mkdir(parents=True, exist_ok=True)
            rows = rotation_rows(datasets, fold_of, fold, r)
            c = prepare_rotation(folder, X, cpgs, datasets, ids, age, rows, fold, r, a.sealed)
            if run_rotation(folder, c, fold, r, stop, a.smoke) is None and not a.smoke:
                print("stopped; rerun the same command to resume", flush=True)
                return
    if not a.smoke:
        write_json({"finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, a.run / "complete.json")
    print("done", flush=True)


if __name__ == "__main__":
    main()
