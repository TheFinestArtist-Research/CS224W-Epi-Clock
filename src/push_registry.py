"""The GNN push registry: every config tried, with its inner score, cost and outcome (C3).

F1a (protocol_p1.md section 8): results/dev_lk_push/registry.csv logs every config tried (inner
score, GPU minutes, crashes); it is committed before F2, and every config is reported. Only this
script writes it, so there are no concurrent writes.

``collect`` merges, one row per planned fit (config_id x arm x fold seed x fold x rotation x rep):

* the inner_fits.csv rows of every run under results/dev_lk_push/runs/ (the last row of each fit;
  ``attempts`` counts its rows). A fit that failed inside a run has its own row (exit_3 ...
  exit_6, exit_other; amendment 8).
* planned fits without a row (configs.csv gives the plan): when the job's last exit code in an
  ``exits.csv`` of the queue (C12) is not 0, the fits of the unit it stopped in (the first
  unfinished fold seed, fold and rotation) get ``exit_<code>`` and the later ones ``not_run``.
  Without a failed exit, every missing fit is ``not_run``.
* smoke runs under results/dev_lk_push/smoke/: one row per smoke.csv row, status ``smoke``, with
  time and memory only and no score (critique 23).
* queue jobs whose run never wrote a plan (a crash before the first fit): one row per model of
  their argv, with the job's status.

S5 runs (results/dev_lk_push/outer/) come after F2 and are not in the registry.

Run from the repo root::

    python src/push_registry.py collect
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import push_io

REGISTRY_COLUMNS = ("kind",) + push_io.FIT_COLUMNS + ("exit_code", "job_id")
INT_COLUMNS = ("k", "max_degree", "fold_seed", "fold", "rotation", "rep", "attempts", "n_train", "n_val",
               "n_val_cohorts", "best_epoch", "epochs_run", "alpha_index", "n_nonzero", "n_edges", "n_isolated",
               "eval_batch", "exit_code")
EXITS_COLUMNS = ("job_id", "attempt", "start", "end", "exit_code", "argv")


def job_target(argv: list[str]) -> tuple[str, str] | None:
    """(kind, folder name) of the run a queue argv writes, or None without --out-tag."""
    tag = None
    for i, a in enumerate(argv):
        if a == "--out-tag" and i + 1 < len(argv):
            tag = argv[i + 1]
        elif a.startswith("--out-tag="):
            tag = a.partition("=")[2]
    if not tag:
        return None
    kind = "smoke" if "--smoke" in argv else "outer" if "--outer-after-f2" in argv else "runs"
    return kind, tag.lstrip("_")


def argv_models(argv: list[str]) -> list[str]:
    """The model names after --models in a queue argv ([] if none)."""
    if "--models" not in argv:
        return []
    out = []
    for a in argv[argv.index("--models") + 1:]:
        if a.startswith("--"):
            break
        out.append(a)
    return out


def read_exits(root: Path) -> pd.DataFrame:
    """Every exits.csv under ``root`` (the queue's per-attempt exit codes), with kind and folder."""
    parts = []
    for path in sorted(Path(root).rglob("exits.csv")):
        E = pd.read_csv(path, dtype={"job_id": str, "argv": str})
        missing = [c for c in EXITS_COLUMNS if c not in E.columns]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        parts.append(E[list(EXITS_COLUMNS)])
    if not parts:
        return pd.DataFrame(columns=list(EXITS_COLUMNS) + ["kind", "folder", "models"])
    E = pd.concat(parts, ignore_index=True)
    argvs = [json.loads(a) for a in E.argv]
    targets = [job_target(a) for a in argvs]
    E["kind"] = [t[0] if t else None for t in targets]
    E["folder"] = [t[1] if t else None for t in targets]
    E["models"] = [argv_models(a) for a in argvs]
    return E.sort_values(["start", "job_id", "attempt"], kind="stable").reset_index(drop=True)


def job_outcome(exits: pd.DataFrame) -> tuple[str | None, int, int | None, str | None]:
    """(status of the last attempt, attempts, last exit code, job id) of one run's queue rows.

    The status is None without queue rows, or while the last attempt has no exit code yet.
    """
    if exits.empty:
        return None, 0, None, None
    last = exits.iloc[-1]
    if pd.isna(last.exit_code) or str(last.exit_code).strip() == "":
        return None, len(exits), None, str(last.job_id)
    code = int(float(last.exit_code))
    return push_io.exit_status(code), len(exits), code, str(last.job_id)


def plan_keys(configs: pd.DataFrame) -> list[tuple]:
    """Every planned fit of a run, as KEY_COLUMNS tuples, from configs.csv."""
    keys = []
    for c in configs.to_dict("records"):
        for s, f in json.loads(c["fold_units"]):
            for r in json.loads(c["rotations"]):
                for rep in json.loads(c["reps"]):
                    keys.append((int(s), int(f), int(r), int(rep), str(c["config_id"]), str(c["arm"])))
    return keys


def unit_order(cfg: dict, units) -> list[tuple]:
    """Units (fold seed, fold, rotation) in the order a run visits them (its --seeds, or
    matched_enet's --fold-seeds, --folds and --rotations order; numeric order for values not
    listed)."""
    args = cfg.get("args", {})
    seeds = args.get("seeds", args.get("fold_seeds"))

    def pos(values, x):
        values = list(values or [])
        return (values.index(x), x) if x in values else (len(values), x)

    return sorted(units, key=lambda u: (pos(seeds, u[0]), pos(args.get("folds"), u[1]),
                                        pos(args.get("rotations"), u[2])))


def run_rows(out: Path, exits: pd.DataFrame) -> pd.DataFrame:
    """Registry rows of one run folder under runs/: its fits and its planned fits without a row."""
    cfg = push_io.read_config(out)
    fits = push_io.read_fits(out / "inner_fits.csv")
    if not fits.empty:
        fits = fits.assign(_key=[push_io.fit_key(r) for r in fits.to_dict("records")])
        fits = fits.drop_duplicates("_key", keep="last")
    status, attempts, code, job = job_outcome(exits)
    rows = [fits.drop(columns="_key").assign(kind="runs", job_id=job)] if not fits.empty else []
    if not (out / "configs.csv").exists():                 # stopped before it wrote its plan
        if rows:
            return pd.concat(rows, ignore_index=True)
        return job_rows(exits, out.name) if not exits.empty else pd.DataFrame()
    configs = push_io.read_configs(out)
    done = set(fits["_key"]) if not fits.empty else set()
    missing = [k for k in plan_keys(configs) if k not in done]
    if missing:
        crashed = status not in (None, "ok")
        first = unit_order(cfg, {k[:3] for k in missing})[0]
        by_id = {(c["config_id"], c["arm"]): c for c in configs.to_dict("records")}
        new = []
        for s, f, r, rep, cid, arm in missing:
            c = by_id[(cid, arm)]
            here = crashed and (s, f, r) == first
            new.append({"kind": "runs", "stage": cfg.get("stage"), "run_tag": cfg.get("run_tag"),
                        "commit": cfg.get("commit"), "family": c["family"], "config_id": cid, "arm": arm,
                        "model": c["model"], "arch": c["arch"], "residual": c["residual"], "k": c["k"],
                        "threshold": c["threshold"], "max_degree": c["max_degree"],
                        "settings": push_io.compact_settings(c["model"], json.loads(c["settings"])),
                        "fold_seed": s, "fold": f, "rotation": r, "rep": rep,
                        "status": status if here else "not_run", "attempts": attempts if here else 0,
                        "exit_code": code if here else None, "job_id": job})
        rows.append(pd.DataFrame(new))
    return pd.concat(rows, ignore_index=True)


def smoke_rows(out: Path | None, exits: pd.DataFrame, folder: str) -> pd.DataFrame:
    """Registry rows of one smoke run: its smoke.csv rows (status smoke, no score), or one row per
    model of its argv when the job left no smoke.csv."""
    cfg = push_io.read_config(out) if out is not None and (out / "config.json").exists() else {}
    _, attempts, code, job = job_outcome(exits)
    base = {"kind": "smoke", "stage": cfg.get("stage") or "smoke", "run_tag": cfg.get("run_tag", "_" + folder),
            "commit": cfg.get("commit"), "family": cfg.get("family"), "status": "smoke", "job_id": job}
    if out is not None and (out / "smoke.csv").exists():
        S = pd.read_csv(out / "smoke.csv", dtype={"model": str, "arch": str, "config_id": str, "arm": str})
        bad = sorted(set(S.columns) - set(push_io.SMOKE_COLUMNS + push_io.SMOKE_OPTIONAL))
        if bad:
            raise push_io.SealedError(f"{out / 'smoke.csv'}: columns outside the smoke allowlist: {bad}")
        return S.assign(**base, attempts=max(attempts, 1))
    models = exits.iloc[-1].models if not exits.empty else []
    return pd.DataFrame([{**base, "model": m, "attempts": attempts, "exit_code": code} for m in models or [""]])


def job_rows(exits: pd.DataFrame, folder: str) -> pd.DataFrame:
    """Rows for a runs job that never wrote a plan: one per model of its argv, with its status."""
    status, attempts, code, job = job_outcome(exits)
    models = exits.iloc[-1].models or [""]
    return pd.DataFrame([{"kind": "runs", "run_tag": "_" + folder, "model": m, "status": status or "not_run",
                          "attempts": attempts, "exit_code": code, "job_id": job} for m in models])


def collect(root: Path | None = None) -> pd.DataFrame:
    """The registry table of every run under ``root`` (default results/dev_lk_push/)."""
    root = Path(root or push_io.push_root())
    exits = read_exits(root)
    parts = []
    runs = sorted(p for p in (root / "runs").glob("*") if p.is_dir()) if (root / "runs").is_dir() else []
    seen = set()
    for out in runs:
        E = exits[(exits.kind == "runs") & (exits.folder == out.name)]
        seen.add(("runs", out.name))
        if (out / "config.json").exists():
            parts.append(run_rows(out, E))
        elif not E.empty:
            parts.append(job_rows(E, out.name))
    smoke = sorted(p for p in (root / "smoke").glob("*") if p.is_dir()) if (root / "smoke").is_dir() else []
    for out in smoke:
        seen.add(("smoke", out.name))
        parts.append(smoke_rows(out, exits[(exits.kind == "smoke") & (exits.folder == out.name)], out.name))
    for (kind, folder), E in exits.groupby(["kind", "folder"], sort=True):
        if (kind, folder) in seen:
            continue
        if kind == "runs":                              # crashed before its folder was made
            parts.append(job_rows(E, folder))
        elif kind == "smoke":
            parts.append(smoke_rows(None, E, folder))
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=list(REGISTRY_COLUMNS))
    reg = pd.concat(parts, ignore_index=True)
    extras = sorted(set(reg.columns) - set(REGISTRY_COLUMNS))
    reg = reg.reindex(columns=list(REGISTRY_COLUMNS) + extras)
    push_io.check_columns(reg.columns)
    bad = sorted(set(reg.status.dropna()) - set(push_io.STATUSES))
    if bad:
        raise ValueError(f"unknown status values {bad}")
    for c in INT_COLUMNS:
        v = pd.to_numeric(reg[c], errors="coerce")
        if np.all(v.dropna() == np.round(v.dropna())):
            reg[c] = v.astype("Int64")
    order = ["kind", "run_tag", "fold_seed", "fold", "rotation", "rep", "config_id", "arm", "model"]
    return reg.sort_values(order, kind="stable", na_position="last").reset_index(drop=True)


def write_registry(reg: pd.DataFrame, path: Path | None = None) -> Path:
    """Write registry.csv atomically ("\\n" line ends)."""
    path = Path(path or push_io.registry_path())
    push_io.check_columns(reg.columns)
    push_io.atomic_write(path, reg.to_csv(index=False, lineterminator="\n").encode())
    return path


def main(argv: list[str] | None = None) -> None:
    """CLI: ``collect`` writes results/dev_lk_push/registry.csv and prints fit counts per status."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["collect"])
    ap.parse_args(argv)
    reg = collect()
    path = write_registry(reg)
    print(f"wrote {path} ({len(reg)} rows)")
    if len(reg):
        counts = reg.groupby(["kind", "run_tag", "status"], dropna=False).size().unstack("status", fill_value=0)
        print(counts.to_string())


if __name__ == "__main__":
    main()
