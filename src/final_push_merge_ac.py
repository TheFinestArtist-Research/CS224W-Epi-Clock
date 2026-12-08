"""Validate and merge the per-unit folders written by ``src/final_push_units_ac.sh``.

Each unit folder (``results/<base><prefix>_s<seed>f<fold>[_r<attempt>]/``) is a complete
single-unit run of a track runner. This script fits nothing and selects nothing. It has two jobs:

``--validate-unit DIR``
    Check one finished unit folder (valid ``config.json`` for exactly that unit, every required
    table present, readable and non-empty, finite errors and predictions) and then write
    ``DONE.json`` in it. The launcher calls this after the runner exits with status 0. Only a
    folder with ``DONE.json`` counts as a finished unit.

``--track T --prefix P``
    Concatenate the finished units and rebuild the summary tables with the runner's own summary
    function. The merge fails closed, before it writes anything, when a unit is missing or
    present twice, when units come from different commits or arguments, when a table is missing,
    when rows are duplicated, when units hold different arms or row counts, or when an error or
    prediction is not finite. ``--partial`` allows missing units only and writes a folder named
    ``*_merged_partial`` (a progress look, never the final table).

Example::

    python src/final_push_merge_ac.py --track t3 --prefix _ac_20261207
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd

from config import RESULTS_DIR

BASES = {"t1": "cross_platform_prop", "t2": "bio_module_deconf", "t3": "support_tune_blend"}
# Tables every finished unit must hold: those merged row by row, and the unit's own summaries.
CONCAT = {
    "t1": ["units.csv", "predictions_primary_27k.csv.gz"],
    "t2": ["units.csv", "predictions.csv.gz"],
    "t3": ["all_candidates.csv", "selected_units.csv", "blend_units.csv", "predictions_va_and_sc.csv.gz"],
}
SUMMARIES = {
    "t1": ["summary.csv", "paired.csv"],
    "t2": ["summary.csv", "paired.csv"],
    "t3": ["summary_standalone.csv", "paired_standalone.csv", "summary_blends.csv"],
}
ROTATION = ["rotation5_units.csv"]               # Track 3, only with --run-rotations
# Arguments that must agree between units (everything except the unit itself and run-time facts).
VARYING = {"seeds", "folds", "out_tag", "runtime_min", "command"}
UNIT_RE = r"_s(\d+)f(\d+)(?:_r(\d+))?$"


def track_of(folder: Path) -> str:
    """Track key (t1, t2, t3) from a unit folder name."""
    for key, base in BASES.items():
        if folder.name.startswith(base):
            return key
    raise SystemExit(f"{folder.name}: not a final-push unit folder")


def nonfinite(df: pd.DataFrame) -> dict[str, int]:
    """Count non-finite values in the error, prediction and age columns of ``df``.

    Checked columns: every ``*_mae`` column, every ``pred*`` column and ``age``. Other columns
    (for example a reconstruction MSE with an empty denominator) may hold NaN by design.
    """
    cols = [c for c in df.columns if c.endswith("_mae") or c.startswith("pred") or c == "age"]
    bad = {c: int((~np.isfinite(pd.to_numeric(df[c], errors="coerce"))).sum()) for c in cols}
    return {c: n for c, n in bad.items() if n}


def required_tables(track: str, cfg: dict) -> list[str]:
    """Row tables a unit of ``track`` run with arguments ``cfg`` must hold."""
    return CONCAT[track] + (ROTATION if track == "t3" and cfg.get("run_rotations") else [])


def validate_unit(folder: Path) -> dict:
    """Check one unit folder; return its facts or stop with the list of problems."""
    track = track_of(folder)
    m = re.search(UNIT_RE, folder.name)
    if not m:
        raise SystemExit(f"{folder.name}: no _s<seed>f<fold> suffix")
    seed, fold = int(m.group(1)), int(m.group(2))
    problems: list[str] = []
    try:
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"{folder.name}: config.json missing or not valid JSON ({e})")
    if cfg.get("seeds") != [seed] or cfg.get("folds") != [fold]:
        problems.append(f"config seeds/folds {cfg.get('seeds')}/{cfg.get('folds')} do not match the folder name")
    commit = str(cfg.get("commit", ""))
    if not re.fullmatch(r"[0-9a-f]{40}(\+dirty)?", commit):
        problems.append(f"config commit {commit!r} is not a commit hash")
    rows = {}
    for name in required_tables(track, cfg) + SUMMARIES[track]:
        try:
            df = pd.read_csv(folder / name)
        except Exception as e:  # noqa: BLE001  (missing, truncated or unreadable: all are failures)
            problems.append(f"{name}: unreadable ({type(e).__name__}: {e})")
            continue
        if df.empty:
            problems.append(f"{name}: no rows")
        if name in CONCAT[track] + ROTATION:
            if set(df["fold_seed"]) != {seed} or set(df["outer_fold"]) != {fold}:
                problems.append(f"{name}: rows of another unit")
            bad = nonfinite(df)
            if bad:
                problems.append(f"{name}: non-finite values {bad}")
        rows[name] = len(df)
    if problems:
        raise SystemExit(f"{folder.name}: INVALID\n  " + "\n  ".join(problems))
    return {"unit": [seed, fold], "track": track, "commit": commit, "rows": rows}


def mark_done(folder: Path) -> None:
    """Validate ``folder`` and write its DONE.json (temp file, then rename, so it is never half-written)."""
    facts = validate_unit(folder)
    tmp = folder / "DONE.json.tmp"
    tmp.write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, folder / "DONE.json")
    print(f"{folder.name}: valid, DONE.json written")


def finished_units(base: str, prefix: str) -> dict[tuple[int, int], list[Path]]:
    """{(fold seed, fold): [folders with DONE.json]} for every attempt folder of ``prefix``."""
    pat = re.compile(re.escape(f"{base}{prefix}") + UNIT_RE)
    found: dict[tuple[int, int], list[Path]] = {}
    for d in sorted(RESULTS_DIR.iterdir()):
        m = pat.fullmatch(d.name)
        if m and (d / "DONE.json").exists():
            found.setdefault((int(m.group(1)), int(m.group(2))), []).append(d)
    return found


def check_merge(tables: dict[str, pd.DataFrame], units: list[tuple[int, int]]) -> list[str]:
    """Problems in the concatenated tables: wrong unit set, duplicate rows, unequal arms or row counts."""
    problems: list[str] = []
    want = set(units)
    for name, df in tables.items():
        have = set(map(tuple, df[["fold_seed", "outer_fold"]].drop_duplicates().to_numpy().tolist()))
        if have != want:
            problems.append(f"{name}: holds units {sorted(have)}, expected {sorted(want)}")
        arm_col = next((c for c in ("arm", "blend_arm") if c in df.columns), None)
        if arm_col is not None:
            key = ["fold_seed", "outer_fold"] + [c for c in ("mask", arm_col, "role", "SampleID", "config_id",
                                                             "model_rep", "block") if c in df.columns]
            n_dup = int(df.duplicated(key).sum())
            if n_dup:
                problems.append(f"{name}: {n_dup} duplicated rows on {key}")
            per_unit = df.groupby(["fold_seed", "outer_fold"])[arm_col].agg(lambda a: tuple(sorted(set(a))))
            if per_unit.nunique() > 1:
                problems.append(f"{name}: units do not all hold the same set of {arm_col} values")
        if "SampleID" not in df.columns:              # one row per arm/config: equal counts per unit
            if df.groupby(["fold_seed", "outer_fold"]).size().nunique() > 1:
                problems.append(f"{name}: units hold different numbers of rows")
        bad = nonfinite(df)
        if bad:
            problems.append(f"{name}: non-finite values {bad}")
    return problems


def merge(track: str, prefix: str, seeds: list[int], folds: list[int], partial: bool) -> None:
    """Validate every finished unit again, check the whole set, then write the merged folder."""
    base = BASES[track]
    found = finished_units(base, prefix)
    want = [(s, f) for s in seeds for f in folds]
    problems = [f"unit s{s}f{f}: {len(d)} finished attempts ({[x.name for x in d]})"
                for (s, f), d in found.items() if len(d) > 1]
    problems += [f"unit s{s}f{f}: not requested (--seeds/--folds)" for (s, f) in found if (s, f) not in want]
    missing = [u for u in want if u not in found]
    if missing and not partial:
        problems.append(f"missing units {missing} (use --partial for a progress look)")
    if problems:
        raise SystemExit("merge refused:\n  " + "\n  ".join(problems))
    units = [u for u in want if u in found]
    if not units:
        raise SystemExit(f"no finished unit folders match results/{base}{prefix}_s*f*")
    folders = [found[u][0] for u in units]

    cfgs = {}
    for d in folders:
        validate_unit(d)                                    # again: files may have changed since DONE
        cfgs[d.name] = json.loads((d / "config.json").read_text(encoding="utf-8"))
    fixed = {json.dumps({k: v for k, v in c.items() if k not in VARYING}, sort_keys=True) for c in cfgs.values()}
    if len(fixed) > 1:
        raise SystemExit("merge refused: units differ in commit or arguments:\n  " + "\n  ".join(sorted(fixed)))

    tables = {name: pd.concat([pd.read_csv(d / name) for d in folders], ignore_index=True)
              for name in required_tables(track, next(iter(cfgs.values())))}
    problems = check_merge(tables, units)
    if problems:
        raise SystemExit("merge refused:\n  " + "\n  ".join(problems))

    out = RESULTS_DIR / f"{base}{prefix}_merged{'_partial' if missing else ''}"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / name, index=False)
    if track == "t1":
        from cross_platform_prop_ac import summarize_track1

        summ, paired = summarize_track1(tables["units.csv"])
        summ.to_csv(out / "summary.csv", index=False)
        paired.to_csv(out / "paired.csv", index=False)
    elif track == "t2":
        from bio_module_deconf_ac import summarize_track2

        summ, paired = summarize_track2(tables["units.csv"])
        summ.to_csv(out / "summary.csv", index=False)
        paired.to_csv(out / "paired.csv", index=False)
    else:
        from support_tune_blend_ac import summarize_track3

        summ_sel, paired, summ_blend = summarize_track3(tables["selected_units.csv"], tables["blend_units.csv"])
        summ_sel.to_csv(out / "summary_standalone.csv", index=False)
        paired.to_csv(out / "paired_standalone.csv", index=False)
        summ_blend.to_csv(out / "summary_blends.csv", index=False)
        if "rotation5_units.csv" in tables:
            rot = tables["rotation5_units.csv"]
            rs = rot.groupby(["kind", "arm"], sort=False)[["score_cohort_mae", "score_pooled_mae"]].agg(["mean", "std"]).round(5)
            rs.columns = [f"{a}_{b}" for a, b in rs.columns]
            rs.reset_index().to_csv(out / "summary_rotation5.csv", index=False)

    (out / "config.json").write_text(
        json.dumps({"merged_from": [d.name for d in folders], "n_units": len(folders),
                    "expected_units": len(want), "complete": not missing, "missing_units": missing,
                    "unit_configs": cfgs}, indent=2) + "\n", encoding="utf-8")
    state = f"PARTIAL, missing {missing}" if missing else "complete"
    print(f"merged {len(folders)} of {len(want)} units into {out} ({state})")


def main() -> None:
    """Command line: validate one unit folder, or merge the finished units of a track."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--validate-unit", type=Path, help="unit folder to check; writes DONE.json when it is valid")
    ap.add_argument("--track", choices=sorted(BASES))
    ap.add_argument("--prefix", help="the tag prefix given to final_push_units_ac.sh")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="fold seeds the merge must hold")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="outer folds the merge must hold")
    ap.add_argument("--partial", action="store_true", help="allow missing units; writes *_merged_partial")
    opts = ap.parse_args()
    if opts.validate_unit is not None:
        mark_done(opts.validate_unit)
    elif opts.track and opts.prefix:
        merge(opts.track, opts.prefix, opts.seeds, opts.folds, opts.partial)
    else:
        ap.error("give --validate-unit DIR, or --track and --prefix")


if __name__ == "__main__":
    main()
