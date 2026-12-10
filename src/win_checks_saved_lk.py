"""Checks C1, C2 step 0 and C4 step 1 on saved inner predictions (exploratory, no training).

The checks and their stop rules are in ``reports/plan/gnn_win_ideas.md`` section 8. Their details
were fixed in ``log/2026-11-14_lk_gnn_win_checks.md`` before this script ran.

Inputs: the scoring-row predictions that Anna's scripts saved for the 15 inner units (fold seeds
0-2 x outer folds 0-4; scoring rows = cohort group 1 of the outer-training rows). No outer-test
row is in these files. Her result folders are on ``origin/ac/enet-support``; pass the folder that
holds them with ``--pred-root`` (for example a ``git archive`` export of that branch's
``results/``).

  C1          Would a blend of ElasticNet with a neural model beat ElasticNet? Blend = w x partner
              + (1 - w) x ElasticNet, with w = 0.25, 0.5 and a w fitted on the other two fold seeds.
  C2 step 0   How much does averaging two reruns of the same GCN fit help (rerun noise)?
  C4 step 1   How much error is a cohort offset that half of a cohort's samples can estimate?

Scale everywhere: mean-unit cohort MAE (per unit, the mean over scoring cohorts of the cohort's
MAE; then the mean over units). Exploratory: no protocol reading applies.

Run from the repo root::

    python src/win_checks_saved_lk.py --pred-root <folder with Anna's result folders> --out-tag _lk_saved
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import RESULTS_DIR

E2 = "selection_metric_ac_argon_codex_e2_20261108"
E3 = "gcn_subset_controls_ac_argon_codex_e3_20261108"
E5 = "linear_opt_check_codex_ac_argon_codex_e5_20261108"
GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)          # blend weights of the partner
ENET = {"pooled": "enet__sel_pooled_mae", "cohort": "enet__sel_cohort_mae"}
# name -> (result folder, arm without the selector suffix, kind)
PARTNERS = {
    "mlp_S": (E2, "mlp_S", "neural"),
    "gcn_S_rep0": (E2, "gcn_S_rep0", "neural"),
    "gcn_S_rep1": (E2, "gcn_S_rep1", "neural"),
    "gcn_empty_S": (E2, "gcn_empty_S", "neural"),
    "mlp_T": (E3, "mlp_T", "neural"),
    "mlp_R": (E3, "mlp_R", "neural"),
    "lin_adam_S": (E5, "lin_adam_S", "linear"),
    "enet_S": (E5, "enet_S", "linear"),
    "lin_adam_pen_2000": (E5, "lin_adam_pen_2000", "linear"),
}
GAIN_ENET, GAIN_BEST, LINEAR_SHARE = 0.15, 0.05, 2.0 / 3.0   # C1 rule (section 8)
C2_NOISE, C4_STOP, C4_MIN_N, C4_SPLITS, C4_SEED = 0.10, 0.20, 4, 200, 20261114


def arm_name(base: str, sel: str) -> str:
    """The arm label of ``base`` under selector ``sel`` ("pooled" or "cohort") in Anna's files."""
    if base == "enet_S":
        return f"enet_S__sel_{sel}_mae"
    return f"{base}__sel_{sel}"


def sha256(path: Path) -> str:
    """SHA-256 of a file (recorded in config.json so the inputs can be checked later)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_wide(path: Path) -> pd.DataFrame:
    """One row per (seed, fold, SampleID); columns: age, cohort and one prediction column per arm."""
    df = pd.read_csv(path)
    key = ["seed", "fold", "SampleID"]
    assert not df.duplicated(key + ["arm"]).any(), f"{path}: repeated rows"
    meta = df.groupby(key)[["age", "cohort"]].agg(["nunique", "first"])
    assert (meta[("age", "nunique")] == 1).all() and (meta[("cohort", "nunique")] == 1).all()
    wide = df.pivot(index=key, columns="arm", values="pred")
    assert not wide.isna().any().any(), f"{path}: an arm misses rows"
    wide.insert(0, "age", meta[("age", "first")])
    wide.insert(1, "cohort", meta[("cohort", "first")])
    return wide


def cohort_mae(err: np.ndarray, cohorts: np.ndarray) -> float:
    """Mean over cohorts of the within-cohort MAE (the protocol's cohort-mean scale)."""
    return float(pd.Series(np.abs(err)).groupby(np.asarray(cohorts)).mean().mean())


def units_of(wide: pd.DataFrame):
    """Yield ((seed, fold), frame of that unit's scoring rows)."""
    for unit, g in wide.groupby(level=["seed", "fold"], sort=True):
        yield unit, g


def unit_maes(wide: pd.DataFrame, arm: str) -> pd.Series:
    """Cohort-mean MAE of ``arm`` per unit."""
    return pd.Series({u: cohort_mae(g[arm].to_numpy() - g["age"].to_numpy(), g["cohort"].to_numpy())
                      for u, g in units_of(wide)})


def uncentered_corr(a: np.ndarray, b: np.ndarray) -> float:
    """sum(a b) / sqrt(sum(a^2) sum(b^2)); NaN when one vector is all zero."""
    den = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return float(np.sum(a * b) / den) if den > 0 else float("nan")


def pair_stats(g: pd.DataFrame, enet: str, partner: str) -> dict:
    """Error ratio and error correlations of the partner against ElasticNet on one unit."""
    age = g["age"].to_numpy()
    e_en, e_p = g[enet].to_numpy() - age, g[partner].to_numpy() - age
    by = pd.DataFrame({"c": g["cohort"].to_numpy(), "en": e_en, "p": e_p}).groupby("c")[["en", "p"]].mean()
    return {"rms_ratio": float(np.sqrt(np.mean(e_p ** 2) / np.mean(e_en ** 2))),
            "rho_samples": uncentered_corr(e_en, e_p),
            "rho_cohort_means": uncentered_corr(by["en"].to_numpy(), by["p"].to_numpy()),
            "opposite_sign_cohorts": float(np.mean(np.sign(by["en"]) != np.sign(by["p"])))}


def blend_table(wide: pd.DataFrame, enet: str, partner: str) -> pd.DataFrame:
    """Cohort-mean MAE of the blend per unit (rows) and weight of the partner (columns, GRID)."""
    rows = {}
    for unit, g in units_of(wide):
        age, coh = g["age"].to_numpy(), g["cohort"].to_numpy()
        en, p = g[enet].to_numpy(), g[partner].to_numpy()
        rows[unit] = [cohort_mae(w * p + (1 - w) * en - age, coh) for w in GRID]
    return pd.DataFrame.from_dict(rows, orient="index", columns=GRID)


def fitted_weights(table: pd.DataFrame) -> dict:
    """For each fold seed, the grid weight with the lowest mean MAE on the other fold seeds' units."""
    seeds = sorted({u[0] for u in table.index})
    out = {}
    for s in seeds:
        other = table[[u[0] != s for u in table.index]]
        out[s] = float(GRID[int(np.argmin(other.mean(axis=0).to_numpy()))])
    return out


def check_c1(frames: dict, sel: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """C1 for one selector. Returns (one row per partner, per-unit rows, the weight curves)."""
    enet = ENET[sel]
    pairs, unit_rows, curves = [], [], []
    for name, (folder, base, kind) in PARTNERS.items():
        wide, arm = frames[folder], arm_name(base, sel)
        table = blend_table(wide, enet, arm)
        m_en, m_p = table[0.0], table[1.0]                      # w = 0: ElasticNet; w = 1: partner
        w_fit = fitted_weights(table)
        fit = pd.Series({u: table.loc[[u], w_fit[u[0]]].iloc[0] for u in table.index})
        best = m_en if m_en.mean() <= m_p.mean() else m_p
        seeds = sorted(w_fit)
        seed_of = np.array([u[0] for u in table.index])
        stats = pd.DataFrame([pair_stats(g, enet, arm) for _, g in units_of(wide)]).mean()
        row = {"selector": sel, "partner": name, "kind": kind, "source": folder.split("_ac_")[0],
               "mae_enet": m_en.mean(), "mae_partner": m_p.mean(), "better_member": "enet" if best is m_en else name,
               "mae_blend_w025": table[0.25].mean(), "mae_blend_w050": table[0.5].mean(),
               "mae_blend_fitted": fit.mean(), "gain_enet_fitted": (m_en - fit).mean(),
               "gain_best_fitted": (best - fit).mean(), "gain_enet_w050": (m_en - table[0.5]).mean(),
               "w_oracle_15_units": float(GRID[int(np.argmin(table.mean(axis=0).to_numpy()))]),
               "mae_blend_oracle_w": float(table.mean(axis=0).min()), **stats.to_dict()}
        for s in seeds:
            m = seed_of == s
            row[f"w_fit_s{s}"] = w_fit[s]
            row[f"gain_enet_s{s}"] = float((m_en - fit)[m].mean())
            row[f"gain_best_s{s}"] = float((best - fit)[m].mean())
        pairs.append(row)
        for u in table.index:
            unit_rows.append({"selector": sel, "partner": name, "seed": u[0], "fold": u[1], "mae_enet": m_en[u],
                              "mae_partner": m_p[u], "mae_blend_w025": table.loc[[u], 0.25].iloc[0],
                              "mae_blend_w050": table.loc[[u], 0.5].iloc[0], "w_fitted": w_fit[u[0]],
                              "mae_blend_fitted": fit[u]})
        curves.append(pd.DataFrame({"selector": sel, "partner": name, "w": GRID,
                                    "mae_blend": table.mean(axis=0).to_numpy()}))
    pairs = pd.DataFrame(pairs)
    lin_gain = pairs.loc[pairs.kind == "linear", "gain_enet_fitted"].max()
    seeds = sorted(c[-1] for c in pairs.columns if c.startswith("w_fit_s"))
    ok_en = np.all([pairs[f"gain_enet_s{s}"] >= GAIN_ENET for s in seeds], axis=0)
    ok_best = np.all([pairs[f"gain_best_s{s}"] >= GAIN_BEST for s in seeds], axis=0)
    pairs["best_linear_gain"] = lin_gain
    pairs["linear_share"] = np.where(pairs["gain_enet_fitted"] > 0, lin_gain / pairs["gain_enet_fitted"], np.inf)
    ok_lin = pairs["linear_share"] < LINEAR_SHARE
    pairs["c1_rule"] = np.where((pairs.kind == "neural") & ok_en & ok_best & ok_lin, "go on", "stop")
    pairs.loc[pairs.kind == "linear", "c1_rule"] = "control"
    return pairs, pd.DataFrame(unit_rows), pd.concat(curves, ignore_index=True)


def check_c2_step0(frames: dict) -> pd.DataFrame:
    """Rerun noise: two fits with the same seed, single MAEs against the MAE of their average."""
    rows = []
    for folder, bases in ((E2, ("gcn_S", "gcn_rewired_S")),
                          (E3, ("gcn_S", "gcn_rewired_S", "gcn_T", "gcn_rewired_T", "gcn_R", "gcn_rewired_R"))):
        wide = frames[folder]
        for base in bases:
            for sel in ("pooled", "cohort"):
                a, b = f"{base}_rep0__sel_{sel}", f"{base}_rep1__sel_{sel}"
                avg = wide[["age", "cohort"]].assign(avg=(wide[a] + wide[b]) / 2)
                m_a, m_b, m_avg = unit_maes(wide, a), unit_maes(wide, b), unit_maes(avg, "avg")
                gap = (m_a + m_b) / 2 - m_avg
                rows.append({"source": folder.split("_ac_")[0], "model": base, "selector": sel,
                             "mae_rep0": m_a.mean(), "mae_rep1": m_b.mean(), "mae_average": m_avg.mean(),
                             "gap": gap.mean(), "gap_sd_units": gap.std(), "units_gap_positive": int((gap > 0).sum()),
                             "abs_diff_reps": (m_a - m_b).abs().mean(),
                             "reading": "rerun noise adds little" if gap.mean() < C2_NOISE else "rerun noise matters"})
    return pd.DataFrame(rows)


def split_half_unit(err: np.ndarray, cohorts: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """Cohort-mean MAE of one unit: raw, after split-half offset removal, after in-sample removal.

    Split-half: a cohort with at least C4_MIN_N samples is cut into two random halves; each half is
    corrected with the mean signed error of the other half. The result is the mean over C4_SPLITS
    random cuts. Smaller cohorts stay uncorrected. In-sample removal subtracts each cohort's own
    mean signed error (what Anna's E13 report calls the within-cohort part).
    """
    raw, half, plain = [], [], []
    for c in pd.unique(cohorts):
        e = err[cohorts == c]
        n = len(e)
        raw.append(np.mean(np.abs(e)))
        plain.append(np.mean(np.abs(e - e.mean())))
        if n < C4_MIN_N:
            half.append(raw[-1])
            continue
        vals = np.empty(C4_SPLITS)
        for i in range(C4_SPLITS):
            perm = rng.permutation(n)
            a, b = perm[: n // 2], perm[n // 2:]
            vals[i] = (np.abs(e[a] - e[b].mean()).sum() + np.abs(e[b] - e[a].mean()).sum()) / n
        half.append(vals.mean())
    return float(np.mean(raw)), float(np.mean(half)), float(np.mean(plain))


def check_c4_step1(frames: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split-half ceiling of a cohort-offset correction, for ElasticNet and the MLP on S."""
    wide = frames[E2]
    unit_rows = []
    for arm in ("enet__sel_pooled_mae", "enet__sel_cohort_mae", "mlp_S__sel_pooled", "mlp_S__sel_cohort"):
        rng = np.random.default_rng(C4_SEED)
        for unit, g in units_of(wide):
            raw, half, plain = split_half_unit(g[arm].to_numpy() - g["age"].to_numpy(), g["cohort"].to_numpy(), rng)
            sizes = g.groupby("cohort").size()
            unit_rows.append({"arm": arm, "seed": unit[0], "fold": unit[1], "mae_raw": raw, "mae_split_half": half,
                              "mae_in_sample": plain, "n_cohorts": len(sizes),
                              "n_cohorts_small": int((sizes < C4_MIN_N).sum())})
    units = pd.DataFrame(unit_rows)
    units["ceiling_split_half"] = units["mae_raw"] - units["mae_split_half"]
    units["gain_in_sample"] = units["mae_raw"] - units["mae_in_sample"]
    summ = units.groupby("arm", sort=False)[["mae_raw", "mae_split_half", "mae_in_sample", "ceiling_split_half",
                                             "gain_in_sample"]].mean().reset_index()
    by_seed = units.pivot_table(index="arm", columns="seed", values="ceiling_split_half", aggfunc="mean", sort=False)
    for s in by_seed.columns:
        summ[f"ceiling_s{s}"] = by_seed[s].to_numpy()
    summ["c4_step1_rule"] = np.where(summ["ceiling_split_half"] < C4_STOP, "stop W4", "go on to step 2")
    return summ, units


def git_commit() -> str:
    """The checked-out commit, with "+dirty" if tracked files have uncommitted changes."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True, check=True).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    """Load the three prediction files, run the three checks and write the tables."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pred-root", type=Path, required=True, help="folder that holds Anna's E2, E3 and E5 folders")
    ap.add_argument("--out-tag", required=True, help="output folder suffix, e.g. _lk_saved")
    opts = ap.parse_args()
    out = RESULTS_DIR / f"win_checks{opts.out_tag}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already holds outputs; pick a new --out-tag")
    out.mkdir(parents=True, exist_ok=True)

    paths = {f: opts.pred_root / f / "predictions.csv.gz" for f in (E2, E3, E5)}
    frames = {f: load_wide(p) for f, p in paths.items()}
    for f in (E3, E5):                                      # the same units and ElasticNet in every file
        assert frames[f].index.equals(frames[E2].index), f"{f}: other rows than E2"
        for arm in ENET.values():
            d = float((frames[f][arm] - frames[E2][arm]).abs().max())
            print(f"{f.split('_ac_')[0]}: max |{arm} - E2's| = {d:.3g} years")

    pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.3f}".format)
    pairs, units, curves = zip(*(check_c1(frames, sel) for sel in ("pooled", "cohort")))
    pairs, units, curves = pd.concat(pairs), pd.concat(units), pd.concat(curves)
    pairs.round(4).to_csv(out / "c1_pairs.csv", index=False)
    units.round(4).to_csv(out / "c1_units.csv", index=False)
    curves.round(4).to_csv(out / "c1_weight_curves.csv", index=False)
    c2 = check_c2_step0(frames)
    c2.round(4).to_csv(out / "c2_step0.csv", index=False)
    c4, c4_units = check_c4_step1(frames)
    c4.round(4).to_csv(out / "c4_step1.csv", index=False)
    c4_units.round(4).to_csv(out / "c4_step1_units.csv", index=False)

    (out / "config.json").write_text(json.dumps(
        {"pred_root": str(opts.pred_root), "inputs_sha256": {f: sha256(p) for f, p in paths.items()},
         "command": " ".join([sys.executable, *sys.argv]), "commit": git_commit(),
         "grid": GRID.tolist(), "c1_rule": {"gain_enet": GAIN_ENET, "gain_best": GAIN_BEST, "linear_share": LINEAR_SHARE},
         "c2_noise": C2_NOISE, "c4": {"stop": C4_STOP, "min_n": C4_MIN_N, "splits": C4_SPLITS, "seed": C4_SEED},
         "rows": "scoring rows of the 15 inner units (cohort group 1 of the outer-training rows); no outer-test row"},
        indent=2))

    show = ["selector", "partner", "kind", "mae_enet", "mae_partner", "mae_blend_w025", "mae_blend_w050",
            "mae_blend_fitted", "gain_enet_fitted", "gain_best_fitted", "linear_share", "c1_rule"]
    print("\nC1 (mean-unit cohort MAE, 15 inner units, development)")
    print(pairs[show].to_string(index=False))
    seeds = sorted(c[-1] for c in pairs.columns if c.startswith("w_fit_s"))
    cols = ["selector", "partner"] + [f"{k}_s{s}" for k in ("w_fit", "gain_enet", "gain_best") for s in seeds]
    print(pairs[cols + ["rms_ratio", "rho_samples", "rho_cohort_means", "opposite_sign_cohorts"]].to_string(index=False))
    print("\nC2 step 0")
    print(c2.to_string(index=False))
    print("\nC4 step 1")
    print(c4.to_string(index=False))


if __name__ == "__main__":
    main()
