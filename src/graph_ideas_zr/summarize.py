"""Summaries of the exploratory runs: mean over (seed, fold) units and paired differences vs a reference.

Positive diff = the arm has LOWER validation MAE than the reference. The t interval over the 15
units is too narrow (the 3 seeds re-split the same cohorts), so it is descriptive only.
"""
import sys
import numpy as np, pandas as pd
from scipy import stats

path, ref = sys.argv[1], sys.argv[2]
d = pd.read_csv(path)
n_units = d.groupby(["seed", "fold"]).ngroups
out = []
for scale in ("pooled", "cohort_mean"):
    w = d.groupby(["seed", "fold", "arm"])[scale].mean().unstack()
    for arm in w.columns:
        diff = (w[ref] - w[arm]).dropna()
        n = len(diff)
        m, se = diff.mean(), diff.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        h = stats.t.ppf(0.975, n - 1) * se if n > 1 else np.nan
        out.append({"scale": scale, "arm": arm, "units": n, "mae": w[arm].mean(), "diff_vs_ref": m,
                    "ci_lo": m - h, "ci_hi": m + h, "wins": int((diff > 0).sum())})
o = pd.DataFrame(out)
pd.set_option("display.width", 200)
print(f"{path}: {n_units} units, reference {ref}")
for scale, g in o.groupby("scale", sort=False):
    print(f"\n[{scale}]")
    print(g.drop(columns="scale").sort_values("mae").round(3).to_string(index=False))
