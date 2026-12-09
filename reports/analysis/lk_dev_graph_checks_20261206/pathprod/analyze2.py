"""Paired summaries for formulas.csv (items 1-3), formulas_eta2.csv, formulas_repair.csv and
more_cpgs.csv (item 0), against full.csv (path-product run). Dev validation MAE in years."""
import numpy as np, pandas as pd
from pathlib import Path

H = Path(__file__).parent


def paired(P, a, b, label=None):
    d = P[a] - P[b]
    return f"{label or a + ' - ' + b:34s} {d.mean():+.3f} +- {d.std(ddof=1) / np.sqrt(len(d)):.3f}  " \
           f"first better {int((d < 0).sum())}/{len(d)}"


frames = []
for f in ("formulas.csv", "more_cpgs.csv", "full.csv"):
    if (H / f).exists():
        x = pd.read_csv(H / f)
        if f == "full.csv":
            x = x[x.arm.isin(["path_rewired_root_r", "path_real_root_r", "self_root"])]
        if f == "more_cpgs.csv":
            x = x[x.arm != "enet_k2000"]
        frames.append(x[["seed", "fold", "arm", "pooled", "cohort_mean"]])
df = pd.concat(frames)
for m in ("pooled", "cohort_mean"):
    P = df.pivot_table(index=["seed", "fold"], columns="arm", values=m).dropna()
    print(f"\n===== {m} ({len(P)} units): mean, minus enet, wins vs enet =====")
    for a in sorted(P.columns, key=lambda c: P[c].mean()):
        d = P[a] - P["enet"]
        print(f"{a:22s} {P[a].mean():.3f}  {d.mean():+.3f} +- {d.std(ddof=1) / np.sqrt(len(d)):.3f}  "
              f"wins {int((d < 0).sum())}/{len(d)}")
    print(f"\n--- {m}: key contrasts (negative = first arm better) ---")
    pairs = [("glob_real", "glob_none"), ("glob_real", "glob_rew"),
             ("logit_c_real", "logit_self"), ("logit_c_real", "logit_c_rew"),
             ("logit_c_real", "logit_c_lvl"), ("logit_self_c_real", "logit_self"),
             ("disc_real", "disc_self"), ("disc_real", "disc_rew"), ("disc_real", "disc_lvl"),
             ("disc_real_glob", "disc_real"),
             ("enet_k4000", "path_rewired_root_r"), ("enet_k8000", "path_rewired_root_r"),
             ("enet_k16000", "path_rewired_root_r")]
    for a, b in pairs:
        if a in P and b in P:
            print(paired(P, a, b))

if (H / "formulas_eta2.csv").exists():
    e = pd.read_csv(H / "formulas_eta2.csv")
    print("\n===== eta^2 by cohort on inner-train rows (mean over units; per-CpG sets: mean over CpGs)")
    print(e.groupby("set", sort=False)["mean"].mean().round(3).to_string())

if (H / "formulas_repair.csv").exists():
    r = pd.read_csv(H / "formulas_repair.csv")
    cols = [c for c in r.columns if c.startswith(("graph_k", "self_k"))] + ["imputed"]
    tr = r[r.cohort == "_inner_train"]
    va = r[r.cohort != "_inner_train"]
    print("\n===== item 4: share of entries flagged (Gaussian tails: k2 4.55%, k2.5 1.24%, k3 0.27%)")
    print("inner-train mean:\n" + tr[cols].mean().round(4).to_string())
    w = va.groupby("cohort")[cols + ["n"]].mean()
    print("validation cohorts (mean over the units they appear in), top 10 by graph_k2.5:")
    print(w.sort_values("graph_k2.5", ascending=False).head(10).round(4).to_string())
    print("validation rows overall (row-weighted):")
    print((va[cols].multiply(va.n, axis=0).sum() / va.n.sum()).round(4).to_string())
    print("cohorts with graph_k2.5 > 0.5% above the inner-train share:",
          int((w["graph_k2.5"] > tr["graph_k2.5"].mean() + 0.005).sum()), "of", len(w))
