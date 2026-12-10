"""Paired summary of vn.csv (+ enet from pathprod/repair.csv). Dev validation MAE in years."""
import sys
import numpy as np, pandas as pd
from pathlib import Path

H = Path(__file__).parent
files = sys.argv[1:] or ["vn.csv"]
df = pd.concat([pd.read_csv(H / f) for f in files])
en = pd.read_csv(H.parent / "pathprod" / "repair.csv")
df = pd.concat([df, en[en.arm == "enet"][["seed", "fold", "arm", "pooled", "cohort_mean"]]])

PAIRS = [("vn_real", "gcn_real"), ("vn_rew", "gcn_rew"), ("vn_none", "gcn_none"),
         ("gcn_real", "gcn_rew"), ("gcn_real", "gcn_none"),
         ("vn_real", "vn_rew"), ("vn_real", "vn_none"),
         ("vnread_real", "vnread_rew"), ("vnread_real", "vnread_none"),
         ("vnread_real", "gcn_real"), ("vnread_real", "skip"), ("vnread_none", "skip"),
         ("gcn_real", "skip"), ("vn_real", "skip"),
         ("vnsum_real", "vn_real"), ("vnsum_real", "vnsum_rew"), ("vnsum_real", "vnsum_none"),
         ("vnbn_real", "vn_real"), ("vnbn_real", "gcn_real"), ("vnbn_real", "vnbn_rew"),
         ("vnbn_real", "vnbn_none"), ("vnbn_none", "gcn_none"),
         ("vnattread_real", "vnread_real"), ("vnattread_real", "vnattread_rew"),
         ("vnattread_real", "vnattread_none"), ("vnattread_real", "gcn_real"), ("vnattread_none", "skip"),
         ("gcn_nm", "gcn_nm_rew"), ("gcn_nm", "gcn_none"), ("gcn_nm", "gcn_real"),
         ("gcn_all", "gcn_real"), ("gcn_all", "gcn_all_rew"),
         ("gcn_gene", "gcn_none"), ("gcn_e2g", "gcn_none"), ("gcn_seqknn", "gcn_none"),
         ("gcn_region", "gcn_none"),
         ("enet_mean_nm", "enet"), ("enet_mean_nm", "enet_mean_nm_rew"), ("enet_mean_real", "enet"),
         ("enet_mean_all", "enet_mean_real"),
         ("enet_merged", "enet"), ("m_gcn_real", "m_gcn_rew"), ("m_gcn_real", "m_gcn_none"),
         ("m_gcn_real", "gcn_real"), ("m_gcn_none", "gcn_none"),
         ("gcn_within", "gcn_within_rew"), ("gcn_within", "gcn_none"), ("gcn_within", "gcn_real")]
for m in ("pooled", "cohort_mean"):
    P = df.pivot_table(index=["seed", "fold"], columns="arm", values=m).dropna()
    print(f"\n===== {m} ({len(P)} units): mean, minus enet, wins vs enet =====")
    for a in sorted(P.columns, key=lambda c: P[c].mean()):
        d = P[a] - P["enet"]
        print(f"{a:14s} {P[a].mean():.3f}  {d.mean():+.3f} +- {d.std(ddof=1) / np.sqrt(len(d)):.3f}  "
              f"wins {int((d < 0).sum())}/{len(d)}")
    print(f"--- {m}: contrasts (negative = first arm better) ---")
    for a, b in PAIRS:
        if a in P and b in P:
            d = P[a] - P[b]
            df_ = d.groupby(level="fold").mean()          # average over split seeds first
            print(f"{a + ' - ' + b:28s} {d.mean():+.3f} +- {d.std(ddof=1) / np.sqrt(len(d)):.3f}  "
                  f"first better {int((d < 0).sum())}/{len(d)} units, {int((df_ < 0).sum())}/5 folds "
                  f"(fold se {df_.std(ddof=1) / np.sqrt(len(df_)):.3f})")
x = df[df.arm != "enet"]
if "best_epoch" in x:
    print("\nmean best epoch / epochs run / oracle pooled:")
    print(x.groupby("arm")[["best_epoch", "epochs_run", "oracle_pooled", "sec"]].mean().round(2).to_string())
